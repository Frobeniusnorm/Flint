/* NAFNet image denoising with Flint.
 *
 *   nafnet train   --data DIR [options]   trains and stores the weights
 *   nafnet denoise --weights FILE --in IMG --out OUT.png [options]
 *   nafnet bench   [options]              times forward passes / train steps
 *
 * Run `nafnet` without arguments for all options. */
#include "../../flint.h"
#include "../../flint.hpp"
#include "../../src/dl/model.hpp"
#include "../../src/dl/trainer.hpp"
#include "data.hpp"
#include "nafnet.hpp"
#include <chrono>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <numbers>
#include <set>

static const char *USAGE = R"(usage: nafnet <train|denoise|bench> [options]

model (train and bench; denoise reads it from <weights>.cfg):
  --preset NAME        tiny (default), small, sidd32, sidd64
  --width N            channels of the first level
  --enc a,b,..         NAFBlocks per encoder level
  --middle N           NAFBlocks at the lowest resolution
  --dec a,b,..         NAFBlocks per decoder level
  --conv-1x1 MODE      matmul (default) or convolve: how 1x1 convolutions run

train:
  --data DIR           clean images, or DIR/noisy + DIR/clean pairs
  --val DIR            validation images (default: 10% of --data)
  --sigma S | MIN-MAX  synthetic gaussian noise in 8 bit units (default 25)
  --patch N            training crop size (default 128)
  --batch-size N       (default 4)
  --iters N            total training iterations (default 20000)
  --epoch-iters N      iterations between validations/checkpoints (500)
  --batches N          stop after N iterations (for benchmarking)
  --lr F               initial learning rate, cosine decay (default 1e-3)
  --loss NAME          psnr (default), mse, charbonnier
  --val-samples N      validation crops (default 4)
  --weights FILE       where to store the weights (default nafnet.weights)
  --resume FILE        start from stored weights

denoise:
  --weights FILE       trained weights (default nafnet.weights)
  --in IMG             image to denoise
  --out OUT.png        result
  --sigma S            adds synthetic noise to IMG first and reports PSNRs
  --tile N             tile size (default 512), --overlap N (default 32)

bench:
  --size N             image size (default 256), --batch-size N (default 1)
  --iters N            measured iterations (default 10)
  --train              time training steps (synthetic data) instead

general: --debug (logs every kernel), --seed N
)";

using Clock = std::chrono::steady_clock;
static double ms_since(Clock::time_point start) {
	return std::chrono::duration<double, std::milli>(Clock::now() - start)
		.count();
}

struct Args {
		std::string command;
		std::map<std::string, std::string> opts;
		bool has(const std::string &k) const { return opts.contains(k); }
		std::string get(const std::string &k, const std::string &def) const {
			auto it = opts.find(k);
			return it == opts.end() ? def : it->second;
		}
		long num(const std::string &k, long def) const {
			return has(k) ? std::stol(opts.at(k)) : def;
		}
		double real(const std::string &k, double def) const {
			return has(k) ? std::stod(opts.at(k)) : def;
		}
		static Args parse(int argc, char **argv) {
			static const std::set<std::string> flags = {"--debug", "--train"};
			Args a;
			if (argc < 2)
				throw std::runtime_error(USAGE);
			a.command = argv[1];
			for (int i = 2; i < argc; i++) {
				std::string k = argv[i];
				if (k.rfind("--", 0) != 0)
					throw std::runtime_error("unexpected argument " + k);
				if (flags.contains(k))
					a.opts[k] = "1";
				else if (i + 1 < argc)
					a.opts[k] = argv[++i];
				else
					throw std::runtime_error("missing value for " + k);
			}
			return a;
		}
};

static std::vector<size_t> parse_list(const std::string &s) {
	std::vector<size_t> v;
	std::stringstream ss(s);
	std::string item;
	while (std::getline(ss, item, ','))
		v.push_back(std::stoul(item));
	return v;
}
static NAFNetConfig config_from(const Args &a) {
	NAFNetConfig c = NAFNetConfig::preset(a.get("--preset", "tiny"));
	if (a.has("--width"))
		c.width = a.num("--width", 0);
	if (a.has("--enc"))
		c.enc_blocks = parse_list(a.get("--enc", ""));
	if (a.has("--middle"))
		c.middle_blocks = a.num("--middle", 0);
	if (a.has("--dec"))
		c.dec_blocks = parse_list(a.get("--dec", ""));
	if (c.enc_blocks.size() != c.dec_blocks.size())
		throw std::runtime_error("--enc and --dec need as many levels");
	return c;
}
static GraphModel *build_model(const NAFNetConfig &cfg) {
	GraphModel *model = nafnet::build(cfg);
	std::cout << "NAFNet: width " << cfg.width << ", "
			  << cfg.enc_blocks.size() << " levels, "
			  << model->weights.size() << " weight tensors, "
			  << model->parameter_count() << " parameters" << std::endl;
	return model;
}

/** Prints the progress, decays the learning rate (cosine) and stores the
 * weights after every validation. */
class TrainReporter : public MetricReporter {
		GraphModel *model;
		NAFNetConfig cfg;
		Adam &adam;
		std::string weights;
		bool psnr_loss;
		float lr;
		size_t total_iters, max_batches, step = 0;
		Clock::time_point last = Clock::now();
		double total_ms = 0;
		size_t measured = 0;
		double best = std::numeric_limits<double>::infinity();

		std::string loss_str(double loss) const {
			std::ostringstream s;
			s << std::fixed << std::setprecision(psnr_loss ? 2 : 6);
			if (psnr_loss)
				s << -loss << " dB";
			else
				s << loss;
			return s.str();
		}

	public:
		TrainReporter(GraphModel *model, NAFNetConfig cfg, Adam &adam,
					  std::string weights, bool psnr_loss, size_t total_iters,
					  size_t max_batches)
			: model(model), cfg(cfg), adam(adam), weights(weights),
			  psnr_loss(psnr_loss), lr(adam.learning_rate),
			  total_iters(total_iters), max_batches(max_batches) {}
		void report_batch(const MetricInfo &info) override {
			const double ms = ms_since(last);
			last = Clock::now();
			step++;
			if (step > 2) { // the first batches compile the kernels
				total_ms += ms;
				measured++;
			}
			// cosine decay to 1e-7 for the next step
			const double progress = std::min(1.0, double(step) / total_iters);
			adam.learning_rate =
				1e-7 + 0.5 * (lr - 1e-7) *
						   (1 + std::cos(std::numbers::pi * progress));
			std::cout << "iter " << std::setw(6) << step << "  " << std::fixed
					  << std::setprecision(1) << std::setw(8) << ms
					  << " ms  (gradient " << std::setw(7)
					  << info.gradient_time_ns / 1e6 << " ms)  loss "
					  << loss_str(info.last_batch_error) << "  lr "
					  << std::scientific << std::setprecision(2)
					  << adam.learning_rate << std::defaultfloat << std::endl;
			if (max_batches && step >= max_batches)
				control_information().set_stop_signal(true);
		}
		void report_epoch(const MetricInfo &info) override {
			std::cout << "== epoch " << info.epoch << "/" << info.total_epochs
					  << "  train " << loss_str(info.last_epoch_error)
					  << "  validation "
					  << loss_str(info.last_validation_error);
			if (!weights.empty() && info.last_validation_error < best) {
				best = info.last_validation_error;
				model->save_weights(weights);
				cfg.save(weights);
				std::cout << "  -> saved " << weights;
			}
			std::cout << std::endl;
			last = Clock::now(); // don't count the validation
		}
		void report_finished() override {
			if (measured)
				std::cout << "average " << std::fixed << std::setprecision(1)
						  << total_ms / measured << " ms per iteration over "
						  << measured << " iterations" << std::endl;
		}
};

static GaussianNoise parse_sigma(const std::string &s) {
	GaussianNoise n;
	const size_t dash = s.find('-');
	n.sigma_min = std::stof(s.substr(0, dash));
	n.sigma_max = dash == std::string::npos ? n.sigma_min
											: std::stof(s.substr(dash + 1));
	return n;
}

/** Smooth random images, so training can be benchmarked without data */
static ImageSet synthetic_images(size_t count, size_t size,
								 std::mt19937 &rng) {
	ImageSet set;
	std::uniform_real_distribution<float> u(0, 1);
	for (size_t n = 0; n < count; n++) {
		Image img;
		img.h = img.w = size;
		img.rgb.resize(size * size * 3);
		float f[3][4];
		for (auto &c : f)
			for (float &v : c)
				v = u(rng);
		for (size_t y = 0; y < size; y++)
			for (size_t x = 0; x < size; x++)
				for (size_t c = 0; c < 3; c++) {
					const float v =
						0.5f + 0.25f * std::sin(f[c][0] * y * 0.1f + f[c][1] * 6) +
						0.25f * std::cos(f[c][2] * x * 0.1f + f[c][3] * 6);
					img.rgb[(y * size + x) * 3 + c] =
						(uint8_t)std::clamp(v * 255.0f, 0.0f, 255.0f);
				}
		set.clean.push_back(std::move(img));
		set.names.push_back("synthetic" + std::to_string(n));
	}
	return set;
}

static int train(const Args &a, bool bench_only) {
	const NAFNetConfig cfg = config_from(a);
	const size_t patch = a.num("--patch", bench_only ? a.num("--size", 256) : 128);
	const size_t batch = a.num("--batch-size", bench_only ? 1 : 4);
	const size_t iters = a.num("--iters", bench_only ? 10 : 20000);
	const size_t epoch_iters =
		bench_only ? iters + 2 : std::min<size_t>(a.num("--epoch-iters", 500), iters);
	if (patch % cfg.multiple())
		throw std::runtime_error("--patch has to be a multiple of " +
								 std::to_string(cfg.multiple()));
	std::mt19937 rng(a.num("--seed", 42));
	ImageSet train_set, val_set;
	if (bench_only) {
		train_set = synthetic_images(8, patch * 2, rng);
		val_set = synthetic_images(1, patch, rng);
	} else {
		if (!a.has("--data"))
			throw std::runtime_error("train needs --data");
		train_set = ImageSet::load(a.get("--data", ""));
		val_set = a.has("--val") ? ImageSet::load(a.get("--val", ""))
								 : train_set.split_off(0.1);
		std::cout << train_set.clean.size() << " training and "
				  << val_set.clean.size() << " validation images ("
				  << (train_set.paired() ? "noisy/clean pairs"
										 : "synthetic noise")
				  << ")" << std::endl;
	}
	GraphModel *model = build_model(cfg);
	if (a.has("--resume") && !model->load_weights(a.get("--resume", "")))
		throw std::runtime_error("could not load " + a.get("--resume", ""));
	DenoiseLoader loader(train_set, val_set, batch, patch, epoch_iters,
						 parse_sigma(a.get("--sigma", "25")),
						 a.num("--val-samples", bench_only ? 1 : 4),
						 a.num("--seed", 42));
	const std::string loss_name = a.get("--loss", "psnr");
	std::unique_ptr<LossFunction> loss;
	if (loss_name == "psnr")
		loss = std::make_unique<PSNRLoss>();
	else if (loss_name == "mse")
		loss = std::make_unique<MSELoss>();
	else if (loss_name == "charbonnier")
		loss = std::make_unique<CharbonnierLoss>();
	else
		throw std::runtime_error("unknown loss " + loss_name);
	// NAFNet trains with betas (0.9, 0.9)
	Adam adam(a.real("--lr", 1e-3), 0.9f, 0.9f, 1e-8f);
	const size_t max_batches = bench_only ? iters + 2 : a.num("--batches", 0);
	TrainReporter reporter(model, cfg, adam,
						   bench_only ? "" : a.get("--weights", "nafnet.weights"),
						   loss_name == "psnr", iters, max_batches);
	Trainer trainer(model);
	trainer.set_metric_reporter(&reporter);
	trainer.set_data_loader(&loader);
	trainer.set_optimizer(&adam);
	trainer.set_loss(loss.get());
	trainer.train((iters + epoch_iters - 1) / epoch_iters);
	delete model;
	return 0;
}

/** Runs the model on [1, th, tw, 3] tiles of the image and blends the
 * overlapping tiles with linear ramps. */
static std::vector<float> denoise_tiled(GraphModel *model,
										const std::vector<float> &img,
										size_t h, size_t w, size_t tile,
										size_t overlap, size_t multiple) {
	auto round_up = [&](size_t v) {
		return (v + multiple - 1) / multiple * multiple;
	};
	tile = round_up(tile);
	const size_t th = std::min(tile, round_up(h)),
				 tw = std::min(tile, round_up(w));
	// the image is padded (edge replication) if it is smaller than a tile
	const size_t ph = std::max(h, th), pw = std::max(w, tw);
	auto starts = [&](size_t size, size_t t) {
		std::vector<size_t> s;
		const size_t step = t > overlap ? t - overlap : t;
		for (size_t p = 0;; p += step) {
			if (p + t >= size) {
				s.push_back(size - t);
				break;
			}
			s.push_back(p);
		}
		return s;
	};
	auto ramp = [&](size_t i, size_t t) {
		const size_t d = std::min(i, t - 1 - i);
		return std::min(1.0f, (d + 1.0f) / (overlap / 2.0f + 1.0f));
	};
	std::vector<float> acc(h * w * 3, 0.0f), weight(h * w, 0.0f);
	std::vector<float> in(th * tw * 3);
	const std::vector<size_t> ys = starts(ph, th), xs = starts(pw, tw);
	size_t done = 0;
	const auto start = Clock::now();
	for (size_t y0 : ys)
		for (size_t x0 : xs) {
			for (size_t y = 0; y < th; y++)
				for (size_t x = 0; x < tw; x++) {
					const size_t sy = std::min(y0 + y, h - 1),
								 sx = std::min(x0 + x, w - 1);
					for (size_t c = 0; c < 3; c++)
						in[(y * tw + x) * 3 + c] = img[(sy * w + sx) * 3 + c];
				}
			const size_t shape[] = {1, th, tw, 3};
			FGraphNode *out = (*model)(
				fCreateGraph(in.data(), in.size(), F_FLOAT32, shape, 4));
			out = fCalculateResult(out);
			const float *res = (const float *)out->result_data->data;
			for (size_t y = 0; y < th && y0 + y < h; y++)
				for (size_t x = 0; x < tw && x0 + x < w; x++) {
					const float wgt = ramp(y, th) * ramp(x, tw);
					const size_t p = (y0 + y) * w + x0 + x;
					weight[p] += wgt;
					for (size_t c = 0; c < 3; c++)
						acc[p * 3 + c] += wgt * res[(y * tw + x) * 3 + c];
				}
			fFreeGraph(out);
			std::cout << "\rtile " << ++done << "/" << ys.size() * xs.size()
					  << std::flush;
		}
	std::cout << "  (" << std::fixed << std::setprecision(0)
			  << ms_since(start) << " ms)" << std::endl;
	for (size_t p = 0; p < h * w; p++)
		for (size_t c = 0; c < 3; c++)
			acc[p * 3 + c] /= weight[p];
	return acc;
}

static int denoise(const Args &a) {
	const std::string weights = a.get("--weights", "nafnet.weights");
	if (!a.has("--in") || !a.has("--out"))
		throw std::runtime_error("denoise needs --in and --out");
	const NAFNetConfig cfg = NAFNetConfig::load(weights);
	GraphModel *model = build_model(cfg);
	if (!model->load_weights(weights))
		throw std::runtime_error("could not load " + weights);
	const Image img = load_image(a.get("--in", ""));
	std::vector<float> clean(img.rgb.size());
	for (size_t i = 0; i < clean.size(); i++)
		clean[i] = img.rgb[i] / 255.0f;
	std::vector<float> input = clean;
	const std::string out = a.get("--out", "");
	if (a.has("--sigma")) {
		std::mt19937 rng(a.num("--seed", 42));
		parse_sigma(a.get("--sigma", "")).apply(input, rng);
		const std::string noisy = out.substr(0, out.rfind('.')) + "_noisy.png";
		store_png(input, img.h, img.w, noisy);
		std::cout << "noisy input " << noisy << ": PSNR " << std::fixed
				  << std::setprecision(2) << psnr(input, clean) << " dB"
				  << std::endl;
	}
	const std::vector<float> result =
		denoise_tiled(model, input, img.h, img.w, a.num("--tile", 512),
					  a.num("--overlap", 32), cfg.multiple());
	store_png(result, img.h, img.w, out);
	std::cout << "denoised " << out;
	if (a.has("--sigma"))
		std::cout << ": PSNR " << std::fixed << std::setprecision(2)
				  << psnr(result, clean) << " dB";
	std::cout << std::endl;
	delete model;
	return 0;
}

static int bench(const Args &a) {
	if (a.has("--train"))
		return train(a, true);
	const NAFNetConfig cfg = config_from(a);
	const size_t size = a.num("--size", 256), batch = a.num("--batch-size", 1),
				 iters = a.num("--iters", 10);
	if (size % cfg.multiple())
		throw std::runtime_error("--size has to be a multiple of " +
								 std::to_string(cfg.multiple()));
	GraphModel *model = build_model(cfg);
	const size_t shape[] = {batch, size, size, 3};
	FGraphNode *in = fExecuteGraph(frandom_type(shape, 4, F_FLOAT32));
	in->reference_counter++;
	double total = 0;
	for (size_t i = 0; i < iters + 2; i++) {
		const auto start = Clock::now();
		FGraphNode *out = fCalculateResult((*model)(in));
		const double ms = ms_since(start);
		fFreeGraph(out);
		if (i >= 2) // the first passes compile the kernels
			total += ms;
		std::cout << "forward " << std::setw(3) << i + 1 << "  " << std::fixed
				  << std::setprecision(1) << std::setw(8) << ms << " ms"
				  << (i < 2 ? "  (warmup)" : "") << std::endl;
	}
	if (iters)
		std::cout << "average " << std::fixed << std::setprecision(1)
				  << total / iters << " ms per forward pass of [" << batch
				  << ", " << size << ", " << size << ", 3]" << std::endl;
	in->reference_counter--;
	fFreeGraph(in);
	delete model;
	return 0;
}

int main(int argc, char **argv) {
	try {
		const Args a = Args::parse(argc, argv);
		const std::string conv = a.get("--conv-1x1", "matmul");
		if (conv != "matmul" && conv != "convolve")
			throw std::runtime_error("--conv-1x1 is matmul or convolve");
		Convolve::pointwise_as_matmul = conv == "matmul";
		FlintContext _(FLINT_BACKEND_ONLY_GPU,
					   a.has("--debug") ? F_DEBUG : F_WARNING);
		if (a.command == "train")
			return train(a, false);
		if (a.command == "denoise")
			return denoise(a);
		if (a.command == "bench")
			return bench(a);
		throw std::runtime_error(USAGE);
	} catch (const std::exception &e) {
		std::cerr << e.what() << std::endl;
		return 1;
	}
}
