/* Image handling and the data loader of the NAFNet example. */
#ifndef FLINT_EXAMPLE_NAFNET_DATA
#define FLINT_EXAMPLE_NAFNET_DATA
#include "../../src/dl/trainer.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

/** 8 bit RGB image in host memory (row major, channels last) */
struct Image {
		size_t h = 0, w = 0;
		std::vector<uint8_t> rgb;
		float at(size_t y, size_t x, size_t c) const {
			return rgb[(y * w + x) * 3 + c] / 255.0f;
		}
};

/** Loads an image with `fload_image` and converts it to 8 bit RGB */
inline Image load_image(const std::string &path) {
	FGraphNode *node = fload_image(path.c_str());
	if (!node)
		throw std::runtime_error("could not load " + path);
	node = fCalculateResult(node);
	Image img;
	img.h = node->operation.shape[0];
	img.w = node->operation.shape[1];
	const size_t c = node->operation.shape[2];
	const float *data = (const float *)node->result_data->data;
	img.rgb.resize(img.h * img.w * 3);
	for (size_t p = 0; p < img.h * img.w; p++)
		for (size_t ch = 0; ch < 3; ch++) // gray -> rgb, drops alpha
			img.rgb[p * 3 + ch] = (uint8_t)std::lround(
				data[p * c + std::min(ch, c - 1)] * 255.0f);
	fFreeGraph(node);
	return img;
}

/** Stores a float image [h, w, 3] in [0, 1] as a PNG */
inline void store_png(const std::vector<float> &data, size_t h, size_t w,
					  const std::string &path) {
	std::vector<float> rounded(data.size());
	for (size_t i = 0; i < data.size(); i++) // fstore_image truncates
		rounded[i] = std::clamp(data[i], 0.0f, 1.0f) + 0.5f / 255.0f;
	const size_t shape[] = {h, w, 3};
	FGraphNode *node = fCreateGraph(rounded.data(), rounded.size(), F_FLOAT32,
									shape, 3);
	fstore_image(node, path.c_str(), F_PNG);
	fFreeGraph(node);
}

inline double psnr(const std::vector<float> &a, const std::vector<float> &b) {
	double mse = 0;
	for (size_t i = 0; i < a.size(); i++) {
		const double d = std::clamp(a[i], 0.0f, 1.0f) -
						 std::clamp(b[i], 0.0f, 1.0f);
		mse += d * d;
	}
	mse /= a.size();
	return 10.0 * std::log10(1.0 / std::max(mse, 1e-12));
}

inline bool is_image_file(const std::filesystem::path &p) {
	std::string ext = p.extension().string();
	std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
	return ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".bmp";
}
inline std::vector<std::string> list_images(const std::string &dir) {
	std::vector<std::string> files;
	for (const auto &entry : std::filesystem::directory_iterator(dir))
		if (entry.is_regular_file() && is_image_file(entry.path()))
			files.push_back(entry.path().string());
	std::sort(files.begin(), files.end());
	return files;
}

/** Additive white gaussian noise with a standard deviation drawn uniformly
 * from [sigma_min, sigma_max] (in 8 bit units) per sample. */
struct GaussianNoise {
		float sigma_min = 25, sigma_max = 25;
		void apply(std::vector<float> &patch, std::mt19937 &rng) const {
			std::uniform_real_distribution<float> sig(sigma_min, sigma_max);
			std::normal_distribution<float> n(0.0f, sig(rng) / 255.0f);
			for (float &v : patch)
				v += n(rng);
		}
};

/**
 * A set of training images: either pairs of noisy and clean images (`dir`
 * contains `noisy/` and `clean/` with the same file names) or clean images
 * only (all images in `dir`), which get synthetic noise.
 */
struct ImageSet {
		std::vector<Image> clean, noisy; // noisy is empty for synthetic noise
		std::vector<std::string> names;
		bool paired() const { return !noisy.empty(); }

		static ImageSet load(const std::string &dir) {
			namespace fs = std::filesystem;
			ImageSet set;
			const bool paired =
				fs::is_directory(fs::path(dir) / "noisy") &&
				fs::is_directory(fs::path(dir) / "clean");
			const std::string clean_dir =
				paired ? (fs::path(dir) / "clean").string() : dir;
			for (const std::string &file : list_images(clean_dir)) {
				const std::string name = fs::path(file).filename().string();
				Image c = load_image(file);
				if (paired) {
					Image n =
						load_image((fs::path(dir) / "noisy" / name).string());
					if (n.h != c.h || n.w != c.w)
						throw std::runtime_error("size mismatch of pair " +
												 name);
					set.noisy.push_back(std::move(n));
				}
				set.clean.push_back(std::move(c));
				set.names.push_back(name);
			}
			if (set.clean.empty())
				throw std::runtime_error("no images in " + clean_dir);
			return set;
		}
		/** moves the last `fraction` of the images into a new set */
		ImageSet split_off(double fraction) {
			ImageSet other;
			size_t n = std::max<size_t>(1, clean.size() * fraction);
			if (n >= clean.size())
				throw std::runtime_error("not enough images to split off a "
										 "validation set, pass --val");
			const size_t first = clean.size() - n;
			auto move_tail = [&](auto &from, auto &to) {
				if (from.empty())
					return;
				to.assign(std::make_move_iterator(from.begin() + first),
						  std::make_move_iterator(from.end()));
				from.erase(from.begin() + first, from.end());
			};
			move_tail(clean, other.clean);
			move_tail(noisy, other.noisy);
			move_tail(names, other.names);
			return other;
		}
};

/**
 * Cuts random `patch` x `patch` crops (with random flips and rotations) out of
 * an ImageSet and returns them as `[batch, patch, patch, 3]` tensors (noisy
 * input, clean target). An epoch is `batches_per_epoch` batches. The
 * validation batch is a fixed set of center crops with fixed noise.
 */
class DenoiseLoader : public DataLoader {
		const ImageSet &train, &val;
		size_t patch, batches_per_epoch, batch_no = 0;
		GaussianNoise noise;
		std::mt19937 rng;
		FGraphNode *val_in = nullptr, *val_out = nullptr;

		/** crop at (y, x) with one of the 8 dihedral transformations */
		static void crop(const Image &img, size_t y, size_t x, size_t size,
						 int transform, float *dst) {
			for (size_t i = 0; i < size; i++)
				for (size_t j = 0; j < size; j++) {
					size_t a = i, b = j;
					if (transform & 1)
						a = size - 1 - a;
					if (transform & 2)
						b = size - 1 - b;
					if (transform & 4)
						std::swap(a, b);
					for (size_t c = 0; c < 3; c++)
						dst[(i * size + j) * 3 + c] = img.at(y + a, x + b, c);
				}
		}
		std::pair<FGraphNode *, FGraphNode *>
		make_batch(const ImageSet &set, size_t count, bool random,
				   std::mt19937 &gen) {
			const size_t per = patch * patch * 3;
			std::vector<float> in(count * per), out(count * per);
			for (size_t b = 0; b < count; b++) {
				const size_t idx = random
									   ? gen() % set.clean.size()
									   : b % set.clean.size();
				const Image &c = set.clean[idx];
				size_t y = (c.h - patch) / 2, x = (c.w - patch) / 2;
				int transform = 0;
				if (random) {
					y = gen() % (c.h - patch + 1);
					x = gen() % (c.w - patch + 1);
					transform = gen() % 8;
				}
				crop(c, y, x, patch, transform, &out[b * per]);
				if (set.paired())
					crop(set.noisy[idx], y, x, patch, transform, &in[b * per]);
				else {
					std::vector<float> p(out.begin() + b * per,
										 out.begin() + (b + 1) * per);
					noise.apply(p, gen);
					std::copy(p.begin(), p.end(), in.begin() + b * per);
				}
			}
			const size_t shape[] = {count, patch, patch, 3};
			return {fCreateGraph(in.data(), in.size(), F_FLOAT32, shape, 4),
					fCreateGraph(out.data(), out.size(), F_FLOAT32, shape, 4)};
		}

	public:
		DenoiseLoader(const ImageSet &train, const ImageSet &val,
					  size_t batch_size, size_t patch, size_t batches_per_epoch,
					  GaussianNoise noise, size_t val_samples,
					  unsigned int seed = 42)
			: DataLoader(batch_size), train(train), val(val), patch(patch),
			  batches_per_epoch(batches_per_epoch), noise(noise), rng(seed) {
			for (const ImageSet *set : {&train, &val})
				for (const Image &img : set->clean)
					if (img.h < patch || img.w < patch)
						throw std::runtime_error(
							"image smaller than the patch size");
			std::mt19937 fixed(seed + 1);
			std::tie(val_in, val_out) =
				make_batch(val, val_samples, false, fixed);
			val_in->reference_counter++;
			val_out->reference_counter++;
		}
		~DenoiseLoader() {
			for (FGraphNode *n : {val_in, val_out}) {
				n->reference_counter--;
				fFreeGraph(n);
			}
		}
		std::pair<std::vector<FGraphNode *>, std::vector<FGraphNode *>>
		next_batch() override {
			batch_no++;
			auto [in, out] = make_batch(train, batch_size, true, rng);
			return {{in}, {out}};
		}
		size_t remaining_for_epoch() override {
			if (batch_no >= batches_per_epoch) {
				batch_no = 0;
				return 0;
			}
			return (batches_per_epoch - batch_no) * batch_size;
		}
		std::pair<std::vector<FGraphNode *>, std::vector<FGraphNode *>>
		validation_batch() override {
			return {{val_in}, {val_out}};
		}
		std::pair<std::vector<FGraphNode *>, std::vector<FGraphNode *>>
		testing_data() override {
			return validation_batch();
		}
		size_t total_batches() const override { return batches_per_epoch; }
};
#endif
