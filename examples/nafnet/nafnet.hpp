/* NAFNet ("Simple Baselines for Image Restoration", Chen et al. 2022) built
 * from the layers of the Flint deep learning library. Images are channels
 * last ([batch, h, w, 3], values in [0, 1]). */
#ifndef FLINT_EXAMPLE_NAFNET
#define FLINT_EXAMPLE_NAFNET
#include "../../src/dl/model.hpp"
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

struct NAFNetConfig {
		/** channels of the first level, doubled at every downsampling */
		size_t width = 16;
		/** NAFBlocks per encoder level (the number of entries is the number of
		 * levels, every level halves the resolution) */
		std::vector<size_t> enc_blocks = {1, 1, 1, 1};
		/** NAFBlocks at the lowest resolution */
		size_t middle_blocks = 1;
		/** NAFBlocks per decoder level (same number of entries as
		 * `enc_blocks`, ordered from the lowest resolution upwards) */
		std::vector<size_t> dec_blocks = {1, 1, 1, 1};

		/** height and width of the input have to be a multiple of this */
		size_t multiple() const { return size_t(1) << enc_blocks.size(); }

		static NAFNetConfig preset(const std::string &name) {
			NAFNetConfig c;
			if (name == "tiny") {
				c.width = 16;
			} else if (name == "small") {
				c.width = 32;
			} else if (name == "sidd32") { // NAFNet-SIDD-width32 of the paper
				c.width = 32;
				c.enc_blocks = {2, 2, 4, 8};
				c.middle_blocks = 12;
				c.dec_blocks = {2, 2, 2, 2};
			} else if (name == "sidd64") { // NAFNet-SIDD-width64 of the paper
				c = preset("sidd32");
				c.width = 64;
			} else
				throw std::runtime_error("unknown preset " + name +
										 " (tiny, small, sidd32, sidd64)");
			return c;
		}
		std::string to_string() const {
			std::ostringstream s;
			s << "width " << width << "\nenc";
			for (size_t b : enc_blocks)
				s << " " << b;
			s << "\nmiddle " << middle_blocks << "\ndec";
			for (size_t b : dec_blocks)
				s << " " << b;
			s << "\n";
			return s.str();
		}
		static NAFNetConfig parse(const std::string &text) {
			NAFNetConfig c;
			std::istringstream lines(text);
			std::string line;
			while (std::getline(lines, line)) {
				std::istringstream words(line);
				std::string key;
				words >> key;
				std::vector<size_t> values;
				size_t v;
				while (words >> v)
					values.push_back(v);
				if (key.empty())
					continue;
				if (values.empty())
					throw std::runtime_error("no value for " + key);
				if (key == "width")
					c.width = values[0];
				else if (key == "enc")
					c.enc_blocks = values;
				else if (key == "middle")
					c.middle_blocks = values[0];
				else if (key == "dec")
					c.dec_blocks = values;
				else
					throw std::runtime_error("unknown key " + key);
			}
			if (c.enc_blocks.size() != c.dec_blocks.size())
				throw std::runtime_error("enc and dec need as many levels");
			return c;
		}
		/** the configuration is stored next to the weights */
		void save(const std::string &weights_path) const {
			std::ofstream(weights_path + ".cfg") << to_string();
		}
		static NAFNetConfig load(const std::string &weights_path) {
			std::ifstream in(weights_path + ".cfg");
			if (!in)
				throw std::runtime_error("missing " + weights_path + ".cfg");
			std::stringstream text;
			text << in.rdbuf();
			return parse(text.str());
		}
};

namespace nafnet {
using namespace FlintDL;

/** kxk convolution with "same" padding (k odd) or a valid one (k even) */
inline LayerGraph *conv(LayerGraph *in, size_t in_channels, size_t filters,
						size_t k, unsigned int stride = 1,
						bool use_bias = true) {
	Conv2DOptions opt;
	opt.stride = {stride, stride};
	opt.padding_mode = k % 2 ? PaddingMode::Same : PaddingMode::Valid;
	opt.use_bias = use_bias;
	// PyTorch's default init (like the reference implementation), Glorot
	// makes the first Adam steps collapse
	opt.kernel_initializer = InitializerKind::FanInUniform;
	return connect(conv2d(filters, {k, k}, in_channels, opt), in);
}

/** One NAFBlock with `c` channels (DW expansion 2, FFN expansion 2) */
inline LayerGraph *naf_block(LayerGraph *inp, size_t c) {
	// spatial mixing: LN -> 1x1 (2c) -> dw 3x3 -> gate (c) -> SCA -> 1x1
	LayerGraph *x = connect(layer_norm(c), inp);
	x = conv(x, c, 2 * c, 1);
	Conv2DOptions dw;
	dw.padding_mode = PaddingMode::Same;
	dw.kernel_initializer = InitializerKind::FanInUniform;
	x = connect(depthwise_conv2d(2 * c, {3, 3}, dw), x);
	x = new SimpleGate(x);
	// simplified channel attention: x * conv1x1(avgpool(x))
	LayerGraph *attention = conv(new GlobalAvgPool(x), c, c, 1);
	x = new Mul(x, attention);
	x = conv(x, c, c, 1);
	// residual with a learned per channel scale (beta), starts at 0 so the
	// block starts as the identity
	LayerGraph *y = new Add(inp, channel_scale(x, c, 0.0f));
	// channel mixing: LN -> 1x1 (2c) -> gate (c) -> 1x1
	x = connect(layer_norm(c), y);
	x = conv(x, c, 2 * c, 1);
	x = new SimpleGate(x);
	x = conv(x, c, c, 1);
	return new Add(y, channel_scale(x, c, 0.0f)); // gamma
}

/** Builds the U-shaped NAFNet. Predicts the residual, i.e. the output is
 * `input + net(input)`. */
inline GraphModel *build(const NAFNetConfig &cfg) {
	if (cfg.enc_blocks.size() != cfg.dec_blocks.size())
		throw std::runtime_error("encoder and decoder need as many levels");
	InputNode *in = new InputNode();
	size_t c = cfg.width;
	LayerGraph *x = conv(in, 3, c, 3);
	std::vector<LayerGraph *> skips;
	for (size_t blocks : cfg.enc_blocks) {
		for (size_t i = 0; i < blocks; i++)
			x = naf_block(x, c);
		skips.push_back(x);
		x = conv(x, c, 2 * c, 2, 2); // downsampling 2x2, stride 2
		c *= 2;
	}
	for (size_t i = 0; i < cfg.middle_blocks; i++)
		x = naf_block(x, c);
	for (size_t blocks : cfg.dec_blocks) {
		// upsampling: 1x1 conv to 2c, pixel shuffle to c / 2
		x = new PixelShuffle(conv(x, c, 2 * c, 1, 1, false), 2);
		c /= 2;
		x = new Add(x, skips.back());
		skips.pop_back();
		for (size_t i = 0; i < blocks; i++)
			x = naf_block(x, c);
	}
	x = conv(x, c, 3, 3);
	return GraphModel::from_output(new Add(x, in));
}
} // namespace nafnet
#endif
