#include "../layers.hpp"
#include "flint.h"
#include <array>
#include <string>
int Flatten::flatten_no = 0;
int PixelShuffle::shuffle_no = 0;
void Flatten::forward() {
#ifdef FLINT_DEBUG
	if (incoming.size() != 1)
		flogging(F_ERROR, "Flatten expects exactly one input layer, not " +
							  std::to_string(incoming.size()));
	if (incoming[0]->output.size() != 1)
		flogging(F_ERROR,
				 "Flatten expects exactly one input, previous layer gave " +
					 std::to_string(incoming[0]->output.size()));
#endif
	// keep first dimension by reshaping
	using namespace std;
	FGraphNode *in = incoming[0]->output[0];
	// flatten channel major like ONNX does, so that the weights of a following
	// dense layer mean the same in both layouts. Without spatial extent both
	// orders are the same.
	const int dims = in->operation.dimensions;
	size_t spatial = 1;
	for (int i = 1; i < dims - 1; i++)
		spatial *= in->operation.shape[i];
	if (dims > 2 && spatial > 1) {
		vector<int> channels_first(dims);
		channels_first[0] = 0;
		channels_first[1] = dims - 1;
		for (int i = 2; i < dims; i++)
			channels_first[i] = i - 1;
		in = ftranspose(in, channels_first.data());
	}
	array<size_t, 2> flattened_shape;
	flattened_shape[0] = in->operation.shape[0];
	flattened_shape[1] = 1;
	for (int i = 1; i < in->operation.dimensions; i++)
		flattened_shape[1] *= in->operation.shape[i];
	output[0] = freshape(in, flattened_shape.data(), 2);
}
void PixelShuffle::forward() {
#ifdef FLINT_DEBUG
	if (incoming.size() != 1 || incoming[0]->output.size() != 1)
		flogging(F_ERROR, "PixelShuffle expects exactly one input");
#endif
	FGraphNode *in = incoming[0]->output[0];
	if (in->operation.dimensions != 4 ||
		in->operation.shape[3] % (factor * factor) != 0)
		flogging(F_ERROR, "PixelShuffle expects a [batch, h, w, c * f * f] "
						  "input");
	const size_t b = in->operation.shape[0], h = in->operation.shape[1],
				 w = in->operation.shape[2],
				 c = in->operation.shape[3] / (factor * factor);
	// [b, h, w, c, i, j] -> [b, h, i, w, j, c] -> [b, h * f, w * f, c]
	const size_t split[] = {b, h, w, c, factor, factor};
	int perm[] = {0, 1, 4, 2, 5, 3};
	const size_t merged[] = {b, h * factor, w * factor, c};
	output[0] =
		freshape(ftranspose(freshape(in, split, 6), perm), merged, 4);
}
