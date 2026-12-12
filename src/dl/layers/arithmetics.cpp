#include "../layers.hpp"
#include "flint.h"
#include <algorithm>
#include <vector>
// // //
// static data
// // //
int Add::add_no = 0;
int Connected::connected_no = 0;
int Mul::mul_no = 0;
int SimpleGate::gate_no = 0;
// // //
// implementations
// // //
void Add::forward() {
#ifdef FLINT_DEBUG
	if (!((incoming.size() == 1 && incoming[0]->output.size() == 2) ||
		  (incoming.size() == 2 && incoming[0]->output.size() == 1 &&
		   incoming[1]->output.size() == 1)))
		flogging(F_ERROR,
				 "Add expects exactly two inputs (either two layers with one "
				 "output each or one layer with two outputs)");
#endif
	if (incoming.size() == 2)
		output[0] = fadd(incoming[0]->output[0], incoming[1]->output[0]);
	else
		output[0] = fadd(incoming[0]->output[0], incoming[0]->output[1]);
}
static float diff(FGraphNode *a, FGraphNode *b) {

	// test if equal
	FGraphNode *diff = fabs_g(fsub(a, b));
	while (diff->operation.dimensions > 1)
		diff = fdiv_ci(freduce_sum(diff, 0), diff->operation.shape[0]);
	// to one element
	diff = fdiv_ci(freduce_sum(diff, 0), diff->operation.shape[0]);
	FResultData *res = fSyncMemory(fExecuteGraph(diff));
	float d = ((float *)res->data)[0];
	return d;
}
void Connected::forward() {
#ifdef FLINT_DEBUG
	if ((incoming.size() != 2 && incoming.size() != 3) ||
		incoming[0]->output.size() != 1 || incoming[1]->output.size() != 1 ||
		(incoming.size() == 3 && incoming[2]->output.size() != 1))
		flogging(
			F_ERROR,
			"Connected expects exactly two inputs, the input and the kernel");
#endif
	FGraphNode *img = incoming[0]->output[0];
	FGraphNode *kernel = incoming[1]->output[0];
	if (transposeA) {
		int transposition[img->operation.dimensions];
		for (int i = 0; i < img->operation.dimensions; i++)
			transposition[i] = i;
		transposition[img->operation.dimensions - 1] =
			img->operation.dimensions - 2;
		transposition[img->operation.dimensions - 2] =
			img->operation.dimensions - 1;
		img = ftranspose(img, transposition);
	}
	if (transposeB) {
		int transposition[img->operation.dimensions];
		for (int i = 0; i < img->operation.dimensions; i++)
			transposition[i] = i;
		transposition[img->operation.dimensions - 1] =
			img->operation.dimensions - 2;
		transposition[img->operation.dimensions - 2] =
			img->operation.dimensions - 1;
		kernel = ftranspose(kernel, transposition);
	}
	output[0] = fmatmul(img, kernel);
	if (incoming.size() == 3) {
		FGraphNode *bias = incoming[2]->output[0];
		if (bias->operation.dimensions == 2 && bias->operation.shape[0] == 1) {
			size_t bias_shape[] = {bias->operation.shape[1]};
			bias = freshape(bias, bias_shape, 1);
		}
		output[0] = fadd(output[0], bias);
	}
}
/** Broadcasts the dimensions of size 1 of `a` to the sizes in `target` (which
 * has the same number of dimensions). */
static FGraphNode *broadcast_singletons(FGraphNode *a, const size_t *target) {
	const int dims = a->operation.dimensions;
	std::vector<int> repetitions(dims, 0); // additional repetitions
	bool repeat = false;
	for (int i = 0; i < dims; i++)
		if (a->operation.shape[i] == 1 && target[i] != 1) {
			repetitions[i] = target[i] - 1;
			repeat = true;
		}
	return repeat ? frepeat(a, repetitions.data()) : a;
}
void Mul::forward() {
#ifdef FLINT_DEBUG
	if (incoming.size() != 2 || incoming[0]->output.size() != 1 ||
		incoming[1]->output.size() != 1)
		flogging(F_ERROR, "Mul expects exactly two inputs");
#endif
	FGraphNode *a = incoming[0]->output[0];
	FGraphNode *b = incoming[1]->output[0];
	if (a->operation.dimensions == b->operation.dimensions) {
		const int dims = a->operation.dimensions;
		std::vector<size_t> target(dims);
		for (int i = 0; i < dims; i++)
			target[i] = std::max(a->operation.shape[i], b->operation.shape[i]);
		a = broadcast_singletons(a, target.data());
		b = broadcast_singletons(b, target.data());
	}
	output[0] = fmul(a, b);
}
void SimpleGate::forward() {
#ifdef FLINT_DEBUG
	if (incoming.size() != 1 || incoming[0]->output.size() != 1)
		flogging(F_ERROR, "SimpleGate expects exactly one input");
#endif
	FGraphNode *in = incoming[0]->output[0];
	const int dims = in->operation.dimensions;
	const long half = in->operation.shape[dims - 1] / 2;
	std::vector<long> start(dims, 0), end(dims);
	for (int i = 0; i < dims; i++)
		end[i] = in->operation.shape[i];
	end[dims - 1] = half;
	FGraphNode *first = fslice(in, start.data(), end.data());
	start[dims - 1] = half;
	end[dims - 1] = 2 * half;
	FGraphNode *second = fslice(in, start.data(), end.data());
	output[0] = fmul(first, second);
}
