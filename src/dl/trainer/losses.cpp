#include "../trainer.hpp"
#include "flint.h"
#include <cmath>

FGraphNode *SampleLoss::sample_mean(FGraphNode *x) {
	size_t per_sample = 1;
	while (x->operation.dimensions > 1) {
		per_sample *= x->operation.shape[x->operation.dimensions - 1];
		x = freduce_sum(x, x->operation.dimensions - 1);
	}
	return fdiv_cf(x, (float)per_sample);
}
FGraphNode *MSELoss::calculate_loss(FGraphNode *actual, FGraphNode *expected) {
	FGraphNode *diff = fsub_g(actual, expected);
	const size_t batch = actual->operation.shape[0];
	return fdiv_cf(sample_mean(fmul_g(diff, diff)), (float)batch);
}
FGraphNode *CharbonnierLoss::calculate_loss(FGraphNode *actual,
											FGraphNode *expected) {
	FGraphNode *diff = fsub_g(actual, expected);
	const size_t batch = actual->operation.shape[0];
	FGraphNode *charbonnier =
		fsqrt_g(fadd_cf(fmul_g(diff, diff), epsilon * epsilon));
	return fdiv_cf(sample_mean(charbonnier), (float)batch);
}
FGraphNode *PSNRLoss::calculate_loss(FGraphNode *actual, FGraphNode *expected) {
	FGraphNode *diff = fsub_g(actual, expected);
	const size_t batch = actual->operation.shape[0];
	FGraphNode *mse = sample_mean(fmul_g(diff, diff));
	// 10 * log10(mse) averaged over the batch
	const float scale = 10.0f / std::log(10.0f) / batch;
	return fmul_cf(flog(fadd_cf(mse, 1e-8f)), scale);
}
