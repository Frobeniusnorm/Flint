#include "../layers.hpp"
#include "flint.h"
#include <limits>
//
int BatchNorm::bnorm_no = 0;
int LayerNorm::lnorm_no = 0;
//
void BatchNorm::forward() {
#ifdef FLINT_DEBUG
	if (incoming.size() != 5 || incoming[0]->output.size() != 1 ||
		incoming[1]->output.size() != 1 || incoming[2]->output.size() != 1)
		flogging(F_ERROR, "BatchNorm expects an image, a gamma, a beta, the "
						  "running mean and the running variance"
						  "parameter as inputs");
#endif
	FGraphNode *x = incoming[0]->output[0];
	FGraphNode *gamma = incoming[1]->output[0];
	FGraphNode *beta = incoming[2]->output[0];
	FGraphNode *mean_running =
		incoming.size() <= 3 ? nullptr : incoming[3]->output[0];
	FGraphNode *var_running =
		incoming.size() <= 3 ? nullptr : incoming[4]->output[0];
	// channels are the last dimension, so the statistics and parameters of
	// each channel broadcast along it
	FGraphNode *tx = x;
	// calculate mean and std var
	if (training && mean_running) {
		// mean and var for all except for the channels
		FGraphNode *mean = tx;
		while (mean->operation.dimensions > 1)
			mean = fdiv_ci(freduce_sum(mean, 0),
						   (unsigned int)mean->operation.shape[0]);
		FGraphNode *var = fsub_g(tx, mean);
		while (var->operation.dimensions > 1)
			var = fdiv_ci(freduce_sum(var, 0),
						  (unsigned int)var->operation.shape[0]);
		mean_running =
			fadd_g(fmul_cf(mean_running, alpha), fmul_cf(mean, 1 - alpha));
		var_running =
			fadd_g(fmul_cf(var_running, alpha), fmul_cf(var, 1 - alpha));
		Variable *node_mean = dynamic_cast<Variable *>(incoming[3]);
		Variable *node_var = dynamic_cast<Variable *>(incoming[4]);
		fExecuteGraph(mean_running);
		fExecuteGraph(var_running);
		node_mean->node->reference_counter--;
		node_var->node->reference_counter--;
		fFreeGraph(node_mean->node);
		fFreeGraph(node_var->node);
		node_mean->node = mean_running;
		node_var->node = var_running;
	}
	if (!mean_running) {
		FGraphNode *mean = tx;
		while (mean->operation.dimensions > 1)
			mean = fdiv_ci(freduce_sum(mean, 0),
						   (unsigned int)mean->operation.shape[0]);
		FGraphNode *var = fsub_g(tx, mean);
		while (var->operation.dimensions > 1)
			var = fdiv_ci(freduce_sum(var, 0),
						  (unsigned int)var->operation.shape[0]);
		incoming.push_back(new Variable(mean));
		incoming.push_back(new Variable(var));
		mean_running = mean;
		var_running = var;
	}
	FGraphNode *y = fadd_g(
		fmul_g(gamma,
			   fdiv_g(fsub_g(tx, mean_running),
					  fsqrt_g(fadd_cf(var_running,
									  std::numeric_limits<float>::epsilon())))),
		beta);
	output[0] = y;
};
//
int Dropout::drop_no = 0;
//
void Dropout::forward() {
#ifdef FLINT_DEBUG
	if (incoming.size() != 1 && incoming.size() != 2)
		flogging(F_ERROR,
				 "Dropout needs either one input, or two where the first is the"
				 "input tensor and the second is the probability");
#endif
	FGraphNode *in = incoming[0]->output[0];
	if (training) {
		float p = 0.5f;
		if (incoming.size() == 2) {
			FGraphNode *pnode = incoming[1]->output[0];
			FResultData *p_result = fCalculateResult(pnode)->result_data;
			switch (pnode->operation.data_type) {
			case F_FLOAT32:
				p = *(float *)p_result->data;
				break;
			case F_FLOAT64:
				p = (float)*(double *)p_result->data;
				break;
			case F_INT32:
				p = (float)*(int *)p_result->data;
				break;
			case F_INT64:
				p = (float)*(long *)p_result->data;
				break;
			default:
				flogging(F_ERROR, "Illegal type of p-variable for Dropout");
				return;
			}
		}
		output[0] = fdropout(in, p);
	} else {
		output[0] = in;
	}
}
void LayerNorm::forward() {
#ifdef FLINT_DEBUG
	if (incoming.size() != 3 || incoming[0]->output.size() != 1 ||
		incoming[1]->output.size() != 1 || incoming[2]->output.size() != 1)
		flogging(F_ERROR,
				 "LayerNorm expects an input, a gamma and a beta as inputs");
#endif
	FGraphNode *x = incoming[0]->output[0];
	FGraphNode *gamma = incoming[1]->output[0];
	FGraphNode *beta = incoming[2]->output[0];
	const int last = x->operation.dimensions - 1;
	const unsigned int channels = x->operation.shape[last];
	// statistics per position over the channels
	FGraphNode *mean = fdiv_cf(freduce_sum(x, last), (float)channels);
	FGraphNode *centered = fsub_g(x, fexpand(mean, last, channels));
	FGraphNode *var =
		fdiv_cf(freduce_sum(fmul_g(centered, centered), last), (float)channels);
	FGraphNode *rstd = fdiv_icf(1.0f, fsqrt_g(fadd_cf(var, epsilon)));
	FGraphNode *normalized = fmul_g(centered, fexpand(rstd, last, channels));
	output[0] = fadd_g(fmul_g(normalized, gamma), beta);
}
