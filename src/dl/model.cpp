#include "model.hpp"
#include "../backend_ocl/comp.hpp"
#include "flint.h"
#include "layers.hpp"
#include "onnx.proto3.pb.h"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <list>
#include <set>
// // //
// static data
// // //
int Variable::variable_no = 0;
int InputNode::data_no = 0;
// // //
// implementations
// // //
/** Flint stores convolution kernels as [filters, spatial..., channels], ONNX
 * as [filters, channels, spatial...] */
static FGraphNode *convert_kernel(FGraphNode *kernel, bool to_onnx) {
	const int dims = kernel->operation.dimensions;
	std::vector<int> transposition(dims);
	transposition[0] = 0;
	if (to_onnx) {
		transposition[1] = dims - 1;
		for (int i = 2; i < dims; i++)
			transposition[i] = i - 1;
	} else {
		for (int i = 1; i < dims - 1; i++)
			transposition[i] = i + 1;
		transposition[dims - 1] = 1;
	}
	return ftranspose(kernel, transposition.data());
}
static bool is_convolution_kernel(const Variable *var) {
	for (const LayerGraph *out : var->outgoing)
		if (const Convolve *conv = dynamic_cast<const Convolve *>(out))
			if (conv->incoming.size() > 1 && conv->incoming[1] == var)
				return true;
	return false;
}
GraphModel *GraphModel::load_model(std::string path) {
	using namespace std;
	ifstream input(path, std::ios::ate | std::ios::binary);
	streamsize size = input.tellg();
	input.seekg(0, ios::beg);

	vector<char> buffer(size);
	input.read(buffer.data(), size);

	onnx::ModelProto model;
	model.ParseFromArray(buffer.data(), size);
	auto graph = model.graph();
	auto nodes = graph.node();
	unordered_map<string, LayerGraph *> layers;
	vector<Variable *> weights;
	// parse the weights
	for (auto &init : graph.initializer()) {
		// parse total size
		size_t num_entries = 1;
		for (int d : init.dims()) {
			num_entries *= d;
		}
		FType type;
		const void *data = nullptr;
		switch (init.data_type()) {
		case onnx::TensorProto_DataType::TensorProto_DataType_FLOAT: {
			type = F_FLOAT32;
			data = (void *)init.float_data().data();
			break;
		}
		case onnx::TensorProto_DataType::TensorProto_DataType_DOUBLE: {
			type = F_FLOAT64;
			data = (void *)init.double_data().data();
			break;
		}
		case onnx::TensorProto_DataType::TensorProto_DataType_INT32: {
			type = F_INT32;
			data = (void *)init.int32_data().data();
			break;
		}
		case onnx::TensorProto_DataType::TensorProto_DataType_INT64: {
			type = F_INT64;
			data = (void *)init.int64_data().data();
			break;
		}
		default:
			flogging(F_ERROR, "Unknown type: " + to_string(init.data_type()));
		}
		if (!data)
			data = init.raw_data().data();
		Variable *var = new Variable(fCreateGraph(
			data, num_entries, type, (const unsigned long *)init.dims().data(),
			init.dims().size()));
		layers.insert({init.name(), var});
		weights.push_back(var);
	}
	for (auto node : nodes) {
		LayerGraph *x;
		if (node.op_type() == "Conv") {
			vector<unsigned int> stride, padding;
			for (int i = 0; i < node.attribute_size(); i++) {
				auto &attr = node.attribute(i);
				if (attr.name() == "pads") {
					padding = vector<unsigned int>(attr.ints_size());
					for (int j = 0; j < attr.ints_size(); j++)
						padding[j] = attr.ints()[j];
				} else if (attr.name() == "strides") {
					stride = vector<unsigned int>(attr.ints_size());
					for (int j = 0; j < attr.ints_size(); j++)
						stride[j] = attr.ints()[j];
				}
			}
			x = new Convolve(stride, padding);
		} else if (node.op_type() == "Relu") {
			x = new Relu();
		} else if (node.op_type() == "BatchNormalization") {
			x = new BatchNorm();
		} else if (node.op_type() == "Add") {
			x = new Add();
		} else if (node.op_type() == "GlobalAveragePool") {
			x = new GlobalAvgPool();
		} else if (node.op_type() == "MaxPool") {
			vector<unsigned int> stride, padding;
			vector<size_t> kernel_shape;
			for (int i = 0; i < node.attribute_size(); i++) {
				auto &attr = node.attribute(i);
				if (attr.name() == "pads") {
					padding = vector<unsigned int>(attr.ints_size());
					for (int j = 0; j < attr.ints_size(); j++)
						padding[j] = attr.ints()[j];
				} else if (attr.name() == "strides") {
					stride = vector<unsigned int>(attr.ints_size());
					for (int j = 0; j < attr.ints_size(); j++)
						stride[j] = attr.ints()[j];
				} else if (attr.name() == "kernel_shape") {
					kernel_shape = vector<size_t>(attr.ints_size());
					for (int j = 0; j < attr.ints_size(); j++)
						kernel_shape[j] = attr.ints()[j];
				}
			}
			x = new MaxPool(kernel_shape, stride, padding);
		} else if (node.op_type() == "Flatten") {
			x = new Flatten();
		} else if (node.op_type() == "Gemm") {
			Connected *conn = new Connected();
			for (int i = 0; i < node.attribute_size(); i++) {
				auto &attr = node.attribute(i);
				if (attr.name() == "transA") {
					if (attr.i() == 1) {
						conn->transposeA = true;
					}
				} else if (attr.name() == "transB") {
					if (attr.i() == 1) {
						conn->transposeB = true;
					}
				}
			}
			x = conn;
		} else if (node.op_type() == "Softmax") {
			Softmax *soft = new Softmax();
			for (int i = 0; i < node.attribute_size(); i++) {
				auto &attr = node.attribute(i);
				if (attr.name() == "axis") {
					soft->axis = attr.i();
				}
			}
			x = soft;
		} else
			flogging(F_ERROR, "Unknown Operation " + node.op_type());
		x->name = node.name();
		layers.insert({node.name(), x});
	}
	// process edges between layers
	for (auto node : nodes) {
		LayerGraph *x = layers[node.name()];
		for (int i = 0; i < node.input_size(); i++) {
			const auto &in = node.input(i);
			if (layers.contains(in)) {
				LayerGraph *conn = layers[in];
				x->incoming.push_back(conn);
				conn->outgoing.push_back(x);
			} else if (in == "data") {
				auto inn = new InputNode();
				layers.insert({"data", inn});
				x->incoming.push_back(inn);
				inn->outgoing.push_back(x);
			} else
				flogging(F_WARNING, "Unknown input: " + in);
		}
	}
	// kernels are converted once into the layout they are stored in
	for (Variable *var : weights)
		if (is_convolution_kernel(var)) {
			FGraphNode *onnx_order = var->node;
			FGraphNode *kernel =
				fExecuteGraph(convert_kernel(onnx_order, false));
			onnx_order->reference_counter--;
			var->node = fOptimizeMemory(kernel);
			var->node->reference_counter++;
		}
	// retreive input and output names
	GraphModel *res = new GraphModel();
	res->input = vector<InputNode *>(graph.input_size());
	for (int i = 0; i < graph.input_size(); i++) {
		if (!layers.contains(graph.input(i).name()))
			flogging(F_ERROR, "Unknown layer: " + graph.input(i).name());
		if (InputNode *in =
				dynamic_cast<InputNode *>(layers[graph.input(i).name()])) {
			res->input[i] = in;
		} else {
			res->input[i] = new InputNode();
			res->input[i]->outgoing.push_back(layers[graph.input(i).name()]);
		}
	}
	res->output = vector<LayerGraph *>(graph.output_size());
	for (int i = 0; i < graph.output_size(); i++) {
		if (!layers.contains(graph.output(i).name()))
			flogging(F_WARNING, "Unknown layer: " + graph.output(i).name());
		res->output[i] = layers[graph.output(i).name()];
	}
	res->weights = weights;
	return res;
}
std::string GraphModel::serialize_onnx() {
	using namespace onnx;
	ModelProto model;
	GraphProto *graph = model.mutable_graph();
	for (InputNode *in : this->input) {
		auto onnx_in = graph->add_input();
		onnx_in->set_name(in->name);
	}
	int variable = 0;
	for (Variable *w : weights) {
		FGraphNode *node = w->node;
		const bool kernel = is_convolution_kernel(w);
		if (kernel)
			node = convert_kernel(node, true);
		fExecuteGraph(node);
		fSyncMemory(node);
		FResultData *data = node->result_data;
		TensorProto &proto = *graph->add_initializer();
		proto.set_name(w->name);
		for (int i = 0; i < node->operation.dimensions; i++)
			proto.add_dims(node->operation.shape[i]);
		switch (node->operation.data_type) {
		case F_INT32:
			proto.set_data_type(
				onnx::TensorProto_DataType::TensorProto_DataType_INT32);
			proto.set_raw_data(data->data, sizeof(int) * data->num_entries);
			break;
		case F_INT64:
			proto.set_data_type(
				onnx::TensorProto_DataType::TensorProto_DataType_INT64);
			proto.set_raw_data(data->data, sizeof(long) * data->num_entries);
			break;
		case F_FLOAT32:
			proto.set_data_type(
				onnx::TensorProto_DataType::TensorProto_DataType_FLOAT);
			proto.set_raw_data(data->data, sizeof(float) * data->num_entries);
			break;
		case F_FLOAT64:
			proto.set_data_type(
				onnx::TensorProto_DataType::TensorProto_DataType_DOUBLE);
			proto.set_raw_data(data->data, sizeof(double) * data->num_entries);
			break;
		}
		if (kernel)
			fFreeGraph(node);
	}
	{
		using namespace std;
		list<LayerGraph *> todo;
		set<LayerGraph *> visited;
		todo.insert(todo.end(), input.begin(), input.end());
		while (!todo.empty()) {
			LayerGraph *curr = todo.front();
			visited.insert(curr);
			todo.pop_front();
			if (!dynamic_cast<InputNode *>(curr) &&
				!dynamic_cast<Variable *>(curr)) {
				onnx::NodeProto *node = graph->add_node();
				curr->deserialize_to_onnx(node);
				node->set_name(curr->name);
				for (LayerGraph *in : curr->incoming)
					node->add_input(in->name);
				node->add_output(curr->name);
			}
			for (LayerGraph *layer : curr->outgoing) {
				if (!visited.contains(layer)) {
					auto ex = std::find(todo.begin(), todo.end(), layer);
					if (ex != todo.end())
						todo.erase(ex);
					todo.push_back(layer);
				}
			}
		}
	}
	graph->set_name("flint_graph");
	for (LayerGraph *out : this->output) {
		auto onnx_out = graph->add_output();
		onnx_out->set_name(out->name);
	}
	return model.SerializeAsString();
}

FGraphNode *GraphModel::operator()(
	FGraphNode *in,
	std::optional<std::reference_wrapper<std::map<LayerGraph *, long>>>
		time_per_layer) {
	return this->operator()(std::vector{in}, time_per_layer)[0];
}
/** Appends `layer` and everything it depends on to `order` so that every
 * layer comes after its inputs (depth first post-order, every layer once). */
static void topological_order(LayerGraph *layer,
							  std::set<LayerGraph *> &visited,
							  std::vector<LayerGraph *> &order) {
	// iterative, deep models would overflow the stack otherwise
	std::vector<std::pair<LayerGraph *, size_t>> stack;
	if (!layer || !visited.insert(layer).second)
		return;
	stack.push_back({layer, 0});
	while (!stack.empty()) {
		auto &[curr, next_input] = stack.back();
		if (next_input < curr->incoming.size()) {
			LayerGraph *in = curr->incoming[next_input++];
			if (in && visited.insert(in).second)
				stack.push_back({in, 0});
			continue;
		}
		order.push_back(curr);
		stack.pop_back();
	}
}
std::vector<FGraphNode *> GraphModel::operator()(
	std::vector<FGraphNode *> in,
	std::optional<std::reference_wrapper<std::map<LayerGraph *, long>>>
		time_per_layer) {
	using namespace std;
	set<LayerGraph *> ready;
	for (int i = 0; i < in.size(); i++) {
		InputNode *inp = input[i];
		inp->nodes.clear();
		inp->nodes.push_back(in[i]);
		inp->forward();
		ready.insert(inp);
	}
	for (Variable *v : weights) {
		v->forward();
		ready.insert(v);
	}
	// every layer runs once, after all of its inputs
	set<LayerGraph *> visited;
	vector<LayerGraph *> order;
	for (LayerGraph *out : output)
		topological_order(out, visited, order);
	for (LayerGraph *curr : order) {
		if (ready.contains(curr))
			continue;
		if (time_per_layer.has_value()) {
			auto &layer_timings = time_per_layer->get();
			const auto layer_start = std::chrono::steady_clock::now();
			curr->forward();
			OCLCompilerThread::memory_barrier();
			const auto layer_end = std::chrono::steady_clock::now();
			const long elapsed_ns =
				std::chrono::duration_cast<std::chrono::nanoseconds>(
					layer_end - layer_start)
					.count();
			layer_timings[curr] += elapsed_ns;
		} else {
			curr->forward();
			OCLCompilerThread::memory_barrier();
		}
		if (std::find(output.begin(), output.end(), curr) != output.end()) {
			for (FGraphNode *out : curr->output) {
				out->reference_counter++;
			}
		}
	}
	vector<FGraphNode *> outputs;
	for (LayerGraph *outg : output) {
		outputs.insert(outputs.begin(), outg->output.begin(),
					   outg->output.end());
		for (FGraphNode *out : outg->output)
			out->reference_counter--;
	}
	return outputs;
}
GraphModel *GraphModel::sequential(std::vector<LayerGraph *> list) {
	GraphModel *model = new GraphModel();
	model->input = {new InputNode()};
	LayerGraph *prev = model->input[0];
	std::set<Variable *> seen_weights;
	for (LayerGraph *node : list) {
		prev->outgoing.push_back(node);
		node->incoming.insert(node->incoming.begin(), prev);
		for (LayerGraph *in_node : node->incoming) {
			if (Variable *w = dynamic_cast<Variable *>(in_node)) {
				if (seen_weights.insert(w).second) {
					model->weights.push_back(w);
				}
			}
		}
		prev = node;
	}
	model->output = {prev};
	return model;
}
GraphModel *GraphModel::from_output(LayerGraph *output) {
	GraphModel *model = new GraphModel();
	model->output = {output};
	// iterate and find all inputs and weights
	using namespace std;
	list<LayerGraph *> todo;
	set<LayerGraph *> visited;
	todo.push_back(output);
	while (!todo.empty()) {
		LayerGraph *curr = todo.front();
		todo.pop_front();
		if (Variable *v = dynamic_cast<Variable *>(curr)) {
			model->weights.push_back(v);
		}
		if (InputNode *i = dynamic_cast<InputNode *>(curr)) {
			model->input.push_back(i);
		}
		for (LayerGraph *n : curr->incoming) {
			if (visited.insert(n).second) {
				todo.push_back(n);
			}
		}
	}
	return model;
}
std::vector<std::vector<size_t>>
GraphModel::shape_interference(std::vector<std::vector<size_t>> input_shapes) {
	using namespace std;

	list<LayerGraph *> todo;
	set<LayerGraph *> visited;
	unordered_map<LayerGraph *, vector<vector<size_t>>> outputs;
	int input_idx = 0;
	// input nodes propagate input_shapes
	for (int i = 0; i < input.size(); i++) {
		InputNode *inp = input[i];
		inp->nodes.clear();
		const size_t num_inputs = inp->output.size();
		for (int j = 0; j < num_inputs; j++)
			outputs[inp].push_back(input_shapes[input_idx++]);
		todo.insert(todo.begin(), inp->outgoing.begin(), inp->outgoing.end());
		visited.insert(inp);
	}
	// weights propagate their shape

	for (Variable *v : weights) {
		vector<size_t> v_shape(v->node->operation.shape,
							   v->node->operation.shape +
								   v->node->operation.dimensions);
		outputs[v].push_back(v_shape);
		visited.insert(v);
	}
	// iterate through graph bfs
	vector<vector<size_t>> model_output_shapes;
	while (!todo.empty()) {
		LayerGraph *curr = todo.front();
		todo.pop_front();
		// check if previous layers have been visited
		bool all_run = true;
		for (LayerGraph *in : curr->incoming) {
			if (!visited.contains(in)) {
				all_run = false;
				break;
			}
		}
		if (!all_run) {
			todo.push_back(curr);
			continue;
		}
		visited.insert(curr);
		// propagate input
		vector<vector<size_t>> input_shapes = {};
		for (LayerGraph *in : curr->incoming)
			input_shapes.insert(input_shapes.end(), outputs[in].begin(),
								outputs[in].end());

		vector<vector<size_t>> output_shapes =
			curr->propagate_shape(input_shapes);
		const size_t num_outputs = output_shapes.size();
		outputs.insert({curr, output_shapes});
		const bool is_output =
			std::find(output.begin(), output.end(), curr) != output.end();
		if (is_output)
			model_output_shapes.insert(model_output_shapes.end(),
									   output_shapes.begin(),
									   output_shapes.end());
		// debug
		for (LayerGraph *in_node : curr->incoming) {
			cout << "{";
			for (const vector<size_t> &in_shape : outputs[in_node]) {
				cout << "[";
				for (int i = 0; i < in_shape.size(); i++) {
					if (i)
						cout << ", ";
					cout << in_shape[i];
				}
				cout << "]";
			}
			cout << "} ";
		}
		cout << "-> " << curr->name << " ->";
		for (const vector<size_t> &out_shape : output_shapes) {
			cout << " [";
			for (int i = 0; i < out_shape.size(); i++) {
				if (i)
					cout << ", ";
				cout << out_shape[i];
			}
			cout << "]";
		}
		cout << endl;
		// add the children bfs
		for (LayerGraph *layer : curr->outgoing) {
			auto ex = std::find(todo.begin(), todo.end(), layer);
			if (ex != todo.end())
				todo.erase(ex);
			todo.push_back(layer);
		}
	}
	return model_output_shapes;
}
static const char WEIGHTS_MAGIC[4] = {'F', 'L', 'W', '1'};
bool GraphModel::save_weights(const std::string &path) {
	using namespace std;
	ofstream out(path, ios::binary | ios::trunc);
	if (!out)
		return false;
	out.write(WEIGHTS_MAGIC, sizeof(WEIGHTS_MAGIC));
	const uint64_t count = weights.size();
	out.write((const char *)&count, sizeof(count));
	for (Variable *w : weights) {
		size_t bytes = 0;
		char *data = fserialize(w->node, &bytes);
		if (!data)
			return false;
		const uint64_t size = bytes;
		out.write((const char *)&size, sizeof(size));
		out.write(data, bytes);
		free(data);
	}
	return (bool)out;
}
bool GraphModel::load_weights(const std::string &path) {
	using namespace std;
	ifstream in(path, ios::binary);
	char magic[4];
	uint64_t count = 0;
	if (!in.read(magic, sizeof(magic)) ||
		memcmp(magic, WEIGHTS_MAGIC, sizeof(magic)) != 0 ||
		!in.read((char *)&count, sizeof(count))) {
		flogging(F_WARNING, "Not a weight file: " + path);
		return false;
	}
	if (count != weights.size()) {
		flogging(F_WARNING, "Weight file has " + to_string(count) +
								" weights, the model " +
								to_string(weights.size()));
		return false;
	}
	vector<FGraphNode *> loaded;
	auto discard = [&]() {
		for (FGraphNode *node : loaded)
			fFreeGraph(node);
		return false;
	};
	for (Variable *w : weights) {
		uint64_t size = 0;
		if (!in.read((char *)&size, sizeof(size)))
			return discard();
		vector<char> data(size);
		if (!in.read(data.data(), size))
			return discard();
		FGraphNode *node = fdeserialize(data.data(), nullptr);
		if (!node)
			return discard();
		loaded.push_back(node);
		const FOperation &a = node->operation, &b = w->node->operation;
		if (a.dimensions != b.dimensions || a.data_type != b.data_type ||
			!equal(a.shape, a.shape + a.dimensions, b.shape)) {
			flogging(F_WARNING, "Shape of weight " + w->name +
									" does not match the weight file");
			return discard();
		}
	}
	for (size_t i = 0; i < weights.size(); i++) {
		Variable *w = weights[i];
		w->node->reference_counter--;
		fFreeGraph(w->node);
		w->node = loaded[i];
		w->node->reference_counter++;
	}
	return true;
}
size_t GraphModel::parameter_count() const {
	size_t total = 0;
	for (const Variable *w : weights) {
		size_t entries = 1;
		for (unsigned int i = 0; i < w->node->operation.dimensions; i++)
			entries *= w->node->operation.shape[i];
		total += entries;
	}
	return total;
}
