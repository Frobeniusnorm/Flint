#ifndef FLINT_DL_TRAINER
#define FLINT_DL_TRAINER

#include "model.hpp"
#include <atomic>
#include <condition_variable>
#include <flint/flint.h>
#include <limits>
#include <memory>
#include <mutex>
#include <netinet/in.h>
#include <optional>
#include <thread>
#include <unordered_map>
#include <vector>

/**
 * Information about the current training process, passed to MetricReporters.
 */
struct MetricInfo {
		/** The current batch (1-based). */
		int batch = 0;
		/** The current epoch (1-based). */
		int epoch = 0;
		/** The number of batches in this epoch. */
		size_t total_batches = 0;
		/** The number of epochs requested for this training run. */
		size_t total_epochs = 0;
		/** The error of the last batch. */
		double last_batch_error = 0.0;
		/** The average error of the epoch. */
		double last_epoch_error = 0.0;
		/** The validation error after the epoch. */
		double last_validation_error = 0.0;
		/** Time for gradient calculation for this batch in nanoseconds. */
		double gradient_time_ns = 0.0;
		/** Time per layer for this batch in nanoseconds. */
		std::vector<std::pair<std::string, double>> time_per_layer_ns;
};

/**
 * Control interface for the training process that can be used by reporters.
 */
struct ControlInformation {
		virtual ~ControlInformation() = default;
		virtual bool stop_signal() const = 0;
		virtual void set_stop_signal(bool stop) = 0;
		virtual bool profiling() const = 0;
		virtual void set_profiling(bool profiling) = 0;
};

/**
 * Thread-safe default implementation for ControlInformation.
 */
class ReporterControlInformation : public ControlInformation {
		std::atomic<bool> stop_signal_state = false;
		std::atomic<bool> profiling_state = false;

	public:
		ReporterControlInformation() = default;
		bool stop_signal() const override;
		void set_stop_signal(bool stop) override;
		bool profiling() const override;
		void set_profiling(bool profiling) override;
};

/**
 * Receives metrics during training and exposes control information.
 */
struct MetricReporter {
		MetricReporter();
		explicit MetricReporter(
			std::shared_ptr<ControlInformation> control_info);
		virtual ~MetricReporter() = default;
		/** Access to the mutable control information. */
		ControlInformation &control_information() const;
		virtual void report_batch(const MetricInfo &info) = 0;
		virtual void report_epoch(const MetricInfo &info) = 0;
		virtual void report_finished() {}
		/**
		 * Receives a description of the model (layer overview, loss,
		 * optimizer).
		 */
		virtual void
		model_description(std::vector<std::string> layer_names,
						  std::vector<std::string> layer_descriptions,
						  std::vector<size_t> number_parameters,
						  std::string loss_fct, std::string optimizer_name,
						  std::string optimizer_desc);

	protected:
		std::shared_ptr<ControlInformation> control_info;
		std::vector<std::string> layer_names;
		std::vector<std::string> layer_descriptions;
		std::vector<size_t> number_parameters;
		std::string loss_fct, optimizer_name, optimizer_desc;
};

/**
 * Default reporter that prints to stdout.
 */
class CLIReporter : public MetricReporter {
		bool first_print = true;

	public:
		CLIReporter() = default;
		void report_batch(const MetricInfo &info) override;
		void report_epoch(const MetricInfo &info) override;
		void report_finished() override;
};

/**
 * Sends training data over a REST API for HTTP connections on port 5111.
 * For API documentation see `dl/visualization/README.md`.
 */
class NetworkMetricReporter : public MetricReporter {
		std::thread thread;
		std::atomic<bool> terminate = false;
		bool pause = false;
		bool has_finished = false;
		int socket_id = -1;
		sockaddr_in socket_address{};
		unsigned short port;
		std::vector<MetricInfo> batches, epochs;
		std::unordered_map<long, std::pair<long, long>> last_read;
		std::mutex data_lock;
		std::mutex pause_lock;
		std::mutex finish_lock;
		std::condition_variable pause_cv;

		void open_connection();
		void thread_routine();
		void wait_if_paused();

	public:
		explicit NetworkMetricReporter(unsigned short port = 5111);
		~NetworkMetricReporter() override;
		NetworkMetricReporter(NetworkMetricReporter &&) = delete;
		NetworkMetricReporter(const NetworkMetricReporter &) = delete;
		NetworkMetricReporter &operator=(NetworkMetricReporter &&) = delete;
		NetworkMetricReporter &
		operator=(const NetworkMetricReporter &) = delete;
		void report_batch(const MetricInfo &info) override;
		void report_epoch(const MetricInfo &info) override;
		void report_finished() override;
};
/**
 * Loads the Data for the training process
 */
struct DataLoader {
		size_t batch_size;
		DataLoader(size_t batch_size) : batch_size(batch_size) {}
		virtual ~DataLoader() {}
		/**
		 * Loads the next batch and returns it as a pair of model input and
		 * expected output. I.e. the returned pair is a tuple, where the first
		 * entry describes the input values for the model (each entry in the
		 * vector is a batch-sized input for the model, the vector is used for
		 * models that have multiple inputs. If your model just has one, return
		 * a 1-element vector) and the second the output values that are
		 * expected.
		 */
		virtual std::pair<std::vector<FGraphNode *>, std::vector<FGraphNode *>>
		next_batch() = 0;
		/**
		 * Used to determine how many elements (not batches!) are still to be
		 * processed to finish the epoch. Return 0 if the epoch is finished.
		 * Used for metrics and determining if validation can be run and the
		 * next epoch started.
		 */
		virtual size_t remaining_for_epoch() = 0;
		/**
		 * Returns the data for the validation. Same semantic as for
		 * `next_batch`.
		 */
		virtual std::pair<std::vector<FGraphNode *>, std::vector<FGraphNode *>>
		validation_batch() = 0;
		/** Return the complete training dataset, used for testing after
		 * training */
		virtual std::pair<std::vector<FGraphNode *>, std::vector<FGraphNode *>>
		testing_data() = 0;
		/** Return the number of batches this/an epoch has */
		virtual size_t total_batches() const = 0;
};
/**
 * Loads data from pre-existing tensors.
 */
class StaticLoader : public DataLoader {
		FGraphNode *train_data;
		FGraphNode *train_images;
		FGraphNode *validate_data;
		FGraphNode *validate_labels;
		FGraphNode *test_data;
		FGraphNode *test_labels;

	public:
		StaticLoader(size_t batch_size, FGraphNode *train_data,
					 FGraphNode *train_images, FGraphNode *validate_data,
					 FGraphNode *validate_labels, FGraphNode *test_data,
					 FGraphNode *test_labels)
			: DataLoader(batch_size), train_data(train_data),
			  train_images(train_images), validate_data(validate_data),
			  validate_labels(validate_labels), test_data(test_data),
			  test_labels(test_labels) {}
};
/**
 * DataLoader for the MNIST dataset.
 * TODO don't prefetch data but load lazy when needed if > 6GB something
 *  -> maybe derive second class for something like that
 */
struct IDXFormatLoader : public DataLoader {
		/** Sets the batch size, the paths to the train and test data
		 * and the validation percentage. The validation percentage is
		 * the percentage of the training data that is split to validate
		 * the error after each training epoch. */
		IDXFormatLoader(size_t batch_size, std::string train_images_path,
						std::string train_labels_path,
						std::string test_images_path = "",
						std::string test_labels_path = "",
						double validation_percentage = 0.15)
			: DataLoader(batch_size), train_images_path(train_images_path),
			  train_labels_path(train_labels_path),
			  test_images_path(test_images_path),
			  test_labels_path(test_labels_path),
			  validation_percentage(validation_percentage) {
			prefetch_data();
		}
		~IDXFormatLoader() {
			for (FGraphNode **todel :
				 {&training_data, &training_labels, &validation_data,
				  &validation_labels, &test_data, &test_labels,
				  &batch_indices}) {
				if (*todel) {
					(*todel)->reference_counter--;
					fFreeGraph(*todel);
					*todel = nullptr;
				}
			}
		}
		std::pair<std::vector<FGraphNode *>, std::vector<FGraphNode *>>
		next_batch() override;
		std::pair<std::vector<FGraphNode *>, std::vector<FGraphNode *>>
		validation_batch() override;
		size_t remaining_for_epoch() override;
		size_t total_batches() const override;
		std::pair<std::vector<FGraphNode *>, std::vector<FGraphNode *>>
		testing_data() override;

	private:
		std::string train_images_path, train_labels_path;
		std::string test_images_path, test_labels_path;
		double validation_percentage;
		FGraphNode *training_data = nullptr, *validation_data = nullptr,
				   *test_data = nullptr;
		FGraphNode *training_labels = nullptr, *validation_labels = nullptr,
				   *test_labels = nullptr;
		FGraphNode *batch_indices = nullptr;
		size_t batch_index = 0;
		void prefetch_data();
};
/**
 * Interface to optimize variables.
 * For each Variable an Optimizer is created and managed.
 */
struct Optimizer {
		/**
		 * Updates the weight regarding its gradient or derivation.
		 * `weight` is the variable and `gradient` the gradient.
		 * Returns the new variable, the old one will be replaced.
		 * Do not set the reference counter as this is done by the
		 * trainer.
		 */
		virtual FGraphNode *optimize(FGraphNode *weight,
									 FGraphNode *gradient) = 0;
		/**
		 * Like `optimize(weight, gradient)`, but `slot` identifies the
		 * variable (the trainer passes the index of the weight in the model),
		 * so optimizers with a state (e.g. momentum) can keep it per variable.
		 */
		virtual FGraphNode *optimize(size_t slot, FGraphNode *weight,
									 FGraphNode *gradient) {
			return optimize(weight, gradient);
		}
		/** Human readable optimizer name used in model reports. */
		virtual std::string name() const { return "Optimizer"; }
		/** Human readable optimizer description used in model reports. */
		virtual std::string description() const {
			return "No optimizer description available.";
		}
};
struct Adam : public Optimizer {
		float epsilon = std::numeric_limits<float>::epsilon();
		float learning_rate = 0.001f, b1 = 0.9f, b2 = 0.999f;
		Adam() = default;
		Adam(const Adam &) = delete;
		Adam(Adam &) = delete;
		Adam &operator=(const Adam &) = delete;
		Adam &operator=(Adam &) = delete;
		Adam(float learning_rate, float b1, float b2,
			 float epsilon = std::numeric_limits<float>::epsilon())
			: epsilon(epsilon), learning_rate(learning_rate), b1(b1), b2(b2) {}
		~Adam() {
			for (State &state : states)
				state.release();
		}
		/** Optimizes a single variable (uses the state of slot 0). */
		FGraphNode *optimize(FGraphNode *weight, FGraphNode *gradient) override {
			return optimize(0, weight, gradient);
		}
		FGraphNode *optimize(size_t slot, FGraphNode *weight,
							 FGraphNode *gradient) override;
		std::string name() const override { return "Adam"; }
		std::string description() const override;

	private:
		/** first and second moment and time step of one variable */
		struct State {
				FGraphNode *m = nullptr;
				FGraphNode *v = nullptr;
				size_t t = 1;
				void release() {
					for (FGraphNode **node : {&m, &v})
						if (*node) {
							(*node)->reference_counter--;
							fFreeGraph(*node);
							*node = nullptr;
						}
				}
		};
		std::vector<State> states;
};
struct LossFunction {
		/**
		 * Calculates the loss between the actual output of the model
		 * and the expected output from the trainings data.
		 */
		virtual FGraphNode *calculate_loss(FGraphNode *actual,
										   FGraphNode *expected) = 0;
		/** Human readable loss name used in model reports. */
		virtual std::string name() const { return "Loss"; }
		/** Human readable loss description used in model reports. */
		virtual std::string description() const {
			return "No loss function description available.";
		}
};
/** Calculates the Categorical Cross Entropy Loss with full summation.
 * It is advised to apply a softmax as the last activation layer in the
 * calculation of `in`.
 *
 * Calculates: `sum(-expected * log(in))`
 * */
struct CrossEntropyLoss : public LossFunction {
		FGraphNode *calculate_loss(FGraphNode *actual,
								   FGraphNode *expected) override;
		std::string name() const override { return "Cross Entropy"; }
		std::string description() const override;
};
/** Base for losses that compare two images (or other tensors) sample by
 * sample. They return one value per sample of the batch (`[batch]`), which
 * sums up to the mean loss of the batch. */
struct SampleLoss : public LossFunction {
	protected:
		/** mean of `x` per sample (over everything but the first dimension) */
		static FGraphNode *sample_mean(FGraphNode *x);
};
/** Mean squared error: `mean((actual - expected)^2)` */
struct MSELoss : public SampleLoss {
		FGraphNode *calculate_loss(FGraphNode *actual,
								   FGraphNode *expected) override;
		std::string name() const override { return "MSE"; }
		std::string description() const override {
			return "Mean squared error: mean((actual - expected)^2).";
		}
};
/** Charbonnier loss, a differentiable L1 loss:
 * `mean(sqrt((actual - expected)^2 + epsilon^2))` */
struct CharbonnierLoss : public SampleLoss {
		float epsilon;
		CharbonnierLoss(float epsilon = 1e-3f) : epsilon(epsilon) {}
		FGraphNode *calculate_loss(FGraphNode *actual,
								   FGraphNode *expected) override;
		std::string name() const override { return "Charbonnier"; }
		std::string description() const override {
			return "Charbonnier loss: mean(sqrt((actual - expected)^2 + "
				   "eps^2)), eps = " +
				   std::to_string(epsilon) + ".";
		}
};
/** Negative peak signal to noise ratio in dB for images in [0, 1], averaged
 * over the samples of the batch (the loss of NAFNet):
 * `10 * log10(mean((actual - expected)^2) + 1e-8)`. The reported loss is
 * therefore `-PSNR`. */
struct PSNRLoss : public SampleLoss {
		FGraphNode *calculate_loss(FGraphNode *actual,
								   FGraphNode *expected) override;
		std::string name() const override { return "PSNR"; }
		std::string description() const override {
			return "Negative PSNR in dB: 10 * log10(mse + 1e-8) per sample.";
		}
};
struct TrainingMetrics {
		/** if true a epoch has been trained, else it returns the
		 * metrics for a single batch and only some members are set.*/
		bool is_epoch;
		/** The average loss for the training dataset for the epoch (if
		 * `is_epoch` is false it is the loss of the single batch) */
		double training_loss;
		/** The average loss for the validation dataset for the epoch
		 * (not set if `is_epoch` is false) */
		double validation_loss;
		/** The combined time for the training dataset for the epoch (if
		 * `is_epoch` is false it is not set) */
		double training_time_ms;
		/** The time for the validation dataset for the epoch (if
		 * `is_epoch` is false it is not set) */
		double validation_time_ms;
		/** Average time for passing a batch through the model (if
		 * `is_epoch` is false, it is the time of the single batch)*/
		double avg_batch_time_ms;
		/** Average time for passing a batch through the model per layer
		 * (if `is_epoch` is false, it is the time of the single batch).
		 * Each layer is given with its name and its execution time.*/
		std::vector<std::pair<std::string, double>> avg_batch_time_per_layer_ms;
};
struct Trainer {
		DataLoader *data = nullptr;
		GraphModel *model = nullptr;
		Optimizer *optimizer = nullptr;
		LossFunction *loss = nullptr;
		size_t epochs = 0;
		std::optional<double> early_stopping_error;
		/**
		 * Initializes the data of the Trainer.
		 * The `DataLoader`, `GraphModel` and `Optimizer` have to be
		 * maintained by whoever passed them and they have to live at
		 * least as long as the `Trainer`. The data for the training and
		 * validation will be taken from the `DataLoader`. The model
		 * `model` will be trained. The `opt` optimizer will be used to
		 * optimize the weights after each batch is passed through the
		 * model. The `loss` Loss function calculates the loss between
		 * the output of the model and the expected output from the
		 * labeled dataset.
		 */
		Trainer(GraphModel *model, DataLoader *dl, Optimizer *opt,
				LossFunction *loss)
			: model(model), data(dl), optimizer(opt), loss(loss) {
			refresh_metric_reporters();
		}
		/**
		 * Initializes the model that should be trained by the Trainer.
		 * The `GraphModel` has to be maintained by whoever passed it
		 * and it has to live at least as long as the `Trainer`. The
		 * model `model` will be trained.
		 */
		Trainer(GraphModel *model) : model(model) {
			refresh_metric_reporters();
		}
		Trainer() { refresh_metric_reporters(); };

		/**
		 * Enables the early stopping criterion for the following
		 * training runs. I.e. even if the minimum number of epochs is
		 * not reached, training will stop once the validation error
		 * reaches or is bellow the given minimum.
		 */
		void enable_early_stopping(double error) {
			early_stopping_error = error;
		}

		/**
		 * Sets the data of the Trainer.
		 * The `DataLoader` has to be maintained by whoever passed it
		 * and it has to live at least as long as the trainer. The data
		 * for the training and validation will be taken from the
		 * `DataLoader`.
		 */
		void set_data_loader(DataLoader *dl) { this->data = dl; }
		/**
		 * The `Optimizer` has to be maintained by whoever passed it and
		 * it has to live at least as long as the trainer. It will be
		 * used to optimize the weights after each batch is passed
		 * through the model.
		 */
		void set_optimizer(Optimizer *opt) {
			this->optimizer = opt;
			refresh_metric_reporters();
		}

		/**
		 * The `LossFunction` has to be maintained by whoever passed it
		 * and it has to live at least as long as the trainer. It will
		 * be used to calculate the error of the model per batch for
		 * optimization.
		 */
		void set_loss(LossFunction *loss) {
			this->loss = loss;
			refresh_metric_reporters();
		}
		/**
		 * Sets the metric reporter (to print or display information about the
		 * training process)
		 */
		void set_metric_reporter(MetricReporter *reporter) {
			this->reporter = reporter;
			refresh_metric_reporters();
		}
		/**
		 * Trains exactly one epoch, i.e., the complete dataset is
		 * passed through the model by splitting it into `batch_size`
		 * batches and passing them through the model. The weights of
		 * the model are optimized for each batch. If a validation
		 * dataset is available in the dataloader it is evaluated. This
		 * method returns information (average loss, validation loss,
		 * total time, etc.) about the training.
		 *
		 * If a `TrainingReporter` is set, it reports the metrics per
		 * batch
		 */
		TrainingMetrics train_epoch();
		/**
		 * Trains the model for `epochs` number of epochs.
		 * The complete dataset is passed through the model per epoch
		 * (It is split into `batch_size` sized slices in the first
		 * dimension of the input data and each batch has to be passed
		 * through the model once per epoch). The weights of the model
		 * are optimized after each batch. Once all batches have been
		 * run for a epoch, the validation data is passed through the
		 * model and the error reported.
		 *
		 * Make sure the `DataLoader` and `Model` are valid for the call
		 * of this function.
		 */
		void train(size_t epochs);

	private:
		MetricReporter *reporter = nullptr;
		CLIReporter default_reporter;
		size_t active_epoch = 0;
		size_t active_total_epochs = 0;
		MetricReporter &get_metric_reporter();
		void refresh_metric_reporters();
		void refresh_metric_reporter(MetricReporter &metric);
};

#endif
