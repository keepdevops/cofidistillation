/**
 * metric_streamer.cpp — TrainingStepMetrics struct for live telemetry.
 *
 * Designed for zero-copy streaming: the training loop writes metrics into
 * a shared TrainingStepMetrics object; the UI polls it via the Python bridge.
 */
#include "bind_util.h"
#include <string>
#include <vector>
#include <sstream>
#include <algorithm>

namespace py = pybind11;

// ── TrainingStepMetrics ───────────────────────────────────────────────────────

struct TrainingStepMetrics {
    using Self = TrainingStepMetrics;
    static auto fields() {
        return std::make_tuple(DISTILL_FIELD(step), DISTILL_FIELD(total_steps), DISTILL_FIELD(loss), DISTILL_FIELD(learning_rate), DISTILL_FIELD(grad_norm), DISTILL_FIELD(tokens_per_sec), DISTILL_FIELD(gpu_mem_gb), DISTILL_FIELD(elapsed_sec), DISTILL_FIELD(phase), DISTILL_FIELD(backend));
    }

    int         step           = 0;
    int         total_steps    = 0;
    double      loss           = 0.0;
    double      learning_rate  = 0.0;
    double      grad_norm      = 0.0;
    double      tokens_per_sec = 0.0;
    double      gpu_mem_gb     = 0.0;
    double      elapsed_sec    = 0.0;
    std::string phase;         // "warmup", "sft", "minillm", "eval"
    std::string backend;

    double progress_pct() const {
        if (total_steps <= 0) return 0.0;
        return 100.0 * static_cast<double>(step) / static_cast<double>(total_steps);
    }

    double eta_sec() const {
        if (step <= 0 || total_steps <= 0) return 0.0;
        double rate = elapsed_sec / static_cast<double>(step);
        return rate * static_cast<double>(total_steps - step);
    }

    std::string repr() const {
        std::ostringstream ss;
        ss << "TrainingStepMetrics(step=" << step << "/" << total_steps
           << ", loss=" << loss
           << ", lr=" << learning_rate
           << ", " << static_cast<int>(progress_pct()) << "%)";
        return ss.str();
    }
};

// ── MetricsHistory — rolling window ──────────────────────────────────────────

struct MetricsHistory {
    using Self = MetricsHistory;
    static auto fields() {
        return std::make_tuple(DISTILL_FIELD(max_size));
    }

    std::vector<TrainingStepMetrics> steps;
    size_t max_size = 1000;

    void push(const TrainingStepMetrics& m) {
        steps.push_back(m);
        if (steps.size() > max_size) {
            steps.erase(steps.begin());
        }
    }

    std::vector<double> loss_series() const {
        std::vector<double> out;
        out.reserve(steps.size());
        for (const auto& s : steps) out.push_back(s.loss);
        return out;
    }

    std::vector<int> step_series() const {
        std::vector<int> out;
        out.reserve(steps.size());
        for (const auto& s : steps) out.push_back(s.step);
        return out;
    }

    double smoothed_loss(int window = 10) const {
        if (steps.empty()) return 0.0;
        int n = static_cast<int>(steps.size());
        int start = std::max(0, n - window);
        double sum = 0.0;
        for (int i = start; i < n; ++i) sum += steps[i].loss;
        return sum / static_cast<double>(n - start);
    }

    void clear() { steps.clear(); }
};

// ── Bindings ──────────────────────────────────────────────────────────────────

void bind_metrics(py::module_& m) {
    auto step = bind_struct<TrainingStepMetrics>(m, "TrainingStepMetrics");
    step.def("progress_pct", &TrainingStepMetrics::progress_pct)
        .def("eta_sec", &TrainingStepMetrics::eta_sec)
        .def("to_dict", [](const TrainingStepMetrics& t) {
            py::dict d = fields_dict(t);
            d["progress_pct"] = t.progress_pct();
            return d;
        })
        .def("__repr__", &TrainingStepMetrics::repr);

    bind_struct<MetricsHistory>(m, "MetricsHistory")
        .def_readwrite("steps", &MetricsHistory::steps)
        .def("push", &MetricsHistory::push)
        .def("loss_series", &MetricsHistory::loss_series)
        .def("step_series", &MetricsHistory::step_series)
        .def("smoothed_loss", &MetricsHistory::smoothed_loss, py::arg("window") = 10)
        .def("clear", &MetricsHistory::clear)
        .def("__len__", [](const MetricsHistory& h) { return h.steps.size(); });
}
