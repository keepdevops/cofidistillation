/**
 * lora_bindings.cpp — LoRAConfig and LoRATrainingMetrics structs.
 *
 * LoRAConfig describes a LoRA / QLoRA adapter configuration.
 * LoRATrainingMetrics tracks live adapter health during training:
 *   adapter norms, update ratios, and per-layer gradient flow.
 */
#include "bind_util.h"
#include <string>
#include <vector>
#include <sstream>

namespace py = pybind11;

// ── LoRAConfig ─────────────────────────────────────────────────────────────────

struct LoRAConfig {
    using Self = LoRAConfig;
    static auto fields() {
        return std::make_tuple(DISTILL_FIELD(rank), DISTILL_FIELD(alpha), DISTILL_FIELD(dropout), DISTILL_FIELD(use_qlora), DISTILL_FIELD(qlora_bits), DISTILL_FIELD(bias), DISTILL_FIELD(task_type), DISTILL_FIELD(target_modules));
    }

    int    rank          = 16;
    int    alpha         = 32;
    double dropout       = 0.05;
    bool   use_qlora     = false;
    int    qlora_bits    = 4;
    std::string bias     = "none";
    std::string task_type = "CAUSAL_LM";
    std::vector<std::string> target_modules = {"q_proj", "v_proj"};

    double scaling() const {
        return static_cast<double>(alpha) / static_cast<double>(rank);
    }

    // Estimated trainable params given model dimensions
    long long estimated_params(int hidden_size = 2048, int num_layers = 24) const {
        long long per_layer = 2LL * hidden_size * rank
                              * static_cast<long long>(target_modules.size()) / 2;
        return per_layer * num_layers;
    }

    // Estimated VRAM for adapters in MB (float16)
    double estimated_vram_mb(int hidden_size = 2048, int num_layers = 24,
                              int dtype_bytes = 2) const {
        double params = static_cast<double>(estimated_params(hidden_size, num_layers));
        return (params * dtype_bytes) / (1024.0 * 1024.0);
    }

    std::string repr() const {
        std::ostringstream ss;
        ss << "LoRAConfig(rank=" << rank
           << ", alpha=" << alpha
           << ", scaling=" << scaling()
           << ", qlora=" << (use_qlora ? "true" : "false")
           << ", targets=" << target_modules.size() << ")";
        return ss.str();
    }
};

// ── LoRATrainingMetrics ────────────────────────────────────────────────────────

struct LoRALayerMetrics {
    using Self = LoRALayerMetrics;
    static auto fields() {
        return std::make_tuple(DISTILL_FIELD(layer_name), DISTILL_FIELD(adapter_norm), DISTILL_FIELD(update_ratio), DISTILL_FIELD(grad_norm), DISTILL_FIELD(is_active));
    }

    std::string layer_name;
    double      adapter_norm   = 0.0;   // ||W_A||_F * ||W_B||_F
    double      update_ratio   = 0.0;   // ||ΔW||/||W_0|| (relative update magnitude)
    double      grad_norm      = 0.0;   // gradient norm for this adapter
    bool        is_active      = true;  // flag dead/saturated layers
};

struct LoRATrainingMetrics {
    using Self = LoRATrainingMetrics;
    static auto fields() {
        return std::make_tuple(DISTILL_FIELD(step), DISTILL_FIELD(mean_adapter_norm), DISTILL_FIELD(mean_update_ratio), DISTILL_FIELD(mean_grad_norm), DISTILL_FIELD(rank_utilization), DISTILL_FIELD(dead_layers));
    }

    int    step           = 0;
    double mean_adapter_norm  = 0.0;
    double mean_update_ratio  = 0.0;
    double mean_grad_norm     = 0.0;
    double rank_utilization   = 1.0;   // effective rank / nominal rank (1.0 = full use)
    int    dead_layers        = 0;
    std::vector<LoRALayerMetrics> layers;

    void push_layer(const LoRALayerMetrics& m) {
        layers.push_back(m);
    }

    void compute_aggregates() {
        if (layers.empty()) return;
        double sum_norm = 0, sum_ratio = 0, sum_grad = 0;
        int dead = 0;
        for (const auto& l : layers) {
            sum_norm  += l.adapter_norm;
            sum_ratio += l.update_ratio;
            sum_grad  += l.grad_norm;
            if (!l.is_active) ++dead;
        }
        double n = static_cast<double>(layers.size());
        mean_adapter_norm = sum_norm  / n;
        mean_update_ratio = sum_ratio / n;
        mean_grad_norm    = sum_grad  / n;
        dead_layers       = dead;
    }

    bool health_ok() const {
        // Adapters are healthy when norms are non-trivial and updates are proportionate
        return mean_adapter_norm > 1e-6
            && mean_update_ratio > 1e-5
            && dead_layers == 0;
    }

    std::string repr() const {
        std::ostringstream ss;
        ss << "LoRATrainingMetrics(step=" << step
           << ", norm=" << mean_adapter_norm
           << ", ratio=" << mean_update_ratio
           << ", dead=" << dead_layers
           << ", health=" << (health_ok() ? "ok" : "WARN") << ")";
        return ss.str();
    }
};

// ── Bindings ───────────────────────────────────────────────────────────────────

void bind_lora(py::module_& m) {
    auto config = bind_struct<LoRAConfig>(m, "LoRAConfig");
    config.def("scaling", &LoRAConfig::scaling)
        .def("estimated_params", &LoRAConfig::estimated_params,
             py::arg("hidden_size") = 2048, py::arg("num_layers") = 24)
        .def("estimated_vram_mb", &LoRAConfig::estimated_vram_mb,
             py::arg("hidden_size") = 2048, py::arg("num_layers") = 24, py::arg("dtype_bytes") = 2)
        .def("to_dict", [](const LoRAConfig& c) {
            py::dict d = fields_dict(c);
            d["scaling"] = c.scaling();
            return d;
        })
        .def("__repr__", &LoRAConfig::repr);

    bind_struct<LoRALayerMetrics>(m, "LoRALayerMetrics");

    auto training = bind_struct<LoRATrainingMetrics>(m, "LoRATrainingMetrics");
    training.def_readwrite("layers", &LoRATrainingMetrics::layers)
        .def("push_layer", &LoRATrainingMetrics::push_layer)
        .def("compute_aggregates", &LoRATrainingMetrics::compute_aggregates)
        .def("health_ok", &LoRATrainingMetrics::health_ok)
        .def("to_dict", [](const LoRATrainingMetrics& t) {
            py::dict d = fields_dict(t);
            d["health_ok"] = t.health_ok();
            return d;
        })
        .def("__repr__", &LoRATrainingMetrics::repr);
}
