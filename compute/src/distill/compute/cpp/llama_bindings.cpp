/**
 * llama_bindings.cpp — QuantConfig and ModelMetrics structs.
 *
 * QuantConfig describes a quantization job (bits, method, thresholds).
 * ModelMetrics captures inference performance (tokens/sec, peak memory, etc.).
 */
#include "bind_util.h"
#include <string>
#include <vector>
#include <sstream>

namespace py = pybind11;

// ── QuantConfig ───────────────────────────────────────────────────────────────

struct QuantConfig {
    using Self = QuantConfig;
    static auto fields() {
        return std::make_tuple(DISTILL_FIELD(method), DISTILL_FIELD(bits), DISTILL_FIELD(group_size), DISTILL_FIELD(use_k_quant), DISTILL_FIELD(perplexity_threshold), DISTILL_FIELD(output_format), DISTILL_FIELD(output_path));
    }

    std::string method;        // "q4_k_m", "q5_k_m", "awq", "gptq", "exl2"
    int         bits         = 4;
    int         group_size   = 128;
    bool        use_k_quant  = true;   // K-quant variants (GGUF)
    double      perplexity_threshold = 0.0;  // 0 = no gate
    std::string output_format;  // "gguf", "safetensors", "mlx", "onnx"
    std::string output_path;

    std::string key() const {
        return method + "_b" + std::to_string(bits) + "_g" + std::to_string(group_size);
    }

    std::string repr() const {
        std::ostringstream ss;
        ss << "QuantConfig(method=" << method
           << ", bits=" << bits
           << ", group=" << group_size
           << ", fmt=" << output_format << ")";
        return ss.str();
    }
};

// ── ModelMetrics ──────────────────────────────────────────────────────────────

struct ModelMetrics {
    using Self = ModelMetrics;
    static auto fields() {
        return std::make_tuple(DISTILL_FIELD(model_id), DISTILL_FIELD(backend), DISTILL_FIELD(tokens_per_sec), DISTILL_FIELD(ttft_ms), DISTILL_FIELD(peak_memory_gb), DISTILL_FIELD(param_count), DISTILL_FIELD(perplexity), DISTILL_FIELD(quality_score), DISTILL_FIELD(quant_config_key));
    }

    std::string model_id;
    std::string backend;       // "gguf", "mlx", "pytorch", "vllm"
    double      tokens_per_sec  = 0.0;
    double      ttft_ms         = 0.0;   // time-to-first-token
    double      peak_memory_gb  = 0.0;
    long long   param_count     = 0;
    double      perplexity      = 0.0;
    double      quality_score   = 0.0;
    std::string quant_config_key;

    bool is_better_than(const ModelMetrics& other) const {
        // Simple heuristic: lower perplexity + higher quality + faster
        if (perplexity > 0 && other.perplexity > 0) {
            return perplexity < other.perplexity;
        }
        return quality_score > other.quality_score;
    }

    std::string repr() const {
        std::ostringstream ss;
        ss << "ModelMetrics(id=" << model_id
           << ", tps=" << tokens_per_sec
           << ", ppl=" << perplexity
           << ", mem=" << peak_memory_gb << "GB)";
        return ss.str();
    }
};

// ── Bindings ──────────────────────────────────────────────────────────────────

void bind_llama(py::module_& m) {
    auto quant = bind_struct<QuantConfig>(m, "QuantConfig");
    quant.def("key", &QuantConfig::key).def("__repr__", &QuantConfig::repr);
    def_to_dict(quant);

    auto metrics = bind_struct<ModelMetrics>(m, "ModelMetrics");
    metrics.def("is_better_than", &ModelMetrics::is_better_than).def("__repr__", &ModelMetrics::repr);
    def_to_dict(metrics);
}
