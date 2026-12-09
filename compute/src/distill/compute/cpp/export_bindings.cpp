/**
 * export_bindings.cpp — ExportFormatSpec and ExportResult structs.
 *
 * ExportFormatSpec describes one target format with all its parameters.
 * ExportResult captures the outcome: output path, size, timing, errors.
 * ExportManifest bundles multiple results for a "production pack".
 */
#include "bind_util.h"
#include <string>
#include <vector>
#include <sstream>

namespace py = pybind11;

// ── ExportFormatSpec ───────────────────────────────────────────────────────────

struct ExportFormatSpec {
    using Self = ExportFormatSpec;
    static auto fields() {
        return std::make_tuple(DISTILL_FIELD(format_key), DISTILL_FIELD(quant_method), DISTILL_FIELD(bits), DISTILL_FIELD(group_size), DISTILL_FIELD(merge_lora), DISTILL_FIELD(push_to_hub), DISTILL_FIELD(output_dir), DISTILL_FIELD(hub_repo_id), DISTILL_FIELD(optimize_for));
    }

    std::string format_key;       // "gguf", "awq", "safetensors", etc.
    std::string quant_method;     // "q4_k_m", "awq-4bit", etc.
    int         bits           = 4;
    int         group_size     = 128;
    bool        merge_lora     = true;
    bool        push_to_hub    = false;
    std::string output_dir;
    std::string hub_repo_id;
    std::string optimize_for   = "balanced"; // "speed","quality","size","balanced"

    std::string key() const {
        return format_key + "_" + quant_method + "_b" + std::to_string(bits);
    }

    std::string repr() const {
        std::ostringstream ss;
        ss << "ExportFormatSpec(format=" << format_key
           << ", quant=" << quant_method
           << ", bits=" << bits
           << ", merge_lora=" << (merge_lora ? "true" : "false") << ")";
        return ss.str();
    }
};

// ── ExportResult ──────────────────────────────────────────────────────────────

struct ExportResult {
    using Self = ExportResult;
    static auto fields() {
        return std::make_tuple(DISTILL_FIELD(format_key), DISTILL_FIELD(output_path), DISTILL_FIELD(success), DISTILL_FIELD(error), DISTILL_FIELD(size_mb), DISTILL_FIELD(elapsed_sec), DISTILL_FIELD(perplexity_delta), DISTILL_FIELD(checksum));
    }

    std::string format_key;
    std::string output_path;
    bool        success        = false;
    std::string error;
    double      size_mb        = 0.0;
    double      elapsed_sec    = 0.0;
    double      perplexity_delta = 0.0;  // vs FP16 baseline (negative = better)
    std::string checksum;               // SHA256 of primary output file

    bool is_ok() const { return success && error.empty(); }

    std::string status_icon() const {
        return is_ok() ? "✅" : "❌";
    }

    std::string repr() const {
        std::ostringstream ss;
        ss << "ExportResult(format=" << format_key
           << ", " << (is_ok() ? "ok" : "FAILED")
           << ", size=" << size_mb << "MB"
           << ", time=" << elapsed_sec << "s)";
        return ss.str();
    }
};

// ── ExportManifest ────────────────────────────────────────────────────────────

struct ExportManifest {
    using Self = ExportManifest;
    static auto fields() {
        return std::make_tuple(DISTILL_FIELD(model_id), DISTILL_FIELD(source_path), DISTILL_FIELD(created_at));
    }

    std::string model_id;
    std::string source_path;
    std::string created_at;
    std::vector<ExportResult> results;

    void add_result(const ExportResult& r) {
        results.push_back(r);
    }

    int success_count() const {
        int n = 0;
        for (const auto& r : results) if (r.is_ok()) ++n;
        return n;
    }

    int failure_count() const {
        return static_cast<int>(results.size()) - success_count();
    }

    double total_size_mb() const {
        double total = 0;
        for (const auto& r : results) total += r.size_mb;
        return total;
    }

    std::string repr() const {
        std::ostringstream ss;
        ss << "ExportManifest(model=" << model_id
           << ", formats=" << results.size()
           << ", ok=" << success_count()
           << ", total=" << total_size_mb() << "MB)";
        return ss.str();
    }
};

// ── Bindings ──────────────────────────────────────────────────────────────────

void bind_export(py::module_& m) {
    auto spec = bind_struct<ExportFormatSpec>(m, "ExportFormatSpec");
    spec.def("key", &ExportFormatSpec::key).def("__repr__", &ExportFormatSpec::repr);
    def_to_dict(spec);

    auto result = bind_struct<ExportResult>(m, "ExportResult");
    result.def("is_ok", &ExportResult::is_ok)
        .def("status_icon", &ExportResult::status_icon)
        .def("__repr__", &ExportResult::repr);
    def_to_dict(result);

    bind_struct<ExportManifest>(m, "ExportManifest")
        .def_readwrite("results", &ExportManifest::results)
        .def("add_result", &ExportManifest::add_result)
        .def("success_count", &ExportManifest::success_count)
        .def("failure_count", &ExportManifest::failure_count)
        .def("total_size_mb", &ExportManifest::total_size_mb)
        .def("__len__", [](const ExportManifest& m) { return m.results.size(); })
        .def("__repr__", &ExportManifest::repr);
}
