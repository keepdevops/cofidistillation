/**
 * pybind_module.cpp — PYBIND11_MODULE entry point for distill_cpp.
 *
 * Aggregates all sub-module bindings declared in the other .cpp files.
 * Import from Python:
 *
 *     import distill_cpp
 *     r = distill_cpp.ThermalReading()
 *     m = distill_cpp.ModelMetrics()
 *     h = distill_cpp.MetricsHistory()
 *     l = distill_cpp.LoRAConfig()
 *     e = distill_cpp.ExportFormatSpec()
 */
#include <initializer_list>

#include <pybind11/pybind11.h>

namespace py = pybind11;

// Forward-declare bind_* functions defined in sibling translation units
void bind_thermal(py::module_& m);
void bind_llama(py::module_& m);
void bind_metrics(py::module_& m);
void bind_lora(py::module_& m);
void bind_export(py::module_& m);

PYBIND11_MODULE(distill_cpp, m) {
    m.doc() = "distill_cpp — High-performance telemetry structs for the Wow Sausage Maker";

    m.attr("__version__") = "0.2.0";

    // Register every class once, at the top level (pybind11 rejects a second registration
    // of the same C++ type), then expose the sub-namespaces as aliases of those type objects.
    bind_thermal(m);
    bind_llama(m);
    bind_metrics(m);
    bind_lora(m);
    bind_export(m);

    auto expose = [&m](const char* name, const char* doc, std::initializer_list<const char*> types) {
        auto sub = m.def_submodule(name, doc);
        for (const char* t : types) sub.attr(t) = m.attr(t);
    };
    expose("thermal", "Hardware thermal structs", {"ThermalReading", "HardwareProfile"});
    expose("llama", "Quantization and model metric structs", {"QuantConfig", "ModelMetrics"});
    expose("metrics", "Training step metrics and history", {"TrainingStepMetrics", "MetricsHistory"});
    expose("lora", "LoRA adapter config and training metrics",
           {"LoRAConfig", "LoRALayerMetrics", "LoRATrainingMetrics"});
    expose("export", "Export format specs and results", {"ExportFormatSpec", "ExportResult", "ExportManifest"});
}
