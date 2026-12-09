/**
 * thermal_bindings.cpp — ThermalReading and HardwareProfile structs.
 *
 * Exposed to Python via pybind11.  Populated by the Python bridge
 * (distill/backends/cpp_thermal_bridge.py) from mactop JSON output.
 */
#include "bind_util.h"
#include <string>
#include <vector>
#include <algorithm>
#include <sstream>

namespace py = pybind11;

// ── ThermalReading ────────────────────────────────────────────────────────────

struct ThermalReading {
    using Self = ThermalReading;
    static auto fields() {
        return std::make_tuple(DISTILL_FIELD(cpu_temp), DISTILL_FIELD(gpu_temp), DISTILL_FIELD(soc_temp), DISTILL_FIELD(cpu_power), DISTILL_FIELD(gpu_power), DISTILL_FIELD(total_power), DISTILL_FIELD(available), DISTILL_FIELD(error));
    }

    double cpu_temp   = 0.0;
    double gpu_temp   = 0.0;
    double soc_temp   = 0.0;
    double cpu_power  = 0.0;
    double gpu_power  = 0.0;
    double total_power = 0.0;
    bool   available  = false;
    std::string error;

    double peak_temp() const {
        return std::max({cpu_temp, gpu_temp, soc_temp});
    }

    // "low" / "medium" / "high"
    std::string oom_risk(double threshold = 85.0) const {
        double peak = peak_temp();
        if (peak >= threshold)        return "high";
        if (peak >= threshold * 0.85) return "medium";
        return "low";
    }

    std::string repr() const {
        std::ostringstream ss;
        ss << "ThermalReading(cpu=" << cpu_temp
           << "°C, gpu=" << gpu_temp
           << "°C, soc=" << soc_temp
           << "°C, power=" << total_power << "W"
           << ", risk=" << oom_risk() << ")";
        return ss.str();
    }
};

// ── HardwareProfile ───────────────────────────────────────────────────────────

struct HardwareProfile {
    using Self = HardwareProfile;
    static auto fields() {
        return std::make_tuple(DISTILL_FIELD(device_label), DISTILL_FIELD(machine), DISTILL_FIELD(backend_hint), DISTILL_FIELD(ram_gb), DISTILL_FIELD(vram_gb), DISTILL_FIELD(has_mps), DISTILL_FIELD(has_cuda));
    }

    std::string device_label;
    std::string machine;       // "arm64", "x86_64"
    std::string backend_hint;  // "mlx", "unsloth", "sft", "cpu"
    double      ram_gb        = 0.0;
    double      vram_gb       = 0.0;
    bool        has_mps       = false;
    bool        has_cuda      = false;
    std::vector<ThermalReading> history;  // rolling window of readings

    void push_reading(const ThermalReading& r) {
        history.push_back(r);
        // Keep last 120 readings (≈ 2 min at 1s interval)
        if (history.size() > 120) {
            history.erase(history.begin());
        }
    }

    double avg_cpu_temp() const {
        if (history.empty()) return 0.0;
        double sum = 0.0;
        for (const auto& r : history) sum += r.cpu_temp;
        return sum / static_cast<double>(history.size());
    }

    std::string repr() const {
        std::ostringstream ss;
        ss << "HardwareProfile(device=" << device_label
           << ", ram=" << ram_gb << "GB"
           << ", backend=" << backend_hint
           << ", history_len=" << history.size() << ")";
        return ss.str();
    }
};

// ── Bindings ──────────────────────────────────────────────────────────────────

void bind_thermal(py::module_& m) {
    auto reading = bind_struct<ThermalReading>(m, "ThermalReading");
    reading.def("peak_temp", &ThermalReading::peak_temp)
        .def("oom_risk", &ThermalReading::oom_risk, py::arg("threshold") = 85.0)
        .def("__repr__", &ThermalReading::repr);
    def_to_dict(reading);

    bind_struct<HardwareProfile>(m, "HardwareProfile")
        .def_readwrite("history", &HardwareProfile::history)
        .def("push_reading", &HardwareProfile::push_reading)
        .def("avg_cpu_temp", &HardwareProfile::avg_cpu_temp)
        .def("__repr__", &HardwareProfile::repr);
}
