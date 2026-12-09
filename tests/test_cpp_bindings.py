#!/usr/bin/env python3
"""Tests for C++ pybind11 struct bindings (distill_cpp) and Python fallback paths.

Tests both the compiled C++ path (when available) and the pure-Python
fallback to ensure both produce correct results with identical shapes.

"""
from __future__ import annotations

import sys

from _mactop_stub import fake_mactop


# ── native to_dict() covers every field ───────────────────────────────────────

# Containers of structs are bound by hand and deliberately stay out of to_dict().
_CONTAINERS = {"history", "results", "layers", "steps"}
# Computed values that to_dict() adds on top of the stored fields.
_COMPUTED = {"scaling", "health_ok", "progress_pct"}
_NATIVE_STRUCTS = (
    "ThermalReading", "QuantConfig", "ModelMetrics", "TrainingStepMetrics",
    "LoRAConfig", "LoRATrainingMetrics", "ExportFormatSpec", "ExportResult",
)


def test_native_to_dict_covers_every_field():
    import pytest
    from distill.compute.cpp import get_module
    mod = get_module()
    if mod is None:
        pytest.skip("distill_cpp not built")
    for name in _NATIVE_STRUCTS:
        obj = getattr(mod, name)()
        stored = {a for a in dir(obj) if not a.startswith("_") and not callable(getattr(obj, a))} - _CONTAINERS
        assert set(obj.to_dict()) - _COMPUTED == stored, name


# ── cpp availability ──────────────────────────────────────────────────────────

def test_cpp_module_availability():
    """distill.compute.cpp.__init__ must be importable regardless of compilation."""
    from distill.compute.cpp import is_available, get_module
    available = is_available()
    print(f"  distill_cpp compiled: {available}")
    # Not asserting True — C++ is optional; just must not crash


# ── ThermalReading (Python fallback) ─────────────────────────────────────────

def test_thermal_bridge_dict_shape():
    from distill.compute.backends.cpp_thermal_bridge import read_thermal_dict
    with fake_mactop(cpu=45.0, gpu=40.0, soc=46.0, total_power=12.5):
        d = read_thermal_dict()
    required = {"cpu_temp", "gpu_temp", "soc_temp", "total_power", "available", "error"}
    assert required.issubset(d.keys()), f"Missing keys: {required - d.keys()}"
    assert isinstance(d["cpu_temp"], float)
    assert isinstance(d["available"], bool)
    # values come from the stub, proving it (not the real mactop) was read
    assert d["available"] is True
    assert (d["cpu_temp"], d["gpu_temp"], d["soc_temp"]) == (45.0, 40.0, 46.0)
    assert d["total_power"] == 12.5


def test_thermal_bridge_hardware_profile():
    from distill.compute.backends.cpp_thermal_bridge import build_hardware_profile_dict
    hw = build_hardware_profile_dict()
    assert "device" in hw
    assert "backend_hint" in hw
    assert isinstance(hw["ram_gb"], float)
    assert hw["ram_gb"] > 0


def test_thermal_bridge_oom_risk():
    from distill.compute.backends.cpp_thermal_bridge import oom_risk
    with fake_mactop(soc=45.0):
        assert oom_risk(threshold=85.0) == "low"
    with fake_mactop(cpu=95.0, gpu=95.0, soc=95.0):
        assert oom_risk(threshold=85.0) == "high"


# ── QuantConfig (Python fallback) ────────────────────────────────────────────

def test_quant_config_build():
    from distill.compute.backends.llama_struct_bridge import build_quant_config, quant_preset_names
    cfg = build_quant_config("q4_k_m", output_path="/tmp/model.gguf")
    assert cfg["method"] == "q4_k_m"
    assert cfg["bits"] == 4
    assert cfg["group_size"] == 128
    assert cfg["output_path"] == "/tmp/model.gguf"
    presets = quant_preset_names()
    assert "q4_k_m" in presets
    assert "awq" in presets


def test_model_metrics_build():
    from distill.compute.backends.llama_struct_bridge import build_model_metrics
    mm = build_model_metrics({
        "model_id": "test", "backend": "mlx",
        "tokens_per_sec": 125.0, "perplexity": 5.2,
        "quality_score": 0.85,
    })
    assert mm["tokens_per_sec"] == 125.0
    assert mm["perplexity"] == 5.2


def test_model_metrics_compare():
    from distill.compute.backends.llama_struct_bridge import compare_metrics
    a = {"perplexity": 4.8, "quality_score": 0.90, "tokens_per_sec": 120.0}
    b = {"perplexity": 5.5, "quality_score": 0.82, "tokens_per_sec": 95.0}
    result = compare_metrics(a, b)
    assert "perplexity" in result or "overall" in result
    if "perplexity" in result:
        assert result["perplexity"] == "a"  # lower is better


# ── MetricsAdapter (Python fallback) ─────────────────────────────────────────

def test_metrics_adapter_push_series():
    from distill.compute.backends.cpp_metrics_adapter import MetricsAdapter
    ma = MetricsAdapter()
    for i in range(10):
        ma.push(step=i * 10, loss=2.0 - i * 0.15, lr=2e-4, grad_norm=0.9)
    series = ma.get_series()
    assert len(series["steps"]) == 10
    assert len(series["loss"]) == 10
    assert len(series["smoothed"]) == 10
    assert series["steps"][-1] == 90


def test_metrics_adapter_smoothed_loss():
    from distill.compute.backends.cpp_metrics_adapter import MetricsAdapter
    ma = MetricsAdapter()
    for i in range(20):
        ma.push(step=i, loss=float(i))
    sl = ma.smoothed_loss(window=5)
    assert sl > 0


def test_metrics_adapter_clear():
    from distill.compute.backends.cpp_metrics_adapter import MetricsAdapter
    ma = MetricsAdapter()
    ma.push(1, 1.0)
    ma.push(2, 0.9)
    assert len(ma) == 2
    ma.clear()
    assert len(ma) == 0


# ── LoRA bridge (Python fallback) ────────────────────────────────────────────

def test_lora_config_roundtrip():
    from distill.compute.backends.lora_bridge import build_lora_config
    cfg = build_lora_config(rank=32, alpha=64, use_qlora=True,
                             target_modules=["q_proj", "k_proj", "v_proj"])
    assert cfg["rank"] == 32
    assert cfg["alpha"] == 64
    assert cfg["use_qlora"] is True
    assert cfg["scaling"] == 2.0
    assert "q_proj" in cfg["target_modules"]


def test_lora_vram_positive():
    from distill.compute.backends.lora_bridge import estimate_vram
    v = estimate_vram(rank=16, hidden_size=4096, num_layers=32,
                      base_model_gb=13.5, batch_size=2, seq_len=512)
    assert v["total_gb"] > 13.5
    assert v["adapter_mb"] > 0
    assert v["activations_mb"] > 0


def test_lora_training_metrics_aggregation():
    from distill.compute.backends.lora_bridge import push_training_metrics
    m = push_training_metrics(
        step=50,
        adapter_norms=[0.12, 0.15, 0.11, 0.18],
        update_ratios=[0.004, 0.006, 0.005, 0.007],
        grad_norms=[0.9, 1.0, 0.85, 1.1],
    )
    assert m["step"] == 50
    assert m["mean_adapter_norm"] > 0
    assert m["dead_layers"] == 0
    assert m["health_ok"] is True


def test_lora_dead_layer_detection():
    from distill.compute.backends.lora_bridge import push_training_metrics
    m = push_training_metrics(
        step=1,
        adapter_norms=[0.0, 0.0, 1e-10, 0.15],
        update_ratios=[], grad_norms=[],
    )
    assert m["dead_layers"] >= 3
    assert m["health_ok"] is False


def test_lora_metrics_native_matches_fallback(monkeypatch):
    import pytest
    from distill.compute.backends import lora_bridge
    if lora_bridge._try_cpp_lora()[1] is None:
        pytest.skip("distill_cpp not built")
    cases = [
        dict(step=1, adapter_norms=[0.0, 0.0, 1e-10, 0.15], update_ratios=[], grad_norms=[]),
        dict(step=7, adapter_norms=[0.12, 0.15], update_ratios=[0.004, 0.006], grad_norms=[0.9, 1.0]),
        dict(step=3, adapter_norms=[], update_ratios=[], grad_norms=[]),
    ]
    for case in cases:
        native = lora_bridge.push_training_metrics(**case)
        assert native["cpp_backed"] is True
        with monkeypatch.context() as mp:
            mp.setattr(lora_bridge, "_try_cpp_lora", lambda: (None, None))
            fallback = lora_bridge.push_training_metrics(**case)
        assert fallback["cpp_backed"] is False
        exact = ("step", "dead_layers") + (("health_ok",) if case["adapter_norms"] else ())
        for key in exact:
            assert native[key] == fallback[key], (case, key, native, fallback)
        for key in ("mean_adapter_norm", "mean_update_ratio", "mean_grad_norm"):
            assert native[key] == pytest.approx(fallback[key]), (case, key, native, fallback)


# ── Export bridge (Python fallback) ──────────────────────────────────────────

def test_export_format_spec_roundtrip():
    from distill.compute.backends.export_bridge import build_format_spec
    spec = build_format_spec("awq", bits=4, group_size=128,
                              merge_lora=True, optimize_for="speed")
    assert spec["format_key"] == "awq"
    assert spec["bits"] == 4
    assert spec["optimize_for"] == "speed"
    assert spec["merge_lora"] is True
    assert build_format_spec("gguf", quant_method="q4_k_m", merge_lora=True)["format_key"] == "gguf"


def test_export_result_status():
    from distill.compute.backends.export_bridge import build_result
    ok  = build_result("gguf", "/tmp/model.gguf", success=True, elapsed_sec=30.0)
    err = build_result("exl2", "", success=False, error="CUDA OOM")
    assert ok["status_icon"]  == "✅"
    assert err["status_icon"] == "❌"
    assert ok["elapsed_sec"]  == 30.0


def test_export_manifest_aggregation():
    from distill.compute.backends.export_bridge import build_manifest, build_result
    results = [
        build_result("gguf",        "/tmp/model.gguf", success=True),
        build_result("safetensors", "/tmp/model.st",   success=True),
        build_result("awq",         "",                success=False, error="no GPU"),
    ]
    m = build_manifest("distill-v1", "/tmp/ckpt", results)
    assert m["succeeded"] == 2
    assert m["failed"]    == 1
    assert m["total_formats"] == 3


def test_export_labels_to_specs():
    from distill.compute.backends.export_bridge import labels_to_specs
    specs = labels_to_specs(["GGUF (llama.cpp)", "MLX Weights"], "/tmp/out")
    assert len(specs) == 2
    assert any(s["format_key"] == "gguf" for s in specs)


# ── Struct wrappers ───────────────────────────────────────────────────────────

def test_struct_wrappers_validate_thermal():
    from distill.compute.backends.struct_wrappers import validate_thermal
    d = validate_thermal({"cpu_temp": "44.5", "gpu_temp": 38.0})
    assert d["cpu_temp"] == 44.5
    assert isinstance(d["cpu_temp"], float)
    assert d.get("available") is False  # defaults set


def test_struct_wrappers_validate_quant():
    from distill.compute.backends.struct_wrappers import validate_quant_config
    d = validate_quant_config({"method": "Q4_K_M", "bits": 4})
    assert d["method"] == "q4_k_m"  # normalised to lowercase in schema
    assert d["group_size"] == 128


def test_struct_wrappers_to_dict():
    from distill.compute.backends.struct_wrappers import to_dict
    from dataclasses import dataclass

    @dataclass
    class Dummy:
        x: int = 1
        y: float = 2.0

    d = to_dict(Dummy())
    assert d == {"x": 1, "y": 2.0}
    assert to_dict({"a": 1}) == {"a": 1}


# ── Runner ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    tests = [
        test_cpp_module_availability,
        test_thermal_bridge_dict_shape,
        test_thermal_bridge_hardware_profile,
        test_thermal_bridge_oom_risk,
        test_quant_config_build,
        test_model_metrics_build,
        test_model_metrics_compare,
        test_metrics_adapter_push_series,
        test_metrics_adapter_smoothed_loss,
        test_metrics_adapter_clear,
        test_lora_config_roundtrip,
        test_lora_vram_positive,
        test_lora_training_metrics_aggregation,
        test_lora_dead_layer_detection,
        test_export_format_spec_roundtrip,
        test_export_result_status,
        test_export_manifest_aggregation,
        test_struct_wrappers_validate_thermal,
        test_struct_wrappers_validate_quant,
        test_struct_wrappers_to_dict,
    ]

    passed = failed = 0
    for t in tests:
        try:
            t()
            print(f"  ✅ {t.__name__}")
            passed += 1
        except Exception as exc:
            print(f"  ❌ {t.__name__}: {exc}")
            import traceback; traceback.print_exc()
            failed += 1

    print(f"\n{'='*50}")
    print(f"  {passed} passed, {failed} failed out of {len(tests)} tests")
    sys.exit(0 if failed == 0 else 1)
