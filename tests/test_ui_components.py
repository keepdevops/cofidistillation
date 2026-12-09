#!/usr/bin/env python3
"""Smoke tests for Wow Sausage Maker UI components.

Tests all critical paths without launching a live Gradio server.
Run with: python -m pytest tests/test_ui_components.py -v
       or: python tests/test_ui_components.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
from _mactop_stub import fake_mactop  # noqa: E402


# ── EventBus ──────────────────────────────────────────────────────────────────

def test_event_bus_subscribe_emit():
    from distill.ui.core.event_bus import EventBus, Topic, Event
    bus = EventBus()
    received = []
    bus.on(Topic.TRAINING_STEP, lambda e: received.append(e))
    bus.emit(Topic.TRAINING_STEP, {"step": 42, "loss": 1.23}, source="test")
    assert len(received) == 1
    assert received[0].get("step") == 42
    assert received[0].source == "test"


def test_event_bus_unsubscribe():
    from distill.ui.core.event_bus import EventBus, Topic
    bus = EventBus()
    calls = []
    h = lambda e: calls.append(e)
    bus.on(Topic.THERMAL_ALERT, h)
    bus.emit(Topic.THERMAL_ALERT, {})
    bus.off(Topic.THERMAL_ALERT, h)
    bus.emit(Topic.THERMAL_ALERT, {})
    assert len(calls) == 1


def test_event_bus_history():
    from distill.ui.core.event_bus import EventBus, Topic
    bus = EventBus()
    for i in range(5):
        bus.emit(Topic.JOB_LOG_LINE, {"line": f"log {i}"})
    recent = bus.recent(Topic.JOB_LOG_LINE, n=3)
    assert len(recent) == 3


def test_event_bus_all_topics_defined():
    from distill.ui.core.event_bus import Topic
    assert len(list(Topic)) >= 20


# ── Registry ──────────────────────────────────────────────────────────────────

def test_registry_tabs():
    from distill.infra.registry import registry
    keys = registry.tab_keys()
    assert len(keys) >= 12
    for required in ("hardware", "swarm_export", "alignment", "training_live"):
        assert required in keys, f"Missing tab: {required}"


def test_registry_backends():
    from distill.infra.registry import registry
    assert registry.backend_descriptor("mlx") is not None
    assert registry.backend_descriptor("sft") is not None
    assert registry.backend_descriptor("mlx").lora_support is True
    assert registry.backend_descriptor("mlx").qlora_support is True
    assert "mlx" in registry.backend_choices(platform="mps")
    assert "mlx" not in registry.backend_choices(platform="cuda")


def test_registry_export_formats():
    from distill.infra.registry import registry
    assert len(registry.export_format_keys()) >= 9
    assert registry.export_descriptor("gguf").lora_merge_required is True
    assert "cuda" in registry.export_descriptor("awq").platforms
    labels = registry.export_format_choices()
    assert "GGUF (llama.cpp)" in labels
    assert registry.export_label_to_key("GGUF (llama.cpp)") == "gguf"


def test_registry_plugin_registration():
    from distill.infra.registry import ComponentRegistry
    r = ComponentRegistry()
    r.register_tab("custom_tab", "distill.ui.tabs.hardware", "build_tab",
                   label="Custom")
    assert "custom_tab" in r.tab_keys()
    assert r.tab_descriptor("custom_tab").label == "Custom"
    r.register_backend("custom_be", label="Custom Backend")
    assert "custom_be" in r.backend_choices()


# ── Config schemas ────────────────────────────────────────────────────────────

def test_lora_config_defaults():
    from distill.config.schemas import LoRAConfig
    lora = LoRAConfig(rank=16, alpha=32)
    assert lora.scaling == 2.0
    assert lora.estimated_params() > 0
    assert lora.estimated_vram_mb() > 0


def test_lora_config_alpha_autocorrect():
    from distill.config.schemas import LoRAConfig
    lora = LoRAConfig(rank=32, alpha=4)
    assert lora.alpha >= lora.rank


def test_training_config_validation():
    from distill.config.schemas import TrainingConfig
    import pytest
    cfg = TrainingConfig(teacher="Qwen/Qwen2-1.5B", student="Qwen/Qwen2-0.5B")
    assert cfg.effective_batch_size() == cfg.batch_size * cfg.grad_accum
    cli = cfg.to_cli_args()
    assert "--backend" in cli and "--lora_r" in cli
    try:
        TrainingConfig(teacher="x", student="y", backend="bad_backend")
        assert False, "Should have raised"
    except Exception:
        pass


def test_export_config_normalise():
    from distill.config.schemas import ExportConfig
    cfg = ExportConfig(format="GGUF", output_dir="/tmp")
    assert cfg.format == "gguf"


def test_thermal_snapshot_risk():
    from distill.config.schemas import ThermalSnapshot
    snap_ok  = ThermalSnapshot(cpu_temp=44.0, gpu_temp=39.0, available=True)
    snap_hot = ThermalSnapshot(cpu_temp=88.0, gpu_temp=91.0, available=True)
    assert snap_ok.oom_risk()  == "low"
    assert snap_hot.oom_risk() == "high"
    assert snap_hot.peak_temp() == 91.0


def test_from_preset():
    from distill.config.schemas import from_preset
    cfg = from_preset("DevOps Agent")
    assert cfg.backend == "mlx"
    assert cfg.teacher != ""


# ── App build ─────────────────────────────────────────────────────────────────

def test_app_builds():
    from distill.ui.app import build_app
    with fake_mactop():  # the hardware tabs read temperatures while building
        app = build_app()
    assert app is not None


def test_every_registered_tab_builds():
    """tab_registry.build_tab swallows builder errors (the UI shows 'Tab failed to
    render'), so test_app_builds cannot see them. Call every builder directly."""
    import gradio as gr
    from distill.ui import tab_registry as reg

    failures = {}
    with fake_mactop():
        for key in sorted(set(reg._BUILTIN) | set(reg._DYNAMIC)):
            builder = reg._resolve(key)
            assert builder is not None, f"tab {key!r} is registered but cannot be resolved"
            try:
                with gr.Blocks():
                    builder()
            except Exception as exc:  # collect all failures, then fail once
                failures[key] = f"{type(exc).__name__}: {exc}"
    assert not failures, "tabs failed to build:\n  " + "\n  ".join(f"{k}: {v}" for k, v in failures.items())


# ── Runner ────────────────────────────────────────────────────────────────────


if __name__ == "__main__":
    tests = [
        test_event_bus_subscribe_emit,
        test_event_bus_unsubscribe,
        test_event_bus_history,
        test_event_bus_all_topics_defined,
        test_registry_tabs,
        test_registry_backends,
        test_registry_export_formats,
        test_registry_plugin_registration,
        test_lora_config_defaults,
        test_lora_config_alpha_autocorrect,
        test_training_config_validation,
        test_export_config_normalise,
        test_thermal_snapshot_risk,
        test_from_preset,
        test_app_builds,
        test_every_registered_tab_builds,
    ]

    passed = failed = 0
    for t in tests:
        try:
            t()
            print(f"  ✅ {t.__name__}")
            passed += 1
        except Exception as exc:
            print(f"  ❌ {t.__name__}: {exc}")
            failed += 1

    print(f"\n{'='*50}")
    print(f"  {passed} passed, {failed} failed out of {len(tests)} tests")
    sys.exit(0 if failed == 0 else 1)
