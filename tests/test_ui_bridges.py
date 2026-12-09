#!/usr/bin/env python3
"""Smoke tests for LoRA/export bridges, metrics charts, export matrix and production pack.

Run with: python -m pytest tests/test_ui_bridges.py -v
       or: python tests/test_ui_bridges.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


# ── LoRA bridge ───────────────────────────────────────────────────────────────

def test_lora_bridge_build_config():
    from distill.compute.backends.lora_bridge import build_lora_config
    cfg = build_lora_config(rank=16, alpha=32)
    assert cfg["rank"] == 16
    assert cfg["scaling"] == 2.0


def test_lora_bridge_vram_estimate():
    from distill.compute.backends.lora_bridge import estimate_vram
    result = estimate_vram(rank=32, base_model_gb=3.0, batch_size=4)
    assert result["total_gb"] > 3.0
    assert result["adapter_mb"] > 0


def test_lora_bridge_dead_layer_detection():
    from distill.compute.backends.lora_bridge import push_training_metrics
    metrics = push_training_metrics(
        step=1, adapter_norms=[0.0, 1e-10, 0.15], update_ratios=[], grad_norms=[]
    )
    assert metrics["dead_layers"] >= 2
    assert metrics["health_ok"] is False


# ── Export bridge ─────────────────────────────────────────────────────────────

def test_export_bridge_format_spec():
    from distill.compute.backends.export_bridge import build_format_spec
    spec = build_format_spec("gguf", quant_method="q4_k_m", merge_lora=True)
    assert spec["format_key"] == "gguf"
    assert spec["merge_lora"] is True


def test_export_bridge_result():
    from distill.compute.backends.export_bridge import build_result
    ok  = build_result("gguf", "/tmp/x.gguf", success=True)
    err = build_result("awq", "", success=False, error="no CUDA")
    assert ok["status_icon"]  == "✅"
    assert err["status_icon"] == "❌"


def test_export_bridge_manifest():
    from distill.compute.backends.export_bridge import build_manifest, build_result
    results = [
        build_result("gguf", "/tmp/m.gguf", success=True),
        build_result("awq",  "",            success=False, error="err"),
    ]
    m = build_manifest("my-model", "/tmp/ckpt", results)
    assert m["succeeded"] == 1
    assert m["failed"]    == 1


def test_export_bridge_labels_to_specs():
    from distill.compute.backends.export_bridge import labels_to_specs
    specs = labels_to_specs(["GGUF (llama.cpp)", "MLX Weights"], "/tmp/out")
    assert len(specs) == 2
    assert any(s["format_key"] == "gguf" for s in specs)


# ── LoRA metrics charts ───────────────────────────────────────────────────────

def test_lora_metrics_charts():
    from distill.ui.components.lora_metrics_charts import (
        push_lora_metrics, health_summary_html, adapter_norm_figure,
        update_ratio_figure, dead_layers_figure, clear_history,
    )
    clear_history()
    for i in range(5):
        push_lora_metrics({"step": i * 10, "mean_adapter_norm": 0.1,
                           "mean_update_ratio": 0.005, "dead_layers": 0})
    assert "pill" in health_summary_html()
    assert adapter_norm_figure() is not None
    assert update_ratio_figure() is not None
    assert dead_layers_figure()  is not None


def test_lora_metrics_dead_health():
    from distill.ui.components.lora_metrics_charts import (
        push_lora_metrics, health_summary_html, clear_history
    )
    clear_history()
    push_lora_metrics({"step": 1, "mean_adapter_norm": 1e-10, "dead_layers": 3})
    html = health_summary_html()
    assert "yellow" in html or "warn" in html.lower() or "dead" in html.lower()


# ── Export matrix UI ──────────────────────────────────────────────────────────

def test_export_matrix_format_table():
    from distill.ui.components.export_matrix_ui import _format_table_html, _detect_platform
    platform = _detect_platform()
    assert platform in ("mps", "cuda", "cpu")
    html = _format_table_html(["GGUF (llama.cpp)", "AWQ (4-bit GPU)"])
    assert "GGUF" in html
    assert len(html) > 100


# ── Production pack ───────────────────────────────────────────────────────────

def test_production_pack_build():
    from distill.ui.components.production_pack import build_pack
    with tempfile.TemporaryDirectory() as tmp:
        zip_path = build_pack(
            model_path="/tmp/my-model",
            export_results={"gguf": {"output_path": "/tmp/model.gguf", "success": True}},
            output_dir=tmp,
            system_prompt="You are helpful.",
            vllm_port=8000, llama_port=8080,
        )
        assert Path(zip_path).exists()
        with zipfile.ZipFile(zip_path) as zf:
            names = zf.namelist()
            assert any("launch_vllm" in n for n in names)
            assert any("docker-compose" in n for n in names)
            assert any("manifest.json" in n for n in names)
            assert any("inference_example" in n for n in names)
            manifest = json.loads(zf.read("manifest.json"))
            assert manifest["model_path"] == "/tmp/my-model"
        print(f"  ZIP contains: {sorted(names)}")


if __name__ == "__main__":
    tests = [
        test_lora_bridge_build_config,
        test_lora_bridge_vram_estimate,
        test_lora_bridge_dead_layer_detection,
        test_export_bridge_format_spec,
        test_export_bridge_result,
        test_export_bridge_manifest,
        test_export_bridge_labels_to_specs,
        test_lora_metrics_charts,
        test_lora_metrics_dead_health,
        test_export_matrix_format_table,
        test_production_pack_build,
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
    print(f"\n  {passed} passed, {failed} failed out of {len(tests)} tests")
    sys.exit(0 if failed == 0 else 1)
