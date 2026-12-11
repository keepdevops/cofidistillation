#!/usr/bin/env python3
"""Smoke tests for the LoRA metrics charts and the export matrix."""
from __future__ import annotations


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
