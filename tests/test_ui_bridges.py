#!/usr/bin/env python3
"""Smoke test for the export matrix UI."""
from __future__ import annotations


# ── Export matrix UI ──────────────────────────────────────────────────────────

def test_export_matrix_format_table():
    from distill.ui.components.export_matrix_ui import _format_table_html, _detect_platform
    platform = _detect_platform()
    assert platform in ("mps", "cuda", "cpu")
    html = _format_table_html(["GGUF (llama.cpp)", "AWQ (4-bit GPU)"])
    assert "GGUF" in html
    assert len(html) > 100
