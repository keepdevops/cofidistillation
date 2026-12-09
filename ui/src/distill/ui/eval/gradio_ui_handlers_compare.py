"""Handlers for the comparison panel (kept apart for the 300-LOC constraint)."""
from __future__ import annotations

import logging

import gradio as gr
import pandas as pd

from distill.compute.eval.compare import save_pinned_refs
from distill.compute.eval.compare_provenance import build_comparison
from .gradio_ui_tab_compare import _PROJECT_ROOT

logger = logging.getLogger(__name__)


def make_compare_fn():
    """Return fn(model_dir, refs_text) -> (metrics_df, provenance_df, notes_md)."""

    def compare_fn(model_dir: str, refs_text: str):
        try:
            c = build_comparison(model_dir, refs_text)
        except Exception as exc:
            logger.error("Comparison failed: %s", exc, exc_info=True)
            gr.Warning(f"Comparison failed: {exc}")
            return pd.DataFrame(), pd.DataFrame(), f"❌ Comparison failed: `{exc}` (see server log)"
        metrics = pd.DataFrame(c.metric_rows, columns=c.metric_headers) if c.metric_headers else pd.DataFrame()
        prov = pd.DataFrame(c.prov_rows, columns=c.prov_headers) if c.prov_headers else pd.DataFrame()
        return metrics, prov, c.notes

    return compare_fn


def save_refs(text: str) -> None:
    """Persist the pinned references on the server (called when the box loses focus)."""
    try:
        save_pinned_refs(_PROJECT_ROOT, text)
    except OSError as exc:
        logger.warning("save_refs: %s: %s", type(exc).__name__, exc)
        gr.Warning(f"Could not save references: {exc}")
