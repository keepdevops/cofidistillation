"""Comparison panel for the Batch Eval tab: baselines, provenance, uncertainty.

Components are always visible and filled with plain values: toggling
visible=True from a handler leaves a stuck "processing" spinner (gradio 6.11).

Do NOT update these components from a page-load or tab-select event: in
gradio 6.11 any such event that writes to a component inside a tab that is
hidden at load freezes the browser (svelte effect_update_depth_exceeded) when
the tab is first opened. So the initial values are computed at build time and
the panel is refreshed only by its button, by leaving a box, and after each
eval run.
"""
from __future__ import annotations

from distill.infra.paths import project_dir
import logging
from pathlib import Path

import gradio as gr
import pandas as pd

from distill.compute.eval.compare import REFERENCE_MODELS_DIR, load_pinned_refs
from distill.compute.eval.compare_provenance import build_comparison

logger = logging.getLogger(__name__)
_PROJECT_ROOT = project_dir()


def _initial(model_dir: str, refs_text: str):
    """Build-time snapshot of the comparison (empty frames if it cannot be built)."""
    try:
        c = build_comparison(model_dir, refs_text)
    except Exception as exc:
        logger.error("Initial comparison failed: %s", exc, exc_info=True)
        return pd.DataFrame(), pd.DataFrame(), f"❌ Comparison failed: `{exc}`"
    m = pd.DataFrame(c.metric_rows, columns=c.metric_headers) if c.metric_headers else pd.DataFrame()
    p = pd.DataFrame(c.prov_rows, columns=c.prov_headers) if c.prov_headers else pd.DataFrame()
    return m, p, c.notes


def build_compare_panel(model_dir: str) -> dict:
    """Render the panel; must be called inside a ``gr.Tab`` context."""
    refs_text = load_pinned_refs(_PROJECT_ROOT)
    m0, p0, n0 = _initial(model_dir, refs_text)
    with gr.Accordion("\U0001f4cb Compare with baselines", open=True):
        gr.Markdown(
            "Put this model next to a **base model** and/or the **teacher** so a number is never read "
            "in isolation. The first reference is the primary comparison. References are saved on the "
            "server when you leave the box. Evaluate a reference once by pointing the eval boxes below at its directory "
            f"(e.g. under `{_PROJECT_ROOT / REFERENCE_MODELS_DIR}`)."
        )
        refs = gr.Textbox(
            label="Reference model directories (one per line; first = primary)",
            lines=3,
            value=refs_text,
            placeholder="reference_models/qwen2-0.5b-instruct",
        )
        refresh_btn = gr.Button("\U0001f504 Refresh comparison", size="sm")
        metrics = gr.Dataframe(label="Metrics (this model vs references)", interactive=False, wrap=True, value=m0)
        prov = gr.Dataframe(label="Provenance: where each number came from", interactive=False, wrap=True, value=p0)
        notes = gr.Markdown(value=n0)
    return {
        "cmp_refs": refs,
        "cmp_refresh_btn": refresh_btn,
        "cmp_metrics": metrics,
        "cmp_prov": prov,
        "cmp_notes": notes,
    }
