"""Form widgets the data tabs share, so they look and behave the same."""
from __future__ import annotations

import gradio as gr

from distill.infra.config import cfg


def magpie_backend_radio() -> gr.Radio:
    """Backend choice for Magpie synthesis (Data Prep and Domain Synthesis tabs)."""
    return gr.Radio(
        ["auto", "mlx", "mps"], value="auto",
        label="Backend",
        info="auto picks MLX on Apple Silicon (2-4× faster than MPS)",
    )


def offline_checkbox(label: str = "Offline (use cached model)") -> gr.Checkbox:
    """Run from the local model cache only."""
    return gr.Checkbox(value=False, label=label)


def plain_offline_checkbox() -> gr.Checkbox:
    """The short "Offline" form used on the filter and eval rows."""
    return offline_checkbox("Offline")


def min_response_words_slider() -> gr.Slider:
    """Shortest response the quality filter keeps."""
    return gr.Slider(5, 100, value=cfg.filter.min_response_words, step=5, label="Min response words")


def refresh_button() -> gr.Button:
    """Small button next to a dropdown that re-scans its choices."""
    return gr.Button("Refresh", scale=1, size="sm")


def stop_button() -> gr.Button:
    """Stops the job a tab started."""
    return gr.Button("Stop", variant="stop", scale=1)


def status_box() -> gr.Textbox:
    """Read-only job status, starts as ``idle``."""
    return gr.Textbox(value="idle", label="Status", interactive=False)
