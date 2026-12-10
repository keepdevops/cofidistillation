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


def status_box(label: str = "Status") -> gr.Textbox:
    """Read-only job status, starts as ``idle``."""
    return gr.Textbox(value="idle", label=label, interactive=False)


def run_status_box() -> gr.Textbox:
    """Status of the training run the Configure and Logs tabs follow."""
    return status_box("Run status")


def kd_temperature_slider(t) -> gr.Slider:
    """KD temperature, defaulting from the training config ``t``."""
    return gr.Slider(0.5, 2.0, value=t.kd_temperature, step=0.1, label="KD temperature")


def learning_rate_number(t) -> gr.Number:
    """Learning rate, defaulting from the training config ``t``."""
    return gr.Number(value=t.learning_rate, label="Learning rate", precision=6)


def eval_batch_slider() -> gr.Slider:
    """Evaluation batch size."""
    return gr.Slider(1, 32, value=cfg.eval.batch_size, step=1, label="Batch size")
