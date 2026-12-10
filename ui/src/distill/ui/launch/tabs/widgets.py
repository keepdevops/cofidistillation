"""Form widgets the data tabs share, so they look and behave the same."""
from __future__ import annotations

import gradio as gr


def magpie_backend_radio() -> gr.Radio:
    """Backend choice for Magpie synthesis (Data Prep and Domain Synthesis tabs)."""
    return gr.Radio(
        ["auto", "mlx", "mps"], value="auto",
        label="Backend",
        info="auto picks MLX on Apple Silicon (2-4× faster than MPS)",
    )


def offline_checkbox() -> gr.Checkbox:
    """Run from the local model cache only."""
    return gr.Checkbox(value=False, label="Offline (use cached model)")


def refresh_button() -> gr.Button:
    """Small button next to a dropdown that re-scans its choices."""
    return gr.Button("Refresh", scale=1, size="sm")


def stop_button() -> gr.Button:
    """Stops the job a tab started."""
    return gr.Button("Stop", variant="stop", scale=1)


def status_box() -> gr.Textbox:
    """Read-only job status, starts as ``idle``."""
    return gr.Textbox(value="idle", label="Status", interactive=False)
