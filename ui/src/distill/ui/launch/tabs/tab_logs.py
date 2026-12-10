"""Live Logs tab widget layout."""
from __future__ import annotations

import gradio as gr

from .live_plots import build_loss_grad_plots
from .widgets import run_status_box


def build_tab_logs():
    """Build the Live Logs tab.

    Returns
    -------
    dict of all live-logs widgets required for event wiring.
    """
    with gr.Tab("Live Logs"):
        training_progress = gr.HTML(value="")
        with gr.Row():
            loss_plot, grad_plot = build_loss_grad_plots()
        log_box = gr.Textbox(
            value="",
            label="Output",
            lines=25,
            max_lines=25,
            interactive=False,
            autoscroll=True,
        )
        log_status = run_status_box()
        clear_btn  = gr.Button("Clear log")

    return {
        "training_progress": training_progress,
        "loss_plot": loss_plot,
        "grad_plot": grad_plot,
        "log_box": log_box,
        "log_status": log_status,
        "clear_btn": clear_btn,
    }
