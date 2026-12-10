"""The live loss and gradient-norm charts shown on the Live Logs and Expert Pipeline tabs."""
from __future__ import annotations

import gradio as gr
import pandas as pd


def build_loss_grad_plots() -> tuple[gr.LinePlot, gr.LinePlot]:
    """Two empty line plots (training loss, gradient norm) to be updated while a run streams."""
    loss_plot = gr.LinePlot(
        value=pd.DataFrame({"step": [0], "loss": [0.0]}),
        x="step", y="loss", title="Training Loss",
        x_title="Step", y_title="Loss", height=220, min_width=300,
    )
    grad_plot = gr.LinePlot(
        value=pd.DataFrame({"step": [0], "grad_norm": [0.0]}),
        x="step", y="grad_norm", title="Gradient Norm",
        x_title="Step", y_title="Grad Norm", height=220, min_width=300,
    )
    return loss_plot, grad_plot
