"""Widgets the Batch Evaluation and Export tabs share."""
from __future__ import annotations

import gradio as gr


def model_dir_textbox(path: str) -> gr.Textbox:
    """Path of the model the tab works on, prefilled with the loaded one."""
    return gr.Textbox(
        label="Model directory",
        value=path,
        placeholder="/path/to/distilled-model",
    )
