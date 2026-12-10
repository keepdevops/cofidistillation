"""Widgets the dashboard tabs share."""
from __future__ import annotations

import gradio as gr


def run_dir_dropdown(pipeline_dirs: list[str], **kwargs) -> gr.Dropdown:
    """Dropdown of run directories, the first one selected."""
    return gr.Dropdown(
        choices=pipeline_dirs,
        value=pipeline_dirs[0] if pipeline_dirs else None,
        label="Run directory",
        **kwargs,
    )
