"""Widgets the dashboard tabs share."""
from __future__ import annotations

import gradio as gr


def load_refresh_button() -> gr.Button:
    """Button beside a run picker that (re)loads the tab's data."""
    return gr.Button("Load / Refresh", scale=1)


def run_dir_dropdown(pipeline_dirs: list[str], **kwargs) -> gr.Dropdown:
    """Dropdown of run directories, the first one selected."""
    return gr.Dropdown(
        choices=pipeline_dirs,
        value=pipeline_dirs[0] if pipeline_dirs else None,
        label="Run directory",
        **kwargs,
    )
