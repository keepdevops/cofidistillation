"""Widgets and updates the two export tabs (Swarm and Quantize) share."""
from __future__ import annotations

import gradio as gr

from distill.ui.tabs.swarm_utils import DEFAULT_EXPORT_FORMATS, EXPORT_FORMATS


def target_formats_checkbox() -> gr.CheckboxGroup:
    return gr.CheckboxGroup(choices=EXPORT_FORMATS, value=DEFAULT_EXPORT_FORMATS, label="Target Formats")


def path_choices_update(paths: list[str]) -> dict:
    """Dropdown update after a scan: the found paths, the first one selected."""
    return gr.update(choices=paths, value=paths[0] if paths else "")
