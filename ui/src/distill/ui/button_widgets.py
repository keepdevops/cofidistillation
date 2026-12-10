"""Buttons the tabs repeat, defined once so they look and behave the same."""
from __future__ import annotations

import gradio as gr


def scan_button() -> gr.Button:
    """Looks for models or artifacts on disk."""
    return gr.Button("🔍 Scan", variant="secondary", scale=0)


def cancel_button() -> gr.Button:
    """Cancels a running job; disabled until one starts."""
    return gr.Button("⏹ Cancel", variant="stop", interactive=False)


def reload_button() -> gr.Button:
    """Re-reads the data a tab shows."""
    return gr.Button("↻ Refresh", variant="secondary", scale=0)
