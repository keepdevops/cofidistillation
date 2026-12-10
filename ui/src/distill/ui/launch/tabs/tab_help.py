"""Help tab widget layout — delegates each accordion to a sub-module."""
from __future__ import annotations


import gradio as gr

from distill.ui.algorithm_reference import render_algorithm_reference
from ._help_golden import build_section as _golden
from ._help_configure import build_section as _configure
from ._help_data import build_section as _data
from ._help_eval import build_section as _eval
from ._help_expert import build_section as _expert
from ._help_logs import build_section as _logs
from ._help_faq import build_section as _faq
from distill.ui.tokens import COLOR_EVAL_BORDER



def build_tab_help():
    """Build the Help tab.

    Returns
    -------
    Empty dict — the Help tab contains no interactive widgets that need wiring.
    """
    with gr.Tab("Help"):
        gr.Markdown("# Distillation Launcher — Operation Guide")
        gr.Markdown(
            "**Seven tabs:** Configure & Launch · Data Prep · Domain Synthesis · "
            "Eval · **Expert Pipeline** · Live Logs · Help.  "
            "A progress bar appears on every tab — no need to switch to Live Logs to monitor a run. "
            "Click a section below to expand it."
        )

        _golden()
        _configure()
        _data()
        _eval()
        _expert()
        _logs()
        _faq()

        render_algorithm_reference(
            f'<div style="border-radius:10px;overflow:hidden;border:1px solid {COLOR_EVAL_BORDER};">'
        )

    return {}
