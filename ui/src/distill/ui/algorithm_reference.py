"""The embedded "Algorithm Reference" panel the two Help tabs share."""
from __future__ import annotations

import base64
import logging

import gradio as gr

logger = logging.getLogger(__name__)


def render_algorithm_reference(wrapper_open: str) -> None:
    """Heading plus the algorithm page in an iframe; ``wrapper_open`` is the opening tag of the div around it."""
    gr.Markdown("---\n### Algorithm Reference")
    try:
        from distill.ui.show_algorithms import ALGORITHMS, build_html as _build_html_help
        b64 = base64.b64encode(_build_html_help(ALGORITHMS).encode("utf-8")).decode("ascii")
        gr.HTML(
            f"{wrapper_open}"
            f'<iframe src="data:text/html;base64,{b64}" '
            f'style="width:100%;height:80vh;border:none;" '
            f'sandbox="allow-scripts"></iframe>'
            f"</div>"
        )
    except Exception as exc:
        logger.error("Could not load algorithms in help tab: %s", exc, exc_info=True)
        gr.Markdown(f"\u26a0\ufe0f Could not load algorithms: `{exc}`")
