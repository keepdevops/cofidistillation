"""One dark Plotly layout for every dashboard chart (template, backgrounds, font colour)."""
from __future__ import annotations

from typing import Any

from distill.ui.tokens import COLOR_SURFACE, COLOR_TEXT

PLOTLY_TEMPLATE = "plotly_dark"


def dark_layout(font_size: int | None = None, **overrides: Any) -> dict[str, Any]:
    """Layout kwargs for ``fig.update_layout``: the shared dark look plus the caller's own title, margins, height, ..."""
    font: dict[str, Any] = {"color": COLOR_TEXT}
    if font_size is not None:
        font["size"] = font_size
    return {
        "template": PLOTLY_TEMPLATE,
        "paper_bgcolor": COLOR_SURFACE,
        "plot_bgcolor": COLOR_SURFACE,
        "font": font,
        **overrides,
    }
