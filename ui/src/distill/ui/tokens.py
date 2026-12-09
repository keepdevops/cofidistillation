"""Design tokens (colours, spacing, fonts) shared by every UI framework.

No framework imports here, so Gradio, Reflex and plain-HTML builders can all use it.
Use these names instead of hex or rgba() literals; ``rgba(token, alpha)`` makes a translucent variant.
"""
from __future__ import annotations

# ── Brand and status ────────────────────────────────────────────────────────────
COLOR_PRIMARY = "#6366f1"
COLOR_PRIMARY_DARK = "#4f46e5"
COLOR_PRIMARY_LIGHT = "#818cf8"
COLOR_SUCCESS = "#22c55e"
COLOR_WARNING = "#f59e0b"
COLOR_ERROR = "#ef4444"

# ── Main dark palette: text, surfaces, borders ──────────────────────────────────
COLOR_TEXT = "#e2e8f0"
COLOR_TEXT_MUTED = "#94a3b8"
COLOR_TEXT_DIM = "#475569"
COLOR_SURFACE = "#1e1e2e"
COLOR_SURFACE_ALT = "#2a2a3e"
COLOR_PANEL = "#1e293b"          # cards, progress tracks, dividers
COLOR_BORDER = "#374151"
COLOR_BG_DEEP = "#0f0f1a"
COLOR_BG_PAGE = "#0f172a"
COLOR_WHITE = "#ffffff"
COLOR_BLACK = "#000000"

# ── Accents ─────────────────────────────────────────────────────────────────────
COLOR_INDIGO_200 = "#c7d2fe"
COLOR_INDIGO_300 = "#a5b4fc"
COLOR_VIOLET_400 = "#a78bfa"
COLOR_VIOLET_500 = "#8b5cf6"
COLOR_BLUE_500 = "#3b82f6"
COLOR_CYAN_200 = "#a5f3fc"
COLOR_CYAN_500 = "#06b6d4"
COLOR_EMERALD_400 = "#34d399"

# ── Light progress bar ──────────────────────────────────────────────────────────
COLOR_BLUE_600 = "#2563eb"
COLOR_GREEN_600 = "#16a34a"
COLOR_GRAY_500 = "#6b7280"
COLOR_GRAY_200 = "#e5e7eb"

# ── Eval tab and algorithm viewer palette ───────────────────────────────────────
COLOR_EVAL_BG = "#0f1117"
COLOR_EVAL_BG_ALT = "#1a1d2e"
COLOR_EVAL_CARD = "#1a1d27"
COLOR_EVAL_BORDER = "#2a2d3e"
COLOR_EVAL_OUTPUT = "#13151f"
COLOR_EVAL_TAG = "#2d2f45"
COLOR_EVAL_ACCENT = "#7c6af7"
COLOR_EVAL_ACCENT_2 = "#4fc3f7"
COLOR_EVAL_TEXT = "#e2e4f0"
COLOR_EVAL_TEXT_STRONG = "#e6e8f2"
COLOR_EVAL_MUTED = "#8b8fa8"
COLOR_EVAL_OK = "#4caf50"
COLOR_EVAL_ERR = "#f44336"

# ── Spacing, radius, fonts ──────────────────────────────────────────────────────
SPACING_SM = "0.5rem"
SPACING_MD = "1rem"
SPACING_LG = "1.5rem"
RADIUS = "0.5rem"
FONT_MONO = "'JetBrains Mono', 'Fira Code', 'Cascadia Code', monospace"


def rgba(color: str, alpha: float | str) -> str:
    """Return ``rgba(r,g,b,alpha)`` for a ``#rrggbb`` token."""
    h = color.lstrip("#")
    assert len(h) == 6, f"rgba() needs a #rrggbb token, got {color!r}"
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"
