"""Training-log progress parsing and the compact progress-bar HTML, shared by both UIs."""
from __future__ import annotations

import re
from distill.ui.tokens import COLOR_BLUE_600, COLOR_GRAY_200, COLOR_GRAY_500, COLOR_GREEN_600


def parse_progress_from_log(log_text: str) -> tuple[float, str]:
    """Return (fraction 0–1, label) from the last progress indicator in log_text."""
    m = list(re.finditer(r'\b(\d{1,3})%\|', log_text))
    if m:
        pct = int(m[-1].group(1))
        return pct / 100, f"{pct}%"
    m = list(re.finditer(r'[Ss]tep\s+(\d+)\s*/\s*(\d+)', log_text))
    if m:
        x, y = int(m[-1].group(1)), int(m[-1].group(2))
        return (x / y if y > 0 else 0.0), f"Step {x}/{y}"
    m = list(re.finditer(r'[Ee]poch[:\s]+(\d+)\s*/\s*(\d+)', log_text))
    if m:
        x, y = int(m[-1].group(1)), int(m[-1].group(2))
        return (x / y if y > 0 else 0.0), f"Epoch {x}/{y}"
    m = list(re.finditer(r'[Pp]rogress[:\s]+(\d+)%', log_text))
    if m:
        pct = int(m[-1].group(1))
        return pct / 100, f"{pct}%"
    return 0.0, ""


def progress_bar_html(fraction: float, label: str, running: bool = True) -> str:
    """Return an HTML snippet for a compact progress bar, or '' when idle."""
    if not running and not label:
        return ""
    pct = max(0, min(100, int(fraction * 100)))
    color = COLOR_BLUE_600 if running else COLOR_GREEN_600
    status = label or ("Running…" if running else "Done")
    return (
        '<div style="margin:4px 0 6px;">'
        '<div style="display:flex;justify-content:space-between;font-size:11px;'
        f'color:{COLOR_GRAY_500};margin-bottom:2px;">'
        f'<span>{status}</span><span>{pct}%</span></div>'
        f'<div style="background:{COLOR_GRAY_200};border-radius:3px;height:6px;overflow:hidden;">'
        f'<div style="width:{pct}%;background:{color};height:6px;'
        'border-radius:3px;transition:width 0.3s ease;"></div>'
        '</div></div>'
    )
