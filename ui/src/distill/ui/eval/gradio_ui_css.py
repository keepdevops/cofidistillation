"""CSS constants for the Universal Gradio UI."""

from distill.ui.tokens import (
    COLOR_EVAL_ACCENT, COLOR_EVAL_ACCENT_2, COLOR_EVAL_BG, COLOR_EVAL_BG_ALT, COLOR_EVAL_BORDER,
    COLOR_EVAL_CARD, COLOR_EVAL_ERR, COLOR_EVAL_MUTED, COLOR_EVAL_OK, COLOR_EVAL_OUTPUT,
    COLOR_EVAL_TEXT_STRONG,
)


CUSTOM_CSS = f"""
/* ── Global ─────────────────────────────────────────────── */
.gradio-container {{ font-family: 'Segoe UI', system-ui, -apple-system, sans-serif !important; }}

/* ── Header banner ──────────────────────────────────────── */
.app-header {{
    background: linear-gradient(135deg, {COLOR_EVAL_BG_ALT} 0%, {COLOR_EVAL_BG} 100%);
    border: 1px solid {COLOR_EVAL_BORDER};
    border-radius: 12px;
    padding: 1.4rem 2rem;
    margin-bottom: 0.5rem;
}}
.app-header h1 {{
    font-size: 1.6rem;
    font-weight: 700;
    background: linear-gradient(135deg, {COLOR_EVAL_ACCENT}, {COLOR_EVAL_ACCENT_2});
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0 0 0.25rem 0;
}}
.app-header {{
    --header-fg: {COLOR_EVAL_MUTED};
    --header-fg-strong: {COLOR_EVAL_TEXT_STRONG};
}}
.app-header p {{ color: var(--header-fg); font-size: 0.9rem; margin: 0; }}
/* bold/linked/code words inside the subtitle otherwise take the theme's dark text colour */
.app-header p strong, .app-header p b, .app-header p a, .app-header p code {{
    color: var(--header-fg-strong) !important;
}}

/* ── Tabs ────────────────────────────────────────────────── */
.tab-nav button {{
    font-weight: 600 !important;
    font-size: 0.88rem !important;
    letter-spacing: 0.02em;
}}
.tab-nav button.selected {{
    border-bottom: 3px solid {COLOR_EVAL_ACCENT} !important;
    color: {COLOR_EVAL_ACCENT} !important;
}}

/* ── Cards / panels ─────────────────────────────────────── */
.card {{
    background: {COLOR_EVAL_CARD};
    border: 1px solid {COLOR_EVAL_BORDER};
    border-radius: 10px;
    padding: 1.2rem 1.5rem;
}}

/* ── Status box ─────────────────────────────────────────── */
.status-ok  textarea {{ border-left: 4px solid {COLOR_EVAL_OK} !important; color: {COLOR_EVAL_OK} !important; }}
.status-err textarea {{ border-left: 4px solid {COLOR_EVAL_ERR} !important; color: {COLOR_EVAL_ERR} !important; }}

/* ── Buttons ─────────────────────────────────────────────── */
.btn-primary {{ border-radius: 8px !important; font-weight: 600 !important; }}
.generate-row {{ gap: 1rem; align-items: flex-end; }}

/* ── Output box ─────────────────────────────────────────── */
.output-box {{
    --output-bg: {COLOR_EVAL_OUTPUT};
    --output-fg: {COLOR_EVAL_TEXT_STRONG};
    --output-border: {COLOR_EVAL_BORDER};
}}
.output-box textarea {{
    background: var(--output-bg) !important;
    color: var(--output-fg) !important;
    -webkit-text-fill-color: var(--output-fg) !important;  /* beats disabled/dimmed text of non-interactive boxes */
    opacity: 1 !important;
    border: 1px solid var(--output-border) !important;
    border-radius: 8px !important;
    font-family: 'SF Mono', 'Fira Code', monospace !important;
    font-size: 0.88rem !important;
}}

/* ── Algo iframe container ───────────────────────────────── */
.algo-frame {{ border-radius: 10px; overflow: hidden; border: 1px solid {COLOR_EVAL_BORDER}; }}
"""
