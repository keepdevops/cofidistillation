"""Stage model, Gantt figure and stepper HTML for the Full Auto tab."""
from __future__ import annotations

import time
from typing import Any
from distill.ui.tokens import (
    COLOR_BLUE_500, COLOR_CYAN_500, COLOR_ERROR, COLOR_PANEL, COLOR_PRIMARY, COLOR_SUCCESS,
    COLOR_SURFACE, COLOR_TEXT, COLOR_TEXT_DIM, COLOR_VIOLET_400, COLOR_VIOLET_500, COLOR_WARNING,
)



STAGES = [
    {"id": "filter",   "label": "Data Filter",        "color": COLOR_PRIMARY},
    {"id": "synth",    "label": "Synthetic Data",      "color": COLOR_VIOLET_500},
    {"id": "sft",      "label": "SFT Warmup",          "color": COLOR_CYAN_500},
    {"id": "distill",  "label": "Distillation",        "color": COLOR_BLUE_500},
    {"id": "align",    "label": "Alignment (opt.)",    "color": COLOR_VIOLET_400},
    {"id": "eval",     "label": "Evaluation",          "color": COLOR_SUCCESS},
    {"id": "export",   "label": "Export",              "color": COLOR_WARNING},
]

stage_state: dict[str, dict[str, Any]] = {
    s["id"]: {"status": "pending", "start": None, "end": None, "duration": None}
    for s in STAGES
}


def reset_stages() -> None:
    for s in STAGES:
        stage_state[s["id"]] = {"status": "pending", "start": None, "end": None, "duration": None}


def mark_stage(stage_id: str, status: str) -> None:
    now = time.time()
    st = stage_state[stage_id]
    st["status"] = status
    if status == "running" and st["start"] is None:
        st["start"] = now
    elif status in ("completed", "failed") and st["start"]:
        st["end"] = now
        st["duration"] = now - st["start"]


def build_gantt_figure() -> Any:
    """Build a horizontal Gantt chart from current stage state."""
    import plotly.graph_objects as go

    fig = go.Figure()
    t0 = time.time()
    y_labels = [s["label"] for s in STAGES]

    status_colors = {
        "pending":   COLOR_PANEL,
        "running":   COLOR_PRIMARY,
        "completed": COLOR_SUCCESS,
        "failed":    COLOR_ERROR,
        "skipped":   COLOR_TEXT_DIM,
    }

    for i, stage in enumerate(STAGES):
        sid   = stage["id"]
        state = stage_state[sid]
        status = state["status"]
        color  = status_colors.get(status, COLOR_PANEL)

        start = state["start"] or t0
        end   = state["end"]   or (t0 + 1 if status == "pending" else t0)
        dur   = max(0.5, (end - start))

        fig.add_trace(go.Bar(
            name=stage["label"],
            x=[dur],
            y=[stage["label"]],
            orientation="h",
            base=[start - t0],
            marker_color=color,
            text=f'{status}{"  %.0fs" % dur if state["duration"] else ""}',
            textposition="inside",
            insidetextanchor="middle",
            showlegend=False,
            hovertemplate=(
                f"<b>{stage['label']}</b><br>"
                f"Status: {status}<br>"
                f"Duration: {state['duration']:.0f}s" if state["duration"] else
                f"<b>{stage['label']}</b><br>Status: {status}<extra></extra>"
            ),
        ))

    fig.update_layout(
        barmode="overlay",
        title="Pipeline Progress",
        xaxis_title="Elapsed (s)",
        yaxis=dict(autorange="reversed", tickfont=dict(size=11)),
        template="plotly_dark",
        paper_bgcolor=COLOR_SURFACE,
        plot_bgcolor=COLOR_SURFACE,
        font=dict(color=COLOR_TEXT),
        margin=dict(l=140, r=20, t=45, b=40),
        height=240,
    )
    return fig


def render_stepper_html() -> str:
    """Return HTML progress stepper for all pipeline stages."""
    icons = {
        "pending":   ("⬜", COLOR_TEXT_DIM),
        "running":   ("🔄", COLOR_PRIMARY),
        "completed": ("✅", COLOR_SUCCESS),
        "failed":    ("❌", COLOR_ERROR),
        "skipped":   ("⏭", COLOR_TEXT_DIM),
    }
    items = []
    for stage in STAGES:
        st = stage_state[stage["id"]]
        icon, color = icons.get(st["status"], ("⬜", COLOR_TEXT_DIM))
        dur = f" ({st['duration']:.0f}s)" if st.get("duration") else ""
        items.append(
            f'<div style="display:flex;align-items:center;gap:.4rem;'
            f'padding:.3rem .5rem;border-radius:.25rem;background:{COLOR_PANEL};margin:.15rem 0">'
            f'  <span style="font-size:1rem">{icon}</span>'
            f'  <span style="color:{color};font-weight:600;font-size:.85rem">'
            f'    {stage["label"]}</span>'
            f'  <span style="color:{COLOR_TEXT_DIM};font-size:.75rem">{dur}</span>'
            f'</div>'
        )
    return '<div class="pipeline-stepper" style="display:flex;flex-direction:column;min-width:200px">' + "".join(items) + "</div>"
