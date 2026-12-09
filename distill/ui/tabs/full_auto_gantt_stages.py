"""Stage model, Gantt figure and stepper HTML for the Full Auto tab."""
from __future__ import annotations

import time
from typing import Any


# ── Pipeline stage definitions ─────────────────────────────────────────────────

STAGES = [
    {"id": "filter",   "label": "Data Filter",        "color": "#6366f1"},
    {"id": "synth",    "label": "Synthetic Data",      "color": "#8b5cf6"},
    {"id": "sft",      "label": "SFT Warmup",          "color": "#06b6d4"},
    {"id": "distill",  "label": "Distillation",        "color": "#3b82f6"},
    {"id": "align",    "label": "Alignment (opt.)",    "color": "#a78bfa"},
    {"id": "eval",     "label": "Evaluation",          "color": "#22c55e"},
    {"id": "export",   "label": "Export",              "color": "#f59e0b"},
]

_stage_state: dict[str, dict[str, Any]] = {
    s["id"]: {"status": "pending", "start": None, "end": None, "duration": None}
    for s in STAGES
}


def _reset_stages() -> None:
    for s in STAGES:
        _stage_state[s["id"]] = {"status": "pending", "start": None, "end": None, "duration": None}


def _mark_stage(stage_id: str, status: str) -> None:
    now = time.time()
    st = _stage_state[stage_id]
    st["status"] = status
    if status == "running" and st["start"] is None:
        st["start"] = now
    elif status in ("completed", "failed") and st["start"]:
        st["end"] = now
        st["duration"] = now - st["start"]


def _build_gantt_figure() -> Any:
    """Build a horizontal Gantt chart from current stage state."""
    import plotly.graph_objects as go

    fig = go.Figure()
    t0 = time.time()
    y_labels = [s["label"] for s in STAGES]

    status_colors = {
        "pending":   "#1e293b",
        "running":   "#6366f1",
        "completed": "#22c55e",
        "failed":    "#ef4444",
        "skipped":   "#475569",
    }

    for i, stage in enumerate(STAGES):
        sid   = stage["id"]
        state = _stage_state[sid]
        status = state["status"]
        color  = status_colors.get(status, "#1e293b")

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
        paper_bgcolor="#1e1e2e",
        plot_bgcolor="#1e1e2e",
        font=dict(color="#e2e8f0"),
        margin=dict(l=140, r=20, t=45, b=40),
        height=240,
    )
    return fig


def _stepper_html() -> str:
    """Return HTML progress stepper for all pipeline stages."""
    icons = {
        "pending":   ("⬜", "#475569"),
        "running":   ("🔄", "#6366f1"),
        "completed": ("✅", "#22c55e"),
        "failed":    ("❌", "#ef4444"),
        "skipped":   ("⏭", "#475569"),
    }
    items = []
    for stage in STAGES:
        st = _stage_state[stage["id"]]
        icon, color = icons.get(st["status"], ("⬜", "#475569"))
        dur = f" ({st['duration']:.0f}s)" if st.get("duration") else ""
        items.append(
            f'<div style="display:flex;align-items:center;gap:.4rem;'
            f'padding:.3rem .5rem;border-radius:.25rem;background:#1e293b;margin:.15rem 0">'
            f'  <span style="font-size:1rem">{icon}</span>'
            f'  <span style="color:{color};font-weight:600;font-size:.85rem">'
            f'    {stage["label"]}</span>'
            f'  <span style="color:#475569;font-size:.75rem">{dur}</span>'
            f'</div>'
        )
    return '<div class="pipeline-stepper" style="display:flex;flex-direction:column;min-width:200px">' + "".join(items) + "</div>"
