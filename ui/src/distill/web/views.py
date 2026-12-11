"""HTML for the page and its htmx fragments. Every dynamic value goes through html.escape."""
from __future__ import annotations

from html import escape as e
from pathlib import Path

from distill.compute.backend_choices import TRAIN_BACKENDS
from distill.config.presets import KNOWN_STUDENTS, KNOWN_TEACHERS
from distill.infra.config import cfg
from distill.infra.thermal_risk import risk_for_peak
from distill.web.jobs import RunForm, dataset_choices, model_choices

_CSS = Path(__file__).parent / "static" / "web.css"
_EXPORTS = ["none", "gguf", "coreml", "mlx", "all"]


def _opts(values: list[str], chosen: str) -> str:
    return "".join(f'<option{" selected" if v == chosen else ""}>{e(v)}</option>' for v in values)


def message(text: str, ok: bool = False) -> str:
    return f'<div class="msg {"ok" if ok else "err"}" role="status">{e(text)}</div>' if text else ""


def page() -> str:
    d = RunForm()
    live = "".join(f'<section><h2>{t}</h2><div id="{i}" hx-get="{u}" hx-trigger="load, every {s}" hx-swap="innerHTML"></div></section>'
                   for i, u, s, t in (("job", "/job", "2s", "Run"), ("experiments", "/experiments", "30s", "Experiments")))
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<title>Distill</title><meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="stylesheet" href="/static/web.css?v={_CSS.stat().st_mtime_ns}"><script src="/static/htmx.min.js"></script></head><body>
<header><h1>Distill</h1><span id="thermal" hx-get="/thermal" hx-trigger="load, every 15s" hx-swap="innerHTML">…</span></header>
<main><div><section><h2>New run</h2>
<form hx-post="/run" hx-target="#run-msg" hx-swap="innerHTML" hx-disabled-elt="find button">
<label>Teacher<select name="teacher">{_opts(model_choices(KNOWN_TEACHERS, cfg.models.open_teacher), d.teacher)}</select></label>
<label>Student<select name="student">{_opts(model_choices(KNOWN_STUDENTS, cfg.models.open_student), d.student)}</select></label>
<label>Backend<select name="backend">{_opts(TRAIN_BACKENDS, d.backend)}</select></label>
<label>Dataset (type or pick)<input name="dataset" value="{e(d.dataset)}" list="datasets" autocomplete="off"></label>
<datalist id="datasets">{"".join(f"<option value=\"{e(x)}\">" for x in dataset_choices())}</datalist>
<label>Max samples<input name="max_samples" type="number" min="1" value="{d.max_samples}"></label>
<label>Epochs<input name="epochs" type="number" min="1" value="{d.epochs}"></label>
<label>Learning rate<input name="learning_rate" value="{d.learning_rate}"></label>
<label>LoRA rank<input name="lora_r" type="number" min="1" value="{d.lora_r}"></label>
<label>Output folder (blank = default)<input name="output_dir" value=""></label>
<label>Export after<select name="export">{_opts(_EXPORTS, d.export)}</select></label>
<label><input name="offline" type="checkbox"> Offline (no network)</label>
<button type="submit">Start distillation</button><span class="htmx-indicator"> starting…</span></form>
<div id="run-msg"></div>
<form hx-post="/cancel" hx-target="#run-msg" hx-swap="innerHTML" hx-disabled-elt="find button">
<button class="stop" type="submit">Stop run</button></form></section></div>
<div>{live}</div></main></body></html>"""


def thermal(snap: dict) -> str:
    if not snap.get("available"):
        return f'<span class="pill warn">thermal unavailable: {e(str(snap.get("error", "")))}</span>'
    peak = max(snap["cpu_temp"], snap["gpu_temp"], snap["soc_temp"])
    cls = {"high": "bad", "medium": "warn", "low": "ok"}[risk_for_peak(peak)]   # same rule as the watchdog and the Lean model
    return (f'<span class="pill {cls}">CPU {snap["cpu_temp"]:.0f}° · GPU {snap["gpu_temp"]:.0f}° · '
            f'{snap["total_power"]:.0f} W</span>')


def sparkline(series: list[tuple[int, float]]) -> str:
    if len(series) < 2:
        return '<svg class="spark" role="img" aria-label="loss chart: waiting for data"></svg>'
    xs, ys = [s for s, _ in series], [v for _, v in series]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    sx, sy = max(x1 - x0, 1), max(y1 - y0, 1e-9)
    pts = " ".join(f"{(x - x0) / sx * 100:.1f},{(1 - (y - y0) / sy) * 40 + 2:.1f}" for x, y in series)
    return (f'<svg class="spark" viewBox="0 0 100 44" preserveAspectRatio="none" role="img" '
            f'aria-label="loss {y0:.3f} to {y1:.3f}"><polyline points="{pts}"/></svg>')


def job(s: dict) -> str:
    if not s["started"]:
        return '<p class="msg">No run yet. Fill in the form and press Start.</p>'
    state = "running" if s["running"] else f"finished, exit code {s['exit']}"
    cls = "warn" if s["running"] else "ok" if s["exit"] == 0 else "bad"
    last = s["series"][-1] if s["series"] else None
    kv = (f'<div class="kv"><div><span>State</span><b class="pill {cls}">{e(state)}</b></div>'
          f'<div><span>Step</span>{last[0] if last else "–"}</div>'
          f'<div><span>Loss</span>{f"{last[1]:.4f}" if last else "–"}</div></div>')
    log = e("\n".join(s["log"][-120:]))
    return (f'{kv}<p>{sparkline(s["series"])}</p><pre id="log">{log}</pre>'
            f'<script>var l=document.getElementById("log");l.scrollTop=l.scrollHeight</script>')


def experiments(rows: list[dict]) -> str:
    if not rows:
        return '<p class="msg">No runs logged yet.</p>'
    body = ""
    for r in reversed(rows):
        cfg, m = r.get("config", {}), r.get("metrics", {})
        ev = m.get("eval_loss")
        body += (f'<tr><td>{e(str(r.get("timestamp", ""))[:16])}</td><td>{e(str(cfg.get("backend", "")))}</td>'
                 f'<td>{e(str(cfg.get("student", "")))}</td><td>{e(str(cfg.get("max_samples", "")))}</td>'
                 f'<td>{f"{ev:.3f}" if isinstance(ev, (int, float)) else "–"}</td></tr>')
    return ('<table><thead><tr><th>When</th><th>Backend</th><th>Student</th><th>Samples</th><th>Eval loss</th></tr></thead>'
            f'<tbody>{body}</tbody></table>')
