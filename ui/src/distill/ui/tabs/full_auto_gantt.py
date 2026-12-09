"""Full Auto / Golden Pipeline tab with Gantt-style stage visualisation.

Extends the existing domain/full-auto tab with:
  - Interactive Plotly Gantt chart of pipeline stages
  - Real-time stage status updates
  - Ray distributed job controls
  - Pause / resume / cancel
"""
from __future__ import annotations

import logging

import gradio as gr

from .full_auto_gantt_stages import build_gantt_figure, render_stepper_html, reset_stages

logger = logging.getLogger(__name__)


def build_tab() -> None:
    """Render the Full Auto / Golden Pipeline tab."""
    gr.Markdown("## ▶ Full Auto — Golden Pipeline")
    gr.Markdown(
        "Run the complete distillation pipeline end-to-end: "
        "filter → synthesise → SFT → distil → align → eval → export."
    )

    # ── Config ────────────────────────────────────────────────────────────
    gr.Markdown("### Configuration")
    with gr.Row():
        teacher_dd = gr.Dropdown(
            choices=_teacher_choices(), label="Teacher Model",
            value="Qwen/Qwen2-1.5B-Instruct", allow_custom_value=True,
        )
        student_dd = gr.Dropdown(
            choices=_student_choices(), label="Student Model",
            value="Qwen/Qwen2-0.5B-Instruct", allow_custom_value=True,
        )
    with gr.Row():
        backend_dd = gr.Dropdown(
            choices=["mlx", "sft", "minillm", "unsloth", "forward"],
            value="mlx", label="Backend",
        )
        preset_dd  = gr.Dropdown(
            choices=_preset_names(), label="Load Preset", allow_custom_value=False,
        )
        load_btn   = gr.Button("Load", variant="secondary", scale=0)

    skip_align = gr.Checkbox(label="Skip Alignment stage", value=False)
    output_dir = gr.Textbox(label="Output Directory", value="outputs/golden")

    # ── Pipeline Gantt ────────────────────────────────────────────────────
    gr.Markdown("### Pipeline Progress")
    with gr.Row():
        stepper_html = gr.HTML(value=render_stepper_html)
        gantt_plot   = gr.Plot(value=build_gantt_figure, every=3)

    # ── Controls ──────────────────────────────────────────────────────────
    with gr.Row(elem_classes=["no-stack"]):
        start_btn  = gr.Button("▶ Start Golden Pipeline", variant="primary")
        pause_btn  = gr.Button("⏸ Pause",  variant="secondary", interactive=False)
        cancel_btn = gr.Button("⏹ Cancel", variant="stop",      interactive=False)

    status_md = gr.Markdown("*Idle — configure above and press Start.*")

    # ── Ray distributed options ───────────────────────────────────────────
    with gr.Accordion("⚡ Ray Distributed (Ablation Sweep)", open=False):
        _render_ray_panel()

    # ── CLI mirror ────────────────────────────────────────────────────────
    from distill.ui.components.cli_mirror import CliMirror
    mirror = CliMirror("Equivalent CLI")
    cli_box = mirror.render()

    # ── Events ────────────────────────────────────────────────────────────
    def on_start(teacher, student, backend, out_dir, skip_al):
        reset_stages()
        cmd = (
            f"python -m distill.compute.orchestration.agent \\\n"
            f"    --teacher {teacher} --student {student} \\\n"
            f"    --backend {backend} --output_dir {out_dir}"
            + (" --skip-align" if skip_al else "")
        )
        return (
            render_stepper_html(),
            build_gantt_figure(),
            "🔄 Pipeline starting...",
            gr.update(value=cmd),
        )

    def on_preset_load(preset_name):
        try:
            from distill.config.presets import get_preset
            p = get_preset(preset_name)
            return (
                gr.update(value=p.get("teacher", "")),
                gr.update(value=p.get("student", "")),
                gr.update(value=p.get("backend", "mlx")),
            )
        except Exception:
            return gr.update(), gr.update(), gr.update()

    start_btn.click(
        fn=on_start,
        inputs=[teacher_dd, student_dd, backend_dd, output_dir, skip_align],
        outputs=[stepper_html, gantt_plot, status_md, cli_box],
    )
    load_btn.click(
        fn=on_preset_load, inputs=preset_dd,
        outputs=[teacher_dd, student_dd, backend_dd],
    )


def _render_ray_panel() -> None:
    from distill.compute.orchestration.ray_distributed import _has_ray
    has_ray = _has_ray()
    if not has_ray:
        gr.Markdown(
            '<div class="banner-warning">⚠ Ray not installed — sweeps run sequentially. '
            "Run `pip install ray` to enable parallel execution.</div>"
        )

    gr.Markdown("Run ablation sweeps across learning rates, LoRA ranks, or backends in parallel.")
    with gr.Row():
        sweep_param = gr.Dropdown(
            choices=["lr", "lora_rank", "backend", "epochs"],
            value="lr", label="Sweep Parameter",
        )
        sweep_values = gr.Textbox(
            label="Values (comma-separated)",
            value="1e-4,2e-4,5e-4",
        )
        max_parallel = gr.Slider(1, 4, value=2, step=1, label="Max Parallel Jobs")

    sweep_btn    = gr.Button("🔀 Run Sweep", variant="secondary")
    sweep_status = gr.Markdown("")

    def do_sweep(teacher, student, backend, out_dir, param, values_str, max_par):
        try:
            vals = [v.strip() for v in values_str.split(",") if v.strip()]
            from distill.compute.orchestration.ray_distributed import DistillJob, build_sweep, run_jobs_parallel
            base = DistillJob(
                job_id="sweep_base", backend=backend, teacher=teacher,
                student=student, dataset="yahma/alpaca-cleaned", output_dir=out_dir,
            )
            grid = {param: vals}
            jobs = build_sweep(base, grid)
            statuses: dict[str, str] = {}

            def cb(jid, status):
                statuses[jid] = status

            results = run_jobs_parallel(jobs, max_parallel=int(max_par), progress_cb=cb)
            n_ok  = sum(1 for r in results if r.success)
            return f"✅ Sweep complete: {n_ok}/{len(results)} succeeded"
        except Exception as exc:
            return f"❌ Sweep failed: {exc}"

    # Capture outer scope inputs (limited — Gradio doesn't share state across accordions easily)
    sweep_btn.click(
        fn=lambda p, v, mp: do_sweep("", "", "mlx", "outputs/sweep", p, v, mp),
        inputs=[sweep_param, sweep_values, max_parallel],
        outputs=sweep_status,
    )


def _teacher_choices() -> list[str]:
    try:
        from distill.config.presets import KNOWN_TEACHERS
        return KNOWN_TEACHERS
    except Exception:
        return []


def _student_choices() -> list[str]:
    try:
        from distill.config.presets import KNOWN_STUDENTS
        return KNOWN_STUDENTS
    except Exception:
        return []


def _preset_names() -> list[str]:
    try:
        from distill.config.presets import preset_names
        return preset_names()
    except Exception:
        return []
