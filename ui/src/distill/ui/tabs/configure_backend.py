"""Configure Backend tab — combined backend picker + LoRA panel + export matrix.

The single place where users set up the full training + export configuration
before launching a run. Integrates:
  - Hardware-aware backend recommendation (from hybrid_selector)
  - LoRA/QLoRA panel with live VRAM estimation
  - Export format matrix
  - CLI mirror showing the equivalent command
"""
from __future__ import annotations

import logging

import gradio as gr
from ._choices import student_choices, teacher_choices
from distill.ui.tokens import COLOR_TEXT_MUTED
from distill.infra.config import cfg
from distill.config.presets import DEFAULT_OUTPUT_DIR

logger = logging.getLogger(__name__)


def build_tab() -> None:
    """Render the Configure Backend tab inside the current gr.Blocks context."""
    gr.Markdown("## 🎛 Configure Backend & LoRA")
    gr.Markdown(
        "Hardware-aware configuration for training backend, LoRA adapters, "
        "and export targets. All settings update the CLI mirror in real-time."
    )

    _render_hw_recommendation()

    gr.Markdown("### 1. Backend & Models")
    with gr.Row():
        backend_dd = gr.Dropdown(
            choices=_backend_choices(),
            value="mlx",
            label="Training Backend",
        )
        teacher_dd = gr.Dropdown(
            choices=teacher_choices(), label="Teacher Model",
            allow_custom_value=True, value=cfg.models.open_teacher,
        )
        student_dd = gr.Dropdown(
            choices=student_choices(), label="Student Model",
            allow_custom_value=True, value=cfg.models.open_student,
        )

    backend_info = gr.HTML(value=lambda: _backend_info_html("mlx"))
    backend_dd.change(fn=_backend_info_html, inputs=backend_dd, outputs=backend_info)

    gr.Markdown("### 2. Training Hyperparameters")
    with gr.Row():
        epochs     = gr.Slider(1, 20,    value=cfg.training.epochs,             step=1, label="Epochs")
        lr         = gr.Number(value=cfg.training.learning_rate,                       label="Learning Rate")
        batch_size = gr.Slider(1, 32,    value=cfg.training.batch_size_mlx,     step=1, label="Batch Size")
        grad_accum = gr.Slider(1, 32,    value=cfg.training.grad_accumulation,  step=1, label="Grad Accum")
        seq_len    = gr.Slider(64, 4096, value=cfg.eval.max_length,             step=64, label="Max Length")

    gr.Markdown("### 3. LoRA / QLoRA")
    from distill.ui.components.lora_config import LoRAPanel
    lora_panel = LoRAPanel()
    lora_widgets = lora_panel.render(backend="mlx")

    backend_dd.change(
        fn=lambda b, s: lora_panel.set_context(backend=b, student=s) or
                        lora_panel._widgets and gr.update(),
        inputs=[backend_dd, student_dd], outputs=[],
    )

    gr.Markdown("### 4. Export Formats")
    from distill.ui.components.export_matrix_ui import ExportMatrixUI
    export_matrix = ExportMatrixUI()
    fmt_checkbox, compat_html = export_matrix.render(compact=False)

    output_dir = gr.Textbox(
        label="Output Directory", value=DEFAULT_OUTPUT_DIR,
    )

    gr.Markdown("### 5. Generated CLI Command")
    cli_box = gr.Code(label="", language="shell", interactive=False,
                      elem_classes=["cli-mirror"])

    apply_btn = gr.Button("✅ Apply & Save Config", variant="primary")
    status_md = gr.Markdown("")

    _cli_inputs = [backend_dd, teacher_dd, student_dd, epochs, lr, batch_size,
                   grad_accum, seq_len, lora_widgets.rank, lora_widgets.alpha,
                   lora_widgets.use_qlora, output_dir]

    def update_cli(*args):
        return build_agent_cmd(*args)

    for w in _cli_inputs:
        w.change(fn=update_cli, inputs=_cli_inputs, outputs=cli_box)

    def on_apply(*args):
        try:
            from distill.ui.state_manager import update_config
            from distill.ui.core.event_bus import bus, Topic
            (backend, teacher, student, ep, lr_val, bs, ga, sl,
             rank, alpha, qlora, out_dir) = args
            update_config(
                backend=backend, teacher=teacher, student=student,
                epochs=int(ep), lr=float(lr_val), batch_size=int(bs),
                output_dir=out_dir,
            )
            bus.emit(Topic.CONFIG_LOADED, {
                "backend": backend, "teacher": teacher, "lora_rank": int(rank)
            }, source="configure_backend")
            return "✅ Config saved to active session"
        except Exception as exc:
            logger.warning("on_apply: %s: %s", type(exc).__name__, exc)
            return f"❌ {exc}"

    apply_btn.click(fn=on_apply, inputs=_cli_inputs, outputs=status_md)


def build_agent_cmd(backend, teacher, student, ep, lr_val, bs, ga, sl, rank, alpha, qlora, out_dir) -> str:
    """The orchestration-agent command line for the chosen settings."""
    # The agent has no teacher/student/max_length/lora_alpha/qlora flags: it takes --open
    # for the open model pair and reads the rest from the config the Apply button saves.
    is_open = (teacher, student) == cfg.models.teacher_student(True)
    return (
        f"python -m distill.compute.orchestration.agent \\\n"
        f"    --backend {backend} \\\n"
        f"    --output_dir {out_dir} \\\n"
        f"    --epochs {int(ep)} --learning_rate {lr_val} \\\n"
        f"    --batch_size {int(bs)} --grad_acc {int(ga)} \\\n"
        f"    --lora_r {int(rank)}"
        + (" --open" if is_open else "")
    )


def _render_hw_recommendation() -> None:
    try:
        from distill.compute.training.backends.hybrid_selector import select_backend
        from distill.ui.components.hardware_gauges import build_gauges_html
        rec = select_backend()
        backend = rec["backend"]
        rationale = rec["rationale"]
        warnings = rec.get("warnings", [])
        warn_html = "".join(
            f'<div class="banner-warning">⚠ {w}</div>' for w in warnings
        )
        html = (
            f'<div style="margin-bottom:.75rem">'
            f'  <span class="pill pill-blue">⚡ Recommended: {backend.upper()}</span>'
            f'  <span style="color:{COLOR_TEXT_MUTED};font-size:.8rem;margin-left:.5rem">'
            f'    {rationale}</span>'
            f'</div>{warn_html}'
        )
        gr.HTML(value=html)
        gr.HTML(value=build_gauges_html)
    except Exception as exc:
        logger.warning("hw recommendation failed: %s", exc)


def _backend_info_html(backend: str) -> str:
    from distill.infra.registry import registry
    desc = registry.backend_descriptor(backend)
    if not desc:
        return ""
    lora = "✅ LoRA" if desc.lora_support else "❌ LoRA"
    qlora = "✅ QLoRA" if desc.qlora_support else "–"
    platforms = " · ".join(desc.platforms) if desc.platforms else "all"
    return (
        f'<div style="font-size:.8rem;color:{COLOR_TEXT_MUTED};padding:.3rem 0">'
        f'  {desc.description} &nbsp;|&nbsp; '
        f'  {lora} &nbsp; {qlora} &nbsp;|&nbsp; Platforms: {platforms}'
        f'</div>'
    )


def _backend_choices() -> list[str]:
    from distill.infra.registry import registry
    return registry.backend_choices()


