"""Event wiring — connects all tab widgets to their callback functions."""
from __future__ import annotations

import logging

import gradio as gr

from ..discovery import (
    discover_datasets,
    discover_output_dirs,
    discover_students,
    discover_teachers,
)
from ..runner import (
    clear_logs,
    launch_magpie,
    launch_run,
    poll_logs,
    save_custom_domain,
    stop_run,
)
from .wiring_data import wire_data_eval
from .wiring_expert import wire_expert

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Stage / backend toggle callbacks
# ---------------------------------------------------------------------------

def on_stage_change(s):
    is_sft = s == "SFT"
    return (
        gr.update(visible=is_sft),
        gr.update(visible=not is_sft),
        gr.update(visible=False),  # mlx_group always hidden when stage flips
    )


def on_backend_change(b):
    is_mlx = b == "MLX"
    if is_mlx:
        return (
            gr.update(visible=False),  # minillm_group
            gr.update(visible=True),   # mlx_group
            gr.update(value=2),        # batch_size
            gr.update(value=8),        # grad_acc
            gr.update(value=16),       # lora_r
        )
    return (
        gr.update(visible=True),
        gr.update(visible=False),
        gr.update(value=8),
        gr.update(value=8),
        gr.update(value=16),
    )



def _save_and_launch(domain_id, label, desc, prompts_text,
                     min_words, max_words, min_d2, req_code, req_nums,
                     teacher, n, batch, use_filter, target, outdir,
                     offline, backend="auto"):
    """Save custom domain config then launch Magpie synthesis for it."""
    did = (domain_id or "").strip().lower().replace(" ", "_") or "custom"
    try:
        save_msg = save_custom_domain(domain_id, label, desc, prompts_text,
                                     min_words, max_words, min_d2, req_code, req_nums)
    except Exception as exc:
        logger.error("_save_and_launch save_custom_domain error: %s", exc)
        return f"Error saving domain: {exc}", "idle"
    if save_msg.startswith("Error"):
        return save_msg, "idle"
    log_msg, status = launch_magpie(teacher, outdir, n, batch, use_filter,
                                    target, offline, domain=did, backend=backend)
    return log_msg, status


# ---------------------------------------------------------------------------
# Main wiring entry point
# ---------------------------------------------------------------------------

def wire_events(demo, widgets):
    """Attach all .click() / .change() / gr.Timer callbacks to widgets.

    Parameters
    ----------
    demo:    the gr.Blocks instance (used for gr.Timer)
    widgets: flat dict merging all dicts returned by build_tab_* functions
    """
    w = widgets  # shorthand

    # ── Stage / backend toggles ──────────────────────────────────────────
    w["stage"].change(
        on_stage_change, w["stage"],
        [w["sft_group"], w["minillm_group"], w["mlx_group"]],
    )
    w["backend"].change(
        on_backend_change, w["backend"],
        [w["minillm_group"], w["mlx_group"],
         w["batch_size"], w["grad_acc"], w["lora_r"]],
    )

    # ── Configure & Launch refresh dropdowns ────────────────────────────
    w["refresh_teacher_btn"].click(
        fn=lambda: gr.update(choices=discover_teachers()),
        outputs=w["teacher"],
    )
    w["refresh_student_btn"].click(
        fn=lambda: gr.update(choices=discover_students()),
        outputs=w["student"],
    )
    w["refresh_dataset_btn"].click(
        fn=lambda: gr.update(choices=discover_datasets()),
        outputs=w["dataset"],
    )
    w["refresh_outdir_btn"].click(
        fn=lambda: gr.update(choices=discover_output_dirs()),
        outputs=w["output_dir"],
    )

    # ── Launch / Stop ────────────────────────────────────────────────────
    all_inputs = [
        w["stage"], w["backend"], w["use_open"],
        w["teacher"], w["student"],
        w["dataset"], w["output_dir"],
        w["epochs"], w["batch_size"], w["grad_acc"], w["lora_r"], w["max_samples"],
        w["sft_lr"], w["max_new_tokens_sft"], w["max_length"],
        w["minillm_temp"], w["minillm_lr"], w["num_generations"],
        w["max_completion_length"], w["eval_steps"],
        w["mlx_kd_temp"], w["mlx_lr"], w["mlx_eval_steps"],
        w["mlx_ce_alpha"], w["mlx_topk"], w["mlx_q_bits"], w["mlx_resume"],
        w["watchdog"],
    ]
    w["launch_btn"].click(fn=launch_run, inputs=all_inputs,
                          outputs=[w["log_box"], w["run_status"]])
    w["stop_btn"].click(fn=stop_run, outputs=[w["log_box"], w["run_status"]])
    w["clear_btn"].click(
        fn=clear_logs,
        outputs=[w["log_box"], w["log_status"], w["loss_plot"], w["grad_plot"],
                 w["ep_log_box"], w["ep_loss_plot"], w["ep_grad_plot"]],
    )

    # ── Domain synthesis wiring ──────────────────────────────────────────
    w["dom_refresh_btn"].click(
        fn=lambda: gr.update(choices=discover_teachers()), outputs=w["dom_teacher"],
    )
    for _domain, _btn, _n_slider, _target_slider, _outdir_box in [
        ("medical", w["med_btn"],   w["med_n"],   w["med_target"],   w["med_outdir"]),
        ("math",    w["math_btn"],  w["math_n"],  w["math_target"],  w["math_outdir"]),
        ("legal",   w["legal_btn"], w["legal_n"], w["legal_target"], w["legal_outdir"]),
        ("tax",     w["tax_btn"],   w["tax_n"],   w["tax_target"],   w["tax_outdir"]),
        ("coding",  w["code_btn"],  w["code_n"],  w["code_target"],  w["code_outdir"]),
        ("finance", w["fin_btn"],   w["fin_n"],   w["fin_target"],   w["fin_outdir"]),
    ]:
        def _make_handler(d):
            def _handler(teacher, n, batch, use_filter, target, outdir, offline, backend):
                return launch_magpie(teacher, outdir, n, batch, use_filter,
                                     target, offline, domain=d, backend=backend)
            return _handler

        _btn.click(
            fn=_make_handler(_domain),
            inputs=[w["dom_teacher"], _n_slider, w["dom_batch"], w["dom_filter"],
                    _target_slider, _outdir_box, w["dom_offline"], w["dom_backend"]],
            outputs=[w["log_box"], w["dom_status"]],
        )

    # ── Custom domain wiring ─────────────────────────────────────────────
    _custom_filter_inputs = [
        w["custom_id"], w["custom_label"], w["custom_desc"], w["custom_prompts"],
        w["custom_min_words"], w["custom_max_words"], w["custom_min_d2"],
        w["custom_req_code"], w["custom_req_nums"],
    ]
    w["custom_save_btn"].click(
        fn=save_custom_domain,
        inputs=_custom_filter_inputs,
        outputs=w["custom_save_status"],
    )
    w["custom_launch_btn"].click(
        fn=_save_and_launch,
        inputs=_custom_filter_inputs + [
            w["dom_teacher"], w["custom_n"], w["dom_batch"], w["dom_filter"],
            w["custom_target"], w["custom_outdir"], w["dom_offline"], w["dom_backend"],
        ],
        outputs=[w["log_box"], w["dom_status"]],
    )


    wire_data_eval(w)
    wire_expert(w)

    # ── Poll logs every 2 s ──────────────────────────────────────────────
    gr.Timer(value=2).tick(
        fn=poll_logs,
        inputs=w["log_box"],
        outputs=[
            w["log_box"], w["log_status"], w["training_progress"],  # Live Logs tab
            w["launch_progress"],    # Configure & Launch tab
            w["data_prep_progress"], # Data Prep tab
            w["domain_progress"],    # Domain Synthesis tab
            w["eval_progress"],      # Eval tab
            w["dom_status"],         # Domain Synthesis status
            w["loss_plot"],          # Training loss chart
            w["grad_plot"],          # Gradient norm chart
            w["ep_progress"],        # Expert Pipeline tab progress
            w["ep_log_box"],         # Expert Pipeline embedded log
            w["ep_loss_plot"],       # Expert Pipeline loss chart
            w["ep_grad_plot"],       # Expert Pipeline grad norm chart
        ],
    )
