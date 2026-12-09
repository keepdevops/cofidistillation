"""Data Prep and Eval tab event wiring."""
from __future__ import annotations

import gradio as gr

from ..discovery import discover_datasets, discover_output_dirs, discover_teachers
from ..runner import (
    launch_eval_benchmark,
    launch_eval_perplexity,
    launch_eval_quality,
    launch_filter,
    launch_magpie,
    launch_synth,
    stop_run,
)


def wire_data_eval(w):
    """Attach Data Prep and Eval tab events. `w` is the flat widget dict."""
    # ── Data Prep wiring ─────────────────────────────────────────────────
    w["mag_refresh_btn"].click(
        fn=lambda: gr.update(choices=discover_teachers()), outputs=w["mag_teacher"],
    )
    w["filt_ds_refresh"].click(
        fn=lambda: gr.update(choices=discover_datasets()), outputs=w["filt_dataset"],
    )
    w["synth_refresh_btn"].click(
        fn=lambda: gr.update(choices=discover_teachers()), outputs=w["synth_teacher"],
    )
    w["mag_launch_btn"].click(
        fn=launch_magpie,
        inputs=[w["mag_teacher"], w["mag_output_dir"], w["mag_n"], w["mag_batch_size"],
                w["mag_filter"], w["mag_target"], w["mag_offline"], w["mag_backend"]],
        outputs=[w["log_box"], w["mag_status"]],
    )
    w["mag_stop_btn"].click(fn=stop_run, outputs=[w["log_box"], w["mag_status"]])
    w["synth_launch_btn"].click(
        fn=launch_synth,
        inputs=[w["synth_teacher"], w["synth_use_open"], w["synth_output_dir"],
                w["synth_n_generate"], w["synth_batch_size"], w["synth_temperature"],
                w["synth_seed_examples"], w["synth_offline"]],
        outputs=[w["log_box"], w["synth_status"]],
    )
    w["synth_stop_btn"].click(fn=stop_run, outputs=[w["log_box"], w["synth_status"]])
    w["filt_launch_btn"].click(
        fn=launch_filter,
        inputs=[w["filt_dataset"], w["filt_output_dir"], w["filt_target"],
                w["filt_min_words"], w["filt_min_d2"], w["filt_offline"]],
        outputs=[w["log_box"], w["filt_status"]],
    )
    w["filt_stop_btn"].click(fn=stop_run, outputs=[w["log_box"], w["filt_status"]])

    # ── Eval tab wiring ──────────────────────────────────────────────────
    w["eval_refresh_btn"].click(
        fn=lambda: gr.update(choices=discover_output_dirs()), outputs=w["eval_output_dir"],
    )
    w["ppl_launch_btn"].click(
        fn=launch_eval_perplexity,
        inputs=[w["eval_output_dir"], w["eval_checkpoint"], w["eval_student"],
                w["eval_dataset"], w["ppl_max_val"], w["ppl_batch"],
                w["ppl_compare_teacher"], w["ppl_teacher"], w["eval_offline"]],
        outputs=[w["log_box"], w["ppl_status"]],
    )
    w["ppl_stop_btn"].click(fn=stop_run, outputs=[w["log_box"], w["ppl_status"]])
    w["qual_launch_btn"].click(
        fn=launch_eval_quality,
        inputs=[w["eval_output_dir"], w["eval_checkpoint"], w["eval_student"],
                w["eval_dataset"], w["qual_n_samples"], w["qual_judge"],
                w["qual_judge_teacher"], w["eval_offline"]],
        outputs=[w["log_box"], w["qual_status"]],
    )
    w["qual_stop_btn"].click(fn=stop_run, outputs=[w["log_box"], w["qual_status"]])
    w["bench_launch_btn"].click(
        fn=launch_eval_benchmark,
        inputs=[w["eval_output_dir"], w["eval_checkpoint"], w["eval_student"],
                w["bench_n_seq"], w["bench_batch"], w["bench_baseline"],
                w["bench_threshold"], w["eval_offline"]],
        outputs=[w["log_box"], w["bench_status"]],
    )
    w["bench_stop_btn"].click(fn=stop_run, outputs=[w["log_box"], w["bench_status"]])
