"""Expert Pipeline callbacks and event wiring."""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import gradio as gr

from ..runner import _build_cmd, _ep_start_proc, stop_run
from ...infra.paths import project_dir

logger = logging.getLogger(__name__)

PROJECT_DIR = project_dir()
PYTHON = sys.executable


def _ep_inspect(dataset_id: str):
    """Run expert_pipeline.py --mode inspect and parse JSON result."""
    import subprocess as _sp
    ds = dataset_id.strip()
    if not ds or ds == "Enter a dataset ID first.":
        return ("Enter a dataset ID first.", [], [], ["(none)"])
    try:
        result = _sp.run(
            [PYTHON, "-m", "distill.data.expert",
             "--mode", "inspect", "--dataset", ds],
            capture_output=True, text=True, cwd=str(PROJECT_DIR), timeout=120,
        )
    except Exception as exc:
        logger.error("_ep_inspect subprocess error: %s", exc)
        return (f"Inspect failed: {exc}", [], [], ["(none)"])
    raw = result.stdout.strip()
    if not raw:
        err = result.stderr[-500:] if result.stderr else "No output"
        return (f"Inspect failed:\n{err}", [], [], ["(none)"])
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        logger.error("_ep_inspect JSON decode error: %s — raw: %s", exc, raw[:200])
        return (f"Could not parse output:\n{raw[:300]}", [], [], ["(none)"])
    cols = data.get("columns", [])
    guessed = data.get("guessed", {})
    info = (f"{data.get('n_rows', '?')} rows  |  columns: {', '.join(cols)}\n"
            f"Auto-detected → instruction: {guessed.get('instruction')}  "
            f"output: {guessed.get('output')}  input: {guessed.get('input')}")
    col_choices   = cols
    inst_default  = guessed.get("instruction") or (cols[0] if cols else "")
    out_default   = guessed.get("output") or (cols[1] if len(cols) > 1 else "")
    input_choices = ["(none)"] + cols
    input_default = guessed.get("input") or "(none)"
    return (
        info,
        gr.update(choices=col_choices, value=inst_default),
        gr.update(choices=col_choices, value=out_default),
        gr.update(choices=input_choices, value=input_default),
    )


def _ep_remap(dataset, instruction_col, output_col, input_col,
              max_samples, output_dir):
    params = {
        "mode": "remap",
        "dataset": dataset,
        "instruction_col": instruction_col,
        "output_col": output_col,
        "output_dir": output_dir,
    }
    if input_col and input_col != "(none)":
        params["input_col"] = input_col
    if max_samples:
        params["max_samples"] = int(max_samples)
    cmd = _build_cmd("expert_pipeline.py", params)
    return _ep_start_proc(cmd, label="ep_remap")


def _ep_load_system_prompt(domain: str):
    try:
        from ...data.expert import DEFAULT_SYSTEM_PROMPT, DOMAIN_SYSTEM_PROMPTS
        prompt = DOMAIN_SYSTEM_PROMPTS.get(domain, DEFAULT_SYSTEM_PROMPT)
    except Exception as exc:
        logger.error("_ep_load_system_prompt import error: %s", exc)
        prompt = ""
    return gr.update(placeholder=prompt, value="")


def _ep_teacher_refresh():
    try:
        choices = sorted(str(p) for p in Path("/Users/Shared/llama/models").glob("*.gguf")) \
            if Path("/Users/Shared/llama/models").exists() else []
    except Exception as exc:
        logger.error("_ep_teacher_refresh error: %s", exc)
        choices = []
    return gr.update(choices=choices)


def _ep_cot(dataset, teacher, domain, system_prompt, n_samples, temperature,
            max_tokens, ctx_size, n_parallel, batch_size, output_dir):
    params = {
        "mode": "cot",
        "dataset": dataset,
        "teacher": teacher,
        "domain": domain,
        "n_samples": int(n_samples),
        "temperature": temperature,
        "max_tokens": int(max_tokens),
        "ctx_size": int(ctx_size),
        "n_parallel": int(n_parallel),
        "batch_size": int(batch_size),
        "output_dir": output_dir,
    }
    if system_prompt.strip():
        params["system_prompt"] = system_prompt.strip()
    cmd = _build_cmd("expert_pipeline.py", params)
    return _ep_start_proc(cmd, label=f"ep_cot_{domain}")


def _ep_distill(cot_dir, distill_dataset, output_dir, backend,
                epochs, lora_r, max_samples, open_flag, offline_flag):
    dataset = distill_dataset.strip() or f"{cot_dir}/hf_dataset"
    params = {
        "mode": "distill",
        "dataset": dataset,
        "output_dir": output_dir,
        "backend": backend,
        "epochs": int(epochs),
        "lora_r": int(lora_r),
        "max_samples": int(max_samples),
        "open": open_flag,
        "offline": offline_flag,
    }
    cmd = _build_cmd("expert_pipeline.py", params)
    return _ep_start_proc(cmd, label="ep_distill")


def wire_expert(w):
    """Attach Expert Pipeline tab events. `w` is the flat widget dict."""
    _ep_ds_choices_fn = w.get("_ep_dataset_choices")
    if _ep_ds_choices_fn:
        w["ep_dataset_refresh"].click(
            fn=lambda: gr.update(choices=_ep_ds_choices_fn()),
            outputs=w["ep_dataset"],
        )
    w["ep_inspect_btn"].click(
        fn=_ep_inspect,
        inputs=w["ep_dataset"],
        outputs=[w["ep_inspect_status"], w["ep_instruction_col"],
                 w["ep_output_col"], w["ep_input_col"]],
    )
    w["ep_remap_btn"].click(
        fn=_ep_remap,
        inputs=[w["ep_dataset"], w["ep_instruction_col"], w["ep_output_col"],
                w["ep_input_col"], w["ep_max_samples_remap"], w["ep_remap_output"]],
        outputs=[w["log_box"], w["ep_status"]],
    )
    w["ep_domain"].change(
        fn=_ep_load_system_prompt,
        inputs=w["ep_domain"],
        outputs=w["ep_system_prompt"],
    )
    w["ep_cot_btn"].click(
        fn=_ep_cot,
        inputs=[w["ep_remap_output"], w["ep_teacher"], w["ep_domain"],
                w["ep_system_prompt"], w["ep_n_cot"], w["ep_cot_temp"],
                w["ep_max_tokens"], w["ep_ctx_size"], w["ep_n_parallel"],
                w["ep_batch_size_cot"], w["ep_cot_output"]],
        outputs=[w["log_box"], w["ep_status"]],
    )
    w["ep_cot_stop"].click(fn=stop_run, outputs=[w["log_box"], w["ep_status"]])
    w["ep_teacher_refresh"].click(fn=_ep_teacher_refresh, outputs=w["ep_teacher"])
    w["ep_distill_btn"].click(
        fn=_ep_distill,
        inputs=[w["ep_cot_output"], w["ep_distill_dataset"], w["ep_distill_output"],
                w["ep_distill_backend"], w["ep_epochs"], w["ep_lora_r"],
                w["ep_max_samp"], w["ep_open_chk"], w["ep_offline_chk"]],
        outputs=[w["log_box"], w["ep_status"]],
    )
    w["ep_distill_stop"].click(fn=stop_run, outputs=[w["log_box"], w["ep_status"]])
