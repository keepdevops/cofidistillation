"""One entry point: python -m distill.compute.verify --method sft|logits|lora ..."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from distill.infra.artifacts import ADAPTER_CONFIG_FILE, HF_CONFIG_FILE, MLX_WEIGHTS_GLOB
from distill.compute.verify import gates_control as gc
from distill.compute.verify import gates_data as gd
from distill.compute.verify import gates_gguf, gates_judge
from distill.compute.verify import gates_model as gm
from distill.compute.verify.result import GateResult, Report, passed, run_gate, unchecked

LOG = logging.getLogger(__name__)


def is_mlx_checkpoint(path: str) -> bool:
    p = Path(path)
    return any(p.glob(MLX_WEIGHTS_GLOB)) and not (p / HF_CONFIG_FILE).exists()


def is_lora_checkpoint(path: str) -> bool:
    return (Path(path) / ADAPTER_CONFIG_FILE).exists()


def base_model_id(args: argparse.Namespace, run_dir: str) -> str | None:
    """The untrained student to compare against: --base, else the adapter's base, else the manifest's student."""
    if args.base:
        return args.base
    adapter = Path(args.checkpoint) / ADAPTER_CONFIG_FILE
    if adapter.exists():
        return json.loads(adapter.read_text()).get("base_model_name_or_path")
    return (gd.load_manifest(run_dir) or {}).get("student")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="distill.compute.verify", description=__doc__)
    p.add_argument("--method", choices=["sft", "logits", "lora"], required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--run-dir", help="folder holding run_manifest.json and trainer_state.json when the weights are in a "
                   "subfolder such as _hf_export (default: --checkpoint)")
    p.add_argument("--teacher", required=True, help="local path or hub id of the teacher")
    p.add_argument("--train-data", required=True)
    p.add_argument("--eval-data", required=True)
    p.add_argument("--allow-unchecked", action="store_true", help="exit 0 even when some gates are NOT_CHECKED")
    p.add_argument("--base", help="untrained student to compare against (default: adapter base or manifest student)")
    p.add_argument("--control", help="plain-SFT checkpoint (ce_alpha 1.0) trained on the same data; enables distilled_vs_sft")
    p.add_argument("--control-run-dir", help="folder holding the control's run_manifest.json (default: --control)")
    p.add_argument("--teacher-license", default="", help="teacher license you read off its model card; used only when the "
                   "run manifest records none, and must match it when it does")
    p.add_argument("--judge", help="GGUF judge model (a different family from the teacher and student) for judge_quality")
    p.add_argument("--no-gguf", action="store_true", help="skip the GGUF convert + llama-server check (minutes)")
    p.add_argument("--mlx-dir", help="optional: directory of an mlx_lm.convert'd 4-bit student")
    return p


def collect(args: argparse.Namespace) -> Report:
    from distill.compute.verify.schema import load_eval_rows

    report = Report(args.method, args.checkpoint)
    run_dir = args.run_dir or args.checkpoint
    add = lambda name, fn: report.add(run_gate(name, fn))  # noqa: E731
    add("run_manifest", lambda: gd.check_manifest(run_dir))
    add("teacher_license", lambda: gd.check_license(run_dir, args.teacher_license))
    add("data_isolation", lambda: gd.check_data_isolation(args.train_data, args.eval_data))
    rows = []
    measured: dict = {}      # filled by run_capability: the HF student's per-row hits, for gguf_parity

    def _load_rows() -> GateResult:
        rows.extend(load_eval_rows(args.eval_data))
        return passed("eval_schema", f"{len(rows)} rows match the EvalRow schema")

    add("eval_schema", _load_rows)
    add("eval_set_size", lambda: gd.check_eval_size(len(rows)))

    if args.method == "sft":
        add("sft_format", lambda: gd.check_sft_format(args.train_data))
        add("sft_near_duplicates", lambda: gd.check_sft_duplicates(args.train_data))
    elif args.method == "logits":
        add("tokenizer_alignment", lambda: gm.check_tokenizer_alignment(args.teacher, args.checkpoint))
        add("loss_health", lambda: gm.check_loss_health(run_dir))
        add("kd_settings_logged", lambda: gm.check_kd_settings(gd.load_manifest(run_dir)))
    else:
        add("lora_adapter_health", lambda: gm.check_lora_health(args.checkpoint))
        add("lora_merge_drift", lambda: gm.check_merge_drift(args.checkpoint))

    if is_mlx_checkpoint(args.checkpoint):
        for n in ("capability_retention", "speed_vs_teacher", "peak_memory", "gain_over_base", "degenerate_output", "first_token_agreement",
                  "retention_ci", "gain_ci", "distilled_vs_sft",
                  "gguf_export", "gguf_parity", "judge_reliability", "judge_quality"):
            report.add(unchecked(n, "MLX .npz checkpoint cannot be loaded by transformers; evaluate the HF export instead"))
    elif rows:
        from distill.compute.verify.gates_capability import run_capability

        control_gate = lambda s, c: gc.distilled_vs_sft(  # noqa: E731
            s, c, gd.load_manifest(run_dir), gd.load_manifest(args.control_run_dir or args.control) if args.control else None)
        results = run_gate("capability", lambda: run_capability(
            args.teacher, args.checkpoint, rows, is_lora_checkpoint(args.checkpoint), base_model_id(args, run_dir),
            args.control, bool(args.control) and is_lora_checkpoint(args.control), control_gate, measured))
        for r in (results if isinstance(results, list) else [results]):
            report.add(r)
    if not is_mlx_checkpoint(args.checkpoint):
        judged = run_gate("judge", lambda: gates_judge.run(args.judge, rows, measured.get("student_texts"), measured.get("teacher_texts")))
        for r in (judged if isinstance(judged, list) else [judged]):
            report.add(r)
    if not is_mlx_checkpoint(args.checkpoint):
        if args.no_gguf or not rows:
            report.add(unchecked("gguf_export", "skipped (--no-gguf or no eval rows)"))
            report.add(unchecked("gguf_parity", "skipped (--no-gguf or no eval rows)"))
        else:
            gg = run_gate("gguf", lambda: gates_gguf.run(
                args.checkpoint, rows, measured.get("student_hits"), is_lora_checkpoint(args.checkpoint)))
            for r in (gg if isinstance(gg, list) else [gg]):
                report.add(r)
    report.add(unchecked("mlx_4bit_speed", "optional: pass --mlx-dir after mlx_lm.convert to enable") if not args.mlx_dir
               else unchecked("mlx_4bit_speed", "--mlx-dir given but 4-bit speed check is not implemented yet"))
    return report


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    report = collect(args)
    report.write(args.checkpoint)
    print(report.table())
    return report.exit_code(args.allow_unchecked)


if __name__ == "__main__":
    sys.exit(main())
