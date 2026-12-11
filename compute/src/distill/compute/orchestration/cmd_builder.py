"""
Build distillation subprocess commands for each training backend.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

from distill.infra.config import cfg

LOG = logging.getLogger(__name__)


def add_open_student(cmd: list, args) -> None:
    """Under ``--open``, point the subprocess at the open student model."""
    if args.open:
        cmd += ["--student", cfg.models.open_student]


def _build_distill_cmd(
    args,
    output_dir: Path,
    sft_checkpoint: str | None,
    dataset_override: str | None,
    trial_seed: int,
) -> list[str]:
    """Return the distillation subprocess command for the given config."""
    if args.backend == "pytorch":
        cmd = [
            sys.executable, "-m", "distill.compute.training.backends.minillm",
            "--output_dir", str(output_dir),
            "--epochs", str(args.epochs),
            "--max_samples", str(args.max_samples),
            "--minillm_temp", str(args.temperature),
            "--lora_r", str(args.lora_r),
            "--seed", str(trial_seed),
            "--batch_size", str(args.batch_size),
            "--grad_acc", str(args.grad_acc),
            "--learning_rate", str(args.learning_rate),
            "--eval_steps", str(args.eval_steps),
            "--num_generations", str(args.num_generations),
            "--max_new_tokens", str(args.max_new_tokens),
        ]
        if args.open:
            cmd.append("--open")
        if args.offline:
            cmd.append("--offline")
        if args.watchdog:
            cmd.append("--watchdog")
        if sft_checkpoint:
            cmd += ["--student", sft_checkpoint]
        _ds = dataset_override or args.dataset
        if _ds:
            cmd += ["--dataset", _ds]

    elif args.backend == "mlx":
        cmd = [
            sys.executable, "-m", "distill.compute.training.backends.mlx",
            "--output_dir", str(output_dir),
            "--epochs", str(args.epochs),
            "--max_samples", str(args.max_samples),
            "--kd_temp", str(args.temperature),
            "--lora_r", str(args.lora_r),
            "--q_bits", str(args.q_bits),
            "--seed", str(trial_seed),
            "--batch_size", str(args.batch_size),
            "--grad_acc", str(args.grad_acc),
            "--learning_rate", str(args.learning_rate),
            "--ce_alpha", str(args.ce_alpha),
            "--multi_turn_ratio", str(args.multi_turn_ratio),
            "--eval_steps", str(args.eval_steps),
            "--topk_logits", str(cfg.training.topk_logits),
        ]
        _ds = dataset_override or args.dataset
        if _ds:
            cmd += ["--dataset", _ds]
        if args.open:
            cmd.append("--open")
        if args.offline:
            cmd.append("--offline")
        if args.watchdog:
            cmd.append("--watchdog")
        if args.export not in ("mlx", "all"):
            cmd.append("--no_export")
        if args.resume:
            cmd.append("--resume")
        if getattr(args, "temp_start", 0.0) > 0:
            cmd += [
                "--temp_start", str(args.temp_start),
                "--temp_end", str(getattr(args, "temp_end", args.temperature)),
            ]
        if getattr(args, "hard_weight_start", -1.0) >= 0:
            cmd += [
                "--hard_weight_start", str(args.hard_weight_start),
                "--hard_weight_end", str(
                    getattr(args, "hard_weight_end", args.ce_alpha)
                ),
            ]

    else:
        cmd = [
            sys.executable, "-m", "distill.compute.training.backends.unsloth",
            "--output_dir", str(output_dir),
            "--epochs", str(args.epochs),
            "--max_samples", str(args.max_samples),
            "--kd_temp", str(args.temperature),
            "--lora_r", str(args.lora_r),
            "--q_bits", str(args.q_bits),
            "--seed", str(trial_seed),
        ]
        _ds = dataset_override or args.dataset
        if _ds:
            cmd += ["--dataset", _ds]
        if args.open:
            cmd.append("--open")
        if args.offline:
            cmd.append("--offline")
        if args.watchdog:
            cmd.append("--watchdog")

    if getattr(args, "teacher_license", ""):
        cmd += ["--teacher_license", args.teacher_license]
    return cmd
