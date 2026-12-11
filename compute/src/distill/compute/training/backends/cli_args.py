"""CLI flags and post-parse steps the distillation trainers (mlx, sft, minillm, unsloth) share."""
from __future__ import annotations

import argparse
import logging

from distill.data.pipeline import DATASET_HELP
from distill.infra.artifacts import OUT_TORCH_DIR
from distill.infra.config import cfg

logger = logging.getLogger(__name__)


def add_teacher_license_arg(p: argparse.ArgumentParser) -> None:
    """--teacher_license: the teacher's license as attested by a person; recorded in run_manifest.json."""
    p.add_argument("--teacher_license", "--teacher-license", dest="teacher_license", type=str, default="",
                   help="License of the teacher model, e.g. apache-2.0, read from its model card by you. Recorded in "
                        "run_manifest.json; the verifier's teacher_license gate stays NOT_CHECKED without it")


def add_model_args(p: argparse.ArgumentParser) -> None:
    """--teacher, --student, --open and --dataset, defaulting from ``cfg.models``."""
    p.add_argument("--teacher", type=str, default=cfg.models.default_teacher)
    p.add_argument("--student", type=str, default=cfg.models.default_student)
    p.add_argument("--open", action="store_true",
                   help="Use the open Qwen2 models (1.5B teacher, 0.5B student) — no HF login or licence")
    p.add_argument("--dataset", type=str, default=cfg.models.default_dataset, help=DATASET_HELP)
    add_teacher_license_arg(p)


def resolve_open_models(args: argparse.Namespace) -> None:
    """With ``--open``, replace the teacher and student by the open pair."""
    if args.open:
        args.teacher, args.student = cfg.models.teacher_student(True)
        logger.info("Using open models: teacher=%s  student=%s", args.teacher, args.student)


def add_watchdog_arg(p: argparse.ArgumentParser) -> None:
    """--watchdog: honour the pause.flag the thermal watchdog writes."""
    p.add_argument("--watchdog", action="store_true", help="Enable pause.flag callback for watchdog")


def add_pause_callback(callbacks: list, args: argparse.Namespace, output_dir=None) -> None:
    """Under ``--watchdog``, stop training when the thermal watchdog writes pause.flag in ``output_dir`` (default ``--output_dir``)."""
    if args.watchdog:
        from distill.infra.watchdog_callbacks import PauseFlagCallback
        callbacks.append(PauseFlagCallback(args.output_dir if output_dir is None else output_dir))


def add_epochs_arg(p: argparse.ArgumentParser) -> None:
    p.add_argument("--epochs", type=int, default=cfg.training.epochs)


def add_torch_train_args(p: argparse.ArgumentParser) -> None:
    """--output_dir, --batch_size and --grad_acc for the PyTorch trainers (MiniLLM and SFT)."""
    p.add_argument("--output_dir", type=str, default=f"./{OUT_TORCH_DIR}")
    p.add_argument("--batch_size", type=int, default=cfg.training.batch_size, help="Physical batch size (default: 8, optimized for M3 Max)")
    p.add_argument("--grad_acc", type=int, default=cfg.training.grad_accumulation_torch, help="Gradient accumulation steps (default: 8, effective batch = 64)")


def add_kd_args(p: argparse.ArgumentParser) -> None:
    """--epochs, --kd_temp, --eval_steps and --learning_rate for the MLX and Unsloth trainers."""
    add_epochs_arg(p)
    p.add_argument("--kd_temp", type=float, default=cfg.training.kd_temperature, help="KD temperature")
    p.add_argument("--eval_steps", type=int, default=cfg.training.eval_steps_mlx)
    p.add_argument("--learning_rate", type=float, default=cfg.training.learning_rate)


def add_common_train_args(p: argparse.ArgumentParser) -> None:
    """--lora_r, --max_samples, --seed and --watchdog, defaulting from ``cfg.training``."""
    p.add_argument("--lora_r", type=int, default=cfg.training.lora_r)
    p.add_argument("--max_samples", type=int, default=cfg.training.max_samples,
                   help="Max train samples (for quick runs)")
    p.add_argument("--seed", type=int, default=cfg.training.seed,
                   help="Random seed for reproducibility (default: 42)")
    add_watchdog_arg(p)
