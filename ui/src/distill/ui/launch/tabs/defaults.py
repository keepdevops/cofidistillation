"""Launcher defaults, taken from ``cfg.training`` so the UI starts where the CLIs start.

The trainers read the same ``cfg.training`` values for their argparse defaults, so a recipe
launched from the UI with no changes matches the command line with no flags.
"""
from __future__ import annotations

from pathlib import Path

from distill.infra.config import cfg
from distill.infra.paths import project_dir
from distill.infra.artifacts import OUT_MLX_DIR, OUT_TORCH_DIR


def recipe_defaults(stage: str, backend: str) -> dict[str, int]:
    """Epochs, batch size, gradient accumulation and LoRA rank the CLI uses for this recipe."""
    t = cfg.training
    if stage == "SFT":
        return {"epochs": t.sft_epochs, "batch_size": t.batch_size,
                "grad_acc": t.grad_accumulation_torch, "lora_r": t.lora_r}
    if backend == "MLX":
        return {"epochs": t.epochs, "batch_size": t.batch_size_mlx,
                "grad_acc": t.grad_accumulation, "lora_r": t.lora_r}
    return {"epochs": t.epochs, "batch_size": t.batch_size,
            "grad_acc": t.grad_accumulation_torch, "lora_r": t.lora_r}


# Where each trainer writes when --output_dir is not given.
MLX_OUT, TORCH_OUT = OUT_MLX_DIR, OUT_TORCH_DIR


def default_output_dir(stage: str, backend: str) -> str:
    """The output folder the CLI uses for this recipe (MLX apart from the PyTorch trainers)."""
    return str(project_dir() / (MLX_OUT if stage != "SFT" and backend == "MLX" else TORCH_OUT))


def is_default_output_dir(value: str) -> bool:
    """True when ``value`` is one of the trainers' own defaults, so a recipe change may replace it."""
    return Path(value or "").name in (MLX_OUT, TORCH_OUT)
