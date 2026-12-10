"""Launcher defaults, taken from ``cfg.training`` so the UI starts where the CLIs start.

The trainers read the same ``cfg.training`` values for their argparse defaults, so a recipe
launched from the UI with no changes matches the command line with no flags.
"""
from __future__ import annotations

from distill.infra.config import cfg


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
