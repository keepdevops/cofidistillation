"""ORPO (Odds Ratio Preference Optimization) and SimPO alignment backends.

ORPO trains without a reference model — lower memory, faster than DPO.
SimPO uses a simple length-normalised reward without a reference model.
Both use TRL's ORPOTrainer.
"""
from __future__ import annotations

import argparse
import logging
from typing import Any

from .alignment_common import TRAINER_COMMON, alignment_result, run_alignment

logger = logging.getLogger(__name__)


def run_orpo(
    model_path: str,
    dataset_path: str,
    output_dir: str,
    lambda_: float = 0.1,
    epochs: int = 1,
    lr: float = 8e-6,
    batch_size: int = 2,
    grad_accum: int = 4,
    max_length: int = 1024,
    lora_rank: int = 16,
    device: str = "auto",
) -> dict[str, Any]:
    """Run ORPO fine-tuning.

    ORPO integrates SFT and preference alignment into a single pass — no
    separate reference model needed, halving GPU memory vs DPO.

    Args:
        lambda_: Relative weight of the odds-ratio loss (0.1 typical).
    """
    try:
        from trl import ORPOTrainer, ORPOConfig  # type: ignore[import]
    except ImportError as exc:
        logger.info("run_orpo: optional import unavailable: %s", exc)
        return alignment_result(error="trl>=0.15 required for ORPOTrainer")

    def make_trainer(out, model, tokenizer, dataset, ref_model):
        args = ORPOConfig(
            output_dir=str(out), num_train_epochs=epochs, per_device_train_batch_size=batch_size,
            gradient_accumulation_steps=grad_accum, learning_rate=lr, lambda_=lambda_,
            max_length=max_length, remove_unused_columns=False, **TRAINER_COMMON,
        )
        return ORPOTrainer(model=model, args=args, train_dataset=dataset, tokenizer=tokenizer)

    return run_alignment(
        "ORPO", "orpo", make_trainer, model_path=model_path, dataset_path=dataset_path,
        output_dir=output_dir, device=device, lora_rank=lora_rank, lora_alpha=lora_rank * 2,
        settings=f"lambda={lambda_:.3f}, epochs={epochs}",
    )


def run_simpo(
    model_path: str,
    dataset_path: str,
    output_dir: str,
    gamma: float = 0.5,
    beta: float = 2.5,
    epochs: int = 1,
    lr: float = 8e-6,
    batch_size: int = 2,
    grad_accum: int = 4,
    max_length: int = 1024,
    lora_rank: int = 16,
    device: str = "auto",
) -> dict[str, Any]:
    """Run SimPO fine-tuning.

    SimPO uses length-normalised sequence likelihood without a ref model.
    gamma controls the target reward margin; beta is the inverse temperature.
    """
    try:
        from trl import CPOTrainer, CPOConfig
    except ImportError as exc:
        logger.info("run_simpo: optional import unavailable: %s", exc)
        return alignment_result(error="trl>=0.10 required for SimPO (via CPOTrainer)")

    def make_trainer(out, model, tokenizer, dataset, ref_model):
        args = CPOConfig(
            output_dir=str(out), loss_type="simpo", simpo_gamma=gamma, beta=beta,
            num_train_epochs=epochs, per_device_train_batch_size=batch_size,
            gradient_accumulation_steps=grad_accum, learning_rate=lr, max_length=max_length,
            **TRAINER_COMMON,
        )
        return CPOTrainer(model=model, args=args, train_dataset=dataset, tokenizer=tokenizer)

    return run_alignment(
        "SimPO", "simpo", make_trainer, model_path=model_path, dataset_path=dataset_path,
        output_dir=output_dir, device=device, lora_rank=lora_rank, lora_alpha=lora_rank * 2,
        settings=f"gamma={gamma:.2f}, beta={beta:.2f}",
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ORPO/SimPO alignment backend")
    p.add_argument("--method", choices=["orpo", "simpo"], default="orpo")
    p.add_argument("--model", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--output-dir", default="outputs/orpo")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=8e-6)
    p.add_argument("--lora-rank", type=int, default=16)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    fn = run_orpo if args.method == "orpo" else run_simpo
    result = fn(
        model_path=args.model, dataset_path=args.dataset,
        output_dir=args.output_dir, epochs=args.epochs,
        lr=args.lr, lora_rank=args.lora_rank,
    )
    if result["error"]:
        logger.error("%s failed: %s", args.method.upper(), result["error"])


if __name__ == "__main__":
    main()
