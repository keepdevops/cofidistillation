"""DPO (Direct Preference Optimization) alignment backend.

Trains the student on preference pairs (chosen / rejected) after SFT.
Uses TRL's DPOTrainer with LoRA for memory efficiency.
"""
from __future__ import annotations

import argparse
import logging
from typing import Any

from .alignment_common import TRAINER_COMMON, alignment_result, run_alignment

logger = logging.getLogger(__name__)


def run_dpo(
    model_path: str,
    dataset_path: str,
    output_dir: str,
    beta: float = 0.1,
    epochs: int = 1,
    lr: float = 5e-5,
    batch_size: int = 2,
    grad_accum: int = 4,
    max_length: int = 1024,
    lora_rank: int = 16,
    lora_alpha: int = 32,
    device: str = "auto",
) -> dict[str, Any]:
    """Run DPO fine-tuning on preference data.

    Args:
        model_path:   Path to the SFT-trained student model.
        dataset_path: Path to JSONL preference data or HF dataset ID.
        output_dir:   Where to save the aligned checkpoint.
        beta:         KL regularisation coefficient (0.1 typical).
        epochs:       Training epochs.
        lr:           Learning rate.
        batch_size:   Per-device train batch size.
        grad_accum:   Gradient accumulation steps.
        max_length:   Maximum sequence length.
        lora_rank:    LoRA rank for the DPO adapter.
        lora_alpha:   LoRA alpha scaling.
        device:       "auto", "mps", "cuda", or "cpu".

    Returns:
        dict with output_path, metrics, error.
    """
    try:
        from trl import DPOTrainer, DPOConfig  # type: ignore[import]
    except ImportError as exc:
        logger.info("run_dpo: optional import unavailable: %s", exc)
        return alignment_result(error="trl not installed. Run: pip install trl>=0.10")

    def make_trainer(out, model, tokenizer, dataset, ref_model):
        args = DPOConfig(
            output_dir=str(out), num_train_epochs=epochs, per_device_train_batch_size=batch_size,
            gradient_accumulation_steps=grad_accum, learning_rate=lr, beta=beta,
            max_length=max_length, remove_unused_columns=False, **TRAINER_COMMON,
        )
        return DPOTrainer(model=model, ref_model=ref_model, args=args,
                          train_dataset=dataset, tokenizer=tokenizer)

    return run_alignment(
        "DPO", "dpo", make_trainer, model_path=model_path, dataset_path=dataset_path,
        output_dir=output_dir, device=device, lora_rank=lora_rank, lora_alpha=lora_alpha,
        settings=f"beta={beta:.2f}, epochs={epochs}", with_ref=True,
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="DPO alignment backend")
    p.add_argument("--model", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--output-dir", default="outputs/dpo")
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--lora-rank", type=int, default=16)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    result = run_dpo(
        model_path=args.model,
        dataset_path=args.dataset,
        output_dir=args.output_dir,
        beta=args.beta,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        lora_rank=args.lora_rank,
    )
    if result["error"]:
        logger.error("DPO failed: %s", result["error"])
    else:
        logger.info("DPO output: %s", result["output_path"])


if __name__ == "__main__":
    main()
