"""Shared skeleton of the preference-alignment backends (DPO, ORPO, SimPO).

Each backend supplies only its trainer and config; loading the student, attaching LoRA, reading the
preference data, training, saving and the error result are the same for all three.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable

from distill.compute.lora_targets import LORA_QV_MODULES
from distill.infra.metrics_io import iter_jsonl

from .tokenizer_check import assert_tokenizer_loads

logger = logging.getLogger(__name__)

# Trainer settings every backend shares.
TRAINER_COMMON = {"logging_steps": 10, "save_steps": 100, "report_to": "none"}


def load_preference_dataset(dataset_path: str) -> Any:
    """Load preference data from a JSONL file, the flywheel, or an HF dataset ID."""
    from datasets import load_dataset, Dataset
    p = Path(dataset_path)
    if p.exists() and p.suffix == ".jsonl":
        return Dataset.from_list(list(iter_jsonl(p, label="load_preference_dataset")))
    if dataset_path == "__flywheel__":
        from distill.data.flywheel import get_flywheel_dataset
        return get_flywheel_dataset()
    return load_dataset(dataset_path, split="train")


def validate_preference_dataset(ds: Any) -> None:
    """Raise ValueError if required columns are missing."""
    required = {"prompt", "chosen", "rejected"}
    missing = required - set(ds.column_names)
    if missing:
        raise ValueError(
            f"Preference dataset missing columns: {missing}. "
            f"Got: {ds.column_names}"
        )


def add_alignment_args(p) -> None:
    """--model, --dataset, --epochs and --lora-rank for the DPO and ORPO/SimPO CLIs."""
    p.add_argument("--model", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lora-rank", type=int, default=16)


def alignment_result(output_path: Any = "", error: str = "", metrics: dict | None = None) -> dict[str, Any]:
    """``{"output_path", "metrics", "error"}``; ``metrics`` is ``{}`` when the run produced none."""
    return {"output_path": str(output_path) if output_path else "", "metrics": metrics or {}, "error": error}


def run_alignment(
    label: str,
    metric: str,
    make_trainer: Callable[..., Any],
    *,
    model_path: str,
    dataset_path: str,
    output_dir: str,
    device: str,
    lora_rank: int,
    lora_alpha: int,
    settings: str,
    with_ref: bool = False,
) -> dict[str, Any]:
    """Load the student with LoRA, train with ``make_trainer(out, model, tokenizer, dataset, ref_model)``.

    Returns ``{"output_path", "metrics", "error"}``; training failures come back as ``error``.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model, TaskType
    from distill.infra.train_utils import get_device

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if device == "auto":
        device = str(get_device())

    try:
        logger.info("Loading model for %s: %s", label, model_path)
        dtype = torch.bfloat16 if device != "cpu" else torch.float32

        def load_model():
            return AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=dtype, device_map=device)

        model = load_model()
        ref_model = load_model() if with_ref else None
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = get_peft_model(model, LoraConfig(
            task_type=TaskType.CAUSAL_LM, r=lora_rank, lora_alpha=lora_alpha,
            target_modules=LORA_QV_MODULES,
        ))

        dataset = load_preference_dataset(dataset_path)
        validate_preference_dataset(dataset)

        trainer = make_trainer(out, model, tokenizer, dataset, ref_model)
        logger.info("Starting %s (%s)...", label, settings)
        result = trainer.train()
        trainer.save_model(str(out))
        tokenizer.save_pretrained(out)
        assert_tokenizer_loads(out)

        metrics = {f"{metric}_loss": result.training_loss, "train_steps": result.global_step}
        logger.info("%s complete: %s | loss=%.4f", label, out, metrics[f"{metric}_loss"])
        return alignment_result(out, metrics=metrics)

    except Exception as exc:
        logger.error("%s failed: %s", label, exc, exc_info=True)
        return alignment_result(error=str(exc))
