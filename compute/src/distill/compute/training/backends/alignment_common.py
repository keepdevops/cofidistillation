"""Shared skeleton of the preference-alignment backends (DPO, ORPO, SimPO).

Each backend supplies only its trainer and config; loading the student, attaching LoRA, reading the
preference data, training, saving and the error result are the same for all three.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

# Trainer settings every backend shares.
TRAINER_COMMON = {"logging_steps": 10, "save_steps": 100, "report_to": "none"}


def load_preference_dataset(dataset_path: str) -> Any:
    """Load preference data from a JSONL file, the flywheel, or an HF dataset ID."""
    from datasets import load_dataset, Dataset
    p = Path(dataset_path)
    if p.exists() and p.suffix == ".jsonl":
        import json
        rows = []
        for line in p.read_text().splitlines():
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    logger.warning("load_preference_dataset: %s: %s", type(exc).__name__, exc)
                    continue
        return Dataset.from_list(rows)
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
            target_modules=["q_proj", "v_proj"],
        ))

        dataset = load_preference_dataset(dataset_path)
        validate_preference_dataset(dataset)

        trainer = make_trainer(out, model, tokenizer, dataset, ref_model)
        logger.info("Starting %s (%s)...", label, settings)
        result = trainer.train()
        trainer.save_model(str(out))
        tokenizer.save_pretrained(out)

        metrics = {f"{metric}_loss": result.training_loss, "train_steps": result.global_step}
        logger.info("%s complete: %s | loss=%.4f", label, out, metrics[f"{metric}_loss"])
        return {"output_path": str(out), "metrics": metrics, "error": ""}

    except Exception as exc:
        logger.error("%s failed: %s", label, exc, exc_info=True)
        return {"output_path": "", "metrics": {}, "error": str(exc)}
