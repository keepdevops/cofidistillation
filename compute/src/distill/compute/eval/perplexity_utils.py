"""Perplexity eval utilities: step detection, loss computation, model loading."""
from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Optional

import torch

from ..backends.cpp_utils import find_gguf, is_cpp_available
from ..backends.mlx_utils import is_mlx_available

logger = logging.getLogger(__name__)


def resolve_eval_backend(backend: str, checkpoint_dir: Path) -> tuple[bool, bool]:
    """Return (use_gguf, use_mlx) for --backend gguf|mlx|auto|pytorch; priority gguf > mlx > pytorch."""
    use_gguf = use_mlx = False
    if backend == "gguf":
        if not is_cpp_available():
            raise SystemExit("--backend gguf requested but llama.cpp binaries not found")
        use_gguf = True
    elif backend == "mlx":
        if not is_mlx_available():
            raise SystemExit("--backend mlx requested but mlx/mlx-lm not installed")
        use_mlx = True
    elif backend == "auto":
        gguf_candidate = find_gguf(str(checkpoint_dir))
        if gguf_candidate and is_cpp_available():
            use_gguf = True
            logger.info("Backend: GGUF/llama.cpp (auto-detected: %s)", Path(gguf_candidate).name)
        elif is_mlx_available():
            use_mlx = True
            logger.info("Backend: MLX (auto-detected)")
    return use_gguf, use_mlx


def detect_step(checkpoint_dir) -> Optional[int]:
    """Infer step number from checkpoint dir name (e.g. checkpoint-80 → 80)."""
    name = Path(checkpoint_dir).name
    if name.startswith("checkpoint-"):
        try:
            return int(name.split("-")[-1])
        except ValueError as exc:
            logger.warning("detect_step: %s: %s", type(exc).__name__, exc)
    return None


def last_step_in_jsonl(jsonl_path) -> int:
    if not Path(jsonl_path).exists():
        return 0
    last = 0
    try:
        with open(jsonl_path) as f:
            for line in f:
                try:
                    row = json.loads(line)
                    last = max(last, row.get("step", 0))
                except json.JSONDecodeError as exc:
                    logger.warning("last_step_in_jsonl: %s: %s", type(exc).__name__, exc)
                    continue
    except OSError as exc:
        logger.warning("last_step_in_jsonl: %s: %s", type(exc).__name__, exc)
    return last


def append_row_if_new(jsonl_path, row: dict) -> bool:
    """Append *row* to a JSONL file unless an identical row is already in it.

    Re-running an eval on an unchanged model reproduces the same row; appending
    it again only lengthens the history. Rows with any differing value (new
    model, new step, new metric) are always appended.

    Returns True if the row was appended, False if it was already present.
    """
    path = Path(jsonl_path)
    if path.exists():
        try:
            with open(path) as f:
                for line in f:
                    try:
                        if json.loads(line) == row:
                            logger.info("Identical row already in %s; not appending", path)
                            return False
                    except json.JSONDecodeError as exc:
                        logger.warning("append_row_if_new: %s: %s", type(exc).__name__, exc)
                        continue
        except OSError as e:
            logger.error("Could not read %s to check for duplicates: %s", path, e)
            raise
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")
    return True


@torch.no_grad()
def eval_loss(model, tokenizer, texts, max_length, batch_size, device) -> Optional[float]:
    """Compute mean token-level cross-entropy loss over texts."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i: i + batch_size]
        enc = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100

        out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        n_tokens = (labels != -100).sum().item()
        total_loss += out.loss.item() * n_tokens
        total_tokens += n_tokens

    if total_tokens == 0:
        return None
    return total_loss / total_tokens


@torch.no_grad()
def eval_model_at_path(model_id_or_path, tokenizer, texts, max_length, batch_size, device,
                       cache_dir=None, offline=False) -> Optional[float]:
    """Load a model from a path or HF id, eval loss, then unload."""
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(
        model_id_or_path,
        dtype=torch.bfloat16,
        device_map="auto",
        cache_dir=cache_dir,
        local_files_only=offline,
    )
    m.to(device)
    loss = eval_loss(m, tokenizer, texts, max_length, batch_size, device)
    del m
    if device.type == "mps":
        torch.mps.empty_cache()
    return loss
