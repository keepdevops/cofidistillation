"""
Shared training utilities for distillation scripts.

Centralises device detection, metric logging, pause-flag handling, and
model loading so that all backends behave consistently.
"""
from __future__ import annotations

import logging
import json
from pathlib import Path
from distill.infra.artifacts import ADAPTER_CONFIG_FILE, PAUSE_FLAG_FILE
from distill.infra.metrics_io import append_jsonl

logger = logging.getLogger(__name__)


def get_device():
    """Return the best available torch device: mps > cuda > cpu."""
    import torch
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def keep_awake(seconds: int = 3600) -> None:
    """Stop macOS sleeping during a long run by starting ``caffeinate`` in the background.

    Logs and carries on where ``caffeinate`` doesn't exist (non-macOS).
    """
    import subprocess
    try:
        subprocess.Popen(["caffeinate", "-i", "sleep", str(seconds)])
    except OSError as exc:
        logger.warning("keep_awake: could not start caffeinate: %s", exc)


def clear_device_cache(device) -> None:
    """Free any cached memory for the given device (MPS or CUDA)."""
    import torch
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


def check_pause_flag(output_dir: Path) -> bool:
    """Return True if pause.flag exists in output_dir (PauseFlagCallback protocol)."""
    flag_path = Path(output_dir) / PAUSE_FLAG_FILE
    if not flag_path.exists():
        return False
    try:
        with open(flag_path) as f:
            info = json.load(f)
        reason = info.get("reason", "unknown")
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("check_pause_flag: %s: %s", type(exc).__name__, exc)
        reason = PAUSE_FLAG_FILE
    import logging
    logging.getLogger(__name__).info("pause.flag detected (reason=%s). Stopping.", reason)
    return True


def write_metric(metrics_path: Path, step: int, epoch: float, **kwargs) -> None:
    """Append a metrics row to metrics.jsonl (MetricsCallback format)."""
    row = {"step": step, "epoch": epoch, **kwargs}
    append_jsonl(metrics_path, row)


def load_bf16_causal_lm(model_id: str, cache_dir, offline: bool):
    """A HF causal LM in bfloat16, placed automatically, from the cache (or the hub unless ``offline``)."""
    import torch
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map="auto",
        cache_dir=cache_dir, local_files_only=offline,
    )


def place_on(model, device):
    """``model.to(device)`` unless accelerate already dispatched it with offloaded modules (cpu/disk).

    ``load_bf16_causal_lm`` uses ``device_map="auto"``; moving a model with offloaded modules raises, and
    the dispatch already decided where each module lives.
    """
    dmap = getattr(model, "hf_device_map", None) or {}
    if any(str(d) in ("cpu", "disk") for d in dmap.values()) and len(set(map(str, dmap.values()))) > 1:
        logger.warning("model is dispatched across devices %s; not moving it to %s", sorted(set(map(str, dmap.values()))), device)
        return model
    return model.to(device)


def load_student_model(checkpoint_dir: Path, student_id: str, cache_dir, offline: bool,
                       device):
    """Load model + tokenizer from checkpoint_dir, handling LoRA adapter checkpoints.

    Returns:
        (model, tokenizer) — model is merged, eval mode, on device.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    checkpoint_dir = Path(checkpoint_dir)
    tok_dir = str(checkpoint_dir) if (checkpoint_dir / "tokenizer_config.json").exists() else student_id
    tokenizer = AutoTokenizer.from_pretrained(tok_dir, cache_dir=cache_dir, local_files_only=offline)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    is_adapter = (checkpoint_dir / ADAPTER_CONFIG_FILE).exists()
    if is_adapter:
        with open(checkpoint_dir / ADAPTER_CONFIG_FILE) as f:
            adapter_cfg = json.load(f)
        base_id = adapter_cfg.get("base_model_name_or_path", student_id)
        from peft import PeftModel
        base = AutoModelForCausalLM.from_pretrained(
            base_id, dtype=torch.bfloat16, device_map="auto",
            cache_dir=cache_dir, local_files_only=offline,
        )
        model = PeftModel.from_pretrained(base, str(checkpoint_dir))
        model = model.merge_and_unload()
    else:
        model = AutoModelForCausalLM.from_pretrained(
            str(checkpoint_dir), dtype=torch.bfloat16, device_map="auto",
            cache_dir=cache_dir, local_files_only=offline,
        )
    model.to(device)
    model.eval()
    return model, tokenizer
