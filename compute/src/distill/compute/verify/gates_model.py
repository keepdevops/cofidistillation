"""Method-specific model gates. torch and transformers are imported lazily, inside each gate."""
from __future__ import annotations

import json
import math
from pathlib import Path

from distill.infra.config import cfg
from distill.infra.artifacts import ADAPTER_CONFIG_FILE, TRAINER_STATE_FILE

from distill.compute.verify.result import GateResult, failed, passed, unchecked

_SPECIALS = ("bos_token_id", "eos_token_id", "pad_token_id")


def check_tokenizer_alignment(teacher: str, student: str) -> GateResult:
    """Teacher and student must share the full vocabulary mapping and special token ids."""
    from transformers import AutoTokenizer

    name = "tokenizer_alignment"
    t, s = AutoTokenizer.from_pretrained(teacher), AutoTokenizer.from_pretrained(student)
    problems = []
    if len(t) != len(s):
        problems.append(f"len {len(t)} vs {len(s)}")
    if t.get_vocab() != s.get_vocab():
        problems.append("token->id maps differ")
    for attr in _SPECIALS:
        if getattr(t, attr) != getattr(s, attr):
            problems.append(f"{attr} {getattr(t, attr)} vs {getattr(s, attr)}")
    if problems:
        return failed(name, "; ".join(problems))
    return passed(name, f"vocab {len(t)} identical, bos/eos/pad match")


def check_loss_health(checkpoint: str) -> GateResult:
    """Training loss in trainer_state.json is finite and ends below where it started."""
    name = "loss_health"
    path = Path(checkpoint) / TRAINER_STATE_FILE
    if not path.exists():
        return unchecked(name, f"{path.name} not found; cannot check the loss curve")
    losses = [e["loss"] for e in json.loads(path.read_text()).get("log_history", []) if "loss" in e]
    if len(losses) < 2:
        return unchecked(name, f"only {len(losses)} logged loss values")
    if not all(math.isfinite(x) for x in losses):
        return failed(name, "NaN or inf in the training loss")
    if losses[-1] >= losses[0]:
        return failed(name, f"loss did not decrease ({losses[0]:.4f} -> {losses[-1]:.4f})", losses[-1], losses[0])
    return passed(name, f"loss {losses[0]:.4f} -> {losses[-1]:.4f} over {len(losses)} logs")


def check_kd_settings(manifest: dict | None) -> GateResult:
    name = "kd_settings_logged"
    m = manifest or {}
    hp = m.get("hyperparameters") or {}
    missing = [k for k in ("temperature", "alpha") if k not in hp]
    if missing:
        return failed(name, f"manifest hyperparameters lack {missing}")
    return passed(name, f"T={hp['temperature']} alpha={hp['alpha']}")


def check_lora_health(checkpoint: str) -> GateResult:
    """Every adapter module has non-zero lora_B and the adapter covers the configured target modules."""
    import torch
    from safetensors.torch import load_file

    name = "lora_adapter_health"
    ckpt = Path(checkpoint)
    weights_file = ckpt / "adapter_model.safetensors"
    if not weights_file.exists():
        return failed(name, f"missing {weights_file}")
    weights = load_file(str(weights_file))
    b = {k: v for k, v in weights.items() if "lora_B" in k}
    if not b:
        return failed(name, "no lora_B tensors in the adapter")
    dead = [k for k, v in b.items() if torch.all(v == 0)]
    if dead:
        return failed(name, f"{len(dead)}/{len(b)} lora_B matrices are all zero, e.g. {dead[0]}", len(dead), 0)
    config_file = ckpt / ADAPTER_CONFIG_FILE
    targets = set(json.loads(config_file.read_text()).get("target_modules", [])) if config_file.exists() else set()
    uncovered = sorted(t for t in targets if not any(f".{t}." in k for k in b))
    if uncovered:
        return failed(name, f"target modules with no adapter weights: {uncovered}")
    return passed(name, f"{len(b)} lora_B tensors all non-zero; targets {sorted(targets) or 'unknown'} covered")


def check_merge_drift(checkpoint: str, device_name: str | None = None) -> GateResult:
    """merge_and_unload() must not move the logits by more than cfg.verify.merge_drift."""
    import torch
    from peft import AutoPeftModelForCausalLM
    from transformers import AutoTokenizer

    from distill.compute.verify.device import clear_memory, pick_device

    name = "lora_merge_drift"
    device, _ = pick_device()
    dtype = torch.float32  # drift is measured in fp32 so rounding noise is not the signal
    tok = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoPeftModelForCausalLM.from_pretrained(checkpoint, torch_dtype=dtype).to(device).eval()
    ids = tok("The quick brown fox jumps over the lazy dog.", return_tensors="pt").to(device)
    with torch.no_grad():
        before = model(**ids).logits.float().cpu()
        after = model.merge_and_unload()(**ids).logits.float().cpu()
    drift = float((before - after).abs().max())
    del model
    clear_memory(device)
    limit = cfg.verify.merge_drift
    return (passed if drift < limit else failed)(name, f"max |logit drift| {drift:.2e} (limit {limit:.0e})", drift, limit)


def check_top5_agreement() -> GateResult:
    return unchecked("top5_agreement", "student/teacher top-5 token agreement on eval is not implemented yet")
