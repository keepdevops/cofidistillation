"""Capability and speed gates: student vs teacher on the eval set, one model in memory at a time."""
from __future__ import annotations

import logging
import time

from distill.infra.config import cfg

from distill.compute.verify.result import GateResult, failed, passed
from distill.compute.verify.schema import EvalRow
from distill.compute.verify.scoring import score

LOG = logging.getLogger(__name__)


def _load(path: str, device, dtype, is_lora: bool):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if is_lora:
        from peft import AutoPeftModelForCausalLM

        model = AutoPeftModelForCausalLM.from_pretrained(path, torch_dtype=dtype).merge_and_unload()
    else:
        model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype)
    return model.to(device).eval(), tok


def _encode(tok, prompt: str, device):
    """Chat template when the tokenizer has one (instruct models), raw text otherwise."""
    if getattr(tok, "chat_template", None):
        text = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                       tokenize=False, add_generation_prompt=True)
        return tok(text, return_tensors="pt", add_special_tokens=False).to(device)
    return tok(prompt, return_tensors="pt").to(device)


def measure(path: str, rows: list[EvalRow], is_lora: bool = False) -> dict:
    """Greedy-decode every eval row; return accuracy counts, tokens/sec and peak memory."""
    import torch

    from distill.compute.verify.device import clear_memory, memory_gb, pick_device, sync_device

    device, dtype = pick_device()
    model, tok = _load(path, device, dtype, is_lora)
    max_new = cfg.verify.max_new_tokens
    with torch.no_grad():
        model.generate(**_encode(tok, "Warmup prompt", device), max_new_tokens=8, pad_token_id=tok.pad_token_id)
    sync_device(device)
    correct = tokens = 0
    seconds = peak = 0.0
    for row in rows:
        inputs = _encode(tok, row.prompt, device)
        n_in = inputs["input_ids"].shape[1]
        sync_device(device)
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        sync_device(device)
        seconds += time.perf_counter() - t0
        peak = max(peak, memory_gb(device))
        gen = out[0][n_in:]
        tokens += len(gen)
        correct += int(score(tok.decode(gen, skip_special_tokens=True), row))
    del model, tok
    clear_memory(device)
    return {"device": device.type, "n": len(rows), "correct": correct, "tokens": tokens,
            "seconds": seconds, "peak_mem_gb": peak}


def _acc(m: dict) -> float:
    return m["correct"] / m["n"] if m["n"] else 0.0


def _tps(m: dict) -> float:
    return m["tokens"] / m["seconds"] if m["seconds"] > 0 else 0.0


def compare(teacher: dict, student: dict) -> list[GateResult]:
    """Turn two ``measure`` results into the retention, speed and memory gates."""
    v = cfg.verify
    t_acc, s_acc = _acc(teacher), _acc(student)
    if t_acc == 0:
        retention = failed("capability_retention", "teacher scored 0 on the eval set; the eval or the scorer is broken")
    else:
        ratio = s_acc / t_acc
        detail = f"student {s_acc:.1%} / teacher {t_acc:.1%} = {ratio:.3f} over {student['n']} rows"
        retention = (passed if ratio >= v.min_retention else failed)("capability_retention", detail, ratio, v.min_retention)
    speedup = _tps(student) / _tps(teacher) if _tps(teacher) > 0 else 0.0
    speed = (passed if speedup >= v.min_speedup else failed)(
        "speed_vs_teacher", f"{_tps(student):.1f} vs {_tps(teacher):.1f} tok/s = {speedup:.2f}x on {student['device']}",
        speedup, v.min_speedup)
    mem = student["peak_mem_gb"]
    memory = (passed if 0 < mem <= v.max_mem_gb else failed)(
        "peak_memory", f"{mem:.2f} GB peak vs {v.max_mem_gb} GB ceiling", mem, v.max_mem_gb)
    return [retention, speed, memory]


def run_capability(teacher: str, student: str, rows: list[EvalRow], is_lora: bool) -> list[GateResult]:
    LOG.info("measuring teacher %s on %d rows", teacher, len(rows))
    t = measure(teacher, rows, is_lora=False)
    LOG.info("measuring student %s", student)
    s = measure(student, rows, is_lora=is_lora)
    return compare(t, s)
