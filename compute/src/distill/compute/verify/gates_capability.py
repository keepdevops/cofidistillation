"""Capability and speed gates: student vs teacher on the eval set, one model in memory at a time."""
from __future__ import annotations

import logging
import time
from collections import Counter

from distill.infra.config import cfg

from distill.compute.verify import gates_paired as paired
from distill.compute.verify import gates_top5 as top5
from distill.compute.verify.gates_top5 import first_position
from distill.compute.verify.result import GateResult, failed, passed, unchecked
from distill.compute.verify.schema import EvalRow
from distill.compute.verify.scoring import norm, score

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
    """Greedy-decode every eval row; return accuracy counts, tokens/sec and peak memory.

    Also records each row's first-answer-token top-5 ids and entropy for ``first_token_agreement``.
    """
    import torch

    from distill.compute.verify.device import clear_memory, memory_gb, pick_device, sync_device

    device, dtype = pick_device()
    model, tok = _load(path, device, dtype, is_lora)
    max_new = cfg.verify.max_new_tokens
    with torch.no_grad():
        model.generate(**_encode(tok, "Warmup prompt", device), max_new_tokens=8, pad_token_id=tok.pad_token_id)
    sync_device(device)
    correct = tokens = 0
    hits: list[bool] = []
    answers: list[str] = []
    texts: list[str] = []
    trace: list[dict] = []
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
        text = tok.decode(gen, skip_special_tokens=True)
        answers.append(norm(text))
        texts.append(text)
        hits.append(bool(score(text, row)))
        correct += int(hits[-1])
        top, ent = first_position(model, inputs["input_ids"][0].cpu())
        trace.append({"top5": top, "entropy": ent})
    vocab_id = hash(frozenset(tok.get_vocab().items()))
    del model, tok
    clear_memory(device)
    return {"device": device.type, "n": len(rows), "correct": correct, "tokens": tokens,
            "seconds": seconds, "peak_mem_gb": peak, "answers": answers, "texts": texts, "hits": hits,
            "trace": trace or None, "vocab_id": vocab_id}


def _acc(m: dict) -> float:
    return m["correct"] / m["n"] if m["n"] else 0.0


def _tps(m: dict) -> float:
    return m["tokens"] / m["seconds"] if m["seconds"] > 0 else 0.0


def top_answer_share(answers: list[str]) -> tuple[str, float]:
    """The most common answer and the percentage of responses it makes up."""
    top, n = Counter(answers).most_common(1)[0]
    return top, 100 * n / len(answers)


def compare(teacher: dict, student: dict, base: dict | None = None, control: dict | None = None,
            control_gate=None) -> list[GateResult]:
    """Turn the ``measure`` results into the retention, speed, memory, gain-over-base and collapse gates."""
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
    return [retention, speed, memory, _gain_over_base(student, base), _degenerate_output(student), top5.gate(teacher, student),
            *_paired_gates(teacher, student, base),
            *([control_gate(student.get("hits"), control["hits"] if control else None)] if control_gate else [])]


def _paired_gates(teacher: dict, student: dict, base: dict | None) -> list[GateResult]:
    if not (teacher.get("hits") and student.get("hits")):
        return [unchecked("retention_ci", "no per-row results were recorded"), unchecked("gain_ci", "no per-row results were recorded")]
    return [paired.retention_ci(teacher["hits"], student["hits"]),
            paired.gain_ci(student["hits"], base["hits"] if base else None)]


def _gain_over_base(student: dict, base: dict | None) -> GateResult:
    name, need = "gain_over_base", cfg.verify.min_gain_over_base
    if base is None:
        return unchecked(name, "no base model id (pass --base, or use a LoRA adapter or a run manifest that names the student)")
    gain = 100 * (_acc(student) - _acc(base))
    detail = f"student {_acc(student):.1%} vs untrained base {_acc(base):.1%} = {gain:+.1f} points (need >= {need})"
    return (passed if gain >= need else failed)(name, detail, gain, need)


def _degenerate_output(student: dict) -> GateResult:
    name, limit = "degenerate_output", cfg.verify.max_single_answer_pct
    if not student.get("answers"):
        return unchecked(name, "no per-row answers were recorded")
    top, share = top_answer_share(student["answers"])
    detail = f"most common answer {top[:40]!r} makes up {share:.1f}% of {len(student['answers'])} responses (limit {limit}%)"
    return (passed if share <= limit else failed)(name, detail, share, limit)


def run_capability(teacher: str, student: str, rows: list[EvalRow], is_lora: bool, base: str | None = None,
                   control: str | None = None, control_is_lora: bool = False, control_gate=None,
                   out: dict | None = None) -> list[GateResult]:
    LOG.info("measuring teacher %s on %d rows", teacher, len(rows))
    t = measure(teacher, rows, is_lora=False)
    LOG.info("measuring student %s", student)
    s = measure(student, rows, is_lora=is_lora)
    b = None
    if base and base != student:
        LOG.info("measuring untrained base %s", base)
        b = measure(base, rows, is_lora=False)
    c = None
    if control:
        LOG.info("measuring plain-SFT control %s", control)
        c = measure(control, rows, is_lora=control_is_lora)
    if out is not None:
        out["student_hits"], out["student_texts"], out["teacher_texts"] = s.get("hits"), s.get("texts"), t.get("texts")
    return compare(t, s, b, c, control_gate)
