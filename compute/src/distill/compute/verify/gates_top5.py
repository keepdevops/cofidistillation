"""First-answer-token agreement between student and teacher.

For a short-answer eval the answer is decided at the first generated token, so each model is run
on the prompt alone and its next-token distribution is read there. The gate scores how often the
student's top-1 token is the teacher's top-1 token. Later positions are not scored: the end-of-
sequence token that follows a one-word answer is in every model's top five, so including it only
adds agreement that carries no signal. Top-5 ids and the entropy are recorded for the report.
"""
from __future__ import annotations

from distill.infra.config import cfg

from distill.compute.verify.result import GateResult, failed, passed, unchecked

K = 5
NAME = "first_token_agreement"


def first_position(model, prompt_ids) -> tuple[list[int], float]:
    """Top-5 token ids and entropy (nats) of the model's next-token distribution after the prompt."""
    import torch

    ids = prompt_ids.unsqueeze(0).to(model.device)
    with torch.no_grad():
        logits = model(input_ids=ids).logits[0, -1].float()
    logp = torch.log_softmax(logits, dim=-1)
    entropy = float(-(logp.exp() * logp).sum())
    return torch.topk(logits, K).indices.cpu().tolist(), entropy


def summarize(teacher: list[dict], student: list[dict]) -> dict:
    n = len(teacher)
    top1 = sum(t["top5"][0] == s["top5"][0] for t, s in zip(teacher, student))
    in_top5 = sum(t["top5"][0] in s["top5"] for t, s in zip(teacher, student))
    return {"rows": n, "top1": top1 / n if n else 0.0, "teacher_in_student_top5": in_top5 / n if n else 0.0,
            "teacher_entropy": sum(t["entropy"] for t in teacher) / max(1, n),
            "student_entropy": sum(s["entropy"] for s in student) / max(1, n)}


def gate(teacher: dict, student: dict) -> GateResult:
    """The first_token_agreement gate from the two ``measure`` results."""
    need = cfg.verify.min_first_token_agreement
    if not teacher.get("trace") or not student.get("trace"):
        return unchecked(NAME, "no first-token distribution was recorded for the teacher and student")
    if teacher.get("vocab_id") != student.get("vocab_id"):
        return unchecked(NAME, "teacher and student tokenizers differ; token ids are not comparable")
    st = summarize(teacher["trace"], student["trace"])
    detail = (f"student's top-1 first token matches the teacher's on {st['top1']:.1%} of {st['rows']} rows "
              f"(need >= {need:.0%}); teacher's token is in the student's top-5 on {st['teacher_in_student_top5']:.1%}; "
              f"entropy student {st['student_entropy']:.3f} vs teacher {st['teacher_entropy']:.3f} nats")
    return (passed if st["top1"] >= need else failed)(NAME, detail, st["top1"], need)
