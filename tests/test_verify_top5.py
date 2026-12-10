"""First-token agreement gate: pure scoring plus a planted failure on tiny real models."""
from __future__ import annotations

import pytest

from distill.compute.verify import gates_top5 as t5
from distill.compute.verify.result import FAIL, NOT_CHECKED, PASS


def row(top1, others=(11, 12, 13, 14), entropy=0.5):
    return {"top5": [top1, *others], "entropy": entropy}


def result(rows, vocab=1):
    return {"trace": rows, "vocab_id": vocab}


def test_identical_first_tokens_agree_fully():
    r = t5.gate(result([row(1), row(2)]), result([row(1), row(2)]))
    assert r.status == PASS and r.value == 1.0


def test_different_top1_fails_even_when_the_teacher_token_is_in_the_student_top5():
    teacher = result([row(1)] * 4)
    student = result([{"top5": [9, 1, 11, 12, 13], "entropy": 0.5}] * 4)   # teacher's token ranked second
    r = t5.gate(teacher, student)
    assert r.status == FAIL and r.value == 0.0 and "in the student's top-5 on 100.0%" in r.detail


def test_threshold_boundary_is_inclusive():
    from distill.infra.config import cfg
    n = 100
    k = round(cfg.verify.min_first_token_agreement * n)        # rows that must match to reach the minimum
    teacher = result([row(1)] * n)
    at_minimum = result([row(1)] * k + [row(9)] * (n - k))
    just_below = result([row(1)] * (k - 1) + [row(9)] * (n - k + 1))
    assert t5.gate(teacher, at_minimum).status == PASS
    assert t5.gate(teacher, just_below).status == FAIL


def test_constant_answer_student_scores_by_how_often_the_teacher_agrees():
    teacher = result([row(1)] * 3 + [row(2)] * 7)
    always_two = result([row(2)] * 10)
    assert t5.gate(teacher, always_two).value == 0.7


def test_missing_trace_and_different_tokenizers_are_unchecked_not_pass():
    assert t5.gate({"trace": None}, result([row(1)])).status == NOT_CHECKED
    assert t5.gate(result([row(1)], vocab=1), result([row(1)], vocab=2)).status == NOT_CHECKED


def test_entropy_is_reported():
    r = t5.gate(result([row(1, entropy=0.25)]), result([row(1, entropy=0.75)]))
    assert "student 0.750" in r.detail and "teacher 0.250" in r.detail


# ---- planted failure on real tiny models ----
torch = pytest.importorskip("torch")


def tiny(seed):
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                      num_attention_heads=2, num_key_value_heads=2)
    return Qwen2ForCausalLM(cfg).eval()


PROMPTS = [torch.randint(1, 64, (8,), generator=torch.Generator().manual_seed(i)) for i in range(30)]


def trace_of(model):
    return [dict(zip(("top5", "entropy"), t5.first_position(model, p))) for p in PROMPTS]


def test_first_position_shape():
    top, ent = t5.first_position(tiny(0), PROMPTS[0])
    assert len(top) == 5 and ent > 0


def test_same_weights_agree_and_different_weights_do_not():
    teacher = result(trace_of(tiny(0)))
    assert t5.gate(teacher, result(trace_of(tiny(0)))).status == PASS
    other = t5.gate(teacher, result(trace_of(tiny(1))))
    assert other.status == FAIL and other.value < 0.5
