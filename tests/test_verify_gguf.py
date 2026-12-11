"""GGUF gates: the failure paths and the parity verdicts, with the converter and server faked."""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from distill.compute.verify import gates_gguf as gg
from distill.compute.verify.result import FAIL, NOT_CHECKED, PASS
from distill.compute.verify.schema import EvalRow

ROWS = [EvalRow(prompt=f"q{i}", expected="positive", match="label", choices=["positive", "negative"]) for i in range(40)]


def hits(correct: int, n: int = 40) -> list[bool]:
    return [i < correct for i in range(n)]


def test_free_port_never_returns_a_reserved_service_port():
    assert all(gg.free_port() not in gg.RESERVED_PORTS for _ in range(30))


def test_chat_reply_is_schema_checked():
    ok = gg.ChatReply.model_validate_json('{"choices":[{"message":{"content":"positive"}}]}')
    assert ok.choices[0].message.content == "positive"
    with pytest.raises(ValidationError):
        gg.ChatReply.model_validate_json('{"error":"model not loaded"}')


def test_lora_adapter_is_not_checked():
    assert [r.status for r in gg.run("x", ROWS, None, is_lora=True)] == [NOT_CHECKED, NOT_CHECKED]


def test_missing_llama_cpp_is_not_checked(monkeypatch):
    monkeypatch.setattr(gg, "llama_dir", lambda: None)
    r = gg.run("x", ROWS, hits(30), is_lora=False)
    assert [g.status for g in r] == [NOT_CHECKED, NOT_CHECKED] and "llama.cpp" in r[0].detail


def test_a_converter_failure_is_a_fail_not_a_skip(monkeypatch):
    monkeypatch.setattr(gg, "llama_dir", lambda: "/x")
    monkeypatch.setattr(gg, "build_gguf", lambda *a: (_ for _ in ()).throw(RuntimeError("convert_hf_to_gguf failed (rc=1): bad tokenizer")))
    r = gg.run("x", ROWS, hits(30), is_lora=False)
    assert r[0].status == FAIL and "bad tokenizer" in r[0].detail and r[1].status == NOT_CHECKED


def test_a_server_that_never_comes_up_is_a_fail(monkeypatch, tmp_path):
    f = tmp_path / "m.gguf"
    f.write_bytes(b"0")
    monkeypatch.setattr(gg, "llama_dir", lambda: "/x")
    monkeypatch.setattr(gg, "build_gguf", lambda *a: (f, "Q4_K_M"))
    monkeypatch.setattr(gg, "serve_and_answer", lambda *a: (_ for _ in ()).throw(TimeoutError("llama-server not ready after 90s")))
    assert gg.run("x", ROWS, hits(30), is_lora=False)[0].status == FAIL


def _fake(monkeypatch, tmp_path, gguf_hits, answers):
    f = tmp_path / "m.gguf"
    f.write_bytes(b"0")
    monkeypatch.setattr(gg, "llama_dir", lambda: "/x")
    monkeypatch.setattr(gg, "build_gguf", lambda *a: (f, "Q4_K_M"))
    monkeypatch.setattr(gg, "serve_and_answer", lambda *a: (gguf_hits, answers))


def test_a_healthy_export_passes_both_gates(monkeypatch, tmp_path):
    _fake(monkeypatch, tmp_path, hits(30), ["positive"] * 40)
    r = gg.run("x", ROWS, hits(30), is_lora=False)
    assert [g.status for g in r] == [PASS, PASS]


def test_empty_answers_fail_the_export(monkeypatch, tmp_path):
    _fake(monkeypatch, tmp_path, hits(0), [""] * 40)
    assert gg.run("x", ROWS, hits(30), is_lora=False)[0].status == FAIL


def test_parity_proven_lost_and_inconclusive():
    n = 240
    student = [i < 130 for i in range(n)]
    assert gg.parity([i < 129 for i in range(n)], student, "Q4_K_M").status == PASS            # 1 row lost
    assert gg.parity([i < 40 for i in range(n)], student, "Q4_K_M").status == FAIL             # -37 points
    noisy = [(i % 2 == 0) for i in range(n)]                                                   # uncorrelated, ~50%
    assert gg.parity(noisy, student, "Q4_K_M").status == NOT_CHECKED


def test_parity_without_student_hits_is_not_checked():
    assert gg.parity(hits(30), None, "Q4_K_M").status == NOT_CHECKED
