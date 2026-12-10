"""Planted failures for the torch-backed verify gates (tiny hand-built adapters and tokenizers)."""
from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")
from safetensors.torch import save_file  # noqa: E402

from distill.compute.verify import gates_model as gm  # noqa: E402
from distill.compute.verify.result import FAIL, NOT_CHECKED, PASS  # noqa: E402


def adapter(tmp_path, b_values, targets=("q_proj", "v_proj")):
    tensors = {}
    for t in targets:
        tensors[f"base_model.model.layers.0.self_attn.{t}.lora_A.weight"] = torch.ones(2, 4)
        tensors[f"base_model.model.layers.0.self_attn.{t}.lora_B.weight"] = b_values(t)
    save_file(tensors, str(tmp_path / "adapter_model.safetensors"))
    (tmp_path / "adapter_config.json").write_text(json.dumps({"target_modules": ["q_proj", "v_proj"]}))
    return str(tmp_path)


def test_lora_healthy_passes(tmp_path):
    assert gm.check_lora_health(adapter(tmp_path, lambda t: torch.ones(4, 2))).status == PASS


def test_lora_dead_layer_fails(tmp_path):
    ck = adapter(tmp_path, lambda t: torch.zeros(4, 2) if t == "v_proj" else torch.ones(4, 2))
    r = gm.check_lora_health(ck)
    assert r.status == FAIL and "all zero" in r.detail


def test_lora_missing_target_module_fails(tmp_path):
    ck = adapter(tmp_path, lambda t: torch.ones(4, 2), targets=("q_proj",))
    r = gm.check_lora_health(ck)
    assert r.status == FAIL and "v_proj" in r.detail


def test_lora_missing_file_fails(tmp_path):
    assert gm.check_lora_health(str(tmp_path)).status == FAIL


def state(tmp_path, losses):
    (tmp_path / "trainer_state.json").write_text(json.dumps({"log_history": [{"loss": x} for x in losses]}))
    return str(tmp_path)


def test_loss_health(tmp_path):
    assert gm.check_loss_health(state(tmp_path, [2.0, 1.5, 1.0])).status == PASS
    assert gm.check_loss_health(state(tmp_path, [2.0, float("nan"), 1.0])).status == FAIL
    assert gm.check_loss_health(state(tmp_path, [1.0, 1.5, 2.0])).status == FAIL
    assert gm.check_loss_health(str(tmp_path / "nope")).status == NOT_CHECKED


def test_kd_settings_must_be_logged():
    assert gm.check_kd_settings(None).status == FAIL
    assert gm.check_kd_settings({"hyperparameters": {"temperature": 2.0, "alpha": 0.5}}).status == PASS


def test_tokenizer_vocab_mismatch_fails(tmp_path):
    tokenizers = pytest.importorskip("tokenizers")
    from transformers import PreTrainedTokenizerFast
    from tokenizers import Tokenizer, models

    def make(name, vocab):
        tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
        fast = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>", eos_token="<eos>", pad_token="<pad>")
        d = tmp_path / name
        fast.save_pretrained(d)
        return str(d)

    base = {"<unk>": 0, "<eos>": 1, "<pad>": 2, "a": 3}
    a, same, other = make("a", base), make("same", dict(base)), make("other", {**base, "b": 4})
    assert gm.check_tokenizer_alignment(a, same).status == PASS
    assert gm.check_tokenizer_alignment(a, other).status == FAIL
