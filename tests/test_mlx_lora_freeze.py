"""setup_student must freeze the base model before adding LoRA, or every weight trains."""
from __future__ import annotations

import types

from distill.compute.training.backends.mlx_prepare import setup_student


class _FakeModel:
    def __init__(self, calls):
        self.calls = calls
        self.model = types.SimpleNamespace(layers=[object(), object()])

    def freeze(self):
        self.calls.append("freeze")

    def train(self):
        self.calls.append("train")

    def trainable_parameters(self):
        return {}


def test_base_model_is_frozen_before_lora_is_applied():
    calls: list[str] = []
    model = _FakeModel(calls)

    def to_lora(m, n, cfg):
        calls.append(f"lora(rank={cfg['rank']}, blocks={n})")

    setup_student(types.SimpleNamespace(lora_r=8), "x", lambda _p: (model, "tok"), to_lora)
    assert calls == ["freeze", "lora(rank=8, blocks=2)", "train"]
