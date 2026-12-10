"""A failed load must leave the loader empty, not holding the previous model."""
from __future__ import annotations

from distill.compute.backends import universal_loader as ul


def test_failed_load_clears_the_previous_model(monkeypatch):
    loader = ul.UniversalModelLoader()
    monkeypatch.setattr(ul, "load_pytorch", lambda p: (True, "ok", "MODEL", "TOK"))
    assert loader.load("a", backend="pytorch")[0] and loader.model == "MODEL"

    monkeypatch.setattr(ul, "load_pytorch", lambda p: (False, "boom", None, None))
    assert not loader.load("b", backend="pytorch")[0]
    assert (loader.model, loader.tokenizer, loader.backend, loader.model_path) == (None, None, None, None)


def test_load_that_raises_also_clears(monkeypatch):
    loader = ul.UniversalModelLoader()
    monkeypatch.setattr(ul, "load_pytorch", lambda p: (True, "ok", "MODEL", "TOK"))
    loader.load("a", backend="pytorch")

    def explode(_p):
        raise RuntimeError("bad weights")
    monkeypatch.setattr(ul, "load_pytorch", explode)
    ok, msg = loader.load("b", backend="pytorch")
    assert not ok and "bad weights" in msg and loader.model is None
