"""UniversalModelLoader.load: format auto-detection and path handling.

Regression tests for two bugs that made the Evaluate tab unable to load any model:
`detected.value` on a plain string constant, and Hugging Face ids resolved as
cwd-relative paths. The backend loaders are stubbed, so no weights are read.
Run with: python -m pytest tests/test_universal_loader.py -v
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from distill.compute.backends import universal_loader as ul  # noqa: E402


def _stub_pytorch(monkeypatch):
    seen = []

    def fake(path):
        seen.append(path)
        return True, "stub loaded", object(), object()

    monkeypatch.setattr(ul, "load_pytorch", fake)
    return seen


def _hf_dir(path: Path, config: dict | None = None) -> Path:
    path.mkdir()
    (path / "config.json").write_text(json.dumps(config or {}))
    (path / "model.safetensors").write_bytes(b"")
    return path


def test_local_directory_is_auto_detected(tmp_path, monkeypatch):
    seen = _stub_pytorch(monkeypatch)
    loader = ul.UniversalModelLoader()
    ok, msg = loader.load(str(_hf_dir(tmp_path / "model")))
    assert ok, msg
    assert loader.backend == ul.ModelFormat.PYTORCH
    assert seen == [str((tmp_path / "model").resolve())]


def test_relative_local_path_becomes_absolute(tmp_path, monkeypatch):
    seen = _stub_pytorch(monkeypatch)
    _hf_dir(tmp_path / "rel_model")
    monkeypatch.chdir(tmp_path)
    ok, _ = ul.UniversalModelLoader().load("rel_model")
    assert ok and seen == [str((tmp_path / "rel_model").resolve())]


def test_hf_id_is_not_treated_as_a_local_path(tmp_path, monkeypatch):
    seen = _stub_pytorch(monkeypatch)
    monkeypatch.chdir(tmp_path)
    ok, _ = ul.UniversalModelLoader().load("HuggingFaceTB/SmolLM2-360M-Instruct", backend="pytorch")
    assert ok and seen == ["HuggingFaceTB/SmolLM2-360M-Instruct"]


def test_unrecognised_directory_reports_unknown_format(tmp_path, monkeypatch):
    _stub_pytorch(monkeypatch)
    (tmp_path / "empty").mkdir()
    ok, msg = ul.UniversalModelLoader().load(str(tmp_path / "empty"))
    assert not ok and "Unknown or unsupported format" in msg


def test_mlx_quantized_export_is_detected_as_mlx(tmp_path):
    quant = {"group_size": 64, "bits": 4, "mode": "affine"}
    model = _hf_dir(tmp_path / "mlx_q4", {"quantization": quant, "quantization_config": quant})
    assert ul.detect_model_format(str(model)) == ul.ModelFormat.MLX


def test_hf_quantized_and_plain_models_stay_pytorch(tmp_path):
    bnb = {"quantization_config": {"quant_method": "bitsandbytes", "load_in_4bit": True}}
    assert ul.detect_model_format(str(_hf_dir(tmp_path / "bnb", bnb))) == ul.ModelFormat.PYTORCH
    assert ul.detect_model_format(str(_hf_dir(tmp_path / "plain"))) == ul.ModelFormat.PYTORCH


def test_unreadable_config_falls_back_to_pytorch(tmp_path):
    model = _hf_dir(tmp_path / "broken")
    (model / "config.json").write_text("{not json")
    assert ul.detect_model_format(str(model)) == ul.ModelFormat.PYTORCH


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-v"]))
