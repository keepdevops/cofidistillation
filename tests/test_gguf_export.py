"""The GGUF export CLI (what the eval UI button and scripts/export_student_gguf.sh run), against a stub llama.cpp."""
from __future__ import annotations

import stat
import sys
from pathlib import Path

import pytest

from distill.compute.export import gguf
from distill.infra.config import cfg


def _stub_llama(root: Path) -> None:
    """A fake llama.cpp tree: a convert script and a llama-quantize that just write their outputs."""
    (root / "llama.cpp" / "build" / "bin").mkdir(parents=True)
    (root / "llama.cpp" / "convert_hf_to_gguf.py").write_text(
        "import sys\n"
        "out = sys.argv[sys.argv.index('--outfile') + 1]\n"
        "open(out, 'w').write('GGUF-F16')\n")
    quant = root / "llama.cpp" / "build" / "bin" / "llama-quantize"
    quant.write_text("#!/bin/sh\necho Q4 > \"$2\"\n")
    quant.chmod(quant.stat().st_mode | stat.S_IEXEC)


@pytest.fixture
def llama(tmp_path, monkeypatch):
    root = tmp_path / "llama"
    _stub_llama(root)
    models = root / "models"
    monkeypatch.setattr(cfg.paths, "llama_cpp_root", root)
    monkeypatch.setattr(cfg.paths, "llama_models_dir", models)
    return models


def test_exports_f16_and_quantizes_to_q4(llama, tmp_path):
    model = tmp_path / "run"
    model.mkdir()
    (model / "config.json").write_text("{}")
    assert gguf.main([str(model)]) == 0
    assert (llama / "run-f16.gguf").read_text() == "GGUF-F16"
    assert (llama / "run-Q4_K_M.gguf").exists(), "llama-quantize must be found under build/bin"


def test_missing_model_dir_fails_loudly(tmp_path):
    assert gguf.main([str(tmp_path / "nope")]) == 2


def test_ui_button_runs_the_cli(monkeypatch):
    from distill.ui.eval import gradio_ui_handlers_eval as h
    seen = {}
    monkeypatch.setattr(h, "_stream_subprocess", lambda cmd, **kw: iter([seen.setdefault("cmd", cmd)]))
    list(h.make_gguf_export_fn()("  ./run ", " /opt/llama "))
    assert seen["cmd"] == [sys.executable, "-m", "distill.compute.export.gguf", "./run", "--llama_dir", "/opt/llama"]
    seen.clear()
    list(h.make_gguf_export_fn()("./run", ""))
    assert "--llama_dir" not in seen["cmd"]
