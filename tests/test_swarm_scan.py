"""The Export and Swarm Export "Scan" buttons call detect_artifacts_summary with no arguments. It used to call
detect_artifacts() without its required output folder, so both buttons raised a TypeError."""
from __future__ import annotations

from distill.ui.tabs import swarm_utils


def _roots(monkeypatch, *roots):
    monkeypatch.setattr(swarm_utils, "_SCAN_ROOTS", list(roots))


def test_scan_finds_run_folders_and_formats(tmp_path, monkeypatch):
    run = tmp_path / "run1"
    run.mkdir()
    (run / "config.json").write_text("{}")
    (run / "model.safetensors").write_bytes(b"x" * 10)
    (tmp_path / "empty_run").mkdir()
    _roots(monkeypatch, tmp_path)
    summary, paths = swarm_utils.detect_artifacts_summary()
    assert paths == [str(run)]                       # the empty folder has no model formats, so it is left out
    assert "pytorch" in summary and str(run) in summary


def test_scan_sees_gguf_in_the_root_itself(tmp_path, monkeypatch):
    (tmp_path / "m.gguf").write_bytes(b"x")
    _roots(monkeypatch, tmp_path)
    _, paths = swarm_utils.detect_artifacts_summary()
    assert paths == [str(tmp_path)]


def test_scan_with_nothing_found_or_missing_roots_does_not_raise(tmp_path, monkeypatch):
    _roots(monkeypatch, tmp_path / "does-not-exist", tmp_path)
    summary, paths = swarm_utils.detect_artifacts_summary()
    assert paths == [] and "No artifacts found" in summary
