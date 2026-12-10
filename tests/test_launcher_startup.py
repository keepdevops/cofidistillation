"""The launcher UI must build, and its discovery must read a real HF cache.

The launcher builds its dropdowns at startup from discover_*(); a bad edit there
(discover_datasets passed the function hf_home to Path) crashed it on launch while every
other test passed.
"""
from __future__ import annotations

import pytest


@pytest.fixture
def hf_cache(tmp_path, monkeypatch):
    """An HF_HOME holding one cached dataset and one cached model."""
    (tmp_path / "datasets" / "datasets--acme--widgets").mkdir(parents=True)
    snap = tmp_path / "hub" / "models--acme--tiny" / "snapshots" / "abc"
    snap.mkdir(parents=True)
    (snap / "config.json").write_text("{}")
    (snap / "model.safetensors").write_bytes(b"")
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    return tmp_path


def test_discovery_reads_the_hf_cache(hf_cache):
    from distill.ui.launch import discovery
    assert "acme/widgets" in discovery.discover_datasets()
    assert "acme/tiny" in discovery.discover_students()
    assert "acme/tiny" in discovery.discover_teachers()
    assert isinstance(discovery.discover_output_dirs(), list)


def test_discovery_with_no_hf_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "nothing-here"))
    from distill.ui.launch import discovery
    assert isinstance(discovery.discover_datasets(), list)
    assert isinstance(discovery.discover_students(), list)


def test_launcher_ui_builds():
    import gradio as gr
    from distill.ui.launch.ui import build_ui
    assert isinstance(build_ui(), gr.Blocks)
