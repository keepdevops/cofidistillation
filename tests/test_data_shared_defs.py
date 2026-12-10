"""Offline switch, backend names and default domain are each defined once."""
from __future__ import annotations

import os
from pathlib import Path
import typing

import pytest

from distill.config.schemas import TrainingConfig
from distill.data import magpie_filter
from distill.infra.cli_common import DATASETS_OFFLINE_VAR, OFFLINE_ENV, hf_datasets_offline
from distill.infra.registry import registry


@pytest.mark.parametrize("before", [None, "0"])
def test_hf_datasets_offline_restores_the_variable_even_on_error(monkeypatch, before):
    if before is None:
        monkeypatch.delenv(DATASETS_OFFLINE_VAR, raising=False)
    else:
        monkeypatch.setenv(DATASETS_OFFLINE_VAR, before)
    with pytest.raises(RuntimeError):
        with hf_datasets_offline():
            assert os.environ[DATASETS_OFFLINE_VAR] == "1"
            raise RuntimeError("load failed")
    assert os.environ.get(DATASETS_OFFLINE_VAR) == before


def test_offline_env_includes_the_datasets_variable():
    assert OFFLINE_ENV[DATASETS_OFFLINE_VAR] == "1"


def test_schema_backends_are_the_registry_backends():
    literal = typing.get_args(TrainingConfig.model_fields["backend"].annotation)
    assert set(literal) == set(registry.backend_choices())


def test_artifact_detector_labels_are_known_backends_or_formats():
    import ast
    import inspect

    from distill.infra import artifact_detector

    known = set(registry.backend_choices()) | set(registry.export_format_keys())
    tree = ast.parse(inspect.getsource(artifact_detector))
    labels = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Subscript) and isinstance(t.slice, ast.Constant)
                                             and t.slice.value == "training_method" for t in n.targets):
            if isinstance(n.value, ast.Constant) and isinstance(n.value.value, str):
                labels.add(n.value.value)
    assert labels - {"unknown", "sft"} <= known, labels - known


def test_default_domain_is_the_built_in_pool():
    pools, cfgs = magpie_filter.load_domain_registry(Path("/nonexistent/domains.json"))
    assert list(pools) == list(cfgs) == [magpie_filter.DEFAULT_DOMAIN]
