"""configs/*.json defaults must match the dataclass fallbacks in distill.infra.config."""
import dataclasses
import json

import pytest

from distill.infra import config as C
from distill.infra.paths import project_dir

CONFIGS = project_dir() / "configs"
SECTIONS = {
    "services": C.ServiceConfig,
    "training": C.TrainingConfig,
    "eval": C.EvalConfig,
    "filter": C.FilterConfig,
    "datagen": C.DataGenConfig,
}


def _defaults(cls) -> dict:
    return {f.name: getattr(cls(), f.name) for f in dataclasses.fields(cls)}


@pytest.mark.parametrize("section", SECTIONS)
def test_defaults_json_matches_dataclass(section):
    raw = json.loads((CONFIGS / "defaults.json").read_text())[section]
    py = _defaults(SECTIONS[section])
    unknown = set(raw) - set(py)
    assert not unknown, f"{section}: keys in defaults.json that the loader ignores: {sorted(unknown)}"
    assert {k: py[k] for k in raw} == raw


@pytest.mark.parametrize("name,cls", [("models", C.ModelConfig), ("thermal", C.ThermalConfig)])
def test_scalar_keys_match_dataclass(name, cls):
    raw = {k: v for k, v in json.loads((CONFIGS / f"{name}.json").read_text()).items()
           if not k.startswith("_") and k not in ("cache_models", "cache_datasets")}
    py = _defaults(cls)
    unknown = set(raw) - set(py)
    assert not unknown, f"{name}.json: keys the loader ignores: {sorted(unknown)}"
    assert {k: py[k] for k in raw} == raw


@pytest.mark.parametrize("path", sorted(CONFIGS.glob("*.json")), ids=lambda p: p.name)
def test_every_config_file_parses(path):
    json.loads(path.read_text())
