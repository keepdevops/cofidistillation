"""Run-directory file names live in distill.infra.artifacts, not as bare strings in the sources."""
from __future__ import annotations

import ast

from distill.infra import artifacts
from distill.infra.paths import project_dir


def _source_files():
    for tree in ("compute", "data", "ui"):
        yield from (project_dir() / tree / "src").rglob("*.py")


def test_no_bare_artifact_names():
    offenders = []
    for path in _source_files():
        if path.name == "artifacts.py":
            continue
        tree = ast.parse(path.read_text(), filename=str(path))
        parents = {c: p for p in ast.walk(tree) for c in ast.iter_child_nodes(p)}
        for n in ast.walk(tree):
            if (isinstance(n, ast.Constant) and isinstance(n.value, str)
                    and n.value.removeprefix("./") in artifacts.ARTIFACT_NAMES
                    and not isinstance(parents.get(n), (ast.Expr, ast.JoinedStr))):
                offenders.append(f"{path.relative_to(project_dir())}:{n.lineno} "
                                 f"{n.value!r} -> artifacts.{artifacts.ARTIFACT_NAMES[n.value.removeprefix('./')]}")
    assert not offenders, "use the constants in distill.infra.artifacts:\n  " + "\n  ".join(offenders)


def test_every_name_maps_to_a_constant_with_that_value():
    for name, const in artifacts.ARTIFACT_NAMES.items():
        assert getattr(artifacts, const) == name
    constants = {k for k, v in vars(artifacts).items() if k.endswith(("_FILE", "_DIR")) and isinstance(v, str)}
    assert constants == set(artifacts.ARTIFACT_NAMES.values())
