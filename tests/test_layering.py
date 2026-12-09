"""Enforce the package layering: UI -> COMPUTE -> DATA, never the reverse.

The three distributions (data/, compute/, ui/) share the `distill` namespace.
`config`, `infra` and `notifications` ship inside distill-data as the shared base.
Run with: python -m pytest tests/test_layering.py -v
"""
from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LAYERS = {"data": 0, "compute": 1, "ui": 2}
# distill.<sub> -> owning distribution
OWNER = {"data": "data", "infra": "data", "config": "data", "notifications": "data",
         "compute": "compute", "ui": "ui"}


def _sources():
    for dist in LAYERS:
        for path in (ROOT / dist / "src").rglob("*.py"):
            yield dist, path


def _package_of(path: Path) -> list[str]:
    rel = path.relative_to(next(p for p in path.parents if p.name == "src")).with_suffix("")
    parts = list(rel.parts)
    return parts if parts[-1] == "__init__" and parts.pop() else parts[:-1]


def _distill_imports(path: Path):
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            yield node.lineno, node.module
        elif isinstance(node, ast.ImportFrom) and node.level:
            base = _package_of(path)[: len(_package_of(path)) - node.level + 1]
            yield node.lineno, ".".join(base + ([node.module] if node.module else []))
        elif isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name


def test_imports_only_point_downwards():
    violations = []
    for dist, path in _sources():
        for lineno, mod in _distill_imports(path):
            parts = mod.split(".")
            if parts[0] != "distill" or len(parts) < 2:
                continue
            owner = OWNER.get(parts[1])
            if owner and LAYERS[owner] > LAYERS[dist]:
                violations.append(f"{path.relative_to(ROOT)}:{lineno} ({dist}) imports {mod} ({owner})")
    assert not violations, "layer violations:\n  " + "\n  ".join(violations)


def test_every_distill_import_resolves():
    unresolved = []
    for _, path in _sources():
        for lineno, mod in _distill_imports(path):
            if mod.split(".")[0] not in ("distill", "distil"):
                continue
            if importlib.util.find_spec(mod) is None:
                unresolved.append(f"{path.relative_to(ROOT)}:{lineno} {mod}")
    assert not unresolved, "unresolvable imports:\n  " + "\n  ".join(unresolved)


def test_distill_stays_a_namespace_package():
    # An __init__.py directly under src/distill/ would shadow the other two distributions.
    for dist in LAYERS:
        assert not (ROOT / dist / "src" / "distill" / "__init__.py").exists(), dist
