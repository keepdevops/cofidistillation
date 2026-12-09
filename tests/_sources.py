"""The source files of the three packages, for the tests that scan them."""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

ROOT = Path(__file__).resolve().parent.parent
PACKAGES = ("data", "compute", "ui")


def source_files() -> Iterator[tuple[str, Path]]:
    for pkg in PACKAGES:
        for path in sorted((ROOT / pkg / "src").rglob("*.py")):
            if "__pycache__" not in path.parts:
                yield pkg, path
