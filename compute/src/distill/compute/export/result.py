"""The dict every exporter returns: where the files went, which format, and why it failed (if it did)."""
from __future__ import annotations

from typing import Any


def export_result(fmt: str, output_path: Any = "", error: str = "", **extra: Any) -> dict[str, Any]:
    """``{"output_path", "format", **extra, "error"}``; ``output_path`` is "" when the export failed."""
    return {"output_path": str(output_path) if output_path else "", "format": fmt, **extra, "error": error}
