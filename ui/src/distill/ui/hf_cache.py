"""Find HuggingFace model snapshots in local caches, shared by both UIs."""
from __future__ import annotations

import logging
from pathlib import Path

from distill.infra.paths import model_id_from_hub_dir
from distill.infra.artifacts import HF_CONFIG_FILE

logger = logging.getLogger(__name__)


def is_hf_model_dir(d: Path) -> bool:
    """Return True if d looks like a complete HuggingFace model directory."""
    if not (d / HF_CONFIG_FILE).exists():
        return False
    return bool(
        list(d.glob("*.safetensors"))
        or list(d.glob("model*.bin"))
        or (d / "pytorch_model.bin").exists()
    )


def scan_hf_hub_cache(hub_root: Path) -> list[tuple[str, str]]:
    """Return (model id, snapshot path) for every model in an HF hub cache dir."""
    results: list[tuple[str, str]] = []
    if not hub_root.exists():
        return results
    try:
        for entry in sorted(hub_root.iterdir()):
            if not entry.is_dir() or not entry.name.startswith("models--"):
                continue
            label = model_id_from_hub_dir(entry.name)
            snaps = entry / "snapshots"
            if not snaps.exists():
                continue
            try:
                for snap in sorted(snaps.iterdir(),
                                   key=lambda p: p.stat().st_mtime, reverse=True):
                    if snap.is_dir() and is_hf_model_dir(snap):
                        results.append((label, str(snap)))
                        break
            except PermissionError as exc:
                logger.warning("scan_hf_hub_cache: %s: %s", type(exc).__name__, exc)
                continue
    except PermissionError as exc:
        logger.warning("scan_hf_hub_cache: %s: %s", type(exc).__name__, exc)
    return results
