"""Data flywheel — capture live inference errors back into the training set.

When the deployed student model produces low-quality or incorrect responses,
those (prompt, bad_response, good_response) triples are logged and fed back
as preference pairs for the next DPO/ORPO alignment round.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_DEFAULT_FLYWHEEL_PATH = Path.home() / ".distill" / "flywheel.jsonl"


@dataclass
class FlywheelEntry:
    """A single feedback example captured from live inference."""
    prompt: str
    chosen: str             # good / corrected response
    rejected: str           # bad / original response
    source: str = "live"    # "live", "eval_failure", "user_correction"
    quality_score: float = 0.0
    model_id: str = ""
    timestamp: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_dpo_format(self) -> dict[str, Any]:
        """Return in TRL DPO dataset format."""
        return {
            "prompt":   self.prompt,
            "chosen":   self.chosen,
            "rejected": self.rejected,
        }


class FlywheelLog:
    """Append-only JSONL log of feedback examples."""

    def __init__(self, path: str | Path = _DEFAULT_FLYWHEEL_PATH) -> None:
        self.path = Path(path)

    def append(self, entry: FlywheelEntry) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a") as f:
            f.write(json.dumps(entry.to_dict()) + "\n")
        logger.debug("Flywheel: logged %s example (prompt=%s...)",
                     entry.source, entry.prompt[:40])

    def load_all(self) -> list[FlywheelEntry]:
        if not self.path.exists():
            return []
        entries: list[FlywheelEntry] = []
        for line in self.path.read_text(errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
                entries.append(FlywheelEntry(**{
                    k: v for k, v in d.items()
                    if k in FlywheelEntry.__dataclass_fields__
                }))
            except Exception as exc:
                logger.warning("Flywheel parse error: %s", exc)
        return entries

    def to_dpo_dataset(self) -> list[dict[str, Any]]:
        """Return all entries in TRL DPO format."""
        return [e.to_dpo_format() for e in self.load_all()]

    def export_to_hf_dataset(self) -> Any:
        """Convert to a HuggingFace Dataset for direct use in DPO training."""
        from datasets import Dataset
        rows = self.to_dpo_dataset()
        if not rows:
            return Dataset.from_dict({"prompt": [], "chosen": [], "rejected": []})
        return Dataset.from_list(rows)

    def stats(self) -> dict[str, Any]:
        entries = self.load_all()
        sources: dict[str, int] = {}
        for e in entries:
            sources[e.source] = sources.get(e.source, 0) + 1
        return {
            "total":   len(entries),
            "sources": sources,
            "path":    str(self.path),
        }

    def clear(self) -> None:
        if self.path.exists():
            self.path.unlink()
        logger.info("Flywheel log cleared: %s", self.path)


# ── Convenience functions ─────────────────────────────────────────────────────

_default_log = FlywheelLog()


def log_error(
    prompt: str,
    bad_response: str,
    good_response: str,
    model_id: str = "",
    quality_score: float = 0.0,
    source: str = "eval_failure",
) -> None:
    """Log a (prompt, bad, good) triple to the default flywheel log."""
    _default_log.append(FlywheelEntry(
        prompt=prompt,
        chosen=good_response,
        rejected=bad_response,
        source=source,
        quality_score=quality_score,
        model_id=model_id,
    ))


def get_flywheel_dataset() -> Any:
    """Return the current flywheel as a HF Dataset (empty if none logged)."""
    return _default_log.export_to_hf_dataset()


def flywheel_stats() -> dict[str, Any]:
    return _default_log.stats()
