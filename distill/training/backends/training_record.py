"""Record the settings a training stage actually ran with.

Written at launch to {output_dir}/training_run.json so a crashed run still
leaves its settings behind, and so the UI can show real hyperparameters
instead of guessing from distill_config.json (which can describe a different
run) or unpickling training_args.bin from an arbitrary directory.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

FILENAME = "training_run.json"


def write_training_run(output_dir, stage: str, settings: dict, extra: dict | None = None,
                       source: str = "recorded") -> Path:
    """Add/replace *stage* in training_run.json (stages: "sft", "reward").

    source is "recorded" for settings captured at launch, or "reconstructed"
    for a one-off backfill of a run that predates this file.
    """
    path = Path(output_dir) / FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    data: dict = {"stages": {}}
    if path.exists():
        try:
            data = json.loads(path.read_text())
            data.setdefault("stages", {})
        except json.JSONDecodeError as exc:
            logger.error("Ignoring unreadable %s (will be rewritten): %s", path, exc)
    data["stages"][stage] = {
        "source": source,
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "settings": {**settings, **(extra or {})},
    }
    path.write_text(json.dumps(data, indent=2, default=str))
    logger.info("Training settings (%s, %s) recorded to %s", stage, source, path)
    return path
