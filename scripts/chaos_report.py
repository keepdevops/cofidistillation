"""Config and result-tracking types for chaos_monkey.py."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime

logger = logging.getLogger("chaos_monkey")


@dataclass
class ChaosConfig:
    url: str = "http://127.0.0.1:7860"
    iterations: int = 50
    delay_min: float = 0.2
    delay_max: float = 1.0
    seed: int | None = None
    report_path: str = "chaos_report.json"
    headless: bool = False
    tab_pause: float = 0.5     # seconds after switching tab
    actions_per_tab: int = 5   # interactions to perform per tab visit


# ── Result tracking ──────────────────────────────────────────────────────────

@dataclass
class Incident:
    iteration: int
    kind: str          # "js_error", "page_crash", "timeout", "unexpected_close"
    message: str
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())


@dataclass
class RunReport:
    config: dict
    interactions: int = 0
    incidents: list[Incident] = field(default_factory=list)
    elapsed_seconds: float = 0.0

    def add_incident(self, it: int, kind: str, msg: str) -> None:
        self.incidents.append(Incident(it, kind, msg))
        logger.warning("[%d] %s: %s", it, kind, msg[:200])

    def to_dict(self) -> dict:
        return {
            "config": self.config,
            "interactions": self.interactions,
            "incidents": [vars(i) for i in self.incidents],
            "elapsed_seconds": round(self.elapsed_seconds, 2),
            "summary": {
                "total_incidents": len(self.incidents),
                "by_kind": _count_by(self.incidents, "kind"),
            },
        }


def _count_by(items: list, attr: str) -> dict:
    out: dict[str, int] = {}
    for item in items:
        out[getattr(item, attr)] = out.get(getattr(item, attr), 0) + 1
    return out
