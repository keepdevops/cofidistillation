"""Gate results and the report: PASS / FAIL / NOT_CHECKED, one verdict, one exit code."""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

LOG = logging.getLogger(__name__)

PASS, FAIL, NOT_CHECKED = "PASS", "FAIL", "NOT_CHECKED"
REPORT_NAME = "verify_report.json"


@dataclass
class GateResult:
    name: str
    status: str
    detail: str = ""
    value: Any = None
    threshold: Any = None


def passed(name: str, detail: str = "", value: Any = None, threshold: Any = None) -> GateResult:
    return GateResult(name, PASS, detail, value, threshold)


def failed(name: str, detail: str, value: Any = None, threshold: Any = None) -> GateResult:
    return GateResult(name, FAIL, detail, value, threshold)


def unchecked(name: str, detail: str) -> GateResult:
    return GateResult(name, NOT_CHECKED, detail)


def run_gate(name: str, fn: Callable[[], GateResult]) -> GateResult:
    """Run one gate; an exception is a FAIL with the error, never a silent skip."""
    try:
        return fn()
    except Exception as exc:  # noqa: BLE001 - a crashing gate must surface as FAIL
        LOG.error("gate %s crashed: %s", name, exc, exc_info=True)
        return failed(name, f"gate crashed: {type(exc).__name__}: {exc}")


@dataclass
class Report:
    method: str
    checkpoint: str
    gates: list[GateResult] = field(default_factory=list)

    def add(self, result: GateResult) -> GateResult:
        self.gates.append(result)
        return result

    @property
    def verdict(self) -> str:
        statuses = {g.status for g in self.gates}
        if not self.gates or FAIL in statuses:
            return FAIL
        return NOT_CHECKED if NOT_CHECKED in statuses else PASS

    def exit_code(self, allow_unchecked: bool = False) -> int:
        if self.verdict == PASS:
            return 0
        if self.verdict == NOT_CHECKED:
            return 0 if allow_unchecked else 2
        return 1

    def table(self) -> str:
        rows = [f"{g.status:<12} {g.name:<24} {g.detail}" for g in self.gates]
        return "\n".join(rows + [f"VERDICT: {self.verdict}"])

    def write(self, directory: str | Path) -> Path:
        path = Path(directory) / REPORT_NAME
        payload = {"method": self.method, "checkpoint": self.checkpoint, "verdict": self.verdict,
                   "gates": [asdict(g) for g in self.gates]}
        path.write_text(json.dumps(payload, indent=2, default=str))
        LOG.info("verify report written to %s", path)
        return path
