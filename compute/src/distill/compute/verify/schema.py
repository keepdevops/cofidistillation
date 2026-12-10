"""Pydantic schema for eval rows and a single place that extracts a prompt from any train row."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ValidationError, model_validator

LOG = logging.getLogger(__name__)

_PROMPT_KEYS = ("instruction", "prompt", "question", "query", "input", "text")
_RESPONSE_KEYS = ("response", "output", "answer", "completion")


class EvalRow(BaseModel):
    prompt: str
    expected: str
    id: str | None = None
    match: Literal["label", "json_value", "exact"] = "exact"
    choices: list[str] | None = None

    @model_validator(mode="after")
    def _label_needs_choices(self) -> "EvalRow":
        if self.match == "label" and not self.choices:
            raise ValueError("match='label' requires a non-empty 'choices' list")
        return self


def read_jsonl(path: str | Path) -> list[dict]:
    """Read a JSONL file; a bad line is an error with its line number, not a skipped row."""
    rows: list[dict] = []
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                LOG.error("%s line %d is not JSON: %s", path, n, exc)
                raise ValueError(f"{path} line {n} is not valid JSON") from exc
    return rows


def load_eval_rows(path: str | Path) -> list[EvalRow]:
    rows = []
    for n, raw in enumerate(read_jsonl(path), 1):
        try:
            rows.append(EvalRow(**raw))
        except (ValidationError, TypeError) as exc:
            LOG.error("%s row %d fails the eval schema: %s", path, n, exc)
            raise ValueError(f"{path} row {n} fails the eval schema: {exc}") from exc
    return rows


def _user_turns(messages: list) -> str:
    return "\n".join(str(m.get("content", "")) for m in messages
                     if isinstance(m, dict) and m.get("role") == "user")


def extract_prompt(row: dict) -> str | None:
    """The user-side text of a train or eval row, or None when no known field holds it."""
    if isinstance(row.get("messages"), list):
        text = _user_turns(row["messages"])
    else:
        text = next((str(row[k]) for k in _PROMPT_KEYS if isinstance(row.get(k), str)), "")
    return text if text.strip() else None


def extract_response(row: dict) -> str | None:
    if isinstance(row.get("messages"), list):
        turns = [str(m.get("content", "")) for m in row["messages"]
                 if isinstance(m, dict) and m.get("role") == "assistant"]
        return turns[-1] if turns else None
    return next((str(row[k]) for k in _RESPONSE_KEYS if isinstance(row.get(k), str)), None)


def normalize_prompt(text: str) -> str:
    return " ".join(text.lower().split())
