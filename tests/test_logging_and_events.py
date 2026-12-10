"""One log format, one set of filter reasons, one set of webhook events."""
from __future__ import annotations

import ast
import logging

from distill.data import filter_rules as fr
from distill.infra import logging_setup
from distill.infra.paths import project_dir
from distill.notifications import webhook, webhook_config


def test_log_format_literal_lives_only_in_logging_setup():
    offenders = []
    for tree in ("data", "compute", "ui"):
        for path in (project_dir() / tree / "src").rglob("*.py"):
            if path.name == "logging_setup.py":
                continue
            for n in ast.walk(ast.parse(path.read_text(), filename=str(path))):
                if isinstance(n, ast.Constant) and n.value == logging_setup.LOG_FORMAT:
                    offenders.append(f"{path.relative_to(project_dir())}:{n.lineno}")
    assert not offenders, "call setup_logging():\n  " + "\n  ".join(offenders)


def test_setup_logging_passes_format_level_and_datefmt(monkeypatch):
    seen = {}
    monkeypatch.setattr(logging, "basicConfig", lambda **kw: seen.update(kw))
    logging_setup.setup_logging()
    assert seen == {"level": logging.INFO, "format": logging_setup.LOG_FORMAT, "datefmt": None}
    logging_setup.setup_logging(logging.DEBUG, datefmt=logging_setup.LOG_DATE_FORMAT)
    assert seen["level"] == logging.DEBUG and seen["datefmt"] == "%Y-%m-%d %H:%M:%S"


def test_worker_only_returns_listed_filter_reasons():
    rows = [
        {"instruction": "", "response": "x"},
        {"instruction": "a b", "response": " ".join(["w"] * 50)},
        {"instruction": " ".join(["q"] * 10), "response": "short"},
        {"instruction": " ".join(["q"] * 10), "response": "I'm sorry, but I can't help with that. " + " ".join(["w"] * 50)},
        {"instruction": " ".join(["q"] * 10), "response": "aaa " * 60},
    ]
    seen = {fr._filter_one((r, 5, 200, 30, 600, 0.4))[0] for r in rows}
    assert seen - {None} <= set(fr.FILTER_REASONS)
    assert len(seen - {None}) >= 3


def test_every_filter_reason_has_a_label_and_a_constant():
    consts = {v for k, v in vars(fr).items() if k.startswith("REASON_")}
    assert consts == set(fr.FILTER_REASONS) and all(fr.FILTER_REASONS.values())


def test_every_webhook_event_has_an_icon_and_is_allowed():
    assert set(webhook.EVENT_ICONS) == webhook_config.ALL_EVENTS
