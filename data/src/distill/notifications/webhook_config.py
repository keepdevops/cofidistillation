"""Webhook URL configuration — environment-variable backed, never hardcoded.

Environment variables:
  DISTILL_WEBHOOK_SLACK    — Slack incoming webhook URL
  DISTILL_WEBHOOK_DISCORD  — Discord webhook URL
  DISTILL_WEBHOOK_EVENTS   — Comma-separated events to fire on (default: all)

All events: run_complete, run_failed, thermal_alert, checkpoint_saved
"""
from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

EVENT_RUN_COMPLETE = "run_complete"
EVENT_RUN_FAILED = "run_failed"
EVENT_THERMAL_ALERT = "thermal_alert"
EVENT_CHECKPOINT_SAVED = "checkpoint_saved"
ALL_EVENTS = {EVENT_RUN_COMPLETE, EVENT_RUN_FAILED, EVENT_THERMAL_ALERT, EVENT_CHECKPOINT_SAVED}

ENV_SLACK = "DISTILL_WEBHOOK_SLACK"
ENV_DISCORD = "DISTILL_WEBHOOK_DISCORD"
ENV_EVENTS = "DISTILL_WEBHOOK_EVENTS"

_runtime_hooks: list[dict] = []


def get_urls(event: str) -> list[dict]:
    """Return list of {platform, url} dicts for the given event."""
    allowed = _get_allowed_events()
    if event not in allowed:
        return []

    hooks: list[dict] = []

    slack_url = os.environ.get(ENV_SLACK, "").strip()
    if slack_url:
        hooks.append({"platform": "slack", "url": slack_url})

    discord_url = os.environ.get(ENV_DISCORD, "").strip()
    if discord_url:
        hooks.append({"platform": "discord", "url": discord_url})

    hooks.extend(h for h in _runtime_hooks if h.get("url"))

    return hooks


def register(platform: str, url: str, events: list[str] | None = None) -> None:
    """Register a webhook URL at runtime (e.g., from the Settings UI)."""
    if not url.startswith("https://"):
        logger.warning("Webhook URL should start with https://")
    entry = {"platform": platform, "url": url, "events": events or list(ALL_EVENTS)}
    _runtime_hooks.append(entry)
    logger.info("Registered %s webhook (events=%s)", platform, entry["events"])


def unregister_all() -> None:
    _runtime_hooks.clear()


def is_configured() -> bool:
    """Return True if at least one webhook is configured."""
    return bool(
        os.environ.get(ENV_SLACK)
        or os.environ.get(ENV_DISCORD)
        or _runtime_hooks
    )


def status_markdown() -> str:
    """Return a markdown summary of configured webhooks for display in the UI."""
    lines = ["| Platform | Source | Events |", "|---|---|---|"]
    slack = os.environ.get(ENV_SLACK, "")
    discord = os.environ.get(ENV_DISCORD, "")
    if slack:
        lines.append(f"| Slack | env: {ENV_SLACK} | all |")
    if discord:
        lines.append(f"| Discord | env: {ENV_DISCORD} | all |")
    for h in _runtime_hooks:
        lines.append(f"| {h['platform']} | runtime | {', '.join(h.get('events', ['all']))} |")
    if len(lines) == 2:
        return f"*No webhooks configured. Set {ENV_SLACK} or {ENV_DISCORD}.*"
    return "\n".join(lines)


def _get_allowed_events() -> set[str]:
    raw = os.environ.get(ENV_EVENTS, "").strip()
    if not raw:
        return ALL_EVENTS
    return {e.strip() for e in raw.split(",") if e.strip()} & ALL_EVENTS
