"""The --port / --host arguments every Gradio entry point shares."""
from __future__ import annotations

import argparse

from distill.infra.config import cfg


def add_server_args(p: argparse.ArgumentParser, *, host: bool = True, port_help: str | None = None) -> None:
    """--port, plus --host unless ``host`` is False; both default from ``cfg.services``."""
    p.add_argument("--port", type=int, default=cfg.services.gradio_port, help=port_help)
    if host:
        p.add_argument("--host", type=str, default=cfg.services.ui_host)
