"""CLI entry for the distillation launcher UI."""
from __future__ import annotations

from distill.infra.paths import project_dir
from distill.ui.ports import free_port
import argparse
import logging
import subprocess
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

try:
    import gradio as gr  # noqa: F401
except ModuleNotFoundError:
    _repo = project_dir()
    pixi = _repo / ".pixi" / "envs" / "default" / "bin" / "python"
    if pixi.exists():
        print(f"Re-launching with pixi python: {pixi}")
        raise SystemExit(subprocess.call([str(pixi)] + sys.argv))
    else:
        sys.exit("gradio not found. Run: pixi run python -m distill.ui.launch")

import gradio as gr

from .ui import build_ui
from distill.infra.config import cfg

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=cfg.services.gradio_port)
    p.add_argument("--host", type=str, default=cfg.services.ui_host)
    args = p.parse_args()
    free_port(args.port)
    demo = build_ui()
    demo.launch(server_name=args.host, server_port=args.port, share=False,
                theme=gr.themes.Monochrome())


if __name__ == "__main__":
    main()
