"""Unified entry point for the Wow Sausage Maker control center.

Usage:
    python -m distill.ui.entry              # default port 7860
    python -m distill.ui.entry --port 7861
    python -m distill.ui.entry --host 0.0.0.0
"""
from __future__ import annotations

from distill.infra.paths import project_dir
from distill.ui.ports import free_port
import argparse
import logging
import subprocess
import sys
from pathlib import Path

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def _ensure_gradio() -> None:
    """Auto-relaunch via pixi python if gradio is missing."""
    try:
        import gradio  # noqa: F401
    except ModuleNotFoundError:
        repo = project_dir()
        pixi_py = repo / ".pixi" / "envs" / "default" / "bin" / "python"
        if pixi_py.exists():
            logger.info("Re-launching with pixi python: %s", pixi_py)
            raise SystemExit(subprocess.call([str(pixi_py)] + sys.argv))
        sys.exit("gradio not found — run: pip install gradio  or  pixi install")


def main() -> None:
    _ensure_gradio()

    from distill.ui.app import build_app  # noqa: PLC0415
    from distill.infra.config import cfg  # noqa: PLC0415

    parser = argparse.ArgumentParser(description="Wow Sausage Maker — LLM Distillation UI")
    parser.add_argument("--port", type=int, default=cfg.services.gradio_port,
                        help="Port to serve the UI on (default from config)")
    parser.add_argument("--host", type=str, default=cfg.services.ui_host)
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share link")
    args = parser.parse_args()

    free_port(args.port)
    logger.info("Starting Wow Sausage Maker on http://%s:%d", args.host, args.port)

    demo = build_app()
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        show_error=True,
    )


if __name__ == "__main__":
    main()
