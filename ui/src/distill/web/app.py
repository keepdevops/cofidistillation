"""FastAPI app: GET / is the page; /thermal, /job and /experiments are htmx fragments; /run and /cancel are the actions."""
from __future__ import annotations

import argparse
import logging
import threading
import time
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from distill.data.experiments.experiment_log import ExperimentLog
from distill.infra.config import cfg
from distill.infra.logging_setup import setup_logging
from distill.web import views
from distill.web.jobs import JobManager, parse_form

logger = logging.getLogger(__name__)

THERMAL_TTL_S = 10.0  # mactop takes ~3 s a call: never run it more than once per TTL, however many pages poll
DEFAULT_PORT = 7870


class _ThermalCache:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._at = 0.0
        self._snap: dict = {"available": False, "error": "not read yet"}

    def get(self) -> dict:
        from distill.compute.monitoring.thermal_structured import read_thermals
        with self._lock:  # one reader at a time; later callers get the fresh result
            if time.monotonic() - self._at > THERMAL_TTL_S:
                self._snap = read_thermals().to_dict()
                self._at = time.monotonic()
            return self._snap


def create_app(jobs: JobManager | None = None, thermal_reader=None) -> FastAPI:
    app = FastAPI(title="Distill", docs_url=None, redoc_url=None)
    jobs = jobs or JobManager()
    thermal_reader = thermal_reader or _ThermalCache().get
    app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return views.page()

    @app.get("/thermal", response_class=HTMLResponse)
    def thermal() -> str:
        return views.thermal(thermal_reader())

    @app.get("/job", response_class=HTMLResponse)
    def job() -> str:
        return views.job(jobs.snapshot())

    @app.get("/experiments", response_class=HTMLResponse)
    def experiments() -> str:
        try:
            return views.experiments(ExperimentLog().recent(15))
        except (OSError, ValueError) as exc:
            logger.error("experiment log unreadable: %s", exc)
            return views.message(f"could not read the experiment log: {exc}")

    @app.post("/run", response_class=HTMLResponse)
    async def run(request: Request) -> str:
        form, reason = parse_form(dict(await request.form()))
        if form is None:
            return views.message(f"Not started: {reason}")
        reason = jobs.start(form)
        return views.message(f"Not started: {reason}") if reason else views.message("Started.", ok=True)

    @app.post("/cancel", response_class=HTMLResponse)
    def cancel() -> str:
        reason = jobs.cancel()
        return views.message(reason) if reason else views.message("Stop signal sent.", ok=True)

    return app


def main() -> None:
    import uvicorn
    ap = argparse.ArgumentParser(description="Distill web UI")
    ap.add_argument("--host", default=cfg.services.ui_host)
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = ap.parse_args()
    setup_logging()
    uvicorn.run(create_app(), host=args.host, port=args.port, log_level="info")
