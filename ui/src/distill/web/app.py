"""FastAPI app: GET / is the page; /thermal, /job and /experiments are htmx fragments; /run and /cancel are the actions."""
from __future__ import annotations

import argparse
import ipaddress
import logging
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, PlainTextResponse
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


def _host_of(netloc: str) -> str:
    """Hostname without the port: "localhost:7870" -> "localhost", "[::1]:7870" -> "::1"."""
    try:
        return urlsplit("//" + netloc).hostname or ""
    except ValueError as exc:
        logger.warning("unparseable Host header %r: %s", netloc, exc)
        return ""


def is_loopback(host: str) -> bool:
    """True for localhost and any loopback address (127.0.0.0/8, ::1)."""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError as exc:
        logger.warning("%r is neither localhost nor an IP address: %s", host, exc)
        return False


def create_app(jobs: JobManager | None = None, thermal_reader=None, loopback_only: bool = True) -> FastAPI:
    """loopback_only: accept only loopback Host headers (blocks DNS rebinding); False for a non-loopback bind.
    Whatever the host, a request carrying an Origin must be same-origin (blocks cross-site form posts)."""
    app = FastAPI(title="Distill", docs_url=None, redoc_url=None)

    @app.middleware("http")
    async def guard(request: Request, call_next):
        host = request.headers.get("host", "")
        if loopback_only and not is_loopback(_host_of(host)):
            logger.warning("rejected request with Host %r", host)
            return PlainTextResponse("forbidden host", status_code=403)
        origin = request.headers.get("origin")
        if origin is not None and urlsplit(origin).netloc != host:
            logger.warning("rejected cross-origin %s %s from %r", request.method, request.url.path, origin)
            return PlainTextResponse("cross-origin request refused", status_code=403)
        return await call_next(request)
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
    uvicorn.run(create_app(loopback_only=is_loopback(args.host)), host=args.host, port=args.port, log_level="info")
