"""One distillation run at a time: validated form -> agent command -> subprocess with a log tail and a loss series."""
from __future__ import annotations

import logging
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
from collections import deque
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, ValidationError, field_validator

from distill.compute.backend_choices import TRAIN_BACKENDS
from distill.compute.orchestration.subprocess_runner import parse_log_line
from distill.config.presets import KNOWN_DATASETS, KNOWN_STUDENTS, KNOWN_TEACHERS
from distill.infra.config import cfg
from distill.infra.paths import project_dir

logger = logging.getLogger(__name__)

_DATASET_RE = re.compile(r"^[\w.\-/]+$")
LOG_LINES = 400


def model_choices(known: list[str], default: str) -> list[str]:
    """The offered models: the configured default first, then the known list."""
    return [default, *(m for m in known if m != default)]


def output_roots() -> list[Path]:
    """Where a run may write: the project folder and the system temp folder."""
    return [project_dir().resolve(), Path(tempfile.gettempdir()).resolve()]


def resolve_output_dir(v: str) -> Path:
    """Resolve v (relative paths are under the project) and refuse anything outside the allowed roots, `..` and symlinks included."""
    p = Path(v)
    resolved = (p if p.is_absolute() else project_dir() / p).resolve()
    if not any(resolved == r or r in resolved.parents for r in output_roots()):
        raise ValueError("output folder must be inside the project or the temp folder")
    return resolved


def dataset_choices(cache_dir: Path | None = None) -> list[str]:
    """Dataset ids to suggest: the default, then those cached on disk (folders named org__name), then the known list.
    The dataset field stays free text; this only feeds its suggestion list."""
    cache = cache_dir if cache_dir is not None else project_dir() / "airgap_bundle" / "datasets_cache"
    local: list[str] = []
    try:
        names = sorted(p.name for p in cache.iterdir() if p.is_dir()) if cache.is_dir() else []
    except OSError as exc:
        logger.warning("could not list %s: %s", cache, exc)
        names = []
    for name in names:
        if "__" in name and "___" not in name:      # org___name is the lower-cased HF cache copy of org__name
            local.append(name.replace("__", "/"))
    out: list[str] = []
    for ds in [cfg.models.default_dataset, *local, *KNOWN_DATASETS]:
        if ds not in out:
            out.append(ds)
    return out


class RunForm(BaseModel):
    """What the user may set. Everything else is the agent's own default. The model pair reaches the agent through
    DISTILL_OPEN_TEACHER / DISTILL_OPEN_STUDENT, which `--open` reads, so the whole pipeline (eval, export) follows it."""
    teacher: str = cfg.models.open_teacher
    student: str = cfg.models.open_student
    backend: Literal[tuple(TRAIN_BACKENDS)] = "mlx"  # type: ignore[valid-type]
    dataset: str = Field(default=cfg.models.default_dataset, min_length=1, max_length=200)
    max_samples: int = Field(default=cfg.training.max_samples, ge=1, le=1_000_000)
    epochs: int = Field(default=cfg.training.epochs, ge=1, le=100)
    learning_rate: float = Field(default=cfg.training.learning_rate, gt=0, le=1.0)
    lora_r: int = Field(default=cfg.training.lora_r, ge=1, le=256)
    export: Literal["none", "gguf", "coreml", "mlx", "all"] = "none"
    output_dir: str = Field(default="", max_length=300)
    offline: bool = False

    @field_validator("teacher")
    @classmethod
    def _known_teacher(cls, v: str) -> str:
        if v not in model_choices(KNOWN_TEACHERS, cfg.models.open_teacher):
            raise ValueError(f"unknown teacher {v!r}")
        return v

    @field_validator("student")
    @classmethod
    def _known_student(cls, v: str) -> str:
        if v not in model_choices(KNOWN_STUDENTS, cfg.models.open_student):
            raise ValueError(f"unknown student {v!r}")
        return v

    @field_validator("dataset")
    @classmethod
    def _dataset_chars(cls, v: str) -> str:
        if not _DATASET_RE.match(v):
            raise ValueError("dataset may only contain letters, digits, . _ - /")
        return v

    @field_validator("output_dir")
    @classmethod
    def _out_chars(cls, v: str) -> str:
        if not v:
            return v
        if not _DATASET_RE.match(v) or v.startswith("-"):
            raise ValueError("output folder may only contain letters, digits, . _ - /")
        return str(resolve_output_dir(v))


def parse_form(raw: dict) -> tuple[RunForm | None, str]:
    """(form, "") when valid, else (None, one-line reason). The checkbox arrives as "on" or is absent."""
    data = {k: v for k, v in raw.items() if v not in ("", None)}
    data["offline"] = data.get("offline") in ("on", "true", True)
    try:
        return RunForm(**data), ""
    except ValidationError as exc:
        reason = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
        logger.warning("run form rejected: %s", reason)
        return None, reason


def build_env(f: RunForm) -> dict[str, str]:
    return {**os.environ, "KMP_DUPLICATE_LIB_OK": "TRUE", "PYTHONUNBUFFERED": "1",
            "DISTILL_OPEN_TEACHER": f.teacher, "DISTILL_OPEN_STUDENT": f.student}


def build_command(f: RunForm) -> list[str]:
    cmd = [sys.executable, "-m", "distill.run_distillation_agent", "--open", "--backend", f.backend,
           "--dataset", f.dataset, "--max_samples", str(f.max_samples), "--epochs", str(f.epochs),
           "--learning_rate", str(f.learning_rate), "--lora_r", str(f.lora_r), "--export", f.export]
    if f.output_dir:
        cmd += ["--output_dir", f.output_dir]
    return cmd + ["--offline"] if f.offline else cmd


class JobManager:
    """Holds the one running (or last) job. All state is behind one lock."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._log: deque[str] = deque(maxlen=LOG_LINES)
        self._series: list[tuple[int, float]] = []
        self._cmd: list[str] = []
        self._exit: int | None = None

    def running(self) -> bool:
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    def start(self, f: RunForm) -> str:
        """Start a run; return "" or the reason it could not start."""
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return "a run is already in progress"
            cmd = build_command(f)
            env = build_env(f)
            try:
                proc = subprocess.Popen(cmd, cwd=project_dir(), env=env, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, text=True, start_new_session=True)
            except OSError as exc:
                logger.error("could not start run: %s", exc)
                return f"could not start: {exc}"
            self._proc, self._cmd, self._exit = proc, cmd, None
            self._log.clear()
            self._series.clear()
        threading.Thread(target=self._pump, args=(proc,), daemon=True, name="run-log").start()
        logger.info("run started pid=%s: %s", proc.pid, " ".join(cmd))
        return ""

    def _pump(self, proc: subprocess.Popen) -> None:
        try:
            for line in proc.stdout:  # type: ignore[union-attr]
                line = line.rstrip("\n")
                m = parse_log_line(line)
                with self._lock:
                    self._log.append(line)
                    if m and "step" in m and "loss" in m:
                        self._series.append((m["step"], m["loss"]))
        except (OSError, ValueError) as exc:
            logger.error("log reader stopped: %s", exc)
        code = proc.wait()
        with self._lock:
            self._exit = code
            self._log.append(f"[run finished, exit code {code}]")
        logger.info("run pid=%s finished with exit code %s", proc.pid, code)

    def cancel(self) -> str:
        with self._lock:
            proc = self._proc
        if proc is None or proc.poll() is not None:
            return "nothing is running"
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError as exc:
            logger.warning("cancel: pid %s already gone: %s", proc.pid, exc)
            return "run had already ended"
        except OSError as exc:
            logger.error("cancel failed: %s", exc)
            return f"cancel failed: {exc}"
        logger.info("run pid=%s sent SIGTERM", proc.pid)
        return ""

    def snapshot(self) -> dict:
        with self._lock:
            alive = self._proc is not None and self._proc.poll() is None
            return {"running": alive, "exit": self._exit, "log": list(self._log),
                    "series": list(self._series), "cmd": list(self._cmd), "started": self._proc is not None}
