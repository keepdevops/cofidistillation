"""Process-level thermal watchdog: SIGSTOP heavy jobs above a temperature, SIGCONT them once cool.

ThermalAgent only writes pause.flag, which just the training loop honours. Jobs such as
``distill.compute.verify`` and ``llama-server`` never look at it, so this stops them directly.
Read-only on hardware (mactop only); it never touches the fans.

    python -m distill.compute.monitoring.proc_watchdog --pause-at 90 --resume-at 80
    python -m distill.compute.monitoring.proc_watchdog --dry-run     # log what it would do
"""
from __future__ import annotations

import argparse
import logging
import os
import signal
import subprocess
import time

from .mactop import MactopError, read_soc_metrics

logger = logging.getLogger(__name__)

DEFAULT_PATTERNS = ("llama-server", "distill.compute.verify", "distill.compute.training")
METRICS = {"gpu": "gpu_temp", "cpu": "cpu_temp", "soc": "soc_temp"}


def list_processes() -> dict[int, str]:
    """Return {pid: command line} for every process (ps -axo)."""
    out = subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, text=True, check=True).stdout
    procs: dict[int, str] = {}
    for line in out.splitlines():
        pid_s, _, cmd = line.strip().partition(" ")
        if pid_s.isdigit():
            procs[int(pid_s)] = cmd.strip()
    return procs


def find_targets(patterns: tuple[str, ...], procs: dict[int, str], exclude: set[int]) -> dict[int, str]:
    """Processes whose command contains a pattern, minus this watchdog and anything in ``exclude``."""
    return {
        pid: cmd for pid, cmd in procs.items()
        if pid not in exclude and "proc_watchdog" not in cmd and any(p in cmd for p in patterns)
    }


class ProcWatchdog:
    def __init__(self, patterns, pause_at: float, resume_at: float, metric: str = "gpu_temp",
                 dry_run: bool = False, reader=None, lister=list_processes, sender=os.kill):
        if resume_at >= pause_at:
            raise ValueError(f"resume_at ({resume_at}) must be below pause_at ({pause_at})")
        self.patterns = tuple(patterns)
        self.pause_at, self.resume_at, self.metric = pause_at, resume_at, metric
        self.dry_run = dry_run
        self.reader = reader or (lambda: read_soc_metrics()[metric])
        self.lister, self.sender = lister, sender
        self.stopped: dict[int, str] = {}  # pid -> command we stopped (guards against pid reuse)
        self.exclude = {os.getpid(), os.getppid()}

    def _signal(self, pid: int, sig: signal.Signals) -> str:
        """Send ``sig``; return "ok", "gone" (no such process) or "failed" (e.g. permission denied)."""
        if self.dry_run:
            logger.warning("dry-run: would send %s to pid %d", sig.name, pid)
            return "ok"
        try:
            self.sender(pid, sig)
            return "ok"
        except ProcessLookupError:
            logger.info("pid %d already gone", pid)
            return "gone"
        except OSError as exc:
            logger.error("cannot signal pid %d (%s): %s", pid, sig.name, exc)
            return "failed"

    def _list(self) -> dict[int, str] | None:
        """Process table, or None (logged) if ``ps`` fails; callers must cope with None."""
        try:
            return self.lister()
        except (subprocess.SubprocessError, OSError) as exc:
            logger.error("process listing failed: %s: %s", type(exc).__name__, exc)
            return None

    def pause(self, temp: float) -> None:
        procs = self._list()
        if procs is None:
            return  # cannot choose targets; retried next tick. Already-stopped jobs stay tracked.
        targets = find_targets(self.patterns, procs, self.exclude | set(self.stopped))
        for pid, cmd in targets.items():
            if self._signal(pid, signal.SIGSTOP) == "ok":
                self.stopped[pid] = cmd
                logger.warning("THERMAL PAUSE %s=%.1f >= %.1f: stopped pid %d: %.80s",
                               self.metric, temp, self.pause_at, pid, cmd)
        if not targets and not self.stopped:
            logger.error("%s=%.1f >= %.1f but no process matches %s", self.metric, temp, self.pause_at, self.patterns)

    def resume(self, temp: float | None = None) -> None:
        """SIGCONT everything we stopped. A pid stays tracked until it is continued or gone, so it is retried."""
        live = self._list()
        for pid, cmd in list(self.stopped.items()):
            if live is not None and live.get(pid) != cmd:
                logger.info("pid %d gone or reused; not resuming", pid)
                del self.stopped[pid]
                continue
            if live is None:  # blind: a stray SIGCONT on a reused pid is harmless, a frozen job is not
                logger.warning("resuming pid %d without verifying its command (ps failed)", pid)
            result = self._signal(pid, signal.SIGCONT)
            if result == "ok":
                logger.warning("THERMAL RESUME (%s): continued pid %d", "exit" if temp is None else f"{temp:.1f}", pid)
            if result != "failed":
                del self.stopped[pid]
            else:
                logger.error("pid %d still stopped; will retry", pid)

    def tick(self) -> None:
        try:
            temp = float(self.reader())
        except (MactopError, KeyError, TypeError, ValueError) as exc:
            logger.error("temperature read failed: %s: %s", type(exc).__name__, exc)
            return
        if temp >= self.pause_at:
            self.pause(temp)  # also catches jobs started while we are already paused
        elif self.stopped and temp < self.resume_at:
            self.resume(temp)
        else:
            logger.info("%s=%.1f (stopped: %d)", self.metric, temp, len(self.stopped))

    def run(self, interval: float) -> None:
        logger.info("watching %s: pause >= %.1f, resume < %.1f, every %gs%s", self.patterns,
                    self.pause_at, self.resume_at, interval, " (dry-run)" if self.dry_run else "")
        signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
        try:
            while True:
                self.tick()
                time.sleep(interval)
        except KeyboardInterrupt:
            logger.info("shutting down")
        finally:
            self.resume()  # never leave jobs frozen


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pause-at", type=float, default=90.0, help="deg C that triggers SIGSTOP")
    ap.add_argument("--resume-at", type=float, default=80.0, help="deg C below which SIGCONT is sent")
    ap.add_argument("--metric", choices=sorted(METRICS), default="gpu")
    ap.add_argument("--interval", type=float, default=5.0)
    ap.add_argument("--pattern", action="append", help="command substring to stop (repeatable)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ProcWatchdog(args.pattern or DEFAULT_PATTERNS, args.pause_at, args.resume_at,
                 METRICS[args.metric], args.dry_run).run(args.interval)


if __name__ == "__main__":
    main()
