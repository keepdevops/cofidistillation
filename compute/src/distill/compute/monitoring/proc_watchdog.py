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
import threading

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


def matches(pattern: str, cmd: str) -> bool:
    """True if ``cmd`` runs ``pattern`` as its executable (basename) or as ``python -m <pattern>[.sub]``.

    Anchored on purpose: ``tail -f llama-server.log``, an editor, or a shell/tmux/pixi wrapper that merely
    mentions the pattern must not be stopped.
    """
    argv = cmd.split()
    if not argv:
        return False
    exe = os.path.basename(argv[0])
    if exe == pattern:
        return True
    if exe.startswith("python") and "-m" in argv[1:]:
        i = argv.index("-m", 1)
        mod = argv[i + 1] if i + 1 < len(argv) else ""
        return mod == pattern or mod.startswith(pattern + ".")
    return False


def find_targets(patterns: tuple[str, ...], procs: dict[int, str], exclude: set[int]) -> dict[int, str]:
    """Processes that run a pattern (see ``matches``), minus this watchdog and anything in ``exclude``."""
    return {
        pid: cmd for pid, cmd in procs.items()
        if pid not in exclude and "proc_watchdog" not in cmd and any(matches(p, cmd) for p in patterns)
    }


class ProcWatchdog:
    def __init__(self, patterns, pause_at: float, resume_at: float, metric: str = "gpu_temp",
                 dry_run: bool = False, reader=None, lister=list_processes, sender=os.kill,
                 max_read_failures: int = 5):
        if resume_at >= pause_at:
            raise ValueError(f"resume_at ({resume_at}) must be below pause_at ({pause_at})")
        self.patterns = tuple(patterns)
        self.pause_at, self.resume_at, self.metric = pause_at, resume_at, metric
        self.dry_run = dry_run
        self.reader = reader or (lambda: read_soc_metrics()[metric])
        self.lister, self.sender = lister, sender
        self.stopped: dict[int, str] = {}  # pid -> command we stopped (guards against pid reuse)
        self.exclude = {os.getpid(), os.getppid()}
        self.max_read_failures, self.read_failures = max_read_failures, 0
        self._stop = threading.Event()

    def _signal(self, pid: int, sig: signal.Signals) -> str:
        """Send ``sig``; return "ok", "gone" (no such process) or "failed" (e.g. permission denied)."""
        if self.dry_run:
            logger.warning("dry-run: would send %s to pid %d", sig.name, pid)
            return "ok"
        try:
            self.sender(pid, sig)
            return "ok"
        except ProcessLookupError as exc:
            logger.warning("pid %d already gone: %s", pid, exc)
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
            self.read_failures += 1
            logger.error("temperature read failed (%d in a row): %s: %s", self.read_failures, type(exc).__name__, exc)
            if self.stopped and self.read_failures >= self.max_read_failures:
                logger.error("no temperature for %d reads while jobs are stopped: resuming them (fail-safe)",
                             self.read_failures)
                self.resume()
            return
        self.read_failures = 0
        if temp >= self.pause_at:
            self.pause(temp)  # also catches jobs started while we are already paused
        elif self.stopped and temp < self.resume_at:
            self.resume(temp)
        else:
            logger.info("%s=%.1f (stopped: %d)", self.metric, temp, len(self.stopped))

    def run(self, interval: float) -> None:
        logger.info("watching %s: pause >= %.1f, resume < %.1f, every %gs%s", self.patterns,
                    self.pause_at, self.resume_at, interval, " (dry-run)" if self.dry_run else "")
        signal.signal(signal.SIGTERM, lambda *_: self._stop.set())
        try:
            while not self._stop.is_set():
                self.tick()
                self._stop.wait(interval)  # wakes immediately on SIGTERM
        except KeyboardInterrupt:
            logger.warning("interrupted")
        finally:
            logger.info("shutting down")
            # a second signal must not interrupt the cleanup and leave jobs frozen
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            self.resume()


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
