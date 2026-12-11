---
name: run-proc-watchdog
description: Start, dry-run, test, and stop the process-level thermal watchdog (proc_watchdog) that SIGSTOPs llama-server and distill training/verify jobs above a GPU temperature and SIGCONTs them once cool. Use to run, monitor, or check the watchdog.
---

Paths are relative to the repo root. This is `compute/src/distill/compute/monitoring/proc_watchdog.py`, not `training_watchdog` (loss plateau/divergence, writes `pause.flag`) and not `thermal_agent`. It is read-only on hardware (mactop only) and never touches the fans.

## Dry run (safe, verified)

    KMP_DUPLICATE_LIB_OK=TRUE .pixi/envs/default/bin/python -m distill.compute.monitoring.proc_watchdog --dry-run --interval 4

Logs `watching (...) pause >= 90.0, resume < 80.0` then one `gpu_temp=34.8 (stopped: 0)` line per interval. A real pause would log `dry-run: would send SIGSTOP to pid N` and stop nothing. Ctrl-C or SIGTERM exits cleanly (`shutting down`).

## Real run

Same command without `--dry-run`. Defaults: `--pause-at 90`, `--resume-at 80` (deg C, must satisfy resume < pause or it raises), `--metric gpu` (also `cpu`, `soc`), `--interval 5`. Idle GPU is about 35 C and the highest seen under load is about 57 C, so 90 never fires in normal use. To exercise it, lower `--pause-at` to just above idle, never leave it that low.

What it stops: processes whose **executable basename** equals a pattern, or that run `python -m <pattern>[.sub]`. Defaults: `llama-server`, `distill.compute.verify`, `distill.compute.training`. Add more with `--pattern X` (repeat; this replaces the defaults, so list all you want). It never matches `tail -f llama-server.log`, editors, tmux/bash/pixi wrappers, or itself and its parent.

Watch for these log lines: `THERMAL PAUSE` (stopped a pid) and `THERMAL RESUME` (continued it). `no process matches` at `>=` pause means nothing was running to stop.

## Safety behaviour (unit-tested, not exercised live)

- On exit (Ctrl-C, SIGTERM) it SIGCONTs everything it stopped. A second signal during cleanup is ignored so cleanup finishes.
- If `ps` fails it logs and retries next tick; when resuming it sends SIGCONT anyway without the pid-reuse check.
- A pid whose SIGCONT failed stays tracked and is retried every tick.
- After 5 failed temperature reads in a row with jobs stopped, it resumes them (fail-safe).
- If a job is ever left frozen: `kill -CONT <pid>`; find stopped ones with `ps -axo pid,stat,command | awk '$2 ~ /^T/'`.

## Checks

    .pixi/envs/default/bin/python -m pytest tests/test_proc_watchdog.py -q      # 9 tests
    .claude/skills/lean-check/check.sh                                          # includes the Lean models of its pause/resume logic

## Not yet verified

A live pause/resume of a real process (SIGSTOP then SIGCONT observed with `ps`) and running it under tmux next to `temp_logger` have not been done; only the dry run, the unit tests and SIGTERM shutdown have. Verify before relying on it for a long run.
