# Distill Shutdown Script — Design

Date: 2026-08-10
Status: Approved, ready for implementation plan

## Problem

`scripts/start.sh` tells the user to stop services with `./scripts/stop.sh`, but that
file does not exist. The only working stop path is `scripts/services.sh stop`, which
has three weaknesses:

1. It sends `SIGTERM` (or `SIGKILL` with `--force`) and returns immediately. It never
   waits for a process to exit, so a training run can be killed mid-write, and the
   caller gets no signal about what actually stopped.
2. Its `pkill -f` patterns can match the stop command's own process, because the
   script itself lives under a path containing `distill`.
3. It leaves `caffeinate` holds behind, so the machine can stay awake after shutdown.

## Goals

- A single `scripts/stop.sh` that reliably stops everything distill owns.
- Graceful by default: give processes a chance to finish the current write.
- Honest reporting: say what stopped, what needed force, and what survived.
- One source of truth — `services.sh stop` delegates rather than duplicating.

## Non-goals

- Stopping `llama-server`. The eight `llama-server` instances on this machine
  (ports 8080–8090) are owned by the Matrix Swarm, not distill. The shutdown script
  never matches them, under any flag.
- Stopping unrelated `caffeinate` processes (see Safety below).
- Uninstalling anything. `scripts/uninstall.sh` already covers that.

## Scope of the teardown

Processes are stopped in four groups, in this order. Training first, so the watchdog
does not observe a dying run and attempt a restart.

| Group | Match patterns |
|---|---|
| 1. Training | `distill_minillm`, `distill_forward`, `distill_mlx`, `run_distillation_agent` |
| 2. Daemons | `training_watchdog`, `monitor_cpu_gpu_temp`, `distill.compute.monitoring`, `chaos_monkey` |
| 3. Web UIs | `distill.ui.dashboard`, `dashboard.py`, `distill.eval_gradio`, `distill.ui.launch` |
| 4. Native | `cpp/build/watchdog`, `cpp/build/distill` |

After the four groups:

- **PID file.** Read `$ROOT_DIR/.distill.pids` (format: `<pid> <name>` per line). Signal
  each live PID using the same sequence, then remove the file.
- **caffeinate.** See Safety.
- **tmux sessions.** `kill-session` for `$PFX`, `$PFX-phase2`, `$PFX-export`,
  `$PFX-download`, `$PFX-thermal`, `$PFX-prod`, where `PFX` is
  `${DISTILL_TMUX_SESSION:-distill}`. Done last, after the processes inside them are
  already down.

## Signal sequence

Per group:

1. Resolve PIDs with `pgrep -f <pattern>`, then apply the self-exclusion filter.
2. Send `SIGTERM` to every surviving PID.
3. Poll `kill -0 <pid>` every 0.5s, up to `--timeout` seconds (default 15).
4. Send `SIGKILL` to anything still alive and mark it `[forced]`.

`--force` skips steps 2–3 and sends `SIGKILL` immediately.

## Safety

Two hazards are specific to this repo and must be handled explicitly.

**Self-kill.** `stop.sh` resolves to a path containing `distill`, so a bare
`pkill -f "distill"` matches the script itself, its `pgrep` children, and any parent
shell. Before signalling, the PID list is filtered to exclude `$$`, `$PPID`, and every
member of the script's own process group. This filter is applied to every group and to
the PID file, not just to the patterns that look risky.

**caffeinate.** Unrelated `caffeinate -i -t 300` processes run on this machine and are
not distill's. Only two forms are stopped:

- any `caffeinate` whose full argv contains the distill root path (covers the
  `caffeinate -dims pixi run python …` invocations in `start.sh`, `services.sh`, and
  `gradio.sh`); and
- the exact form `run.sh` backgrounds: `caffeinate -i sleep 360000`.

Every other `caffeinate` is left running and is not reported.

## Interface

```
./scripts/stop.sh                # graceful, 15s timeout
./scripts/stop.sh --force        # straight to SIGKILL
./scripts/stop.sh --timeout=30   # tune the grace period
./scripts/stop.sh --dry-run      # list matches, signal nothing
./scripts/stop.sh --help
```

`--dry-run` and `--force` together behave as `--dry-run` (nothing is signalled).
An unrecognised flag is an error: print usage to stderr and exit 2.

## Output and exit codes

One line per process, plus a summary:

```
==> Stopping distill services...
    [stopped] training_watchdog (pid 4211)
    [forced]  distill.ui.launch (pid 22288)
    [tmux]    killed session: distill
==> 2 stopped, 1 forced, 0 still running.
```

When nothing matches, print `Nothing running.` rather than exiting silently.

| Code | Meaning |
|---|---|
| 0 | Everything distill-owned is down (including the no-op case) |
| 1 | At least one process survived `SIGKILL` |
| 2 | Bad usage |

Per the project's no-silent-failures rule, every kill path reports its outcome. There
are no bare `2>/dev/null || true` suppressions that hide a failed signal — a failure to
signal a live PID is printed.

## Changes to `services.sh`

`cmd_stop` is replaced with a delegation:

```bash
cmd_stop() { shift; exec "$SCRIPT_DIR/stop.sh" "$@"; }
```

This removes roughly 45 lines and guarantees `services.sh stop` and `./scripts/stop.sh`
cannot drift. `services.sh stop --force` continues to work unchanged.

`start.sh` and `services.sh`'s `cmd_start` keep their existing inline pre-launch
cleanup; it runs before a start and is deliberately not the same operation.

## File size

`stop.sh` is estimated at ~200 LOC, within the 250–300 LOC guideline. `services.sh`
drops from 183 to roughly 140 LOC.

## Testing

Manual verification, in this order:

1. `./scripts/stop.sh --dry-run` against the current live process set. Confirm it lists
   the `distill` tmux session and `distill.ui.launch`, and lists **no** `llama-server`
   and **no** unrelated `caffeinate`.
2. `./scripts/start.sh`, then `./scripts/stop.sh`. Confirm the tmux session is gone and
   the summary counts match.
3. Run `stop.sh` twice in a row. The second run prints `Nothing running.` and exits 0.
4. `./scripts/services.sh stop --dry-run` produces identical output to step 1,
   confirming delegation.
5. Confirm the `llama-server` processes on ports 8080–8090 are still alive after every
   step above.
