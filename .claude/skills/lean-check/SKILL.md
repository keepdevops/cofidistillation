---
name: lean-check
description: Run the whole-app baseline check for distill - Lean 4 proofs (lake build), file-size and silent-failure rules, and the full pytest suite. Use to check, lint, or verify the app is clean, or to run/build the Lean 4 proofs.
---

Paths are relative to the repo root. One command runs everything:

    .claude/skills/lean-check/check.sh            # ~40 s; add --no-tests to skip pytest

It prints four sections and ends with `RESULT: clean` (exit 0) or `RESULT: FAILED` (exit 1):

1. **Lean 4**: `lake build` in `lean/` (Lean 4.36.0 via elan). Fails on: a build error; a module not imported by `lean/Distill.lean` as real code (an `import` inside a comment does not count); `sorry`, `admit`, `axiom` or `#exit` in real code (comments are stripped first); and any constant defined in a `Distill.*` module (theorems, defs, instances, private, protected or indented ones too) that depends on something other than `propext`, `Classical.choice`, `Quot.sound` (this catches `sorryAx` however it is spelled, and `native_decide`). It cannot catch a vacuous theorem whose statement is trivially true.
2. **File size**: lists `.py` files over 300 LOC (the global 250-300 rule). Reported only, never fails the run. Currently only `data/src/distill/infra/config.py` (313).
3. **Silent failures**: `tests/test_no_silent_failures.py`. Every `except` must log at warning or above, or re-raise.
4. **Full suite**: `pytest tests` (every test under `tests/`; the count changes, read the last line).

## What the Lean part is (and is not)

Lean cannot read the Python. Each file in `lean/Distill/` is a small hand-written **model** of one piece of app logic, with theorems about it. They prove the models, not the Python, so when the Python logic changes, update its model.

| Lean module | Models | Proves |
|---|---|---|
| `Watchdog.lean` | `proc_watchdog.ProcWatchdog.resume` | a pid stays tracked only if its SIGCONT failed; all-success clears the set; resume never invents pids |
| `Hysteresis.lean` | `ProcWatchdog.tick` pause/resume + read-failure fail-safe | at/above pause always pauses; below resume always resumes; inside the band the state never flips; fail-safe resumes after N failed reads only when jobs are stopped |
| `PlaceOn.lean` | `train_utils.place_on` | plain, single-device and uniform device maps are always moved; skipping needs 2+ devices |
| `ConfigMerge.lean` | `DistillConfig` precedence + `_filter_fields` | an override always wins, else the base value; empty overrides leave the base unchanged; a merged value always comes from one of the two; only declared fields survive filtering |
| `Scheduler.lean` | cosine-decay divisor in `training/backends/mlx.py` | `max(1, total - warmup)` is never 0 (the `total_steps = 1` ZeroDivisionError), and equals `total - warmup` for normal runs |
| `Targets.lean` | `proc_watchdog.find_targets` | every target matches the pattern; an excluded pid (the watchdog itself) is never a target; no match means nothing is stopped |
| `Verify.lean` | `verify/gates_paired.verdict` and `verify/result.Report.verdict` / `exit_code` | PASS only if the whole interval clears the threshold, FAIL only if wholly below, NOT_CHECKED only when it straddles; an empty report or any FAIL fails; `--allow-unchecked` can never hide a FAIL (exit stays 1); without it, exit 0 means every gate passed |
| `WarnOnce.lean` | `infra/log_once.warn_once` | first occurrence of a key logs at warning, any repeat at debug, other keys unaffected |
| `ThermalRisk.lean` | `infra/thermal_risk.risk_for_peak` | exactly at the threshold is high; below 85% is low; a hotter peak is never a lower risk class |
| `EarlyStop.lean` | `early_stopping_callback.on_log` stop decision | never stops before `check_step` or without a baseline; a stop means the loss really exceeded `baseline * threshold`; a healthy loss never stops; once stopped it stays stopped |
| `Judge.lean` | `verify/gates_judge.parse_score` and `decide` | a score is accepted only in 1-10; a judge that fails reliability always leaves quality NOT_CHECKED; quality PASS needs both a reliable judge and a PASS interval; no scored pair is a FAIL |
| `Retention.lean` | `verify/gates_paired.retention_ci` zero-teacher guard | a teacher that scored 0 FAILs; otherwise the interval verdict stands; the guard never creates a PASS |

Add a module under `lean/Distill/` and import it from `lean/Distill.lean`; the baseline grows with it.

## Gotchas

- `lean`/`lake` live in `~/.elan/bin`, which is not on PATH. `check.sh` exports it. For manual use: `export PATH=$HOME/.elan/bin:$PATH`.
- Core Lean only, no Mathlib (keeps the build to seconds, offline). Use `simp`/`omega`/`decide` style proofs.
- `lean/.lake/` is build output and is git-ignored.
- Tests need `KMP_DUPLICATE_LIB_OK=TRUE` (the script sets it).
