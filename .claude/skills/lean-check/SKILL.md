---
name: lean-check
description: Run the whole-app baseline check for distill - Lean 4 proofs (lake build), file-size and silent-failure rules, and the full pytest suite. Use to check, lint, or verify the app is clean, or to run/build the Lean 4 proofs.
---

Paths are relative to the repo root. One command runs everything:

    .claude/skills/lean-check/check.sh            # ~40 s; add --no-tests to skip pytest

It prints four sections and ends with `RESULT: clean` (exit 0) or `RESULT: FAILED` (exit 1):

1. **Lean 4**: `lake build` in `lean/` (Lean 4.36.0 via elan). Fails on any unproved theorem or on a `sorry`/`axiom` in `lean/`.
2. **File size**: lists `.py` files over 300 LOC (the global 250-300 rule). Reported only, never fails the run. Currently only `data/src/distill/infra/config.py` (313).
3. **Silent failures**: `tests/test_no_silent_failures.py`. Every `except` must log at warning or above, or re-raise.
4. **Full suite**: `pytest tests` (420 tests at last run).

## What the Lean part is (and is not)

Lean cannot read the Python. `lean/Distill/Watchdog.lean` is a small hand-written **model** of `proc_watchdog.ProcWatchdog.resume` with three theorems (a pid stays tracked only if its SIGCONT failed; all-success clears the set; resume never invents pids). It proves the model, not the Python, so when `resume()` changes, update the model to match. Add more modules under `lean/Distill/` and import them from `lean/Distill.lean`; the baseline grows with them.

## Gotchas

- `lean`/`lake` live in `~/.elan/bin`, which is not on PATH. `check.sh` exports it. For manual use: `export PATH=$HOME/.elan/bin:$PATH`.
- Core Lean only, no Mathlib (keeps the build to seconds, offline). Use `simp`/`omega`/`decide` style proofs.
- `lean/.lake/` is build output and is git-ignored.
- Tests need `KMP_DUPLICATE_LIB_OK=TRUE` (the script sets it).
