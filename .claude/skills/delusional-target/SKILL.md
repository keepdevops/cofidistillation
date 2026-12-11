---
name: delusional-target
description: Drive the standing goal for distill - make it ~1000x faster and cut the code in half while keeping the directory structure and still doing distillation. Use when asked to speed up, slim down, shrink, or cut code in distill, or to work toward the 1000x / half-the-code target.
---

Paths are relative to the repo root. The target is deliberately extreme. Treat it as a direction to push, measure every step, and say plainly how far each step actually got. Never claim 1000x without a measured before/after.

## Hard rules

- **Keep the directory structure** (in the default mode; "Break rules and rebuild" below is the only exception). The three packages stay `data/` -> `compute/` <- `ui/` (UI -> COMPUTE -> DATA only), the `distill` namespace, `scripts/`, `configs/`, `tests/`, `lean/`. Shrink files and delete dead ones; do not move or rename directories, and do not change import layering.
- **Still distills.** After every cut, a distillation run must still complete (teacher -> student, loss goes down, weights written).
- **No silent failures.** Cuts must not remove logging or error handling; `tests/test_no_silent_failures.py` stays green.
- **Delete only what is proven unused.** Every deletion needs evidence (no importer, no test, no entry point), and goes in its own commit so it can be reverted.

## Measured baseline (last recorded run, `experiment_log.jsonl`, run `3bf961-20261209-223518`)

Teacher Qwen2-1.5B -> student Qwen2-0.5B, 2000 Alpaca samples, 2 epochs, MLX on the M3 Max: **3704 s (62 min)**.

| Phase | Time | Share |
|---|---|---|
| Before training (load, teacher logit precompute) | 527 s | 14% |
| Training (500 steps at about 2.2 s/step) | 1080 s | 29% |
| After training (quality_eval, GGUF export, etc.) | 2097 s | 57% |

Source: about 31,500 lines in 320 files (`compute` 14.8k, `ui` 11.9k, `data` 4.8k) plus 4.4k lines of tests. Import of the orchestrator is 1.2 s, so Python startup is not the problem.

## What 1000x can and cannot mean

- Training is hardware-bound: 500 steps of a 0.5B student is about 18 min, and software cannot make that 1 s. A 1000x faster **full run** is not reachable.
- The reachable speedups are the other 71%: post-training evals and exports (57%) and the pre-training logit precompute (14%). Cache the teacher logits and reuse them across runs, run evals on a small fixed subset, export GGUF only on request.
- A 1000x faster **edit-and-check loop** is reachable: a tiny smoke distillation (a few steps, a few dozen samples) that proves the pipeline still works in seconds. Make that the thing measured against 1000x.

## Method

1. **Measure first.** Time each pipeline step (filter, synthetic, sft_warmup, distill, quality_eval, benchmarks, verify, export) on the same small config. Record numbers; do not guess.
2. **Cut the biggest measured cost first** (post-training steps), then logit precompute, then the rest.
3. **Cut code by evidence.** Find modules nothing imports (static scan over code, tests, scripts, configs), duplicated helpers, and UI tabs with no remaining use. The UI (11.9k lines) is the largest slice and the least tied to distillation, so it is the first place to look, but ask before deleting a tab the user relies on.
4. **Re-verify after every change:** `.claude/skills/lean-check/check.sh` must end `RESULT: clean`, `.claude/skills/verify/drive.sh` must serve all three UIs, and a smoke distillation must finish. Then run `/hostile-judge` against the claimed gain.
5. **Report honestly:** lines before/after, seconds before/after per phase, what was not reached.

## Auto-check (every change, no asking)

After each edit or cut, run these in order and stop at the first failure:

1. `.claude/skills/lean-check/check.sh` must end `RESULT: clean`.
2. `.claude/skills/verify/drive.sh` must show `OK` for entry, dashboard and launcher.
3. A smoke distillation (a few steps, a few dozen samples) must finish with weights written.

If any step fails, revert that one change (`git checkout -- <files>` or `git revert` for a commit) before doing anything else, then say what failed. Record seconds and lines before/after each change in the commit message.

## Break rules and rebuild from scratch (explicit opt-in, per rule)

The user has asked for this skill to allow breaking the project's rules and rebuilding the whole app from scratch when that is what the target needs. That is a large, hard-to-undo move, so it follows these guardrails:

- **Work on a new branch** (`rebuild/<date>`), never on `production`. The current app stays intact on `production` until the rebuild beats it on the measurements above.
- **Name every rule being broken** before breaking it, with the measured reason it blocks the target (for example: the directory layout, the 250-300 LOC rule, the UI -> COMPUTE -> DATA layering, the UI itself). Get a yes from the user for each named rule. "Break rules" is not one blanket yes.
- **Rules that stay, unless the user names them:** a distillation run must still work end to end, no silent failures (`tests/test_no_silent_failures.py`), and no edits to fan control.
- **Rebuild loop:** start from the smoke distillation and add back only what the smoke run, the tests that remain, and the verify gates need. Port tests with each piece; a piece without a test or a gate does not come back.
- **Judge before merging:** `/hostile-judge` against the rebuilt branch, and report lines and seconds for old vs new. Merge only if the user approves the numbers.

## Not done yet

No cut and no rebuild has been made. The dead-code scan and the per-step timing of the smoke run are the first two tasks.
