---
name: delusional-target
description: Drive the standing goal for distill - make it ~1000x faster and cut the code in half while keeping the directory structure and still doing distillation. Use when asked to speed up, slim down, shrink, or cut code in distill, or to work toward the 1000x / half-the-code target.
---

Paths are relative to the repo root. The target is deliberately extreme. Treat it as a direction to push, measure every step, and say plainly how far each step actually got. Never claim 1000x without a measured before/after.

## Hard rules

- **Keep the directory structure.** The three packages stay `data/` -> `compute/` <- `ui/` (UI -> COMPUTE -> DATA only), the `distill` namespace, `scripts/`, `configs/`, `tests/`, `lean/`. Shrink files and delete dead ones; do not move or rename directories, and do not change import layering.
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

## Not done yet

No cut has been made. The dead-code scan and the per-step timing of the smoke run are the first two tasks.
