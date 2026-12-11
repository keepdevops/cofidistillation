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
3. `.claude/skills/delusional-target/smoke.sh` must end `SMOKE OK` (a 32-sample distillation that writes weights, see below).

If any step fails, revert that one change (`git checkout -- <files>` or `git revert` for a commit) before doing anything else, then say what failed. Record seconds and lines before/after each change in the commit message.

## Break rules and rebuild from scratch (explicit opt-in, per rule)

The user has asked for this skill to allow breaking the project's rules and rebuilding the whole app from scratch when that is what the target needs. That is a large, hard-to-undo move, so it follows these guardrails:

- **Work on a new branch** (`rebuild/<date>`), never on `production`. The current app stays intact on `production` until the rebuild beats it on the measurements above.
- **Name every rule being broken** before breaking it, with the measured reason it blocks the target (for example: the directory layout, the 250-300 LOC rule, the UI -> COMPUTE -> DATA layering, the UI itself). Get a yes from the user for each named rule. "Break rules" is not one blanket yes.
- **Rules that stay, unless the user names them:** a distillation run must still work end to end, no silent failures (`tests/test_no_silent_failures.py`), and no edits to fan control.
- **Rebuild loop:** start from the smoke distillation and add back only what the smoke run, the tests that remain, and the verify gates need. Port tests with each piece; a piece without a test or a gate does not come back.
- **Judge before merging:** `/hostile-judge` against the rebuilt branch, and report lines and seconds for old vs new. Merge only if the user approves the numbers.

## Measured: the smoke loop (2026-12-11, M3 Max)

`.claude/skills/delusional-target/smoke.sh`: Qwen2-1.5B teacher -> Qwen2-0.5B student, 32 Alpaca samples, 1 epoch, batch 2, offline, no export. **22-23 s** wall, ends `SMOKE OK`, writes a 959 MB `mlx_student_weights.npz` (deleted afterwards). Where the 23 s goes: model load about 1 s, teacher top-50 logit precompute 9 s, 4 optimizer steps about 10 s, save about 1 s.

That is about **160x** faster than the 3704 s full run, not 1000x. To reach 3.7 s the precompute (9 s) would have to be cached or skipped and the steps cut to one; it would then prove less. It also checks only that weights are written: 4 steps cannot show the loss going down.

## Measured: dead code (`deadcode.py`, 2 s)

`.pixi/envs/default/bin/python .claude/skills/delusional-target/deadcode.py` lists modules nothing imports or mentions. Of 31,526 lines, 22 modules (1,694 lines) come back, but most are false positives:

- Six UI tabs (`alignment`, `full_auto_gantt`, `eval_comparison`, `quantize_export`, `training_live`, `swarm_export`; 936 lines) are loaded by name through `ui/tab_registry.py` and `ui/app.py`, and tests import them. They are live.
- The 1-6 line entries (`distill.paths`, `distill.cli_common`, ...) are the legacy `python -m distill.<name>` shims. They are live.
- `safetensors_export` (111) is referenced by `export_matrix.py`.
- **Provably unreferenced:** `ui/examples/demo_flow.py` (232), `compute/export/report_generator.py` (227), `compute/eval/standard_benchmarks.py` (160, mentioned only in the README). That is about 620 lines, **2% of the code**.

So dead-code deletion cannot halve this app. Halving it means removing features that work (UI tabs, export formats, alignment methods), which needs an explicit decision, tab by tab.

## Done so far

- Removed `compute/export/report_generator.py` (227 lines) and `ui/examples/demo_flow.py` (232 lines), both unreferenced (committed as 151b429). 459 of 31,526 lines (1.5%).
- **Teacher logit disk cache** (`training/backends/mlx_logit_cache.py`, 71 lines, wired in `mlx_prepare.py`; flags `--no_logit_cache`, `--logit_cache_dir`; default `<repo>/.cache/teacher_logits`, git-ignored). Key = hash of teacher weight files (name, size, mtime) + token ids + K, so a changed teacher, dataset sample, tokenizer, max length or K is a miss. A corrupt or wrong-shape entry is logged and recomputed; an unwritable cache warns and the run continues. Measured with `smoke.sh` (cold, then warm on the same cache): **cold 21-22 s, warm 12-13 s**, so the 9 s precompute is skipped on a rerun. Unit tests: `tests/test_mlx_logit_cache.py` (7; four key/shape mutations each fail a test). The cache is per (teacher, data) and not size-limited: a 2000-sample run at 512 tokens is about 300 MB.
- `smoke.sh` now runs cold and warm passes on a fresh cache dir and fails unless the warm pass really hit the cache.

## Where the lines are (UI 11.5k after the Training Live cut)

Import reachability from each app (`.pixi/envs/default/bin/python` over the AST import graph, lazy and by-name imports included, 2026-12-11):

- **Reachable from the entry UI:** 7,986 lines.
- **Standalone launcher** (`distill.ui.launch`): **0 launcher-only lines.** Everything it imports is also used by the entry UI, so removing the launcher app saves almost nothing.
- **Standalone dashboard** (`distill.ui.dashboard`): **1,632 lines in 14 modules used only by it** (Plots, Pipeline, Thermal, Evaluate, Run Evals, Quality, Experiments). It has features the entry UI lacks (Plots, Pipeline, Run Evals, Quality); the entry UI already has Hardware, Experiments, Eval & Compare.
- **Standalone eval app** (`python -m distill.eval_gradio`, README section, `services.sh start --eval`): its shell and handlers (`ui/eval/gradio_ui.py`, `gradio_ui_handlers*`, `gradio_ui_tab_compare/eval`) are not reachable from the entry UI. The entry UI does reuse `gradio_ui_tabs` (Generate) and `gradio_ui_tab_export`.
- **Imported by nothing:** `components/production_pack.py` (187), `production_pack_templates.py` (155), `lora_metrics_charts.py` (167) = 509 lines; and, orphaned by the earlier cuts, `ui/monitoring/live_monitor.py` (148), `compute/eval/regression_tracker.py` (132), plus three unused chart functions in `ui/components/loss_charts.py`.

Upper bound without removing any feature the entry UI shows: about 3.8k lines (dashboard 1.6k, eval app about 1.4k, unreferenced about 0.8k), 12% of the code. Halving the code means dropping working features (alignment methods, export formats, whole tabs), not dead code.

## Done on the live run (2026-12-11)

Cut the **Training Live tab** (143 lines): its charts reset to empty every 4 s, so they could never show a run, and its 3 s mactop status poll kept the page busy (a likely cause of the wedged-browser note in `verify`). Fixed the **Export and Swarm Export Scan buttons**: they called `detect_artifacts()` without its required folder (TypeError); `swarm_utils.detect_artifacts_summary` now scans each output folder (tests in `tests/test_swarm_scan.py`); live check found `/opt/llama/models` (gguf 55 GB) and its sub-folders.

## Not done yet

`compute/eval/standard_benchmarks.py` (160 lines, only the README mentions it). Then decide, tab by tab and with the user, which working features may go.
