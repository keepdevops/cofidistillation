---
name: verify
description: Run the distill web UI and CLIs on spare ports and drive them in a browser to verify a change
---

Never touch anything on :7860 (the old live Gradio service, `tmux distill-gradio`, if it is ever running). Use spare ports and kill them after.

Fast path (run from the repo root): `.claude/skills/verify/drive.sh` starts the web UI on 17870, checks the page, the run form, `/job`, `/experiments`, `/thermal` and the vendored htmx, fails on a traceback in the server log, then kills it. `drive.sh --keep` leaves it up for a browser; the cleanup `pkill` is printed. Logs go to `$TMPDIR/distill-drive/`.

Launch by hand (repo root, background, `KMP_DUPLICATE_LIB_OK=TRUE`, interpreter `.pixi/envs/default/bin/python`): `-m distill.web --port 17870`. Cleanup: `pkill -f "distill.web --port 17870"`.

Real run through the form (verified): `curl -X POST localhost:17870/run -d "backend=mlx&max_samples=32&epochs=1&offline=on&export=none&output_dir=$(mktemp -d)/run"`, then poll `/job`. Training takes ~22 s; the agent then runs its slow post-training steps (evals, quality) for many minutes, so end it with `curl -X POST localhost:17870/cancel` (exit -15) once the weights are written. A real run appends to `experiment_log.jsonl`: `git checkout -- experiment_log.jsonl` afterwards.

Playwright notes: the page is light, so navigating and screenshotting works. Screenshots go under the workspace; delete `web-ui*.png` and `.playwright-mcp/` afterwards. The stylesheet link carries an mtime query, so CSS edits show after a reload.

CLI flows worth driving:
- `python -m distill.data.magpie --n 0 --output_dir DIR --filter --offline` with a hand-made `DIR/magpie_raw.jsonl` ({"instruction","response"} lines)
- `python -m distill.compute.eval.perplexity|benchmarks OUTDIR --backend gguf` (output_dir is positional; expect "llama.cpp binaries not found" here)

The Gradio apps (entry, dashboard, launcher, evaluator) were removed in the rebuild on `rebuild/2026-12-11`.
