---
name: verify
description: Run the distill UIs and CLIs on spare ports and drive them in a browser to verify a change
---

Never touch the live service on :7860 (tmux `distill-gradio`). Use spare ports and kill them after.

Launch (repo root, each in the background, `KMP_DUPLICATE_LIB_OK=TRUE`, interpreter `.pixi/envs/default/bin/python`):
- `-m distill.ui.entry --port 17862`   main UI, 15 tabs (title "Wow Sausage Maker")
- `-m distill.ui.dashboard --port 17863`   plots/eval dashboard, 7 tabs
- `-m distill.ui.launch --port 17861`   launcher
Wait for `curl :PORT/config` (up to ~90 s). `/config` is the served page definition: dropdown choices, banners.
Cleanup: `pkill -f "distill.ui.(dashboard|entry|launch) --port 1786"`, delete `pipeline_summary.png` (the dashboard rewrites it in the repo root).

Playwright gotchas:
- Gradio duplicates every tab as a hidden measuring button: click `getByRole('tab', { name })`, not the `aria-hidden` buttons. Tabs that don't fit are under the "..." overflow menu.
- Refs go stale after any re-render: use role locators. Screenshots must go under the allowed roots; paths resolve against the workspace root.
- Clicking into a heavy tab can wedge the browser tool (even `browser_close` hangs). Don't retry, fall back to `/config` and the CLIs.

Flows worth driving:
- Dashboard > Pipeline > Refresh (the plot is blank until Refresh), Evaluate > Generate / Load judge (use a local MLX dir such as `distilled-qwen-m3/mlx_q4`)
- Entry UI header pill + Hardware tab (live `mactop` readings)
- `python -m distill.data.magpie --n 0 --output_dir DIR --filter --offline` with a hand-made `DIR/magpie_raw.jsonl` ({"instruction","response"} lines)
- `python -m distill.compute.eval.perplexity|benchmarks OUTDIR --backend gguf` (output_dir is positional; expect "llama.cpp binaries not found" here)

Known breakage (not regressions): Evaluate tab cannot load any model (`universal_loader.load`: `detected.value` on a str, and HF ids get resolved as cwd paths).
