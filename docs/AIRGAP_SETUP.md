# Air-Gapped Setup Guide

Run the distillation pipeline on a machine with no network. Everything is downloaded once on an
online machine, moved over, and used with `--offline`. If you cache on the same machine you will
run on, skip Phase 2.

```
Online staging machine         Physical transfer          Air-gapped target
┌─────────────────────┐       ┌──────────────┐           ┌─────────────────────┐
│ • Model cache       │       │ USB / SSD    │           │ • Verify checksums   │
│ • Dataset cache     │  →    │ SHA-256 sums │    →      │ • Point HF caches    │
│ • GGUF models       │       │              │           │ • Run with --offline │
│ • Project code      │       │              │           │                     │
└─────────────────────┘       └──────────────┘           └─────────────────────┘
```

## Phase 1: Cache everything (online)

### Step 1: Models

```bash
cd /path/to/distill

# Open models, no login (~/.cache/huggingface/)
python -m distill.cache_models --open

# Or into a directory you will copy
python -m distill.cache_models --open --output ./hf_cache

# Meta Llama instead (needs `huggingface-cli login` and the licence)
python -m distill.cache_models --output ./hf_cache
```

`--open` downloads:
- `Qwen/Qwen2-0.5B-Instruct` (student, ~1 GB)
- `Qwen/Qwen2-1.5B-Instruct` (teacher, ~3 GB)
- `distilbert-base-uncased` and `bert-large-uncased` (benchmarks)

About 5–10 minutes, depending on the connection.

### Step 2: Datasets

```bash
python -m distill.cache_datasets                                      # default location
python -m distill.cache_datasets --output ./datasets_cache --disk     # portable copy
```

`--disk` writes `load_from_disk` directories, which is what an offline machine needs. It prints the
path to pass as `--dataset`. Downloads `tatsu-lab/alpaca` (~52 MB) and `glue:sst2` (benchmarks),
about 2–3 minutes.

### Step 3: GGUF models (optional)

```bash
./scripts/run.sh download ./gguf_models     # runs in tmux session 'distill-download'
```

Fetches the Bartowski Q4_K_M GGUFs. Set `HF_TOKEN` first for the gated Llama 3.2 file.

### Step 4: Verify the cache

```bash
ls ~/.cache/huggingface/hub/ | grep Qwen
ls ~/.cache/huggingface/datasets/ | grep alpaca
du -sh ~/.cache/huggingface/        # expect ~5–10 GB (models 5–8 GB, datasets 100–200 MB)
```

## Phase 2: Package and transfer (when the target is a different machine)

On the staging machine, checksum the caches:

```bash
sha256sum hf_cache/* datasets_cache/* > SHA256SUMS      # or recurse with find
```

Copy to write-once media if you can:

- [ ] `hf_cache/` and `datasets_cache/`
- [ ] `gguf_models/` (optional)
- [ ] The project code (`scripts/`, `configs/`)
- [ ] `SHA256SUMS`

The target must already have the project's Python environment installed. This guide moves models and
datasets only.

On the target:

```bash
cd /path/to/copied/artifacts && sha256sum -c SHA256SUMS

export HF_HOME=/path/to/copied/hf_cache
export HF_DATASETS_CACHE=/path/to/copied/datasets_cache

python -c "import torch; print('MPS:', torch.backends.mps.is_available())"     # expect True
```

## Phase 3: Run offline

### Environment variables

`--offline` sets `HF_HUB_OFFLINE=1` and `HF_DATASETS_OFFLINE=1` for you. To enforce it for every
process (including `transformers`), export all three, optionally from `~/.zshrc`:

```bash
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
```

### Commands

Always pass `--offline`.

```bash
# MLX backend (recommended; 2–5× faster on M3)
python -m distill.run_distillation_agent --open --offline \
    --backend mlx --n_trials 3 --epochs 2 --export all --log_experiment

# PyTorch backend, maximum compatibility
python -m distill.run_distillation_agent --open --offline \
    --backend pytorch --epochs 2 --max_samples 2000 --export gguf \
    --compare_teacher --benchmarks --log_experiment

# PyTorch, direct, with a disked dataset
python -m distill.distill_minillm --offline --open \
    --dataset /path/to/copied/datasets_cache/tatsu-lab_alpaca \
    --output_dir ./distilled-minillm

# PyTorch, Meta Llama (the gated models must already be cached)
python -m distill.distill_minillm --offline \
    --teacher meta-llama/Llama-3.2-8B-Instruct \
    --student meta-llama/Llama-3.2-1B-Instruct \
    --dataset /path/to/copied/datasets_cache/tatsu-lab_alpaca \
    --output_dir ./distilled

# From a config file
python -m distill.run_distillation_agent --config configs/agent_config.json --offline
```

A config for offline use, `configs/agent_config.json`:

```json
{
  "output_dir": "./distilled-mlx",
  "open": true,
  "offline": true,
  "watchdog": false,
  "backend": "mlx",
  "export": "all",
  "epochs": 2,
  "max_samples": 2000
}
```

### GGUF student for llama.cpp (optional)

The agent does this itself with `--export gguf`. To convert by hand:

```bash
./scripts/run.sh export ./distilled-mlx      # writes $LLAMA_CPP_ROOT/models/<name>-f16.gguf
```

Copy the `.gguf` and the `llama-server` binary to the target and run
`./llama-server -m <name>-f16.gguf --port 8080`. See [LLAMA_CPP_STUDENT.md](LLAMA_CPP_STUDENT.md).

## Troubleshooting

| Problem | Fix |
|---------|-----|
| Tries to download despite `--offline` ("Could not find file", network errors) | Check the cache (`ls ~/.cache/huggingface/hub/`), export the offline variables, pass `--open` for Qwen, and re-run the cache scripts. |
| "Repository not found" with `--offline` | The model is not cached. Cache it: `python -c "from transformers import AutoModelForCausalLM, AutoTokenizer as T; m='Qwen/Qwen2-0.5B-Instruct'; T.from_pretrained(m); AutoModelForCausalLM.from_pretrained(m)"` |
| Benchmarks fail offline | WikiText-2 is not cached: `python -c "from datasets import load_dataset; load_dataset('wikitext', 'wikitext-2-raw-v1')"` |
| Dataset not found offline | Run `cache_datasets --disk` on staging and pass the printed path as `--dataset`. |
| `HF_HOME` not found | Use an absolute path that exists. |
| MPS returns False | Needs macOS Ventura or later; check `torch.backends.mps.is_built()`. |
| Out of memory during training | Lower `batch_size` and enable `gradient_checkpointing`. |

## Quick reference

| Action | Command |
|--------|---------|
| Cache models | `python -m distill.cache_models --open` |
| Cache datasets | `python -m distill.cache_datasets --disk` |
| Run offline | Add `--offline` to every command |
| Check cache | `ls ~/.cache/huggingface/hub/` |
| Cache size | `du -sh ~/.cache/huggingface/` |

## Verification checklist

Before disconnecting:

- [ ] Models cached: `ls ~/.cache/huggingface/hub/ | grep Qwen`
- [ ] Datasets cached: `ls ~/.cache/huggingface/datasets/ | grep alpaca`
- [ ] A short run works: `python -m distill.run_distillation_agent --open --offline --backend mlx --epochs 1 --max_samples 10 --skip_eval --export none`
- [ ] No network warnings in the log
- [ ] `--offline` is on every command
