"""File names the pipeline writes into a run's output directory.

One module owns each name so producers and consumers cannot drift apart: a misspelt or
renamed file would not raise, the reader would just not find it. ``tests/test_artifact_names``
fails if one of these names reappears as a bare string in the sources.
"""
from __future__ import annotations

METRICS_FILE = "metrics.jsonl"                    # training and eval rows, one JSON object per line
TRAINER_STATE_FILE = "trainer_state.json"         # HF-format log_history, read by the watchdog
PAUSE_FLAG_FILE = "pause.flag"                    # present while a run should pause
CHECKPOINT_FILE = "checkpoint.json"               # last finished epoch, for --resume
DISTILL_CONFIG_FILE = "distill_config.json"       # settings the run was started with
MLX_WEIGHTS_FILE = "mlx_student_weights.npz"      # MLX student weights
MLX_WEIGHTS_GLOB = "*.npz"                        # any MLX weights file (also quantised ones)
QUALITY_METRICS_FILE = "quality_metrics.json"     # eval.quality output
PERPLEXITY_RESULTS_FILE = "perplexity_results.json"
BENCHMARK_RESULTS_FILE = "benchmark_results.json"
EXPERIMENT_LOG_FILE = "experiment_log.jsonl"      # one row per finished run

# Folders a run, or a stage of one, writes. The OUT_* names are the trainers' default --output_dir.
HF_DATASET_DIR = "hf_dataset"                     # saved HF dataset next to magpie / expert output
SFT_CHECKPOINT_DIR = "sft_checkpoint"             # SFT warm-up result inside a run folder
FILTERED_DATA_DIR = "filtered_data"
SYNTH_DATA_DIR = "synthetic_data"                 # teacher-generated examples inside a run folder
OUT_TORCH_DIR = "distilled-minillm"               # default output of the PyTorch trainers
OUT_MLX_DIR = "distilled-mlx"                     # default output of the MLX trainer

# Data-prep files written by one tool and read by another.
MAGPIE_RAW_FILE = "magpie_raw.jsonl"
REMAPPED_FILE = "remapped.jsonl"

# Hugging Face model-folder files (not ours, but read and written in many places).
HF_CONFIG_FILE = "config.json"
ADAPTER_CONFIG_FILE = "adapter_config.json"

# value -> constant name, for the test that rejects bare copies of these strings.
ARTIFACT_NAMES = {
    value: name for name, value in sorted(globals().items())
    if name.endswith(("_FILE", "_DIR")) and isinstance(value, str)
}
