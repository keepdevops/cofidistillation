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
QUALITY_METRICS_FILE = "quality_metrics.json"     # eval.quality output
PERPLEXITY_RESULTS_FILE = "perplexity_results.json"
BENCHMARK_RESULTS_FILE = "benchmark_results.json"
EXPERIMENT_LOG_FILE = "experiment_log.jsonl"      # one row per finished run

ARTIFACT_NAMES = {
    "metrics.jsonl": "METRICS_FILE",
    "trainer_state.json": "TRAINER_STATE_FILE",
    "pause.flag": "PAUSE_FLAG_FILE",
    "checkpoint.json": "CHECKPOINT_FILE",
    "distill_config.json": "DISTILL_CONFIG_FILE",
    "mlx_student_weights.npz": "MLX_WEIGHTS_FILE",
    "quality_metrics.json": "QUALITY_METRICS_FILE",
    "perplexity_results.json": "PERPLEXITY_RESULTS_FILE",
    "benchmark_results.json": "BENCHMARK_RESULTS_FILE",
    "experiment_log.jsonl": "EXPERIMENT_LOG_FILE",
}
