"""Config sections for evaluation, verification, filtering, synthetic data and thermal limits (split out of config.py)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass
class EvalConfig:
    n_samples: int = 100
    batch_size: int = 8
    temperature: float = 0.7
    max_length: int = 512
    n_sequences: int = 500
    max_new_tokens: int = 256           # quality eval generation length
    max_val_samples: int = 200          # perplexity eval validation set
    regression_threshold_pct: float = 15.0  # benchmarks: flag a perplexity regression above this
    val_size: float = 0.02              # held-out fraction; training and every eval must use the same
    val_split_seed: int = 42


@dataclass
class VerifyConfig:
    """Thresholds for the distillation definition of done (``distill.compute.verify``)."""
    min_retention: float = 0.90         # student accuracy / teacher accuracy
    min_gain_over_base: float = 5.0     # accuracy points the student must add over the untrained base student
    max_single_answer_pct: float = 90.0 # one answer making up more than this share of responses is a collapsed model
    min_speedup: float = 1.0            # student tokens/sec / teacher tokens/sec
    max_mem_gb: float = 24.0            # peak process memory while generating (36 GB M3 Max; use 12 on a 16 GB Mac)
    max_new_tokens: int = 64            # eval answers are short; caps generation per row
    min_eval_rows: int = 200            # fewer rows and the retention ratio is noise
    leak_jaccard: float = 0.80          # train/eval shingle Jaccard at or above this is a leak
    dup_jaccard: float = 0.85           # near-duplicate cutoff inside the SFT train set
    max_dup_pct: float = 1.0            # allowed share of near-duplicate SFT rows
    merge_drift: float = 1e-4           # max |merged - unmerged| logit difference (LoRA)
    min_first_token_agreement: float = 0.45  # share of eval rows where student and teacher pick the same first token;
    #   provisional: 0.538 for a student that learned the task, <= 0.362 for untrained/collapsed ones (240 rows, 1 good student)
    min_gain_over_control: float = 0.0  # points the distilled student must add over a plain-SFT control (interval must clear it)
    gguf_quant: str = "Q4_K_M"           # the quantization served and tested by gguf_export (the deployed file)
    max_gguf_drop: float = 5.0          # accuracy points the GGUF may lose against the HF student (paired interval must clear it)
    min_judge_retention: float = 0.90   # judge score of the student's answers / judge score of the teacher's (same judge, same rows)
    judge_good_min: float = 8.0         # the judge must give the reference answer itself at least this much...
    judge_bad_max: float = 3.0          # ...and another row's reference answer at most this much, or it is not trusted
    judge_control_rows: int = 60        # rows used for those two controls
    max_judge_unparseable_pct: float = 10.0  # share of judge replies without a "Score: N" before the judge is not trusted
    ci_level: float = 0.95              # confidence level of the paired-bootstrap intervals (retention_ci, gain_ci)
    bootstrap_iters: int = 2000         # row resamples per interval
    bootstrap_seed: int = 0             # fixed so the same results always give the same verdict
    allowed_licenses: tuple = ("apache-2.0", "mit", "bsd-3-clause", "llama3.1", "llama3.2", "gemma")


@dataclass
class FilterConfig:
    target_samples: int = 10_000
    min_response_words: int = 30
    max_response_words: int = 600
    min_instruction_words: int = 5
    max_instruction_words: int = 200
    min_distinct2: float = 0.40
    max_jaccard: float = 0.55


@dataclass
class DataGenConfig:
    """Defaults of the data-generation tools (magpie, synth), also used by the launcher's Data Prep tab."""
    magpie_n: int = 10_000
    magpie_batch_size: int = 32
    magpie_inst_temp: float = 0.9
    magpie_resp_temp: float = 0.7
    synth_n_generate: int = 2000
    synth_batch_size: int = 8
    synth_temperature: float = 0.9
    synth_seed_examples: int = 5


@dataclass
class ThermalConfig:
    threshold_celsius: float = 85.0
    interval_seconds: int = 30
    fan_curve: list = field(default_factory=lambda: [
        [60, 1200], [70, 2500], [80, 4000], [90, 6000],
    ])

    def __post_init__(self) -> None:
        if env := os.environ.get("THRESHOLD"):
            self.threshold_celsius = float(env)
        if env := os.environ.get("INTERVAL"):
            self.interval_seconds = int(env)
