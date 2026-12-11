"""Centralized project configuration with env-var and JSON-file overrides.

Override hierarchy (highest → lowest priority):
  1. Environment variables  (DISTILL_<KEY> or legacy keys like THRESHOLD, HF_HOME)
  2. configs/overrides.json (per-machine config — add to .gitignore)
  3. configs/<section>.json (tracked defaults)
  4. Dataclass field defaults (compile-time fallbacks)

Usage::

    from distill.infra.config import cfg

    root = cfg.paths.llama_cpp_root        # Path | None
    port = cfg.services.gradio_port        # int
    model = cfg.models.open_teacher        # str
    lr = cfg.training.learning_rate        # float
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .paths import hf_home, project_dir

LOG = logging.getLogger(__name__)

_CONFIG_DIR = project_dir() / "configs"



def _env(key: str, default: Any = None) -> Any:
    """Read DISTILL_<KEY> from environment, falling back to *default*."""
    return os.environ.get(f"DISTILL_{key.upper()}", default)


def _load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except Exception as exc:
        LOG.error("Failed to parse config file %s: %s", path, exc)
        return {}


def _resolve_llama_root() -> Path | None:
    if env := os.environ.get("LLAMA_CPP_ROOT"):
        p = Path(env)
        if p.exists():
            return p
        LOG.warning("LLAMA_CPP_ROOT=%s does not exist", env)
    candidates = [
        Path("/opt/llama"),
        Path("/Users/Shared/llama"),
        Path.home() / "llama.cpp",
        Path.cwd() / "llama.cpp",
        Path.cwd().parent / "llama.cpp",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def _resolve_mactop() -> str:
    if env := os.environ.get("MACTOP_BIN"):
        return env
    if found := shutil.which("mactop"):
        return found
    brew = Path("/opt/homebrew/bin/mactop")
    if brew.exists():
        return str(brew)
    return "mactop"



@dataclass
class PathConfig:
    llama_cpp_root: Path | None = field(default_factory=_resolve_llama_root)
    llama_models_dir: Path | None = None
    mactop_bin: str = field(default_factory=_resolve_mactop)
    hf_cache_dir: Path = field(default_factory=hf_home)

    def __post_init__(self) -> None:
        if self.llama_models_dir is None and self.llama_cpp_root is not None:
            self.llama_models_dir = self.llama_cpp_root / "models"
        if env := os.environ.get("LLAMA_CPP_MODELS_DIR"):
            self.llama_models_dir = Path(env)


@dataclass
class ServiceConfig:
    ui_host: str = "127.0.0.1"      # bind address of every Gradio app; loopback unless DISTILL_UI_HOST says otherwise
    gradio_port: int = 7860
    llama_server_port: int = 8089
    llama_teacher_port: int = 8090
    tmux_session: str = "distill"

    def __post_init__(self) -> None:
        if env := _env("ui_host"):
            self.ui_host = env
        if env := _env("port"):
            self.gradio_port = int(env)
        if env := _env("llama_server_port"):
            self.llama_server_port = int(env)
        if env := _env("llama_teacher_port"):
            self.llama_teacher_port = int(env)
        if env := _env("tmux_session"):
            self.tmux_session = env


@dataclass
class ModelConfig:
    open_teacher: str = "Qwen/Qwen2-1.5B-Instruct"
    open_student: str = "Qwen/Qwen2-0.5B-Instruct"
    default_teacher: str = "meta-llama/Llama-3.2-8B-Instruct"
    default_student: str = "meta-llama/Llama-3.2-1B-Instruct"
    default_dataset: str = "tatsu-lab/alpaca"
    cache_models: list = field(default_factory=list)
    cache_datasets: list = field(default_factory=list)

    def __post_init__(self) -> None:
        if env := _env("open_teacher"):
            self.open_teacher = env
        if env := _env("open_student"):
            self.open_student = env
        if env := _env("default_teacher"):
            self.default_teacher = env
        if env := _env("default_student"):
            self.default_student = env

    def teacher_student(self, open_models: bool) -> tuple[str, str]:
        """The (teacher, student) pair for ``--open`` runs, or the default gated pair."""
        if open_models:
            return self.open_teacher, self.open_student
        return self.default_teacher, self.default_student


@dataclass
class TrainingConfig:
    batch_size: int = 8
    batch_size_mlx: int = 2
    learning_rate: float = 2e-4
    epochs: int = 2
    max_samples: int = 2000
    grad_accumulation: int = 4          # MLX
    grad_accumulation_torch: int = 8    # SFT and MiniLLM (PyTorch)
    sft_epochs: int = 1
    sft_learning_rate: float = 5e-5
    sft_max_new_tokens: int = 256
    ce_alpha: float = 0.1               # MLX: CE weight in the mixed KD+CE loss
    seed: int = 42
    sft_max_length: int = 384
    q_bits: int = 4                     # MLX / Unsloth quantization bits
    eval_steps: int = 20                # PyTorch (MiniLLM): evaluate every N steps
    eval_steps_mlx: int = 50            # MLX / Unsloth
    num_generations: int = 4            # MiniLLM (GRPO) completions per prompt
    max_new_tokens: int = 256           # MiniLLM generation length
    kd_temperature: float = 1.0
    topk_logits: int = 50
    lora_r: int = 8
    lora_alpha: int = 16
    warmup_ratio: float = 0.03
    weight_decay: float = 0.01
    context_size: int = 4096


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



def _filter_fields(cls: type, raw: dict) -> dict:
    """Keep only keys that are declared fields on *cls*."""
    valid = {f.name for f in dataclasses.fields(cls)}
    return {k: v for k, v in raw.items() if k in valid}


class DistillConfig:
    """Project-wide configuration singleton.

    Loads JSON config files from *config_dir* (default: ``configs/``),
    then applies environment-variable overrides defined in each dataclass.
    Per-machine tuning goes in ``configs/overrides.json`` (git-ignored).
    """

    def __init__(self, config_dir: Path | None = None) -> None:
        d = Path(config_dir) if config_dir else _CONFIG_DIR
        defaults = _load_json(d / "defaults.json")
        models_raw = _load_json(d / "models.json")
        thermal_raw = _load_json(d / "thermal.json")
        overrides = _load_json(d / "overrides.json")

        def _merge(section: str, base: dict | None = None) -> dict:
            merged = dict(base or defaults.get(section, {}))
            merged.update(overrides.get(section, {}))
            return merged

        self.paths = PathConfig()
        self.services = ServiceConfig(**_filter_fields(ServiceConfig, _merge("services")))
        self.models = ModelConfig(**_filter_fields(ModelConfig, {**models_raw, **overrides.get("models", {})}))
        self.training = TrainingConfig(**_filter_fields(TrainingConfig, _merge("training")))
        self.eval = EvalConfig(**_filter_fields(EvalConfig, _merge("eval")))
        self.verify = VerifyConfig(**_filter_fields(VerifyConfig, _merge("verify")))
        self.filter = FilterConfig(**_filter_fields(FilterConfig, _merge("filter")))
        self.datagen = DataGenConfig(**_filter_fields(DataGenConfig, _merge("datagen")))
        self.thermal = ThermalConfig(**_filter_fields(ThermalConfig, {**thermal_raw, **overrides.get("thermal", {})}))
        self._dir = d

    def reload(self) -> None:
        """Re-read config files (useful in long-running processes)."""
        self.__init__(self._dir)



_cfg: DistillConfig | None = None


def get_config(config_dir: Path | None = None) -> DistillConfig:
    """Return the global config singleton (lazy-initialized on first call)."""
    global _cfg
    if _cfg is None:
        _cfg = DistillConfig(config_dir)
    return _cfg


cfg = get_config()
