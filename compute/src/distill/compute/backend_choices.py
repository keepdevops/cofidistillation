"""The ``--backend`` choices every CLI offers, defined once."""
from __future__ import annotations

# Training backends the agent, expert and air-gap CLIs can run.
TRAIN_BACKENDS = ["mlx", "pytorch", "unsloth"]

# Inference backends the perplexity, benchmark and quality evals can use ("auto" picks the fastest).
EVAL_BACKENDS = ["auto", "pytorch", "mlx", "gguf"]

# Backends the model loader / eval dashboard can force when auto-detection is not wanted.
SERVE_BACKENDS = ["pytorch", "mlx", "gguf", "vllm"]

# Post-training quantisation types the CoreML export accepts.
COREML_QUANT_CHOICES = ["int4", "int8", "float16"]

# Bit widths the MLX and Unsloth trainers can quantise the student to.
Q_BITS_CHOICES = [4, 8]
