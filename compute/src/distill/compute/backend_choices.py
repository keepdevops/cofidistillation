"""The ``--backend`` choices every CLI offers, defined once."""
from __future__ import annotations

# Training backends the agent, expert and air-gap CLIs can run.
TRAIN_BACKENDS = ["mlx", "pytorch", "unsloth"]

# Inference backends the perplexity, benchmark and quality evals can use ("auto" picks the fastest).
EVAL_BACKENDS = ["auto", "pytorch", "mlx", "gguf"]
