#!/usr/bin/env bash
#
# export_student_gguf.sh — export a trained model directory to GGUF (+ Q4_K_M) with llama.cpp
#
# Usage:
#   ./scripts/export_student_gguf.sh MODEL_DIR [LLAMA_DIR] [OUTTYPE]
#
#   MODEL_DIR   training output (HF or MLX format), e.g. ./distilled-mlx
#   LLAMA_DIR   llama.cpp root (default: LLAMA_CPP_ROOT, else /opt/llama)
#   OUTTYPE     f16 (default), bf16, f32 or q8_0
#
# GGUF files land in $LLAMA_CPP_MODELS_DIR (default: <llama root>/models). Thin wrapper over
# `python -m distill.compute.export.gguf`, which the eval UI's GGUF export button also runs.

set -euo pipefail

. "$(dirname "${BASH_SOURCE[0]}")/_lib.sh"

if [[ $# -lt 1 || "$1" == "-h" || "$1" == "--help" ]]; then
  sed -n '3,13p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
  exit $([[ $# -lt 1 ]] && echo 2 || echo 0)
fi

MODEL_DIR="$1"
LLAMA_DIR="${2:-}"
OUTTYPE="${3:-f16}"

distill_python
ARGS=("$MODEL_DIR" --outtype "$OUTTYPE")
[[ -n "$LLAMA_DIR" ]] && ARGS+=(--llama_dir "$LLAMA_DIR")

cd "$ROOT_DIR"
exec env KMP_DUPLICATE_LIB_OK=TRUE "${PY[@]}" -m distill.compute.export.gguf "${ARGS[@]}"
