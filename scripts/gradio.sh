#!/usr/bin/env bash
#
# gradio.sh — Launch the Universal Model Evaluator UI (distill.eval_gradio)
#
# Usage:
#   ./scripts/gradio.sh                             # foreground, auto-detect model
#   ./scripts/gradio.sh --model_path ./my-model     # specific model
#   ./scripts/gradio.sh --backend gguf --port 7861  # force backend + port
#   ./scripts/gradio.sh --bg                        # background via tmux
#   ./scripts/gradio.sh --no-tmux                   # explicit foreground (default)
#
# Any unrecognised flag is forwarded to distill.eval_gradio.
#
# Attach (if --bg):  tmux attach -t distill-gradio
# Stop   (if --bg):  tmux kill-session -t distill-gradio

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
SESSION="${DISTILL_TMUX_PREFIX:-distill}-gradio"
MODULE="distill.eval_gradio"
LOG="$ROOT_DIR/gradio.log"
PORT="${DISTILL_PORT:-7860}"
BG=false

# Split our own flags out; everything else is forwarded to the module.
EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --bg)       BG=true; shift ;;
    --no-tmux)  BG=false; shift ;;
    --port)     PORT="$2"; shift 2 ;;
    --port=*)   PORT="${1#*=}"; shift ;;
    *)          EXTRA_ARGS+=("$1"); shift ;;
  esac
done

if ! [[ "$PORT" =~ ^[0-9]+$ ]] || (( PORT < 1 || PORT > 65535 )); then
  echo "ERROR: --port must be an integer in 1..65535 (got '$PORT')" >&2
  exit 2
fi
EXTRA_ARGS+=("--port" "$PORT")

cd "$ROOT_DIR"

# Resolve the interpreter: prefer the pixi env directly, fall back to `pixi run`.
if [ -x "$ROOT_DIR/.pixi/envs/default/bin/python" ]; then
  PY=("$ROOT_DIR/.pixi/envs/default/bin/python")
elif command -v pixi &>/dev/null; then
  PY=(pixi run python)
else
  echo "ERROR: no pixi environment at .pixi/envs/default and no 'pixi' on PATH." >&2
  echo "       Run 'pixi install' from $ROOT_DIR first." >&2
  exit 1
fi

# Clear anything already holding the port.
pkill -f "[d]istill\.eval_gradio.*--port $PORT" 2>/dev/null || true
tmux kill-session -t "$SESSION" 2>/dev/null || true

if [ "$BG" = true ] && [ -z "${TMUX:-}" ] && command -v tmux &>/dev/null; then
  # Quote every argument so send-keys can't reinterpret it.
  CMD="KMP_DUPLICATE_LIB_OK=TRUE caffeinate -dims"
  for tok in "${PY[@]}" -m "$MODULE" "${EXTRA_ARGS[@]}"; do
    CMD+=" $(printf '%q' "$tok")"
  done
  CMD+=" 2>&1 | tee -a $(printf '%q' "$LOG")"

  tmux new-session -d -s "$SESSION" -x 220 -y 50
  tmux send-keys -t "$SESSION" "$CMD; echo '==> Exited. Press Enter.'; read" Enter
  echo "==> Gradio UI launching in tmux session '$SESSION'"
  echo "    URL    : http://127.0.0.1:$PORT"
  echo "    Log    : $LOG"
  echo "    Attach : tmux attach -t $SESSION"
  echo "    Stop   : tmux kill-session -t $SESSION"
else
  if [ "$BG" = true ]; then
    echo "==> tmux unavailable (or already inside tmux); running in foreground." >&2
  fi
  echo "==> Launching Gradio UI on http://127.0.0.1:$PORT"
  exec env KMP_DUPLICATE_LIB_OK=TRUE "${PY[@]}" -m "$MODULE" "${EXTRA_ARGS[@]}"
fi
