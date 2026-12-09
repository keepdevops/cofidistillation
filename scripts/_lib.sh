# _lib.sh — shared helpers for the distill scripts. Source it; do not execute.
#   . "$(dirname "${BASH_SOURCE[0]}")/_lib.sh"
# Sets SCRIPT_DIR (this directory), ROOT_DIR (the repo root) and DEFAULT_LLAMA_ROOT.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
DEFAULT_LLAMA_ROOT="/Users/Shared/llama"

# distill_session [suffix] — tmux session name. DISTILL_TMUX_SESSION wins over
# DISTILL_TMUX_PREFIX; every script (start/stop/services/run/gradio) goes through here.
distill_session() {
  local base="${DISTILL_TMUX_SESSION:-${DISTILL_TMUX_PREFIX:-distill}}"
  echo "${base}${1:+-$1}"
}

# distill_python — set PY (an array) to the project interpreter: the pixi env's python, else `pixi run python`.
# Never a bare `python`, which on this machine is a different install with a different ABI.
distill_python() {
  if [ -x "$ROOT_DIR/.pixi/envs/default/bin/python" ]; then
    PY=("$ROOT_DIR/.pixi/envs/default/bin/python")
  elif command -v pixi &>/dev/null; then
    PY=(pixi run python)
  else
    echo "ERROR: no pixi environment at .pixi/envs/default and no 'pixi' on PATH." >&2
    echo "       Run 'pixi install' from $ROOT_DIR first." >&2
    return 1
  fi
}

# Exact-match session checks. A bare `-t name` prefix-matches (`distill` would
# match `distill-prod`), so the `=` is mandatory and lives only here.
tmux_has()  { tmux has-session -t "=$1" 2>/dev/null; }
tmux_kill() { tmux kill-session -t "=$1" 2>/dev/null || true; }

# tmux_send <target> <command> — run <command> under caffeinate in an existing pane/window.
tmux_send() { tmux send-keys -t "$1" "caffeinate -dims $2" Enter; }

# tmux_start <session> <command> — replace the session with a fresh detached one running <command>.
tmux_start() {
  tmux_kill "$1"
  tmux new-session -d -s "$1" -x 220 -y 50
  tmux_send "$1" "$2"
}
