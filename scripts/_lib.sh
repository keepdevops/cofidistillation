# _lib.sh — shared helpers for the distill scripts. Source it; do not execute.
#   . "$(dirname "${BASH_SOURCE[0]}")/_lib.sh"

# distill_session [suffix] — tmux session name. DISTILL_TMUX_SESSION wins over
# DISTILL_TMUX_PREFIX; every script (start/stop/services/run/gradio) goes through here.
distill_session() {
  local base="${DISTILL_TMUX_SESSION:-${DISTILL_TMUX_PREFIX:-distill}}"
  echo "${base}${1:+-$1}"
}

# Exact-match session checks. A bare `-t name` prefix-matches (`distill` would
# match `distill-prod`), so the `=` is mandatory and lives only here.
tmux_has()  { tmux has-session -t "=$1" 2>/dev/null; }
tmux_kill() { tmux kill-session -t "=$1" 2>/dev/null || true; }
