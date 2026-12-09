#!/usr/bin/env bash
# stop.sh — Graceful shutdown for distill services.
#
# Stops everything distill owns: training runs, background daemons, web UIs,
# native binaries, PID-file entries, distill's own caffeinate holds, and the
# distill tmux sessions. Graceful by default (SIGTERM -> wait -> SIGKILL).
#
# Deliberately NOT stopped:
#   - llama-server (ports 8080-8090) — owned by the Matrix Swarm, not distill.
#   - caffeinate processes that are not distill's (see _stop_caffeinate).
#
# Usage:
#   ./scripts/stop.sh                # graceful, 15s timeout
#   ./scripts/stop.sh --force        # straight to SIGKILL
#   ./scripts/stop.sh --timeout=30   # tune the grace period
#   ./scripts/stop.sh --dry-run      # list matches, signal nothing
#
# Exit: 0 all down (incl. no-op) | 1 something survived SIGKILL | 2 bad usage

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
PID_FILE="$ROOT_DIR/.distill.pids"
. "$SCRIPT_DIR/_lib.sh"

FORCE=false
DRY_RUN=false
TIMEOUT=15

usage() {
  cat <<EOF
Usage: $(basename "$0") [--force] [--timeout=SECONDS] [--dry-run] [--help]

  --force            skip SIGTERM, send SIGKILL immediately
  --timeout=SECONDS  grace period before SIGKILL (default: 15)
  --dry-run          list what would be stopped, signal nothing
  --help             show this message

Never touches llama-server or non-distill caffeinate processes.
EOF
}

for arg in "$@"; do
  case "$arg" in
    --force)      FORCE=true ;;
    --dry-run)    DRY_RUN=true ;;
    --timeout=*)  TIMEOUT="${arg#*=}" ;;
    -h|--help)    usage; exit 0 ;;
    *)            echo "Error: unrecognised option '$arg'" >&2; usage >&2; exit 2 ;;
  esac
done

if ! [[ "$TIMEOUT" =~ ^[0-9]+$ ]]; then
  echo "Error: --timeout must be a non-negative integer (got '$TIMEOUT')" >&2
  exit 2
fi
# --dry-run wins over --force: nothing is signalled.
$DRY_RUN && FORCE=false

N_STOPPED=0; N_FORCED=0; N_SURVIVED=0; N_MATCHED=0; N_TMUX=0

# ── self-exclusion ───────────────────────────────────────────────────────────
# This script's own path contains "distill", so its pgrep matches would include
# itself, its children, and its parent shell. Filter those out everywhere.
SELF_PGID="$(ps -o pgid= -p $$ 2>/dev/null | tr -d ' ')"

# Alive = exists and is not a zombie. A SIGKILLed child whose parent has not
# reaped it yet still answers kill -0, which would be a false "survived".
_alive() {
  local st
  st="$(ps -o stat= -p "$1" 2>/dev/null | tr -d ' ')"
  [ -n "$st" ] && [[ "$st" != Z* ]]
}

_is_self() {
  local pid="$1" pgid
  [ "$pid" = "$$" ] && return 0
  [ "$pid" = "$PPID" ] && return 0
  pgid="$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' ')"
  [ -n "$pgid" ] && [ -n "$SELF_PGID" ] && [ "$pgid" = "$SELF_PGID" ] && return 0
  return 1
}

# Ownership guard: only signal processes that belong to this checkout.
#  - native binaries are matched by their full path under ROOT_DIR/cpp/build;
#  - everything else must be one of the interpreters/wrappers we launch under
#    (python, pixi, caffeinate, a shell) AND have ROOT_DIR as cwd or in argv.
# An allowlist, so an editor/pager/grep that merely mentions a module name is
# never matched, whatever it is.
_is_distill() {
  local pid="$1" cmd exe cwd
  cmd="$(ps -o command= -p "$pid" 2>/dev/null)"
  [ -z "$cmd" ] && return 1
  case "$cmd" in "$ROOT_DIR"/cpp/build/*) return 0 ;; esac
  exe="${cmd%% *}"; exe="${exe##*/}"
  case "$exe" in
    python*|Python*|pixi|caffeinate|bash|sh|zsh) ;;
    *) return 1 ;;
  esac
  case "$cmd" in *"$ROOT_DIR"*) return 0 ;; esac
  cwd="$(lsof -a -d cwd -p "$pid" -Fn 2>/dev/null | sed -n 's/^n//p' | head -1)"
  case "$cwd" in "$ROOT_DIR"|"$ROOT_DIR"/*) return 0 ;; esac
  return 1
}

# ── batch collection ─────────────────────────────────────────────────────────
BATCH_PIDS=(); BATCH_NAMES=(); BATCH_SEEN=" "

_collect() {  # _collect <pattern> <label>
  local pattern="$1" label="$2" pid
  for pid in $(pgrep -f "$pattern" 2>/dev/null); do
    case "$BATCH_SEEN" in *" $pid "*) continue ;; esac
    _is_self "$pid" && continue
    _is_distill "$pid" || continue
    BATCH_SEEN="$BATCH_SEEN$pid "
    BATCH_PIDS+=("$pid"); BATCH_NAMES+=("$label")
  done
}

_collect_pid() {  # _collect_pid <pid> <label> — for the PID file
  local pid="$1" label="$2"
  _alive "$pid" || return 0
  case "$BATCH_SEEN" in *" $pid "*) return 0 ;; esac
  _is_self "$pid" && return 0
  # Stale pidfile entries may point at a recycled, unrelated PID.
  if ! _is_distill "$pid"; then
    printf '    [skip]    pid %s [%s] is not a distill process (stale pidfile?)\n' "$pid" "$label" >&2
    return 0
  fi
  BATCH_SEEN="$BATCH_SEEN$pid "
  BATCH_PIDS+=("$pid"); BATCH_NAMES+=("$label")
}

# ── signal sequence ──────────────────────────────────────────────────────────
# SIGTERM everything in the batch, poll until timeout, SIGKILL the stragglers.
_stop_batch() {
  local n=${#BATCH_PIDS[@]} i pid name waited alive
  [ "$n" -eq 0 ] && { BATCH_PIDS=(); BATCH_NAMES=(); return 0; }

  if $DRY_RUN; then
    for ((i = 0; i < n; i++)); do
      printf '    [dry-run] %s (pid %s)\n' "${BATCH_NAMES[$i]}" "${BATCH_PIDS[$i]}"
      N_MATCHED=$((N_MATCHED + 1))
    done
    BATCH_PIDS=(); BATCH_NAMES=(); return 0
  fi

  if ! $FORCE; then
    for ((i = 0; i < n; i++)); do
      pid="${BATCH_PIDS[$i]}"; name="${BATCH_NAMES[$i]}"
      _alive "$pid" || continue
      # Fail loudly: a live PID that refuses SIGTERM is reported, not swallowed.
      kill -TERM "$pid" 2>/dev/null \
        || printf '    [error]   %s (pid %s): SIGTERM failed\n' "$name" "$pid" >&2
    done

    waited=0
    while [ "$waited" -lt "$((TIMEOUT * 2))" ]; do
      alive=0
      for ((i = 0; i < n; i++)); do
        _alive "${BATCH_PIDS[$i]}" && { alive=1; break; }
      done
      [ "$alive" -eq 0 ] && break
      sleep 0.5
      waited=$((waited + 1))
    done
  fi

  for ((i = 0; i < n; i++)); do
    pid="${BATCH_PIDS[$i]}"; name="${BATCH_NAMES[$i]}"
    if ! _alive "$pid"; then
      printf '    [stopped] %s (pid %s)\n' "$name" "$pid"
      N_STOPPED=$((N_STOPPED + 1))
      continue
    fi
    kill -KILL "$pid" 2>/dev/null \
      || printf '    [error]   %s (pid %s): SIGKILL failed\n' "$name" "$pid" >&2
    sleep 0.5
    if _alive "$pid"; then
      printf '    [alive]   %s (pid %s) survived SIGKILL\n' "$name" "$pid" >&2
      N_SURVIVED=$((N_SURVIVED + 1))
    else
      printf '    [forced]  %s (pid %s)\n' "$name" "$pid"
      N_FORCED=$((N_FORCED + 1))
    fi
  done

  BATCH_PIDS=(); BATCH_NAMES=()
}

# ── caffeinate ───────────────────────────────────────────────────────────────
# Only distill's own holds: any caffeinate whose argv names the distill root
# (start.sh / services.sh / gradio.sh), plus the exact form run.sh backgrounds.
# Every other caffeinate on this machine is left alone and not reported.
_collect_caffeinate() {
  local pid cmd
  for pid in $(pgrep -x caffeinate 2>/dev/null); do
    _is_self "$pid" && continue
    cmd="$(ps -o command= -p "$pid" 2>/dev/null)"
    [ -z "$cmd" ] && continue
    case "$cmd" in
      *"$ROOT_DIR"*)            _collect_pid "$pid" "caffeinate (distill)" ;;
      "caffeinate -i sleep 360000") _collect_pid "$pid" "caffeinate (run.sh)" ;;
    esac
  done
}

# ── run ──────────────────────────────────────────────────────────────────────
echo "==> Stopping distill services..."

# Group 1: training. First, so the watchdog does not see a dying run and restart it.
_collect "distill_minillm"        "distill_minillm"
_collect "distill_forward"        "distill_forward"
_collect "distill_mlx"            "distill_mlx"
_collect "run_distillation_agent" "run_distillation_agent"
_stop_batch

# Group 2: background daemons.
_collect "training_watchdog"      "training_watchdog"
_collect "monitor_cpu_gpu_temp"   "monitor_cpu_gpu_temp"
_collect "distill\.compute\.monitoring"    "distill.compute.monitoring"
_collect "chaos_monkey"           "chaos_monkey"
_stop_batch

# Group 3: web UIs.
_collect "distill\.ui\.dashboard" "distill.ui.dashboard"
_collect "dashboard\.py"          "dashboard.py"
_collect "distill\.eval_gradio"   "distill.eval_gradio"
_collect "distill\.ui\.launch"     "distill.ui.launch"
_stop_batch

# Group 4: native binaries.
_collect "cpp/build/watchdog"     "cpp watchdog"
_collect "cpp/build/distill"      "cpp distill"
_stop_batch

# PID file: "<pid> <name>" per line.
if [ -f "$PID_FILE" ]; then
  while IFS= read -r line; do
    [ -z "$line" ] && continue
    pid="${line%% *}"
    name="${line#* }"
    [ "$name" = "$line" ] && name="pidfile"
    [[ "$pid" =~ ^[0-9]+$ ]] || { echo "    [skip]    malformed pidfile line: $line" >&2; continue; }
    _collect_pid "$pid" "$name (pidfile)"
  done < "$PID_FILE"
  _stop_batch
  $DRY_RUN || rm -f "$PID_FILE" || echo "    [error]   could not remove $PID_FILE" >&2
fi

_collect_caffeinate
_stop_batch

# tmux sessions last — the processes inside them are already down.
if command -v tmux >/dev/null 2>&1; then
  _PFX="$(distill_session)"
  for sess in "$_PFX" "${_PFX}-phase2" "${_PFX}-export" "${_PFX}-download" \
              "${_PFX}-thermal" "${_PFX}-prod"; do
    tmux_has "$sess" || continue
    if $DRY_RUN; then
      printf '    [dry-run] tmux session: %s\n' "$sess"
      N_MATCHED=$((N_MATCHED + 1))
    elif tmux kill-session -t "=$sess" 2>/dev/null; then
      printf '    [tmux]    killed session: %s\n' "$sess"
      N_TMUX=$((N_TMUX + 1))
    else
      printf '    [error]   tmux session %s: kill-session failed\n' "$sess" >&2
      N_SURVIVED=$((N_SURVIVED + 1))
    fi
  done
fi

# ── summary ──────────────────────────────────────────────────────────────────
if $DRY_RUN; then
  [ "$N_MATCHED" -eq 0 ] && echo "Nothing running." \
    || echo "==> $N_MATCHED would be stopped (dry run, nothing signalled)."
  exit 0
fi

if [ $((N_STOPPED + N_FORCED + N_SURVIVED + N_TMUX)) -eq 0 ]; then
  echo "Nothing running."
  exit 0
fi

echo "==> $N_STOPPED stopped, $N_FORCED forced, $N_SURVIVED still running, $N_TMUX tmux session(s) killed."
[ "$N_SURVIVED" -gt 0 ] && exit 1
exit 0
