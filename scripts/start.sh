#!/usr/bin/env bash
#
# start.sh — Start distill background services (watchdog + dashboard) in a tmux
# session under caffeinate. Alias for `services.sh start`; all flags pass through.
#
# Usage:
#   ./scripts/start.sh               # watchdog + dashboard
#   ./scripts/start.sh --monitor     # also start the thermal monitor
#   ./scripts/start.sh --eval        # eval UI instead of dashboard
#
# Attach with: tmux attach -t distill     Stop with: ./scripts/stop.sh

exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/services.sh" start "$@"
