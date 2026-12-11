#!/usr/bin/env bash
# Launch the web UI (distill.web) on a SPARE port (never :7860), check the page and its fragments, clean up.
#   .claude/skills/verify/drive.sh           # start on :17870, check, stop
#   .claude/skills/verify/drive.sh --keep    # leave it running on :17870 for a browser
# Run from the repo root.
set -u
PY=.pixi/envs/default/bin/python
PORT=17870
keep=0
for a in "$@"; do case $a in --keep) keep=1;; *) echo "usage: $0 [--keep]" >&2; exit 2;; esac; done
LOG=${TMPDIR:-/tmp}/distill-drive; mkdir -p "$LOG"
cleanup() { [ $keep -eq 1 ] || pkill -f "distill.web --port $PORT"; }
trap cleanup EXIT
KMP_DUPLICATE_LIB_OK=TRUE nohup $PY -m distill.web --port $PORT >"$LOG/web.log" 2>&1 &
ok=0
for _ in $(seq 1 60); do curl -sf "localhost:$PORT/" -o "$LOG/web.html" && { ok=1; break; }; sleep 2; done
if [ $ok -ne 1 ]; then echo "FAIL web :$PORT did not serve / in 120s; tail of $LOG/web.log:"; tail -5 "$LOG/web.log"; exit 1; fi
rc=0
grep -q 'hx-post="/run"' "$LOG/web.html" || { echo "FAIL page lacks the run form"; rc=1; }
for frag in job experiments thermal; do
  curl -sf --max-time 20 "localhost:$PORT/$frag" -o /dev/null || { echo "FAIL /$frag did not answer"; rc=1; }
done
curl -sf "localhost:$PORT/static/htmx.min.js" -o /dev/null || { echo "FAIL htmx.min.js not served"; rc=1; }
code=$(curl -s -o /dev/null -w "%{http_code}" -X POST "localhost:$PORT/cancel" -H "Origin: http://evil.example"); [ "$code" = 403 ] || { echo "FAIL cross-origin POST /cancel got $code, expected 403"; rc=1; }
code=$(curl -s -o /dev/null -w "%{http_code}" -H "Host: evil.example:$PORT" "localhost:$PORT/"); [ "$code" = 403 ] || { echo "FAIL spoofed Host got $code, expected 403"; rc=1; }
grep -qi "traceback" "$LOG/web.log" && { echo "FAIL traceback in $LOG/web.log"; rc=1; }
[ $rc -eq 0 ] && echo "OK   web        :$PORT  page, run form, /job /experiments /thermal and htmx served, cross-origin and spoofed-Host requests refused"
[ $keep -eq 1 ] && echo "left running; stop with: pkill -f 'distill.web --port $PORT'"
exit $rc
