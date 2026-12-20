#!/usr/bin/env bash
# Start the Qwen4 vLLM server in the background (detached), record PID, wait for /health.
# Usage: bash start_q4.sh [extra serve_q4.sh env assignments already exported] [-- extra vllm args...]
# Env: same as serve_q4.sh (VENV, MODEL, PORT, LOG_DIR, KV_DTYPE, IDX_DTYPE, MAXLEN, GMEM, MAXSEQS, MNT, MTP, MOE_BACKEND, LANGUAGE_ONLY)
#      WAIT_S (default 1500)
set -o pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PORT="${PORT:-8125}"
LOG_DIR="${LOG_DIR:-$DIR/logs_q4}"
WAIT_S="${WAIT_S:-1500}"
LOG="$LOG_DIR/server.log"
PIDFILE="$LOG_DIR/server.pid"

mkdir -p "$LOG_DIR"
# Stop any previous server tracked by pidfile or listening on PORT
if [ -f "$PIDFILE" ]; then
  old=$(cat "$PIDFILE" 2>/dev/null)
  if [ -n "$old" ] && kill -0 "$old" 2>/dev/null; then kill "$old" 2>/dev/null; sleep 2; fi
  rm -f "$PIDFILE"
fi
pkill -f "vllm serve .*--port $PORT" 2>/dev/null && sleep 2
: > "$LOG"

# Export all serve_q4.sh knobs so child sees them
export PORT LOG_DIR
setsid nohup bash "$DIR/serve_q4.sh" "$@" </dev/null >> "$LOG_DIR/launcher.log" 2>&1 &
LPID=$!
sleep 4
# find the real vllm pid (child of launcher or the exec'ed process)
VPID=$(pgrep -f "vllm serve .*--port $PORT" | head -1)
if [ -z "$VPID" ]; then
  # exec replaces bash with python, so pgrep for the python module
  VPID=$(pgrep -f "vllm.*serve.*--port $PORT" | head -1)
fi
echo "${VPID:-$LPID}" > "$PIDFILE"
echo "[start_q4] launcher=$LPID vllm=${VPID:-?} log=$LOG"

# Wait for /health
PYB="${VENV:-}/bin/python"
if [ ! -x "$PYB" ]; then
  if [ -x "$DIR/.venv-q4/bin/python" ]; then
    PYB="$DIR/.venv-q4/bin/python"
  elif [ -x "/data/q4/.venv-q4/bin/python" ]; then
    PYB="/data/q4/.venv-q4/bin/python"
  else
    PYB="$(command -v python3 || command -v python)"
  fi
fi
t0=$(date +%s)
while :; do
  if "$PYB" - "$PORT" <<'PY' 2>/dev/null
import sys, urllib.request
try:
    r = urllib.request.urlopen(f"http://127.0.0.1:{sys.argv[1]}/health", timeout=3)
    sys.exit(0 if r.status == 200 else 1)
except Exception:
    sys.exit(1)
PY
  then
    echo "[start_q4] healthy after $(( $(date +%s) - t0 ))s"
    exit 0
  fi
  if ! pgrep -f "vllm serve .*--port $PORT" >/dev/null && ! kill -0 "$LPID" 2>/dev/null; then
    echo "[start_q4] process exited before ready"
    tail -60 "$LOG"
    exit 1
  fi
  if [ $(( $(date +%s) - t0 )) -gt "$WAIT_S" ]; then
    echo "[start_q4] TIMEOUT after ${WAIT_S}s"
    tail -40 "$LOG"
    exit 2
  fi
  sleep 5
done
