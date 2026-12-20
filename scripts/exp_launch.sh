#!/usr/bin/env bash
# Server-side experiment launcher: restart the Qwen4 vLLM server with env knobs and per-tag log dir.
# Usage: [ENV=VAL ...] bash exp_launch.sh <tag> [extra vllm args...]
# Writes logs to ${LOG_ROOT:-$DIR/logs_q4}/<tag>/{server.log,start.log,launcher.log}
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TAG="$1"; shift
LOGD="${LOG_ROOT:-$DIR/logs_q4}/$TAG"
mkdir -p "$LOGD"
export LOG_DIR="$LOGD"
echo "[exp_launch] tag=$TAG $(date '+%F %T') env: MAXSEQS=${MAXSEQS:-} MTP=${MTP:-} MOE_BACKEND=${MOE_BACKEND:-} KV_DTYPE=${KV_DTYPE:-} GMEM=${GMEM:-} MNT=${MNT:-} SPEC_CONFIG=${SPEC_CONFIG:-} EXTRA_ENV=${EXTRA_ENV:-}"
setsid nohup bash "$DIR/start_q4.sh" "$@" > "$LOGD/start.log" 2>&1 < /dev/null &
echo "[exp_launch] launched"
