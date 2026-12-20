#!/usr/bin/env bash
# Recommended deployment — Qwen4-35B-A3B-FP8 @ A800 80GB (sm80), lossless 256K default.
# Recipe b15_retnone_mnt16k (tag final_256k): KV 1,292,980 tokens (4.93x @ 262,144),
# warm TTFT ~919 ms @ 240K prefix / ~95% hit; see docs/rollback.md §0.
#
# Usage: bash deploy_final_256k.sh [extra vllm args...]
#   Runs next to exp_launch.sh / start_q4.sh / serve_q4.sh
#   (server: /data/q4; repo copies in scripts/ use placeholder paths).
#   TAG=<name> overrides the log dir logs_q4/<name>; any env knob can be overridden
#   from the caller (MAXSEQS GMEM MOE_BACKEND MAXLEN MNT SPEC_CONFIG EXTRA_ARGS
#   PORT API_KEY ...). DEPLOY_WAIT_S=0 skips waiting for /health.
set -uo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TAG="${TAG:-final_256k}"
DEPLOY_WAIT_S="${DEPLOY_WAIT_S:-600}"

export MAXSEQS="${MAXSEQS:-64}"
export GMEM="${GMEM:-0.93}"
export MOE_BACKEND="${MOE_BACKEND:-humming}"
export MAXLEN="${MAXLEN:-262144}"
export MNT="${MNT:-16384}"
if [ -z "${SPEC_CONFIG:-}" ]; then
  SPEC_CONFIG='{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true,"draft_lm_head_quantization":"nvfp4_weight_only"}'
fi
export SPEC_CONFIG
if [ -z "${EXTRA_ARGS:-}" ]; then
  EXTRA_ARGS='--prefix-match-unit 64 --per-request-spec-decode-metrics summary --prefix-cache-retention-interval None --reasoning-effort-map {"medium":"high"} --enable-prompt-tokens-details'
fi
export EXTRA_ARGS

START_LOG="${LOG_ROOT:-$DIR/logs_q4}/$TAG/start.log"
echo "[deploy_final_256k] dir=$DIR tag=$TAG MAXSEQS=$MAXSEQS GMEM=$GMEM MOE_BACKEND=$MOE_BACKEND MAXLEN=$MAXLEN MNT=$MNT"
echo "[deploy_final_256k] SPEC_CONFIG=$SPEC_CONFIG"
echo "[deploy_final_256k] EXTRA_ARGS=$EXTRA_ARGS"
echo "[deploy_final_256k] start_log=$START_LOG"
if [ "${DRY_RUN:-0}" = "1" ]; then
  echo "[deploy_final_256k] DRY_RUN=1 — not launching"
  for f in exp_launch.sh start_q4.sh serve_q4.sh; do
    [ -f "$DIR/$f" ] || { echo "[deploy_final_256k] MISSING $DIR/$f" >&2; exit 1; }
  done
  echo "[deploy_final_256k] scripts present: exp_launch.sh start_q4.sh serve_q4.sh"
  exit 0
fi
rm -f "$START_LOG"
bash "$DIR/exp_launch.sh" "$TAG" "$@"
if [ "$DEPLOY_WAIT_S" = "0" ]; then
  exit 0
fi

sleep 1
t0=$(date +%s)
while :; do
  if grep -q "\[start_q4\] healthy after" "$START_LOG" 2>/dev/null; then
    grep "\[start_q4\] healthy after" "$START_LOG" | tail -1
    exit 0
  fi
  if grep -qE "\[start_q4\] (process exited before ready|TIMEOUT)" "$START_LOG" 2>/dev/null; then
    echo "[deploy_final_256k] FAILED — $START_LOG:" >&2
    tail -40 "$START_LOG" >&2
    exit 1
  fi
  if [ $(( $(date +%s) - t0 )) -gt "$DEPLOY_WAIT_S" ]; then
    echo "[deploy_final_256k] wait timeout ${DEPLOY_WAIT_S}s — check $START_LOG" >&2
    exit 2
  fi
  sleep 3
done
