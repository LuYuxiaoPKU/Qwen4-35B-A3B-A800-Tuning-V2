#!/usr/bin/env bash
# Qwen4-35B-A3B-FP8 on A800 80GB (sm80) — smoke / baseline launcher
# Usage: bash serve_q4.sh [extra vllm args...]
# Env overrides: VENV, MODEL, PORT, MAXLEN, GMEM, MAXSEQS, MNT, KV_DTYPE, IDX_DTYPE, LANGUAGE_ONLY, MTP, MOE_BACKEND
set -o pipefail

VENV="${VENV:-/data/q4/.venv-q4}"
MODEL="${MODEL:-/models/Qwen4-35B-A3B-FP8}"
PORT="${PORT:-8125}"
HOST="${HOST:-0.0.0.0}"
SERVED="${SERVED:-qwen4-35b-a3b}"
API_KEY="${API_KEY:-sk-q4-CHANGE_ME}"
LOG_DIR="${LOG_DIR:-/data/q4/logs_q4}"
MAXLEN="${MAXLEN:-32768}"
GMEM="${GMEM:-0.85}"
MAXSEQS="${MAXSEQS:-4}"
MNT="${MNT:-8192}"
KV_DTYPE="${KV_DTYPE:-auto}"          # auto(=bf16 lossless) | fp8 | fp8_e4m3
IDX_DTYPE="${IDX_DTYPE:-bf16}"        # bf16 only on sm80 (fp8 needs SM89+)
LANGUAGE_ONLY="${LANGUAGE_ONLY:-1}"
MTP="${MTP:-0}"                        # 1 => official MTP nst=3 config
MOE_BACKEND="${MOE_BACKEND:-auto}"     # auto | triton | deep_gemm | ...
SPEC_CONFIG="${SPEC_CONFIG:-}"         # explicit --speculative-config JSON (overrides MTP=1 default)

mkdir -p "$LOG_DIR"

# --- env (mirrors Qwen3.8 serve script, new venv) ---
export VIRTUAL_ENV="$VENV"
SITE="$("$VENV/bin/python" -c 'import sysconfig;print(sysconfig.get_paths()["purelib"])')"
export PATH="$VENV/bin:$PATH"
for cud in "$SITE/nvidia/cu13" "$SITE/nvidia/cu12"; do
  if [ -d "$cud" ]; then
    export CUDA_HOME="$cud"
    export PATH="$cud/bin:$PATH"
    export LIBRARY_PATH="$cud/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
    export LD_LIBRARY_PATH="$cud/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    ( cd "$cud/lib" 2>/dev/null && for f in *.so.*; do b=$(echo "$f" | sed -E 's/\.so\..*/.so/'); [ -e "$b" ] || ln -sf "$f" "$b" 2>/dev/null; done ) || true
    break
  fi
done
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-/data/q4/vllm_cache}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-1800}"

ARGS=(
  --host "$HOST" --port "$PORT"
  --tensor-parallel-size 1
  --max-model-len "$MAXLEN"
  --gpu-memory-utilization "$GMEM"
  --max-num-seqs "$MAXSEQS"
  --max-num-batched-tokens "$MNT"
  --enable-prefix-caching
  --trust-remote-code
  --served-model-name "$SERVED"
  --api-key "$API_KEY"
  --kv-cache-dtype "$KV_DTYPE"
  --attention-config.indexer_kv_dtype "$IDX_DTYPE"
  --moe-backend "$MOE_BACKEND"
  --reasoning-parser qwen4
  --enable-auto-tool-choice --tool-call-parser qwen4
)
[ "$LANGUAGE_ONLY" = "1" ] && ARGS+=(--language-model-only)
if [ -n "$SPEC_CONFIG" ]; then
  ARGS+=(--speculative-config "$SPEC_CONFIG")
elif [ "$MTP" = "1" ]; then
  ARGS+=(--speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}')
fi
# optional: extra env for the server process (space separated KEY=VAL ...)
if [ -n "${EXTRA_ENV:-}" ]; then
  for kv in $EXTRA_ENV; do export "$kv"; done
fi
# optional: extra vllm CLI args (EXTRA_ARGS is word-split; keep JSON args in SPEC_CONFIG)
if [ -n "${EXTRA_ARGS:-}" ]; then
  for a in $EXTRA_ARGS; do ARGS+=("$a"); done
fi

LOG="$LOG_DIR/server.log"
echo "[serve_q4] log=$LOG"
echo "[serve_q4] venv=$VENV model=$MODEL port=$PORT maxlen=$MAXLEN kv=$KV_DTYPE idx=$IDX_DTYPE moe=$MOE_BACKEND mtp=$MTP"
exec "$VENV/bin/vllm" serve "$MODEL" "${ARGS[@]}" "$@" >> "$LOG" 2>&1
