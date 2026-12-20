#!/usr/bin/env bash
# Server-side sweep driver: for each config line in a list file, restart the Qwen4 server with env,
# wait for health, run bench_probe, save JSON. Usage: bash sweep_driver.sh <listfile> <logfile>
# listfile lines: TAG|ENVVARS|SCENARIOS
LIST="$1"; LOG="$2"
: > "$LOG"
V=/data/q4/.venv-q4/bin/python
H=/data/q4/bench_q4/eval/harness
while IFS='|' read -r TAG ENVS SCEN; do
  [ -z "$TAG" ] && continue
  case "$TAG" in \#*) continue;; esac
  LOGD=/data/q4/logs_q4/$TAG
  echo "=== [$(date '+%T')] START $TAG envs=[$ENVS] scen=[$SCEN]" >> "$LOG"
  rm -f "$LOGD/start.log"
  eval "env $ENVS bash /data/q4/exp_launch.sh $TAG" >> "$LOG" 2>&1
  ok=0
  for i in $(seq 1 120); do
    if grep -q "healthy after" "$LOGD/start.log" 2>/dev/null; then ok=1; break; fi
    if grep -q "process exited\|TIMEOUT" "$LOGD/start.log" 2>/dev/null; then break; fi
    sleep 5
  done
  if [ "$ok" != "1" ]; then
    echo "=== [$(date '+%T')] FAILED-TO-START $TAG" >> "$LOG"
    tail -15 "$LOGD/start.log" | cut -c1-300 >> "$LOG"
    continue
  fi
  echo "=== [$(date '+%T')] HEALTHY $TAG : $(grep 'healthy after' "$LOGD/start.log" | tail -1)" >> "$LOG"
  ( cd /data/q4/bench_q4 && $V exp_facts.py "$LOGD/server.log" "$LOGD/start.log" > "$LOGD/facts.txt" 2>&1; grep -E "arg max_num_seqs|arg speculative|arg max_num_batched|GPU KV cache size|Worker startup|start:" "$LOGD/facts.txt" >> "$LOG" )
  OUT=/data/q4/bench_q4/results/probe_$TAG.json
  ( cd "$H" && Q4_HOST=127.0.0.1 timeout 900 $V bench_probe.py --scenarios "$SCEN" --reps 3 --out "$OUT" 2>&1 | grep -E "^SUMMARY|saved|Error|Traceback" | cut -c1-4000 >> "$LOG" )
  echo "=== [$(date '+%T')] DONE $TAG" >> "$LOG"
done < "$LIST"
echo "=== [$(date '+%T')] SWEEP COMPLETE" >> "$LOG"
