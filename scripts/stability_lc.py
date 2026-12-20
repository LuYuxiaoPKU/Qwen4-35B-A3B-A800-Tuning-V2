"""Long-run stability check for the final 256K default (run on the server, loopback 127.0.0.1:8125).

Repeats the 256K warm scenario (240K shared prefix + 12K unique tail x 3 follow-ups, same probe
as EXP-12) for N cycles, and after each cycle records:
  - warm TTFT / decode / hit rate / fresh tokens (from longctx_probe.scenario_lc_warm)
  - GPU memory used (nvidia-smi)
  - /metrics: num_preemptions_total, kv_cache_usage_perc, num_requests_running/waiting
and flags a cycle as degraded if warm TTFT median > --ttft-limit-ms (default 1000), if any
request errored, or if preemptions increased.

Usage (server):
  Q4_HOST=127.0.0.1 /data/q4/.venv-q4/bin/python stability_lc.py \
      --cycles 6 --gap 5 --out /data/q4/bench_q4/results/stability_final_256k.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, "/data/q4/bench_q4/eval/harness")
os.environ.setdefault("Q4_HOST", "127.0.0.1")
import longctx_probe as L  # noqa: E402


def _gpu_mem():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu",
             "--format=csv,noheader,nounits"], text=True, timeout=10)
        parts = [p.strip() for p in out.strip().splitlines()[0].split(",")]
        return {"mem_used_mib": int(parts[0]), "mem_total_mib": int(parts[1]),
                "util_gpu": int(parts[2]), "temp_c": int(parts[3])}
    except Exception as exc:  # pragma: no cover
        return {"error": repr(exc)}


def _metrics_subset():
    out = {}
    try:
        txt = urllib.request.urlopen(f"http://{L.client.DEFAULT_HOST}:{L.client.DEFAULT_PORT}/metrics",
                                     timeout=5).read().decode()
        for line in txt.splitlines():
            if line.startswith("vllm:num_preemptions_total"):
                out["preemptions"] = float(line.rsplit(" ", 1)[1])
            elif line.startswith("vllm:kv_cache_usage_perc"):
                out["kv_cache_usage"] = round(float(line.rsplit(" ", 1)[1]), 4)
            elif line.startswith("vllm:num_requests_running"):
                out["running"] = float(line.rsplit(" ", 1)[1])
            elif line.startswith("vllm:num_requests_waiting{"):
                out["waiting"] = float(line.rsplit(" ", 1)[1])
    except Exception as exc:  # pragma: no cover
        out["error"] = repr(exc)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cycles", type=int, default=6)
    ap.add_argument("--prefixk", type=int, default=240000)
    ap.add_argument("--newk", type=int, default=12000)
    ap.add_argument("--reqs", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=16)
    ap.add_argument("--gap", type=float, default=5.0)
    ap.add_argument("--ttft-limit-ms", type=float, default=1000.0)
    ap.add_argument("--out", default="/data/q4/bench_q4/results/stability_final_256k.jsonl")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    base_preempt = None
    rows = []
    with open(args.out, "a", encoding="utf-8") as f:
        for cyc in range(args.cycles):
            t0 = time.time()
            r = L.scenario_lc_warm(args.prefixk, args.newk, args.reqs, max_tokens=args.max_tokens)
            warm = r.get("warm", [])
            wt = [w.get("ttft_ms") for w in warm if w.get("ttft_ms") is not None]
            dt = [w.get("decode_tps") for w in warm if w.get("decode_tps") is not None]
            hits = [w.get("hit_rate") for w in warm if w.get("hit_rate") is not None]
            errs = [w.get("error") for w in warm if w.get("error")]
            m = _metrics_subset()
            if base_preempt is None and "preemptions" in m:
                base_preempt = m["preemptions"]
            row = {
                "cycle": cyc, "ts": time.strftime("%Y-%m-%d %H:%M:%S"), "elapsed_s": round(time.time() - t0, 1),
                "cold_ttft_ms": r.get("cold", {}).get("ttft_ms"),
                "settle_hit_rate": r.get("settle", {}).get("hit_rate"),
                "settle_ttft_ms": r.get("settle", {}).get("ttft_ms"),
                "warm_ttft_ms": wt, "warm_ttft_median_ms": sorted(wt)[len(wt) // 2] if wt else None,
                "warm_decode_tps": dt, "warm_hit_rate": hits,
                "warm_fresh_tokens": [w.get("fresh_tokens") for w in warm],
                "errors": errs, "metrics": m, "gpu": _gpu_mem(),
            }
            ok = (not errs) and bool(wt) and sorted(wt)[len(wt) // 2] <= args.ttft_limit_ms
            if base_preempt is not None and "preemptions" in m:
                ok = ok and (m["preemptions"] <= base_preempt)
            row["ok"] = ok
            rows.append(row)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(json.dumps({k: row[k] for k in ("cycle", "warm_ttft_ms", "warm_ttft_median_ms",
                                                   "settle_hit_rate", "warm_decode_tps", "metrics", "gpu", "ok")},
                             ensure_ascii=False), flush=True)
            if cyc + 1 < args.cycles:
                time.sleep(args.gap)
    good = [r for r in rows if r["ok"]]
    meds = [r["warm_ttft_median_ms"] for r in good if r["warm_ttft_median_ms"] is not None]
    summary = {"cycles": len(rows), "ok_cycles": len(good),
               "warm_ttft_median_min": min(meds) if meds else None,
               "warm_ttft_median_max": max(meds) if meds else None,
               "first_half_median": sorted(meds)[len(meds) // 2] if meds else None,
               "preemptions_total": rows[-1]["metrics"].get("preemptions") if rows else None}
    print("SUMMARY " + json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
