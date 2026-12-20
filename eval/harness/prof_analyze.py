"""Analyze torch-profiler Chrome traces from the Qwen4 server (local, offline).

Reads eval/prof/*.trace.json.gz and prints device-time breakdown by kernel family for
decode steps (between 'execute_context_0...' CPU annotations) and prefill steps
('execute_context_1...' annotations).

Usage: python prof_analyze.py eval/prof/p1_c1.trace.json.gz [--top 25] [--kind decode|prefill]
"""
from __future__ import annotations

import argparse
import bisect
import collections
import gzip
import json
import re


def fam(n: str) -> str:
    if "marlin_moe_wna16" in n:
        return "marlin_moe (MoE W8A16)"
    if "skinny_gemm" in n:
        m = re.search(r"_tensorptrbf16gmemalign\d+o(\d+)i64div\d+_tensorptrbf16gmemalign\d+o(\d+)i64div\d+", n)
        return f"skinny_gemm N={m.group(2)} K={m.group(1)}" if m else "skinny_gemm other"
    if "hc_up_gate_mix_small_m" in n:
        return "hc_up_gate_mix_small_m"
    if "hc_up_gate_mix_triton" in n:
        return "hc_up_gate_mix_triton"
    if "gdn_decode_post_conv_mtp" in n:
        return "gdn_decode_post_conv_mtp"
    if "_hc_down_partial" in n:
        return "_hc_down_partial"
    if "_hc_down_silu_epilogue" in n:
        return "_hc_down_silu_epilogue"
    if "_hc_combine_norm" in n:
        return "_hc_combine_norm"
    if "cutlass_80_tensorop_s16816gemm" in n:
        return "cutlass s16816gemm (cublas)"
    if "ampere_bf16_s16816gemm" in n or "ampere_s16816gemm" in n:
        return "ampere s16816gemm (cublas)"
    if "qsa_" in n:
        return "qsa kernels"
    if "gdn_" in n or "delta_rule" in n:
        return "gdn kernels"
    if "moe_sum" in n:
        return "moe_sum"
    if "causal_conv1d" in n:
        return "causal_conv1d_update"
    if "moe_align_block" in n:
        return "moe_align_block"
    if "count_and_sort_expert" in n:
        return "count_and_sort_expert"
    if "act_and_mul" in n:
        return "act_and_mul"
    if "topkGating" in n:
        return "topkGating"
    if "persistent_topk" in n or "argmax" in n or "_rejection" in n or "sampling" in n or "_resample" in n or "logits_stats" in n:
        return "sampling/draft"
    if "Memcpy" in n or "memset" in n or "memcpy" in n:
        return "memcpy/memset"
    if "splitKreduce" in n:
        return "cublas splitKreduce"
    if any(k in n for k in ("elementwise", "FillFunctor", "norm", "index", "gather", "CatArray", "reduce_kernel", "copy_")):
        return "elementwise/norm/gather"
    return "other: " + n[:70]


def analyze(path: str, kind: str, top: int):
    d = json.load(gzip.open(path, "rt", encoding="utf-8"))
    ev = d["traceEvents"]
    kernel_ev = [e for e in ev if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
    steps = sorted(
        [e for e in ev if e.get("cat") == "user_annotation" and e["name"].startswith(f"execute_context_{'0' if kind == 'decode' else '1'}")],
        key=lambda e: e["ts"],
    )
    if not steps:
        print("no steps of kind", kind)
        return
    # drop truncated boundary steps (<50% of median duration)
    durs = sorted(e["dur"] for e in steps)
    med = durs[len(durs) // 2]
    full = [e for e in steps if e["dur"] >= 0.5 * med]
    t0 = full[0]["ts"]
    t1 = max(e["ts"] + e["dur"] for e in full)
    # kernel intervals overlapping the span; clip to [t0,t1]
    ks = sorted([e for e in kernel_ev if e["ts"] + e.get("dur", 0) > t0 and e["ts"] < t1], key=lambda e: e["ts"])
    tot = collections.defaultdict(float)
    cnt = collections.defaultdict(int)
    for e in ks:
        a = max(e["ts"], t0)
        b = min(e["ts"] + e.get("dur", 0), t1)
        f = fam(e["name"])
        tot[f] += b - a
        cnt[f] += 1
    S = sum(tot.values())
    n = len(full)
    print(f"== {path} [{kind}] steps={n} full-span={((t1 - t0) / 1000):.1f}ms  wall/step={(t1 - t0) / 1000 / n:.2f}ms  device-busy/step={S / 1000 / n:.2f}ms  (note: cudagraph replays span the whole graph)")
    for f, t in sorted(tot.items(), key=lambda kv: -kv[1])[:top]:
        print(f"{t / 1000 / n:8.3f} ms/step  {100 * t / S:5.1f}%  {cnt[f] / n:7.1f}/step  {f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--kind", default="decode", choices=["decode", "prefill"])
    ap.add_argument("--top", type=int, default=25)
    a = ap.parse_args()
    analyze(a.trace, a.kind, a.top)


if __name__ == "__main__":
    main()
