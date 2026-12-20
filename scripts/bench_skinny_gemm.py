"""Microbenchmark SM80 skinny-GEMM plan candidates for Qwen4-35B-A3B TP1 linear shapes.

Run on the server with the vllm venv python (needs CUDA + cuteDSL):
  /data/q4/.venv-q4/bin/python bench_skinny_gemm.py --out /data/q4/bench_q4/results/skinny_micro.json

For each (N, K, M) shape it measures, with CUDA events on the current stream:
  - cuBLAS baseline: torch.nn.functional.linear(x, weight)
  - each candidate SkinnyGemmConfig (compiled via the installed vllm skinny_gemm)
and checks numerical agreement with cuBLAS.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import time

import torch
import torch.nn.functional as F
from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm import (
    SkinnyGemmConfig as S,
    shape_dynamic_skinny_gemm,
)


def time_op(fn, iters=40, warmup=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return st.median(times), min(times)


def shapes():
    # (N, K): candidates per M. Names from low_latency_gemm.py comments.
    return [
        ("lm_head", 248320, 2048, [4, 5, 6]),
        ("out_proj", 2048, 4096, [3, 4, 5, 6]),
        ("qkv_proj+index_qk", 9856, 2048, [8, 12, 16]),
        ("in_proj_qkvz", 12288, 2048, [8, 12, 16]),
        ("mtp.fc", 2048, 2048, [8, 12, 16]),
        ("shared_down", 2048, 512, [8, 12, 16]),
        ("hc_down", 256, 8192, [6, 8, 12, 16]),
        ("router", 256, 2048, [8, 12, 16]),
        ("in_proj_ba", 64, 2048, [12, 16]),
        ("shared_gate_up", 1024, 2048, [12, 16]),
        ("shared_gate", 1, 2048, [12, 16]),
    ]


def candidates(m: int, n: int, k: int):
    out = []
    # static_k must be K; k must be divisible by block_size * vector_width
    for block in (32, 64, 128, 256):
        for opb in (1, 2):
            for ku in (2,):
                for vw in (4,):
                    if k % (block * vw) != 0:
                        continue
                    if k < 2 * block * vw:  # _PREFETCH_TILES=2 needs >= 2 tiles
                        continue
                    if n % opb != 0:
                        continue
                    out.append(S(m, block, opb, k_unroll=ku, vector_width=vw, static_k=k))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--only", default=None, help="comma list of shape names")
    args = ap.parse_args()

    torch.manual_seed(0)
    results = {}
    only = set(args.only.split(",")) if args.only else None
    for name, n, k, ms in shapes():
        if only and name not in only:
            continue
        w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.02
        for m in ms:
            x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
            ref = F.linear(x, w)
            base_med, base_min = time_op(lambda: F.linear(x, w), args.iters)
            row = {"shape": [n, k], "M": m, "cublas_ms": round(base_med, 4),
                   "cublas_min_ms": round(base_min, 4), "configs": []}
            print(f"[{name}] N={n} K={k} M={m} cublas={base_med*1000:.1f}us (min {base_min*1000:.1f})", flush=True)
            for cfg in candidates(m, n, k):
                try:
                    t0 = time.perf_counter()
                    out = shape_dynamic_skinny_gemm(x, w, cfg)
                    torch.cuda.synchronize()
                    compile_s = time.perf_counter() - t0
                    if out.shape != ref.shape:
                        raise RuntimeError(f"shape mismatch {out.shape} vs {ref.shape}")
                    diff = (out.float() - ref.float()).abs().max().item()
                    med, mn = time_op(lambda: shape_dynamic_skinny_gemm(x, w, cfg), args.iters)
                    rec = {"cfg": f"S({cfg.num_rows},{cfg.block_size},{cfg.outputs_per_block},ku={cfg.k_unroll},vw={cfg.vector_width})",
                           "med_ms": round(med, 4), "min_ms": round(mn, 4),
                           "speedup_vs_cublas": round(base_med / med, 3) if med > 0 else None,
                           "max_abs_diff": round(diff, 5), "first_call_s": round(compile_s, 2)}
                    print("   ", rec, flush=True)
                    row["configs"].append(rec)
                except Exception as e:  # noqa: BLE001
                    print(f"    cfg {cfg} FAILED: {type(e).__name__}: {str(e)[:200]}", flush=True)
                    row["configs"].append({"cfg": str(cfg), "error": f"{type(e).__name__}: {str(e)[:200]}"})
            results[f"{name}|{n}|{k}|{m}"] = row
        del w
        torch.cuda.empty_cache()
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=1)
        print("saved", args.out)


if __name__ == "__main__":
    main()
