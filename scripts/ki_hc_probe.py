"""Kernel-iter probe for the Qwen4 hyperconnection Triton kernels (SM80).

Measures candidate launch configs (BLOCK_M/N/K, num_warps, num_stages, split_k, BLOCK_SIZE) for:
  - up_gate_mix : hc_up_gate_mix_triton (M >= 32 on sm80; M=32..8192)
  - down_silu   : hc_down_silu_triton (M <= 32 on sm80)
  - combine_norm: _hc_combine_norm_kernel (all M)
  - gate_mix    : _hc_gate_mix_kernel (only used when up kernel is unsupported; small M)
emits the kernel-iter protocol (KI rows, KI_PAIR rows, #KISUM).

Inputs are real HC weights loaded from the FP8 checkpoint shards (layer 0 + a few layers) and
per-visit inputs taken from a recorded/deterministic distribution (shape = M x 8192 bf16, real
norm weights). Byte-exact compare = bitwise identical bf16 output vs the stock wrapper.

Usage (server, GPU 0 free):
  python ki_hc_probe.py --visit-file visits_hc.txt --proj up_gate_mix --base base \
      --cands a --reps 7 --warmup 2 --batch b01
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import torch
import triton
import triton.language as tl

MODEL_DIR = "/models/Qwen4-35B-A3B-FP8"
_HELPERS = "/data/q4/logs_q4/b15_retnone_mnt16k"  # unused; see weight loader below


@triton.jit(do_not_specialize=["num_tokens"])
def _up_kernel(
    lowrank, weight, xn, output, num_tokens,
    stride_lowrank_m: tl.constexpr, stride_lowrank_k: tl.constexpr,
    stride_weight_n: tl.constexpr, stride_weight_k: tl.constexpr,
    stride_xn_m: tl.constexpr, stride_xn_n: tl.constexpr,
    HIDDEN: tl.constexpr, RANK: tl.constexpr, HC: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    tile = tl.program_id(0)
    num_m = tl.cdiv(num_tokens, BLOCK_M)
    num_h: tl.constexpr = HIDDEN // (BLOCK_N // HC)
    first_m = tile // (GROUP_M * num_h) * GROUP_M
    group_m = tl.minimum(num_m - first_m, GROUP_M)
    in_group = tile % (GROUP_M * num_h)
    tile_m = first_m + in_group % group_m
    tile_h = in_group // group_m

    rows = (tile_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    features = tile_h * (BLOCK_N // HC) + cols % (BLOCK_N // HC)
    gate_cols = cols // (BLOCK_N // HC) * HIDDEN + features
    k = tl.arange(0, BLOCK_K)
    acc = tl.full((BLOCK_M, BLOCK_N), 0, tl.float32)
    for block in range(RANK // BLOCK_K):
        offset = block * BLOCK_K + k
        a = tl.load(lowrank + rows[:, None] * stride_lowrank_m + offset[None, :] * stride_lowrank_k,
                    rows[:, None] < num_tokens, other=0)
        w = tl.load(weight + gate_cols[:, None] * stride_weight_n + offset[None, :] * stride_weight_k)
        acc = tl.dot(a, tl.trans(w), acc)

    gate = tl.sigmoid(acc.to(output.dtype.element_ty).to(tl.float32))
    x = tl.load(xn + rows[:, None] * stride_xn_m + gate_cols[None, :] * stride_xn_n,
                rows[:, None] < num_tokens, other=0).to(tl.float32)
    gate = tl.permute(tl.reshape(gate, (BLOCK_M, HC, BLOCK_N // HC)), (0, 2, 1))
    x = tl.permute(tl.reshape(x, (BLOCK_M, HC, BLOCK_N // HC)), (0, 2, 1))
    g_even, g_odd = tl.split(tl.reshape(gate, (BLOCK_M, BLOCK_N // HC, 2, 2)))
    x_even, x_odd = tl.split(tl.reshape(x, (BLOCK_M, BLOCK_N // HC, 2, 2)))
    g0, g2 = tl.split(g_even)
    g1, g3 = tl.split(g_odd)
    x0, x2 = tl.split(x_even)
    x1, x3 = tl.split(x_odd)
    mixed = tl.fma(g3, x3, tl.fma(g2, x2, tl.fma(g1, x1, g0 * x0))) / HC
    out_cols = tile_h * (BLOCK_N // HC) + tl.arange(0, BLOCK_N // HC)
    tl.store(output + rows[:, None] * HIDDEN + out_cols[None, :], mixed, rows[:, None] < num_tokens)


@triton.jit(do_not_specialize=["num_tokens"])
def _down_partial_kernel(
    x_ptr, w_ptr, ws_ptr, num_tokens, stride_x,
    K: tl.constexpr, K_SPLIT: tl.constexpr, N: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    offs_m = tl.program_id(2) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    pid_k = tl.program_id(1)
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for k in range(pid_k * K_SPLIT, (pid_k + 1) * K_SPLIT, BLOCK_K):
        a = tl.load(x_ptr + offs_m[:, None] * stride_x + (k + offs_k)[None, :],
                    mask=offs_m[:, None] < num_tokens, other=0.0)
        b = tl.load(w_ptr + offs_n[:, None] * K + (k + offs_k)[None, :],
                    mask=offs_n[:, None] < N, other=0.0)
        acc = tl.dot(a, tl.trans(b), acc)
    ws = ws_ptr + (pid_k * num_tokens + offs_m[:, None]) * N + offs_n[None, :]
    tl.store(ws, acc, mask=(offs_m[:, None] < num_tokens) & (offs_n[None, :] < N))


@triton.jit(do_not_specialize=["num_tokens"])
def _down_epilogue_kernel(
    ws_ptr, lowrank_ptr, inj_ptr, num_tokens,
    N: tl.constexpr, RANK: tl.constexpr, HC: tl.constexpr, SPLIT_K: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, triton.next_power_of_2(N))
    acc = tl.zeros(offs.shape, tl.float32)
    for s in tl.static_range(SPLIT_K):
        acc += tl.load(ws_ptr + (s * num_tokens + row) * N + offs, offs < N, 0.0)
    v = acc.to(lowrank_ptr.dtype.element_ty)
    x = v.to(tl.float32) / HC
    tl.store(lowrank_ptr + row * RANK + offs, x * tl.sigmoid(x), offs < RANK)
    tl.store(inj_ptr + row * HC + offs - RANK, v, (offs >= RANK) & (offs < N))


def down_config(num_tokens, n, k, num_sms):
    block_m = min(triton.next_power_of_2(num_tokens), 32)
    block_n, block_k, warps = (16, 128, 2) if num_tokens <= 8 else (32, 64, 4)
    tiles = triton.cdiv(n, block_n) * triton.cdiv(num_tokens, block_m)
    split_k = 1
    while tiles * split_k < 2 * num_sms and split_k < 32 and k % (2 * split_k * block_k) == 0:
        split_k *= 2
    return split_k, block_m, block_n, block_k, warps, 3


def run_down(xn, w_down, rank, hc, split_k=None, block_m=None, block_n=None, block_k=None, warps=None, stages=3):
    num_tokens, K = xn.shape
    n = rank + hc
    d_split, d_bm, d_bn, d_bk, d_w, d_s = down_config(num_tokens, n, K, NUM_SMS)
    split_k = split_k or d_split
    block_m = block_m or d_bm
    block_n = block_n or d_bn
    block_k = block_k or d_bk
    warps = warps or d_w
    ws = xn.new_empty(split_k, num_tokens, n, dtype=torch.float32)
    lowrank = xn.new_empty(num_tokens, rank)
    injection = xn.new_empty(num_tokens, hc)
    grid = (triton.cdiv(n, block_n), split_k, triton.cdiv(num_tokens, block_m))
    _down_partial_kernel[grid](
        xn, w_down, ws, num_tokens, xn.stride(0),
        K=K, K_SPLIT=K // split_k, N=n, BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k,
        num_warps=warps, num_stages=stages)
    _down_epilogue_kernel[(num_tokens,)](
        ws, lowrank, injection, num_tokens, N=n, RANK=rank, HC=hc, SPLIT_K=split_k)
    return lowrank, injection


@triton.jit
def _combine_norm_kernel(
    block_ptr, res_ptr, inj_ptr, w_ptr, out_ptr, y_ptr,
    stride_block, stride_res, stride_inj, stride_out, stride_y,
    HC_DIM: tl.constexpr, HC: tl.constexpr, W_SHARED: tl.constexpr, EPS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    row = (pid // HC).to(tl.int64)
    stream = pid % HC
    offs_inner = tl.arange(0, BLOCK_SIZE)
    mask_inner = offs_inner < HC_DIM
    offs = stream * HC_DIM + offs_inner
    w_offs = offs_inner if W_SHARED else offs
    res = tl.load(res_ptr + row * stride_res + offs, mask_inner, other=0.0)
    inj = tl.load(inj_ptr + row * stride_inj + stream)
    block = tl.load(block_ptr + row * stride_block + offs_inner, mask_inner, other=0.0)
    block = block.to(tl.float32) * (2.0 * tl.sigmoid(inj.to(tl.float32) / HC))
    out = (res.to(tl.float32) + block.to(tl.float32)).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * stride_out + offs, out, mask=mask_inner)
    out = out.to(tl.float32)
    rrms = tl.rsqrt(tl.sum(out * out) / HC_DIM + EPS)
    w = tl.load(w_ptr + w_offs, mask_inner, other=0.0)
    y = out * rrms
    y += y * w.to(tl.float32)
    tl.store(y_ptr + row * stride_y + offs, y, mask_inner)


def run_combine_norm(res, block, inj, w, eps, hc, warps=None):
    N, DIM = res.shape
    hc_dim = DIM // hc
    out = res.new_empty(res.shape)
    y = res.new_empty(res.shape)
    BLOCK_SIZE = triton.next_power_of_2(hc_dim)
    if warps is None:
        warps = 4
        if N <= 128:
            warps = min(max(BLOCK_SIZE // 256, 4), 16 if N <= 64 else 8)
    _combine_norm_kernel[(N * hc,)](
        block, res, inj, w, out, y,
        block.stride(0), res.stride(0), inj.stride(0), out.stride(0), y.stride(0),
        HC_DIM=hc_dim, HC=hc, W_SHARED=(w.numel() == hc_dim), EPS=eps, BLOCK_SIZE=BLOCK_SIZE,
        num_warps=warps)
    return out, y


@triton.jit
def _gate_mix_kernel(x_ptr, g_ptr, y_ptr, stride_x, stride_g, stride_y,
                     DIM: tl.constexpr, HC: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    HC_DIM: tl.constexpr = DIM // HC
    row = tl.program_id(0).to(tl.int64)
    tile_id = tl.program_id(1)
    offs_inner = tile_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs_inner < HC_DIM
    acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for stream in tl.static_range(HC):
        offsets = stream * HC_DIM + offs_inner
        g = tl.load(g_ptr + row * stride_g + offsets, mask, other=0.0)
        x = tl.load(x_ptr + row * stride_x + offsets, mask, other=0.0)
        acc += tl.sigmoid(g.to(tl.float32)) * x.to(tl.float32)
    acc /= HC
    tl.store(y_ptr + row * stride_y + offs_inner, acc, mask)


def run_gate_mix(x, gate, hc, block_size=512, warps=4):
    N, DIM = gate.shape
    HC_DIM = DIM // hc
    out = x.new_empty(N, HC_DIM)
    _gate_mix_kernel[(N, triton.cdiv(HC_DIM, block_size))](
        x, gate, out, x.stride(0), gate.stride(0), out.stride(0), DIM, hc, block_size,
        num_warps=warps)
    return out


NUM_SMS = torch.cuda.get_device_properties(0).multi_processor_count
HC = 4
HIDDEN = 2048
RANK = 256
HYPER = HC * HIDDEN


def load_hc_weights(layer=0):
    import json
    from safetensors import safe_open
    idx = json.load(open(os.path.join(MODEL_DIR, "model.safetensors.index.json")))
    wm = idx["weight_map"]
    pre = f"model.language_model.layers.{layer}.attn_hyper_connection."
    out = {}
    for name in ("input_mix_weight_down.weight", "input_mix_weight_up.weight", "hc_norm.weight"):
        k = pre + name
        with safe_open(os.path.join(MODEL_DIR, wm[k]), framework="pt", device="cpu") as sf:
            out[name] = sf.get_tensor(k).cuda().contiguous()
    return out


def make_inputs(M, seed, w):
    g = torch.Generator(device="cuda").manual_seed(seed)
    xn = torch.randn(M, HYPER, generator=g, device="cuda", dtype=torch.float32).to(torch.bfloat16)
    lowrank = torch.randn(M, RANK, generator=g, device="cuda", dtype=torch.float32).to(torch.bfloat16)
    res = torch.randn(M, HYPER, generator=g, device="cuda", dtype=torch.float32).to(torch.bfloat16)
    block = torch.randn(M, HIDDEN, generator=g, device="cuda", dtype=torch.float32).to(torch.bfloat16)
    inj = torch.randn(M, HC, generator=g, device="cuda", dtype=torch.float32).to(torch.bfloat16)
    gate = torch.randn(M, HYPER, generator=g, device="cuda", dtype=torch.float32).to(torch.bfloat16)
    return dict(xn=xn, lowrank=lowrank, res=res, block=block, inj=inj, gate=gate)


def time_fn(fn, reps, warmup, inner=20):
    """Per-call GPU time via a CUDA graph of `inner` back-to-back launches.

    These kernels run 1-200 us; a Python launch costs ~30 us on this host, so plain
    back-to-back Python launches are host-dispatch bound and events would measure the
    host, not the kernel. Capturing `inner` launches in one graph and replaying it gives
    the device-side steady-state cost per call (the decode path also runs from a graph).
    """
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(inner):
            fn()
    g.replay()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(reps):
        s.record()
        g.replay()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e) * 1000.0 / inner)
    return ts


def bits_equal(a, b):
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


def stats(ts):
    s = sorted(ts)
    n = len(s)
    return {"us": s[n // 2], "lo": s[0], "hi": s[-1],
            "p10": s[max(0, int(0.1 * (n - 1)))], "p90": s[min(n - 1, int(0.9 * (n - 1)))]}


# Candidate arms: name -> kwargs for the projection runner. Registered statically so the
# kernel-iter config can list arm names in candidate_arms.
UP_BASE = dict(bm=64, bn=128, bk=32, warps=4, stages=4, group_m=8)
ARMS = {
    "up_gate_mix": {
        "base": UP_BASE,
        # tile shape on the M (rows) x hidden axis
        "up_m32_n64": dict(bm=32, bn=64, bk=32, warps=4, stages=4, group_m=8),
        "up_m32_n128": dict(bm=32, bn=128, bk=32, warps=4, stages=4, group_m=8),
        "up_m64_n64": dict(bm=64, bn=64, bk=32, warps=4, stages=4, group_m=8),
        "up_m64_n256": dict(bm=64, bn=256, bk=32, warps=8, stages=4, group_m=8),
        "up_m128_n64": dict(bm=128, bn=64, bk=32, warps=4, stages=4, group_m=8),
        "up_m128_n128": dict(bm=128, bn=128, bk=32, warps=8, stages=4, group_m=8),
        "up_k64": dict(bm=64, bn=128, bk=64, warps=4, stages=4, group_m=8),
        "up_k64_w8": dict(bm=64, bn=128, bk=64, warps=8, stages=4, group_m=8),
        "up_w8": dict(bm=64, bn=128, bk=32, warps=8, stages=4, group_m=8),
        "up_s2": dict(bm=64, bn=128, bk=32, warps=4, stages=2, group_m=8),
        "up_s3": dict(bm=64, bn=128, bk=32, warps=4, stages=3, group_m=8),
        "up_s5": dict(bm=64, bn=128, bk=32, warps=4, stages=5, group_m=8),
        "up_g1": dict(bm=64, bn=128, bk=32, warps=4, stages=4, group_m=1),
        "up_g4": dict(bm=64, bn=128, bk=32, warps=4, stages=4, group_m=4),
        "up_g16": dict(bm=64, bn=128, bk=32, warps=4, stages=4, group_m=16),
        "up_m128_n64_s3": dict(bm=128, bn=64, bk=32, warps=4, stages=3, group_m=8),
        "up_m32_n128_s2": dict(bm=32, bn=128, bk=32, warps=4, stages=2, group_m=8),
    },
    "down_silu": {
        # Candidates omit split_k so the dynamic stock split_k (down_config) is kept, which
        # keeps the static_range(SPLIT_K) epilogue sum order identical to base (byte-exact).
        "base": dict(),
        "dn_bn16_bk128_w2": dict(block_n=16, block_k=128, warps=2, stages=3),
        "dn_bn16_bk64_w2": dict(block_n=16, block_k=64, warps=2, stages=3),
        "dn_bn64_bk64_w4": dict(block_n=64, block_k=64, warps=4, stages=3),
        "dn_bk32": dict(block_k=32),
        "dn_bk128": dict(block_k=128),
        "dn_w8": dict(warps=8),
        "dn_w2": dict(warps=2),
        "dn_s2": dict(stages=2),
        "dn_s4": dict(stages=4),
        "dn_s5": dict(stages=5),
        "dn_bm16": dict(block_m=16),
        "dn_s4_w8": dict(stages=4, warps=8),
        # explicit split_k (expected to change fp32 sum order -> exact=0)
        "dn_sk4_bn32": dict(split_k=4, block_m=32, block_n=32, block_k=64, warps=4, stages=3),
        "dn_sk8_bn32": dict(split_k=8, block_m=32, block_n=32, block_k=64, warps=4, stages=3),
        "dn_sk32_bn32": dict(split_k=32, block_m=32, block_n=32, block_k=64, warps=4, stages=3),
    },
    "combine_norm": {
        "base": dict(warps=None),
        "cn_w2": dict(warps=2),
        "cn_w4": dict(warps=4),
        "cn_w8": dict(warps=8),
        "cn_w16": dict(warps=16),
    },
    "gate_mix": {
        "base": dict(block_size=512, warps=4),
        "gm_bs256_w4": dict(block_size=256, warps=4),
        "gm_bs1024_w4": dict(block_size=1024, warps=4),
        "gm_bs2048_w8": dict(block_size=2048, warps=8),
        "gm_bs512_w2": dict(block_size=512, warps=2),
        "gm_bs512_w8": dict(block_size=512, warps=8),
    },
}


def arm_specs(proj, cands):
    reg = ARMS[proj]
    specs = {"base": reg["base"]}
    for c in cands:
        if c not in reg:
            raise SystemExit(f"unknown arm {c} for {proj}; known: {sorted(reg)}")
        specs[c] = reg[c]
    return specs


def run_up(inp, w, bm, bn, bk, warps, stages, group_m=8, out=None):
    xn = inp["xn"]; lowrank = inp["lowrank"]
    w_up = w["input_mix_weight_up.weight"]
    M = xn.shape[0]
    if out is None:
        out = xn.new_empty(M, HIDDEN)
    hd = HIDDEN
    grid = (triton.cdiv(M, bm) * (xn.shape[1] // bn),)
    _up_kernel[grid](
        lowrank, w_up, xn, out, M,
        *lowrank.stride(), *w_up.stride(), *xn.stride(),
        hd, RANK, 4, bm, bn, bk, group_m,
        num_warps=warps, num_stages=stages)
    return out


def make_runner(proj, kwargs, w):
    if proj == "up_gate_mix":
        return lambda inp: run_up(inp, w, kwargs.get("bm", 64), kwargs.get("bn", 128), kwargs.get("bk", 32),
                                  kwargs.get("warps", 4), kwargs.get("stages", 4), kwargs.get("group_m", 8))
    if proj == "down_silu":
        return lambda inp: run_down(inp["xn"], w["input_mix_weight_down.weight"], RANK, HC, **kwargs)
    if proj == "combine_norm":
        return lambda inp: run_combine_norm(inp["res"], inp["block"], inp["inj"],
                                            w["hc_norm.weight"], 1e-6, HC, warps=kwargs.get("warps"))
    if proj == "gate_mix":
        return lambda inp: run_gate_mix(inp["xn"], inp["gate"], HC, kwargs["block_size"], kwargs["warps"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--visit-file", required=True)
    ap.add_argument("--proj", required=True)
    ap.add_argument("--base", default="base")
    ap.add_argument("--cands", default="")
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--batch", default="b01")
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--plan-only", action="store_true")
    args = ap.parse_args()

    visits = [int(x.strip()) for x in open(args.visit_file).read().split() if x.strip()]
    cands = [c.strip() for c in args.cands.replace(";", ",").split(",") if c.strip()] if args.cands else []
    w = load_hc_weights(args.layer)
    specs = arm_specs(args.proj, cands)
    if args.plan_only:
        print("visits", visits, "arms", {k: v for k, v in specs.items()})
        return
    t_start = time.time()
    for vi, M in enumerate(visits):
        inp = make_inputs(M, 1000 + M, w)
        base_fn = make_runner(args.proj, specs["base"], w)
        ref = base_fn(inp)
        torch.cuda.synchronize()
        fns = {arm: make_runner(args.proj, kw, w) for arm, kw in specs.items()}
        # warm both base and every candidate
        for arm, fn in fns.items():
            fn(inp)
        torch.cuda.synchronize()
        # ABBA: base1, candidates..., base2
        b1 = stats(time_fn(lambda: base_fn(inp), args.reps, args.warmup))
        cand_stats = {}
        for arm, fn in fns.items():
            if arm == "base":
                continue
            ts = time_fn(lambda: fn(inp), args.reps, 0)
            outp = fn(inp)
            torch.cuda.synchronize()
            if args.proj in ("up_gate_mix", "gate_mix"):
                exact = int(bits_equal(outp, ref))
            else:
                exact = int(bits_equal(outp[0], ref[0]) and bits_equal(outp[1], ref[1]))
            cand_stats[arm] = (stats(ts), exact)
        b2 = stats(time_fn(lambda: base_fn(inp), args.reps, 0))
        for role, b in (("base1", b1), ("base2", b2)):
            print(f"KI v={vi} L={args.layer} P={args.proj} arm=base us={b['us']:.2f} lo={b['lo']:.2f} "
                  f"hi={b['hi']:.2f} p10={b['p10']:.2f} p90={b['p90']:.2f} exact=1 role={role}")
        for arm, (c, exact) in cand_stats.items():
            print(f"KI v={vi} L={args.layer} P={args.proj} arm={arm} us={c['us']:.2f} lo={c['lo']:.2f} "
                  f"hi={c['hi']:.2f} p10={c['p10']:.2f} p90={c['p90']:.2f} exact={exact} role=cand")
            print(f"KI_PAIR v={vi} L={args.layer} P={args.proj} arm={arm} b={b1['us']:.2f} c={c['us']:.2f}")
    tot = (time.time() - t_start) * 1000
    print(f"#KISUM visits={len(visits)} measured={len(visits)} total_ms={tot:.1f} preempt=0")


if __name__ == "__main__":
    main()
