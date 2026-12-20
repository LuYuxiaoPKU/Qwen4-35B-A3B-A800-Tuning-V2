"""Offline feasibility probe for an rk4v4-style 4-bit KV layout on the QSA full-attention layers.

Runtime KV (10 full-attention layers, head_dim 256, 2 kv heads, bf16) is 20 KiB/token = ~88% of the
KV pool byte budget (see docs/vram-budget.md). rk4v4 packs K (rotated, G64 Lloyd-Max 4-bit +
fp16 group scale, 4.25 bits/value) and V (G32 absmax symmetric INT4 + fp16 group scale, 4.5
bits/value) into 4.375 bits/value = 560 B/token/layer.

This probe does NOT touch vLLM. It measures, with torch on GPU:
  1. reconstruction error (K, V), QK-logit error, and attention-output error vs a bf16 reference,
     for rk4v4 and for calibration points fp8-e4m3 KV and plain G64 absmax INT4 K;
  2. the exact KV-pool capacity math at the measured config (block 1088, 1312 blocks, 30.89 GiB).

Codebook (rk4v4):
  thresholds  T = [0.25825, 0.52245, 0.79960, 1.09930, 1.43715, 1.84355, 2.40080] * group RMS
  levels      L = [0.1284, 0.3881, 0.6568, 0.9424, 1.2562, 1.6181, 2.0690, 2.7326] * group RMS
  index = (sign << 3) | m  (m = count of thresholds below |x|)
  INT8 unfold magnitudes {6,18,31,44,58,75,96,127} (kernel epilogue LUT, not needed for float sim)
"""
from __future__ import annotations

import argparse
import json
import math

import torch

LEVELS = [0.1284, 0.3881, 0.6568, 0.9424, 1.2562, 1.6181, 2.0690, 2.7326]
THRESH = [0.25825, 0.52245, 0.79960, 1.09930, 1.43715, 1.84355, 2.40080]

HEAD_DIM = 256
NUM_KV_HEADS = 2
NUM_Q_HEADS = 16
N_LAYERS = 10
GROUP_K = 64
GROUP_V = 32


def hadamard(n: int, device) -> torch.Tensor:
    h = torch.tensor([[1.0]], device=device, dtype=torch.float32)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return (h / math.sqrt(n))


def bf16(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16).float()


def k_encode(x: torch.Tensor, H: torch.Tensor):
    """x: [..., 256] float (bf16-rounded input) -> rotated-domain recon, unrotated recon, idx."""
    xr = x @ H.T
    g = xr.reshape(*xr.shape[:-1], HEAD_DIM // GROUP_K, GROUP_K)
    rms = g.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-8)
    rms_h = rms.to(torch.float16).float()
    z = g / rms_h
    sign = z < 0
    a = z.abs()
    T = torch.tensor(THRESH, device=x.device)
    m = (a.unsqueeze(-1) > T).sum(-1)
    L = torch.tensor(LEVELS, device=x.device)
    mag = L[m]
    rec_r = (torch.where(sign, -mag, mag) * rms_h).reshape(*xr.shape)
    idx = ((sign.to(torch.uint8) << 3) | m.to(torch.uint8)).reshape(*xr.shape)
    rec = rec_r @ H
    return rec, rec_r, idx


def k_encode_naive(x: torch.Tensor, group: int = GROUP_K):
    g = x.reshape(*x.shape[:-1], HEAD_DIM // group, group)
    scale = (g.abs().amax(-1, keepdim=True) / 7.0).clamp_min(1e-8)
    q = torch.clamp(torch.round(g / scale), -7, 7)
    rec = (q * scale).reshape(*x.shape)
    qr = rec.reshape(*x.shape[:-1], HEAD_DIM // group, group) / scale
    return rec, q.to(torch.int8).reshape(*x.shape), qr.to(torch.int8).reshape(*x.shape)


def v_encode(x: torch.Tensor, group: int = GROUP_V):
    g = x.reshape(*x.shape[:-1], HEAD_DIM // group, group)
    scale = (g.abs().amax(-1, keepdim=True) / 7.0).clamp_min(1e-8)
    scale_h = scale.to(torch.float16).float()
    q = torch.clamp(torch.round(g / scale_h), -7, 7)
    rec = (q * scale_h).reshape(*x.shape)
    return rec, q.to(torch.int8).reshape(*x.shape), scale_h


def rel_err(rec: torch.Tensor, ref: torch.Tensor) -> float:
    return float((rec.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-12))


def make_qkv(L: int, seed: int, pattern: str, device):
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    K = torch.randn(NUM_KV_HEADS, L, HEAD_DIM, generator=gen, device=device)
    V = torch.randn(NUM_KV_HEADS, L, HEAD_DIM, generator=gen, device=device)
    Q = torch.randn(NUM_Q_HEADS, L, HEAD_DIM, generator=gen, device=device) / math.sqrt(HEAD_DIM)
    if pattern == "sink":
        K[:, 0, :] *= 6.0
        V[:, 0, :] *= 3.0
        shared = torch.randn(NUM_KV_HEADS, 1, HEAD_DIM, generator=gen, device=device)
        shared = shared / shared.norm(dim=-1, keepdim=True) * math.sqrt(HEAD_DIM) * 0.6
        idx = torch.arange(L, device=device)
        K += shared * (idx % 512 == 0).float().view(1, L, 1)
        Q += shared.repeat_interleave(NUM_Q_HEADS // NUM_KV_HEADS, 0) * 0.8
    elif pattern == "outlier":
        ch = torch.randn(HEAD_DIM, generator=gen, device=device)
        scale = torch.ones(HEAD_DIM, device=device)
        top = ch.abs().topk(8).indices
        scale[top] = 5.0
        K = K * scale
        Q = Q * scale / math.sqrt(HEAD_DIM)
    elif pattern == "heavy":
        # token-norm heavy tail (log-normal scale per token)
        sc = torch.exp(torch.randn(NUM_KV_HEADS, L, 1, generator=gen, device=device) * 0.8)
        K = K * sc
        V = V * sc
    return bf16(Q), bf16(K), bf16(V)


class Acc:
    """Streaming accumulator: mean/absmax + bounded sample for quantiles."""

    def __init__(self, max_sample: int = 2_000_000):
        self.sum = 0.0
        self.sq = 0.0
        self.n = 0
        self.absmax = 0.0
        self.samples = []
        self.max_sample = max_sample
        self.kept = 0

    def add_abs(self, t: torch.Tensor, stride: int = 1):
        a = t.abs().reshape(-1)
        self.sum += float(a.sum())
        self.sq += float((a * a).sum())
        self.n += a.numel()
        self.absmax = max(self.absmax, float(a.max()))
        if self.kept < self.max_sample:
            s = a[::stride]
            self.samples.append(s.cpu())
            self.kept += s.numel()

    def add_signed(self, t: torch.Tensor, stride: int = 1):
        self.sum += float(t.reshape(-1).sum())
        self.sq += float((t * t).sum())
        self.n += t.numel()
        self.absmax = max(self.absmax, float(t.abs().max()))
        if self.kept < self.max_sample:
            s = t.reshape(-1)[::stride]
            self.samples.append(s.cpu())
            self.kept += s.numel()

    def summary(self, quantiles=(0.5, 0.99)):
        out = {
            "mean": self.sum / max(self.n, 1),
            "mean_abs": self._mean_abs(),
            "max_abs": self.absmax,
        }
        if self.samples:
            s = torch.cat(self.samples)
            for q in quantiles:
                out[f"q{int(q * 100)}_abs"] = float(s.abs().quantile(q))
        return out

    def _mean_abs(self):
        return self._abs_sum / max(self.n, 1) if hasattr(self, "_abs_sum") else float("nan")


@torch.no_grad()
def run_case(L: int, seed: int, pattern: str, device, chunk: int = 256):
    Q, K, V = make_qkv(L, seed, pattern, device)
    H = hadamard(HEAD_DIM, device)
    gqa = NUM_Q_HEADS // NUM_KV_HEADS
    scale = 1.0 / math.sqrt(HEAD_DIM)
    variants = ["rk4v4", "fp8", "naive_int4"]
    logit_abs = {v: Acc() for v in variants}
    out_rel = {v: [] for v in variants}
    p_tv = {v: [] for v in variants}
    top16 = {v: [] for v in variants}
    recon = {"k_err": [], "k_err_naive": [], "k_err_fp8": [], "v_err": [], "v_err_fp8": []}
    logit_std = []

    for kvh in range(NUM_KV_HEADS):
        k = K[kvh]
        v = V[kvh]
        rec_k, rec_k_rot, _ = k_encode(k, H)
        rec_k_naive, _, _ = k_encode_naive(k)
        rec_k_fp8 = k.to(torch.float8_e4m3fn).float()
        rec_v, _, _ = v_encode(v)
        rec_v_fp8 = v.to(torch.float8_e4m3fn).float()
        recon["k_err"].append(rel_err(rec_k, k))
        recon["k_err_naive"].append(rel_err(rec_k_naive, k))
        recon["k_err_fp8"].append(rel_err(rec_k_fp8, k))
        recon["v_err"].append(rel_err(rec_v, v))
        recon["v_err_fp8"].append(rel_err(rec_v_fp8, v))

        qh_ids = list(range(kvh * gqa, (kvh + 1) * gqa))
        q_rot_all = Q[qh_ids] @ H.T
        for s in range(0, L, chunk):
            e = min(s + chunk, L)
            qs = Q[qh_ids, s:e]
            qr = q_rot_all[:, s:e]
            l_ref = torch.einsum("gcd,kd->gck", qs, k) * scale
            logit_std.append(float(l_ref.std()))
            l_var = {
                "rk4v4": torch.einsum("gcd,kd->gck", qr, rec_k_rot) * scale,
                "fp8": torch.einsum("gcd,kd->gck", qs, rec_k_fp8) * scale,
                "naive_int4": torch.einsum("gcd,kd->gck", qs, rec_k_naive) * scale,
            }
            p_ref = torch.softmax(l_ref, dim=-1)
            o_ref = p_ref @ v
            tv_ref, ti = p_ref.topk(16, dim=-1)
            mask = torch.zeros_like(p_ref, dtype=torch.bool).scatter_(-1, ti, True)
            for vn in variants:
                dl = l_var[vn] - l_ref
                logit_abs[vn].add_abs(dl, stride=max(1, dl.numel() // 200_000))
                p = torch.softmax(l_var[vn], dim=-1)
                o = p @ (rec_v if vn == "rk4v4" else (rec_v_fp8 if vn == "fp8" else v))
                out_rel[vn].append(((o - o_ref).norm(dim=-1) / o_ref.norm(dim=-1).clamp_min(1e-9)).flatten().cpu())
                p_tv[vn].append((0.5 * (p - p_ref).abs().sum(-1)).flatten().cpu())
                top16[vn].append((p.masked_fill(~mask, 0).sum(-1) - p_ref.masked_fill(~mask, 0).sum(-1)).flatten().cpu())

    res = {"pattern": pattern, "L": L, "seed": seed}
    for kk, vv in recon.items():
        res[kk] = float(sum(vv) / len(vv))
    res["logit_std_mean"] = float(sum(logit_std) / len(logit_std))
    for vn in variants:
        res[f"{vn}_logit_abs"] = logit_abs[vn].summary()
        orr = torch.cat(out_rel[vn])
        tvv = torch.cat(p_tv[vn])
        t16 = torch.cat(top16[vn])
        res[f"{vn}_attn_out_rel"] = {
            "mean": float(orr.mean()), "median": float(orr.median()), "p99": float(orr.quantile(0.99)),
        }
        res[f"{vn}_p_tv"] = {"mean": float(tvv.mean()), "p99": float(tvv.quantile(0.99))}
        res[f"{vn}_top16_mass_delta"] = {
            "mean": float(t16.mean()), "mean_abs": float(t16.abs().mean()), "max_abs": float(t16.abs().max()),
        }
    return res


def capacity_math():
    GiB = 1024 ** 3
    pool_bytes = 30.89 * GiB
    n_blocks = 1312
    block_tokens = 1088
    per_block = pool_bytes / n_blocks
    qsa_layer_page = NUM_KV_HEADS * block_tokens * (HEAD_DIM + HEAD_DIM) * 2
    qsa_pages = N_LAYERS * qsa_layer_page
    idx_raw = N_LAYERS * 8 * 1 * 128 * 2
    idx_cmp = N_LAYERS * (block_tokens // 4) * 1 * 128 * 2
    other = per_block - qsa_pages - idx_raw - idx_cmp
    rk_bpv = (4.25 + 4.5) / 2
    qsa_values_per_token = N_LAYERS * NUM_KV_HEADS * 2 * HEAD_DIM
    bf16_bytes_tok = qsa_values_per_token * 2
    rk_bytes_tok = qsa_values_per_token * rk_bpv / 8
    rk_pages = rk_bytes_tok * block_tokens
    per_block_rk = other + rk_pages + idx_raw + idx_cmp
    new_blocks = int(pool_bytes // per_block_rk)
    return {
        "pool_GiB": round(pool_bytes / GiB, 3),
        "n_blocks": n_blocks,
        "block_tokens": block_tokens,
        "per_block_MiB": round(per_block / 1024 ** 2, 3),
        "qsa_main_per_block_MiB": round(qsa_pages / 1024 ** 2, 3),
        "qsa_share_of_pool": round(qsa_pages / per_block, 4),
        "indexer_per_block_KiB": round((idx_raw + idx_cmp) / 1024, 2),
        "other_per_block_MiB": round(other / 1024 ** 2, 3),
        "qsa_values_per_token": qsa_values_per_token,
        "bf16_bytes_per_token": bf16_bytes_tok,
        "rk4v4_bits_per_value": rk_bpv,
        "rk4v4_bytes_per_token": rk_bytes_tok,
        "shrink_factor_qsa": round(bf16_bytes_tok / rk_bytes_tok, 3),
        "new_per_block_MiB": round(per_block_rk / 1024 ** 2, 3),
        "new_blocks_same_pool": new_blocks,
        "new_tokens_same_pool": new_blocks * block_tokens,
        "current_tokens_reported": 1292980,
        "current_blocks_x_tokens": n_blocks * block_tokens,
        "extra_tokens_same_pool": new_blocks * block_tokens - 1292980,
        "concurrency_262k_after": round(new_blocks * block_tokens / 262144, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patterns", default="sink,outlier,gauss")
    ap.add_argument("--lengths", default="4096,16384")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="/data/q4/bench_q4/ki_rk4v4_result.json")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    results = []
    for pat in args.patterns.split(","):
        for L in [int(x) for x in args.lengths.split(",")]:
            r = run_case(L, args.seed, pat, device)
            results.append(r)
            print(json.dumps(r), flush=True)
    cap = capacity_math()
    print(json.dumps({"capacity": cap}), flush=True)
    with open(args.out, "w") as f:
        json.dump({"cases": results, "capacity": cap}, f, indent=1)


if __name__ == "__main__":
    main()
