"""Crossover probe: hc_up_gate_mix_small_m (CuTe DSL) vs hc_up_gate_mix_triton vs
generic Linear+hc_gate_mix on SM80, for M = 1..64 (decode verify batch sizes).

Timing: CUDA graph of 20 back-to-back launches (device-side steady-state per call).
Correctness: max abs diff vs triton output (not expected bitwise; sum order differs).
"""
import sys, json
sys.path.insert(0, "/data/q4")
import torch
import ki_hc_probe as K
from vllm.models.qwen4_exp.nvidia.ops.cute_dsl.hc_up_gate_mix_small_m import hc_up_gate_mix_small_m
from vllm.models.qwen4_exp.nvidia.ops.hc import hc_up_gate_mix_triton, hc_gate_mix

w = K.load_hc_weights(0)
w_up = w["input_mix_weight_up.weight"]

def bench(fn, inner=20, reps=5, warmup=2):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(inner):
            fn()
    g.replay(); torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(reps):
        s.record(); g.replay(); e.record(); torch.cuda.synchronize()
        ts.append(s.elapsed_time(e) * 1000.0 / inner)
    ts.sort()
    return ts[len(ts)//2]

rows = []
for M in [1, 2, 4, 8, 12, 16, 24, 32, 40, 48, 56, 64]:
    inp = K.make_inputs(M, 1000 + M, w)
    low = inp["lowrank"].contiguous(); xn = inp["xn"].contiguous()
    out_t = hc_up_gate_mix_triton(low, xn, w_up)
    out_s = hc_up_gate_mix_small_m(low, xn, w_up)
    diff = (out_t.float() - out_s.float()).abs().max().item()
    t_t = bench(lambda: hc_up_gate_mix_triton(low, xn, w_up))
    t_s = bench(lambda: hc_up_gate_mix_small_m(low, xn, w_up))
    t_g = bench(lambda: hc_gate_mix(xn, torch.nn.functional.linear(low, w_up), 4))
    rows.append(dict(M=M, triton_us=round(t_t, 3), small_m_us=round(t_s, 3), generic_us=round(t_g, 3),
                     maxdiff=diff, winner=("small_m" if t_s < t_t else "triton")))
    print(json.dumps(rows[-1]), flush=True)
