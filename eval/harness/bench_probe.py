"""Scenario probes for Qwen4 decode/prefill speed (direct HTTP, streaming).

Runs from the local machine OR on the server (Q4_HOST=127.0.0.1). Outputs JSON lines + summary.

Scenarios:
  digits_c1 / digits_c8   greedy, reasoning off, 256 output, ignore_eos (kit-comparable "digits 极限")
  code_c1 / code_c8       code writing, greedy, reasoning off, 256 output
  prose_c1                prose writing, greedy, reasoning off, 256 output
  prefill_5000            cold ~5000-token prompt, TTFT (prefix-cache salt), 32 output
  niah8k                  ~8K prompt + 64 output decode (RULER niah_single_1 sample)

Usage:
  python bench_probe.py --scenarios digits_c1,digits_c8,code_c1,prose_c1,prefill_5000 --reps 3 --out results/probe.json
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import random
import statistics as st
import sys
import time
import uuid

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "harness"))
import client  # noqa: E402
import q4tok  # noqa: E402
import agent_probes  # noqa: E402

DIGITS_PROMPT = (
    "Output the digits of pi to 100 decimal places, then continue with random digits until you "
    "reach exactly 600 digits total. Output only digits, no spaces or newlines."
)
DIGITS2_PROMPT = (
    "Count from 1 to 1000, writing each number followed by a comma and a space. "
    "Do not stop until you reach 1000."
)
CODE_PROMPT = (
    "Write a Python function that implements quicksort. Include docstring and type hints. "
    "Output only code."
)
PROSE_PROMPT = (
    "Write a short essay about the history of the steam engine. Use plain prose, no lists."
)


def _stats(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return {}
    vals = sorted(vals)
    n = len(vals)
    med = st.median(vals)
    p10 = vals[max(0, int(0.1 * (n - 1)))]
    p90 = vals[min(n - 1, int(0.9 * (n - 1) + 0.999))] if n > 1 else vals[0]
    return {"n": n, "median": round(med, 3), "mean": round(sum(vals) / n, 3),
            "p10": round(p10, 3), "p90": round(p90, 3), "min": round(vals[0], 3), "max": round(vals[-1], 3)}


def _spec_metrics(r):
    """Acceptance metrics from the response `metrics.speculative_decoding` (server flag
    --per-request-spec-decode-metrics summary|detailed), or None."""
    m = getattr(r, "metrics", None)
    if not isinstance(m, dict):
        return None
    sd = m.get("speculative_decoding")
    if not isinstance(sd, dict):
        return None
    return {k: sd.get(k) for k in ("mean_acceptance_length", "draft_acceptance_rate",
                                   "num_spec_steps", "num_accepted_draft_tokens",
                                   "num_draft_tokens", "num_spec_tokens")}


def one_decode(prompt, max_tokens=256, reasoning_effort="off"):
    r = client.chat([{"role": "user", "content": prompt}], max_tokens=max_tokens, temperature=0.0,
                    reasoning_effort=reasoning_effort, stream=True, ignore_eos=True, timeout=600)
    if r.error:
        return {"error": r.error}
    ntok = len(r.token_times)
    # steady-state decode: from first token to last token.
    # Under speculative decoding a step may emit several tokens; use the usage count when present.
    n_out = r.completion_tokens if (r.completion_tokens and r.completion_tokens >= ntok) else ntok
    dec_tps = None
    if n_out >= 2 and r.t_first_token is not None:
        dt = r.t_end - r.t_first_token
        dec_tps = (n_out - 1) / dt if dt > 0 else None
    return {
        "prompt_tokens": r.prompt_tokens, "completion_tokens": r.completion_tokens,
        "reasoning_tokens": r.reasoning_tokens, "finish": r.finish_reason,
        "ttft_ms": None if r.ttft is None else round(r.ttft * 1000, 1),
        "latency_s": round(r.latency, 3),
        "n_chunks": ntok, "n_out_used": n_out,
        "decode_tps": None if dec_tps is None else round(dec_tps, 2),
        "itl_med_ms": (lambda x: round(st.median(x), 2) if x else None)(r.itls_ms()),
        "itl_p90_ms": (lambda x: round(sorted(x)[int(0.9 * (len(x) - 1))], 2) if x else None)(r.itls_ms()),
        "out_tps_e2e": round(r.completion_tokens / r.latency, 2) if r.latency > 0 and r.completion_tokens else None,
        "spec": _spec_metrics(r),
    }


def scenario_decode(prompt, concurrency, max_tokens, reasoning_effort="off"):
    if concurrency == 1:
        return [one_decode(prompt, max_tokens, reasoning_effort)]
    with cf.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = [ex.submit(one_decode, prompt, max_tokens, reasoning_effort) for _ in range(concurrency)]
        return [f.result() for f in futs]


LOSSLESS_PROMPTS = [
    "Write a Python function that returns the n-th Fibonacci number. Include docstring and type hints. Output only code.",
    "What is 17 * 23? Answer with the number only.",
    "Output the digits of pi to 50 decimal places. Output only digits.",
    "List the first 20 prime numbers separated by commas.",
    "Count from 1 to 30, writing each number followed by a comma and a space.",
    "Write a haiku about the ocean.",
    "Translate 'The quick brown fox jumps over the lazy dog' into French.",
    "Explain in one sentence why the sky is blue.",
    "Complete the sequence: 2, 4, 8, 16, 32, ...",
    "Name the capital cities of France, Germany, Italy, Spain, and Portugal, in that order.",
    "Write SQL to select the top 5 customers by revenue from a table called orders.",
    "Summarize: 'The steam engine, invented in the 18th century, drove the Industrial Revolution by enabling mechanized transport and manufacturing.'",
    "Write a regex that matches an IPv4 address.",
    "Give the binary representation of 2024.",
    "Write a one-line shell command to list the 10 largest files in the current directory.",
    "What is the derivative of x^3 + 2x?",
]


def scenario_lossless(max_tokens=128):
    """Greedy outputs for a fixed prompt set (for bit-exact comparison across server configs)."""
    outs = []
    for i, p in enumerate(LOSSLESS_PROMPTS):
        r = client.chat([{"role": "user", "content": p}], max_tokens=max_tokens, temperature=0.0,
                        reasoning_effort="off", stream=False, ignore_eos=True, timeout=600)
        outs.append({"i": i, "content": r.content, "completion_tokens": r.completion_tokens,
                     "error": r.error})
    return {"outputs": outs, "n": len(outs)}


def scenario_prefill(n_tokens, out_tokens=32, reasoning_effort="off"):
    # build a cold ~n_tokens prompt: unique salt + repetitive filler
    salt = "Session " + uuid.uuid4().hex + ".\n"
    base = ("The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again.\n")
    nbase = q4tok.count(base)
    reps = max(1, (n_tokens - q4tok.count(salt)) // nbase)
    prompt = salt + base * reps + "\nSummarize the paragraph above in one sentence."
    ntok = q4tok.count(prompt)
    r = client.chat([{"role": "user", "content": prompt}], max_tokens=out_tokens, temperature=0.0,
                    reasoning_effort=reasoning_effort, stream=True, timeout=900)
    if r.error:
        return {"error": r.error}
    ttft = r.ttft
    return {"prompt_tokens": r.prompt_tokens, "local_tokens": ntok, "ttft_ms": round(ttft * 1000, 1) if ttft else None,
            "prefill_tps": round(r.prompt_tokens / ttft, 1) if ttft and ttft > 0 else None,
            "completion_tokens": r.completion_tokens, "latency_s": round(r.latency, 3),
            "decode_tps": None if not r.decode_tps() else round(r.decode_tps(), 2)}


def load_niah_prompt():
    raw = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "_raw")
    txt = os.path.join(raw, "ruler8k_niah1_prompt0.txt")
    if os.path.exists(txt):
        return open(txt, encoding="utf-8").read()
    import pyarrow.parquet as pq
    p = os.path.join(raw, "ruler8k_niah1.parquet")
    t = pq.read_table(p).slice(0, 1).to_pylist()[0]
    return t["input"]


def scenario_niah8k(out_tokens=64):
    prompt = load_niah_prompt()
    r = client.chat([{"role": "user", "content": prompt}], max_tokens=out_tokens, temperature=0.0,
                    reasoning_effort="off", stream=True, timeout=900)
    if r.error:
        return {"error": r.error}
    # Token-based decode rate: with speculative decoding one chunk can carry several tokens,
    # so chunk rate under-counts (fixed 2026-12-20; earlier niah8k numbers were chunk rates).
    ntok = r.completion_tokens or len(r.token_times)
    dec_tps = None
    if r.ttft is not None and r.latency > r.ttft and ntok >= 2:
        dec_tps = (ntok - 1) / (r.latency - r.ttft)
    return {"prompt_tokens": r.prompt_tokens, "ttft_ms": round(r.ttft * 1000, 1) if r.ttft else None,
            "prefill_tps": round(r.prompt_tokens / r.ttft, 1) if r.ttft and r.ttft > 0 else None,
            "completion_tokens": r.completion_tokens, "n_chunks": len(r.token_times),
            "latency_s": round(r.latency, 3),
            "decode_tps": None if dec_tps is None else round(dec_tps, 2),
            "chunk_tps": None if not r.decode_tps() else round(r.decode_tps(), 2),
            "spec": _spec_metrics(r),
            "content_head": r.content[:80]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", default="digits_c1,digits_c8,code_c1,prose_c1,prefill_5000")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--out", default=None)
    ap.add_argument("--host", default=None)
    ap.add_argument("--port", type=int, default=None)
    args = ap.parse_args()
    if args.host:
        client.DEFAULT_HOST = args.host
    if args.port:
        client.DEFAULT_PORT = args.port

    results = {}
    scen = [s.strip() for s in args.scenarios.split(",") if s.strip()]

    # warmup (compile triton kernels etc.)
    if args.warmup:
        client.chat([{"role": "user", "content": "Say hi."}], max_tokens=8, temperature=0.0,
                    reasoning_effort="off", stream=True)

    for s in scen:
        runs = []
        if s in ("digits_c1", "digits2_c1", "code_c1", "prose_c1"):
            prompt = {"digits_c1": DIGITS_PROMPT, "digits2_c1": DIGITS2_PROMPT, "code_c1": CODE_PROMPT,
                      "prose_c1": PROSE_PROMPT}[s]
            for i in range(args.reps):
                runs.append(one_decode(prompt, args.max_tokens))
        elif s in ("digits_c8", "digits2_c8", "code_c8"):
            prompt = {"digits_c8": DIGITS_PROMPT, "digits2_c8": DIGITS2_PROMPT, "code_c8": CODE_PROMPT}[s]
            for i in range(args.reps):
                t0 = time.monotonic()
                rs = scenario_decode(prompt, 8, args.max_tokens)
                wall = time.monotonic() - t0
                toks = sum(r.get("completion_tokens") or 0 for r in rs)
                runs.append({"wall_s": round(wall, 3), "agg_tps": round(toks / wall, 1),
                             "total_tokens": toks,
                             "per_req": [{"decode_tps": r.get("decode_tps"), "ttft_ms": r.get("ttft_ms")} for r in rs]})
        elif s.startswith("prefill_"):
            n = int(s.split("_")[1])
            for i in range(args.reps):
                runs.append(scenario_prefill(n))
        elif s == "niah8k":
            for i in range(args.reps):
                runs.append(scenario_niah8k())
        elif s == "lossless":
            for i in range(args.reps):
                runs.append(scenario_lossless())
        elif s.startswith("warmttft"):
            # warmttft_<N>_<REQ>  e.g. warmttft_8000_4
            parts = s.split("_")
            n = int(parts[1]) if len(parts) > 1 else 8000
            reqs = int(parts[2]) if len(parts) > 2 else 4
            for i in range(args.reps):
                # unique salt per rep: first request cold, follow-ups warm on the shared prefix
                salt = "Session " + uuid.uuid4().hex + ".\n"
                runs.append(agent_probes.scenario_warmttft(n_tokens=n, reqs=reqs, salt=salt))
        elif s.startswith("agent_c"):
            conc = int(s.replace("agent_c", ""))
            for i in range(args.reps):
                runs.append(agent_probes.scenario_agent(concurrency=conc))
        elif s.startswith("decode_c"):
            conc = int(s.replace("decode_c", ""))
            for i in range(args.reps):
                runs.append(agent_probes.scenario_decode_c(concurrency=conc, max_tokens=args.max_tokens))
        else:
            raise SystemExit(f"unknown scenario {s}")
        results[s] = runs
        print(f"[{s}]", json.dumps(runs, ensure_ascii=False)[:600], flush=True)

    # summary
    summary = {}
    for s, runs in results.items():
        if s in ("digits_c8", "digits2_c8", "code_c8") or s.startswith("agent_c") or s.startswith("decode_c"):
            summ = {"agg_tps": _stats([r.get("agg_tps") for r in runs])}
            tts = [r.get("ttft_ms_median") for r in runs if r.get("ttft_ms_median") is not None]
            if tts:
                summ["ttft_ms_median"] = _stats(tts)
            summary[s] = summ
        elif s.startswith("warmttft"):
            warm = [t for r in runs for t in r.get("warm_ttft_ms", []) if t is not None]
            cold = [r.get("cold_ttft_ms") for r in runs if r.get("cold_ttft_ms") is not None]
            summary[s] = {"cold_ttft_ms": _stats(cold), "warm_ttft_ms": _stats(warm)}
        elif s.startswith("prefill_"):
            summary[s] = {"ttft_ms": _stats([r.get("ttft_ms") for r in runs]),
                          "prefill_tps": _stats([r.get("prefill_tps") for r in runs]),
                          "prompt_tokens": runs[0].get("prompt_tokens") if runs else None}
        else:
            summary[s] = {"decode_tps": _stats([r.get("decode_tps") for r in runs]),
                          "ttft_ms": _stats([r.get("ttft_ms") for r in runs])}
    out = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "host": client.DEFAULT_HOST, "port": client.DEFAULT_PORT,
           "summary": summary, "raw": results}
    print("\nSUMMARY " + json.dumps(summary, ensure_ascii=False))
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)
        print("saved", args.out)


if __name__ == "__main__":
    main()
