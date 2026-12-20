"""Long-context (~256K) probes for the agent-serving workload profile:
input ~256K tokens with ~95% prefix-cache hit rate.

Scenario naming (all numbers are LOCAL tokenizer counts, approximate):
  lc_cold_<TOTK>                    cold ~TOTK-token prompt (unique salt), TTFT / prefill_tps / decode_tps
  lc_warm_<PREFIXK>_<NEWK>_<REQ>    priming request = PREFIXK-token shared prefix + NEWK-token tail;
                                    then REQ follow-ups = same PREFIXK prefix + unique NEWK-token tail + question.
                                    PREFIXK should be a multiple of the server block size
                                    (1344 with --use-replayssm, 1088 default) so the prefix is full cached blocks.
                                    Hit rate ~ PREFIXK / (PREFIXK + NEWK + question).
  lc_conc_<PREFIXK>_<NEWK>_<C>      priming, then C concurrent follow-ups sharing the prefix.

Reports vllm:prefix_cache_queries_total / prefix_cache_hits_total deltas from /metrics per request/batch.
A short sleep after the priming request lets the engine finish block hashing before the first follow-up.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import http.client
import json
import os
import sys
import time
import uuid

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "harness"))
import client  # noqa: E402
import q4tok  # noqa: E402

FILLER = ("The grass is green. The sky is blue. The sun is yellow. Here we go. "
          "There and back again.\n")
_FB = q4tok.count(FILLER)  # 25 tokens
# Block hashes only become visible to the prefix cache some time after the priming request's
# stream ends (observed ~1 s at 8K; engine-side deferred free/checkpoint). We sleep, then send
# one unmeasured "settle" follow-up: if the cache was still not visible it pays the prefill once
# and leaves the prefix cached for the measured follow-ups.
_PRIME_SETTLE_S = 3.0


def _fill(n_tokens, salt):
    """salt + filler repeated to ~n_tokens (local tokenizer)."""
    n = n_tokens - q4tok.count(salt)
    reps = max(1, n // _FB)
    return salt + FILLER * reps


def _chat(prompt, max_tokens=32, timeout=2400, ignore_eos=True):
    return client.chat([{"role": "user", "content": prompt}], max_tokens=max_tokens,
                       temperature=0.0, reasoning_effort="off", stream=True, timeout=timeout,
                       ignore_eos=ignore_eos)


def _metrics():
    """Return (queries, hits) prefix-cache counters or (None, None)."""
    try:
        c = http.client.HTTPConnection(client.DEFAULT_HOST, client.DEFAULT_PORT, timeout=5)
        c.request("GET", "/metrics")
        r = c.getresponse()
        txt = r.read().decode(errors="replace")
        c.close()
        q = h = None
        for line in txt.splitlines():
            if line.startswith("vllm:prefix_cache_queries_total"):
                q = float(line.rsplit(" ", 1)[1])
            elif line.startswith("vllm:prefix_cache_hits_total"):
                h = float(line.rsplit(" ", 1)[1])
        return q, h
    except Exception:
        return None, None


def _rec(r, q0=None, h0=None, q1=None, h1=None):
    if r.error:
        return {"error": r.error}
    n = r.completion_tokens or len(r.token_times)
    ttft = r.ttft
    dec = None
    if ttft is not None and r.latency > ttft and n >= 2:
        dec = (n - 1) / (r.latency - ttft)
    out = {"prompt_tokens": r.prompt_tokens, "completion_tokens": r.completion_tokens,
           "ttft_ms": None if ttft is None else round(ttft * 1000, 1),
           "prefill_tps": round(r.prompt_tokens / ttft, 1) if ttft and ttft > 0 else None,
           "decode_tps": None if dec is None else round(dec, 2),
           "latency_s": round(r.latency, 3), "error": r.error}
    if q0 is not None and q1 is not None:
        dq = q1 - q0
        dh = (h1 or 0) - (h0 or 0)
        out["prefix_queries_delta"] = dq
        out["prefix_hits_delta"] = dh
        if dq:
            out["hit_rate"] = round(dh / dq, 4)
        out["fresh_tokens"] = round(dq - dh)
    return out


def scenario_lc_cold(totk, max_tokens=32):
    salt = "Document " + uuid.uuid4().hex + ".\n"
    prompt = _fill(totk - 24, salt) + "\nQuestion: summarize the text above in one sentence."
    q0, h0 = _metrics()
    r = _chat(prompt, max_tokens=max_tokens)
    q1, h1 = _metrics()
    out = _rec(r, q0, h0, q1, h1)
    out["local_tokens"] = q4tok.count(prompt)
    return out


def _new_block(j, newk, tag):
    salt = f"Update {tag}-{j}.\n"
    return _fill(newk - 24, salt)


def _prime(prefixk, newk, tag, max_tokens=8):
    prefix = _fill(prefixk, "Session " + uuid.uuid4().hex + ".\n")
    r0 = _chat(prefix + _new_block(0, newk, tag) + "\nQuestion: reply with a single word: ok",
               max_tokens=max_tokens)
    time.sleep(_PRIME_SETTLE_S)
    q0, h0 = _metrics()
    r1 = _chat(prefix + _new_block(-1, newk, tag) + "\nQuestion: reply with a single word: ok",
               max_tokens=max_tokens)
    q1, h1 = _metrics()
    settle = _rec(r1, q0, h0, q1, h1)
    return prefix, r0, settle


def scenario_lc_warm(prefixk, newk, reqs, max_tokens=32):
    tag = uuid.uuid4().hex[:8]
    prefix, r0, settle = _prime(prefixk, newk, tag)
    q_tok = q4tok.count(prefix)
    out = {"prefix_local_tokens": q_tok, "cold": _rec(r0), "settle": settle, "warm": []}
    for j in range(1, reqs + 1):
        q0, h0 = _metrics()
        r = _chat(prefix + _new_block(j, newk, tag) +
                  f"\nQuestion {j}: reply with a single word: ok", max_tokens=max_tokens)
        q1, h1 = _metrics()
        out["warm"].append(_rec(r, q0, h0, q1, h1))
    wt = [w.get("ttft_ms") for w in out["warm"] if w.get("ttft_ms") is not None]
    out["warm_ttft_ms"] = wt
    out["warm_decode_tps"] = [w.get("decode_tps") for w in out["warm"] if w.get("decode_tps") is not None]
    out["warm_ttft_median_ms"] = sorted(wt)[len(wt) // 2] if wt else None
    return out


def scenario_lc_conc(prefixk, newk, conc, max_tokens=16):
    tag = uuid.uuid4().hex[:8]
    prefix, r0, settle = _prime(prefixk, newk, tag)
    q_tok = q4tok.count(prefix)

    def one(j):
        t0 = time.monotonic()
        r = _chat(prefix + _new_block(j, newk, tag) +
                  f"\nQuestion {j}: reply with a single word: ok", max_tokens=max_tokens)
        w = time.monotonic() - t0
        rec = _rec(r)
        rec["wall_s"] = round(w, 3)
        return rec

    q0, h0 = _metrics()
    t0 = time.monotonic()
    with cf.ThreadPoolExecutor(max_workers=conc) as ex:
        rs = list(ex.map(one, range(1, conc + 1)))
    wall = time.monotonic() - t0
    q1, h1 = _metrics()
    toks = sum(r.get("completion_tokens") or 0 for r in rs)
    ttfts = sorted(r["ttft_ms"] for r in rs if r.get("ttft_ms") is not None)
    dq = None if (q0 is None or q1 is None) else q1 - q0
    dh = None if (h0 is None or h1 is None) else h1 - h0
    return {"concurrency": conc, "prefix_local_tokens": q_tok, "cold": _rec(r0), "settle": settle,
            "wall_s": round(wall, 3), "agg_tps": round(toks / wall, 1), "total_tokens": toks,
            "ttft_ms_median": ttfts[len(ttfts) // 2] if ttfts else None,
            "ttft_ms_max": ttfts[-1] if ttfts else None,
            "warm_ttft_ms": [r.get("ttft_ms") for r in rs],
            "warm_decode_tps": [r.get("decode_tps") for r in rs],
            "prefix_queries_delta": dq, "prefix_hits_delta": dh,
            "hit_rate": None if not dq else round(dh / dq, 4),
            "fresh_tokens": None if dq is None else round(dq - dh),
            "per_req": rs}


def _stats(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return {}
    vals = sorted(vals)
    n = len(vals)
    return {"n": n, "median": vals[n // 2] if n % 2 else (vals[n // 2 - 1] + vals[n // 2]) / 2,
            "min": vals[0], "max": vals[-1]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", default="lc_cold_258000")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--out", default=None)
    ap.add_argument("--host", default=None)
    ap.add_argument("--port", type=int, default=None)
    args = ap.parse_args()
    if args.host:
        client.DEFAULT_HOST = args.host
    if args.port:
        client.DEFAULT_PORT = args.port
    results = {}
    for s in [x.strip() for x in args.scenarios.split(",") if x.strip()]:
        runs = []
        parts = s.split("_")
        if s.startswith("lc_cold"):
            totk = int(parts[2])
            for _ in range(args.reps):
                runs.append(scenario_lc_cold(totk, max_tokens=args.max_tokens))
        elif s.startswith("lc_warm"):
            prefixk, newk, reqs = int(parts[2]), int(parts[3]), int(parts[4])
            for _ in range(args.reps):
                runs.append(scenario_lc_warm(prefixk, newk, reqs, max_tokens=args.max_tokens))
        elif s.startswith("lc_conc"):
            prefixk, newk, conc = int(parts[2]), int(parts[3]), int(parts[4])
            for _ in range(args.reps):
                runs.append(scenario_lc_conc(prefixk, newk, conc, max_tokens=args.max_tokens))
        else:
            raise SystemExit(f"unknown scenario {s}")
        results[s] = runs
        print(f"[{s}]", json.dumps(runs, ensure_ascii=False)[:800], flush=True)
    summary = {}
    for s, runs in results.items():
        if s.startswith("lc_cold"):
            summary[s] = {"ttft_ms": _stats([r.get("ttft_ms") for r in runs]),
                          "prefill_tps": _stats([r.get("prefill_tps") for r in runs]),
                          "decode_tps": _stats([r.get("decode_tps") for r in runs]),
                          "prompt_tokens": runs[0].get("prompt_tokens") if runs else None}
        elif s.startswith("lc_warm"):
            warm = [w for r in runs for w in r.get("warm", [])]
            summary[s] = {
                "cold_ttft_ms": _stats([r["cold"].get("ttft_ms") for r in runs]),
                "settle_hit_rate": _stats([r.get("settle", {}).get("hit_rate") for r in runs]),
                "settle_ttft_ms": _stats([r.get("settle", {}).get("ttft_ms") for r in runs]),
                "warm_ttft_ms": _stats([w.get("ttft_ms") for w in warm]),
                "warm_prefill_tps": _stats([w.get("prefill_tps") for w in warm]),
                "warm_decode_tps": _stats([w.get("decode_tps") for w in warm]),
                "warm_hit_rate": _stats([w.get("hit_rate") for w in warm]),
                "warm_fresh_tokens": _stats([w.get("fresh_tokens") for w in warm]),
                "prompt_tokens": warm[0].get("prompt_tokens") if warm else None}
        elif s.startswith("lc_conc"):
            summary[s] = {
                "cold_ttft_ms": _stats([r["cold"].get("ttft_ms") for r in runs]),
                "settle_hit_rate": _stats([r.get("settle", {}).get("hit_rate") for r in runs]),
                "settle_ttft_ms": _stats([r.get("settle", {}).get("ttft_ms") for r in runs]),
                "agg_tps": _stats([r.get("agg_tps") for r in runs]),
                "ttft_ms_median": _stats([r.get("ttft_ms_median") for r in runs]),
                "ttft_ms_max": _stats([r.get("ttft_ms_max") for r in runs]),
                "warm_ttft_ms": _stats([t for r in runs for t in r.get("warm_ttft_ms", [])]),
                "warm_decode_tps": _stats([t for r in runs for t in r.get("warm_decode_tps", [])]),
                "hit_rate": _stats([r.get("hit_rate") for r in runs]),
                "fresh_tokens_total": _stats([r.get("fresh_tokens") for r in runs])}
    out = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "host": client.DEFAULT_HOST,
           "port": client.DEFAULT_PORT, "summary": summary, "raw": results}
    print("\nSUMMARY " + json.dumps(summary, ensure_ascii=False))
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)
        print("saved", args.out)


if __name__ == "__main__":
    main()
