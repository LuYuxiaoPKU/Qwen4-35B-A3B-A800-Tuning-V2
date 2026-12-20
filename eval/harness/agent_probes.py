"""Agent-serving probes: warm prefix-cache TTFT, high-concurrency decode (c16/c32).

Scenarios (used by bench_probe.py):
  warmttft_<N>_<REQ>  one long session prompt (~N tokens) sent first cold, then REQ follow-up
                      requests that append a short suffix to the SAME prefix (vLLM automatic
                      prefix caching should reuse the KV). Reports per-request TTFT.
  agent_c<T>          T concurrent "agent turns": each request is the same long shared system
                      prompt (prefix-cache hit after first) + unique user question, 128 out.
                      Reports aggregate tok/s and per-request TTFT.
  decode_c<T>         T concurrent decode-only requests (same prompt) for pure decode throughput.
"""
from __future__ import annotations

import concurrent.futures as cf
import time
import uuid

import client
import q4tok

FILLER = ("The grass is green. The sky is blue. The sun is yellow. Here we go. "
          "There and back again.\n")


def _long_prompt(n_tokens, salt):
    nbase = q4tok.count(FILLER)
    reps = max(1, (n_tokens - q4tok.count(salt)) // nbase)
    return salt + FILLER * reps


def _chat(prompt, max_tokens=128, timeout=900, ignore_eos=False):
    return client.chat([{"role": "user", "content": prompt}], max_tokens=max_tokens,
                       temperature=0.0, reasoning_effort="off", stream=True, timeout=timeout,
                       ignore_eos=ignore_eos)


def scenario_warmttft(n_tokens=8000, reqs=4, suffix_tokens=24, max_tokens=8, salt=None):
    """Cold first request, then `reqs` follow-ups sharing the prefix (same salt).

    Each follow-up appends a unique short suffix so the prefix (n_tokens) is a cache hit.
    Returns per-request ttft list; index 0 is cold (with unique prefix), 1.. are warm.
    """
    salt = salt or ("Session " + uuid.uuid4().hex + ".\n")
    base = _long_prompt(n_tokens, salt)
    q = _chat(base + "\nReply with a single word: ok", max_tokens=max_tokens)
    out = {"prompt_tokens": q.prompt_tokens, "cold_ttft_ms": None if q.ttft is None else round(q.ttft * 1000, 1),
           "warm_ttft_ms": [], "errors": []}
    if q.error:
        out["errors"].append(q.error)
    for i in range(reqs):
        suffix = f"\nQuestion {i} ({uuid.uuid4().hex[:8]}): reply with one word."
        r = _chat(base + suffix, max_tokens=max_tokens)
        if r.error:
            out["errors"].append(r.error)
            continue
        out["warm_ttft_ms"].append(round(r.ttft * 1000, 1) if r.ttft is not None else None)
    out["warm_ttft_median_ms"] = (sorted(out["warm_ttft_ms"])[len(out["warm_ttft_ms"]) // 2]
                                  if out["warm_ttft_ms"] else None)
    out["cached_tokens_expected"] = q4tok.count(base)
    return out


def _one_agent(shared_prefix, i, max_tokens=128):
    prompt = (shared_prefix + f"\n\nUser request #{i} ({uuid.uuid4().hex[:6]}): "
              "Count from 1 to 1000, writing each number followed by a comma and a space. "
              "Do not stop until you reach 1000.")
    t0 = time.monotonic()
    r = _chat(prompt, max_tokens=max_tokens, ignore_eos=True)
    wall = time.monotonic() - t0
    extra = {}
    m = getattr(r, "metrics", None)
    if isinstance(m, dict):
        extra["metrics_keys"] = sorted(m.keys())
        if isinstance(m.get("speculative_decoding"), dict):
            extra["accept"] = m["speculative_decoding"].get("mean_acceptance_length")
    return {"ttft_ms": None if r.ttft is None else round(r.ttft * 1000, 1),
            "latency_s": round(r.latency, 3), "wall_s": round(wall, 3),
            "completion_tokens": r.completion_tokens, "prompt_tokens": r.prompt_tokens,
            "error": r.error, **extra}


def scenario_agent(concurrency=16, n_tokens=6000, max_tokens=128):
    """T concurrent requests sharing the same long system prompt (prefix cache hit)."""
    salt = "Agent system prompt " + uuid.uuid4().hex + ".\n"
    shared = _long_prompt(n_tokens, salt)
    # warm the prefix cache with one request first (so all T are hits)
    w = _chat(shared + "\nReply with one word: ok", max_tokens=8)
    t0 = time.monotonic()
    with cf.ThreadPoolExecutor(max_workers=concurrency) as ex:
        rs = list(ex.map(lambda i: _one_agent(shared, i, max_tokens), range(concurrency)))
    wall = time.monotonic() - t0
    toks = sum(r.get("completion_tokens") or 0 for r in rs)
    ttfts = sorted(r["ttft_ms"] for r in rs if r.get("ttft_ms") is not None)
    return {"concurrency": concurrency, "wall_s": round(wall, 3), "agg_tps": round(toks / wall, 1),
            "total_tokens": toks, "warm_prompt_tokens": w.prompt_tokens,
            "ttft_ms_median": ttfts[len(ttfts) // 2] if ttfts else None,
            "ttft_ms_max": ttfts[-1] if ttfts else None,
            "per_req": rs}


def scenario_decode_c(concurrency=16, max_tokens=128):
    """T concurrent decode-heavy requests (counting prompt -> structured output)."""
    prompt = ("Count from 1 to 1000, writing each number followed by a comma and a space. "
              "Do not stop until you reach 1000.")
    t0 = time.monotonic()
    with cf.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = [ex.submit(_chat, prompt, max_tokens) for _ in range(concurrency)]
        rs = [f.result() for f in futs]
    wall = time.monotonic() - t0
    toks = sum(r.completion_tokens or 0 for r in rs)
    per = []
    for r in rs:
        n = r.completion_tokens or len(r.token_times)
        dec = None
        if r.ttft is not None and r.latency > r.ttft and n >= 2:
            dec = (n - 1) / (r.latency - r.ttft)
        per.append({"decode_tps": None if dec is None else round(dec, 2),
                    "ttft_ms": None if r.ttft is None else round(r.ttft * 1000, 1)})
    return {"concurrency": concurrency, "wall_s": round(wall, 3), "agg_tps": round(toks / wall, 1),
            "total_tokens": toks, "per_req": per}
