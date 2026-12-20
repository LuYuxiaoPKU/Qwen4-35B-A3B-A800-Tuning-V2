"""Generate long-context (32K-200K) NIAH quality-gate prompts by expanding RULER-8K NIAH rows.

The RULER-8K parquet stores a prompt built from a 25-ish-token filler sentence, one needle
line "One of the special magic numbers for <key> is: <num>." and a query line. We keep the needle
and query verbatim and repeat the filler to the target length, placing the needle at a given
relative depth. Output: JSONL rows {id, depth, target_tokens, prompt, gold}.

Run locally (no torch):  python gen_longctx_niah.py --out eval/_raw/longctx_niah.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "eval", "harness"))
import q4tok  # noqa: E402

FILLER = ("The grass is green. The sky is blue. The sun is yellow. Here we go. "
          "There and back again.\n")
_FB = q4tok.count(FILLER)  # 25
NEEDLE_RE = re.compile(r"One of the special magic numbers for (\S+) is: (\d+)\.\s*$", re.M)
QUERY_RE = re.compile(r"(What is the special magic number for .*? mentioned in the provided text\?.*)$", re.S)


def load_ruler8k():
    try:
        import pandas as pd
    except Exception as e:  # pragma: no cover
        raise SystemExit(f"pandas required to read parquet: {e}")
    p = os.path.join(HERE, "..", "eval", "_raw", "ruler8k_niah1.parquet")
    df = pd.read_parquet(p)
    rows = []
    for i, r in df.iterrows():
        inp = r["input"]
        m = NEEDLE_RE.search(inp)
        q = QUERY_RE.search(inp)
        if not m or not q:
            continue
        rows.append({"idx": r["index"], "key": m.group(1), "num": m.group(2),
                     "needle": m.group(0).strip(), "query": q.group(1).strip(),
                     "gold": str(r["outputs"])})
    return rows


def build_prompt(src, target_tokens, depth, rng):
    """Needle placed after `depth` fraction of the filler; filler repeated to target."""
    intro = ("A special magic number is hidden within the following text. Make sure to memorize "
             "it. I will quiz you about the number afterwards.\n")
    fixed = q4tok.count(intro) + q4tok.count(src["needle"]) + q4tok.count(src["query"]) + 8
    n_fill = max(1, (target_tokens - fixed) // _FB)
    # add a random phrase block every ~60 filler lines so the haystack is not one repeated line
    lines = []
    for i in range(n_fill):
        lines.append(FILLER.strip())
    cut = int(len(lines) * depth)
    prompt = intro + "\n".join(lines[:cut]) + "\n" + src["needle"] + "\n" + "\n".join(lines[cut:]) + "\n" + src["query"]
    return prompt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "..", "eval", "_raw", "longctx_niah.jsonl"))
    ap.add_argument("--lengths", default="32768,65536,131072,196608")
    ap.add_argument("--depths", default="0.1,0.5,0.9")
    ap.add_argument("--per-cell", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    src_rows = load_ruler8k()
    rng = random.Random(args.seed)
    lengths = [int(x) for x in args.lengths.split(",")]
    depths = [float(x) for x in args.depths.split(",")]
    out = []
    k = 0
    for L in lengths:
        for d in depths:
            for j in range(args.per_cell):
                src = src_rows[(k * 7 + j) % len(src_rows)]
                p = build_prompt(src, L, d, rng)
                nt = q4tok.count(p)
                out.append({"id": f"lcniah_{L}_{int(d*100):02d}_{j}", "length_target": L,
                            "length_local": nt, "depth": d, "key": src["key"],
                            "gold": [src["num"]], "query": src["query"], "prompt": p})
                k += 1
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("wrote", len(out), "rows ->", args.out)
    for L in lengths:
        ls = [r["length_local"] for r in out if r["length_target"] == L]
        print("  target", L, "local tok min/max", min(ls), max(ls))


if __name__ == "__main__":
    main()
