"""Tabulate bench_probe result JSONs (eval/results/probe_*.json) into one comparison table.

Usage:
  python eval/harness/summarize_probes.py [--files glob_or_list] [--baseline NAME]

Prints one row per file: scenario medians (decode tps / agg tps / prefill tps) + ttft.
Scenario keys are auto-discovered (digits2_* only appear for configs that ran them).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")

DEFAULT_SCEN = [
    "digits_c1", "digits2_c1", "code_c1", "prose_c1",
    "digits_c8", "digits2_c8", "code_c8",
    "prefill_5000", "niah8k",
]


def load(path):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    return d.get("summary", d)


def metric(summary, scen):
    s = summary.get(scen)
    if not isinstance(s, dict):
        return None, None
    for k in ("decode_tps", "agg_tps", "prefill_tps"):
        if k in s and isinstance(s[k], dict):
            return s[k].get("median"), s.get("ttft_ms", {}).get("median")
    # ttft-only scenario
    return None, s.get("ttft_ms", {}).get("median")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", default=None, help="comma-separated paths or globs")
    ap.add_argument("--baseline", default=None, help="name (substring) of baseline file for delta %%")
    args = ap.parse_args()
    if args.files:
        paths = []
        for pat in args.files.split(","):
            got = sorted(glob.glob(pat)) or [pat]
            paths.extend(got)
    else:
        paths = sorted(glob.glob(os.path.join(RESULTS, "probe_*.json")))
    rows = []
    for p in paths:
        summ = load(p)
        name = os.path.basename(p).replace("probe_", "").replace(".json", "")
        row = {"name": name}
        for sc in DEFAULT_SCEN:
            v, ttft = metric(summ, sc)
            row[sc] = v
            row[sc + ":ttft"] = ttft
        rows.append(row)
    base = None
    if args.baseline:
        for r in rows:
            if args.baseline in r["name"]:
                base = r
                break
    hdr = ["name"] + DEFAULT_SCEN
    if base:
        hdr += [f"Δ{sc}" for sc in DEFAULT_SCEN]
    print("\t".join(hdr))
    for r in rows:
        cells = [r["name"]]
        for sc in DEFAULT_SCEN:
            v = r[sc]
            cells.append("" if v is None else f"{v:.1f}")
        if base:
            for sc in DEFAULT_SCEN:
                v, b = r[sc], base[sc]
                if v is None or b in (None, 0):
                    cells.append("")
                else:
                    cells.append(f"{(v / b - 1) * 100:+.1f}%")
        print("\t".join(cells))
    # ttft table for the three latency-critical scenarios
    print()
    print("TTFT ms (median):")
    print("\t".join(["name", "digits_c1", "code_c1", "prefill_5000", "niah8k"]))
    for r in rows:
        cells = [r["name"]]
        for sc in ("digits_c1", "code_c1", "prefill_5000", "niah8k"):
            v = r.get(sc + ":ttft")
            cells.append("" if v is None else f"{v:.1f}")
        print("\t".join(cells))


if __name__ == "__main__":
    main()
