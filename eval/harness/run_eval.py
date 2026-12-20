"""Scenario eval runner for Qwen4 (local machine -> remote vLLM server on :8125).

Suites (all from eval/_raw, public lightweight benchmarks):
  humaneval, humanevalplus   code pass@1 (subprocess test)
  gsm8k                      math exact (subset)
  mmlupro                    MMLU-Pro val 70 + test sample (stratified) MCQ
  aime25                     30 competition problems
  ifeval                     instruction following (official google-research grading code, vendored)
  ruler_niah1 / ruler_mk1 / ruler_vt   8K long-context retrieval / multi-key / variable tracking
  bfcl_exec_simple           tool calling (100)
  ceval                      C-Eval computer_network (171) MCQ (Chinese)

Usage:
  python run_eval.py --suites humaneval,gsm8k --tag base --workers 4 --outdir eval/results/eval_base
  python run_eval.py --suites all --tag base --resume
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import random
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "_raw")
sys.path.insert(0, HERE)
import client  # noqa: E402
import graders  # noqa: E402

FORBIDDEN_THINK = "Reasoning effort is set to off."


def _load_jsonl(name):
    with open(os.path.join(RAW, name), encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def _load_parquet(name):
    import pyarrow.parquet as pq
    return pq.read_table(os.path.join(RAW, name)).to_pylist()


# ----------------------------------------------------------------------------- suite builders
def build_humaneval(n=None, plus=False):
    rows = _load_jsonl("humanevalplus_test.jsonl") if plus else _load_parquet("humaneval.parquet")
    tasks = []
    for i, r in enumerate(rows):
        if n and i >= n:
            break
        prompt = r["prompt"] + ("\nComplete the function. Output the full Python code in a ```python block."
                                if not r["prompt"].rstrip().endswith("```") else "")
        # HumanEval prompts end with the docstring; just ask for the body / full function
        prompt = r["prompt"] + "\n    \"\"\"\nComplete the function above. Output the complete Python function in one ```python code block."
        tasks.append({"id": r["task_id"], "suite": "humanevalplus" if plus else "humaneval",
                      "messages": [{"role": "user", "content": prompt}], "max_tokens": 1024,
                      "reasoning_effort": "off",
                      "grade": {"kind": "code", "prompt": r["prompt"], "test": r["test"],
                                "entry_point": r["entry_point"]}})
    return tasks


def build_gsm8k(n=200, seed=0):
    rows = _load_parquet("gsm8k.parquet")
    idx = list(range(len(rows)))
    random.Random(seed).shuffle(idx)
    tasks = []
    for i in idx[:n]:
        r = rows[i]
        p = (r["question"] + "\nSolve the problem step by step. End your answer with a line of the form "
                             "#### <number> where <number> is the final numeric answer.")
        tasks.append({"id": f"gsm8k_{i}", "suite": "gsm8k", "messages": [{"role": "user", "content": p}],
                      "max_tokens": 1536, "reasoning_effort": "low",
                      "grade": {"kind": "gsm8k", "gold": r["answer"]}})
    return tasks


def _mcq_prompt(question, options, extra=""):
    opts = "\n".join(f"{chr(65 + i)}. {o}" for i, o in enumerate(options))
    return f"{question}\n\n{opts}\n\n{extra or 'Answer with the letter of the correct option only (for example: A).'}"


def build_mmlupro(n_test=130, seed=0, val=True):
    tasks = []
    if val:
        for r in _load_parquet("mmlupro_val.parquet"):
            tasks.append({"id": f"mmlupro_val_{r['question_id']}", "suite": "mmlupro",
                          "messages": [{"role": "user", "content": _mcq_prompt(r["question"], r["options"])}],
                          "max_tokens": 64, "reasoning_effort": "off",
                          "grade": {"kind": "mcq", "gold": r["answer"], "n_options": len(r["options"])}})
    rows = _load_parquet("mmlupro.parquet")
    # stratified sample by category
    bycat = {}
    for r in rows:
        bycat.setdefault(r["category"], []).append(r)
    rng = random.Random(seed)
    cats = sorted(bycat)
    per = max(1, n_test // len(cats))
    picked = []
    for c in cats:
        pool = bycat[c]
        picked += rng.sample(pool, min(per, len(pool)))
    for r in picked:
        tasks.append({"id": f"mmlupro_test_{r['question_id']}", "suite": "mmlupro",
                      "messages": [{"role": "user", "content": _mcq_prompt(r["question"], r["options"])}],
                      "max_tokens": 64, "reasoning_effort": "off",
                      "grade": {"kind": "mcq", "gold": r["answer"], "n_options": len(r["options"])}})
    return tasks


def build_aime(n=None):
    rows = _load_jsonl("aime25_test.jsonl")
    tasks = []
    for r in rows[:n]:
        p = (r["problem"] + "\nSolve the problem. Put your final answer as an integer in \\boxed{...}.")
        tasks.append({"id": f"aime25_{r['id']}", "suite": "aime25",
                      "messages": [{"role": "user", "content": p}], "max_tokens": 8192,
                      "reasoning_effort": "low",
                      "grade": {"kind": "aime", "gold": r["answer"]}})
    return tasks


def build_ifeval(n=None, seed=0):
    rows = _load_jsonl("ifeval_input_data.jsonl")
    if n:
        rows = random.Random(seed).sample(rows, min(n, len(rows)))
    return [{"id": f"ifeval_{r['key']}", "suite": "ifeval",
             "messages": [{"role": "user", "content": r["prompt"]}], "max_tokens": 1536,
             "reasoning_effort": "off", "grade": {"kind": "ifeval", "key": r["key"]}} for r in rows]


def build_ruler(kind="niah1", n=50, seed=0):
    fname = {"niah1": "ruler8k_niah1.parquet", "mk1": "ruler8k_niah_mk1.parquet",
             "vt": "ruler8k_vt.parquet"}[kind]
    rows = _load_parquet(fname)
    idx = list(range(len(rows)))
    random.Random(seed).shuffle(idx)
    tasks = []
    for i in idx[:n]:
        r = rows[i]
        tasks.append({"id": f"ruler8k_{kind}_{r['index']}", "suite": f"ruler_{kind}",
                      "messages": [{"role": "user", "content": r["input"]}], "max_tokens": 128,
                      "reasoning_effort": "off", "grade": {"kind": "niah", "gold": r["outputs"]}})
    return tasks


def build_bfcl(n=None):
    rows = _load_jsonl("bfcl_exec_simple.json")
    tasks = []
    for r in rows[:n]:
        tools = [{"type": "function", "function": f} for f in r["function"]]
        msgs = r["question"][0]  # list of {role, content}
        tasks.append({"id": r["id"], "suite": "bfcl_exec_simple", "messages": msgs, "tools": tools,
                      "max_tokens": 1024, "reasoning_effort": "low",
                      "grade": {"kind": "bfcl", "gt": r["ground_truth"]}})
    return tasks


def build_ceval(n=None):
    rows = _load_parquet("ceval_computer_network_test.parquet")
    tasks = []
    for r in rows[:n]:
        opts = "\n".join(f"{k}. {r[k]}" for k in "ABCD")
        p = f"{r['question']}\n\n{opts}\n\n请只回答正确选项的字母。"
        tasks.append({"id": f"ceval_cn_{r['id']}", "suite": "ceval_cn",
                      "messages": [{"role": "user", "content": p}], "max_tokens": 32,
                      "reasoning_effort": "off",
                      "grade": {"kind": "mcq", "gold": r["answer"], "n_options": 4}})
    return tasks


def build_longctx_niah(n=None, seed=0):
    """Synthetic long-context NIAH rows from scripts/gen_longctx_niah.py (32K-200K)."""
    rows = _load_jsonl("longctx_niah.jsonl")
    idx = list(range(len(rows)))
    random.Random(seed).shuffle(idx)
    tasks = []
    for i in idx[: n or len(rows)]:
        r = rows[i]
        tasks.append({"id": r["id"], "suite": "longctx_niah",
                      "messages": [{"role": "user", "content": r["prompt"]}], "max_tokens": 64,
                      "reasoning_effort": "off", "grade": {"kind": "niah", "gold": r["gold"]}})
    return tasks


BUILDERS = {
    "longctx_niah": lambda a: build_longctx_niah(a.get("n"), a.get("seed", 0)),
    "humaneval": lambda a: build_humaneval(a.get("n"), plus=False),
    "humanevalplus": lambda a: build_humaneval(a.get("n"), plus=True),
    "gsm8k": lambda a: build_gsm8k(a.get("n") or 1319, a.get("seed", 0)),
    "mmlupro": lambda a: build_mmlupro(a.get("n") or 130, a.get("seed", 0)),
    "aime25": lambda a: build_aime(a.get("n")),
    "ifeval": lambda a: build_ifeval(a.get("n"), a.get("seed", 0)),
    "ruler_niah1": lambda a: build_ruler("niah1", a.get("n") or 50, a.get("seed", 0)),
    "ruler_mk1": lambda a: build_ruler("mk1", a.get("n") or 50, a.get("seed", 0)),
    "ruler_vt": lambda a: build_ruler("vt", a.get("n") or 50, a.get("seed", 0)),
    "bfcl": lambda a: build_bfcl(a.get("n")),
    "ceval_cn": lambda a: build_ceval(a.get("n")),
}
ALL_SUITES = list(BUILDERS)


def grade_one(task, res):
    g = task["grade"]
    k = g["kind"]
    if res.error:
        return False, f"ERROR {res.error[:120]}"
    text = res.content or ""
    if k == "code":
        return graders.humaneval_check(g["prompt"], text, g["test"], g["entry_point"])
    if k == "gsm8k":
        return graders.gsm8k_check(text, g["gold"])
    if k == "aime":
        return graders.aime_check(text, g["gold"])
    if k == "mcq":
        return graders.mcq_check(text, g["gold"], g["n_options"])
    if k == "niah":
        return graders.niah_check(text, g["gold"])
    if k == "bfcl":
        return graders.bfcl_check(res.tool_calls, g["gt"])
    if k == "ifeval":
        return None, ""  # graded offline with official lib
    return False, f"unknown kind {k}"


def run_task(task, timeout=1800):
    r = client.chat(task["messages"], max_tokens=task["max_tokens"], temperature=0.0,
                    reasoning_effort=task.get("reasoning_effort", "off"), tools=task.get("tools"),
                    tool_choice="auto" if task.get("tools") else None, stream=True, timeout=timeout)
    passed, detail = grade_one(task, r)
    rec = {"id": task["id"], "suite": task["suite"], "passed": passed, "detail": detail,
           "content": r.content, "reasoning": r.reasoning, "finish": r.finish_reason,
           "tool_calls": r.tool_calls,
           "completion_tokens": r.completion_tokens, "reasoning_tokens": r.reasoning_tokens,
           "prompt_tokens": r.prompt_tokens, "latency_s": round(r.latency, 2),
           "error": r.error, "ts": time.strftime("%Y-%m-%d %H:%M:%S")}
    return rec


def run_suite(name, tasks, outdir, workers=4, resume=True, max_items=None):
    if max_items:
        tasks = tasks[:max_items]
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, f"{name}.jsonl")
    done = set()
    if resume and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for l in f:
                try:
                    done.add(json.loads(l)["id"])
                except Exception:
                    pass
    todo = [t for t in tasks if t["id"] not in done]
    print(f"[{name}] total={len(tasks)} done={len(done)} todo={len(todo)}", flush=True)
    lock = threading.Lock()
    t0 = time.time()
    with open(path, "a", encoding="utf-8") as fout, cf.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(run_task, t): t for t in todo}
        for i, fut in enumerate(cf.as_completed(futs)):
            rec = fut.result()
            with lock:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
            if (i + 1) % 25 == 0:
                print(f"[{name}] {i + 1}/{len(todo)} elapsed {time.time() - t0:.0f}s", flush=True)
    # summarize from file
    recs = {}
    with open(path, encoding="utf-8") as f:
        for l in f:
            try:
                r = json.loads(l)
                recs[r["id"]] = r
            except Exception:
                pass
    recs = [recs[t["id"]] for t in tasks if t["id"] in recs]
    summary = {"suite": name, "n": len(recs)}
    if name == "ifeval":
        rows_by_key = {}
        for r in _load_jsonl("ifeval_input_data.jsonl"):
            rows_by_key[r["key"]] = r
        keys = [int(t["id"].split("_")[1]) for t in tasks]
        rows = [rows_by_key[k] for k in keys if k in rows_by_key]
        resp = {int(r["id"].split("_")[1]): (r.get("content") or "") for r in recs}
        st = graders.ifeval_grade(rows, resp, "strict")
        lo = graders.ifeval_grade(rows, resp, "loose")
        summary.update({"strict": st["prompt_strict_rate"], "loose": lo["prompt_loose_rate"],
                        "inst_rate_strict": st["inst_rate"], "inst_rate_loose": lo["inst_rate"]})
        # persist per-example
        with open(os.path.join(outdir, "ifeval_graded.json"), "w", encoding="utf-8") as f:
            json.dump({"strict": st["per_example"], "loose": lo["per_example"]}, f)
    else:
        valid = [r for r in recs if r["passed"] is not None]
        npass = sum(1 for r in valid if r["passed"])
        summary["pass"] = npass
        summary["pass_rate"] = round(npass / max(1, len(valid)), 4)
        summary["n_valid"] = len(valid)
        summary["errors"] = sum(1 for r in recs if r.get("error"))
        summary["avg_completion_tokens"] = round(sum((r.get("completion_tokens") or 0) for r in recs) / max(1, len(recs)), 1)
        summary["avg_reasoning_tokens"] = round(sum((r.get("reasoning_tokens") or 0) for r in recs) / max(1, len(recs)), 1)
    with open(os.path.join(outdir, f"{name}.summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print(f"[{name}] DONE {json.dumps({k: v for k, v in summary.items() if k != 'per_example'}, ensure_ascii=False)}", flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suites", default="all")
    ap.add_argument("--tag", default="base")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--n", type=int, default=None, help="override items per suite")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--host", default=None)
    ap.add_argument("--port", type=int, default=None)
    args = ap.parse_args()
    if args.host:
        client.DEFAULT_HOST = args.host
    if args.port:
        client.DEFAULT_PORT = args.port
    outdir = args.outdir or os.path.join(HERE, "..", "results", f"eval_{args.tag}")
    suites = ALL_SUITES if args.suites == "all" else [s.strip() for s in args.suites.split(",") if s.strip()]
    allsum = {}
    for s in suites:
        if s not in BUILDERS:
            print("unknown suite", s); continue
        tasks = BUILDERS[s]({"n": args.n, "seed": args.seed})
        allsum[s] = run_suite(s, tasks, outdir, workers=args.workers, resume=not args.no_resume)
    with open(os.path.join(outdir, f"summary_{args.tag}.json"), "w", encoding="utf-8") as f:
        json.dump(allsum, f, ensure_ascii=False, indent=1)
    print("ALL DONE", outdir)


if __name__ == "__main__":
    main()
