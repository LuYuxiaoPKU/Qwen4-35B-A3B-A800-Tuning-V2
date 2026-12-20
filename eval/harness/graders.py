"""Graders for the Qwen4 scenario eval set (pure functions, stdlib + numpy only).

Each grader takes the scenario record + model response text and returns (passed: bool, detail: str).
"""
from __future__ import annotations

import ast
import json
import math
import re
import subprocess
import sys
import tempfile
import os
import textwrap


# ----------------------------------------------------------------------------- code (HumanEval / HumanEval+)
def extract_code_block(text: str) -> str:
    """Extract the first ```...``` block if present, else return whole text."""
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    if m:
        return m.group(1)
    return text


def humaneval_check(prompt: str, completion_text: str, test: str, entry_point: str, timeout=15):
    """Run prompt + extracted completion against the test harness in a subprocess."""
    code = extract_code_block(completion_text)
    if "def " not in code and "class " not in code:
        return False, "no function in response"
    # The prompt ends inside the function body / docstring; append completion
    full = prompt + code
    # ensure entry point exists
    if f"def {entry_point}" not in full:
        return False, f"entry point {entry_point} not defined"
    program = full + "\n\n" + test + f"\n\ncheck({entry_point})\nprint('Q4_PASS')\n"
    return _run_python(program, timeout)


def _run_python(program: str, timeout=15):
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(program)
        path = f.name
    try:
        p = subprocess.run([sys.executable, "-I", path], capture_output=True, text=True, timeout=timeout,
                           encoding="utf-8", errors="replace", cwd=os.path.dirname(path))
        ok = p.returncode == 0 and "Q4_PASS" in p.stdout
        detail = "pass" if ok else (p.stderr.strip().splitlines()[-1] if p.stderr.strip() else "no pass marker")
        return ok, detail[:300]
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"
    finally:
        try:
            os.unlink(path)
        except Exception:
            pass


# ----------------------------------------------------------------------------- math
def extract_boxed(text: str) -> str | None:
    i = text.rfind("\\boxed")
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[j + 1:k]
    return None


def num_equal(a: str, b: str) -> bool:
    try:
        fa, fb = float(a), float(b)
        return abs(fa - fb) <= 1e-6 * max(1.0, abs(fb))
    except Exception:
        return a.strip() == b.strip()


def gsm8k_check(answer_text: str, gold_solution: str):
    gold = gold_solution.split("####")[-1].strip().replace(",", "")
    m = re.findall(r"####\s*([-+]?[\d,]*\.?\d+)", answer_text)
    if m:
        got = m[-1].replace(",", "")
        return num_equal(got, gold), f"got {got} vs {gold}"
    # fallback: last boxed or last number in text
    bx = extract_boxed(answer_text)
    if bx is not None:
        got = bx.replace(",", "").strip()
        return num_equal(got, gold), f"boxed {got} vs {gold}"
    nums = re.findall(r"[-+]?\d[\d,]*\.?\d*", answer_text)
    if nums:
        got = nums[-1].replace(",", "")
        ok = num_equal(got, gold)
        return ok, f"lastnum {got} vs {gold}" + ("" if ok else " (no #### marker)")
    return False, "no number found"


def aime_check(answer_text: str, gold: int):
    gold = str(int(gold))
    bx = extract_boxed(answer_text)
    if bx is not None:
        b = bx.replace(" ", "").replace("\\!", "").replace(",", "")
        # strip \text{} etc.
        b = re.sub(r"\\text\{([^}]*)\}", r"\1", b)
        if b == gold:
            return True, f"boxed {b}"
        try:
            if int(float(b)) == int(gold):
                return True, f"boxed {b}"
        except Exception:
            pass
        return False, f"boxed {b} vs {gold}"
    m = re.findall(r"####\s*([-+]?\d+)", answer_text)
    if m and m[-1] == gold:
        return True, f"#### {m[-1]}"
    # last integer
    nums = re.findall(r"(?<![\d.])[-+]?\d{1,6}(?![\d.])", answer_text)
    if nums and nums[-1] == gold:
        return True, f"lastint {nums[-1]}"
    return False, f"no match (gold {gold})"


# ----------------------------------------------------------------------------- multiple choice
def extract_choice(answer_text: str, n_options: int) -> str | None:
    letters = [chr(65 + i) for i in range(n_options)]
    # explicit patterns: "answer is X", "Answer: X", boxed X, "**X**"
    pats = [r"(?:answer|Answer|ANSWER)\s*(?:is|:)\s*\**\s*\(?([A-J])\)?",
            r"\\boxed\{\s*\(?([A-J])\)?\s*\}",
            r"^\s*\(?([A-J])\)?[\.\):]?\s*$"]
    for p in pats:
        m = re.findall(p, answer_text, re.M)
        for x in reversed(m):
            if x in letters:
                return x
    # fall back: first standalone letter token in the text
    m = re.findall(r"(?<![A-Za-z])([A-J])(?![A-Za-z])", answer_text)
    for x in m:
        if x in letters:
            return x
    return None


def mcq_check(answer_text: str, gold_letter: str, n_options: int):
    got = extract_choice(answer_text, n_options)
    return got == gold_letter, f"got {got} vs {gold_letter}"


# ----------------------------------------------------------------------------- RULER NIAH / multikey / VT
def niah_check(answer_text: str, gold_list):
    ok = all(any(g in answer_text for g in ([x] if isinstance(x, str) else x)) for x in gold_list)
    return ok, f"need {gold_list} in response"


# ----------------------------------------------------------------------------- BFCL exec_simple
def parse_gt_call(gt: str):
    """Parse 'name(k=v, ...)' into (name, {k: python_literal})."""
    m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\((.*)\)\s*$", gt.strip(), re.S)
    if not m:
        return None, None
    name, args_s = m.group(1), m.group(2)
    try:
        call = ast.parse(f"{name}({args_s})", mode="eval").body
        kwargs = {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords}
        return name, kwargs
    except Exception:
        return name, None


def _loose_eq(a, b) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        return abs(float(a) - float(b)) <= 1e-4 * max(1.0, abs(float(b)))
    if isinstance(a, str) and isinstance(b, str):
        if a == b:
            return True
        try:
            return abs(float(a) - float(b)) <= 1e-6
        except Exception:
            return False
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_loose_eq(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_loose_eq(a[k], b[k]) for k in a)
    return a == b


def bfcl_check(tool_calls, gt_list):
    """tool_calls: list of OpenAI tool_call dicts from response, or None."""
    if not tool_calls:
        return False, "no tool_calls"
    name_gt, kwargs_gt = parse_gt_call(gt_list[0])
    tc = tool_calls[0]
    fn = tc.get("function") or tc.get("function_call") or {}
    name = fn.get("name")
    args = fn.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            return False, f"bad args json: {args[:80]}"
    args = args or {}
    if name != name_gt:
        return False, f"name {name} vs {name_gt}"
    if kwargs_gt is None:
        return True, "name ok (gt unparsed)"
    for k, v in kwargs_gt.items():
        if k not in args:
            return False, f"missing arg {k}"
        if not _loose_eq(args[k], v):
            return False, f"arg {k}: {args[k]!r} vs {v!r}"
    # extra args tolerated only if gt has them all and extras are superset? strict: no extra
    extra = set(args) - set(kwargs_gt)
    if extra:
        return False, f"extra args {sorted(extra)}"
    return True, "ok"


# ----------------------------------------------------------------------------- IFEval (official vendored code)
def ifeval_grade(rows, responses, mode="strict"):
    """rows: list of dicts from ifeval_input_data.jsonl; responses: dict key->text.
    Returns follow_all rate, per-instruction rate, per-example bool list."""
    import sys as _sys
    import os as _os
    vendor = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "vendor")
    if vendor not in _sys.path:
        _sys.path.insert(0, vendor)
    from instruction_following_eval import evaluation_lib
    outs = []
    for r in rows:
        inp = evaluation_lib.InputExample(key=r["key"], instruction_id_list=r["instruction_id_list"],
                                          prompt=r["prompt"], kwargs=r["kwargs"])
        resp = responses.get(r["key"], "")
        p2r = {r["prompt"]: resp}
        if mode == "strict":
            out = evaluation_lib.test_instruction_following_strict(inp, p2r)
        else:
            out = evaluation_lib.test_instruction_following_loose(inp, p2r)
        outs.append({"key": r["key"], "follow_all": bool(out.follow_all_instructions),
                     "follow_list": [bool(x) for x in out.follow_instruction_list]})
    n = max(1, len(outs))
    prompt_all = sum(o["follow_all"] for o in outs) / n
    all_flags = [f for o in outs for f in o["follow_list"]]
    inst_rate = sum(all_flags) / max(1, len(all_flags))
    return {"prompt_strict_rate" if mode == "strict" else "prompt_loose_rate": round(prompt_all, 4),
            "inst_rate": round(inst_rate, 4), "n": len(outs), "per_example": outs}
