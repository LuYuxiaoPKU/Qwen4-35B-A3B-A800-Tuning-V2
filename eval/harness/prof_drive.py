"""Drive torch-profiler sessions against the Qwen4 vLLM server (server-side, loopback).

The server must have been started with --profiler-config '{"profiler":"torch",...}'.
Modes (one profile session each, bracketed by POST /start_profile and /stop_profile):
  c1        one streaming decode request (DIGITS_PROMPT, 64 tokens)
  code_c1   one streaming decode request (CODE_PROMPT, 64 tokens)
  c8        eight concurrent streaming decode requests (DIGITS_PROMPT, 64 tokens each)
  prefill   one cold ~5000-token prefill + 32 output tokens (bench_probe scenario_prefill)

Usage (on the server):
  /data/q4/.venv-q4/bin/python /data/q4/bench_q4/eval/harness/prof_drive.py c1
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import os
import sys
import time
import urllib.request

HOST = os.environ.get("Q4_HOST", "127.0.0.1")
PORT = int(os.environ.get("Q4_PORT", "8125"))
KEY = os.environ.get("Q4_API_KEY", "sk-q4-CHANGE_ME")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_probe as bp  # noqa: E402
import client  # noqa: E402


def _post(path: str, body: dict | None = None) -> tuple[int, str]:
    data = json.dumps(body).encode() if body is not None else b"{}"
    req = urllib.request.Request(
        f"http://{HOST}:{PORT}{path}", data=data, method="POST",
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.status, r.read().decode("utf-8", "replace")[:300]


def _chat(prompt: str, max_tokens: int = 64):
    return client.chat([{"role": "user", "content": prompt}], max_tokens=max_tokens, temperature=0.0,
                       reasoning_effort="off", stream=True, ignore_eos=True, timeout=600)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "c1"
    prefix = sys.argv[2] if len(sys.argv) > 2 else mode
    r = _chat("Say hi.", 8)
    print("warmup:", r.error or f"ok {r.completion_tokens} tok", flush=True)
    time.sleep(1.0)

    st, body = _post("/start_profile", {"profile_prefix": prefix})
    print("start_profile:", st, body, flush=True)
    t0 = time.time()
    if mode == "c1":
        r = _chat(bp.DIGITS_PROMPT, 64)
        print("c1:", r.error or f"{r.completion_tokens} tok latency={r.latency:.2f}s", flush=True)
    elif mode == "code_c1":
        r = _chat(bp.CODE_PROMPT, 64)
        print("code_c1:", r.error or f"{r.completion_tokens} tok latency={r.latency:.2f}s", flush=True)
    elif mode == "c8":
        with cf.ThreadPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(_chat, bp.DIGITS_PROMPT, 64) for _ in range(8)]
            rs = [f.result() for f in futs]
        print("c8:", [x.error or f"{x.completion_tokens}tok/{x.latency:.2f}s" for x in rs], flush=True)
    elif mode == "prefill":
        out = bp.scenario_prefill(5000, out_tokens=32)
        print("prefill:", out, flush=True)
    else:
        raise SystemExit(f"unknown mode {mode}")
    print(f"workload took {time.time() - t0:.2f}s", flush=True)
    st, body = _post("/stop_profile")
    print("stop_profile:", st, body, flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
