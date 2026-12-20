"""Minimal OpenAI-compatible client for the Qwen4 vLLM server (local machine -> remote 8125).

Stdlib only (http.client) so it runs without extra deps. Supports chat + completion endpoints,
streaming SSE (to measure ITL/TPOT accurately), usage, and reasoning separation.

SSE notes (measured 2026-12-19 on vLLM 0.36 nightly Rust frontend):
  delta.reasoning  -> reasoning/thinking tokens (not `reasoning_content`)
  delta.content    -> final answer tokens
  usage only arrives in the final chunk when stream_options={"include_usage": True}
"""
from __future__ import annotations

import http.client
import json
import os
import socket
import time
from dataclasses import dataclass, field

DEFAULT_HOST = os.environ.get("Q4_HOST", "127.0.0.1")
DEFAULT_PORT = int(os.environ.get("Q4_PORT", "8125"))
DEFAULT_KEY = os.environ.get("Q4_API_KEY", "sk-q4-CHANGE_ME")
DEFAULT_MODEL = os.environ.get("Q4_MODEL", "qwen4-35b-a3b")


@dataclass
class ChatResult:
    content: str = ""
    reasoning: str = ""
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    reasoning_tokens: int | None = None
    tool_calls: list | None = None
    # timings (seconds, monotonic)
    t_start: float = 0.0
    t_first_token: float | None = None  # first non-empty delta (reasoning or content)
    t_first_content: float | None = None
    t_end: float = 0.0
    token_times: list[float] = field(default_factory=list)
    error: str | None = None
    raw_usage: dict | None = None
    metrics: dict | None = None  # response `metrics` (per-request timing + spec decode)

    @property
    def latency(self) -> float:
        return self.t_end - self.t_start

    @property
    def ttft(self) -> float | None:
        return None if self.t_first_token is None else self.t_first_token - self.t_start

    @property
    def ttfc(self) -> float | None:  # time to first content token
        return None if self.t_first_content is None else self.t_first_content - self.t_start

    def itls_ms(self) -> list[float]:
        ts = self.token_times
        return [(b - a) * 1000.0 for a, b in zip(ts, ts[1:])]

    def tpots_ms(self) -> list[float]:
        # inter-token intervals after the first token, per output token
        its = self.itls_ms()
        return its

    def decode_tps(self) -> float | None:
        """Steady-state decode tokens/s from first token to end (all tokens incl. reasoning)."""
        if self.t_first_token is None or self.t_end <= self.t_first_token:
            return None
        n = max(1, len(self.token_times) - 1)
        return n / (self.t_end - self.t_first_token)


def _parse_sse(resp, res: ChatResult):
    buf = b""
    while True:
        chunk = resp.read1(65536)
        if not chunk:
            break
        buf += chunk
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                continue
            try:
                j = json.loads(data)
            except Exception:
                continue
            if j.get("metrics"):
                res.metrics = j["metrics"]
            if j.get("usage"):
                res.raw_usage = j["usage"]
                res.prompt_tokens = j["usage"].get("prompt_tokens")
                res.completion_tokens = j["usage"].get("completion_tokens")
                det = j["usage"].get("completion_tokens_details") or {}
                res.reasoning_tokens = det.get("reasoning_tokens")
            for ch in j.get("choices", []) or []:
                delta = ch.get("delta") or {}
                now = time.monotonic()
                got = False
                if delta.get("reasoning"):
                    res.reasoning += delta["reasoning"]
                    got = True
                if delta.get("content"):
                    res.content += delta["content"]
                    if res.t_first_content is None:
                        res.t_first_content = now
                    got = True
                if delta.get("tool_calls"):
                    # merge streamed tool_call deltas by index (name arrives first, arguments later)
                    acc = res.tool_calls if res.tool_calls is not None else []
                    res.tool_calls = acc
                    for tc in delta["tool_calls"]:
                        idx = tc.get("index", len(acc))
                        while len(acc) <= idx:
                            acc.append({"id": None, "type": "function", "function": {"name": "", "arguments": ""}})
                        cur = acc[idx]
                        if tc.get("id"):
                            cur["id"] = tc["id"]
                        if tc.get("type"):
                            cur["type"] = tc["type"]
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            cur["function"]["name"] = (cur["function"].get("name") or "") + fn["name"]
                        if fn.get("arguments"):
                            cur["function"]["arguments"] = (cur["function"].get("arguments") or "") + fn["arguments"]
                    got = True
                if got:
                    if res.t_first_token is None:
                        res.t_first_token = now
                    res.token_times.append(now)
                if ch.get("finish_reason"):
                    res.finish_reason = ch["finish_reason"]


def chat(messages, *, host=DEFAULT_HOST, port=DEFAULT_PORT, key=DEFAULT_KEY, model=DEFAULT_MODEL,
         max_tokens=256, temperature=0.0, top_p=None, top_k=None, min_p=None, seed=None,
         reasoning_effort="off", tools=None, tool_choice=None, stream=True, timeout=600,
         extra=None, stop=None, ignore_eos=False, min_tokens=0, n_predict_extra=None) -> ChatResult:
    """POST /v1/chat/completions. reasoning_effort=None omits chat_template_kwargs (model default high)."""
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": stream,
    }
    if stream:
        body["stream_options"] = {"include_usage": True}
    if top_p is not None:
        body["top_p"] = top_p
    if top_k is not None:
        body["top_k"] = top_k
    if min_p is not None:
        body["min_p"] = min_p
    if seed is not None:
        body["seed"] = seed
    if reasoning_effort is not None:
        body["chat_template_kwargs"] = {"reasoning_effort": reasoning_effort}
    if tools:
        body["tools"] = tools
        if tool_choice:
            body["tool_choice"] = tool_choice
    if stop:
        body["stop"] = stop
    if ignore_eos:
        body["ignore_eos"] = True
    if min_tokens:
        body["min_tokens"] = min_tokens
    if extra:
        body.update(extra)
    return _post("/v1/chat/completions", body, host, port, key, stream, timeout)


def completion(prompt, *, host=DEFAULT_HOST, port=DEFAULT_PORT, key=DEFAULT_KEY, model=DEFAULT_MODEL,
               max_tokens=256, temperature=0.0, top_p=None, top_k=None, seed=None, stream=True,
               timeout=600, extra=None, ignore_eos=False, min_tokens=0, logprobs=None) -> ChatResult:
    body = {"model": model, "prompt": prompt, "max_tokens": max_tokens, "temperature": temperature,
            "stream": stream}
    if stream:
        body["stream_options"] = {"include_usage": True}
    if top_p is not None:
        body["top_p"] = top_p
    if top_k is not None:
        body["top_k"] = top_k
    if seed is not None:
        body["seed"] = seed
    if ignore_eos:
        body["ignore_eos"] = True
    if min_tokens:
        body["min_tokens"] = min_tokens
    if logprobs is not None:
        body["logprobs"] = logprobs
    if extra:
        body.update(extra)
    return _post("/v1/completions", body, host, port, key, stream, timeout)


def _post(path, body, host, port, key, stream, timeout) -> ChatResult:
    res = ChatResult(t_start=time.monotonic())
    payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
    try:
        conn = http.client.HTTPConnection(host, port, timeout=timeout)
        conn.request("POST", path, payload, {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
        })
        resp = conn.getresponse()
        if resp.status != 200:
            txt = resp.read().decode("utf-8", "replace")
            res.error = f"HTTP {resp.status}: {txt[:500]}"
            res.t_end = time.monotonic()
            conn.close()
            return res
        if stream and "event-stream" in (resp.getheader("content-type") or ""):
            _parse_sse(resp, res)
        else:
            raw = resp.read().decode("utf-8", "replace")
            try:
                j = json.loads(raw)
            except Exception:
                res.error = f"bad json: {raw[:300]}"
                conn.close()
                res.t_end = time.monotonic()
                return res
            if j.get("metrics"):
                res.metrics = j["metrics"]
            if j.get("usage"):
                res.raw_usage = j["usage"]
                res.prompt_tokens = j["usage"].get("prompt_tokens")
                res.completion_tokens = j["usage"].get("completion_tokens")
                det = j["usage"].get("completion_tokens_details") or {}
                res.reasoning_tokens = det.get("reasoning_tokens")
            chs = j.get("choices") or []
            if chs:
                ch = chs[0]
                msg = ch.get("message") or {}
                res.content = msg.get("content") or ""
                res.reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
                res.tool_calls = msg.get("tool_calls")
                res.finish_reason = ch.get("finish_reason")
            now = time.monotonic()
            res.t_first_token = now
            res.t_first_content = now if res.content else None
        conn.close()
    except (socket.timeout, ConnectionError, OSError) as e:
        res.error = f"{type(e).__name__}: {e}"
    res.t_end = time.monotonic()
    return res


def health(host=DEFAULT_HOST, port=DEFAULT_PORT, timeout=5) -> bool:
    try:
        c = http.client.HTTPConnection(host, port, timeout=timeout)
        c.request("GET", "/health")
        r = c.getresponse()
        r.read()
        c.close()
        return r.status == 200
    except Exception:
        return False
