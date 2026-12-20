#!/usr/bin/env bash
# Smoke test for Qwen4-35B-A3B-FP8 on A800: wait for /health, then send a simple chat request.
# Usage: bash smoke_q4.sh [port]
PORT="${PORT:-8125}"
HOST="${HOST:-127.0.0.1}"
KEY="${API_KEY:-sk-q4-CHANGE_ME}"
PY_BIN="${PY_BIN:-/data/q4/.venv-q4/bin/python}"

"$PY_BIN" - "$HOST" "$PORT" "$KEY" <<'PY'
import sys, json, time, urllib.request
host, port, key = sys.argv[1], sys.argv[2], sys.argv[3]
base = f"http://{host}:{port}"
t0 = time.time()
ok = False
while time.time() - t0 < 120:
    try:
        r = urllib.request.urlopen(base + "/health", timeout=5)
        if r.status == 200:
            ok = True; break
    except Exception:
        time.sleep(2)
print("health:", "OK" if ok else "TIMEOUT", "after %.1fs" % (time.time()-t0))
if not ok: sys.exit(1)
body = {
  "model": "qwen4-35b-a3b",
  "messages": [{"role": "user", "content": "Reply with exactly the two words: hello world"}],
  "max_tokens": 32, "temperature": 0.0,
  "chat_template_kwargs": {"reasoning_effort": "off"},
}
req = urllib.request.Request(base + "/v1/chat/completions",
    data=json.dumps(body).encode(),
    headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
t1 = time.time()
try:
    r = urllib.request.urlopen(req, timeout=300)
    d = json.loads(r.read())
    print("latency %.1fs" % (time.time()-t1))
    print("content:", json.dumps(d["choices"][0]["message"].get("content"))[:300])
    print("usage:", d.get("usage"))
except Exception as e:
    print("REQ ERR", repr(e)[:300])
    sys.exit(2)
PY
