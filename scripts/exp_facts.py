"""Parse a vLLM server.log and print experiment facts (config actually applied + startup timings)."""
import re, sys

path = sys.argv[1]
txt = open(path, encoding="utf-8", errors="replace").read()
lines = txt.splitlines()
print("log_lines:", len(lines))

def find(pat, n=3):
    out = []
    for l in lines:
        if re.search(pat, l):
            out.append(l.strip())
            if len(out) >= n:
                break
    return out

for pat, n in [(r"non-default args", 1), (r"Backends selected", 1), (r"^\S.*\|\s+\d+\s+\|", 0)]:
    pass

m = re.search(r"non-default args: (\{.*)", txt)
if m:
    s = m.group(1)
    for key in ("max_num_seqs", "max_num_batched_tokens", "speculative_config", "kv_cache_dtype", "moe_backend",
                "gpu_memory_utilization", "async_scheduling", "enable_prefix_caching", "compilation_config",
                "profiler_config", "kv_transfer_config"):
        mm = re.search(r"'" + key + r"': (.*?)(?:, '|\}\)$)", s)
        if mm:
            print(f"arg {key}: {mm.group(1)[:300]}")

spec = find(r"speculative_config=", 1)
if spec:
    print("engine_spec:", spec[0][-400:])

blk = re.search(r"Backends selected for .*?\n(.*?)\n\n", txt, re.S)
if blk:
    for l in blk.group(0).splitlines():
        if re.search(r"moe|attention|linear\s+\|", l):
            print("be:", re.sub(r"^\S+\s+INFO\s+\S+\s+\S+\s+\[utils\.py:\d+\]\s+", "", l).strip()[:200])

for pat in (r"GPU KV cache size", r"Maximum concurrency", r"Extended KV cache", r"Actual usage is", r"Worker startup took",
            r"init engine .* took", r"Graph capturing finished", r"Resolved Engram configuration",
            r"Capturing CUDA graphs \(FULL\).*100%", r"Capturing CUDA graphs \(PIECEWISE\).*100%",
            r"JIT kernel warmup finished", r"Loading model from scratch", r"Model loading took"):
    for l in find(pat, 1):
        print("fact:", re.sub(r"^\S+\s+(INFO|WARNING)\s+\S+\s+\S+\s+\[[^\]]+\]\s+", "", l)[:260])

for l in lines:
    if ("ERROR" in l or "Traceback" in l or "raise " in l) and "access_log" not in l:
        print("ERR:", l[:300])
        break

# healthy timing from start.log if present
if len(sys.argv) > 2:
    try:
        st = open(sys.argv[2], encoding="utf-8", errors="replace").read()
        for l in st.splitlines():
            if "healthy after" in l or "process exited" in l or "TIMEOUT" in l:
                print("start:", l.strip()[:200])
    except FileNotFoundError:
        print("start: (no start.log yet)")
