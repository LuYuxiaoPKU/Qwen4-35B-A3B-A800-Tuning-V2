import os, time, sys, json
import torch

PY = sys.executable
res = {}
# pinned host->GPU bandwidth (1 GiB)
try:
    n = 256 * 1024 * 1024  # 1 GiB bf16
    host = torch.empty(n, dtype=torch.float16, pin_memory=True)
    gpu = torch.empty(n, dtype=torch.float16, device="cuda")
    for _ in range(2):
        gpu.copy_(host, non_blocking=True); torch.cuda.synchronize()
    ts = []
    for _ in range(5):
        s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
        s.record(); gpu.copy_(host, non_blocking=True); e.record(); torch.cuda.synchronize()
        ts.append(s.elapsed_time(e) / 1000.0)
    ts.sort()
    res["h2d_pinned_GBps"] = round((n * 2 / 1e9) / ts[2], 2)
    # GPU -> pinned host
    for _ in range(2):
        host.copy_(gpu, non_blocking=True); torch.cuda.synchronize()
    ts = []
    for _ in range(5):
        s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
        s.record(); host.copy_(gpu, non_blocking=True); e.record(); torch.cuda.synchronize()
        ts.append(s.elapsed_time(e) / 1000.0)
    ts.sort()
    res["d2h_pinned_GBps"] = round((n * 2 / 1e9) / ts[2], 2)
    del host, gpu
    torch.cuda.empty_cache()
except Exception as exc:
    res["h2d_error"] = repr(exc)

# disk: sequential 1 GiB write + direct read (O_DIRECT) on local /tmp and NFS /data8
def io_probe(path, size=1 << 30):
    out = {}
    try:
        fd = os.open(path, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o644)
        t0 = time.perf_counter(); w = 0; buf = os.urandom(1 << 20)
        try:
            while w < size:
                w += os.write(fd, buf)
            os.fsync(fd)
        finally:
            os.close(fd)
        out["write_GBps"] = round(size / 1e9 / (time.perf_counter() - t0), 2)
        # O_DIRECT read
        try:
            fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
            t0 = time.perf_counter(); r = 0; buf2 = bytearray(1 << 20)
            mv = memoryview(buf2)
            while r < size:
                k = os.preadv(fd, [mv], r)
                if k <= 0: break
                r += k
            os.close(fd)
            out["read_direct_GBps"] = round(r / 1e9 / (time.perf_counter() - t0), 2)
        except Exception as exc:
            out["read_direct_error"] = repr(exc)
            fd = os.open(path, os.O_RDONLY)
            t0 = time.perf_counter(); r = 0
            while True:
                b = os.read(fd, 1 << 20)
                if not b: break
                r += len(b)
            os.close(fd)
            out["read_buffered_GBps"] = round(r / 1e9 / (time.perf_counter() - t0), 2)
        os.unlink(path)
    except Exception as exc:
        out["error"] = repr(exc)
    return out

res["tmp_io"] = io_probe("/tmp/q4_hydration_1g.bin")
res["nfs_io"] = io_probe("/data/q4/bench_q4/_io_probe_1g.bin")
print(json.dumps(res, indent=1))
