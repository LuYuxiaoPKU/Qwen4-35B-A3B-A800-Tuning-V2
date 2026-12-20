# 显存预算表（VRAM Budget）— Qwen4-35B-A3B-FP8 @ A800 80GB

> 状态：**已用启动日志 + nvidia-smi 实测回填**（2026-12-19，首配置 smoke/基线）。
> 证据级别标注：实测 / 推算 / 官方数字。

## 基础账单（A800 80GB，整卡口径，`--gpu-memory-utilization 0.85`）

| 项目 | 公式/来源 | 数值 GiB | 备注 |
|---|---|---:|---|
| 设备常驻权重（FP8）+ 非 torch 消耗 | `Actual usage is 36.57 GiB for consumed memory (weights + non-torch)`（启动日志） | 36.57 | 实测；官方 39.7 GB(≈37.0 GiB) 吻合 |
| 峰值激活 | `1.07 GiB peak activations`（profile 时） | 1.07 | 实测；MNT=8192 |
| KV 池（QSA + GDN 状态 + PLE conv） | `Extended KV cache to 1355 blocks (29.00 GiB)`；`GPU KV cache size: 1,009,105 tokens` | 29.00 | 实测；block=1088 tokens，6 组 (1088,1088,1088,1088,4,1088)，BLNHC |
| CUDA graph 池 | Breakable CUDA graph，PIECEWISE 4 + FULL 3 | 0.12 | 实测（日志 `CUDA graphs 2.0s` 行） |
| 运行时/其他 torch 预留 | 日志 `Memory after warmup: 41.94 GiB free, 0.04 GiB committed to KV, 1.63 GiB kept for transient activations` | ~1.5 | 实测 |
| **整卡 gpu_memory_utilization 记账上限** | 0.85 × 80 GiB → `caps this instance at 67.36 GiB`，保留 10.33 GiB | 67.36 | 实测（日志 `gpu_memory_utilization=0.85 caps ...`） |
| 稳态整卡占用（nvidia-smi） | 68893 MiB / 81920 MiB（空闲时 62.7 W，0%） | 67.28 | 实测；含 CUDA context |
| 驱动/桌面余量 | 无桌面进程 | ~0 | 实测 |

主机内存：PLE n-gram 表（`Qwen4ExpPLEFp8EmbeddingMethod`）在 host 驻留，官方数字约 **20.5 GB**；`ulimit -l` 31 GiB 足够。

## KV 每 token 字节（实测口径）

- 实测总 KV 池 29.00 GiB / 1,009,105 tokens ≈ **30.9 KiB/token**（**推算**自容量，非纯线性：含 30 层 GDN 固定状态 + 10 层 QSA 稀疏预算 + PLE conv）。
- QSA 全宽账（推算）：10 层 × 2(K,V) × 2 heads × 256 dim × 2 B(bf16) = 20 KiB/token；fp8 KV 减半 = 10 KiB/token。
- 32K × max-num-seqs 4 = 131K tokens → 只占 KV 池约 13%；池子容量由 `gpu-memory-utilization` 决定：0.85→29 GiB；提高到 0.90/0.92 可再挤出 KV 池（但 32K 并发 4 用不完，收益是并发上限/前缀缓存空间）。

## 参数扫描记录

| 配置名 | 上下文 | chunk | 专家缓存 | CPU 线程 | KV 精度/驻留 | 整卡峰值 MiB | decode | prefill | 备注 |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| smoke/基线（2026-12-19） | 32768 | 8192 | n/a（vLLM 无专家缓存） | n/a | auto(bf16) | 68893（启动后空闲） | c1 138.7 tok/s（随机 i1024→o256，n=8，TPOT 6.73 ms） | TTFT 113 ms @~1000 tok c1 | MAXSEQS=4，MTP=0，moe=MarlinExperts(W8A16)，`--language-model-only` |


## 最终配置：GMEM 0.90（b6_final / b9_ms64）、GMEM 0.93（b13 256K）与 GMEM 0.93 + MNT=16384（b15 256K 默认）口径

| 项目 | GMEM 0.90（MAXLEN 32768） | GMEM 0.93（MAXLEN 262144，b13） | GMEM 0.93 + MNT=16384（b15 256K 默认） | 备注 |
|---|---:|---:|---:|---|
| gpu_memory_utilization 记账上限 | 71.33 GiB（0.90×80） | 73.7 GiB（0.93×80） | 73.7 GiB（0.93×80） | 日志 `caps this instance at …, keeping … of free device memory out of the KV cache` |
| KV 池 | 30.93 GiB，1314 blocks → **768,877 tokens（23.46×@32K）**（b9_ms64：757,174 / 1290 blocks） | 32.75 GiB，1391 blocks → **1,370,835 tokens（5.23×@262,144）**；block=1088 | 30.89 GiB，1312 blocks → **1,292,980 tokens（4.93×@262,144）**；block=1088 | 实测启动日志；b13_ms64_256k（gmem 0.90, MAXLEN 262144）为 1,271,299 / 4.85×；`MNT=32768` 为 1,160,923 / 4.43×（27.73 GiB） |
| `--use-replayssm` 时（b13_rssm_256k，gmem 0.90） | b12_rssm 902,844 / 27.55×@32K，1047 blocks×1344 | 1,309,465 / 5.00×@262,144（1044 blocks×1344，30.36 GiB） | — | block 1344 |
| 权重+非 torch（FP8） | 36.57 GiB | 37.87 GiB | 37.87 GiB | 后者含 CUDAGraph/激活记账差 |
| 峰值激活 | ~1.07 GiB（MNT=8192） | 1.03 GiB | 1.03 GiB（MNT=16384 的 −1.86 GiB KV 差额即更大激活/图工作区） | CUDAGraph 1.54 GiB |
| 余量（保留未计入 KV） | 6.37 GiB | **3.99 GiB** | ~5.9 GiB（KV 池比 b13 少 1.86 GiB） | b13/b14/b15 探针 + 256K prompt 全流程无 OOM |

- 说明：`--gpu-memory-utilization 0.90` 相对 0.85 的收益是 KV 容量 +11.9%（686,957 → 768,877 tokens）；0.93 相对 0.90 再 +7.8%（256K 口径 1,271,299 → 1,370,835），速度持平。
- `MNT=16384` 用 −5.7% KV 池（1,370,835 → 1,292,980）换 warm TTFT 980 → 919 ms（−6%）与首个 follow-up 命中（配 `--prefix-cache-retention-interval None`）；`GMEM=0.94 + MNT=16384` 可把 KV 恢复到 1,325,502（5.06×）但 TTFT/并发无增益、余量更小。
- 失效边界：若同卡有其它进程占用显存，0.93 仅 3.99 GiB 余量更易 OOM（0.90 更稳）。
- 主机内存 KV 层（`--kv-offloading-size`）**未计入**：native OffloadingConnector 在当前 Python 3.13 环境因 `os.memfd_create` 缺失启动失败；`VLLM_USE_SIMPLE_KV_OFFLOAD=1` + 24 GiB 可启动（1,019 CPU blocks，`cudaHostRegister` 固定）但越 1,000 ms TTFT 线且无并发收益，不进最终配置。
