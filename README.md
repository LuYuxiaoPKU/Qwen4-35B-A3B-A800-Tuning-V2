# Qwen4-35B-A3B-FP8 on NVIDIA A800 80GB (SM80)

在单卡 **NVIDIA A800 80GB PCIe（SM80）** 上基于原版 **vLLM `0.36.0rc1.dev418`（nightly）** 运行 `Qwen/Qwen4-35B-A3B-FP8` 的适配方案与调优配置（不修改引擎源码与模型权重，无损 BF16 KV，默认支持 **256K** 上下文）。

> A800（SM80）不在 vLLM 官方配方硬件列表中；本项目为纯配置/开关层面的实验性适配，对比上游快照见 [`reference/vllm-recipe-qwen4-35b-a3b.yaml`](reference/vllm-recipe-qwen4-35b-a3b.yaml)。

## 快速启动

默认生产配方 `final_256k`（`MAXLEN=262144`, `GMEM=0.93`, `MAXSEQS=64`, `MNT=16384`, `MOE_BACKEND=humming`, MTP K=3 + `index_share` + NVFP4 draft `lm_head`, BF16 KV）：

```bash
API_KEY=<your-api-key> bash scripts/deploy_final_256k.sh
```

- 预检不启动：`DRY_RUN=1 bash scripts/deploy_final_256k.sh`
- 可通过环境变量覆盖 `VENV` / `MODEL` / `LOG_ROOT` / `PORT` / `MAXSEQS` / `GMEM` / `MNT` / `SPEC_CONFIG` / `EXTRA_ARGS`；等价底层启动器为 [`scripts/serve_q4.sh`](scripts/serve_q4.sh)。
- 其余档位（32K `ReplaySSM` 吞吐档、256K 容量优先、有损 `nvfp4` KV 等）与回滚命令见 [`docs/rollback.md`](docs/rollback.md)。

## 核心实测结果

| 指标 | 基线（SM80 初始默认） | 调优后 | 提升 |
|---|---:|---:|---:|
| 单流 decode（`digits` / `code`） | 148.9 / 148.9 tok/s | 245.0 / 347.3 tok/s（32K `b6_final`） | **+64.5% / +133.2%** |
| 8 并发聚合（`digits` / `code`） | 449.4 / 421.4 tok/s | 1,232.8 / 1,359.4 tok/s（`b12_rssm` 达 1,346.6 / 1,615.6） | **+174.3% / +222.6%**（`b12_rssm` **+199.6% / +283.4%**） |
| 16 并发 Agent 共享前缀 TTFT | 1,144.9 ms | 152.3 ms（聚合 2,544.4 tok/s） | **−86.7%**（吞吐 **+124.2%**） |
| 256K warm TTFT（240K 前缀，95% 命中） | 984.7 ms（256K 初期） | **916.3–919.0 ms**（`final_256k`） | **−6.7% ~ −6.9%**（< 1 s） |
| 256K 首个 follow-up 命中 / TTFT | 0.0 / ~16.3 s | **0.907 / 1.67–1.68 s** | 命中 **+90.7 pt** / TTFT **−89.7% ~ −89.8%** |
| KV 容量（`final_256k`，BF16 KV） | — | **1,292,980 tokens（4.93×@262K）** | 无损 |
| 质量门（11 项核心基准 + 256K NIAH） | `eval_base` | 全项复测噪声内 + NIAH **36/36** | 通过 |

> 32K 与 256K 使用不同探针口径，具体条件与完整数据见 `eval/results/` 与下列文档。

## 文档与目录

- [`docs/environment.md`](docs/environment.md) — 软硬件基线、SM80 适配证据与 API 说明
- [`docs/vram-budget.md`](docs/vram-budget.md) — 显存预算实测账单
- [`docs/rollback.md`](docs/rollback.md) — 分档切换、单项开关回滚与故障处置
- [`docs/analysis/2026-12-20-roofline.md`](docs/analysis/2026-12-20-roofline.md) — Roofline 理论极限与瓶颈分析
- [`docs/research/2026-12-20-vllm-operator-tuning.md`](docs/research/2026-12-20-vllm-operator-tuning.md) — 算子/内核研究与 E1–E30 候选实测总表
- [`scripts/`](scripts/) — 一键部署、启停、微基准与稳定性探针
- [`eval/`](eval/) — 评测工装、Profiler trace 与原始结果 JSON
- [`reference/`](reference/) — 上游 vLLM 配方快照（只读）

> 本仓库不包含模型权重与第三方原始评测数据；使用 `Qwen/Qwen4-35B-A3B-FP8` 及各公开数据集请遵循其上游许可证。
