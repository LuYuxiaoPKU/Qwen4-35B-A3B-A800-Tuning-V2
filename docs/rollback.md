# 回滚与参数切换手册 — Qwen4-35B-A3B-FP8 @ A800 80GB

> 所有调优项均是 **环境变量 / CLI 参数 / `SPEC_CONFIG` JSON** 层面的开关（无 venv 改动、无权重改动），回滚或切换档位只需调整启动参数并重启服务。

## 0. 当前默认推荐（`final_256k`）

一键启动（[`scripts/deploy_final_256k.sh`](../scripts/deploy_final_256k.sh)，需与 `exp_launch.sh` / `start_q4.sh` / `serve_q4.sh` 同目录；支持 `DRY_RUN=1` 预检及环境变量覆盖）：

```bash
API_KEY=<your-api-key> bash scripts/deploy_final_256k.sh
```

等价底层启动命令（直接调用 `scripts/serve_q4.sh`）：

```bash
MAXSEQS=64 GMEM=0.93 MOE_BACKEND=humming MAXLEN=262144 MNT=16384 \
  EXTRA_ARGS='--prefix-match-unit 64 --per-request-spec-decode-metrics summary --prefix-cache-retention-interval None --reasoning-effort-map {"medium":"high"} --enable-prompt-tokens-details' \
  SPEC_CONFIG='{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true,"draft_lm_head_quantization":"nvfp4_weight_only"}' \
  bash scripts/serve_q4.sh
```

- 启动基准：block 1088，KV 池 30.89 GiB / 1,312 blocks，`GPU KV cache size: 1,292,980 tokens（4.93×@262,144）`，复用缓存时 `/health` 就绪约 123–131 s。
- 实测指标：warm TTFT 中位 916–919 ms（范围 913–929 ms，6 循环稳定性 923–930 ms）、首个 follow-up settle hit 0.907 / 1.67–1.68 s、冷 252K 15.74–15.77 s、并发 4/8 wall 3.763 / 7.369 s；256K NIAH 36/36（[`eval/results/eval_final_256k/`](../eval/results/eval_final_256k/)）。
- 默认开关状态：`MAXSEQS=64`、`GMEM=0.93`、`MNT=16384`、`MOE_BACKEND=humming`、`--prefix-match-unit 64`、`--prefix-cache-retention-interval None`、MTP K=3 + `index_share` + draft 头 `nvfp4_weight_only`；主 KV 与 indexer 均为 `bf16`（无损）；调度器行为开关保持默认未改；`--use-replayssm`、HiSparse、KV offloading 均关闭；`--enable-flashinfer-autotune` 保持默认开启。

## 1. 一键回滚到各档

| 想回到 | 改动 | 结果（同口径实测） |
|---|---|---|
| 256K 容量优先（不降 KV 容量） | `MNT=16384` → `MNT=8192`，其余同默认 | KV 1,292,980 → **1,370,835**（5.23×）；warm TTFT 919 → 980 ms（贴 1000 ms 线）；冷 16.2 s |
| 256K 极限 TTFT（KV −10%） | `MNT=16384` → `MNT=32768` | warm 910 ms、conc4 3.735 / conc8 7.251 s；KV **1,160,923**（4.43×） |
| 256K 高余量（不吃满显存） | `GMEM=0.93` → `GMEM=0.90`（`MNT=16384` 保持） | KV 池按 0.90 档缩（b13：1,271,299 @0.90 无 MNT16K）；多 4 GiB 以上整卡余量 |
| 稳态成本优先（32K 口径） | `MAXLEN=32768` + `--use-replayssm`（b12_rssm） | 32K 口径全面正收益（c8 +5–10.6%、decode_c64 +19.2%）；**256K 口径 warm TTFT 997–1009 ms 越线，不用于 256K** |
| 回到 b13 256K 默认 | 去掉 `MNT=16384`（=8192）与 `--prefix-cache-retention-interval None`，其余同 | KV 1,370,835（5.23×）、warm 980–995 ms、**首个 follow-up hit 0.0（settle TTFT 16.3 s）** |
| 回到 b6_final（32K 无损基线） | `MAXSEQS=4 GMEM=0.90 MNT=8192 MAXLEN=32768`，去掉 `--use-replayssm`/`--prefix-match-unit 64`/`--per-request-spec-decode-metrics`/`--prefix-cache-retention-interval None`，SPEC 去掉 `draft_lm_head_quantization` | KV 768,877（23.46×@32K）、agent_c16 2544 tok/s；这是 `eval/results/eval_b6_final/` 的口径 |
| 回到官方配方（Hopper/Blackwell 原版） | 见 `reference/vllm-recipe-qwen4-35b-a3b.yaml`；A800 上需把 `--kv-cache-dtype nvfp4` 保留（可用）、`indexer_kv_dtype fp8` → bf16（SM80 不支持 fp8） | 未在 A800 上验证（官方 hardware 列表不含 A800） |

## 2. 单项开关回滚（每个新杠杆都是独立开关）

| 开关 | 打开时的作用 | 回滚（关闭） | 风险/边界 |
|---|---|---|---|
| `--prefix-cache-retention-interval None` | 稠密前缀 checkpoint：首个 follow-up 命中 0.0 → 0.907–0.937，settle TTFT 16.3 s → 1.24–1.68 s | 去掉该参数（回到默认 interval） | 只影响首次 follow-up 命中，warm 稳态不变；无额外 KV 池开销 |
| `MNT=16384`（`--max-num-batched-tokens`） | 12.6K fresh 尾一次装进一个 chunk，warm 980 → 919 ms（−6%），冷 −3% | 改回 `MNT=8192` | KV 池 −5.7%；更大 MNT=32768 再 −4.9%（1,160,923） |
| `GMEM=0.93` | KV 池 0.90 → 0.93：+7.8%（256K 口径） | 改回 `GMEM=0.90`（0.85 最保守） | 0.93 只留 3.99 GiB 整卡余量；同卡有别的进程时改回 0.90 |
| `MAXSEQS=64` | agent_c64 TTFT −67%、decode_c64 +37% | 改回 `MAXSEQS=4`（b6_final） | 需要 >64 并发热度用 `MAXSEQS=128`（无增益，只多 c128 档） |
| `--prefix-match-unit 64` | 64-token 粒度前缀匹配（warm TTFT 主要来源） | 去掉（块对齐 1088 粒度） | **与 HiSparse 互斥**；去掉后 agent_c16 TTFT 153 → 594 ms |
| `MOE_BACKEND=humming` | FP8 MoE humming 路径（b6_final 一部分） | 改回 `MOE_BACKEND=auto` | 与 marlin 混合，见 E10 |
| `SPEC_CONFIG ... "num_speculative_tokens":3, "index_share_for_mtp_iteration":true` | MTP K=3 + index share（decode 提速主项） | 去掉 `SPEC_CONFIG`（无投机，基线）或改 K=1/2 | — |
| `"draft_lm_head_quantization":"nvfp4_weight_only"` | drafter 头 nvfp4（每步字节 −75%） | 去掉该键（drafter 头 bf16）或换 `int4_per_group_32_asym` / fp8 | 有损只作用于 drafter 验证分布（target 仍 bf16） |
| `--per-request-spec-decode-metrics summary` | 每请求 spec decode 统计日志（只加日志，不改计算） | 去掉 | 观测用，可去 |
| `--reasoning-effort-map {"medium":"high"}` | OpenAI 顶层字段 `reasoning_effort: "medium"` 改写成 `high`（`/tokenize` 与 `high` 逐 token 相同）；`low/high/xhigh` 原样透传 | 去掉该参数 | 只作用于顶层字段；`chat_template_kwargs.reasoning_effort` 不走映射（传 `medium` 仍 400）；`minimal`/`max` 仍被 Qwen4 拒绝 |
| `--enable-prompt-tokens-details` | 响应 `usage.prompt_tokens_details` 带 `cached_tokens`（命中 token 数，块对齐）与 `created_cache_tokens`（本次写入缓存的 token 数）；流式需 `stream_options.include_usage` | 去掉该参数 | 默认关闭；只影响 usage 字段，不改计算/吞吐 |
| `KV_DTYPE=nvfp4`（**非默认，有损**） | KV +74%，1,340,396 tokens @32K | 改回 `KV_DTYPE=auto`（bf16） | 有损：gsm8k −6.5 题、ceval −2.8、ifeval strict −1.7 pt；默认关闭 |
| `EXTRA_ARGS` 加 `--use-replayssm`（**非默认**） | 32K 口径 +5–19%，KV +19.2%，块 1344 | 去掉 | 256K warm TTFT 越 1000 ms 线；startup +30 s（Triton 编译） |
| `EXTRA_ARGS` 加 `--compilation-config {"max_prefill_cudagraph_capture_tokens":8192}`（e5，可选） | agent_c32 TTFT −15~30%、digits2_c8 +3–5% | 去掉 | KV −6.4%；**@16384 反而 KV −16.9% 无增益（b14_pcg16k）** |
| `EXTRA_ARGS` 加 `--kv-offloading-size 24` + `EXTRA_ENV='VLLM_USE_SIMPLE_KV_OFFLOAD=1'` | 主机内存 KV 24 GiB（1019 CPU blocks） | 去掉 | warm 1005–1011 ms 越线；native 档（不加 SIMPLE 开关）在本 venv 启动失败（缺 `os.memfd_create`） |
| `--attention-config.hisparse_config {"auto_total_host_mem_gib":64}` | 主机稀疏 KV，+28% 容量（971,447 tokens） | 去掉 | 速度全面下降、与 pmu64 互斥；只在「容量 > 速度」时开 |
| 调度器行为开关（`--no-scheduler-reserve-full-isl`、`--long-prefill-token-threshold`、`--cache-aware-admission-window` 等） | **保持默认未改** | 无需回滚 | `lpt2048`、`caa64` 等实测均负收益或无效 |

## 3. 启动失败 / 异常的快速处置

- **启动失败**：检查 `LOG_DIR/server.log` 与 `start.log` 尾部报错；使用 `scripts/start_q4.sh` 时会自动清理旧 pidfile 与同端口进程，调整环境变量后重启即可。
- **OOM / 余量不足**：先把 `GMEM=0.93` 降到 `0.90`（多约 4 GiB 余量），或 `MNT=16384` → `8192`。
- **KV 不够（并发 256K 请求排队/被拒）**：`GMEM=0.90→0.93`（+7.8%）、`MNT=16384→8192`（+5.7%）、或开 `KV_DTYPE=nvfp4`（+74%，有损）。
- **服务进程被杀 / 机器重启**：用 §0 命令原样拉起（复用缓存约 123–131 s 就绪）；无需额外持久化状态。
- **warm TTFT > 1,000 ms**：依次检查 ① 是否误开了 `--use-replayssm` 或 `--kv-offloading-size`；② `--prefix-match-unit 64` 是否开启；③ `MNT` 是否 ≥ 16384；④ `--prefix-cache-retention-interval None` 是否生效。

## 4. 已知边界（不要误操作）

- 不要把 `KV_DTYPE=nvfp4`、`--kv-offloading-size`、`--use-replayssm`（256K 口径）、HiSparse 加进 256K 默认——它们分别是有损 / 越线 / 互斥的备选档。
- 不要在 venv 内直接打补丁；B 类（`kernel-iter` / `rk4v4` / session hydration）已评估为暂不做，详见 [`docs/research/2026-12-20-vllm-operator-tuning.md`](research/2026-12-20-vllm-operator-tuning.md) §3.1 E28–E30。
