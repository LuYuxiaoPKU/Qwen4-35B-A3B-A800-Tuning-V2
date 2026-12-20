# 环境事实（实测记录）

> 本文件记录实测软硬件基线、SM80 代码级适配证据与 API 契约（实测日期：2026-12）。

## 硬件与软件环境

| 项 | 值 | 来源 |
|---|---|---|
| GPU | 1 × NVIDIA A800 80GB PCIe，compute capability **sm80 (8.0)** | `nvidia-smi` |
| 驱动 | 595.71.05 | `nvidia-smi` |
| CPU | 144 核 Xeon Platinum 8360Y | `lscpu` |
| 主机内存 | 251 GB | `free -g` |
| Python 环境 | Python 3.13.2，vLLM `0.36.0rc1.dev418+g1d65a268a`（nightly）、PyTorch `2.14.0+cu132`、Transformers `5.27.1`、httpx `0.29.0`、aiohttp `3.14.5`、openai `3.74.1` | 实测 |
| CUDA | CUDA 13（venv 内 `nvidia/cu13`） | 实测 |
| `ulimit -l` | 32,965,260 KB（约 31 GiB memlock） | `ulimit -l` |
| 容器 | Docker 29.1.3（宿主机无 `nvidia-container-toolkit`，实验在裸机 venv 内运行） | 实测 |

## 模型权重

| 项 | 值 |
|---|---|
| 工件 | `Qwen/Qwen4-35B-A3B-FP8`（官方 FP8 block-128×128 量化，**有损**） |
| 大小 | 57 GB（33 个 safetensors 分片，55 个文件） |
| 下载来源 | ModelScope `Qwen/Qwen4-35B-A3B-FP8` |
| `architectures` | `["Qwen4MoeForConditionalGeneration"]`（注册在 vLLM main：`Qwen4ExpForConditionalGeneration`） |
| `model_type` | `qwen4_moe` |
| `hidden_size` | 2048 |
| `num_hidden_layers` | 40 |
| `num_experts` / top-k | 256 / 8 |
| `moe_intermediate_size` | 512 |
| `num_attention_heads` / kv | 16 / 2，head_dim 256 |
| `max_position_embeddings` | 1048576 |
| `vocab_size` | 248320 |
| `hc_count` | 4 |
| `ple_layer_ids` | `[2]` |
| `mtp_num_hidden_layers` | 1 |
| `quantization_config` | `fp8`，`weight_block_size [128,128]`，`activation_scheme dynamic`，`modules_to_not_convert` 含 `lm_head`/embed_tokens/hyper_connection 等 |

上游可达的替代工件：BF16 `Qwen/Qwen4-35B-A3B` 105.8 GiB（A800 80GB 放不下，官方 `vram_minimum_gb: 88`）；`nvidia/Qwen4-35B-A3B-NVFP4` 43.7 GiB（需 Blackwell NVFP4 内核，sm80 不可用）。

## sm80 适配要点（代码级证据，vLLM main）

| 项 | 证据 | 对 A800 的含义 |
|---|---|---|
| `qwen4_exp/nvidia/low_latency_gemm.py` | `QWEN4_EXP_SM80_GEMM_PLANS`（`(8,0)` 已在 `QWEN4_EXP_GEMM_PLANS_BY_CAPABILITY` 表中），注释“A800 (SM80) plans for Qwen4-35B-A3B TP=1” | 官方有 A800 专属 skinny GEMM 计划（bf16 才启用：`enable_qwen4_exp_low_latency_gemm` 要求 `dtype == torch.bfloat16`） |
| `qwen4_exp/nvidia/qsa_indexer.py:172-177` | `indexer_kv_dtype == "fp8"` 时 `if not current_platform.supports_fp8(): raise ValueError` | `supports_fp8()` = `has_device_capability(89)` → sm80 上必须 `--attention-config.indexer_kv_dtype bf16`（或 auto → 默认 bf16） |
| `qwen4_exp/nvidia/qsa.py:451-460` | `is_nvfp4` 时 `if not is_device_capability_family(100): return`（省略 workspace 初始化） | NVFP4 KV cache 在 sm80 上不能走 PrimTS 路径；实测 `KV_DTYPE=nvfp4` 可启动并走 `QWEN4_EXP_QSA_TRITON [kv_cache=nvfp4]`（有损，+74% KV；详见 `docs/research/2026-12-20-vllm-operator-tuning.md` §3.1 E4） |
| `qwen4_exp/nvidia/qsa.py:439-445` | `Qwen4ExpQSABackend.supported_kv_cache_dtypes = [auto, bfloat16, fp8, fp8_e4m3, nvfp4]`；`Qwen4ExpQSAImpl` 接受这些 dtype | 主 KV cache 可用 `auto`(bf16) / `fp8` / `fp8_e4m3` |
| `qwen4_exp/nvidia/qsa_indexer.py` | `QSARawKeyCache` 永远 bf16；`QSACompressedKeyCache` 的 dtype 由 `indexer_kv_dtype` 决定 | bf16 indexer 是默认 |
| `qwen4_exp/nvidia/model.py:344` | `if kernel_config.moe_backend in NATIVE_MEGA_MOE_BACKENDS: Qwen4ExpMegaMoeBlock else Qwen4ExpSparseMoeBlock` | MoE 有两条路：DeepGEMM MegaMoE（`moe_backend=deep_gemm_mega_moe`）或普通 fused MoE（Qwen3NextSparseMoeBlock，Triton/Cutlass） |
| `deep_gemm_mega_moe.py:242-270` `check_deep_gemm_mega_moe_supported` | **`elif not is_device_capability_family(100): raise NotImplementedError("DeepGEMM MegaMoE requires SM90 or SM100 GPUs.")`** | sm80 上 MegaMoE 路径不可用 → 必须走普通 MoE（`moe_backend` 不能是 `deep_gemm_mega_moe`） |
| `config/kernel.py:198` | `NATIVE_MEGA_MOE_BACKENDS = {"deep_gemm_mega_moe"}`；默认 `moe_backend="auto"` | 要看 `auto` 在 sm80 上会不会落到 mega；若会，显式指定 `--moe-backend triton` 之类 |
| `config/models.py` `Qwen4ExpForConditionalGenerationConfig` | 要求 `hc_count > 1`；`uses_ple_or_qsa` 时禁止 DBO/ubatch>1；Speculative 允许 `mtp/ngram/ngram_gpu`（cuda alike 还允许 dflash/dspark/extract_hidden_states） | 不要开 `--enable-dbo`；`ubatch_size` 必须 1 |
| `model_executor/kernels/linear/fp8/...` + `oracle/fp8.py` | `_POSSIBLE_FP8_BLOCK_KERNELS` 里含 `MarlinFp8LinearKernel`、`CutlassFp8BlockLinearKernel`、`TritonFp8BlockLinearKernel`、`DeepGemm...` 等，按优先级选择 | FP8 block-quant 在 sm80 上应能落 `Marlin`/`Triton`/`Cutlass` 之一，待启动日志确认 |
| `qwen4_exp/nvidia/ngram_embedding.py` | ngram/PLE 表支持 device/host/disk 三种存储，host 侧约 20.5 GB pinned（官方数字） | `ulimit -l` 31 GiB 够，但要留意 pinned memory |

## 服务接口与启动约定

- 默认监听端口：**8125**，对外模型名：`qwen4-35b-a3b`，鉴权由环境变量 `API_KEY` 控制（请自行设置强密钥）
- 启动与验证脚本：[`scripts/serve_q4.sh`](../scripts/serve_q4.sh)（核心启动器，支持环境变量覆盖）、[`scripts/start_q4.sh`](../scripts/start_q4.sh)（后台启停与等待 `/health`）、[`scripts/smoke_q4.sh`](../scripts/smoke_q4.sh)（冒烟测试）
- 思考开关：`{"chat_template_kwargs":{"reasoning_effort":"off"|"low"|"high"|"xhigh"}}`（默认 `high`）；流式 SSE 的思考字段名是 `delta.reasoning`（不是 `reasoning_content`）；`usage.completion_tokens_details.reasoning_tokens` 可用；支持 `stream_options.include_usage`
- 缓存命中回报（启用 `--enable-prompt-tokens-details` 后，vLLM 默认关闭）：响应 `usage.prompt_tokens_details` 含 `cached_tokens`（命中 token 数）与 `created_cache_tokens`（本次写入缓存数）；非流式与流式（`stream_options.include_usage`）均可返回
- `reasoning_effort` 映射（启用 `--reasoning-effort-map '{"medium":"high"}'` 后）：OpenAI 顶层字段 `reasoning_effort: "medium"` 改写成 `high`（`/tokenize` 结果与 `high` 逐 token 相同）；`chat_template_kwargs.reasoning_effort` 不走映射，传 `medium` 仍返回 400；顶层字段接受 `none/minimal/low/medium/high/xhigh/max`（`off` 需写在 `chat_template_kwargs` 或顶层用 `none`），`minimal`/`max` 仍被 Qwen4 拒绝

## 启动与首次推理实测（vLLM 0.36 nightly，sm80）

- 解析架构 `Qwen4MoeForConditionalGeneration`，`tokenizer_mode=qwen4`，Rust 前端（vllm-rs）加载 chat backend + qwen4 tool/reasoning parser；`--language-model-only` 生效（multimodal 限制全置 0）
- 后端选择（实测）：
  - MoE 40 层 → 默认 `MarlinExperts [w=float8_e4m3fn, a=none]`（调优默认改为 `--moe-backend humming`），sm80 上专家为 W8(FP8) 反量化 + bf16 激活（W8A16）
  - attention：`GDN_ATTN ×30`（FlashInfer CuTe-DSL sm80 kernel，JIT 编译 6 个，默认缓存于 `~/.cache/flashinfer/0.7.7/80/cached_ops`）、`QWEN4_EXP_QSA_TRITON ×10`、`QWEN4_EXP_QSA_INDEXER ×20`、`PLE_SHORT_CONV_ATTN ×1`
  - linear 271 项 `Qwen4ExpLowLatencyLinearMethod`（FP8 权重时 `_runtime_ok` 不满足 → 退回 `F.linear`；低延迟 GEMM 仅 bf16 生效）、`Qwen4ExpPLEFp8EmbeddingMethod` ×1（ngram embedding，host 驻留）、`Qwen4ExpLowLatencyEmbeddingMethod` ×1（lm_head）
- 基线显存（`GMEM=0.85`, `MAXLEN=32768`, 无投机）：权重+非 torch `36.57 GiB`，峰值激活 `1.07 GiB`，KV 池 `29.00 GiB`（1,355 blocks，`1,009,105 tokens`，`30.80×@32K`）；最终 `final_256k` 显存账单见 [`docs/vram-budget.md`](vram-budget.md)
- 启动耗时：首次冷启动（含 FlashInfer JIT）约 395 s；复用缓存后的 `final_256k` 稳态启动 `/health` 就绪约 **123–131 s**
- 推理期 Triton JIT：`_hc_down_partial_kernel`、`_hc_down_silu_epilogue_kernel`、`store_cache_checkpoints_kernel` 在首请求触发编译，正式测量前需先 warmup
- 冒烟：`smoke_q4.sh`（`reasoning_effort=off`）→ 正常回复，0.9 s，RC=0
- 基线 `vllm bench serve`（随机 1024→256，c1，n=8，ignore_eos，temp=0）：输出 138.7 tok/s（稳态 decode 148.9 tok/s），TPOT 6.73 ms，TTFT 中位 113 ms（p90 242 / p99 404），e2e 中位 2,570 ms

## 数据与评测集（本地 `eval/_raw/`，来源 hf-mirror）

| 集合 | 文件 | 规模 | 用途 |
|---|---|---|---|
| HumanEval | `humaneval.parquet` | 164 | 代码 pass@1 |
| HumanEval+ | `humanevalplus_test.jsonl` | 164 | 代码加严测试 |
| GSM8K (test) | `gsm8k.parquet` | 1319 | 数学精确匹配（取子集） |
| MMLU-Pro (test/val) | `mmlupro.parquet` / `mmlupro_val.parquet` | 12032 / 70 | 知识多选 |
| IFEval | `ifeval_input_data.jsonl` | 541 | 指令遵循规则 |
| RULER-8K | `ruler8k_niah1/mk1/vt.parquet` | 500 each | 长上下文检索 |
| BFCL v3 exec_simple | `bfcl_exec_simple.json`（实为 JSONL 100 行） | 100 | 工具调用 |
| AIME25 | `aime25_test.jsonl` | 30 | 竞赛数学 |
| C-Eval | `ceval_computer_network_test.parquet` 等 | 171（单科） | 中文问答 |
| MT-Bench prompts | `mt_bench_question.jsonl` | 80×2 轮 | 对话/写作探针 |
