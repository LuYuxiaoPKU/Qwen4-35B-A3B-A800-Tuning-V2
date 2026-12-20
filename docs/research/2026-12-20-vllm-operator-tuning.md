# vLLM 算子/内核级调优研究报告 — Qwen4-35B-A3B-FP8 @ A800 80GB PCIe (SM80)

- 日期：2026-12-20
- 研究对象：`Qwen/Qwen4-35B-A3B-FP8`（`Qwen4ExpForConditionalGeneration`），单卡 TP=1，A800 80GB PCIe（SM80 / compute capability 8.0），vLLM `0.36.0rc1.dev418+g1d65a268a`（nightly），torch `2.14.0+cu132`，flashinfer `0.7.7`，humming `0.1.21.post1`，triton `3.8.0`，quack `0.6.5`，`nvidia_cutlass_dsl` `4.8.0`
- 源码根：下文 `$SP` 指代当前环境 `site-packages/vllm`
- 标注约定：
  - **[实测]**：来自本机回环基准与 `eval/results/probe_*.json` 的真机测量；
  - **[源码]**：直接读取的安装版 vLLM / flashinfer / humming 源码行号；
  - **[推断]**：由源码或 roofline 推导。
- 噪声口径 **[实测]**：回环短探针 `n=3` 的噪声底 ±2%；`c8` / 高并发场景复测噪声约 ±3–8%；短上下文 warm TTFT 呈双峰（~35 ms 正常，偶发 ~90 ms / ~490–524 ms 长尾）；greedy 输出在该技术栈上非逐位确定（Marlin MoE atomic-add 累加顺序 + 图捕获路径变化），质量对比看同配置多次复测的统计分布而非逐位相等。

---

## 0. 结论摘要（TL;DR）

1. **最终默认生产配置 `final_256k`（256K 上下文，无损 KV）** **[实测]**：`MAXSEQS=64 GMEM=0.93 MOE_BACKEND=humming MAXLEN=262144 MNT=16384`，`EXTRA_ARGS='--prefix-match-unit 64 --per-request-spec-decode-metrics summary --prefix-cache-retention-interval None'`，`SPEC_CONFIG` 为 MTP K=3 + `index_share_for_mtp_iteration=true` + `draft_lm_head_quantization="nvfp4_weight_only"`（完整部署命令见 [`README.md`](../../README.md) 与 [`docs/rollback.md`](../rollback.md) §0）。实测 KV **1,292,980 tokens（4.93×@262K）**、warm TTFT **913–929 ms**（在线复测中位 916.3 ms）、首个 follow-up settle hit **0.907**（1.67–1.68 s）、256K NIAH **36/36**。
2. **收益最大的算子级杠杆是 `draft_lm_head_quantization: "nvfp4_weight_only"`** **[实测]**：将 MTP drafter 复制的 BF16 `lm_head`（248320×2048，1.017 GB）量化为 NVFP4 W4A16，每步必读字节减少 ~0.77 GB，单流 +10–12%、c8 +3–8%，target 模型 BF16 验证与采样分布不变。
3. **256K 口径与 32K 口径的关键分叉** **[实测]**：
   - `MNT=16384`：256K 下 12.6K fresh 尾一次装入单 chunk，warm TTFT 980 → **919 ms**（−6%），代价 KV −5.7%；
   - `--prefix-cache-retention-interval None`：修复 priming 后首个 follow-up 缓存不可见（settle hit 0.0 → **0.907–0.937**，TTFT 16.3 s → 1.24–1.68 s）；
   - `--use-replayssm`：**32K 口径全面正收益**（KV +19.2%，并发吞吐最高 +19.2%），但 **256K 口径 warm TTFT 997–1,009 ms 越 1,000 ms 线**，仅用于 32K 吞吐档。
4. **SM80 内核层面的评估闭环** **[实测]**：SM80 skinny GEMM 计划补 M=3–16 已被微基准否决（E3）；Hyperconnection Triton `kernel-iter` 41 候选无一通过 slow 筛选（E28）；`rk4v4` 4-bit KV 有损（attention 输出相对误差 ~10%）且无原生 kernel（E29）；Session Hydration 仅惠及重启冷启动且无原生接口（E30）。
5. **容量有损备选** **[实测]**：`KV_DTYPE=nvfp4` 在 SM80 可运行（KV +74% 到 1,340,396@32K），但质量门显示 GSM8K −6.5 题、C-Eval −2.8、IFEval strict −1.7 pt，**不纳入无损默认配方**。

---

## 1. 热路径算子/内核清单

### 1.1 模型前向结构（代码入口）

| 结构 | 源码位置 [源码] | 说明 |
|---|---|---|
| 顶层模型 `Qwen4ExpForConditionalGeneration` | `$SP/models/qwen4_exp/nvidia/model.py:1103`（`Qwen4ExpForCausalLM` 在 `:840`，均 `SupportsReplaySSM`） | 文本+视觉；本部署 `--language-model-only` |
| 40 层 decoder `Qwen4ExpDecoderLayer` | `model.py:271`；linear_attn=`QwenGatedDeltaNetAttention` `:309`；self_attn QSA `:331`；mlp=`Qwen4ExpSparseMoeBlock` `:347`；attn_hc/ple `:387-412`；mlp_hc `:428-431` | 30 层 GDN 线性注意力 + 10 层 QSA 稀疏全注意力；每层带 Hyper-Connection（hc_count=4） |
| MoE block `Qwen4ExpSparseMoeBlock` | `model.py:183`（继承 `Qwen3NextSparseMoeBlock`）；`defer_shared_add=False` `:188`；shared-expert aux stream `:201-202`（`envs.VLLM_DISABLE_SHARED_EXPERTS_STREAM`）；threshold 判断 `:248`（`envs.VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD`）；`VLLM_MOE_SKIP_PADDING` `:664`（SP only） | 256 routed experts top-8 + shared expert（moe_intermediate 512） |
| lm_head | `model.py:890` `ParallelLMHead`（bf16、untied）；`compute_logits` `:1068` | 248320×2048，**每 decode 步必读** |
| 低延迟 GEMM 注入 | `model.py:903` `enable_qwen4_exp_low_latency_gemm(self, self.model_config.dtype)`；`request_hc_down_silu_warmup` `:908`；`use_replayssm` `:982`/`:1006` | 把 UnquantizedLinearMethod / UnquantizedEmbeddingMethod 换成 Qwen4 low-latency 方法（见 1.3.1） |
| MTP drafter `Qwen4ExpMTP` | `$SP/models/qwen4_exp/nvidia/mtp.py:444`；`lm_head` 默认 None `:479`（复用 target 头或量化副本）；low-latency 注入 `:486`；`compute_logits` `:509-515` | 1 层 draft（256 experts MoE + dense）；`draft_lm_head_quantization` 在这里生效 |
| PLE / Engram | `$SP/config/engram.py:53`（`EngramConfig`，`cpu_offload=True` `:56`，`disk_offload=False` `:60`，`use_thp=False` `:79`，`peer_group_size=0` `:85`）；PLE 层 `ple_layer_ids=[2]` | `ngram_embedding` 20.5 GB fp8 驻留主机 pinned 内存，每 token 稀疏查表 |

### 1.2 基线启动日志中实际选中的后端 [实测/日志]

| 组件 | 数量 | 选中后端/内核 | 备注 |
|---|---:|---|---|
| GDN linear attention | 30 | `GDN_ATTN`（FlashInfer CuTe-DSL，K=V=128） | 日志行 42 `Using FlashInfer GDN prefill kernel (requested=auto, head_k_dim=128)`；行 43 `GDN spec decode kernel: cuda` |
| PLE short conv attention | 1 | `PLE_SHORT_CONV_ATTN` | |
| QSA sparse attention | 10 | `QWEN4_EXP_QSA_TRITON` | |
| QSA indexer | 20 | `QWEN4_EXP_QSA_INDEXER` | |
| 未量化线性层（bf16） | 193 | `unquantized [w=bfloat16]` | 大部分 `LinearBase` 走 low-latency skinny GEMM（1.3.1） |
| Qwen4 low-latency linear | 271 | `Qwen4ExpLowLatencyLinearMethod` | |
| PLE FP8 embedding | 1 | `Qwen4ExpPLEFp8EmbeddingMethod` | |
| lm_head embedding | 1 | `Qwen4ExpLowLatencyEmbeddingMethod` | bf16 248320×2048 |
| MoE（40 层） | 40 | `MarlinExperts [w=float8_e4m3fn, a=none]` | FP8 block-128 → W8A16，bf16 激活（SM80 无原生 FP8）；日志警告 “GPU does not have native support for FP8 computation…” |
| MTP 层 | 1 层 | 1× QSA_TRITON、2× INDEXER、9× LowLatencyLinearMethod、6× unquantized、1× LowLatencyEmbeddingMethod lm_head、1× MarlinExperts | |
| 采样 | — | FlashInfer top-p & top-k（日志行 121） | `VLLM_USE_FLASHINFER_SAMPLER=True` |
| 调度/图 | — | chunked prefill `max_num_batched_tokens=8192`（行 21）；`VLLM_USE_BREAKABLE_CUDAGRAPH=1` 自动开启（行 23/101）；`async_scheduling` 自动 True（`$SP/config/vllm.py:2019-2046`，[推断] 由 b4_async_off 反证）；`max_cudagraph_capture_size=64`（ms8）/128（ms32） | KV block=1088，BLNHC 布局（行 123） |
| KV cache | — | 686,957 tokens（ms8, GMEM 0.85, 20.96x@32K）；768,877（b6_final ms32 GMEM 0.90） | |

### 1.3 各算子族细节（源码 + profiler 证据）

profiler 基线（`eval/prof/` trace，e3 配置 ms8 K=3，18 稳态步平均，c1 每步 12.7 ms，GPU 忙 93–95%）[实测]：

| 家族 | ms/步 | 占比 | 调用/步 | 说明 |
|---|---:|---:|---:|---|
| skinny_gemm 合计 | 4.536 | 38.4% | 259.8 | lm_head 1.636（3×545µs draft M=1）+ in_proj_qkvz 1.231（30×41µs）+ qkv_proj 0.386 + shared gate_up 0.323 + router 0.304 + in_proj_ba 0.153 + 其余 |
| marlin_moe（W8A16） | 1.949 | 16.5% | 86.3 | 平均 22.6 µs/次 |
| cutlass 64x64x6（cuBLAS） | 0.634 | 5.4% | 41.1 | target forward 的 out_proj / in_proj（M=4 未进 skinny 计划） |
| ampere s16816gemm（cuBLAS） | 0.618 | 5.2% | 2.0 | 309–586 µs/次：**target lm_head M=4 未进 skinny 计划** |
| hc_up_gate_mix_smallm | 0.560 | 4.7% | 90.3 | |
| gdn_decode_post_conv_mtp | 0.537 | — | 30 | |
| _hc_down_partial / _hc_combine_norm / _hc_down_silu_epilogue | 0.501/0.265/0.232 | | | |
| qsa | 0.312 | | | |
| act_and_mul / moe_align_block / topkGating / moe_sum | 0.254/0.239/0.235/0.107 | | | |
| count_sort / causal_conv1d_update / splitKreduce / elementwise / memcpy | 0.130/0.129/0.102/0.170/0.097 | | | |

c8（14.58 ms/步）[实测]：cuBLAS ampere 3.750（22.7%）、marlin 3.155（19.1%）、other cutlass bf16 relu gemm 2.466（15%）、gdn 1.768（10.7%）、hc_up_gate_mix_triton 0.775、cutlass 64x64x6 0.775、splitKreduce 0.707、skinny 仅 0.044（M=32 超出计划）。

prefill（5011 token，158.8 ms wall / 120 ms GPU busy，24% idle）[实测]：marlin_moe 37.49（31.2%）、cuBLAS ampere 32.18（26.8%）、qsa 21.01（17.5%）、gdn 10.11（8.4%）、hc_up_gate_mix_triton 5.81、_hc_combine_norm 5.31。

#### 1.3.1 低延迟 decode GEMM（SM80 skinny GEMM）[源码+实测]
- 文件：`$SP/models/qwen4_exp/nvidia/low_latency_gemm.py`（与仓库 `eval/reference/low_latency_gemm.py` sha256 一致）。
- `QWEN4_EXP_SM80_GEMM_PLANS` `:876-963`：按 `(N,K)` 形状给出 `SkinnyGemmConfig(num_rows=block_size…)` 的 M 列表：
  - `(1,2048)` router/shared gate：M 1,2,3,4,6,8,12；
  - `(64,2048)` in_proj_ba：M 1..4,6,8,12；
  - `(256,2048)` router：M 1..4,6,8,…；
  - `(1024,2048)`：M{1,2,3,4,6,8}；`(2048,512)`/`(2048,2048)`：M1..4；`(2048,4096)` out_proj：M1,2；
  - `(9856,2048)` qkv_proj+index_qk：M 1,2,3,4,6；`(12288,2048)` in_proj_qkvz：M 1,2,3,4,6；`(256,8192)` hc_mixer.down：M1..4；
  - **`(248320,2048)` lm_head：只覆盖 M=1（`SkinnyGemmConfig(1,64,1,k_unroll=2,static_k=2048)`）和 M=2（`(2,64,2,…)`）** `:959-962`。
- 分派：`QWEN4_EXP_GEMM_PLANS_BY_CAPABILITY` `:1043-1052`（`(8,0)→SM80`）；`_qwen4_exp_low_latency_gemm` `:1104`（`_runtime_ok` `:1060`；未命中计划回退 `F.linear` `:1132`）；custom op 注册 `:1141-1145`；`enable_qwen4_exp_low_latency_gemm` `:1148-1186`（把 `UnquantizedLinearMethod` 换为 `Qwen4ExpLowLatencyLinearMethod` `:1089`，`ParallelLMHead` 换为 `Qwen4ExpLowLatencyEmbeddingMethod` `:1093`；`:1128` 是 SM120 专用 lm_head bias 绕行，与 SM80 无关）。
- 底层内核：`$SP/model_executor/kernels/linear/cute_dsl/skinny_gemm.py`（`SkinnyGemmConfig` `:20`、`ShapeDynamicSkinnyGemm` `:43`）+ `_skinny_gemm.py`（CuTe-DSL `CuteSkinnyGemm`，需 `nvidia-cutlass-dsl`）。
- 影响 [推断]：K=3 时 target 验证行数 M=4，draft 头 M=1；把 `(248320,2048)` 补 M=3/4/5/6（以及 c8 的 16/24/32）预计可把 target lm_head 从 ~586 µs 降到 ~550 µs 级（每步 ~0.04 ms，~0.3%），并显著改善 c8（c8 的 cuBLAS 38%）。详见 §3。

#### 1.3.2 MoE（routed experts，256 experts top-8，FP8 block-128）[源码+实测]
- 类：`$SP/model_executor/layers/fused_moe/experts/marlin_moe.py:691` `MarlinExperts`（`MarlinExpertsBase` `:522`；`_supports_quant_scheme` `:595-614`：`kFp8Static128BlockSym` + `activation None` 在 `:602`；`_supports_current_device` `:579-581` 要求 SM≥7.5）；`apply` `:754`。
- 备选：`triton_moe.py:110` `TritonExperts`（FP8 block 仅在 `current_platform.supports_fp8()` 时，`:226-231`；**SM80 上 False → TritonExperts 不能在 SM80 实现 FP8 block**）；`fused_humming_moe.py`：`get_humming_moe_gemm_type` `:129`（env `VLLM_HUMMING_MOE_GEMM_TYPE`，auto→有 EP 用 grouped_contiguous，否则 indexed）；`HummingExpertsBase` `:181`；`init_humming_moe` `:284`（`:291/296/302` 用 `VLLM_HUMMING_USE_F16_ACCUM`）；`_supports_quant_scheme` `:509`；`_supports_current_device` `:608`；`HummingIndexedExperts` `:834`、`HummingGroupedExperts` `:1058`、`BatchedHummingGroupedExperts` `:1201`。
- 选择器：`$SP/model_executor/layers/fused_moe/oracle/fp8.py`（`Fp8MoeBackend` 枚举、`_get_priority_backends`、`select_fp8_moe_backend`、`backend_to_kernel_cls`、`should_auto_disable_deep_gemm`）；`KernelConfig.moe_backend` `$SP/config/kernel.py:511`（默认 `auto`）。
- 实测 [实测]：
  - 默认 auto → MarlinExperts（FP8→bf16 反量化，W8A16）。
  - `MOE_BACKEND=humming`（indexed）：b2（ms8 K=3）单流 +2–4%、digits_c8 +4.3%、prefill +1.6%，但 digits2_c8 −4.9%、code_c8 −9.2%；b4_humming（nvfp4 基线 + PMU64）digits_c1 +3.9%、prose_c1 +14%、code_c8 持平/更高（1444.7 vs 1285.5）、digits2_c8 −1.3%；b6_final 采用 humming。b3_humming_grouped：−2.7~−14.6% 全负。
  - Marlin 相关环境：`VLLM_MARLIN_USE_ATOMIC_ADD`（`$SP/envs.py:211` 默认 False；`$SP/model_executor/layers/quantization/utils/marlin_utils.py:621-686` `should_use_atomic_add_reduce`，`:683` 明确 SM8x 不支持 bf16 atomicAdd，永远拒绝）。
- humming 调参细节 [源码]：`humming/tune/sm8x.py:11-15`（`Sm80Heuristics`，`max_smem_size=163*1024`）；`:175-190` 当激活为 16-bit 时 `use_f16_accum` 分支使用 `num_stages=3 if b<8 bits else 2`、block_shape `(128,256,64)`、warp `(64,64,64)`；`tune/base.py:300/324` `mma_accum_bits=16 if use_f16_accum else 32`。→ `VLLM_HUMMING_USE_F16_ACCUM=1` 是未测开关（§3）。

#### 1.3.3 GDN 线性注意力（30 层）[源码+实测]
- 文件：`$SP/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py`。
- 常量：`MAX_FUSED_GDN_MTP_TOKENS=16` `:277`；`_BA_PROJ_OVERLAP_MAX_TOKENS=256` `:281`；`_FI_GDN_PREFILL_CP_MIN_TOKENS=8192` `:284`。
- 融合 MTP decode：`supports_fused_mtp_decode` `:290`（检测 `torch.ops._C` 的 `fused_gdn_decode_post_conv_mtp` `:293`）；impl `:297-300`；本 venv `_C_stable_libtorch` 编译了该算子 → 返回 True；健康日志 `GDN spec decode kernel: cuda`（`:1181`）确认 cuda 路径生效（profiler 的 `gdn_decode_post_conv_mtp` 0.537 ms/步、30 次/步 [实测]）。
- `VLLM_GDN_DECODE_KERNEL` `$SP/envs.py:145`（`cuda`/`triton`，默认 `cuda`）；`enable_packed_recurrent_decode` `:1149`（`VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE` `envs.py:144` 默认 True）；`enable_fused_gdn_spec_decode` `:1177`；不支持原因 `_fused_gdn_decode_unsupported_reason` `:1338-1365`（要求 conv_state bf16、recurrent in FUSED_GDN_STATE_DTYPES、cap≥8.0、bf16 模型、K=V=128、beta_scale==1、A_log fp32）；ReplaySSM+spec 冲突 `:1190`、`:1341-1342`（“ReplaySSM verifies speculative tokens through its own kernel”）。
- Prefill：`_resolve_gdn_prefill_backend` `:344`；`:518-522` 在 SM80 family 且 `head_k_dim==128`（head_v==128）时 auto→`flashinfer`；日志 `Using %s GDN prefill kernel (requested=auto, head_k_dim=128)` `:556` → FlashInfer CuTe-DSL GDN prefill（`gdn/gdn_attn.py` 相关）。
- decode 内核调用：`forward_cuda` `:1743`；custom op `torch.ops.vllm.qwen_gdn_attention_core_fused_norm_packed(` `:1792`（定义 `:3728`，注册名 `:3745`）；spec decode 分支 `_forward_core_decode_spec_fused_norm` `:3446`、`_forward_core_decode_spec_post_conv_fused_norm` `:3494`；`causal_conv1d_update` 调用带 `enable_pdl=True` `:3483`（SM80 上 `is_arch_support_pdl` 为 False，`$SP/platforms/cuda.py:805-806`，[源码] → 实际不启用 PDL）。
- 相关配置：`$SP/config/mamba.py:67` `backend` 默认 TRITON、`:70` `enable_stochastic_rounding=False`、`:87` `prefill_backend=TRITON`（Qwen4 自身按上面的 `_resolve_gdn_prefill_backend` 覆盖为 flashinfer）；`--gdn-prefill-backend` 写 `additional_config`（`arg_utils.py:2053-2058, 3024-3025`）；`--mamba-backend` `arg_utils.py:1163`；`--mamba-cache-dtype` `:1483`、`--mamba-ssm-cache-dtype` `:1486`（`$SP/config/cache.py:189-190`：`MambaDType` 只有 auto/fp32/fp16/bf16；`MambaSSMDType` 含 int8/fp8）。
- 实测 [实测]：`VLLM_GDN_DECODE_KERNEL=triton` 全面 −3~7.5%；b4 的 async_off 等配置均保留默认 cuda。

#### 1.3.4 QSA 稀疏注意力 + Indexer（10 层）[源码+实测]
- 主体 `$SP/models/qwen4_exp/nvidia/qsa.py`：`Qwen4ExpQSAImpl` `:419`；`kv_cache_dtype` 允许 `("auto","bfloat16","fp8","fp8_e4m3","nvfp4")` `:438`；nvfp4 条件 `:447-453`（需 head_size==256 且 cap 8.0–12，本模型 head_dim=256 ✓）；forward `:491`；nvfp4 路径 `:519-558`（cap<110 走 `qsa_nvfp4_paged_attention`）；`attend` `:662`；`Qwen4ExpQSAAttention` `:738`；`use_fused_qk_norm_rope_gate` `:849`；`use_fused_qsa_prepare` `:932`（fp8 KV 时要求 `supports_fp8()`）。
- FlashInfer 支持：`$SP/models/qwen4_exp/nvidia/ops/qsa_flashinfer.py:20` `is_flashinfer_qsa_supported`（`:30` 对 SM100-family 有分支）；`flashinfer/sparse.py:2392-2396` `qsa_sparse_paged_attention` 默认要求 major∈(8,9)；`:2531-2540` `_qsa_auto_backend` 在 8.x/9.0 走 default 实现（doc: “default implementation runs every cache format on SM80 through SM90”）。
- NVFP4 QSA：`$SP/models/qwen4_exp/nvidia/ops/qsa_nvfp4.py:103` `qsa_store_nvfp4_cache`（`NATIVE_E4M3=supports_fp8()`）；`:376` `qsa_nvfp4_paged_attention` docstring：走 FlashInfer default backend（SM80–90）；`:425` `qsa_nvfp4_primts_attention`（cap≥110 路径）。→ SM80 上 `--kv-cache-dtype nvfp4` 理论可跑（未实测，§3/§5）。
- FP8 QSA decode kernel：`ops/qsa_fp8.py:383` `use_fp8_decode_kernel` 仅 Blackwell（`_is_sm100_family() or _is_sm121()`）→ SM80 不用。
- Triton QSA 算子 `$SP/models/qwen4_exp/nvidia/ops/qsa.py`：`_qsa_sparse_paged_gqa_splitk_kernel` `:92`、`_qsa_merge_splitk_kernel` `:322`、`_store_qsa_rows_kernel` `:384`、`_compress_qsa_groups_kernel` `:421`、`_select_config` `:681`（`:730-733` fp8 且 SM80 时 BLOCK_N=128, num_warps=4）、`qsa_sparse_paged_attention` `:740`（fp8 decode 仅 Blackwell `:844-848`）、`_qsa_sparse_paged_splitk` `:880`、warmup `:1009`。
- Indexer：`$SP/models/qwen4_exp/nvidia/qsa_indexer.py:91` `QSAIndexer`、`:127` `topk_backend`、`:137` `use_fused_pre_indexer`、`:146` `skip_topk`、`:168-183` `indexer_kv_dtype=="fp8"` 要求 `supports_fp8()` 否则 ValueError（SM80 不可用）；`ops/qsa_indexer.py:424/466/476` `QSA_TOPK_BACKENDS=("auto","flashinfer_gvr2","cooperative","persistent")`、`:479` `use_gvr2_topk`、`:485`（cap family 100 才启用 gvr2？）、`:576` `_topk`、`:594` has_device_capability(90)、`:599-605` cooperative vs persistent_topk、`:617` `qsa_select_paged_decode`、`:697` prefill、`:736-744` `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB` 分块。
- 配置：`$SP/config/attention.py:48` `backend`；`:116` `indexer_kv_dtype="auto"`（resolve `:297-303`）；`:124` `indexer_decode_cp=False`；`:136` `indexer_sparse_logits`；`:146` `indexer_logits_dtype="auto"`（resolve `:305-311`）；`KernelConfig.sparse_indexer_topk_backend` `$SP/config/kernel.py:577` 默认 auto。
- 实测 [实测]：KV fp8（b2_kvfp8）全面变慢（digits_c1 202.5 vs 217.0、niah ttft 135.6 vs 89.3 ms）且损精度 → 丢弃；`indexer_kv_dtype` 保持 bf16。

#### 1.3.5 Hyper-Connection（hc_count=4）[源码+实测]
- `$SP/models/qwen4_exp/nvidia/hyperconnection.py`：`_use_hc_down_silu_triton = not BATCH_INVARIANT and is_device_capability_family(80) and weight.shape[1] % 1024 == 0` `:132-136`；`_hc_down_triton_max_m = 32 if weight.shape[1] > 8192 else 64` `:140`；`_use_hc_up_gate_mix_small_m` / `_use_hc_up_gate_mix_triton` `:163-170`；`_down_and_inject` `:194`（triton 路径 `:225-228`）；`_up_gate_mix` `:239`（SM80 分派 `:248`、`:274-280`：num_tokens<32 用 small_m，≥32 用 triton）。
- 内核 `$SP/models/qwen4_exp/nvidia/ops/hc.py`：`hc_silu` `:124`、`hc_gate_mix` `:179`、`_hc_down_partial_kernel` `:265`、`_hc_down_silu_epilogue_kernel` `:300`、`hc_down_silu_triton` `:321`、`_hc_up_gate_mix_triton_kernel` `:367`、`hc_up_gate_mix_small_m_supported` `:443`、`hc_up_gate_mix_triton_supported` `:482`、`hc_up_gate_mix_triton` `:493`、`hc_combine` `:599`、`_hc_combine_norm_kernel` `:641`、`hc_combine_norm` `:716`（num_warps `:744-746`，`launch_pdl` `:767`）。
- CuTe-DSL 版本：`$SP/models/qwen4_exp/nvidia/ops/cute_dsl/{hc_down_silu.py, hc_up_gate_mix_small_m.py, _hc_down_silu_fma.py, _hc_down_silu_mma.py}`（profiler 中 `hc_up_gate_mix_smallm` 90 次/步可见）。
- 实测 [实测]：c1 `hc_up_gate_mix_smallm` 0.560 ms/步（4.7%），`_hc_down_partial` 0.501、`_hc_combine_norm` 0.265、`_hc_down_silu_epilogue` 0.232；prefill `hc_up_gate_mix_triton` 5.81 ms、`_hc_combine_norm` 5.31 ms。没有直接开关（仅受 `VLLM_BATCH_INVARIANT` 影响 → 不可用，见 §4）。

#### 1.3.6 采样 / 投机 / lm_head 副本 [源码+实测]
- FlashInfer top-p & top-k：`VLLM_USE_FLASHINFER_SAMPLER=True`（`$SP/envs.py:56`），日志行 121。
- MTP：`$SP/models/qwen4_exp/nvidia/mtp.py:444`；`$SP/v1/worker/gpu/spec_decode/eagle/utils.py:43` `share_target_lm_head`、`:71` `head = quantized_lm_head_copy(target_lm_head, quantization)`；`eagle/config.py:21` `check_draft_lm_head_quantization`；`mtp/config.py:22/115/131`（`apply_options` 设 `hf_config.index_share_for_mtp_iteration`）；`mtp/speculator.py:43-48` `share_mtp_topk_indices`、`:67/71` skip_topk。
- 在线量化（draft hp 副本）：`$SP/model_executor/layers/quantization/online/lm_head.py:61` `OnlineLMHeadMethodBase`、`:85-92` `resolve_activation_quant_key`、`:108` create_weights、`:147` `choose_mp_linear_kernel`、`:168` process_weights_after_loading（日志 “Quantized the lm_head to …” `:245`）、`:260-310` `lm_head_quant_config` / `quantized_lm_head_copy`（`:296-310` 构造 ParallelLMHead 共享 weight.data）、`:326`；`online/base.py:114` `_ONLINE_LINEAR_METHODS`、`:420-431` `supports_lm_head` 错误信息列出允许的 draft 头；`online/fp8.py:441` `Fp8PtpcOnlineLinearMethod`（`:452-455`，`process` `:561-567`，`replace_parameter(layer,"weight",qweight.t())` `:564`）；`online/nvfp4.py:101` `Nvfp4WeightOnlyOnlineLinearMethod`（`:110` activation None，`:111` supports_lm_head，`:140` `init_nvfp4_linear_kernel(use_a16=True,…)`）；`online/int8.py:206` `Int8PerChannelLMHeadMethod`、`:221` `Int8PerGroup32LMHeadMethod`；`online/int4.py:165` `Int4PerGroup32AsymLMHeadMethod`。
- 线性后端解析：`$SP/model_executor/kernels/linear/__init__.py:302` `_get_linear_backend`、`:332-445` `_LINEAR_BACKEND_KERNEL_MAP`、`:511` `_POSSIBLE_FP8_KERNELS`、`:579-587` `_POSSIBLE_WFP8A16_KERNELS[CUDA]=[HummingFp8LinearKernel, MarlinFp8LinearKernel]`、`:598-605` `_POSSIBLE_KERNELS[CUDA]`、`:655` `_POSSIBLE_NVFP4_KERNELS`、`:808` `choose_scaled_mm_linear_kernel`、`:1045` `choose_mp_linear_kernel`（`:1160` prioritize_humming）、`:1325-1366` `init_wfp8_a16_linear_kernel`、`:1367-1455` `init_nvfp4_linear_kernel`（auto & use_a16 时 100/103 走 cutedsl；`:elif not prefers_humming(cc): force_kernel = MarlinNvFp4LinearKernel`）。
- 内核实现：`fp8/humming.py:20` `HummingFp8LinearKernel`（`:24` is_supported，`:33` has_device_capability(75)）；`fp8/marlin.py:30` `MarlinFp8LinearKernel`（`:36` is_supported = `is_fp8_marlin_supported & not BATCH_INVARIANT`；`:62-63` block_quant / `size_k_first = not block_quant`；`:83` `prepare_fp8_layer_for_marlin(layer, self.size_k_first)`）；`utils/humming/linear.py:92` `convert_linear_layer_to_humming_standard`（`:115` `tensor.view(tensor.size(0), -1).view(torch.int32)` —— fp8 weight-only 启动崩溃点）；`utils/humming/priority.py:11` `_HUMMING_PREFERRED_CAPABILITIES={90}`、`:23` `prefers_humming`；`utils/marlin_utils_fp8.py:29` `is_fp8_marlin_supported`（SM≥7.5）、`:94` `prepare_fp8_layer_for_marlin`（`:99-104` cap<89 警告）、`:333-340` `pack_fp8_to_int32`；`nvfp4/marlin.py:19` `MarlinNvFp4LinearKernel`（`:42` 警告无原生 FP4，走权重压缩）；`mixed_precision/{marlin.py,humming.py}` `MarlinLinearKernel` / `HummingLinearKernel`。
- `--quantization-config` 在线叠加机制：`$SP/model_executor/model_loader/weight_utils.py:194-206` `maybe_compose_online_quantization`；`$SP/model_executor/layers/quantization/base_config.py:317-441` `resolve_quant_method`（`:344-355` 对 LinearBase/RoutedExperts/ParallelLMHead 选在线方法；`:400-419` ParallelLMHead）；`online/requantization.py:17-38` `_requantization_source`。`$SP/config/quantization.py`：`QUANT_KEY_NAMES` `:45-65`、`QuantSpec` `:114`、`QuantizationConfigArgs` `:183`（`draft_lm_head` `:200`、`targets` `:209`）、`_validate_exclusivity` `:276`、`_ONLINE_SHORTHANDS` `:296`。
- 实测 [实测]：b3_dh_nvfp4wo（`"draft_lm_head_quantization":"nvfp4_weight_only"`）单流 +10–12%、c8 +3–8%（见 §0/§3）；b3_dh_int8（`{"weight":"int8_per_channel_static","activation":null}` → MarlinLinearKernel）单流 +7–13%；b3_dh_fp8wo（`{"weight":"fp8_per_channel_static","activation":null}`）启动崩溃（HummingFp8 优先被选中，`online/fp8.py:564` 的 `qweight.t()` 非连续 → `utils/humming/linear.py:115` `view(torch.int32)` 报 `self.stride(-1) must be 1 … got 2048`）[实测+源码]；`"fp8"` 字符串别名 → `fp8_per_channel`（默认 kFp8DynamicTokenSym 激活）→ SM80 抛 ValueError（`online/fp8.py:501-519` + `online/base.py:425-431` 列出的 “Requires SM89+”）[实测]。

#### 1.3.7 其他小算子 [实测/源码]
- `moe_align_block_size`（0.239 ms/步）、`topkGating`（0.235）、`act_and_mul`（0.254）、`moe_sum`（0.107）、`count_sort`（0.130）、`splitKreduce`（0.102，b4 c8 达 0.707）、elementwise 0.170、memcpy 0.097。
- `$SP/envs.py:234` `VLLM_USE_FUSED_MOE_GROUPED_TOPK=True`（默认）；`:235` `VLLM_MOE_SKIP_PADDING=True`（仅 SP，TP1 无影响，`model.py:664`）。
- CUDA graphs：`$SP/config/vllm.py:997` 自动开 `VLLM_USE_BREAKABLE_CUDAGRAPH`（`$SP/envs.py:203` 默认 False）；`$SP/config/vllm.py:2000-2049` async_scheduling 自动 True；`$SP/config/compilation.py:767` use_breakable_cudagraph、`:778` `cudagraph_num_of_warmups`（默认 0，解析后 1）、`:794-823` prefill/decode 图尺寸字段、`:874` `max_cudagraph_capture_size`、`:88-98` `prefill_cudagraph_capture_grid`（54 sizes@8192）、`:905` `fast_moe_cold_start`；`$SP/platforms/cuda.py:640-652` `get_cudagraph_capture_defaults`：**只有 SM100-family 默认 `max_prefill_tokens=8192`**，其余走 interface 默认（`platforms/interface.py:1541-1551` 返回空 `CUDAGraphCaptureDefaults()` → 默认 `prefill_sizes = shared_sizes`，即只有 ≤max_cudagraph_capture_size 的小尺寸）；`$SP/config/vllm.py:3035-3145` 解析。
- 调度器：`$SP/config/scheduler.py:48` max_num_batched_tokens、`:55` max_num_scheduled_tokens（None→MNT）、`:62` max_num_seqs、`:69` max_num_active_seqs、`:105` long_prefill_token_threshold、`:167` enable_chunked_prefill、`:202` policy "fcfs"、`:301` async_scheduling（None→auto True）、`:306` async_scheduling_depth 2、`:316` stream_interval。
- 其他 env：`$SP/envs.py:68-69` `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=512` / `VLLM_SPARSE_INDEXER_MAX_DECODE_LOGITS_MB=2048`；`:102` `VLLM_TRITON_USE_TD=None`；`:142` `VLLM_DISABLED_KERNELS=[]`；`:202` `VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME=False`；`:286` `VLLM_KV_CACHE_LAYOUT`；`:304` `VLLM_ENABLE_CUDAGRAPH_GC=False`；`:342/345/346` shared expert stream 三件套；`:344` `VLLM_SKINNY_GEMM_MAX_WEIGHT_BYTES=0`；`:371` `VLLM_ENABLE_HPC_OPS=False`；`:1295` `VLLM_TRITON_JIT_WARMUP_NUM_THREADS=4`；`:2119` `VLLM_MQ_MAX_CHUNK_BYTES_MB=16`；`:2148` `VLLM_SSM_CONV_STATE_LAYOUT`。
- `--per-request-spec-decode-metrics summary`：`$SP/config/observability.py:52`（Literal none/summary/detailed，默认 none）；`:64/69` kv_cache_metrics。

---

## 2. 可调 knob 总表

说明：默认值后标 [源码] 者来自安装版源码；可用性列中“已验证”指本仓库 b2–b6 实测过，“未测”指仅源码推断。验证方式指在服务器上如何确认生效（日志/指标/AB 对比）。

### 2.1 投机解码（`--speculative-config` / `-sc`，`arg_utils.py:1966`）

| 名称 | 类型 | 默认值 | 作用 | SM80/Qwen4 可用性 / 预计影响 | 验证方式 |
|---|---|---|---|---|---|
| `method` | spec field | — | 投机方法 | `"mtp"`（Qwen4 唯一）；`draft_early_exit` / `adaptive_verification` 仅 autoregressive/dspark，不适用 [源码] | 启动日志 `speculative_config` |
| `num_speculative_tokens` (K) | spec field | — | 每步 draft token 数 | 已验证：K=3 通用最佳折中；K=5 niah 最高、digits/prose 差；K=4 全局不推荐 [实测] | probe digits_c1/code_c1/prose_c1/niah8k c1 |
| `index_share_for_mtp_iteration` | spec field（`speculative.py:538, 1141-1149`） | false | MTP 迭代共享 top-k 索引 | 已验证：true 更好（digits_c1 +4.5%、code_c8 +5.6%）[实测]；保持 true | 对比 e3 vs e10 |
| `draft_lm_head_quantization` | spec field（`speculative.py:543`；`ConfigArgs` 里也有 `draft_lm_head` `quantization.py:200`）；别名 `_parse_draft_lm_head_quantization` `speculative.py:2059-2062`：`"fp8"`→`fp8_per_channel`、`"nvfp4"`→`nvfp4_weight_only` | None（bf16） | 量化 drafter 的 lm_head 副本，target 仍 bf16 验证（`eagle/utils.py:43-71`、`online/lm_head.py:296-310`） | 已验证：`"nvfp4_weight_only"` +10–12% 单流、+3–8% c8（MarlinNvFp4 W4A16）；`{"weight":"int8_per_channel_static","activation":null}` +7–13%（MarlinLinear）；`"fp8"` 字符串别名 SM80 启动报错（W8A8 PTPC 需 SM89+）；`{"weight":"fp8_per_channel_static","activation":null}` 启动崩溃（HummingFp8 非连续 view bug，§1.3.6）；`int8_per_group_32`（`Int8PerGroup32LMHeadMethod`）/`int4_per_group_32_asym`（`Int4PerGroup32AsymLMHeadMethod`）允许但未测 | 启动日志 “Quantized a copy of the lm_head … with <kernel>”；ABBA probe；`--per-request-spec-decode-metrics summary` 看 acceptance |
| `target_lm_head_quantization` | spec field（`speculative.py:551`） | None | target lm_head 量化（仅 `Literal["fp8"]`，DeepSeek-V4.1 DSpark） | 不适用 Qwen4 [源码] | — |
| `num_speculative_tokens_per_batch_size` | spec field（`:584`） | None | 按 batch size 区间设 K，如 `[[1,1,5],[2,64,3]]` | 已验证：K=5@bs1 场景化（niah +40%、digits2 +22–27%、code +5%，digits/prose −10–13%）[实测]；按内容而非 bs 更合理 | chunk 数（n_chunks）与 probe 对比 |
| `draft_sample_method` | spec field（`:724`） | `"greedy"` | greedy / probabilistic（需 temperature>0） | probabilistic 仅对采样请求有意义；recipe MI355X 预设用 probabilistic 降 TPOT（AMD）；本仓库未测；贪心探针无效 | 采样请求 acceptance metrics |
| `rejection_sample_method` | spec field（`:624`） | `"standard"` | 拒绝采样方法 | 标准；`synthetic` 仅测试/基准（需 synthetic_acceptance_rates） | — |
| `draft_early_exit` / `enable_adaptive_verification` | spec fields | — | 提前退出/自适应验证 | Qwen4 MTP 不适用 [推断，见 §5] | — |
| `use_multi_module_mtp` | spec field（`:2224-2238`） | — | 多模块 MTP | 与 index_share 不兼容 [源码/推断] | — |
| `--per-request-spec-decode-metrics` | CLI flag（`arg_utils.py:1752`），`summary`/`detailed` | none | 每请求接受率指标 | 已验证：`summary` 免费、digits 2.34/digits2 4.0/code 3.4/prose 2.04（b3）；b6_final 已带 | response metrics `speculative_decoding.mean_acceptance_length` |

### 2.2 量化 / 线性层后端

| 名称 | 类型 | 默认值 | 作用 | SM80/Qwen4 可用性 / 预计影响 | 验证方式 |
|---|---|---|---|---|---|
| `--linear-backend` | CLI（`arg_utils.py:1948`；`KernelConfig.linear_backend` `kernel.py:616`） | `auto` | 线性层内核后端（Literal 见 `kernel.py:300-322`：auto, cutlass, flashinfer_*, marlin, humming, triton, deep_gemm, torch, aiter, flydsl, machete, fbgemm, conch, emulation…） | 对 bf16 未量化层走 low-latency skinny GEMM（不经此后端）；对 online 量化 draft 头影响内核选择：`--linear-backend marlin` 可强制 `MarlinFp8LinearKernel` / `MarlinLinearKernel` / `MarlinNvFp4LinearKernel`。**未测**：fp8 weight-only + `--linear-backend marlin` 是否绕过 Humming bug（源码分析：`pack_fp8_to_int32` 的 `.T` 可恢复连续，[不确定]） | 启动日志 “Quantized a copy of the lm_head … with <KernelClass>” |
| `--kernel-config` | CLI（`arg_utils.py:1999`；dict→`KernelConfig(**dict)` `:925-926`） | `{}` | 合并进 kernel_config（`:2940-2964`） | 可用 `{"linear_backend_per_quant":{"w8a16_fp8":"marlin"}}` 之类按量化类型选后端（`kernel.py:646`，`kernels/linear/__init__.py:302`） | 同上日志 |
| `linear_backend_per_quant` | kernel field（`kernel.py:646`） | None | 按 quant key 指定后端 | 未测；可用于只改 draft head 的 fp8 W8A16 | 同上 |
| `--quantization` | CLI（`arg_utils.py:1023`） | None（checkpoint 自带 FP8） | 在线量化 shorthand（`_ONLINE_SHORTHANDS`，`quantization.py:296`） | 不建议全局再加（会重定量化 bf16 层）；仅可作 targets 里 shorthand 名（`fp8_per_channel`, `nvfp4_weight_only`, `int8_per_channel_weight_only`, `mxfp8` 等） | 启动日志 quant 配置 |
| `--quantization-config` | CLI（`arg_utils.py:1025`）；`QuantizationConfigArgs` `quantization.py:183` | None | 在线量化叠加：`targets`（分层 regex/fnmatch）、`linear`/`moe`/`lm_head`/`draft_lm_head`、`ignore` | 与预量化 checkpoint 可组合（`weight_utils.py:194-206` `maybe_compose_online_quantization`）；`targets` 与 linear/moe/lm_head 互斥（`quantization.py:276-295`）；可对任意 bf16 层在线量化（例如 `moe` 之外的 dense 层——**不推荐**，SM80 无原生 FP8 算力，W8A16 fp8 只有 Marlin/Humming 支持） | 日志 “Quantized …” 行数 |
| `--moe-backend` | CLI（`arg_utils.py:1945`，小写/连字符→下划线）；`kernel.py:511` | `auto` | MoE 后端 | 已验证：auto→Marlin；`humming`→HummingIndexedExperts（b6 采用，单流 +2–4%，c8 内容相关）；`humming`+grouped 差；`triton` 无法实现 FP8 block（`triton_moe.py:226-231`）；其余需更高 SM [源码] | server.log “Backends selected” |
| `--moe-backend-...`（`VLLM_HUMMING_MOE_GEMM_TYPE`） | env（`envs.py:215`；`fused_humming_moe.py:129`） | None→auto（indexed） | humming 用 indexed 或 grouped 布局 | 已验证 `grouped` 更差（b3_humming_grouped −2~−14.6%） | 日志后端类名 `HummingIndexedExperts`/`HummingGroupedExperts` |
| `VLLM_HUMMING_USE_F16_ACCUM` | env（`envs.py:214`） | False | humming 用 fp16 累加（`sm8x.py:175-190` 改 num_stages/block/warp；`tune/base.py:300/324` mma_accum_bits=16） | **未测**；SM80 上可能影响精度/速度；仅在与 humming MoE 同用时有效 | probe ABBA + 质量抽检 |
| `VLLM_HUMMING_MOE_GEMM_TYPE` | env | None | 同 `get_humming_moe_gemm_type` | 同 grouped 项 | — |
| `VLLM_MARLIN_USE_ATOMIC_ADD` | env（`envs.py:211`） | False | Marlin atomic-add 规约 | SM80 bf16 不支持（`marlin_utils.py:683`），强制开启也不生效；保留默认 | — |
| `VLLM_BATCH_INVARIANT` | env（`envs.py:101`） | False | batch 不变性 | 与 spec/replayssm 不兼容（`qwen_gdn_linear_attn.py:1190`）；禁用 skinny/融合路径；SM90+ 才实质可用 → 排除 | — |
| `VLLM_DISABLED_KERNELS` | env（`envs.py:142`） | [] | 禁用内核类名列表（`kernels/linear/__init__.py:783` 检查） | 可用于 A/B 排除某后端，如禁用 `HummingFp8LinearKernel` 让 fp8 weight-only 落到 `MarlinFp8LinearKernel`（**未测**，等价于 linear-backend marlin 的另一写法） | 启动日志选择的 kernel |
| `VLLM_DISABLE_SHARED_EXPERTS_STREAM` | env（`envs.py:342`；`model.py:201-202`） | False | 禁用 shared expert 辅助流 | 已验证：无收益（b2_nosharedstream 噪声内/略负）→ 保持默认（流开启） | — |
| `VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD` | env（`envs.py:345`；`model.py:248`） | 256 | shared expert 走辅助流的 token 阈值 | 已验证：128 ≈ 中性（b2_share_thr128） | — |
| `VLLM_MULTI_STREAM_GEMM_TOKEN_THRESHOLD` | env（`envs.py:346`） | 1024 | 多流 GEMM 阈值 | 未测；TP1 影响小 [推断] | — |
| `--quantization-config` 的 `draft_lm_head` 字段 | CLI JSON（`quantization.py:200`，映射到 spec config，`arg_utils.py:2247-2265`） | None | 等价于 spec 的 `draft_lm_head_quantization` | 已验证路径；与 `lm_head` 字段互斥 | 同 draft_lm_head |

### 2.3 GDN / Mamba / SSM

| 名称 | 类型 | 默认值 | 作用 | SM80/Qwen4 可用性 / 预计影响 | 验证方式 |
|---|---|---|---|---|---|
| `VLLM_GDN_DECODE_KERNEL` | env（`envs.py:145`） | `"cuda"` | GDN decode 内核：cuda（融合 CUDA op `fused_gdn_decode_post_conv_mtp`）/triton | 已验证：triton 全面 −3~7.5% → 保持 cuda | 日志 “GDN spec decode kernel: cuda”（`qwen_gdn_linear_attn.py:1181`） |
| `VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE` | env（`envs.py:144`） | True | packed recurrent decode | 默认开；未测关闭影响 | — |
| `--gdn-prefill-backend` | CLI（`arg_utils.py:2053-2058`；写 `additional_config` `:3024-3025`） | auto→flashinfer（SM80, head_k_dim=128） | GDN prefill：flashinfer/triton/cutedsl/aiter_flydsl/sycl/hip | 日志确认 FlashInfer CuTe-DSL 被选中（行 42）；改 triton 未测（[推断] 可能更慢） | 启动日志 “Using %s GDN prefill kernel (requested=auto, head_k_dim=128)” |
| `--mamba-backend` | CLI（`arg_utils.py:1163`） | `triton`（`config/mamba.py:67`） | mamba backend | 仅 ReplaySSM 相关；Qwen4 非 spec 默认路径不依赖 | 启动日志 |
| `--mamba-cache-dtype` / `--mamba-ssm-cache-dtype` | CLI（`arg_utils.py:1483/1486`；`cache.py:189-190, 335/339`） | auto | 状态 dtype | GDN conv/ssm 状态默认 bf16；MambaDType 无 fp8 选项；MambaSSMDType 的 fp8/int8 仅 FlashInfer ReplaySSM（`config/vllm.py:4270-4365 validate_mamba_cached_kernel`）→ Qwen4 不用 | 日志 KV 组 dtype |
| `--use-replayssm` + `--replayssm-buffer-len` | CLI（`arg_utils.py:1501/1499`；`cache.py:352/358`） | False / 16 | Mamba ReplaySSM 投机验证内核 | Qwen4 支持（`SupportsReplaySSM` `model.py:840/1103`, `mtp.py:448`），但 **ReplaySSM+spec 会禁用融合 GDN cuda spec decode**（`qwen_gdn_linear_attn.py:1341-1342`），改走 Triton 验证 → [推断] 更慢；且要求 query_len=1+K ≤ replayssm_buffer_len、prefill 用 Triton（`config/vllm.py:4288-4365`）| 日志 “GDN spec decode kernel”；实测对比 |
| `--enable-mamba-cache-stochastic-rounding` | CLI（`arg_utils.py:1171`；`config/mamba.py:70`） | False | 状态舍入随机化 | 未测，与性能无关（数值） | — |
| `enable_mamba_shared_prefix_checkpoint` | CLI（`arg_utils.py:1495`；`cache.py:347`） | False | 混合模型共享前缀 checkpoint | 已验证负面：warm 8000 55→156 ms，agent 回流到 ms8 水平（b4_spc）→ 不采用 | warmttft probe |
| `prefix_match_unit`（`--prefix-match-unit`） | CLI（`arg_utils.py:1492`；`cache.py:220`） | None（gcd 块大小=1088） | prefix cache 匹配粒度（partial hash hits） | 已验证：`64` 使 warm TTFT 88–144→35 ms（b4/b6），KV 物理块不变 | warmttft_2000_4 / warmttft_8000_4 |

### 2.4 QSA / Attention / KV cache

| 名称 | 类型 | 默认值 | 作用 | SM80/Qwen4 可用性 / 预计影响 | 验证方式 |
|---|---|---|---|---|---|
| `--kv-cache-dtype` | CLI（`arg_utils.py:1455`）；`CacheDType` `cache.py:44` 含 `nvfp4` | `auto`（bf16） | KV cache dtype | 已验证：`fp8` 全面变慢且损精度（b2_kvfp8）→ 弃；`nvfp4`：Qwen4 QSA 显式支持（`qsa.py:438-453`），SM80 走 FlashInfer default backend（`qsa_nvfp4.py:376`；`flashinfer/sparse.py:2392-2540`）**未测**，字节减半（需质量门，有损） | 启动日志 KV cache size / dtype；accuracy eval |
| `--attention-config.indexer_kv_dtype` | CLI（`serve_q4.sh` 以 `--attention-config.indexer_kv_dtype` 传入；`attention.py:116`，resolve `:297-303`） | auto→bf16 | QSA indexer KV dtype | SM80 上 fp8 抛 ValueError（`qsa_indexer.py:171-177` 需 `supports_fp8()`）→ 只能 bf16 | 启动日志 |
| `--attention-backend`（`attention.py:48`） | CLI | auto | QSA 后端 | Qwen4 10 层固定 `QWEN4_EXP_QSA_TRITON`；FlashInfer 路径 `is_flashinfer_qsa_supported` 依赖 SM（`qsa_flashinfer.py:20-30`）；本机日志为 TRITON | server.log Backends selected |
| `attention_config.indexer_decode_cp` | config field（`attention.py:124`） | False | indexer decode context parallel | 未测；单卡无 CP 意义 | — |
| `attention_config.indexer_sparse_logits` | config field（`attention.py:136`） | — | sparse logits 计算方式 | 未测 | — |
| `attention_config.indexer_logits_dtype` | config field（`attention.py:146`，resolve `:305-311`） | auto | indexer logits dtype | Qwen4 QSA 路径未见消费（[推断] 无关） | — |
| `kernel_config.sparse_indexer_topk_backend`（`--sparse-indexer-topk-backend` `arg_utils.py:1952`） | CLI（`kernel.py:577`）；Literal `ops/qsa_indexer.py:424/466/476`：auto/flashinfer_gvr2/cooperative/persistent | auto | indexer top-k 后端 | SM80：`flashinfer_gvr2` 仅 SM100（`ops/qsa_indexer.py:479-485`）；`cooperative` 需 SM90（`:594-605`）→ auto 落到 `persistent_topk` 路径；保持 auto | 日志/后端名 |
| `VLLM_USE_FUSED_MQA_TOPK` | env（`envs.py:67`） | True | 仅 dsa 稀疏 MLA indexer（SM100） | Qwen4 不适用 [源码] | — |
| `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB` / `..._DECODE_LOGITS_MB` | env（`envs.py:68/69`；`ops/qsa_indexer.py:736-744`） | 512 / 2048 | indexer logits 分块上限 | 未测；长上下文 prefill 时影响分块次数（增加可减少分块） | profiler 调用数 / prefill probe |
| `--max-model-len` | CLI | 32768（脚本） | 最大长度 | KV 容量：ms32 GMEM0.90 → 768,877 tokens（23.46x@32K） | 启动日志 |
| `--enable-prefix-caching` | CLI（`arg_utils.py:1460`） | 脚本开 | prefix cache | 必须开；与 `prefix_match_unit` 联动 | — |

### 2.5 调度 / CUDA Graph / 批处理

| 名称 | 类型 | 默认值 | 作用 | SM80/Qwen4 可用性 / 预计影响 | 验证方式 |
|---|---|---|---|---|---|
| `--max-num-seqs` | CLI（`arg_utils.py:1812`；`scheduler.py:62`） | 脚本 4；b6 32 | 最大并发序列数 | 已验证：16/32 消除 c16/c32 两波排队（agent_c16 1.13k→2.54k，TTFT 853→152 ms；agent_c32 3250）[实测] | agent_c16/c32 probe |
| `--max-num-active-seqs` | CLI（`arg_utils.py:1819`；`scheduler.py:69`） | None→max_num_seqs | 活跃序列上限（调度/准入） | **未测**；可把“并发准入”与“图捕获容量”解耦（例如 max-num-seqs=32 但 active=16） | probe / 日志 |
| `--max-num-batched-tokens` (MNT) | CLI（`arg_utils.py:1798`；`scheduler.py:48`） | 8192 | chunked prefill 上限 | 已验证：4096 使 prefill TTFT 变差、无 c8 收益；16384 无差异 → 保持 8192 | prefill_5000 |
| `--max-num-scheduled-tokens` | CLI（`scheduler.py:55`） | None→MNT | 每步调度 token 上限 | 未测 | — |
| `long_prefill_token_threshold` | scheduler field（`:105`） | 0 | 长 prefill 阈值 | 未测 | — |
| `enable_chunked_prefill` | scheduler field（`:167`） | True | chunked prefill | 日志行 21 开启 | 日志 |
| `--gpu-memory-utilization` (GMEM) | CLI（`arg_utils.py:1440`） | 脚本 0.85；b6 0.90 | 显存利用率 | 已验证：0.90 速度无差、KV +14%（b2_gmem090/b3_agent_gmem090/b6_final 768,877 tokens）；红线曾为 ≤0.85×80GiB，b6 已放宽到 0.90（无 OOM，10 min 探针稳定） | 启动日志 “GPU KV cache size” |
| `--async-scheduling` / `--no-async-scheduling` | CLI（`arg_utils.py:1904`，BooleanOptionalAction） | None→auto True（`config/vllm.py:2019-2046`） | 异步调度 | 已验证：关闭全面退化（b4_async_off −10–15%）→ 保持自动开 | 启动日志 |
| `--async-scheduling-depth` | CLI（`arg_utils.py:1907`；`scheduler.py:306`） | 2 | 异步深度 | 未测 | — |
| `--cudagraph-capture-sizes` / `--max-cudagraph-capture-size` | CLI（`arg_utils.py:1920/1923`；`compilation.py:874`） | None / 自动 | 图捕获 token 上限 | 已验证：ms32 时 `--max-cudagraph-capture-size 128`（32 req × q=4）对 c32 +1–2%（b5_hum_ms32_nocap vs b5_best_ms32）[实测]；b6 采用 | 启动日志 capture sizes |
| `max_prefill_cudagraph_capture_tokens` | `--compilation-config` 字段（`compilation.py:802`；`--compilation-config` `arg_utils.py:1992`） | None（非 SM100 默认=shared 尺寸；仅 SM100 默认 8192，`platforms/cuda.py:645-651`） | 捕获 prefill CUDA 图（token 数网格见 `compilation.py:88-98`） | **未测** on SM80；recipe MI355X 预设 `{max_prefill_cudagraph_capture_tokens: 8192}` 对 1500-token prompt TTFT −65%（AMD）。SM80 源码无平台禁用门（`config/vllm.py:3035-3145`、`v1/worker/gpu/cudagraph_utils.py:311-330`），但 breakable graph + prefill graph 在 SM80 是否稳定/有效需验证 | 启动日志 graph 捕获数、TTFT probe |
| `prefill_cudagraph_capture_token_sizes` | `--compilation-config` 字段（`compilation.py:794`） | None | 显式指定 prefill 捕获 token 列表 | 同上 | 同上 |
| `cudagraph_mode` | `--compilation-config` 字段（`compilation.py:731`） | 解析为 FullAndPiecewise（日志） | 图模式 | 保持默认 | 启动日志 |
| `use_breakable_cudagraph` | `--compilation-config` 字段（`compilation.py:767`） | auto True（`config/vllm.py:997`；`envs.py:203`） | breakable cudagraph | 日志行 23 “Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1” | 日志 |
| `cudagraph_num_of_warmups` | `--compilation-config` 字段（`compilation.py:778`） | 0（解析 1） | 图 warmup 次数 | 仅启动 | 日志 |
| `VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME` | env（`envs.py:202`） | False | 每形态只 warmup 一次 | 未测 | — |
| `fast_moe_cold_start` | compilation field `compilation.py:905` | — | MoE 冷启动 | 无对应 CLI 标志（[源码]） | — |
| `--enable-flashinfer-autotune` / `--enable-triton-autotune` | CLI（`arg_utils.py:1935/1939`；`kernel.py:449/453`；arg_utils 字段 `:785-790` 为 `bool|None` → BooleanOptionalAction，可写 `--no-enable-flashinfer-autotune`） | RuntimeDefault（默认开，-O0 关） | 启动时 autotune FlashInfer/Triton 内核 | 仅启动时影响（FlashInfer autotune 在 SM80 GDN/QSA 相关内核可能耗启动时间）；**注意** recipe 里写的 `--disable-flashinfer-autotune` 在本版 arg_utils 中不存在（grep 无匹配）[源码] | 启动时间 / `VLLM_STARTUP_TIMING_DIR` |
| `VLLM_TRITON_JIT_WARMUP_NUM_THREADS` | env（`envs.py:1295`） | 4 | Triton JIT warmup 线程 | 仅启动 | — |
| `scheduler policy` | scheduler field（`:202`） | "fcfs" | 调度策略 | 未测 | — |

### 2.6 其他算子/显存/主机侧

| 名称 | 类型 | 默认值 | 作用 | SM80/Qwen4 可用性 / 预计影响 | 验证方式 |
|---|---|---|---|---|---|
| `--engram-config` | CLI（`arg_utils.py:1997`；`config/engram.py:53`） | 模型 config 内（cpu_offload True, disk_offload False, embedding_across_dp False, dp_shared_memory False, use_thp False, peer_group_size 0, peer_group_transport 'nvlink'） | PLE ngram 主机表 | `use_thp: true` 合法（需 cpu_offload=True 且 dp_shared_memory=False，`engram.py:128-130`）→ 20.5 GB 主机表用大页（`startup takes longer` `:82`）；**未测**，对稳态 decode 影响小 [推断] | 启动日志 / 内存（AnonHugePages） |
| `--kv-cache-layout`（`VLLM_KV_CACHE_LAYOUT`） | env（`envs.py:286`） | — | KV 布局 | 已是 BLNHC（日志行 123） | 日志 |
| `VLLM_ENABLE_HPC_OPS` | env（`envs.py:371`） | False | HPC ops | 默认关；Qwen4 热路径未见引用 [推断] | — |
| `VLLM_SKINNY_GEMM_MAX_WEIGHT_BYTES` | env（`envs.py:344`） | 0 | ROCm wvSplitK 权重字节上限 | 仅 ROCm 守卫，SM80 无效 [源码/推断] | — |
| `VLLM_USE_FUSED_MOE_GROUPED_TOPK` | env（`envs.py:234`） | True | MoE grouped topk | 未测关闭；默认开 | — |
| `--monokernel` | CLI（`arg_utils.py:1942`；`kernel.py:791`） | False | 单内核 decode（AMD） | SM80 不支持 | — |
| `--enable-flashinfer-autotune` 之外：`--enable-triton-autotune` | 同上 | RuntimeDefault | Triton launch config 调优 | 首次会编译/调优更多 Triton 内核（`VLLM_TRITON_AUTOTUNE_CACHE_DIR`），仅启动 | `VLLM_STARTUP_TIMING_DIR` |
| `VLLM_MQ_MAX_CHUNK_BYTES_MB` | env（`envs.py:2119`） | 16 | 多进程 executor IPC 分块 | 仅 executor IPC，不影响内核 | — |
| `VLLM_ENABLE_CUDAGRAPH_GC` | env（`envs.py:304`） | False | 图 GC | 仅 moriio/cpu [推断] | — |
| `--enable-chunked-prefill` 相关 `long_prefill_token_threshold` | 同上 | — | — | — | — |

---

## 3. 候选实验实测汇总（E1–E30）

> 早期实验前计划清单已全部实测闭环并移除；完整结果与处置见下方 **§3.1**。

## 3.1 候选实测结果（E1–E30）

以下为全部候选（E1–E30）的真机实测结论与最终处置（原始结果见 `eval/results/`）：

| 候选 | 结果 | 处置 |
|---|---|---|
| E1 fp8 weight-only draft lm_head（`--linear-backend marlin`） | 启动成功；单流 −3% vs nvfp4 头（digits_c1 238.2 vs 245）；c8/agent 持平 | 精度备选，不作速度默认 |
| E2 `VLLM_HUMMING_USE_F16_ACCUM=1` | 启动失败：`humming/kernel/humming.py:503 assert self.a_dtype in allowed_f16_dtypes`（SM80 仅 f16 激活） | 源码级不适用，排除 |
| E3 SM80 skinny GEMM 计划补丁 | **微基准否决**（`scripts/bench_skinny_gemm.py` → `eval/results/skinny_micro.json`）：lm_head M=4 最佳 skinny 594.9 µs vs cuBLAS 606.2 µs（+1.9%）；out_proj M=3–6 0.84–0.97×；M≥8 全部 0.53–0.93×（更慢）；M>16 kernel 不支持 | 不做，排除 |
| E4 nvfp4 KV | 启动成功；**KV 1,340,396 tokens（40.91×@32K，+74%）**；速度与 b6_final 持平；质量门：gsm8k −6.5 题、ceval −2.8、ifeval strict −1.7pt 等方向一致略低 → **有损** | 显存/容量有损选项，不入无损配方；e5+e4 组合 1,255,076（38.30×） |
| E5 prefill CUDA graphs（8192） | ABBA：agent_c32 TTFT 266–281 → 183–221 ms、agent_c16 TTFT −7~−45 ms、digits2_c8 +3–5%、decode_c16 +3–4%；代价 KV −6.4%（719,725）；code_c8 增益不稳定 | **可选增量**（agent 并发 TTFT） |
| E6 K 调度场景化 | 早前 b4/b5 已测：按内容收益大、按 bs 有正有负（digits_c1 −13%、digits2_c1 +25%、niah +45%） | 非通用默认 |
| E7 `--max-num-active-seqs 16` | agent_c32 退化为两波（2431.9 tok/s / TTFT 988.5 ms）、digits_c8 −4% | 排除 |
| E8 `--no-enable-flashinfer-autotune` | b14 @256K 实测：中性（warm 978.9 ms vs ctl 979.9；healthy 125 s vs 129 s） | 排除（无收益） |
| E9 `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=1024` | 中性（digits_c8 1240.7 vs 1232.8、prefill 16498 vs 16463） | 排除 |
| E10 humming vs marlin（ms32） | marlin：digits_c1 241.8 vs 245.0、digits2_c8 2044.5 vs 1937.5、code_c8 1478.8 vs 1359.4、agent_c16 2432 vs 2544；混合 | 保留 humming |
| E11 int4_per_group_32_asym / int8_per_group_32 | i4asym 与 nvfp4 头同速（digits_c1 249.8、agent_c16 2388.8）、精度更高；i8g32 全面慢（digits_c1 233.8、decode_c16 2902） | i4asym 作精度备选；i8g32 排除 |
| E12 engram `use_thp: true` | 与 base 相同（各场景 ±3% 内，warm TTFT 92.1 vs 36.2 属双峰噪声） | 中性，默认关闭 |
| E13 `--gdn-prefill-backend triton` | 与 base 持平（digits_c1 −3%、prefill −3%、其余 ±2%）；worker 启动 83.5 → 188.5 s（Triton 编译 105 kernels） | 排除（无收益 + 启动慢） |
| E14 `--async-scheduling-depth 3` | 与 base 持平（各场景 ±3%，prose_c1 +12.5% 属单次波动） | 排除 |
| E15 `VLLM_USE_FUSED_MOE_GROUPED_TOPK=0` | 与 base 持平（±3%） | 排除 |
| E16 `MAXSEQS=64` | **有效**：agent_c64 TTFT 1359 → 442 ms（−67%）、decode_c64 4120 → 5663（+37%）、agent_c64 3306 → 4073（+23%）；c16/c32 TTFT 略优（c32 287 → 226 ms），单流持平；KV 768,877 → 757,174（−1.5%）；启动 83.5 → 98.8 s | **纳入默认配方** |
| E17 HiSparse 主机内存稀疏 KV（`--attention-config.hisparse_config {"auto_total_host_mem_gib":64}`） | SM80 首次跑通（62 GiB pinned host + 1.94 GiB indexer 层）：GPU+host **971,447 tokens（29.65×@32K，稳态 42.81×，+28%）**；但速度全面降（单流 −3~−8%、prefill −11%、decode_c −4%），agent 并发崩（c16 800 vs 2547 tok/s、TTFT 1386 vs 153 ms），warm 135 vs 47 ms；且**与 `--prefix-match-unit 64` 互斥**（`HiSparseHostManager` 要求块对齐查找，`kv_cache_utils.py:958` 报错）——无 pmu64 本身就让 agent_c16 TTFT 153 → 594 ms | 不进速度配方；仅作无损容量备选（需接受并发退化） |
| E18 `MAXSEQS=64` + e5 prefill CUDA graphs | 与 ms64 持平（吞吐 ±2%）；agent TTFT 仅小幅降（c32 226 → 206、c64 442 → 415 ms，噪声边缘）；KV 757,174 → 715,629（−5.5%） | 不纳入默认（收益微小、KV 代价） |
| E19 `--use-replayssm`（b12_rssm） | **全面正收益**：c1 +1.8~5.9%、c8 聚合 +5~10.6%、decode_c16 +7.2%、decode_c32 +18.8%、decode_c64 +19.2%、agent_c64 +16.3%；KV 757,174 → **902,844（27.55×@32K，+19.2%）**；块 1088 → 1344（mamba 页对齐）；代价 startup 86.7 → 117.4 s（Triton 编译 38 kernel）、warm TTFT 8K 高档 56 → 105 ms（双峰）。机制：checkpoint h0 + 最近行 (d,k,G) 环重放，数学等价（非位级可复现栈，按机制无损） | **32K 高并发吞吐档**（256K warm TTFT 越 1,000 ms 线，不进 256K 默认；见 E24） |
| E20 `MAXSEQS=128`（b12_ms128） | c16–c64 无增益；多出 c128 档（agent_c128 3941.7 / TTFT 618 ms、decode_c128 5407.4）；KV −0.9% | 不升级；仅需 c>64 并发时可选 |
| E21 `--cache-aware-admission-window 64 --cache-aware-admission-threshold 0.0`（b12_caa64） | agent_c32 +2.6%（噪声），其余持平 | 排除 |
| E22 `--long-prefill-token-threshold 2048`（b12_lpt2048） | agent_c16 聚合 −8.9%、TTFT 150 → 239 ms | 排除 |
| E23 `--performance-mode interactivity`（b12_inter） | code_c1 −5%，agent 无增益 | 排除 |
| E24 256K 长上下文口径（b13：ms64 / rssm / ms64+GMEM 0.93） | 冷 252K TTFT 16.1–16.3 s、prefill ~15.5K tps；240K 前缀 95% 命中 warm TTFT：ms64 **976–987 ms**、gmem93 **980–995 ms**、rssm **997–1009 ms**（越 1000 ms 线）；KV：gmem 0.90 1,271,299（4.85×@262K）、rssm 1,309,465（5.00×）、**gmem 0.93 1,370,835（5.23×，+7.8%）**；conc4/8 两波阶梯 TTFT（容量只容 4–5 条 256K） | **GMEM 0.93 升为 256K 默认**；rssm 不进 256K 档 |
| E25 `MNT=16384` / `MNT=32768`（b14/b15，256K 口径） | MNT=16384：warm TTFT 中位 980 → **918–922 ms**（−6%，12.6K fresh 尾一次装进一个 chunk）、冷 252K −3%、conc4/8 wall −4~−5%（3.97→3.76 s、7.70→7.37 s）；代价 KV 1,370,835 → 1,292,980（−5.7%，4.93×@262K）。MNT=32768：warm **910 ms**、conc wall 3.735 / 7.251 s 最好，但 KV 1,160,923（−10.4%）。`MNT=16384 + VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=1024`：无增益（KV 1,271,299）；`MNT=16384 + GMEM=0.94`：KV 1,325,502（5.06×）但 TTFT/并发无增益；`MNT=16384` + prefill CUDA graph 16384：925.8 ms 无增益、KV −16.9%（1,139,242）、图捕获 22.3 s | **MNT=16384 纳入 256K 默认**；MNT=32768 作极限 TTFT 备选 |
| E26 `--prefix-cache-retention-interval None`（稠密前缀 checkpoint，b14_retnone / b15_retnone_mnt16k） | 首个 follow-up settle hit **0.0 → 0.937**、settle TTFT 16,267 → **1,244 ms**（MNT=8192）；叠加 MNT=16384：settle hit 0.907 / 1,680 ms，warm 919 ms 不回归。warm 稳态 TTFT 不变（986 ms）。`--enable-mamba-shared-prefix-checkpoint`：无效（settle 0.0）；`--no-enable-flashinfer-autotune` @256K：中性（978.9 ms） | **纳入 256K 默认**（修复 priming 后首个 follow-up 缓存不可见） |
| E27 主机内存 KV 卸载 @256K（b14_kvoff60 / b15_kvoff_simple24） | native `--kv-offloading-size 60` **启动失败**：`vllm/v1/kv_offload/cpu/shared_offload_region.py:317 os.memfd_create` AttributeError（本 venv python 3.13 构建无 os.memfd_create）；`VLLM_USE_SIMPLE_KV_OFFLOAD=1 --kv-offloading-size 24` 可启动（SimpleCPUOffloadConnector，1019 CPU blocks 23.99 GiB，mmap+cudaHostRegister，healthy 153 s），但 warm TTFT **1005–1011 ms 越 1000 ms 线**、conc4 3.934 s / conc8 7.666 s（无并发收益，只有 2 条请求异步恢复早 2–3 s 完成）；容量受 `ulimit -l` ~31 GiB 限制 | 排除（不进配方） |
| E28 kernel-iter：HC Triton 算子配置筛选（`scripts/ki_hc_probe.py` + `tools/kernel-iter`） | 17 个 up_gate_mix 候选 / 15 个 down_silu / 4 个 combine_norm / 5 个 gate_mix，图计时（20 次连续 launch 摊薄，设备端 µs/次）两阶段筛选（fast 4 访存点 → slow 10–12 访存点）：**slow 无一 median_ratio<1**（up 最好 up_s3 1.0023、up_g1/g4/g16 1.0000；down dn_w2 1.0070；combine_norm warps 2/8/16 全逐位不一致；gate_mix gm_bs512_w8 0.9922 但 robust wins 2<3、sign 0.5625 → 疑似噪声）。交叉点探针：`small_m` 在 M≤32 快（M=4 4.30 vs triton 6.91 µs），M≥40 triton 快；现有 SM80 分派阈值 32 已是最优（M=32 只差 0.4 µs）。`hc_gate_mix` 在 SM80 是死路径（仅 triton 不支持时走）。HC 基线：up 7.0–29.0 µs、down 6.4–10.6 µs、combine_norm 2.6–6.4 µs、gate_mix 1.9–25.3 µs | **否决不补丁**（算子已饱和，且不在 256K decode 瓶颈上） |
| E29 rk4v4 4-bit KV 离线原型（`scripts/ki_rk4v4_probe.py` → `eval/results/probe_ki_rk4v4.json`） | 数值（L=16384，GQA 16:2，与 bf16 参考比）：K 重建误差 0.0958（fp8 0.0266；naive INT4 0.108/outlier 0.197）、V 0.0970（fp8 0.0266）、logit 误差 mean 0.0048（gauss）/0.037（sink）≈ fp8 的 2.5–3.6×、**attention 输出相对误差 ~10%（V INT4 主导）** → 有损；容量同池每 block 24.109 → 8.67 MiB（QSA 主 KV 20,480 → 5,600 B/token，3.657×），1312 → 3648 blocks，1,292,980 → **3,969,024 tokens（4.93× → 15.14×@262K，+207%，推算）**。venv 无 INT4 KV kernel（只有 bf16/fp8/nvfp4），落地需 venv 外新 backend + 每步 decode 转换带宽 | 不做；容量有损档用原生 **nvfp4 KV**（E4：1,340,396 / 40.9×@32K，已过质量门） |
| E30 session hydration 可行性（`scripts/ki_hydration_probe.py`） | 本机实测带宽：pinned host↔GPU 25.3/26.3 GB/s；/tmp O_DIRECT 读 0.53 GB/s；NFS 读 0.10 GB/s。256K 会话镜像（241 blocks × 24.109 MiB）= 5.67 GiB ≈ 6.09 GB；冷 prefill 15.8 s → pinned host 恢复 0.24 s（~66×）、/tmp 11.5 s（1.4×）、NFS 61 s（不可行）。原生接口全不通：kv_offloading 是**进程内**换出（重启即失，且 b15_kvoff 越线/启动失败）、`FSOffloadingSpec` 缺 libcufile/GDS 内核模块、lmcache 未装、无整序列 dump/restore API；真做需 venv 外 KVConnector + GDN 30 层状态逐位对拍（≥1 周）。且它只优化重启冷启动，与稳态 warm TTFT ≤1000 ms 主目标无关 | 暂不做（仅惠及重启冷启动且无原生接口） |

## 4. 已排除 / 无效项（含依据）

### 4.1 实测负面或无效（b2–b5）[实测]

| 项 | 配置/数据 | 结论 |
|---|---|---|
| KV fp8（`--kv-cache-dtype fp8`） | b2_kvfp8：digits_c1 202.5 vs 217.0、digits2_c1 327.0 vs 351.6、niah ttft 135.6 vs 89.3 ms；且损精度 | 丢弃，KV 保持 bf16 |
| GDN Triton decode（`VLLM_GDN_DECODE_KERNEL=triton`） | b3_gdn_triton：−3~−7.5% 全面变慢 | 保持默认 cuda（融合 CUDA op） |
| humming grouped（`VLLM_HUMMING_MOE_GEMM_TYPE=grouped`） | b3_humming_grouped：digits_c1 −2.7%、code_c8 −11.4%、digits2_c8 −14.6%、niah −2.6% | 不用；humming 只用 indexed（b6_final 含） |
| `--no-async-scheduling` | b4_async_off：digits_c1 −10–12%、niah 435.6 vs 332.4 | 保持 auto 开启 |
| `--enable-mamba-shared-prefix-checkpoint` | b4_spc：warm 8000 55→156 ms，agent 回流到 ms8 水平 | 不采用 |
| K=4 全局 / `ksched_3_4` | b3_ksched_3_4：digits_c8 −8.7%、code_c8 −6.3%；K=4 全局 c8 差 | 保持 K=3 默认 |
| `ksched_1_4`（K=1@bs1） | b2_ksched_1_4：digits2_c1 241.3（坏）、code_c1 230.3 | 排除 |
| `VLLM_DISABLE_SHARED_EXPERTS_STREAM=1` | b2_nosharedstream：噪声内/略负（digits_c1 211.9 vs 217.0） | 保持默认（开辅助流） |
| `VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=128` | b2_share_thr128：≈中性 | 保持默认 256 |
| MNT=4096（短上下文） | b2_mnt4096：prefill_5000 341.5 ms（+9% 差）；注：256K 场景下 `MNT=16384` 已实测为最优（见 §3.1 E25） | 32K 保持 8192；256K 默认 **16384** |
| `VLLM_GDN_DECODE_KERNEL=cuda` 之外的 `enable_pdl` | 无开关；`enable_pdl=True` 在 `:3483` 但因 `is_arch_support_pdl` 仅 SM90+（`platforms/cuda.py:805-806`）SM80 不生效 | 无 PDL 可用 |
| `draft_lm_head_quantization: "fp8"`（字符串） | b2_drafthead_fp8：启动 ValueError “FP8 PTPC online quant requires a kernel that honors per-token activation quantization; MarlinFp8LinearKernel is W8A16 … Requires SM89+…” | SM80 不可用；改用 dict `{"weight":"fp8_per_channel_static","activation":null}`（见 E1，仍需解决 Humming bug）或 nvfp4 |
| `draft_lm_head_quantization: {"weight":"fp8_per_channel_static","activation":null}`（默认 Humming） | b3_dh_fp8wo：启动崩溃 `self.stride(-1) must be 1 to view Float8_e4m3fn as Int ... got 2048`（HummingFp8 优先） | 默认路径崩溃；配 `--linear-backend marlin` 可启动（见 §3.1 E1，单流 −3%，作精度备选） |
| `humming` 整体 | b2_humming（ms8 K=3）：单流 +2–4%，但 digits2_c8 −4.9%、code_c8 −9.2%；b4_humming（nvfp4 基线）：单流正、c8 混合 | 已作为 b6_final 一部分采用，但需 E10 复测（噪声 ±3–8%，c8 内容相关） |
| 全局 K=1/K=2/K=5/K=6/K=7 | e 系列：K=3 是通用折中；K=5 仅 niah 最佳（b2 修正后同口径），已用 K 调度场景化 | 默认 K=3 |
| `index_share_for_mtp_iteration=false` | e10：digits_c1 207.5 vs 216.9、code_c8 1325.6 vs 1399.7 | 保持 true |

### 4.2 源码级不可用/不适用（SM80 或 Qwen4 架构限制）[源码]

| 项 | 原因（源码位置） |
|---|---|
| `VLLM_BATCH_INVARIANT=1` | 与 spec/replayssm 不兼容（`qwen_gdn_linear_attn.py:1190`）；会禁用 skinny/hc 的 SM80 快路径（`hyperconnection.py:132-136`）；实质需 SM90+；排除 |
| `VLLM_MARLIN_USE_ATOMIC_ADD=1` | SM8x 不支持 bf16 atomicAdd，`marlin_utils.py:621-686`（`:683`）拒绝；Marlin MoE 走 splitK reduce |
| PDL | `platforms/cuda.py:805-806` `has_device_capability(90)`；SM80 无效 |
| `--moe-backend triton` | `triton_moe.py:226-231` FP8 block 需 `supports_fp8()`，SM80 无 FP8 tensor core → 无法实现 |
| `--moe-backend deep_gemm / flashinfer_cutlass / flashinfer_trtllm / …` | oracle/fp8.py 优先级与 kernel `is_supported` 依赖 SM89/90/100；SM80 仅 Marlin/Humming 可用 [源码] |
| QSA `--kv-cache-dtype fp8/fp8_e4m3` 的 FP8 decode kernel | `ops/qsa_fp8.py:383` 仅 Blackwell（sm100/sm121）；`ops/qsa.py:844-848`；SM80 走 Triton splitk（fp8 在 SM80 曾实测更慢） |
| `--attention-config.indexer_kv_dtype fp8` | `qsa_indexer.py:168-177` 需 `supports_fp8()`，SM80 抛 ValueError |
| `sparse_indexer_topk_backend=flashinfer_gvr2` | `ops/qsa_indexer.py:479-485` 需 cap family 100 |
| `sparse_indexer_topk_backend=cooperative` | `ops/qsa_indexer.py:594-605` 需 SM90；auto 用 `persistent_topk` |
| `target_lm_head_quantization` | 仅 `Literal["fp8"]`，DeepSeek-V4.1 DSpark（`speculative.py:551`） |
| `draft_sample_method=probabilistic` 对贪心请求 | 仅对 temperature>0 采样有效（`speculative.py:1533-1545`）；本仓库探针全 temperature=0 |
| `draft_early_exit` / `enable_adaptive_verification` | 仅 autoregressive drafter / dspark；Qwen4 MTP 不适用 [推断，见 §5.6] |
| `use_multi_module_mtp` | 与 index_share 不兼容（`speculative.py:2224-2238`，[推断]） |
| `--use-replayssm`（有 MTP spec 时） | `qwen_gdn_linear_attn.py:1341-1342`：ReplaySSM+spec 会绕过融合 GDN cuda spec decode，走 Triton verify 内核；**实测已证实可跑通**，32K 口径全面正收益，256K warm TTFT 越 1,000 ms 线（见 §3.1 E19/E24） |
| `--mamba-cache-dtype fp8` | `config/cache.py:189` MambaDType 无 fp8；MambaSSMDType fp8 仅 FlashInfer ReplaySSM（`config/vllm.py:4270-4365`）→ Qwen4 不用 |
| `VLLM_SKINNY_GEMM_MAX_WEIGHT_BYTES` | ROCm wvSplitK 守卫专用（`envs.py:344`） |
| `VLLM_USE_FUSED_MQA_TOPK` | 仅 dsa 稀疏 MLA indexer（SM100），`envs.py:67` 注释 |
| `VLLM_MOE_SKIP_PADDING` | SP only（`model.py:664`），TP1 无效果 |
| `VLLM_KV_CACHE_LAYOUT` | 当前已是 BLNHC（日志行 123） |
| `--meta-keys`/`--monokernel` | AMD/ROCm 预设（recipe amd extra_args）；SM80 不支持 |
| `--kv-cache-dtype nvfp4` 在 SM80 的官方支持 | 源码路径存在，官方 recipe 未列 SM80；实测可启动且 KV +74%，但质量门有损（见 §3.1 E4） |
| `VLLM_MOE_SKIP_PADDING` / `VLLM_ENABLE_HPC_OPS` / `VLLM_ENABLE_CUDAGRAPH_GC` / `VLLM_MQ_MAX_CHUNK_BYTES_MB` / `VLLM_SSM_CONV_STATE_LAYOUT` / `VLLM_TRITON_USE_TD` | 对这些 env 注释说明仅 SP/CPU/executor IPC/moriio/XPU 等路径；Qwen4 SM80 热路径无影响 [源码] |
| `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB` 调小 | 调小只会增加分块次数 → 不测调小 |
| `--enable-flashinfer-autotune` 的 recipe 写法 `--disable-flashinfer-autotune` | 本版 arg_utils 无此标志名（grep 无匹配）；正确写法 `--no-enable-flashinfer-autotune`（BooleanOptionalAction，arg_utils:785-790 + 391-393） |

### 4.3 其它“无意义/已否决”的工程项
- `VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD` 调小/调大：b2_share_thr128 中性 → 保持默认。
- `--kv-cache-dtype auto` 之外的 fp8：已弃。
- `--compilation-config '{"max_prefill_cudagraph_capture_tokens":...}'`：实测 8192 对短上下文并发 TTFT 有益，16384 对 256K 无增益且 KV −16.9%（见 §3.1 E5/E25）。
- `--monokernel`（AMD）不适用。
- `draft head fp8` 字符串别名（已排除，见上）。

---

## 5. 未解决项与口径说明

- **低优先级未测项**：`--mamba-backend triton`（Qwen4 走 GDN 直连路径，实际收益未验证）、`draft_early_exit` / `adaptive_verification` / `use_multi_module_mtp`（当前 Qwen4 MTP 路径未启用）、`indexer_logits_dtype`。
- **短上下文 warm TTFT 双峰**：8K 探针下偶发首续写 miss（~490 ms）与多档稳态（~35 / ~56 / ~90 ms）；在 256K 场景下已通过 `--prefix-cache-retention-interval None` 消除首个 follow-up 全量重算。
- **Greedy 非逐位确定性**：在该技术栈（Marlin MoE atomic-add + CUDA Graph）下，同一配置重复运行 greedy 输出并非逐位确定；质量门统一以同配置多次复测的统计分布（均值 ± 标准差）判定。

---

## 附录 A：源码路径速查（相对 `$SP` = `site-packages/vllm`）

- 模型：`$SP/models/qwen4_exp/nvidia/{model.py, mtp.py, qsa.py, qsa_indexer.py, hyperconnection.py, low_latency_gemm.py}`
- 算子：`$SP/models/qwen4_exp/nvidia/ops/{qsa.py, qsa_indexer.py, qsa_flashinfer.py, qsa_fp8.py, qsa_nvfp4.py, hc.py, cute_dsl/*}`
- GDN：`$SP/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py`
- MoE：`$SP/model_executor/layers/fused_moe/experts/{marlin_moe.py, triton_moe.py, fused_humming_moe.py}`、`$SP/model_executor/layers/fused_moe/oracle/fp8.py`
- 量化：`$SP/model_executor/layers/quantization/{base_config.py, online/*.py, utils/humming/{linear.py, priority.py}, utils/marlin_utils.py, utils/marlin_utils_fp8.py}`、`$SP/model_executor/kernels/linear/{__init__.py, fp8/humming.py, fp8/marlin.py, nvfp4/marlin.py, mixed_precision/*, cute_dsl/skinny_gemm.py}`
- 配置：`$SP/config/{vllm.py, compilation.py, kernel.py, attention.py, speculative.py, quantization.py, cache.py, mamba.py, engram.py, observability.py, scheduler.py}`
- CLI / 环境变量：`$SP/engine/arg_utils.py`、`$SP/envs.py`
- 投机解码：`$SP/v1/worker/gpu/spec_decode/eagle/{utils.py, config.py}`、`$SP/v1/worker/gpu/spec_decode/mtp/{config.py, speculator.py}`
- 第三方：`flashinfer/sparse.py`、`humming/tune/sm8x.py`、`humming/tune/base.py`
- 仓库内参考与证据：[`README.md`](../../README.md)、[`docs/environment.md`](../environment.md)、[`docs/vram-budget.md`](../vram-budget.md)、[`docs/rollback.md`](../rollback.md)、[`docs/analysis/2026-12-20-roofline.md`](../analysis/2026-12-20-roofline.md)、[`reference/vllm-recipe-qwen4-35b-a3b.yaml`](../../reference/vllm-recipe-qwen4-35b-a3b.yaml)、[`eval/reference/low_latency_gemm.py`](../../eval/reference/low_latency_gemm.py)、`eval/results/`
