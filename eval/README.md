# eval/ — 场景测试集与探针工装

两套东西：

1. **质量评测**（`harness/run_eval.py` + `harness/graders.py`）：12 个公开轻量任务集，greedy temp=0，协议固定，结果落 `results/eval_<tag>/`。
2. **性能探针**（`harness/bench_probe.py`）：与参考库 4080S 案例同口径的场景探针（digits/code/prose c1、c8 并发、冷 prefill 5000、RULER 8K NIAH）。
3. **客户端**（`harness/client.py`）：纯标准库 HTTP/SSE 客户端，测 TTFT/ITL/TPOT/decode tok/s、usage、reasoning、tool_calls。
4. **本地分词**（`harness/q4tok.py`）：`tokenizers` 加载 Qwen4 compat `tokenizer.json`，用于构造恰好 N token 的 prompt。
5. **长上下文/agent 探针**（`harness/longctx_probe.py`、`harness/agent_probes.py`）：256K 场景（`lc_cold_*`、`lc_warm_<P>_<N>_<REQ>`、`lc_conc_<P>_<N>_<C>`）与 agent 并发场景（`warmttft_*`、`agent_c*`、`decode_c*`）。
6. **Profiler**（`harness/prof_drive.py` 驱动、`harness/prof_analyze.py` 离线聚合 `prof/*.trace.json.gz`）。
7. **结果汇总**（`harness/summarize_probes.py`）：把 `results/probe_*.json` 汇总为对比表。

## 参考快照（`reference/`，只读）

`reference/vllm/*.py` 与 `reference/low_latency_gemm.py`（均在本目录 `eval/reference/` 下）是研究报告中行号引用（`docs/research/2026-12-20-vllm-operator-tuning.md` §1.3）对应的上游 vLLM 源码快照，不参与运行（`low_latency_gemm.py` 与当时 venv 内文件 sha256 一致）。`vendor/` 是 IFEval 官方 grader（`graders.py` 通过 `sys.path` 加载）。

## 数据（`_raw/`，不入库，可重新下载）

`_raw/` 被 `.gitignore` 排除；下载源为 hf-mirror / GitHub raw。布局：

| 文件 | 来源 | 用途 |
|---|---|---|
| `humaneval.parquet` / `humanevalplus_test.jsonl` | openai/openai_humaneval、evalplus/evalplus | 代码 pass@1 / 加严测试 |
| `gsm8k.parquet` | openai/gsm8k (test) | 数学精确匹配（3 位数） |
| `mmlupro.parquet` / `mmlupro_val.parquet` | TIGER-Lab/MMLU-Pro | 知识多选（10 选项） |
| `aime25_test.jsonl` | Maxwell-Jia/AIME_2024-style 2025 | 竞赛数学（reasoning low，`\boxed{}`） |
| `ifeval_input_data.jsonl` | google/IFEval | 指令遵循 541 条（官方 grader，vendored 在 `vendor/`） |
| `ruler8k_niah1.parquet` / `ruler8k_niah_mk1.parquet` / `ruler8k_vt.parquet` | NVIDIA/RULER（8K） | 长上下文检索/多键/变量追踪 |
| `ruler8k_niah1_prompt0.txt` | 上面 niah1 第 0 条导出 | 服务器无 pyarrow，探针读文本 |
| `bfcl_exec_simple.json`（JSONL 100 行） | gorilla BFCL v3 exec_simple | 工具调用（reasoning low） |
| `ceval_computer_network_test.parquet` | ceval/ceval-exam | 中文多选 |
| `tokenizer/Qwen4-35B-A3B-FP8/tokenizer.json` | 模型目录 `tokenizer-compat/` | 本地计数 |
| `ifeval_official/` | google-research/instruction_following_eval | 官方 grader 原始下载 |
| `nltk_data` | punkt / punkt_tab | IFEval grader 依赖（装到 `~/nltk_data`） |

## 运行

```bash
PY="python"
# 质量全套（可断点续跑；--outdir 已有内容会 resume）
"$PY" -I eval/harness/run_eval.py --suites all --tag base --workers 4 --outdir eval/results/eval_base
# 场景探针（本机经网络；正式数字在服务器回环跑，Q4_HOST=127.0.0.1）
"$PY" -I eval/harness/bench_probe.py --scenarios digits_c1,digits_c8,code_c1,prose_c1,prefill_5000,niah8k --reps 3 --out eval/results/probe_xxx.json
```

服务器副本在 `/data/q4/bench_q4/eval/`（venv `.venv-q4` 有 tokenizers/numpy，无 pyarrow → 探针用文本 prompt 文件）。

## 指标口径

- **decode_tps（c1）** = (completion_tokens − 1) / (t_last_token − t_first_token)，流式逐块时间戳；greedy、`reasoning_effort=off`、`ignore_eos=true`、256 输出 token。
- **agg_tps（c8）** = Σ completion_tokens / wall（8 并发同 prompt，从发起至最后一个请求结束）。
- **prefill_tps** = prompt_tokens / TTFT（冷：每次新 uuid 盐；前缀缓存开启）。
- 质量：HumanEval/HumanEval+ 用沙箱子进程跑 `check(entry_point)`；GSM8K 取 `####` 数字；AIME 取 `\boxed{}`/`####`/末整数；MMLU-Pro/C-Eval 取选项字母；RULER 按 gold 子串/有序字母；BFCL 对首个 tool_call 的 name+JSON 参数做松散相等；IFEval 用官方 strict/loose。

## 基线（2026-12-19，A800 80GB，vLLM 0.36 nightly，FP8 官量，MAXSEQS=4，无投机）

性能（服务器回环，n=3）：digits_c1 148.89 tok/s；digits_c8 449.4；code_c8 421.4；prose_c1 148.85；prefill_5000 15,813 tok/s（TTFT 317 ms）；niah8k decode 140.6 tok/s。
质量（`results/eval_base/summary_base.json`）：HE 95.73% · HE+ 89.63% · GSM8K 97.35% · MMLU-Pro 54.08% · AIME25 66.67% · IFEval strict 77.82/loose 82.26 · RULER 50/50 ×3 · BFCL 92.0% · C-Eval 67.84%。
