# Ouro-2.6B-Thinking：GPU metadata 修复与四系统吞吐对比

状态：验收数据完整。阶段一在本报告invariant数值配置下的正确性与性能门槛：通过。
配置统计：{"ok": 43, "kv_pool_oom": 2, "invalid_decode_barrier": 3}。有效配置各有完整预热及3轮测量；边界点保留失败/排队证据，不提供虚构的有效吞吐。

## 主要结果

下表只在完成三轮且无回退的实测点中比较；“最快”限于本报告配置与输入，不外推到其他硬件或模型。

| 输入长度 | BS | 最快系统 | Decode tok/s | LoopSpec ×AR（Decode） | LoopSpec ×AR（E2E） |
|---|---:|---|---:|---:|---:|
| 2048 | 1 | LoopSpec_fixed | 53.31 | 2.65 | 2.49 |
| 2048 | 8 | LoopCache 官方 | 269.65 | 1.54 | 1.37 |
| 2048 | 16 | LoopCache 官方 | 415.58 | 1.25 | 1.15 |
| 2048 | 32 | LoopCache 官方 | 532.61 | 0.94 | 0.96 |
| 4096 | 1 | LoopSpec_fixed | 51.77 | 2.75 | 2.45 |
| 4096 | 8 | LoopCache 官方 | 244.82 | 1.45 | 1.27 |
| 4096 | 16 | LoopCache 官方 | 362.77 | 1.16 | 1.08 |

## 实验条件与证据范围

- 主机 A12；TP=2；物理 GPU4/5（A100-80GB），UUID `GPU-25a02b46-4353-43fa-acf3-62bedbd98cb6` / `GPU-77884f42-7b1e-cd9f-5040-d63776da5190`。A10/A11因全部GPU忙而跳过，A系列均经X5持久通道访问。
- 同一 Ouro-2.6B-Thinking checkpoint，完整 `total_ut_steps=4`；权重、hidden 和 KV 为 BF16，不启用 KV quant。使用 checkpoint 自带 Thinking 模板；固定 AIME25 英文数学上下文拼接后在模板内部截断，各请求不同，输入 IDs 严格为2048或4096。完整模板、原文数据哈希、每请求 token IDs 见远端 `inputs.json`。
- `temperature=0, top_k=1, ignore_eos=True`，每请求输出512 tokens；每个cell完整512-token预热，再独立3轮512-token测量取中位数。通过单次batch envelope提交BS，禁止把小组吞吐冒称完整BS。
- AR/LoopSpec/DFlash：Torch2.14.1+cu130，SGLang基线v0.5.22的用户fork。使用已核验的invariant Triton GEMM，并禁用BF16 reduced-precision reduction；lm-head权重/输入仍BF16，输出FP32。AR/LoopSpec启用优化RoPE/SiLU；DFlash遵循现有hf_reference target适配及block_size=16。
- 官方LoopCache固定SHA `e8bb649c260dce7ece85958ce1288b131596c74e`，独立SGLang0.5.9/Torch2.9.1+cu128/Transformers4.57.1环境，method=3；使用官方数值实现，没有注入移植repo的invariant hook。框架与算子路径差异属于本次四系统配置，不能宣称完全相同的浮点执行。
- LoopCache固定method=3以测量用户指定的cyclic/width约束；当前官方`auto`在输入小于8192时选择method=1，本报告没有混入auto结果。外部observer仅增加计数与计时，官方tracked源码保持不变。
- 四系统decode CUDA Graph开启；原生SGLang prefill graph关闭。正式吞吐不启用Profiler。

## 修复与正确性

移植版实际链路为 `python/sglang/srt/speculative/loopspec/{worker,pipeline,utils}.py`。官方 `branching/manager.py` / `graph_ops.py`仅作只读参考。每请求预分配GPU mapping行，prefill一次初始化完整前缀，随后每lane仅更新有界未提交尾部和commit增量；R=4时增量大小与历史长度无关。一次固定16KiB控制包H2D、metadata kernel、embedding和hidden gather纳入prepare graph，core之后一次scatter保存稳定state-row中的hidden。 复杂度表述针对每lane的logical-prefix增量；整个batch仍随B和W增长。公共recurrent executor保留图内depth/role地址翻译，本次没有将注意力或全部GPU地址计算宣称为O(1)。

TP2每rank缓存完整BF16 embedding表，增加192MiB，消除逐步TP embedding collective。使用仓库既有派生权重缓存协议拒绝在线替换权重；加载不同checkpoint须重启worker。优化范围为Ouro无input injection的embedding-only prelude。

严格三方核验结果：`passed=True`；BS1/8各两次，共18条×128 tokens，AR/原版/修复版精确比对token IDs及长度，原版/修复版接受计数精确比对。CUDA lifecycle oracle另外覆盖单/双proposal、2K/8K前缀、异步拒绝、fork/prune/commit、请求row复用及eager/graph执行。

默认native cuBLAS路径曾失败：AR/orig仅8/18、AR/fixed仅10/18精确相同，BS8发生数值分歧；这些反例保留在`native-correctness.json`。invariant配置通过不等于native配置通过，正式矩阵没有把native性能与invariant正确性混用。

## prepare_rows 完整区间 profiling

以下是PyTorch Profiler与同步采集的完整函数CPU计时/CUDA event stream区间。GPU stream包含主机供给和TP等待，不是kernel busy时间；没有只挑metadata kernel，也没有移出slot分配。门槛为BS8两rank的CPU和GPU中位数均<0.3ms，P95/最大值仍保留。初始输入2048，profile输出128；历史A13约7ms不替代本次A12配对基线。

| 版本 | BS | TP rank | 样本数 | CPU中位 ms | CPU均值 ms | CPU P95 ms | CPU最大 ms | GPU stream中位 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 原版 | 8 | 0 | 146 | 10.8632 | 10.8241 | 12.7380 | 15.1957 | 10.8448 |
| 原版 | 8 | 1 | 146 | 10.7329 | 10.6997 | 12.5667 | 15.2008 | 10.7136 |
| 原版 | 16 | 0 | 113 | 20.1413 | 20.2393 | 22.6997 | 25.3857 | 20.1212 |
| 原版 | 16 | 1 | 113 | 20.0009 | 19.9906 | 22.3501 | 24.9821 | 19.9824 |
| 修复版 | 8 | 0 | 151 | 0.2866 | 0.3102 | 0.3336 | 2.5791 | 0.2678 |
| 修复版 | 8 | 1 | 151 | 0.2848 | 0.3087 | 0.3378 | 2.4906 | 0.2664 |
| 修复版 | 16 | 0 | 92 | 0.3801 | 0.4090 | 0.5635 | 1.2977 | 0.3607 |
| 修复版 | 16 | 1 | 92 | 0.3832 | 0.4052 | 0.5593 | 1.2755 | 0.3628 |

修复版BS8的GPU stream均值为0.2891–0.2917ms，P95为0.3116–0.3155ms，最大值为2.4710–2.5586ms；门槛通过不表示每一步均低于0.3ms。

补充直接读取PyTorch CPU `user_annotation`：上表外层CPU计时额外包含测量用CUDA event的创建与record；下表是相同PID、相同调用顺序、相同完整BS过滤的完整函数body区间。两种口径并列保留，不改变已记录的外层中位数验收门槛。

| 版本 | BS | TP rank | 样本数 | CPU body中位 ms | CPU body均值 ms | CPU body P95 ms | CPU body最大 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| 原版 | 8 | 0 | 146 | 10.8080 | 10.7682 | 12.6809 | 15.1406 |
| 原版 | 8 | 1 | 146 | 10.6794 | 10.6450 | 12.5013 | 15.1451 |
| 原版 | 16 | 0 | 113 | 20.0866 | 20.1855 | 22.6470 | 25.3276 |
| 原版 | 16 | 1 | 113 | 19.9491 | 19.9341 | 22.2884 | 24.9229 |
| 修复版 | 8 | 0 | 151 | 0.2399 | 0.2629 | 0.2878 | 2.4513 |
| 修复版 | 8 | 1 | 151 | 0.2385 | 0.2618 | 0.2856 | 2.4344 |
| 修复版 | 16 | 0 | 92 | 0.3303 | 0.3598 | 0.5135 | 1.2503 |
| 修复版 | 16 | 1 | 92 | 0.3314 | 0.3457 | 0.4992 | 0.7907 |

## 四系统测量

![四系统吞吐随BS变化](throughput.png)

Pure decode以所有请求首token抵达之后为起点，以最后响应为终点，只计该区间剩余tokens。若有请求在此起点前已经结束，该cell无效，不把排队串行化当作完整BS。E2E包含提交、排队、prefill与decode。TTFT/prefill前段及所有原始时间戳保存在JSON；它不是独立GPU prefill kernel耗时。TPOT为逐请求首token后的时间/剩余tokens均值。显存为250ms采样的最大单卡占用，可能漏过更短的瞬时峰值；表中依次列三轮正式测量峰值/包含完整预热的峰值，含预留KV与graphs，不是两卡总和。连续sweep的含预热峰值还可能包含前一配置残留缓存的释放/重建过渡。原生服务预分配静态KV池，官方LoopCache随批次分配/复用缓存，NVML峰值差异不能直接解释为KV压缩倍率。

γ定义随算法不同：AR=1 token/full-R step；LoopSpec=verified token/core cycle（接受率=accepted/tested，另存等价AR步数4γ）；DFlash=completion tokens/verify calls（含bonus）；LoopCache method=3为verified outputs/完整depth=4 cyclic cycle，官方`BatchDecoder.cycle()`内部执行四个tick phase，JSON另存每core phase的γ/4。官方未提供draft accepted/tested概率。禁止将这些γ当成同一接受长度直接比较。

### 输入2048 / 输出512

| 系统 | BS | 状态 | Decode tok/s | E2E tok/s | TPOT ms/tok | γ | 接受率 | 峰值 GiB/卡（测量/含预热） | Decode ×AR | Decode ×Fixed |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AR | 1 | ok | 20.09 | 19.35 | 49.77 | 1.000 | — | 68.46 / 68.46 | 1.00 | 0.38 |
| AR | 2 | ok | 38.18 | 35.52 | 52.48 | 1.000 | — | 68.46 / 68.46 | 1.00 | 0.42 |
| AR | 4 | ok | 71.11 | 62.30 | 56.53 | 1.000 | — | 68.46 / 68.46 | 1.00 | 0.49 |
| AR | 8 | ok | 131.04 | 103.68 | 61.66 | 1.000 | — | 68.46 / 68.46 | 1.00 | 0.65 |
| AR | 16 | ok | 228.60 | 154.52 | 71.48 | 1.000 | — | 68.49 / 68.49 | 1.00 | 0.80 |
| AR | 32 | ok | 373.35 | 209.22 | 88.31 | 1.000 | — | 68.53 / 68.53 | 1.00 | 1.06 |
| LoopSpec_fixed | 1 | ok | 53.31 | 48.13 | 18.76 | 0.795 | 91.6% | 68.96 / 68.96 | 2.65 | 1.00 |
| LoopSpec_fixed | 2 | ok | 90.72 | 76.63 | 21.51 | 0.768 | 90.1% | 68.96 / 68.96 | 2.38 | 1.00 |
| LoopSpec_fixed | 4 | ok | 146.35 | 112.42 | 25.76 | 0.764 | 89.9% | 68.97 / 68.97 | 2.06 | 1.00 |
| LoopSpec_fixed | 8 | ok | 201.27 | 141.81 | 33.82 | 0.748 | 88.9% | 68.97 / 68.97 | 1.54 | 1.00 |
| LoopSpec_fixed | 16 | ok | 285.09 | 177.88 | 50.56 | 0.719 | 87.1% | 68.99 / 68.99 | 1.25 | 1.00 |
| LoopSpec_fixed | 32 | ok | 350.64 | 200.51 | 84.47 | 0.720 | 87.2% | 69.03 / 69.03 | 0.94 | 1.00 |
| DFlash | 1 | ok | 23.28 | 22.29 | 42.95 | 2.573 | 10.5% | 69.72 / 69.72 | 1.16 | 0.44 |
| DFlash | 2 | ok | 38.60 | 35.93 | 47.72 | 2.312 | 8.7% | 69.72 / 69.72 | 1.01 | 0.43 |
| DFlash | 4 | ok | 76.07 | 66.15 | 49.82 | 2.265 | 8.4% | 69.72 / 69.72 | 1.07 | 0.52 |
| DFlash | 8 | ok | 130.89 | 104.12 | 55.31 | 2.201 | 8.0% | 69.72 / 69.72 | 1.00 | 0.65 |
| DFlash | 16 | ok | 237.76 | 161.89 | 71.65 | 2.103 | 7.3% | 69.72 / 69.72 | 1.04 | 0.83 |
| DFlash | 32 | invalid_decode_barrier | — | — | — | 2.097 | 7.3% | 69.72 / 69.72 | — | — |
| LoopCache 官方 | 1 | ok | 49.13 | 46.18 | 20.35 | 2.291 | — | 6.13 / 6.14 | 2.45 | 0.92 |
| LoopCache 官方 | 2 | ok | 88.10 | 83.41 | 21.99 | 2.227 | — | 9.09 / 9.09 | 2.31 | 0.97 |
| LoopCache 官方 | 4 | ok | 172.61 | 159.34 | 22.88 | 2.231 | — | 12.54 / 15.44 | 2.43 | 1.18 |
| LoopCache 官方 | 8 | ok | 269.65 | 239.54 | 26.92 | 2.213 | — | 21.21 / 28.98 | 2.06 | 1.34 |
| LoopCache 官方 | 16 | ok | 415.58 | 351.71 | 35.39 | 2.187 | — | 37.24 / 53.02 | 1.82 | 1.46 |
| LoopCache 官方 | 32 | ok | 532.61 | 436.71 | 56.01 | 2.193 | — | 69.26 / 79.12 | 1.43 | 1.52 |

### 输入4096 / 输出512

| 系统 | BS | 状态 | Decode tok/s | E2E tok/s | TPOT ms/tok | γ | 接受率 | 峰值 GiB/卡（测量/含预热） | Decode ×AR | Decode ×Fixed |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AR | 1 | ok | 18.80 | 17.48 | 53.20 | 1.000 | — | 68.53 / 68.53 | 1.00 | 0.36 |
| AR | 2 | ok | 35.42 | 31.04 | 56.56 | 1.000 | — | 68.53 / 68.53 | 1.00 | 0.45 |
| AR | 4 | ok | 65.64 | 51.84 | 61.20 | 1.000 | — | 68.53 / 68.53 | 1.00 | 0.52 |
| AR | 8 | ok | 115.00 | 78.41 | 70.14 | 1.000 | — | 68.53 / 68.53 | 1.00 | 0.69 |
| AR | 16 | ok | 189.22 | 106.78 | 85.88 | 1.000 | — | 68.53 / 68.53 | 1.00 | 0.86 |
| AR | 32 | kv_pool_oom | — | — | — | — | — | — | — | — |
| LoopSpec_fixed | 1 | ok | 51.77 | 42.83 | 19.32 | 0.834 | 93.5% | 69.03 / 69.03 | 2.75 | 1.00 |
| LoopSpec_fixed | 2 | ok | 79.26 | 59.95 | 23.68 | 0.766 | 90.0% | 69.03 / 69.03 | 2.24 | 1.00 |
| LoopSpec_fixed | 4 | ok | 126.55 | 83.39 | 30.08 | 0.765 | 90.0% | 69.03 / 69.03 | 1.93 | 1.00 |
| LoopSpec_fixed | 8 | ok | 166.76 | 99.39 | 42.07 | 0.746 | 88.8% | 69.03 / 69.03 | 1.45 | 1.00 |
| LoopSpec_fixed | 16 | ok | 219.50 | 115.70 | 66.38 | 0.721 | 87.3% | 69.03 / 69.03 | 1.16 | 1.00 |
| LoopSpec_fixed | 32 | kv_pool_oom | — | — | — | — | — | — | — | — |
| DFlash | 1 | ok | 19.10 | 17.78 | 52.36 | 3.030 | 13.6% | 69.72 / 69.72 | 1.02 | 0.37 |
| DFlash | 2 | ok | 24.69 | 22.53 | 68.17 | 2.376 | 9.2% | 69.72 / 69.72 | 0.70 | 0.31 |
| DFlash | 4 | ok | 50.06 | 41.85 | 75.02 | 2.251 | 8.4% | 69.72 / 69.72 | 0.76 | 0.40 |
| DFlash | 8 | ok | 87.72 | 65.14 | 83.58 | 2.237 | 8.3% | 69.72 / 69.72 | 0.76 | 0.53 |
| DFlash | 16 | ok | 158.73 | 97.58 | 112.68 | 2.117 | 7.5% | 69.72 / 69.72 | 0.84 | 0.72 |
| DFlash | 32 | invalid_decode_barrier | — | — | — | 2.109 | 7.4% | 69.72 / 69.72 | — | — |
| LoopCache 官方 | 1 | ok | 50.34 | 44.50 | 19.86 | 2.366 | — | 8.57 / 69.28 | 2.68 | 0.97 |
| LoopCache 官方 | 2 | ok | 90.13 | 80.54 | 21.57 | 2.286 | — | 12.37 / 12.37 | 2.54 | 1.14 |
| LoopCache 官方 | 4 | ok | 164.34 | 140.75 | 23.78 | 2.286 | — | 19.25 / 23.01 | 2.50 | 1.30 |
| LoopCache 官方 | 8 | ok | 244.82 | 197.55 | 30.21 | 2.207 | — | 32.86 / 43.60 | 2.13 | 1.47 |
| LoopCache 官方 | 16 | ok | 362.77 | 272.87 | 41.36 | 2.183 | — | 60.10 / 71.67 | 1.92 | 1.65 |
| LoopCache 官方 | 32 | invalid_decode_barrier | — | — | — | 2.190 | — | 66.88 / 74.97 | — | — |

## 矩阵输出审计

除阶段一硬验收外，对共同可行cell的每轮输出进行逐请求比较。下表分别列前128 tokens及完整512 tokens与本次AR一致的序列数；不可行BS没有伪造参考输出。

| 系统对AR | 比较序列数 | 前128 tokens精确一致 | 完整512 tokens精确一致 |
|---|---:|---:|---:|
| LoopSpec_fixed | 282 | 282 | 282 |
| DFlash | 186 | 120 | 12 |
| LoopCache 官方 | 282 | 111 | 6 |

LoopSpec矩阵完整512-token严格比较：`True`。逐请求首分歧位置和三轮重复一致性保存在`cross-system-tokens.json`。

存在跨实现token分歧，不能把该系统的吞吐称为与此AR逐token相同输出的速度。不同框架/算子路径是已知配置差异，但尚未单独证明所有分歧的原因；此处性能表是输入/输出长度对齐的系统实测，不是做题准确率评测。

## 容量与限制

| 系统 | 输入长度 | 最大无回退实测BS | 失败/限制点 |
|---|---:|---:|---|
| AR | 2048 | 32 | 请求网格内未触边界；不推断更大BS可行 |
| AR | 4096 | 16 | BS32: kv_pool_oom |
| LoopSpec_fixed | 2048 | 32 | 请求网格内未触边界；不推断更大BS可行 |
| LoopSpec_fixed | 4096 | 16 | BS32: kv_pool_oom |
| DFlash | 2048 | 16 | BS32: invalid_decode_barrier |
| DFlash | 4096 | 16 | BS32: invalid_decode_barrier |
| LoopCache 官方 | 2048 | 32 | 请求网格内未触边界；不推断更大BS可行 |
| LoopCache 官方 | 4096 | 16 | BS32: invalid_decode_barrier |

官方当前SHA在`sglang/loopcache_sglang/worker.py:164`要求greedy top_k=1；`loopcache/batching/decoder.py:20`使用`min(max_active, max(1,256//batch))`，Ouro的max_active=5。运行时实际batch/width如下，源代码行号与历史版本不同：

| 输入长度 | 请求BS | 实际内部batch | 实际width | 状态 |
|---|---:|---|---|---|
| 2048 | 1 | [1] | [5] | ok |
| 2048 | 2 | [2] | [5] | ok |
| 2048 | 4 | [4] | [5] | ok |
| 2048 | 8 | [8] | [5] | ok |
| 2048 | 16 | [16] | [5] | ok |
| 2048 | 32 | [32] | [5] | ok |
| 4096 | 1 | [1] | [5] | ok |
| 4096 | 2 | [2] | [5] | ok |
| 4096 | 4 | [4] | [5] | ok |
| 4096 | 8 | [8] | [5] | ok |
| 4096 | 16 | [16] | [5] | ok |
| 4096 | 32 | [14, 18] | [5] | invalid_decode_barrier |

本次已测width始终为5，`256//batch`没有进一步降低max_active；实际分组较小且未通过并发barrier的点不能称为所请求BS的同步批次。

状态说明：`kv_pool_oom`为已配置KV slot池耗尽，`cuda_oom`才是CUDA显存分配失败；`retraction`为KV回退；`invalid_decode_barrier`表示至少一条请求已完成而其他请求尚未收到首token，不满足该BS的并发计时条件；`split_batch`表示官方实际固定分组小于请求BS；`not_run_after_boundary`为触边界后未继续测量。没有实测到CUDA OOM就不写OOM，排队限制与显存OOM分开报告。

## 复现与文件

远端根目录：`/homes/ruoxi07/experiments/loopspec/2026-12-01-gpu-metadata`。结构化汇总见同目录交付的`results.json`；每轮原始SSE token IDs、时间戳、内存样本、server.log、launch.json、preflight.json及gpu-after.json均保留。原始Profiler trace较大，留在远端profile目录；JSON汇总保留绝对原始路径。

以下命令来自实际launch.json。须配套该文件记录的PYTHONPATH、CUDA_HOME、LD_LIBRARY_PATH及invariant环境变量；不可只复制模型参数而遗漏数值配置。

新建一个未使用的复现目录，并复用原始输入fixture。以下命令只复制输入数据；代码仍通过Git检出实际SHA。

```sh
mkdir -p /homes/ruoxi07/experiments/loopspec/reproduce-gpu-metadata-001
cp /homes/ruoxi07/experiments/loopspec/2026-12-01-gpu-metadata/inputs.json /homes/ruoxi07/experiments/loopspec/reproduce-gpu-metadata-001/inputs.json
```

### AR

SHA：`55bd66a5b0a3f2021b73a24831d2593417b521d9`；repo：`/homes/ruoxi07/repo/sglang-gpu-metadata`。

```sh
export PYTHONPATH=/homes/ruoxi07/repo/sglang-gpu-metadata/research/loopspec/experiments/2026-11-30-specvq/hooks:/homes/ruoxi07/repo/sglang-gpu-metadata/python
export CUDA_VISIBLE_DEVICES=4,5
export LD_LIBRARY_PATH=/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/compat:/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/cuda13/nvidia/cu13/lib:/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/compat:/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/cuda13/lib64:/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/compat/usr/local/cuda/compat:/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/cuda13/lib64:
export CUDA_HOME=/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/cuda13/nvidia/cu13
export PATH=/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/cuda13/nvidia/cu13/bin:/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/venv/bin:/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/venv/bin:/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/cuda13/bin:/homes/ruoxi07/anaconda3/condabin:/homes/ruoxi07/.nvm/versions/node/v24.18.0/bin:/homes/ruoxi07/.local/bin:/homes/ruoxi07/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/games:/usr/local/games:/snap/bin
export SPECVQ_GEMM_FULL_PRECISION=1
export SPECVQ_INVARIANT_MATH=1
export SGLANG_ENABLE_COLOCATED_BATCH_GEN=1
/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/venv/bin/python -m sglang.launch_server --model-path /homes/ruoxi07/models/Ouro-2.6B-Thinking --trust-remote-code --host 127.0.0.1 --port 31441 --tp-size 2 --dtype bfloat16 --context-length 8192 --max-running-requests 32 --mem-fraction-static .85 --disable-radix-cache --chunked-prefill-size 512 --random-seed 0 --stream-interval 1 --return-output-ids --attention-backend triton --sampling-backend pytorch --page-size 1 --incremental-streaming-output --disable-overlap-schedule --cuda-graph-backend-decode full --cuda-graph-bs-decode 1 2 4 8 16 32 --cuda-graph-backend-prefill disabled --decode-log-interval 10 --ouro-decode-profile optimized --triton-attention-num-kv-splits 8 --enable-fp32-lm-head
```

原始矩阵目录：`/homes/ruoxi07/experiments/loopspec/2026-12-01-gpu-metadata/matrix/ar-r5-invariant`。

正式复现使用下列驱动命令；驱动自行启动并清理上面的服务，执行完整预热和三轮矩阵：

```sh
/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/venv/bin/python /homes/ruoxi07/repo/sglang-gpu-metadata/research/loopspec/experiments/2026-12-01-gpu-metadata/run_service.py --root /homes/ruoxi07/experiments/loopspec/reproduce-gpu-metadata-001 --system ar --repo /homes/ruoxi07/repo/sglang-gpu-metadata --phase matrix --gpus 4,5 --port 31441 --attempt reproduce --math-profile invariant --server-python /homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/venv/bin/python --model /homes/ruoxi07/models/Ouro-2.6B-Thinking
```

### LoopSpec_fixed

SHA：`55bd66a5b0a3f2021b73a24831d2593417b521d9`；repo：`/homes/ruoxi07/repo/sglang-gpu-metadata`。

```sh
export PYTHONPATH=/homes/ruoxi07/repo/sglang-gpu-metadata/research/loopspec/experiments/2026-11-30-specvq/hooks:/homes/ruoxi07/repo/sglang-gpu-metadata/python
export CUDA_VISIBLE_DEVICES=4,5
export LD_LIBRARY_PATH=/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/compat:/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/cuda13/nvidia/cu13/lib:/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/compat:/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/cuda13/lib64:/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/compat/usr/local/cuda/compat:/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/cuda13/lib64:
export CUDA_HOME=/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/cuda13/nvidia/cu13
export PATH=/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/cuda13/nvidia/cu13/bin:/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/venv/bin:/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/venv/bin:/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/cuda13/bin:/homes/ruoxi07/anaconda3/condabin:/homes/ruoxi07/.nvm/versions/node/v24.18.0/bin:/homes/ruoxi07/.local/bin:/homes/ruoxi07/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/games:/usr/local/games:/snap/bin
export SPECVQ_GEMM_FULL_PRECISION=1
export SPECVQ_INVARIANT_MATH=1
export SGLANG_ENABLE_COLOCATED_BATCH_GEN=1
/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/venv/bin/python -m sglang.launch_server --model-path /homes/ruoxi07/models/Ouro-2.6B-Thinking --trust-remote-code --host 127.0.0.1 --port 31442 --tp-size 2 --dtype bfloat16 --context-length 8192 --max-running-requests 32 --mem-fraction-static .85 --disable-radix-cache --chunked-prefill-size 512 --random-seed 0 --stream-interval 1 --return-output-ids --attention-backend triton --sampling-backend pytorch --page-size 1 --incremental-streaming-output --disable-overlap-schedule --cuda-graph-backend-decode full --cuda-graph-bs-decode 1 2 4 8 16 32 --cuda-graph-backend-prefill disabled --decode-log-interval 10 --ouro-decode-profile optimized --triton-attention-num-kv-splits 8 --speculative-algorithm LOOPSPEC --speculative-draft-depth 1 --enable-fp32-lm-head
```

原始矩阵目录：`/homes/ruoxi07/experiments/loopspec/2026-12-01-gpu-metadata/matrix/fixed-r5-invariant`。

正式复现使用下列驱动命令；驱动自行启动并清理上面的服务，执行完整预热和三轮矩阵：

```sh
/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/venv/bin/python /homes/ruoxi07/repo/sglang-gpu-metadata/research/loopspec/experiments/2026-12-01-gpu-metadata/run_service.py --root /homes/ruoxi07/experiments/loopspec/reproduce-gpu-metadata-001 --system fixed --repo /homes/ruoxi07/repo/sglang-gpu-metadata --phase matrix --gpus 4,5 --port 31442 --attempt reproduce --math-profile invariant --server-python /homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/venv/bin/python --model /homes/ruoxi07/models/Ouro-2.6B-Thinking
```

### DFlash

SHA：`55bd66a5b0a3f2021b73a24831d2593417b521d9`；repo：`/homes/ruoxi07/repo/sglang-gpu-metadata`。

```sh
export PYTHONPATH=/homes/ruoxi07/repo/sglang-gpu-metadata/research/loopspec/experiments/2026-11-30-specvq/hooks:/homes/ruoxi07/repo/sglang-gpu-metadata/python
export CUDA_VISIBLE_DEVICES=4,5
export LD_LIBRARY_PATH=/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/compat:/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/cuda13/nvidia/cu13/lib:/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/compat:/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/cuda13/lib64:/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/compat/usr/local/cuda/compat:/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/cuda13/lib64:
export CUDA_HOME=/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/cuda13/nvidia/cu13
export PATH=/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/cuda13/nvidia/cu13/bin:/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/venv/bin:/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/venv/bin:/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/cuda13/bin:/homes/ruoxi07/anaconda3/condabin:/homes/ruoxi07/.nvm/versions/node/v24.18.0/bin:/homes/ruoxi07/.local/bin:/homes/ruoxi07/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/games:/usr/local/games:/snap/bin
export SPECVQ_GEMM_FULL_PRECISION=1
export SPECVQ_INVARIANT_MATH=1
export SGLANG_ENABLE_COLOCATED_BATCH_GEN=1
/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/venv/bin/python -m sglang.launch_server --model-path /homes/ruoxi07/models/Ouro-2.6B-Thinking --trust-remote-code --host 127.0.0.1 --port 31443 --tp-size 2 --dtype bfloat16 --context-length 8192 --max-running-requests 32 --mem-fraction-static .85 --disable-radix-cache --chunked-prefill-size 512 --random-seed 0 --stream-interval 1 --return-output-ids --attention-backend triton --sampling-backend pytorch --page-size 1 --incremental-streaming-output --disable-overlap-schedule --cuda-graph-backend-decode full --cuda-graph-bs-decode 1 2 4 8 16 32 --cuda-graph-backend-prefill disabled --decode-log-interval 10 --speculative-algorithm DFLASH --speculative-draft-model-path /homes/ruoxi07/experiments/loopspec/tp2-20261106/models/Ouro-2.6B-Thinking-DFlash --speculative-dflash-block-size 16 --enable-fp32-lm-head
```

原始矩阵目录：`/homes/ruoxi07/experiments/loopspec/2026-12-01-gpu-metadata/matrix/dflash-r5-invariant`。

正式复现使用下列驱动命令；驱动自行启动并清理上面的服务，执行完整预热和三轮矩阵：

```sh
/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/venv/bin/python /homes/ruoxi07/repo/sglang-gpu-metadata/research/loopspec/experiments/2026-12-01-gpu-metadata/run_service.py --root /homes/ruoxi07/experiments/loopspec/reproduce-gpu-metadata-001 --system dflash --repo /homes/ruoxi07/repo/sglang-gpu-metadata --phase matrix --gpus 4,5 --port 31443 --attempt reproduce --math-profile invariant --server-python /homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/venv/bin/python --model /homes/ruoxi07/models/Ouro-2.6B-Thinking --draft /homes/ruoxi07/experiments/loopspec/tp2-20261106/models/Ouro-2.6B-Thinking-DFlash
```

### LoopCache 官方

SHA：`e8bb649c260dce7ece85958ce1288b131596c74e`；repo：`/homes/ruoxi07/repo/LoopCache-official`。

```sh
export PYTHONPATH=/homes/ruoxi07/repo/LoopCache-official:/homes/ruoxi07/repo/LoopCache-official/sglang
export CUDA_VISIBLE_DEVICES=4,5
export LD_LIBRARY_PATH=/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/compat:/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/cuda13/nvidia/cu13/lib:/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/compat:/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/cuda13/lib64:/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/compat/usr/local/cuda/compat:/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/cuda13/lib64:
export CUDA_HOME=/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/cuda13/nvidia/cu13
export PATH=/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/cuda13/nvidia/cu13/bin:/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/venv/bin:/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/venv/bin:/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/cuda13/bin:/homes/ruoxi07/anaconda3/condabin:/homes/ruoxi07/.nvm/versions/node/v24.18.0/bin:/homes/ruoxi07/.local/bin:/homes/ruoxi07/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/games:/usr/local/games:/snap/bin
unset SPECVQ_GEMM_FULL_PRECISION
unset SPECVQ_INVARIANT_MATH
unset SGLANG_ENABLE_COLOCATED_BATCH_GEN
/homes/ruoxi07/experiments/loopspec/2026-12-01-gpu-metadata/loopcache-env/bin/python /homes/ruoxi07/repo/sglang-gpu-metadata/research/loopspec/experiments/2026-12-01-gpu-metadata/observe_loopcache.py --model-path /homes/ruoxi07/models/Ouro-2.6B-Thinking --trust-remote-code --host 127.0.0.1 --port 31444 --tp-size 2 --dtype bfloat16 --context-length 8192 --max-running-requests 32 --mem-fraction-static .85 --disable-radix-cache --chunked-prefill-size 512 --random-seed 0 --stream-interval 1 --loopcache-method 3 --loopcache-model ouro-2.6b-thinking
```

原始矩阵目录：`/homes/ruoxi07/experiments/loopspec/2026-12-01-gpu-metadata/matrix/loopcache-r5-official`。

正式复现使用下列驱动命令；驱动自行启动并清理上面的服务，执行完整预热和三轮矩阵：

```sh
/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/venv/bin/python /homes/ruoxi07/repo/sglang-gpu-metadata/research/loopspec/experiments/2026-12-01-gpu-metadata/run_service.py --root /homes/ruoxi07/experiments/loopspec/reproduce-gpu-metadata-001 --system loopcache --repo /homes/ruoxi07/repo/LoopCache-official --phase matrix --gpus 4,5 --port 31444 --attempt reproduce --math-profile native --server-python /homes/ruoxi07/experiments/loopspec/2026-12-01-gpu-metadata/loopcache-env/bin/python --model /homes/ruoxi07/models/Ouro-2.6B-Thinking
```

### 阶段一复现

原版仓库须固定在`1fd5341571b1c5b092a3f9b62ed21cd1e8b6ac7d`，修复版为本报告native launch记录的SHA。使用前面的native CUDA环境；下列命令顺序执行，驱动会设置invariant math和服务端PYTHONPATH。

```sh
export PYTHONPATH=/homes/ruoxi07/repo/sglang-gpu-metadata/research/loopspec/experiments/2026-11-30-specvq/hooks:/homes/ruoxi07/repo/sglang-gpu-metadata/python
export CUDA_VISIBLE_DEVICES=4,5
export LD_LIBRARY_PATH=/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/compat:/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/cuda13/nvidia/cu13/lib:/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/compat:/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/cuda13/lib64:/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/compat/usr/local/cuda/compat:/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/cuda13/lib64:
export CUDA_HOME=/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/cuda13/nvidia/cu13
export PATH=/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/cuda13/nvidia/cu13/bin:/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/venv/bin:/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/venv/bin:/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/cuda13/bin:/homes/ruoxi07/anaconda3/condabin:/homes/ruoxi07/.nvm/versions/node/v24.18.0/bin:/homes/ruoxi07/.local/bin:/homes/ruoxi07/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/games:/usr/local/games:/snap/bin
export SPECVQ_GEMM_FULL_PRECISION=1
export SPECVQ_INVARIANT_MATH=1
export SGLANG_ENABLE_COLOCATED_BATCH_GEN=1
/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/venv/bin/python /homes/ruoxi07/repo/sglang-gpu-metadata/research/loopspec/experiments/2026-12-01-gpu-metadata/run_service.py --root /homes/ruoxi07/experiments/loopspec/reproduce-gpu-metadata-001 --system ar --repo /homes/ruoxi07/repo/sglang-gpu-metadata --phase correctness --gpus 4,5 --port 31501 --attempt reproduce --math-profile invariant
/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/venv/bin/python /homes/ruoxi07/repo/sglang-gpu-metadata/research/loopspec/experiments/2026-12-01-gpu-metadata/run_service.py --root /homes/ruoxi07/experiments/loopspec/reproduce-gpu-metadata-001 --system orig --repo /homes/ruoxi07/repo/sglang-gpu-metadata-orig --phase correctness --gpus 4,5 --port 31502 --attempt reproduce --math-profile invariant
/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/venv/bin/python /homes/ruoxi07/repo/sglang-gpu-metadata/research/loopspec/experiments/2026-12-01-gpu-metadata/run_service.py --root /homes/ruoxi07/experiments/loopspec/reproduce-gpu-metadata-001 --system fixed --repo /homes/ruoxi07/repo/sglang-gpu-metadata --phase correctness --gpus 4,5 --port 31503 --attempt reproduce --math-profile invariant
/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/venv/bin/python /homes/ruoxi07/repo/sglang-gpu-metadata-report/research/loopspec/experiments/2026-12-01-gpu-metadata/analyze_correctness.py --ar /homes/ruoxi07/experiments/loopspec/reproduce-gpu-metadata-001/correctness/ar-reproduce --orig /homes/ruoxi07/experiments/loopspec/reproduce-gpu-metadata-001/correctness/orig-reproduce --fixed /homes/ruoxi07/experiments/loopspec/reproduce-gpu-metadata-001/correctness/fixed-reproduce --output /homes/ruoxi07/experiments/loopspec/reproduce-gpu-metadata-001/correctness-gate.json
/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/venv/bin/python /homes/ruoxi07/repo/sglang-gpu-metadata/research/loopspec/experiments/2026-12-01-gpu-metadata/run_service.py --root /homes/ruoxi07/experiments/loopspec/reproduce-gpu-metadata-001 --system orig --repo /homes/ruoxi07/repo/sglang-gpu-metadata-orig --phase profile --gpus 4,5 --port 31504 --attempt reproduce --math-profile invariant
/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/venv/bin/python /homes/ruoxi07/repo/sglang-gpu-metadata/research/loopspec/experiments/2026-12-01-gpu-metadata/run_service.py --root /homes/ruoxi07/experiments/loopspec/reproduce-gpu-metadata-001 --system fixed --repo /homes/ruoxi07/repo/sglang-gpu-metadata --phase profile --gpus 4,5 --port 31505 --attempt reproduce --math-profile invariant
/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/venv/bin/python /homes/ruoxi07/repo/sglang-gpu-metadata-report/research/loopspec/experiments/2026-12-01-gpu-metadata/analyze_profile.py /homes/ruoxi07/experiments/loopspec/reproduce-gpu-metadata-001/profile --output /homes/ruoxi07/experiments/loopspec/reproduce-gpu-metadata-001/profile-summary.json
CUDA_VISIBLE_DEVICES=4 /homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/venv/bin/python /homes/ruoxi07/repo/sglang-gpu-metadata-report/research/loopspec/experiments/2026-12-01-gpu-metadata/check_metadata.py --cuda --output /homes/ruoxi07/experiments/loopspec/reproduce-gpu-metadata-001/cuda-oracle-graph.json
CUDA_VISIBLE_DEVICES=4 /homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/venv/bin/python /homes/ruoxi07/repo/sglang-gpu-metadata-report/research/loopspec/experiments/2026-12-01-gpu-metadata/check_metadata.py --cuda --eager --output /homes/ruoxi07/experiments/loopspec/reproduce-gpu-metadata-001/cuda-oracle-eager.json
```

### 从保存的原始数据重建交付物

后处理代码提交：`991d862bc26a1c370b6027383f30616f5fb815e1`；独立审计checkout：`/homes/ruoxi07/repo/sglang-gpu-metadata-report`；各脚本SHA256见`results.json`。服务checkout继续固定实测SHA，独立审计checkout通过Git获取这些工具，避免后续分支新增功能改变实测源码。以下命令重建本次已保存的证据，不启动GPU服务。重新测量时应使用新实验目录及新的GPU终检快照。

```sh
python3 -m venv /tmp/loopspec-report-audit
/tmp/loopspec-report-audit/bin/python -m pip install ijson==3.4.0 matplotlib==3.10.0
/tmp/loopspec-report-audit/bin/python /homes/ruoxi07/repo/sglang-gpu-metadata-report/research/loopspec/experiments/2026-12-01-gpu-metadata/collect_matrix.py --root /homes/ruoxi07/experiments/loopspec/2026-12-01-gpu-metadata --run ar=ar-r5-invariant --run fixed=fixed-r5-invariant --run dflash=dflash-r5-invariant --run loopcache=loopcache-r5-official --output /homes/ruoxi07/experiments/loopspec/2026-12-01-gpu-metadata/four-system-matrix.json
/tmp/loopspec-report-audit/bin/python /homes/ruoxi07/repo/sglang-gpu-metadata-report/research/loopspec/experiments/2026-12-01-gpu-metadata/audit_tokens.py --root /homes/ruoxi07/experiments/loopspec/2026-12-01-gpu-metadata --results /homes/ruoxi07/experiments/loopspec/2026-12-01-gpu-metadata/four-system-matrix.json --run ar=ar-r5-invariant --run fixed=fixed-r5-invariant --run dflash=dflash-r5-invariant --run loopcache=loopcache-r5-official --output /homes/ruoxi07/experiments/loopspec/2026-12-01-gpu-metadata/cross-system-tokens.json
/tmp/loopspec-report-audit/bin/python /homes/ruoxi07/repo/sglang-gpu-metadata-report/research/loopspec/experiments/2026-12-01-gpu-metadata/analyze_profiler_cpu.py /homes/ruoxi07/experiments/loopspec/2026-12-01-gpu-metadata/profile/orig-r3-invariant --output /homes/ruoxi07/experiments/loopspec/2026-12-01-gpu-metadata/orig-profiler-cpu.json
/tmp/loopspec-report-audit/bin/python /homes/ruoxi07/repo/sglang-gpu-metadata-report/research/loopspec/experiments/2026-12-01-gpu-metadata/analyze_profiler_cpu.py /homes/ruoxi07/experiments/loopspec/2026-12-01-gpu-metadata/profile/fixed-r5-invariant --output /homes/ruoxi07/experiments/loopspec/2026-12-01-gpu-metadata/fixed-profiler-cpu.json
/tmp/loopspec-report-audit/bin/python /homes/ruoxi07/repo/sglang-gpu-metadata-report/research/loopspec/experiments/2026-12-01-gpu-metadata/finalize_results.py --root /homes/ruoxi07/experiments/loopspec/2026-12-01-gpu-metadata --output /homes/ruoxi07/experiments/loopspec/2026-12-01-gpu-metadata/results.json
/tmp/loopspec-report-audit/bin/python /homes/ruoxi07/repo/sglang-gpu-metadata-report/research/loopspec/experiments/2026-12-01-gpu-metadata/plot_results.py /homes/ruoxi07/experiments/loopspec/2026-12-01-gpu-metadata/results.json --output /homes/ruoxi07/experiments/loopspec/2026-12-01-gpu-metadata/throughput.png
/tmp/loopspec-report-audit/bin/python /homes/ruoxi07/repo/sglang-gpu-metadata-report/research/loopspec/experiments/2026-12-01-gpu-metadata/render_report.py --results /homes/ruoxi07/experiments/loopspec/2026-12-01-gpu-metadata/results.json --correctness /homes/ruoxi07/experiments/loopspec/2026-12-01-gpu-metadata/invariant-correctness-r5.json --original-profile /homes/ruoxi07/experiments/loopspec/2026-12-01-gpu-metadata/orig-profile-r3.json --fixed-profile /homes/ruoxi07/experiments/loopspec/2026-12-01-gpu-metadata/fixed-profile-r5.json --token-audit /homes/ruoxi07/experiments/loopspec/2026-12-01-gpu-metadata/cross-system-tokens.json --output /homes/ruoxi07/experiments/loopspec/2026-12-01-gpu-metadata/report.md
```

## 清理证据

全部测量结束后的最终独立检查：

```json
{
  "host": "a12.mit.edu",
  "checked_at_utc": "2026-12-01T11:04:04.252959+00:00",
  "matrix_gpu_indices": [
    4,
    5
  ],
  "gpus": [
    {
      "index": 4,
      "uuid": "GPU-25a02b46-4353-43fa-acf3-62bedbd98cb6",
      "name": "NVIDIA A100-SXM4-80GB",
      "memory_mib": 0
    },
    {
      "index": 5,
      "uuid": "GPU-77884f42-7b1e-cd9f-5040-d63776da5190",
      "name": "NVIDIA A100-SXM4-80GB",
      "memory_mib": 0
    }
  ],
  "gpu_processes": "",
  "passed": true
}
```

AR 服务退出后的GPU快照：

```text
index, uuid, memory.used [MiB]
4, GPU-25a02b46-4353-43fa-acf3-62bedbd98cb6, 0 MiB
5, GPU-77884f42-7b1e-cd9f-5040-d63776da5190, 0 MiB

```

LoopSpec_fixed 服务退出后的GPU快照：

```text
index, uuid, memory.used [MiB]
4, GPU-25a02b46-4353-43fa-acf3-62bedbd98cb6, 0 MiB
5, GPU-77884f42-7b1e-cd9f-5040-d63776da5190, 0 MiB

```

DFlash 服务退出后的GPU快照：

```text
index, uuid, memory.used [MiB]
4, GPU-25a02b46-4353-43fa-acf3-62bedbd98cb6, 0 MiB
5, GPU-77884f42-7b1e-cd9f-5040-d63776da5190, 0 MiB

```

LoopCache 官方 服务退出后的GPU快照：

```text
index, uuid, memory.used [MiB]
4, GPU-25a02b46-4353-43fa-acf3-62bedbd98cb6, 0 MiB
5, GPU-77884f42-7b1e-cd9f-5040-d63776da5190, 0 MiB

```
