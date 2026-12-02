# 原生 BF16 SGLang LCS / LCSH：三模型验证与全量对比

状态：计划队列已完成并核对。

本轮共185个测点：137成功、27配置KV容量限制、21真实CUDAOOM。原矩阵的92个SGLang方法点全部成功；12组质量测试共228请求，严格一致166，其余按授权边界/分支停止判据保留。最终允许GPU0/1/2/3/6均0MiB，详见audit.json与completion-state.json。

原矩阵代表点（2K，整批decode中位数tok/s，均0.90预算）：

| 模型 | B | AR | LCS | LCSH DFlash | LCSH DSpark |
|---|---:|---:|---:|---:|---:|
| ouro | 16 | 269.6 | 604.5 | 555.0 | 560.2 |
| raven | 32 | 663.3 | 992.0 | 900.3 | 919.1 |
| huginn | 8 | 72.2 | 130.5 | 123.8 | 123.3 |

这些是整批服务吞吐，不替代live-B指标。Ouro LCS的2K B16 live-B为671.0，整批为604.5；原型固定B的650标尺若用于整批服务口径则仍未达标。Hybrid收益随模型、上下文与B变化，不能称全面胜过LCS。

运行时代码4d4005e15；最终矩阵驱动8874324d4，均在loopspec-test。A12、单张A100-SXM4-80GB、TP1、原生cuBLAS BF16，无invariant。E9/E17/E28 invariant吞吐撤回，不参与比较。

## 测量口径

- 每个方法/点独立服务进程：LCS只有目标权重，LCSH只有目标与单个draft。每次GPU启动检查0MiB；始终排除4/5/7。launch.json保存命令、提交、设备、权重与环境。
- 原实验输入token IDs原样复用，大B重复四条前缀，不再套chat template。生成128token，32token预热、两次测量，表中中位数，原始重复值全部保留。质量集另用checkpoint模板和真实EOS。
- **整批decode**从全部首token到达至最后请求结束；**live-B**从全部首token到达至第一个请求结束；**E2E**包含prefill和准入。Standalone保持B个序列存活、总生成量达到B×128结束，不能把live-B当作完全等价计时。
- SGLang gamma=(输出token−B)/verify cycles；接受率=accepted drafts/nominal proposal slots，含padding空槽。Standalone沿用原JSON实际提议分母。两者百分比不能直接比较。SGLang AR接受率记不适用。
- configured_kv_capacity_limit是完整深度KV池配置上限；cuda_oom才是CUDA分配失败；kv_pool_exhaustion是运行时KV分配耗尽。主矩阵mem-fraction-static=0.90；Raven另测0.80为图捕获留空间，分别标注。容量包含当前图桶，非数学显存极限。
- Raven/Huginn性能保持默认stream初态；配对质量显式用position初态。Standalone预先固定循环初态。因此跨实现接受长度差异包含初始化、数值、停止口径影响。
- Huginn4K+128显式扩展context/max_position_embeddings至8192；原checkpoint前4096位置频率不改，额外位置同RoPE base外推。不是原4096-only配置。

## 工程实现与KV策略

| 部分 | 当前实现 | 主文件（python/sglang/srt/下） |
|---|---|---|
| 原生AR | 默认全深度图；显式SGLANG_RECURRENT_AR_CDB=1才走AR CDB；融合RMSNorm/SiluAndMul/RoPE，Huginn融合复数RoPE；stream默认、split-K自适应 | models/raven.py、configs/raven.py、model_executor/recurrent_runner.py、layers/attention/triton_backend.py |
| 公共CDB | 有效长度目标映射、图内prepare、减少staging；无待插队prefill且同phase0时完整循环图 | mem_cache/timeline_pool.py、model_executor/recurrent_runner.py、managers/scheduler_components/recurrent.py |
| Ouro LCS | R4、decoupled_layers=2，浅层KV0，其余MQ5单扫描BM16；bank直接寻址，只发布已接受KV | speculative/lcs_info.py、layers/attention/lcs_v2.py、kernels/ops/attention/lcs_v2.py |
| Raven/Huginn LCS | R32、8stage×4loop、dec0；draft读取当前phase深层KV；MQ9支持GQA64/MHA96，后续phase精简prelude/coda/head | speculative/lcs_info.py、speculative/lcs_utils.py、kernels/ops/attention/recurrent_tail.py |
| LCSH | Q_VER8、LCS头段复用、条件补尾/full-head skip、请求所有权hidden taps与accepted context KV；复用DFlash和Markov组件 | speculative/lcs_worker.py、speculative/lcs_info.py、speculative/lcs_utils.py |
| 保留修复 | E10图安全inverse-CDF初态；E12完整Huginn架构；E19 compact coda；E25 64位私有KV偏移 | 模型、配置与KV内核 |

Hybrid生产逻辑全部收敛在lcs三文件，没有新文件家族。LCS/LCSH大小写不敏感，LCS_V2兼容别名保留。AR-equivalent attention及invariant linear仅debug可选、默认关闭。完整文件清单见changed-files.txt。

## Draft来源

| 模型 | lcsh(dflash) | lcsh(dspark) |
|---|---|---|
| Ouro | Base_10k：/homes/ruoxi07/experiments/loopspec/tp2-20261106/models/Ouro-2.6B-Thinking-DFlash | /homes/ruoxi07/experiments/ouro-hybrid-dflash-20261202/checkpoints/B3b_DSparkMarkov/checkpoint.pt |
| Raven | three-models-6methods-20261202/checkpoints/dflash_raven/checkpoint.pt，Markov关 | 同一checkpoint，Markov开 |
| Huginn | three-models-6methods-20261202/checkpoints/dflash_huginn/checkpoint.pt，Markov关 | 同一checkpoint，Markov开 |

R32是同一联合训练backbone的Markov消融，不是分别训练的两份对照。本轮没有重训。Ouro标准对照采用最新要求的Base_10k，历史B2+B3b结果保留在原实验JSON。

## 核与KV所有权验证

E39 direct-bank LCS与R32流水线所有权测试均exit0；E41 Hybrid MQ的GQA32/8 D64、MHA16 D128在eager/graph共4case通过，对FP32 SDPA最大绝对误差约0.006952。数据见evidence/native-hybrid/kernel-ownership.json。此前E35覆盖int64偏移超过2^31、32深度映射、拒绝分支不污染前缀。内核近似误差与服务生成质量分别验证。

## 质量与动态CDB

共12组、228请求，166请求严格一致；62请求出现首分歧，均按下述1-ULP/合法分支停止判据单独记录。参考输出合计17553token，62/17553仅是首分歧计数的归一化值，不是完整token错误率。

短质量集=单1+静态8+动态8+复用4，共21请求；Huginn4K=1+4+4+4=13。近边界门要求首个分歧在相同prefix下目标logit差≤1BF16 ULP且停止原因相同。分支停止证据另行允许候选在自己的完整target分支上合法EOS结束或精确达到预算。后续不同prefix的全部token没有逐个与AR裁决；不能称逐token完全一致或采样分布已验证。

| 模型/测试 | 方法 | 严格一致请求 | 近边界+同停止 | 分支停止证据 | mixed-phase dispatch数 | phase GPU ms中位/P95 |
|---|---|---:|---|---|---:|---:|
| Ouro | LCS | 13/21 | 通过 | 通过 | 178 | 8.17/10.49 |
| Raven | LCS | 16/21 | 通过 | 通过 | 180 | 7.01/9.57 |
| Huginn | LCS | 18/21 | 通过 | 通过 | 277 | 16.56/19.40 |
| Ouro | LCSH(DFlash) | 14/21 | 通过 | 通过 | 150 | 9.51/12.81 |
| Ouro | LCSH(DSpark) | 14/21 | 通过 | 通过 | 142 | 9.30/13.16 |
| Raven | LCSH(DSpark) | 15/21 | 通过 | 通过 | 191 | 8.19/10.94 |
| Huginn | LCSH(DSpark) | 16/21 | 未通过 | 通过 | 268 | 17.13/21.29 |
| Raven | LCSH(DFlash) | 16/21 | 通过 | 通过 | 191 | 8.06/10.74 |
| Huginn | LCSH(DFlash) | 18/21 | 未通过 | 通过 | 277 | 16.97/21.14 |
| Huginn4K | LCSH(DSpark) | 8/13 | 通过 | 通过 | 291 | 16.35/21.40 |
| Huginn4K | LCS | 10/13 | 通过 | 通过 | 64 | 15.05/20.45 |
| Huginn4K | LCSH(DFlash) | 8/13 | 通过 | 通过 | 72 | 15.09/21.13 |

Huginn短Hybrid同停止门失败保留：例如1-ULP首分歧后候选在合法EOS65505结束，AR达到128token预算；EOS由完整target验证。分支门通过不改写严格parity失败。

GPU事件来自独立带追踪CDB运行，包括replay及phase准备/发布，不是无追踪吞吐，也不是纯cudaGraphLaunch内核时间。配置内greedy phase/batch图在启动时捕获；未配置桶和sampling仍可能按需捕获。逐阶段CPU/GPU分布见quality-complete.json。

## 原表回填

S=standalone，G=SGLang。G吞吐为“整批/live-B”；S沿用原JSON。保留S原型LCS/Hybrid并旁列G新值，不跨引擎计算无条件加速比。原Gate是模型级独立短测试，不代表每个性能点都跑过parity。G性能点也未逐点进行输出裁决，采用上方独立服务质量集。


### ouro

| L | B | 方法/引擎 | tok/s（G整批/live-B） | tau/gamma | 接受率% | 状态 |
|---:|---:|---|---:|---:|---:|---|
| 2048 | 1 | S AR | 38.8 | 1.000 | 100.00 | 原始记录 |
| 2048 | 1 | S LoopSpec | 109.0 | 3.737 | 98.44 | 原始记录 |
| 2048 | 1 | S LoopCache | 44.4 | 2.396 | 37.95 | 原始记录 |
| 2048 | 1 | S Floodgate | 110.8 | 3.421 | 70.77 | 原始记录 |
| 2048 | 1 | S LCS_v2 | 142.7 | 3.611 | 97.92 | 原始记录 |
| 2048 | 1 | S Hybrid_LCS_DFlash_K8 | 203.5 | 5.542 | 85.83 | 原始记录 |
| 2048 | 1 | G AR | 36.8/36.8 | 1.000 | — | ok |
| 2048 | 1 | G LCS | 128.3/128.3 | 3.432 | 81.08 | ok |
| 2048 | 1 | G LCSH(DFlash) | 176.6/176.6 | 5.080 | 58.29 | ok |
| 2048 | 1 | G LCSH(DSpark) | 182.2/182.2 | 5.292 | 61.31 | ok |
| 2048 | 4 | S AR | 121.3 | 1.000 | 100.00 | 原始记录 |
| 2048 | 4 | S LoopSpec | 195.3 | 3.507 | 96.09 | 原始记录 |
| 2048 | 4 | S LoopCache | 134.9 | 2.082 | 35.33 | 原始记录 |
| 2048 | 4 | S Floodgate | 343.8 | 3.480 | 71.54 | 原始记录 |
| 2048 | 4 | S LCS_v2 | 390.0 | 3.159 | 91.95 | 原始记录 |
| 2048 | 4 | S Hybrid_LCS_DFlash_K8 | 467.6 | 4.200 | 77.73 | 原始记录 |
| 2048 | 4 | G AR | 118.6/123.1 | 1.000 | — | ok |
| 2048 | 4 | G LCS | 289.8/334.8 | 3.024 | 67.46 | ok |
| 2048 | 4 | G LCSH(DFlash) | 287.8/362.2 | 3.735 | 39.08 | ok |
| 2048 | 4 | G LCSH(DSpark) | 286.7/370.8 | 3.848 | 40.69 | ok |
| 2048 | 8 | S AR | 175.7 | 1.000 | 100.00 | 原始记录 |
| 2048 | 8 | S LoopSpec | 306.3 | 3.397 | 94.74 | 原始记录 |
| 2048 | 8 | S LoopCache | 237.5 | 2.228 | 35.90 | 原始记录 |
| 2048 | 8 | S Floodgate | 517.0 | 3.507 | 71.90 | 原始记录 |
| 2048 | 8 | S LCS_v2 | 617.6 | 3.237 | 92.75 | 原始记录 |
| 2048 | 8 | S Hybrid_LCS_DFlash_K8 | 679.2 | 4.169 | 77.36 | 原始记录 |
| 2048 | 8 | G AR | 188.8/194.5 | 1.000 | — | ok |
| 2048 | 8 | G LCS | 456.2/516.6 | 3.079 | 69.29 | ok |
| 2048 | 8 | G LCSH(DFlash) | 436.3/511.1 | 3.777 | 39.67 | ok |
| 2048 | 8 | G LCSH(DSpark) | 430.8/521.4 | 3.848 | 40.69 | ok |
| 2048 | 16 | S AR | 226.2 | 1.000 | 100.00 | 原始记录 |
| 2048 | 16 | S LoopSpec | 327.8 | 3.375 | 94.54 | 原始记录 |
| 2048 | 16 | S LoopCache | 349.3 | 2.153 | 35.57 | 原始记录 |
| 2048 | 16 | S Floodgate | 681.5 | 3.534 | 71.98 | 原始记录 |
| 2048 | 16 | S LCS_v2 | 801.1 | 3.165 | 92.21 | 原始记录 |
| 2048 | 16 | S Hybrid_LCS_DFlash_K8 | 866.8 | 4.169 | 77.36 | 原始记录 |
| 2048 | 16 | G AR | 269.6/275.0 | 1.000 | — | ok |
| 2048 | 16 | G LCS | 604.5/671.0 | 3.074 | 69.14 | ok |
| 2048 | 16 | G LCSH(DFlash) | 555.0/607.6 | 3.756 | 39.37 | ok |
| 2048 | 16 | G LCSH(DSpark) | 560.2/646.0 | 3.812 | 40.18 | ok |
| 4096 | 1 | S AR | 32.1 | 1.000 | 100.00 | 原始记录 |
| 4096 | 1 | S LoopSpec | 84.1 | 3.908 | 100.00 | 原始记录 |
| 4096 | 1 | S LoopCache | 45.0 | 2.442 | 42.13 | 原始记录 |
| 4096 | 1 | S Floodgate | 132.8 | 4.571 | 78.74 | 原始记录 |
| 4096 | 1 | S LCS_v2 | 138.3 | 3.909 | 100.00 | 原始记录 |
| 4096 | 1 | S Hybrid_LCS_DFlash_K8 | 227.8 | 6.895 | 91.80 | 原始记录 |
| 4096 | 1 | G AR | 32.4/32.4 | 1.000 | — | ok |
| 4096 | 1 | G LCS | 132.4/132.4 | 3.848 | 94.95 | ok |
| 4096 | 1 | G LCSH(DFlash) | 177.5/177.5 | 5.522 | 64.60 | ok |
| 4096 | 1 | G LCSH(DSpark) | 212.8/212.8 | 6.684 | 81.20 | ok |
| 4096 | 4 | S AR | 88.9 | 1.000 | 100.00 | 原始记录 |
| 4096 | 4 | S LoopSpec | 126.6 | 3.779 | 98.83 | 原始记录 |
| 4096 | 4 | S LoopCache | 133.1 | 2.352 | 39.68 | 原始记录 |
| 4096 | 4 | S Floodgate | 326.2 | 4.102 | 75.91 | 原始记录 |
| 4096 | 4 | S LCS_v2 | 369.6 | 3.772 | 98.69 | 原始记录 |
| 4096 | 4 | S Hybrid_LCS_DFlash_K8 | 482.8 | 5.344 | 84.58 | 原始记录 |
| 4096 | 4 | G AR | 96.4/99.5 | 1.000 | — | ok |
| 4096 | 4 | G LCS | 316.7/324.0 | 3.708 | 90.27 | ok |
| 4096 | 4 | G LCSH(DFlash) | 311.5/362.1 | 4.456 | 49.37 | ok |
| 4096 | 4 | G LCSH(DSpark) | 356.9/387.2 | 5.131 | 59.02 | ok |
| 4096 | 8 | S AR | 115.2 | 1.000 | 100.00 | 原始记录 |
| 4096 | 8 | S LoopSpec | 197.5 | 3.759 | 98.64 | 原始记录 |
| 4096 | 8 | S LoopCache | 212.6 | 2.352 | 39.68 | 原始记录 |
| 4096 | 8 | S Floodgate | 442.3 | 4.102 | 75.91 | 原始记录 |
| 4096 | 8 | S LCS_v2 | 512.5 | 3.772 | 98.69 | 原始记录 |
| 4096 | 8 | S Hybrid_LCS_DFlash_K8 | 648.3 | 5.344 | 84.58 | 原始记录 |
| 4096 | 8 | G AR | 138.4/141.4 | 1.000 | — | ok |
| 4096 | 8 | G LCS | 451.2/455.9 | 3.763 | 92.10 | ok |
| 4096 | 8 | G LCSH(DFlash) | 426.9/498.5 | 4.456 | 49.37 | ok |
| 4096 | 8 | G LCSH(DSpark) | 445.2/524.6 | 4.885 | 55.49 | ok |

模型级Gate摘要（不外推为每个性能点均通过）：

| 方法 | 原记录 |
|---|---|
| AR | 基线，不适用 |
| LoopSpec | {"agree_p0": "64/64"} |
| LoopCache | 原JSON未提供Gate结果 |
| Floodgate | {"agree_p0": "63/64", "agree_p1": "64/64", "diffs_p0": [[26, 4, 3]]} |
| LCS_v2 | {"agree_p0": "64/64"} |
| Hybrid（chosen DSpark） | {"agree_p0": "64/64", "agree_p1": "64/64"} |

原模型级Gate（未改写）：

```json
{
  "LoopSpec": {
    "agree_p0": "64/64",
    "tok_s": 106.9,
    "gamma": 3.657,
    "accept_rate": 0.9844
  },
  "Floodgate": {
    "agree_p0": "63/64",
    "agree_p1": "64/64",
    "diffs_p0": [
      [
        26,
        4,
        3
      ]
    ],
    "tok_s": 111.22,
    "gamma": 3.474,
    "accept_rate": 0.7121
  },
  "LCS_v2": {
    "agree_p0": "64/64",
    "tok_s": 133.34,
    "gamma": 3.474,
    "accept_rate": 0.9792
  },
  "Hybrid_Ouro_B2B3b": {
    "agree_p0": "64/64",
    "agree_p1": "64/64",
    "tok_s_2k": 188.63,
    "gamma_2k": 5.231,
    "acc_2k": 0.8333,
    "tok_s_4k": 198.28,
    "gamma_4k": 6.0,
    "acc_4k": 0.8594
  },
  "Hybrid_B3b_DSparkMarkov": {
    "agree_p0": "64/64",
    "agree_p1": "64/64",
    "tok_s_2k": 176.84,
    "gamma_2k": 4.857,
    "acc_2k": 0.8182,
    "tok_s_4k": 224.56,
    "gamma_4k": 6.8,
    "acc_4k": 0.9206
  },
  "chosen_dflash_ckpt": "B3b_DSparkMarkov"
}
```


### raven

| L | B | 方法/引擎 | tok/s（G整批/live-B） | tau/gamma | 接受率% | 状态 |
|---:|---:|---|---:|---:|---:|---|
| 2048 | 1 | S AR | 23.1 | 1.000 | 100.00 | 原始记录 |
| 2048 | 1 | S LoopSpec | 97.8 | 21.617 | 100.00 | 原始记录 |
| 2048 | 1 | S LoopCache | 44.1 | 3.848 | 49.21 | 原始记录 |
| 2048 | 1 | S Floodgate | 73.7 | 3.853 | 74.05 | 原始记录 |
| 2048 | 1 | S LCS_v2 | 111.2 | 7.278 | 99.12 | 原始记录 |
| 2048 | 1 | S Hybrid_LCS_DFlash_K8 | 116.2 | 7.529 | 98.23 | 原始记录 |
| 2048 | 1 | G AR | 33.2/33.2 | 1.000 | — | ok |
| 2048 | 1 | G LCS | 154.2/154.2 | 6.684 | 81.20 | ok |
| 2048 | 1 | G LCSH(DFlash) | 150.0/150.0 | 6.684 | 81.20 | ok |
| 2048 | 1 | G LCSH(DSpark) | 149.8/149.8 | 6.684 | 81.20 | ok |
| 2048 | 4 | S AR | 77.5 | 1.000 | 100.00 | 原始记录 |
| 2048 | 4 | S LoopSpec | 147.9 | 15.875 | 99.80 | 原始记录 |
| 2048 | 4 | S LoopCache | 159.3 | 3.735 | 49.02 | 原始记录 |
| 2048 | 4 | S Floodgate | 224.7 | 3.473 | 71.21 | 原始记录 |
| 2048 | 4 | S LCS_v2 | 378.6 | 7.066 | 98.50 | 原始记录 |
| 2048 | 4 | S Hybrid_LCS_DFlash_K8 | 359.2 | 6.987 | 93.81 | 原始记录 |
| 2048 | 4 | G AR | 123.1/128.7 | 1.000 | — | ok |
| 2048 | 4 | G LCS | 363.2/412.3 | 5.908 | 70.11 | ok |
| 2048 | 4 | G LCSH(DFlash) | 350.4/387.7 | 5.907 | 70.10 | ok |
| 2048 | 4 | G LCSH(DSpark) | 350.3/390.6 | 6.012 | 71.60 | ok |
| 2048 | 8 | S AR | 119.2 | 1.000 | 100.00 | 原始记录 |
| 2048 | 8 | S LoopSpec | 165.2 | 14.310 | 100.00 | 原始记录 |
| 2048 | 8 | S LoopCache | 280.2 | 3.735 | 48.70 | 原始记录 |
| 2048 | 8 | S Floodgate | 364.3 | 3.474 | 71.21 | 原始记录 |
| 2048 | 8 | S LCS_v2 | 586.0 | 6.921 | 98.68 | 原始记录 |
| 2048 | 8 | S Hybrid_LCS_DFlash_K8 | 574.5 | 7.066 | 94.86 | 原始记录 |
| 2048 | 8 | G AR | 225.6/235.4 | 1.000 | — | ok |
| 2048 | 8 | G LCS | 565.5/635.0 | 5.959 | 70.85 | ok |
| 2048 | 8 | G LCSH(DFlash) | 521.1/572.1 | 5.890 | 69.86 | ok |
| 2048 | 8 | G LCSH(DSpark) | 524.3/577.5 | 5.959 | 70.85 | ok |
| 2048 | 16 | S AR | 217.5 | 1.000 | 100.00 | 原始记录 |
| 2048 | 16 | S LoopSpec | 177.0 | 13.592 | 99.80 | 原始记录 |
| 2048 | 16 | S LoopCache | 427.3 | 3.735 | 48.89 | 原始记录 |
| 2048 | 16 | S Floodgate | 608.7 | 3.486 | 71.32 | 原始记录 |
| 2048 | 16 | S LCS_v2 | 973.6 | 7.375 | 99.14 | 原始记录 |
| 2048 | 16 | S Hybrid_LCS_DFlash_K8 | 890.0 | 7.079 | 93.90 | 原始记录 |
| 2048 | 16 | G AR | 396.9/412.9 | 1.000 | — | ok |
| 2048 | 16 | G LCS | 734.4/798.7 | 5.899 | 69.98 | ok |
| 2048 | 16 | G LCSH(DFlash) | 676.8/720.5 | 5.898 | 69.98 | ok |
| 2048 | 16 | G LCSH(DSpark) | 683.9/734.4 | 5.977 | 71.09 | ok |
| 2048 | 32 | S AR | 296.7 | 1.000 | 100.00 | 原始记录 |
| 2048 | 32 | S LoopSpec | 190.4 | 15.752 | 99.80 | 原始记录 |
| 2048 | 32 | S LoopCache | 622.0 | 3.848 | 49.21 | 原始记录 |
| 2048 | 32 | S Floodgate | 730.8 | 3.474 | 71.21 | 原始记录 |
| 2048 | 32 | S LCS_v2 | 1308.7 | 7.250 | 98.90 | 原始记录 |
| 2048 | 32 | S Hybrid_LCS_DFlash_K8 | 1222.8 | 7.250 | 95.14 | 原始记录 |
| 2048 | 32 | G AR | 663.3/684.8 | 1.000 | — | ok |
| 2048 | 32 | G LCS | 992.0/1092.1 | 5.903 | 70.04 | ok |
| 2048 | 32 | G LCSH(DFlash) | 900.3/953.5 | 5.882 | 69.74 | ok |
| 2048 | 32 | G LCSH(DSpark) | 919.1/992.1 | 5.973 | 71.04 | ok |
| 4096 | 1 | S AR | 20.9 | 1.000 | 100.00 | 原始记录 |
| 4096 | 1 | S LoopSpec | 52.5 | 13.966 | 100.00 | 原始记录 |
| 4096 | 1 | S LoopCache | 44.4 | 3.848 | 49.21 | 原始记录 |
| 4096 | 1 | S Floodgate | 57.9 | 3.308 | 69.77 | 原始记录 |
| 4096 | 1 | S LCS_v2 | 104.0 | 7.278 | 98.26 | 原始记录 |
| 4096 | 1 | S Hybrid_LCS_DFlash_K8 | 95.5 | 6.842 | 87.40 | 原始记录 |
| 4096 | 1 | G AR | 30.7/30.7 | 1.000 | — | ok |
| 4096 | 1 | G LCS | 112.6/112.6 | 5.186 | 59.80 | ok |
| 4096 | 1 | G LCSH(DFlash) | 108.1/108.1 | 5.186 | 59.80 | ok |
| 4096 | 1 | G LCSH(DSpark) | 107.7/107.7 | 5.186 | 59.80 | ok |
| 4096 | 4 | S AR | 62.7 | 1.000 | 100.00 | 原始记录 |
| 4096 | 4 | S LoopSpec | 65.6 | 8.311 | 98.82 | 原始记录 |
| 4096 | 4 | S LoopCache | 145.0 | 3.528 | 47.44 | 原始记录 |
| 4096 | 4 | S Floodgate | 169.8 | 3.064 | 67.36 | 原始记录 |
| 4096 | 4 | S LCS_v2 | 291.8 | 6.321 | 96.75 | 原始记录 |
| 4096 | 4 | S Hybrid_LCS_DFlash_K8 | 278.7 | 6.298 | 87.43 | 原始记录 |
| 4096 | 4 | G AR | 112.0/116.8 | 1.000 | — | ok |
| 4096 | 4 | G LCS | 280.0/288.1 | 4.862 | 55.17 | ok |
| 4096 | 4 | G LCSH(DFlash) | 272.1/270.1 | 4.933 | 56.18 | ok |
| 4096 | 4 | G LCSH(DSpark) | 247.3/258.7 | 4.704 | 52.91 | ok |
| 4096 | 8 | S AR | 86.2 | 1.000 | 100.00 | 原始记录 |
| 4096 | 8 | S LoopSpec | 75.6 | 8.328 | 99.02 | 原始记录 |
| 4096 | 8 | S LoopCache | 254.8 | 3.629 | 47.63 | 原始记录 |
| 4096 | 8 | S Floodgate | 248.3 | 3.035 | 67.05 | 原始记录 |
| 4096 | 8 | S LCS_v2 | 423.2 | 6.286 | 96.94 | 原始记录 |
| 4096 | 8 | S Hybrid_LCS_DFlash_K8 | 405.2 | 6.286 | 87.57 | 原始记录 |
| 4096 | 8 | G AR | 201.0/208.8 | 1.000 | — | ok |
| 4096 | 8 | G LCS | 409.1/423.9 | 4.804 | 54.34 | ok |
| 4096 | 8 | G LCSH(DFlash) | 372.9/382.9 | 4.850 | 55.00 | ok |
| 4096 | 8 | G LCSH(DSpark) | 372.5/383.7 | 4.897 | 55.67 | ok |
| 4096 | 16 | S AR | 154.9 | 1.000 | 100.00 | 原始记录 |
| 4096 | 16 | S LoopSpec | 75.7 | 7.771 | 98.62 | 原始记录 |
| 4096 | 16 | S LoopCache | 364.9 | 3.528 | 47.19 | 原始记录 |
| 4096 | 16 | S Floodgate | 400.5 | 2.920 | 65.76 | 原始记录 |
| 4096 | 16 | S LCS_v2 | 676.3 | 6.310 | 96.75 | 原始记录 |
| 4096 | 16 | S Hybrid_LCS_DFlash_K8 | 640.0 | 6.274 | 87.55 | 原始记录 |
| 4096 | 16 | G AR | 330.4/341.2 | 1.000 | — | ok |
| 4096 | 16 | G LCS | 517.3/539.4 | 4.953 | 56.48 | ok |
| 4096 | 16 | G LCSH(DFlash) | 470.8/478.0 | 4.958 | 56.54 | ok |
| 4096 | 16 | G LCSH(DSpark) | 466.9/476.9 | 4.963 | 56.61 | ok |

模型级Gate摘要（不外推为每个性能点均通过）：

| 方法 | 原记录 |
|---|---|
| AR | 基线，不适用 |
| LoopSpec | 原JSON未提供Gate结果 |
| LoopCache | 原JSON未提供Gate结果 |
| Floodgate | {"agree": "64/64"} |
| LCS_v2 | {"agree": "64/64"} |
| Hybrid d4 | 2K 64/64；4K 未记录 |

原模型级Gate（未改写）：

```json
{
  "Floodgate": {
    "agree": "64/64",
    "tok_s": 60.49,
    "gamma": 3.19,
    "accept_rate": 0.6866
  },
  "LCS_v2": {
    "agree": "64/64",
    "tok_s": 102.12,
    "gamma": 6.7,
    "accept_rate": 0.9828
  },
  "Hybrid_d4_L2k": {
    "agree": "64/64",
    "tok_s": 108.58,
    "gamma": 7.111,
    "accept_rate": 0.9649,
    "head": 1.0,
    "tail": 0.3333,
    "skip": 0.6667
  },
  "Hybrid_d4_L4k": {
    "tok_s": 93.88,
    "gamma": 6.7,
    "accept_rate": 0.8906,
    "head": 1.0,
    "tail": 0.125,
    "skip": 0.2
  },
  "Hybrid_d8_L2k": {
    "agree": "64/64",
    "tok_s": 54.62,
    "gamma": 3.143,
    "accept_rate": 0.6818,
    "head": 1.0,
    "tail": 0.1923,
    "skip": 0.0
  },
  "Hybrid_d8_L4k": {
    "tok_s": 47.9,
    "gamma": 3.0,
    "accept_rate": 0.6667,
    "head": 1.0,
    "tail": 0.0833,
    "skip": 0.0
  },
  "chosen_d_depth": 4
}
```


### huginn

| L | B | 方法/引擎 | tok/s（G整批/live-B） | tau/gamma | 接受率% | 状态 |
|---:|---:|---|---:|---:|---:|---|
| 2048 | 1 | S AR | 11.0 | 1.000 | 100.00 | 原始记录 |
| 2048 | 1 | S LoopSpec | 24.8 | 6.471 | 100.00 | 原始记录 |
| 2048 | 1 | S LoopCache | 41.6 | 7.056 | 47.39 | 原始记录 |
| 2048 | 1 | S Floodgate | 35.0 | 3.879 | 74.80 | 原始记录 |
| 2048 | 1 | S LCS_v2 | 56.9 | 6.842 | 98.23 | 原始记录 |
| 2048 | 1 | S Hybrid_LCS_DFlash_K8 | 54.1 | 6.600 | 88.89 | 原始记录 |
| 2048 | 1 | G AR | 12.6/12.6 | 1.000 | — | ok |
| 2048 | 1 | G LCS | 37.0/37.0 | 3.735 | 39.08 | ok |
| 2048 | 1 | G LCSH(DFlash) | 37.5/37.5 | 3.852 | 40.74 | ok |
| 2048 | 1 | G LCSH(DSpark) | 35.8/35.8 | 3.682 | 38.31 | ok |
| 2048 | 2 | S AR | 19.8 | 1.000 | 100.00 | 原始记录 |
| 2048 | 2 | S LoopSpec | 35.9 | 5.789 | 99.21 | 原始记录 |
| 2048 | 2 | S LoopCache | 45.4 | 4.233 | 36.56 | 原始记录 |
| 2048 | 2 | S Floodgate | 59.6 | 3.686 | 73.44 | 原始记录 |
| 2048 | 2 | S LCS_v2 | 83.8 | 5.761 | 96.48 | 原始记录 |
| 2048 | 2 | S Hybrid_LCS_DFlash_K8 | 79.9 | 5.652 | 88.80 | 原始记录 |
| 2048 | 2 | G AR | 23.5/24.0 | 1.000 | — | ok |
| 2048 | 2 | G LCS | 51.6/57.4 | 3.299 | 32.84 | ok |
| 2048 | 2 | G LCSH(DFlash) | 46.9/59.2 | 3.343 | 33.47 | ok |
| 2048 | 2 | G LCSH(DSpark) | 48.0/57.7 | 3.364 | 33.78 | ok |
| 2048 | 4 | S AR | 33.7 | 1.000 | 100.00 | 原始记录 |
| 2048 | 4 | S LoopSpec | 51.8 | 5.567 | 100.00 | 原始记录 |
| 2048 | 4 | S LoopCache | 77.7 | 4.233 | 37.98 | 原始记录 |
| 2048 | 4 | S Floodgate | 95.0 | 3.447 | 71.26 | 原始记录 |
| 2048 | 4 | S LCS_v2 | 126.1 | 5.048 | 93.35 | 原始记录 |
| 2048 | 4 | S Hybrid_LCS_DFlash_K8 | 126.4 | 5.190 | 83.97 | 原始记录 |
| 2048 | 4 | G AR | 41.5/42.5 | 1.000 | — | ok |
| 2048 | 4 | G LCS | 85.4/95.0 | 3.169 | 30.98 | ok |
| 2048 | 4 | G LCSH(DFlash) | 84.7/95.0 | 3.331 | 33.30 | ok |
| 2048 | 4 | G LCSH(DSpark) | 81.8/89.4 | 3.156 | 30.80 | ok |
| 2048 | 8 | S AR | 61.5 | 1.000 | 100.00 | 原始记录 |
| 2048 | 8 | S LoopSpec | 68.1 | 5.590 | 100.00 | 原始记录 |
| 2048 | 8 | S LoopCache | 114.2 | 4.379 | 38.18 | 原始记录 |
| 2048 | 8 | S Floodgate | — | — | — | oom:true |
| 2048 | 8 | S LCS_v2 | — | — | — | oom:true |
| 2048 | 8 | S Hybrid_LCS_DFlash_K8 | — | — | — | oom:true |
| 2048 | 8 | G AR | 72.2/73.8 | 1.000 | — | ok |
| 2048 | 8 | G LCS | 130.5/149.1 | 3.223 | 31.75 | ok |
| 2048 | 8 | G LCSH(DFlash) | 123.8/139.9 | 3.220 | 31.72 | ok |
| 2048 | 8 | G LCSH(DSpark) | 123.3/138.9 | 3.217 | 31.68 | ok |
| 4096 | 1 | S AR | 10.2 | 1.000 | 100.00 | 原始记录 |
| 4096 | 1 | S LoopSpec | 14.8 | 4.225 | 97.64 | 原始记录 |
| 4096 | 1 | S LoopCache | 16.1 | 2.822 | 19.76 | 原始记录 |
| 4096 | 1 | S Floodgate | 21.9 | 2.529 | 60.47 | 原始记录 |
| 4096 | 1 | S LCS_v2 | 26.4 | 3.300 | 85.19 | 原始记录 |
| 4096 | 1 | S Hybrid_LCS_DFlash_K8 | 26.9 | 3.447 | 70.99 | 原始记录 |
| 4096 | 1 | G AR | 12.0/12.0 | 1.000 | — | ok |
| 4096 | 1 | G LCS | 18.6/18.6 | 1.984 | 14.06 | ok |
| 4096 | 1 | G LCSH(DFlash) | 22.4/22.4 | 2.425 | 20.35 | ok |
| 4096 | 1 | G LCSH(DSpark) | 21.7/21.7 | 2.355 | 19.36 | ok |
| 4096 | 2 | S AR | 17.2 | 1.000 | 100.00 | 原始记录 |
| 4096 | 2 | S LoopSpec | 24.2 | 4.753 | 99.61 | 原始记录 |
| 4096 | 2 | S LoopCache | 29.2 | 2.886 | 23.67 | 原始记录 |
| 4096 | 2 | S Floodgate | 36.0 | 2.417 | 58.62 | 原始记录 |
| 4096 | 2 | S LCS_v2 | 47.2 | 3.500 | 85.59 | 原始记录 |
| 4096 | 2 | S Hybrid_LCS_DFlash_K8 | 42.8 | 3.263 | 69.88 | 原始记录 |
| 4096 | 2 | G AR | 21.3/21.6 | 1.000 | — | ok |
| 4096 | 2 | G LCS | 37.5/40.0 | 2.599 | 22.84 | ok |
| 4096 | 2 | G LCSH(DFlash) | 36.8/38.3 | 2.605 | 22.93 | ok |
| 4096 | 2 | G LCSH(DSpark) | 35.8/38.3 | 2.583 | 22.61 | ok |
| 4096 | 4 | S AR | 26.8 | 1.000 | 100.00 | 原始记录 |
| 4096 | 4 | S LoopSpec | 32.9 | 4.645 | 99.02 | 原始记录 |
| 4096 | 4 | S LoopCache | 58.9 | 3.528 | 31.18 | 原始记录 |
| 4096 | 4 | S Floodgate | — | — | — | oom:true |
| 4096 | 4 | S LCS_v2 | — | — | — | oom:true |
| 4096 | 4 | S Hybrid_LCS_DFlash_K8 | — | — | — | oom:true |
| 4096 | 4 | G AR | 34.8/35.4 | 1.000 | — | ok |
| 4096 | 4 | G LCS | 60.5/64.9 | 2.608 | 22.98 | ok |
| 4096 | 4 | G LCSH(DFlash) | 60.3/62.1 | 2.619 | 23.13 | ok |
| 4096 | 4 | G LCSH(DSpark) | 58.3/63.4 | 2.627 | 23.25 | ok |

模型级Gate摘要（不外推为每个性能点均通过）：

| 方法 | 原记录 |
|---|---|
| AR | 基线，不适用 |
| LoopSpec | 原JSON未提供Gate结果 |
| LoopCache | 原JSON未提供Gate结果 |
| Floodgate | {"agree": "64/64"} |
| LCS_v2 | {"agree": "64/64"} |
| Hybrid d4 | 2K 64/64；4K 未记录 |

原模型级Gate（未改写）：

```json
{
  "Floodgate": {
    "agree": "64/64",
    "tok_s": 29.73,
    "gamma": 3.3,
    "accept_rate": 0.697
  },
  "LCS_v2": {
    "agree": "64/64",
    "tok_s": 49.54,
    "gamma": 6.0,
    "accept_rate": 0.9649
  },
  "Hybrid_d4_L2k": {
    "agree": "64/64",
    "tok_s": 47.37,
    "gamma": 5.833,
    "accept_rate": 0.8286,
    "head": 0.9508,
    "tail": 0.0,
    "skip": 0.0
  },
  "Hybrid_d4_L4k": {
    "tok_s": 22.42,
    "gamma": 2.87,
    "accept_rate": 0.6515,
    "head": 0.8298,
    "tail": 0.2105,
    "skip": 0.0
  },
  "Hybrid_d8_L2k": {
    "agree": "64/64",
    "tok_s": 27.86,
    "gamma": 3.045,
    "accept_rate": 0.6716,
    "head": 0.9737,
    "tail": 0.2759,
    "skip": 0.0
  },
  "Hybrid_d8_L4k": {
    "tok_s": 22.74,
    "gamma": 2.6,
    "accept_rate": 0.6154,
    "head": 0.9487,
    "tail": 0.1154,
    "skip": 0.0
  },
  "chosen_d_depth": 4
}
```


## SGLang全量扫点

原始重复值、TTFT/TPOT/显存及来源见sglang-results.csv；精确launch/错误状态见JSON。

| 模型 | 方法(显存预算) | L | B | 整批tok/s | live-B tok/s | E2E tok/s | gamma | 接受率% nominal | 状态 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| huginn | AR (0.90) | 2048 | 1 | 12.6 | 12.6 | 11.3 | 1.000 | — | ok |
| huginn | AR (0.90) | 2048 | 2 | 23.5 | 24.0 | 18.6 | 1.000 | — | ok |
| huginn | AR (0.90) | 2048 | 4 | 41.5 | 42.5 | 29.3 | 1.000 | — | ok |
| huginn | AR (0.90) | 2048 | 8 | 72.2 | 73.8 | 42.3 | 1.000 | — | ok |
| huginn | AR (0.90) | 2048 | 11 | 80.8 | 82.2 | 45.5 | 1.000 | — | ok |
| huginn | AR (0.90) | 2048 | 12 | — | — | — | — | — | configured_kv_capacity_limit |
| huginn | AR (0.90) | 4096 | 1 | 12.0 | 12.0 | 9.7 | 1.000 | — | ok |
| huginn | AR (0.90) | 4096 | 2 | 21.3 | 21.6 | 14.4 | 1.000 | — | ok |
| huginn | AR (0.90) | 4096 | 4 | 34.8 | 35.4 | 20.0 | 1.000 | — | ok |
| huginn | AR (0.90) | 4096 | 8 | — | — | — | — | — | configured_kv_capacity_limit |
| huginn | LCS (0.90) | 2048 | 1 | 37.0 | 37.0 | 27.5 | 3.735 | 39.08 | ok |
| huginn | LCS (0.90) | 2048 | 2 | 51.6 | 57.4 | 34.8 | 3.299 | 32.84 | ok |
| huginn | LCS (0.90) | 2048 | 4 | 85.4 | 95.0 | 47.2 | 3.169 | 30.98 | ok |
| huginn | LCS (0.90) | 2048 | 8 | 130.5 | 149.1 | 57.9 | 3.223 | 31.75 | ok |
| huginn | LCS (0.90) | 2048 | 11 | 166.4 | 188.4 | 63.9 | 3.249 | 32.13 | ok |
| huginn | LCS (0.90) | 2048 | 12 | — | — | — | — | — | configured_kv_capacity_limit |
| huginn | LCS (0.90) | 4096 | 1 | 18.6 | 18.6 | 13.5 | 1.984 | 14.06 | ok |
| huginn | LCS (0.90) | 4096 | 2 | 37.5 | 40.0 | 21.2 | 2.599 | 22.84 | ok |
| huginn | LCS (0.90) | 4096 | 4 | 60.5 | 64.9 | 26.8 | 2.608 | 22.98 | ok |
| huginn | LCS (0.90) | 4096 | 8 | — | — | — | — | — | configured_kv_capacity_limit |
| huginn | LCSH(DFlash) (0.90) | 2048 | 1 | 37.5 | 37.5 | 27.8 | 3.852 | 40.74 | ok |
| huginn | LCSH(DFlash) (0.90) | 2048 | 2 | 46.9 | 59.2 | 32.6 | 3.343 | 33.47 | ok |
| huginn | LCSH(DFlash) (0.90) | 2048 | 4 | 84.7 | 95.0 | 46.9 | 3.331 | 33.30 | ok |
| huginn | LCSH(DFlash) (0.90) | 2048 | 8 | 123.8 | 139.9 | 56.4 | 3.220 | 31.72 | ok |
| huginn | LCSH(DFlash) (0.90) | 2048 | 11 | 153.3 | 177.1 | 61.7 | 3.223 | 31.75 | ok |
| huginn | LCSH(DFlash) (0.90) | 2048 | 12 | — | — | — | — | — | configured_kv_capacity_limit |
| huginn | LCSH(DFlash) (0.90) | 4096 | 1 | 22.4 | 22.4 | 15.3 | 2.425 | 20.35 | ok |
| huginn | LCSH(DFlash) (0.90) | 4096 | 2 | 36.8 | 38.3 | 20.9 | 2.605 | 22.93 | ok |
| huginn | LCSH(DFlash) (0.90) | 4096 | 4 | 60.3 | 62.1 | 26.7 | 2.619 | 23.13 | ok |
| huginn | LCSH(DFlash) (0.90) | 4096 | 8 | — | — | — | — | — | configured_kv_capacity_limit |
| huginn | LCSH(DSpark) (0.90) | 2048 | 1 | 35.8 | 35.8 | 26.8 | 3.682 | 38.31 | ok |
| huginn | LCSH(DSpark) (0.90) | 2048 | 2 | 48.0 | 57.7 | 33.0 | 3.364 | 33.78 | ok |
| huginn | LCSH(DSpark) (0.90) | 2048 | 4 | 81.8 | 89.4 | 46.0 | 3.156 | 30.80 | ok |
| huginn | LCSH(DSpark) (0.90) | 2048 | 8 | 123.3 | 138.9 | 56.4 | 3.217 | 31.68 | ok |
| huginn | LCSH(DSpark) (0.90) | 2048 | 11 | 153.2 | 176.1 | 61.6 | 3.215 | 31.65 | ok |
| huginn | LCSH(DSpark) (0.90) | 2048 | 12 | — | — | — | — | — | configured_kv_capacity_limit |
| huginn | LCSH(DSpark) (0.90) | 4096 | 1 | 21.7 | 21.7 | 15.0 | 2.355 | 19.36 | ok |
| huginn | LCSH(DSpark) (0.90) | 4096 | 2 | 35.8 | 38.3 | 20.6 | 2.583 | 22.61 | ok |
| huginn | LCSH(DSpark) (0.90) | 4096 | 4 | 58.3 | 63.4 | 26.4 | 2.627 | 23.25 | ok |
| huginn | LCSH(DSpark) (0.90) | 4096 | 8 | — | — | — | — | — | configured_kv_capacity_limit |
| ouro | AR (0.90) | 2048 | 1 | 36.8 | 36.8 | 30.8 | 1.000 | — | ok |
| ouro | AR (0.90) | 2048 | 2 | 68.4 | 70.1 | 46.2 | 1.000 | — | ok |
| ouro | AR (0.90) | 2048 | 4 | 118.6 | 123.1 | 69.8 | 1.000 | — | ok |
| ouro | AR (0.90) | 2048 | 8 | 188.8 | 194.5 | 91.7 | 1.000 | — | ok |
| ouro | AR (0.90) | 2048 | 16 | 269.6 | 275.0 | 108.2 | 1.000 | — | ok |
| ouro | AR (0.90) | 2048 | 20 | 295.0 | 300.1 | 110.4 | 1.000 | — | ok |
| ouro | AR (0.90) | 2048 | 21 | — | — | — | — | — | configured_kv_capacity_limit |
| ouro | AR (0.90) | 4096 | 1 | 32.4 | 32.4 | 22.1 | 1.000 | — | ok |
| ouro | AR (0.90) | 4096 | 2 | 59.7 | 61.1 | 30.8 | 1.000 | — | ok |
| ouro | AR (0.90) | 4096 | 4 | 96.4 | 99.5 | 39.3 | 1.000 | — | ok |
| ouro | AR (0.90) | 4096 | 8 | 138.4 | 141.4 | 45.6 | 1.000 | — | ok |
| ouro | AR (0.90) | 4096 | 16 | — | — | — | — | — | configured_kv_capacity_limit |
| ouro | LCS (0.90) | 2048 | 1 | 128.3 | 128.3 | 73.7 | 3.432 | 81.08 | ok |
| ouro | LCS (0.90) | 2048 | 2 | 221.8 | 222.8 | 97.3 | 3.479 | 82.65 | ok |
| ouro | LCS (0.90) | 2048 | 4 | 289.8 | 334.8 | 109.9 | 3.024 | 67.46 | ok |
| ouro | LCS (0.90) | 2048 | 8 | 456.2 | 516.6 | 125.8 | 3.079 | 69.29 | ok |
| ouro | LCS (0.90) | 2048 | 16 | 604.5 | 671.0 | 133.7 | 3.074 | 69.14 | ok |
| ouro | LCS (0.90) | 2048 | 20 | 675.6 | 737.6 | 136.8 | 3.105 | 70.17 | ok |
| ouro | LCS (0.90) | 2048 | 21 | — | — | — | — | — | configured_kv_capacity_limit |
| ouro | LCS (0.90) | 2048 | 22 | — | — | — | — | — | configured_kv_capacity_limit |
| ouro | LCS (0.90) | 2048 | 24 | — | — | — | — | — | configured_kv_capacity_limit |
| ouro | LCS (0.90) | 4096 | 1 | 132.4 | 132.4 | 44.8 | 3.848 | 94.95 | ok |
| ouro | LCS (0.90) | 4096 | 2 | 210.5 | 211.6 | 51.4 | 3.791 | 93.03 | ok |
| ouro | LCS (0.90) | 4096 | 4 | 316.7 | 324.0 | 55.5 | 3.708 | 90.27 | ok |
| ouro | LCS (0.90) | 4096 | 8 | 451.2 | 455.9 | 58.9 | 3.763 | 92.10 | ok |
| ouro | LCS (0.90) | 4096 | 16 | — | — | — | — | — | configured_kv_capacity_limit |
| ouro | LCSH(DFlash) (0.90) | 2048 | 1 | 176.6 | 176.6 | 88.3 | 5.080 | 58.29 | ok |
| ouro | LCSH(DFlash) (0.90) | 2048 | 2 | 262.3 | 264.1 | 104.8 | 4.792 | 54.18 | ok |
| ouro | LCSH(DFlash) (0.90) | 2048 | 4 | 287.8 | 362.2 | 109.3 | 3.735 | 39.08 | ok |
| ouro | LCSH(DFlash) (0.90) | 2048 | 8 | 436.3 | 511.1 | 125.1 | 3.777 | 39.67 | ok |
| ouro | LCSH(DFlash) (0.90) | 2048 | 16 | 555.0 | 607.6 | 130.6 | 3.756 | 39.37 | ok |
| ouro | LCSH(DFlash) (0.90) | 2048 | 19 | 626.7 | 650.4 | 134.4 | 3.879 | 41.13 | ok |
| ouro | LCSH(DFlash) (0.90) | 2048 | 20 | — | — | — | — | — | configured_kv_capacity_limit |
| ouro | LCSH(DFlash) (0.90) | 2048 | 21 | — | — | — | — | — | configured_kv_capacity_limit |
| ouro | LCSH(DFlash) (0.90) | 2048 | 24 | — | — | — | — | — | configured_kv_capacity_limit |
| ouro | LCSH(DFlash) (0.90) | 4096 | 1 | 177.5 | 177.5 | 48.9 | 5.522 | 64.60 | ok |
| ouro | LCSH(DFlash) (0.90) | 4096 | 2 | 202.1 | 251.6 | 50.4 | 4.456 | 49.37 | ok |
| ouro | LCSH(DFlash) (0.90) | 4096 | 4 | 311.5 | 362.1 | 55.7 | 4.456 | 49.37 | ok |
| ouro | LCSH(DFlash) (0.90) | 4096 | 8 | 426.9 | 498.5 | 58.4 | 4.456 | 49.37 | ok |
| ouro | LCSH(DFlash) (0.90) | 4096 | 16 | — | — | — | — | — | configured_kv_capacity_limit |
| ouro | LCSH(DSpark) (0.90) | 2048 | 1 | 182.2 | 182.2 | 89.4 | 5.292 | 61.31 | ok |
| ouro | LCSH(DSpark) (0.90) | 2048 | 2 | 262.2 | 274.6 | 106.1 | 4.980 | 56.86 | ok |
| ouro | LCSH(DSpark) (0.90) | 2048 | 4 | 286.7 | 370.8 | 109.1 | 3.848 | 40.69 | ok |
| ouro | LCSH(DSpark) (0.90) | 2048 | 8 | 430.8 | 521.4 | 124.5 | 3.848 | 40.69 | ok |
| ouro | LCSH(DSpark) (0.90) | 2048 | 16 | 560.2 | 646.0 | 131.1 | 3.812 | 40.18 | ok |
| ouro | LCSH(DSpark) (0.90) | 2048 | 19 | 612.4 | 665.6 | 134.8 | 3.905 | 41.49 | ok |
| ouro | LCSH(DSpark) (0.90) | 2048 | 20 | — | — | — | — | — | configured_kv_capacity_limit |
| ouro | LCSH(DSpark) (0.90) | 2048 | 21 | — | — | — | — | — | configured_kv_capacity_limit |
| ouro | LCSH(DSpark) (0.90) | 2048 | 24 | — | — | — | — | — | configured_kv_capacity_limit |
| ouro | LCSH(DSpark) (0.90) | 4096 | 1 | 212.8 | 212.8 | 51.6 | 6.684 | 81.20 | ok |
| ouro | LCSH(DSpark) (0.90) | 4096 | 2 | 210.7 | 277.6 | 51.6 | 4.885 | 55.49 | ok |
| ouro | LCSH(DSpark) (0.90) | 4096 | 4 | 356.9 | 387.2 | 56.8 | 5.131 | 59.02 | ok |
| ouro | LCSH(DSpark) (0.90) | 4096 | 8 | 445.2 | 524.6 | 59.4 | 4.885 | 55.49 | ok |
| ouro | LCSH(DSpark) (0.90) | 4096 | 16 | — | — | — | — | — | configured_kv_capacity_limit |
| raven | AR (0.90) | 2048 | 1 | 33.2 | 33.2 | 29.1 | 1.000 | — | ok |
| raven | AR (0.90) | 2048 | 2 | 64.6 | 66.4 | 46.6 | 1.000 | — | ok |
| raven | AR (0.90) | 2048 | 4 | 123.1 | 128.7 | 75.2 | 1.000 | — | ok |
| raven | AR (0.90) | 2048 | 8 | 225.6 | 235.4 | 108.2 | 1.000 | — | ok |
| raven | AR (0.90) | 2048 | 16 | 396.9 | 412.9 | 138.6 | 1.000 | — | ok |
| raven | AR (0.90) | 2048 | 24 | 547.5 | 567.8 | 158.1 | 1.000 | — | ok |
| raven | AR (0.90) | 2048 | 32 | 663.3 | 684.8 | 163.7 | 1.000 | — | ok |
| raven | AR (0.90) | 2048 | 48 | 843.3 | 865.9 | 177.0 | 1.000 | — | ok |
| raven | AR (0.90) | 2048 | 64 | 865.4 | 881.4 | 179.7 | 1.000 | — | ok |
| raven | AR (0.90) | 2048 | 82 | 1010.1 | 1026.5 | 186.2 | 1.000 | — | ok |
| raven | AR (0.90) | 2048 | 83 | — | — | — | — | — | configured_kv_capacity_limit |
| raven | AR (0.90) | 2048 | 85 | — | — | — | — | — | configured_kv_capacity_limit |
| raven | AR (0.90) | 2048 | 89 | — | — | — | — | — | configured_kv_capacity_limit |
| raven | AR (0.90) | 2048 | 96 | — | — | — | — | — | configured_kv_capacity_limit |
| raven | AR (0.90) | 4096 | 1 | 30.7 | 30.7 | 24.1 | 1.000 | — | ok |
| raven | AR (0.90) | 4096 | 2 | 59.1 | 60.7 | 36.9 | 1.000 | — | ok |
| raven | AR (0.90) | 4096 | 4 | 112.0 | 116.8 | 53.4 | 1.000 | — | ok |
| raven | AR (0.90) | 4096 | 8 | 201.0 | 208.8 | 70.3 | 1.000 | — | ok |
| raven | AR (0.90) | 4096 | 16 | 330.4 | 341.2 | 82.5 | 1.000 | — | ok |
| raven | AR (0.90) | 4096 | 24 | 432.1 | 444.1 | 88.7 | 1.000 | — | ok |
| raven | AR (0.90) | 4096 | 32 | 502.9 | 499.2 | 91.0 | 1.000 | — | ok |
| raven | AR (0.90) | 4096 | 48 | — | — | — | — | — | configured_kv_capacity_limit |
| raven | LCS (0.90) | 2048 | 1 | 154.2 | 154.2 | 86.0 | 6.684 | 81.20 | ok |
| raven | LCS (0.90) | 2048 | 2 | 243.1 | 248.1 | 110.9 | 6.350 | 76.43 | ok |
| raven | LCS (0.90) | 2048 | 4 | 363.2 | 412.3 | 124.7 | 5.908 | 70.11 | ok |
| raven | LCS (0.90) | 2048 | 8 | 565.5 | 635.0 | 147.2 | 5.959 | 70.85 | ok |
| raven | LCS (0.90) | 2048 | 16 | 734.4 | 798.7 | 150.7 | 5.899 | 69.98 | ok |
| raven | LCS (0.90) | 2048 | 24 | 902.2 | 983.7 | 156.8 | 5.885 | 69.78 | ok |
| raven | LCS (0.90) | 2048 | 32 | 992.0 | 1092.1 | 161.8 | 5.903 | 70.04 | ok |
| raven | LCS (0.90) | 2048 | 33 | — | — | — | — | — | cuda_oom |
| raven | LCS (0.90) | 2048 | 34 | — | — | — | — | — | cuda_oom |
| raven | LCS (0.90) | 2048 | 36 | — | — | — | — | — | cuda_oom |
| raven | LCS (0.90) | 2048 | 40 | — | — | — | — | — | cuda_oom |
| raven | LCS (0.80) | 2048 | 48 | 1059.2 | 1113.0 | 159.9 | 5.856 | 69.37 | ok |
| raven | LCS (0.90) | 2048 | 48 | — | — | — | — | — | cuda_oom |
| raven | LCS (0.80) | 2048 | 64 | 1118.2 | 1099.2 | 165.9 | 5.852 | 69.31 | ok |
| raven | LCS (0.80) | 2048 | 80 | — | — | — | — | — | cuda_oom |
| raven | LCS (0.90) | 4096 | 1 | 112.6 | 112.6 | 52.3 | 5.186 | 59.80 | ok |
| raven | LCS (0.90) | 4096 | 2 | 178.2 | 178.5 | 61.5 | 5.136 | 59.09 | ok |
| raven | LCS (0.90) | 4096 | 4 | 280.0 | 288.1 | 70.9 | 4.862 | 55.17 | ok |
| raven | LCS (0.90) | 4096 | 8 | 409.1 | 423.9 | 80.0 | 4.804 | 54.34 | ok |
| raven | LCS (0.90) | 4096 | 16 | 517.3 | 539.4 | 84.2 | 4.953 | 56.48 | ok |
| raven | LCS (0.90) | 4096 | 24 | 615.8 | 636.7 | 82.3 | 5.005 | 57.21 | ok |
| raven | LCS (0.90) | 4096 | 32 | 664.1 | 685.3 | 84.3 | 5.033 | 57.61 | ok |
| raven | LCS (0.90) | 4096 | 48 | — | — | — | — | — | cuda_oom |
| raven | LCSH(DFlash) (0.90) | 2048 | 1 | 150.0 | 150.0 | 85.4 | 6.684 | 81.20 | ok |
| raven | LCSH(DFlash) (0.90) | 2048 | 2 | 238.8 | 239.9 | 104.2 | 6.513 | 78.75 | ok |
| raven | LCSH(DFlash) (0.90) | 2048 | 4 | 350.4 | 387.7 | 124.7 | 5.907 | 70.10 | ok |
| raven | LCSH(DFlash) (0.90) | 2048 | 8 | 521.1 | 572.1 | 142.5 | 5.890 | 69.86 | ok |
| raven | LCSH(DFlash) (0.90) | 2048 | 16 | 676.8 | 720.5 | 152.6 | 5.898 | 69.98 | ok |
| raven | LCSH(DFlash) (0.90) | 2048 | 24 | 814.5 | 862.4 | 157.3 | 5.862 | 69.45 | ok |
| raven | LCSH(DFlash) (0.90) | 2048 | 32 | 900.3 | 953.5 | 158.6 | 5.882 | 69.74 | ok |
| raven | LCSH(DFlash) (0.90) | 2048 | 33 | — | — | — | — | — | cuda_oom |
| raven | LCSH(DFlash) (0.90) | 2048 | 34 | — | — | — | — | — | cuda_oom |
| raven | LCSH(DFlash) (0.90) | 2048 | 36 | — | — | — | — | — | cuda_oom |
| raven | LCSH(DFlash) (0.90) | 2048 | 40 | — | — | — | — | — | cuda_oom |
| raven | LCSH(DFlash) (0.80) | 2048 | 48 | 955.5 | 961.0 | 158.6 | 5.817 | 68.81 | ok |
| raven | LCSH(DFlash) (0.90) | 2048 | 48 | — | — | — | — | — | cuda_oom |
| raven | LCSH(DFlash) (0.80) | 2048 | 64 | 1015.9 | 961.2 | 166.3 | 5.785 | 68.36 | ok |
| raven | LCSH(DFlash) (0.80) | 2048 | 80 | — | — | — | — | — | cuda_oom |
| raven | LCSH(DFlash) (0.90) | 4096 | 1 | 108.1 | 108.1 | 52.0 | 5.186 | 59.80 | ok |
| raven | LCSH(DFlash) (0.90) | 4096 | 2 | 163.1 | 164.7 | 60.1 | 5.082 | 58.31 | ok |
| raven | LCSH(DFlash) (0.90) | 4096 | 4 | 272.1 | 270.1 | 71.2 | 4.933 | 56.18 | ok |
| raven | LCSH(DFlash) (0.90) | 4096 | 8 | 372.9 | 382.9 | 78.9 | 4.850 | 55.00 | ok |
| raven | LCSH(DFlash) (0.90) | 4096 | 16 | 470.8 | 478.0 | 80.4 | 4.958 | 56.54 | ok |
| raven | LCSH(DFlash) (0.90) | 4096 | 24 | 542.6 | 557.5 | 81.8 | 4.973 | 56.75 | ok |
| raven | LCSH(DFlash) (0.90) | 4096 | 32 | 586.1 | 604.6 | 83.1 | 4.927 | 56.10 | ok |
| raven | LCSH(DFlash) (0.90) | 4096 | 48 | — | — | — | — | — | cuda_oom |
| raven | LCSH(DSpark) (0.90) | 2048 | 1 | 149.8 | 149.8 | 83.2 | 6.684 | 81.20 | ok |
| raven | LCSH(DSpark) (0.90) | 2048 | 2 | 237.4 | 238.4 | 109.6 | 6.513 | 78.75 | ok |
| raven | LCSH(DSpark) (0.90) | 2048 | 4 | 350.3 | 390.6 | 127.0 | 6.012 | 71.60 | ok |
| raven | LCSH(DSpark) (0.90) | 2048 | 8 | 524.3 | 577.5 | 144.6 | 5.959 | 70.85 | ok |
| raven | LCSH(DSpark) (0.90) | 2048 | 16 | 683.9 | 734.4 | 151.4 | 5.977 | 71.09 | ok |
| raven | LCSH(DSpark) (0.90) | 2048 | 24 | 827.0 | 900.5 | 159.5 | 5.953 | 70.76 | ok |
| raven | LCSH(DSpark) (0.90) | 2048 | 32 | 919.1 | 992.1 | 160.6 | 5.973 | 71.04 | ok |
| raven | LCSH(DSpark) (0.90) | 2048 | 33 | — | — | — | — | — | cuda_oom |
| raven | LCSH(DSpark) (0.90) | 2048 | 34 | — | — | — | — | — | cuda_oom |
| raven | LCSH(DSpark) (0.90) | 2048 | 36 | — | — | — | — | — | cuda_oom |
| raven | LCSH(DSpark) (0.90) | 2048 | 40 | — | — | — | — | — | cuda_oom |
| raven | LCSH(DSpark) (0.80) | 2048 | 48 | 965.2 | 1000.8 | 158.7 | 5.864 | 69.49 | ok |
| raven | LCSH(DSpark) (0.90) | 2048 | 48 | — | — | — | — | — | cuda_oom |
| raven | LCSH(DSpark) (0.80) | 2048 | 64 | 1034.6 | 1040.0 | 170.9 | 5.879 | 69.70 | ok |
| raven | LCSH(DSpark) (0.80) | 2048 | 80 | — | — | — | — | — | cuda_oom |
| raven | LCSH(DSpark) (0.90) | 4096 | 1 | 107.7 | 107.7 | 52.2 | 5.186 | 59.80 | ok |
| raven | LCSH(DSpark) (0.90) | 4096 | 2 | 164.2 | 164.5 | 60.3 | 5.136 | 59.09 | ok |
| raven | LCSH(DSpark) (0.90) | 4096 | 4 | 247.3 | 258.7 | 68.8 | 4.704 | 52.91 | ok |
| raven | LCSH(DSpark) (0.90) | 4096 | 8 | 372.5 | 383.7 | 79.2 | 4.897 | 55.67 | ok |
| raven | LCSH(DSpark) (0.90) | 4096 | 16 | 466.9 | 476.9 | 81.1 | 4.963 | 56.61 | ok |
| raven | LCSH(DSpark) (0.90) | 4096 | 24 | 534.5 | 551.6 | 81.3 | 4.928 | 56.12 | ok |
| raven | LCSH(DSpark) (0.90) | 4096 | 32 | 589.0 | 606.2 | 83.8 | 4.977 | 56.82 | ok |
| raven | LCSH(DSpark) (0.90) | 4096 | 48 | — | — | — | — | — | cuda_oom |

## 2K容量与峰值（主矩阵0.90预算）

| 模型 | 方法 | 最大成功B | 紧邻失败B/类型 | 最高整批tok/s（B） | 最高live-B tok/s（B） |
|---|---|---:|---|---:|---:|
| ouro | AR | 20 | 21/configured_kv_capacity_limit | 295.0（20） | 300.1（20） |
| ouro | LCS | 20 | 21/configured_kv_capacity_limit | 675.6（20） | 737.6（20） |
| ouro | LCSH(DFlash) | 19 | 20/configured_kv_capacity_limit | 626.7（19） | 650.4（19） |
| ouro | LCSH(DSpark) | 19 | 20/configured_kv_capacity_limit | 612.4（19） | 665.6（19） |
| raven | AR | 82 | 83/configured_kv_capacity_limit | 1010.1（82） | 1026.5（82） |
| raven | LCS | 32 | 33/cuda_oom | 992.0（32） | 1092.1（32） |
| raven | LCSH(DFlash) | 32 | 33/cuda_oom | 900.3（32） | 953.5（32） |
| raven | LCSH(DSpark) | 32 | 33/cuda_oom | 919.1（32） | 992.1（32） |
| huginn | AR | 11 | 12/configured_kv_capacity_limit | 80.8（11） | 82.2（11） |
| huginn | LCS | 11 | 12/configured_kv_capacity_limit | 166.4（11） | 188.4（11） |
| huginn | LCSH(DFlash) | 11 | 12/configured_kv_capacity_limit | 153.3（11） | 177.1（11） |
| huginn | LCSH(DSpark) | 11 | 12/configured_kv_capacity_limit | 153.2（11） | 176.1（11） |

### Raven图捕获余量补测（0.80预算）

降低KV池预算为phase图留空间，target深度与KV正确性策略不变。保留0.90原始失败；下表是独立配置，最大成功值仅指已测扫点，不声称未测的中间整数都成功。

| 方法 | 最大已测成功B | 首个已测失败B/类型 | 整批峰值tok/s（B） | live-B峰值tok/s（B） |
|---|---:|---|---:|---:|
| LCS | 64 | [(80, 'cuda_oom')] | 1118.2（64） | 1113.0（48） |
| LCSH(DFlash) | 64 | [(80, 'cuda_oom')] | 1015.9（64） | 961.2（64） |
| LCSH(DSpark) | 64 | [(80, 'cuda_oom')] | 1034.6（64） | 1040.0（64） |

## 完整目标KV的显存机制

按checkpoint层数、KV heads及BF16计算，以下只含已提交target KV，不含权重、私有分支、draft context、图scratch和allocator保留：

| 模型 | KV平面 | 每平面KV宽度 | 每token KV | 示例前缀KV |
|---|---:|---:|---:|---:|
| Ouro | 48×4=192 | 16×128=2048 | 1.50MiB | 2K×B16：48GiB |
| Raven | 4+6×32+4=200 | 8×64=512 | 0.391MiB | 2K×B64：50GiB |
| Huginn | 2+4×32+2=132 | 55×96=5280 | 2.659MiB | 2K×B8：42.54GiB |

公式为2(K/V)×BF16的2bytes×KV平面数×KV宽度。Huginn MHA而非Raven GQA是关键差异。各方法若保存不同循环/分支范围，KV占用也不同；不能仅凭模型参数量判断容量。旧单进程混载与当前图私有内存是额外因素，不能与上述必要target KV混为一项。

旧bench_r32_6methods.py的1166–1177行在Phase B同时加载target、fg_w和df_model。load_r32_floodgate_weights的236–274行对prelude/core/coda各块生成合并后的wqkv/wproj/wfc/wmlp_p新张量，额外驻留的是大块融合权重，而不只是低秩LoRA矩阵。1234–1256行逐方法测量期间这些对象仍存活，empty_cache不能释放被引用张量。因此旧Huginn LCS/Hybrid OOM同时包含完整target KV、私有验证缓存和无关常驻权重的影响。源码片段/哈希见evidence/native-hybrid/standalone-memory-evidence.json；未修改原脚本。

## 解释与局限

- 原生AR已恢复融合层/完整深度图。Ouro2K B1约36.8，B16整批约270/live-B约275tok/s；Huginn2K B8整批约72/live-B约74。Raven见配对表，已超过指定恢复标尺。
- Ouro LCS2K B1约128，B8 live-B约517，B16 live-B约671，4K B8约456。**2K B8/B16整批约456/605，若500/650要求的是整批吞吐，则尚未达标**。不借live-B替换口径。
- Ouro Hybrid收益主要在小B与部分长上下文点；大B的draft成本可能抵消补尾收益。Raven Hybrid常慢于LCS，Markov并非普遍正收益。Huginn接受长度还受stream初态影响，不能直接用原型接受率判断单个实现机制。
- Huginn完整32深度×4core层target KV本身大；compact coda避免了额外32份coda。旧实验常驻其它draft/方法权重又压缩空间。此次干净LCS2K B8已成功，原混载OOM不是独立容量结论。Raven此次真实OOM发生于phase图初始化，KV池和图私有内存共同占用。
- 当前已验证TP1、BF16、Triton、page1、禁用radix和overlap schedule的greedy服务及mixed-depth连续到达。未完成采样分布/困惑度统计、通用多TP Hybrid、长时间生产SLA验收，不能称所有配置均已生产验收。
- 未修改保护实验目录、SpecForge、LoopCache-official或原权重；无diffusion重训，无正式loopspec分支晋升。

## 证据与复现

- evidence/native-hybrid/audit.json：最终一致性审计；completion-state.json：GPU释放记录。
- sglang-results.csv：完整精简表；evidence/native-hybrid/matrix-progress.json：重复值、精确启动命令/提交/权重、容量和错误索引。
- evidence/native-hybrid/quality-complete.json：strict/边界/停止证据、完整质量prompt IDs与模板、CDB和phase profile。
- evidence/standalone三份JSON：原始六方法结果，OOM和Gate原样保留（包括Ouro Floodgate的63/64）。
- 远端原始输出IDs/流式事件/日志在 /homes/ruoxi07/lcs-lcsh-20261202/e37 至 e43，逐点绝对路径见CSV/JSON。
- 远端源码 /homes/ruoxi07/repo/sglang-lcsv2-bf16/python；解释器 /homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/venv/bin/python。
