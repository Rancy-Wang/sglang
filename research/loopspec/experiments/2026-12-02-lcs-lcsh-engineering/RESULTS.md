# 原生 BF16 SGLang LCS / LCSH：三模型验证与全量对比

状态：计划队列已完成并核对。

监督组第4次纠偏（E44–E46）已完成源码修复、质量回归与冻结版本测量。本轮共167个有效测点：142个ok、17个configured_kv_capacity_limit、8个cuda_oom。原矩阵92个SGLang方法点全部成功；12组质量测试共228请求，严格一致169。1-ULP边界和分支停止结果单独保留，不能称全量逐token完全一致。GPU释放记录见evidence/supervision4/completion-state.json。另保留1次0MiB启动守卫拒绝记录，未混入OOM或吞吐结果。

原矩阵代表点（2K，整批decode中位数tok/s，均0.90预算）：

| 模型 | B | AR | LCS | LCSH DFlash | LCSH DSpark |
|---|---:|---:|---:|---:|---:|
| ouro | 16 | 268.9 | 603.5 | 602.2 | 579.0 |
| raven | 32 | 664.5 | 1069.9 | 988.0 | 1006.7 |
| huginn | 8 | 72.2 | 130.3 | 127.4 | 126.8 |

这些是整批服务吞吐，不替代live-B指标。Ouro LCS的2K B16整批为603.5、live-B为668.5。本轮修复了gamma缺口，但Hybrid在B16尚未稳定显著胜过LCS；Huginn B1亦未达到50–57tok/s目标。未达标项保留，不以更换计时口径宣布达标。

冻结运行时代码66c280111，均在loopspec-test；早期纯LCS关键点为4462035fb，后续差异仅为Hybrid prefill捕获开关的保存/恢复。每格实际提交见launch记录。A12、单张A100-SXM4-80GB、TP1、原生cuBLAS BF16，无invariant。E9/E17/E28 invariant吞吐撤回，不参与比较。

## 本轮三处修复与轻量归因

1. Ouro Hybrid在phase0按有效width边检测首个mismatch并提前pivot；贪心复用archive/current/未越界verify后缀，token与浅层context同源按位置收集，缺失特征显式mask。
2. 固定phase0不抓取/投影draft特征；phase1/2仅抓draft行，phase2仅计算draft logits；known-context KV由8槽缩到3槽。CDB prefill捕获状态独立保存/恢复。
3. R32前缀K按[BN,BD]加载后转置参与dot，Tail/Mask移出前缀循环；中间fixed-phase不再构造B×8×vocab零padding。

生产修改仍在lcs三文件及既有Ouro/注意力内核中；本轮文件清单见evidence/supervision4/changed-files.txt。

| 测量项 | 结果 |
|---|---:|
| Hybrid tail活跃B1 GPU replay中位数 | 1.138 ms |
| 固定phase0，B1 GPU replay中位数 | 6.616 ms |
| 固定phase1，B1 GPU replay中位数 | 6.816 ms |
| 固定phase2，B1 GPU replay中位数 | 6.752 ms |
| 固定phase3，B1 GPU replay中位数 | 7.248 ms |
| Hybrid tail活跃B2 GPU replay中位数 | 1.356 ms |
| Hybrid tail活跃B4 GPU replay中位数 | 1.707 ms |
| 活跃B16 mixed-phase GPU replay中位数 | 18.798 ms |
| 五个dflash_features scope中位数之和 / shallow projection | 0.041 / 0.055 ms |
| committed feature projection / append context | 0.060 / 0.156 ms |
| 活跃B16 host控制 / GPU等待 / 总调度中位数 | 0.323 / 20.326 / 20.646 ms |

实际B16服务主要走混合phase共享图，因此没有把它冒充四个同质B16 phase的独立测量。E44 captured-B16约18.17ms含padding且没有active-row计数，不与E46 active-B16直接计算加速比。固定phase0的特征捕获事件已消失。上述profiling结果不进入干净吞吐表。

### 与E43关键点对比

| 模型 | 方法 | L/B | E43整批tok/s | E46整批tok/s | E43 gamma | E46 gamma |
|---|---|---:|---:|---:|---:|---:|
| ouro | LCSH(DFlash) | 2048/1 | 176.6 | 182.4 | 5.080 | 5.292 |
| ouro | LCSH(DFlash) | 2048/8 | 436.3 | 476.9 | 3.777 | 4.251 |
| ouro | LCSH(DFlash) | 2048/16 | 555.0 | 602.2 | 3.756 | 4.164 |
| ouro | LCSH(DFlash) | 4096/8 | 426.9 | 502.1 | 4.456 | 5.319 |
| ouro | LCSH(DSpark) | 2048/1 | 182.2 | 189.5 | 5.292 | 5.522 |
| ouro | LCSH(DSpark) | 2048/8 | 430.8 | 455.2 | 3.848 | 4.198 |
| ouro | LCSH(DSpark) | 2048/16 | 560.2 | 579.0 | 3.812 | 4.113 |
| ouro | LCSH(DSpark) | 4096/8 | 445.2 | 503.4 | 4.885 | 5.319 |
| raven | LCS | 2048/32 | 992.0 | 1069.9 | 5.903 | 5.890 |
| raven | LCSH(DFlash) | 2048/32 | 900.3 | 988.0 | 5.882 | 5.865 |
| raven | LCSH(DSpark) | 2048/32 | 919.1 | 1006.7 | 5.973 | 5.955 |
| huginn | LCS | 2048/1 | 37.0 | 37.3 | 3.735 | 3.765 |
| huginn | LCS | 2048/8 | 130.5 | 130.3 | 3.223 | 3.210 |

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

E45共45个内核/所有权案例全部通过：27个CDB/复用案例、12个R32 MQ案例（含64位大地址）、4个物理3槽Hybrid KV案例、2个R32流水线案例。E46再运行27个ownership案例，加入prefill捕获状态恢复检查；服务端首prefill也已实测通过。证据见evidence/supervision4/kernel-ownership-e45.json及kernel-ownership-e46.json。内核误差与服务生成质量分别验证。

## 质量与动态CDB

共12组、228请求，169请求严格一致；59请求出现首分歧，均按下述1-ULP/合法分支停止判据单独记录。参考输出合计17514token；首次分歧计数不能解读为完整token错误率。

短质量集=单1+静态8+动态8+复用4，共21请求；Huginn4K=1+4+4+4=13。近边界门要求首个分歧在相同prefix下目标logit差≤1BF16 ULP且停止原因相同。分支停止证据另行允许候选在自己的完整target分支上合法EOS结束或精确达到预算。后续不同prefix的全部token没有逐个与AR裁决；不能称逐token完全一致或采样分布已验证。

| 模型/测试 | 方法 | 严格一致请求 | 近边界+同停止 | 分支停止证据 | mixed-phase dispatch数 | phase GPU ms中位/P95 |
|---|---|---:|---|---|---:|---:|
| Ouro | LCS | 15/21 | 通过 | 通过 | 170 | 8.79/10.39 |
| Raven | LCS | 17/21 | 通过 | 通过 | 180 | 7.09/9.06 |
| Raven | LCSH(DFlash) | 17/21 | 通过 | 通过 | 178 | 7.51/10.27 |
| Raven | LCSH(DSpark) | 18/21 | 通过 | 通过 | 155 | 7.43/10.16 |
| Huginn | LCS | 18/21 | 通过 | 通过 | 277 | 15.93/19.31 |
| Huginn | LCSH(DFlash) | 19/21 | 通过 | 通过 | 278 | 16.92/19.70 |
| Huginn | LCSH(DSpark) | 18/21 | 未通过 | 通过 | 268 | 16.82/19.86 |
| Ouro | LCSH(DFlash) | 12/21 | 通过 | 通过 | 140 | 9.15/13.10 |
| Ouro | LCSH(DSpark) | 12/21 | 通过 | 通过 | 132 | 9.44/13.26 |
| Huginn4K | LCS | 9/13 | 通过 | 通过 | 48 | 14.87/19.93 |
| Huginn4K | LCSH(DFlash) | 7/13 | 通过 | 通过 | 64 | 14.90/20.54 |
| Huginn4K | LCSH(DSpark) | 7/13 | 通过 | 通过 | 64 | 14.91/20.69 |

Huginn短DSpark同停止门失败保留：例如1-ULP首分歧后候选在合法EOS65505结束，AR达到128token预算；EOS由完整target验证。分支门通过不改写严格parity失败。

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
| 2048 | 1 | G AR | 36.6/36.6 | 1.000 | — | ok |
| 2048 | 1 | G LCS | 128.2/128.2 | 3.432 | 81.08 | ok |
| 2048 | 1 | G LCSH(DFlash) | 182.4/182.4 | 5.292 | 61.31 | ok |
| 2048 | 1 | G LCSH(DSpark) | 189.5/189.5 | 5.522 | 64.60 | ok |
| 2048 | 4 | S AR | 121.3 | 1.000 | 100.00 | 原始记录 |
| 2048 | 4 | S LoopSpec | 195.3 | 3.507 | 96.09 | 原始记录 |
| 2048 | 4 | S LoopCache | 134.9 | 2.082 | 35.33 | 原始记录 |
| 2048 | 4 | S Floodgate | 343.8 | 3.480 | 71.54 | 原始记录 |
| 2048 | 4 | S LCS_v2 | 390.0 | 3.159 | 91.95 | 原始记录 |
| 2048 | 4 | S Hybrid_LCS_DFlash_K8 | 467.6 | 4.200 | 77.73 | 原始记录 |
| 2048 | 4 | G AR | 117.9/122.4 | 1.000 | — | ok |
| 2048 | 4 | G LCS | 290.4/336.0 | 3.024 | 67.46 | ok |
| 2048 | 4 | G LCSH(DFlash) | 307.4/391.5 | 4.097 | 44.24 | ok |
| 2048 | 4 | G LCSH(DSpark) | 306.0/385.6 | 4.164 | 45.20 | ok |
| 2048 | 8 | S AR | 175.7 | 1.000 | 100.00 | 原始记录 |
| 2048 | 8 | S LoopSpec | 306.3 | 3.397 | 94.74 | 原始记录 |
| 2048 | 8 | S LoopCache | 237.5 | 2.228 | 35.90 | 原始记录 |
| 2048 | 8 | S Floodgate | 517.0 | 3.507 | 71.90 | 原始记录 |
| 2048 | 8 | S LCS_v2 | 617.6 | 3.237 | 92.75 | 原始记录 |
| 2048 | 8 | S Hybrid_LCS_DFlash_K8 | 679.2 | 4.169 | 77.36 | 原始记录 |
| 2048 | 8 | G AR | 187.9/193.8 | 1.000 | — | ok |
| 2048 | 8 | G LCS | 458.7/519.1 | 3.079 | 69.29 | ok |
| 2048 | 8 | G LCSH(DFlash) | 476.9/571.0 | 4.251 | 46.44 | ok |
| 2048 | 8 | G LCSH(DSpark) | 455.2/553.3 | 4.198 | 45.69 | ok |
| 2048 | 16 | S AR | 226.2 | 1.000 | 100.00 | 原始记录 |
| 2048 | 16 | S LoopSpec | 327.8 | 3.375 | 94.54 | 原始记录 |
| 2048 | 16 | S LoopCache | 349.3 | 2.153 | 35.57 | 原始记录 |
| 2048 | 16 | S Floodgate | 681.5 | 3.534 | 71.98 | 原始记录 |
| 2048 | 16 | S LCS_v2 | 801.1 | 3.165 | 92.21 | 原始记录 |
| 2048 | 16 | S Hybrid_LCS_DFlash_K8 | 866.8 | 4.169 | 77.36 | 原始记录 |
| 2048 | 16 | G AR | 268.9/274.6 | 1.000 | — | ok |
| 2048 | 16 | G LCS | 603.5/668.5 | 3.074 | 69.14 | ok |
| 2048 | 16 | G LCSH(DFlash) | 602.2/675.8 | 4.164 | 45.20 | ok |
| 2048 | 16 | G LCSH(DSpark) | 579.0/633.0 | 4.113 | 44.48 | ok |
| 4096 | 1 | S AR | 32.1 | 1.000 | 100.00 | 原始记录 |
| 4096 | 1 | S LoopSpec | 84.1 | 3.908 | 100.00 | 原始记录 |
| 4096 | 1 | S LoopCache | 45.0 | 2.442 | 42.13 | 原始记录 |
| 4096 | 1 | S Floodgate | 132.8 | 4.571 | 78.74 | 原始记录 |
| 4096 | 1 | S LCS_v2 | 138.3 | 3.909 | 100.00 | 原始记录 |
| 4096 | 1 | S Hybrid_LCS_DFlash_K8 | 227.8 | 6.895 | 91.80 | 原始记录 |
| 4096 | 1 | G AR | 32.5/32.5 | 1.000 | — | ok |
| 4096 | 1 | G LCS | 132.0/132.0 | 3.848 | 94.95 | ok |
| 4096 | 1 | G LCSH(DFlash) | 202.7/202.7 | 6.350 | 76.43 | ok |
| 4096 | 1 | G LCSH(DSpark) | 212.2/212.2 | 6.684 | 81.20 | ok |
| 4096 | 4 | S AR | 88.9 | 1.000 | 100.00 | 原始记录 |
| 4096 | 4 | S LoopSpec | 126.6 | 3.779 | 98.83 | 原始记录 |
| 4096 | 4 | S LoopCache | 133.1 | 2.352 | 39.68 | 原始记录 |
| 4096 | 4 | S Floodgate | 326.2 | 4.102 | 75.91 | 原始记录 |
| 4096 | 4 | S LCS_v2 | 369.6 | 3.772 | 98.69 | 原始记录 |
| 4096 | 4 | S Hybrid_LCS_DFlash_K8 | 482.8 | 5.344 | 84.58 | 原始记录 |
| 4096 | 4 | G AR | 96.3/99.5 | 1.000 | — | ok |
| 4096 | 4 | G LCS | 316.4/323.7 | 3.708 | 90.27 | ok |
| 4096 | 4 | G LCSH(DFlash) | 360.8/414.2 | 5.184 | 59.77 | ok |
| 4096 | 4 | G LCSH(DSpark) | 381.8/421.7 | 5.522 | 64.60 | ok |
| 4096 | 8 | S AR | 115.2 | 1.000 | 100.00 | 原始记录 |
| 4096 | 8 | S LoopSpec | 197.5 | 3.759 | 98.64 | 原始记录 |
| 4096 | 8 | S LoopCache | 212.6 | 2.352 | 39.68 | 原始记录 |
| 4096 | 8 | S Floodgate | 442.3 | 4.102 | 75.91 | 原始记录 |
| 4096 | 8 | S LCS_v2 | 512.5 | 3.772 | 98.69 | 原始记录 |
| 4096 | 8 | S Hybrid_LCS_DFlash_K8 | 648.3 | 5.344 | 84.58 | 原始记录 |
| 4096 | 8 | G AR | 138.0/141.3 | 1.000 | — | ok |
| 4096 | 8 | G LCS | 453.2/457.9 | 3.763 | 92.10 | ok |
| 4096 | 8 | G LCSH(DFlash) | 502.1/569.9 | 5.319 | 61.71 | ok |
| 4096 | 8 | G LCSH(DSpark) | 503.4/595.8 | 5.319 | 61.71 | ok |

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
| 2048 | 1 | G AR | 33.3/33.3 | 1.000 | — | ok |
| 2048 | 1 | G LCS | 155.8/155.8 | 6.684 | 81.20 | ok |
| 2048 | 1 | G LCSH(DFlash) | 152.6/152.6 | 6.684 | 81.20 | ok |
| 2048 | 1 | G LCSH(DSpark) | 152.0/152.0 | 6.684 | 81.20 | ok |
| 2048 | 4 | S AR | 77.5 | 1.000 | 100.00 | 原始记录 |
| 2048 | 4 | S LoopSpec | 147.9 | 15.875 | 99.80 | 原始记录 |
| 2048 | 4 | S LoopCache | 159.3 | 3.735 | 49.02 | 原始记录 |
| 2048 | 4 | S Floodgate | 224.7 | 3.473 | 71.21 | 原始记录 |
| 2048 | 4 | S LCS_v2 | 378.6 | 7.066 | 98.50 | 原始记录 |
| 2048 | 4 | S Hybrid_LCS_DFlash_K8 | 359.2 | 6.987 | 93.81 | 原始记录 |
| 2048 | 4 | G AR | 122.8/128.6 | 1.000 | — | ok |
| 2048 | 4 | G LCS | 369.9/427.5 | 5.873 | 69.61 | ok |
| 2048 | 4 | G LCSH(DFlash) | 365.3/407.6 | 5.942 | 70.60 | ok |
| 2048 | 4 | G LCSH(DSpark) | 358.9/402.4 | 5.942 | 70.60 | ok |
| 2048 | 8 | S AR | 119.2 | 1.000 | 100.00 | 原始记录 |
| 2048 | 8 | S LoopSpec | 165.2 | 14.310 | 100.00 | 原始记录 |
| 2048 | 8 | S LoopCache | 280.2 | 3.735 | 48.70 | 原始记录 |
| 2048 | 8 | S Floodgate | 364.3 | 3.474 | 71.21 | 原始记录 |
| 2048 | 8 | S LCS_v2 | 586.0 | 6.921 | 98.68 | 原始记录 |
| 2048 | 8 | S Hybrid_LCS_DFlash_K8 | 574.5 | 7.066 | 94.86 | 原始记录 |
| 2048 | 8 | G AR | 225.2/235.2 | 1.000 | — | ok |
| 2048 | 8 | G LCS | 587.2/685.9 | 5.890 | 69.86 | ok |
| 2048 | 8 | G LCSH(DFlash) | 563.7/628.8 | 5.942 | 70.59 | ok |
| 2048 | 8 | G LCSH(DSpark) | 568.6/634.7 | 6.012 | 71.60 | ok |
| 2048 | 16 | S AR | 217.5 | 1.000 | 100.00 | 原始记录 |
| 2048 | 16 | S LoopSpec | 177.0 | 13.592 | 99.80 | 原始记录 |
| 2048 | 16 | S LoopCache | 427.3 | 3.735 | 48.89 | 原始记录 |
| 2048 | 16 | S Floodgate | 608.7 | 3.486 | 71.32 | 原始记录 |
| 2048 | 16 | S LCS_v2 | 973.6 | 7.375 | 99.14 | 原始记录 |
| 2048 | 16 | S Hybrid_LCS_DFlash_K8 | 890.0 | 7.079 | 93.90 | 原始记录 |
| 2048 | 16 | G AR | 397.7/413.8 | 1.000 | — | ok |
| 2048 | 16 | G LCS | 793.6/864.4 | 5.873 | 69.61 | ok |
| 2048 | 16 | G LCSH(DFlash) | 725.6/786.2 | 5.907 | 70.10 | ok |
| 2048 | 16 | G LCSH(DSpark) | 736.0/798.4 | 5.994 | 71.34 | ok |
| 2048 | 32 | S AR | 296.7 | 1.000 | 100.00 | 原始记录 |
| 2048 | 32 | S LoopSpec | 190.4 | 15.752 | 99.80 | 原始记录 |
| 2048 | 32 | S LoopCache | 622.0 | 3.848 | 49.21 | 原始记录 |
| 2048 | 32 | S Floodgate | 730.8 | 3.474 | 71.21 | 原始记录 |
| 2048 | 32 | S LCS_v2 | 1308.7 | 7.250 | 98.90 | 原始记录 |
| 2048 | 32 | S Hybrid_LCS_DFlash_K8 | 1222.8 | 7.250 | 95.14 | 原始记录 |
| 2048 | 32 | G AR | 664.5/686.3 | 1.000 | — | ok |
| 2048 | 32 | G LCS | 1069.9/1193.9 | 5.890 | 69.86 | ok |
| 2048 | 32 | G LCSH(DFlash) | 988.0/1035.6 | 5.865 | 69.50 | ok |
| 2048 | 32 | G LCSH(DSpark) | 1006.7/1090.3 | 5.955 | 70.78 | ok |
| 4096 | 1 | S AR | 20.9 | 1.000 | 100.00 | 原始记录 |
| 4096 | 1 | S LoopSpec | 52.5 | 13.966 | 100.00 | 原始记录 |
| 4096 | 1 | S LoopCache | 44.4 | 3.848 | 49.21 | 原始记录 |
| 4096 | 1 | S Floodgate | 57.9 | 3.308 | 69.77 | 原始记录 |
| 4096 | 1 | S LCS_v2 | 104.0 | 7.278 | 98.26 | 原始记录 |
| 4096 | 1 | S Hybrid_LCS_DFlash_K8 | 95.5 | 6.842 | 87.40 | 原始记录 |
| 4096 | 1 | G AR | 30.8/30.8 | 1.000 | — | ok |
| 4096 | 1 | G LCS | 117.3/117.3 | 5.292 | 61.31 | ok |
| 4096 | 1 | G LCSH(DFlash) | 111.1/111.1 | 5.186 | 59.80 | ok |
| 4096 | 1 | G LCSH(DSpark) | 110.5/110.5 | 5.186 | 59.80 | ok |
| 4096 | 4 | S AR | 62.7 | 1.000 | 100.00 | 原始记录 |
| 4096 | 4 | S LoopSpec | 65.6 | 8.311 | 98.82 | 原始记录 |
| 4096 | 4 | S LoopCache | 145.0 | 3.528 | 47.44 | 原始记录 |
| 4096 | 4 | S Floodgate | 169.8 | 3.064 | 67.36 | 原始记录 |
| 4096 | 4 | S LCS_v2 | 291.8 | 6.321 | 96.75 | 原始记录 |
| 4096 | 4 | S Hybrid_LCS_DFlash_K8 | 278.7 | 6.298 | 87.43 | 原始记录 |
| 4096 | 4 | G AR | 112.0/116.9 | 1.000 | — | ok |
| 4096 | 4 | G LCS | 292.5/306.2 | 4.815 | 54.50 | ok |
| 4096 | 4 | G LCSH(DFlash) | 275.9/283.7 | 4.815 | 54.50 | ok |
| 4096 | 4 | G LCSH(DSpark) | 275.1/284.2 | 4.861 | 55.16 | ok |
| 4096 | 8 | S AR | 86.2 | 1.000 | 100.00 | 原始记录 |
| 4096 | 8 | S LoopSpec | 75.6 | 8.328 | 99.02 | 原始记录 |
| 4096 | 8 | S LoopCache | 254.8 | 3.629 | 47.63 | 原始记录 |
| 4096 | 8 | S Floodgate | 248.3 | 3.035 | 67.05 | 原始记录 |
| 4096 | 8 | S LCS_v2 | 423.2 | 6.286 | 96.94 | 原始记录 |
| 4096 | 8 | S Hybrid_LCS_DFlash_K8 | 405.2 | 6.286 | 87.57 | 原始记录 |
| 4096 | 8 | G AR | 200.5/209.0 | 1.000 | — | ok |
| 4096 | 8 | G LCS | 445.5/466.1 | 4.850 | 55.00 | ok |
| 4096 | 8 | G LCSH(DFlash) | 395.7/419.7 | 4.781 | 54.02 | ok |
| 4096 | 8 | G LCSH(DSpark) | 395.2/417.8 | 4.804 | 54.34 | ok |
| 4096 | 16 | S AR | 154.9 | 1.000 | 100.00 | 原始记录 |
| 4096 | 16 | S LoopSpec | 75.7 | 7.771 | 98.62 | 原始记录 |
| 4096 | 16 | S LoopCache | 364.9 | 3.528 | 47.19 | 原始记录 |
| 4096 | 16 | S Floodgate | 400.5 | 2.920 | 65.76 | 原始记录 |
| 4096 | 16 | S LCS_v2 | 676.3 | 6.310 | 96.75 | 原始记录 |
| 4096 | 16 | S Hybrid_LCS_DFlash_K8 | 640.0 | 6.274 | 87.55 | 原始记录 |
| 4096 | 16 | G AR | 330.8/342.0 | 1.000 | — | ok |
| 4096 | 16 | G LCS | 554.9/585.1 | 4.881 | 55.45 | ok |
| 4096 | 16 | G LCSH(DFlash) | 511.3/532.4 | 4.918 | 55.97 | ok |
| 4096 | 16 | G LCSH(DSpark) | 504.3/526.3 | 4.882 | 55.46 | ok |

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
| 2048 | 1 | G LCS | 37.3/37.3 | 3.765 | 39.49 | ok |
| 2048 | 1 | G LCSH(DFlash) | 40.1/40.1 | 4.097 | 44.24 | ok |
| 2048 | 1 | G LCSH(DSpark) | 40.0/40.0 | 4.097 | 44.24 | ok |
| 2048 | 2 | S AR | 19.8 | 1.000 | 100.00 | 原始记录 |
| 2048 | 2 | S LoopSpec | 35.9 | 5.789 | 99.21 | 原始记录 |
| 2048 | 2 | S LoopCache | 45.4 | 4.233 | 36.56 | 原始记录 |
| 2048 | 2 | S Floodgate | 59.6 | 3.686 | 73.44 | 原始记录 |
| 2048 | 2 | S LCS_v2 | 83.8 | 5.761 | 96.48 | 原始记录 |
| 2048 | 2 | S Hybrid_LCS_DFlash_K8 | 79.9 | 5.652 | 88.80 | 原始记录 |
| 2048 | 2 | G AR | 23.6/23.9 | 1.000 | — | ok |
| 2048 | 2 | G LCS | 51.9/58.1 | 3.320 | 33.15 | ok |
| 2048 | 2 | G LCSH(DFlash) | 50.6/60.6 | 3.417 | 34.53 | ok |
| 2048 | 2 | G LCSH(DSpark) | 50.5/60.5 | 3.417 | 34.53 | ok |
| 2048 | 4 | S AR | 33.7 | 1.000 | 100.00 | 原始记录 |
| 2048 | 4 | S LoopSpec | 51.8 | 5.567 | 100.00 | 原始记录 |
| 2048 | 4 | S LoopCache | 77.7 | 4.233 | 37.98 | 原始记录 |
| 2048 | 4 | S Floodgate | 95.0 | 3.447 | 71.26 | 原始记录 |
| 2048 | 4 | S LCS_v2 | 126.1 | 5.048 | 93.35 | 原始记录 |
| 2048 | 4 | S Hybrid_LCS_DFlash_K8 | 126.4 | 5.190 | 83.97 | 原始记录 |
| 2048 | 4 | G AR | 41.5/42.5 | 1.000 | — | ok |
| 2048 | 4 | G LCS | 87.7/96.0 | 3.186 | 31.24 | ok |
| 2048 | 4 | G LCSH(DFlash) | 82.4/93.5 | 3.195 | 31.36 | ok |
| 2048 | 4 | G LCSH(DSpark) | 82.1/93.2 | 3.195 | 31.36 | ok |
| 2048 | 8 | S AR | 61.5 | 1.000 | 100.00 | 原始记录 |
| 2048 | 8 | S LoopSpec | 68.1 | 5.590 | 100.00 | 原始记录 |
| 2048 | 8 | S LoopCache | 114.2 | 4.379 | 38.18 | 原始记录 |
| 2048 | 8 | S Floodgate | — | — | — | oom:true |
| 2048 | 8 | S LCS_v2 | — | — | — | oom:true |
| 2048 | 8 | S Hybrid_LCS_DFlash_K8 | — | — | — | oom:true |
| 2048 | 8 | G AR | 72.2/73.8 | 1.000 | — | ok |
| 2048 | 8 | G LCS | 130.3/153.0 | 3.210 | 31.57 | ok |
| 2048 | 8 | G LCSH(DFlash) | 127.4/147.5 | 3.277 | 32.54 | ok |
| 2048 | 8 | G LCSH(DSpark) | 126.8/146.5 | 3.252 | 32.17 | ok |
| 4096 | 1 | S AR | 10.2 | 1.000 | 100.00 | 原始记录 |
| 4096 | 1 | S LoopSpec | 14.8 | 4.225 | 97.64 | 原始记录 |
| 4096 | 1 | S LoopCache | 16.1 | 2.822 | 19.76 | 原始记录 |
| 4096 | 1 | S Floodgate | 21.9 | 2.529 | 60.47 | 原始记录 |
| 4096 | 1 | S LCS_v2 | 26.4 | 3.300 | 85.19 | 原始记录 |
| 4096 | 1 | S Hybrid_LCS_DFlash_K8 | 26.9 | 3.447 | 70.99 | 原始记录 |
| 4096 | 1 | G AR | 12.0/12.0 | 1.000 | — | ok |
| 4096 | 1 | G LCS | 23.4/23.4 | 2.491 | 21.30 | ok |
| 4096 | 1 | G LCSH(DFlash) | 23.2/23.2 | 2.491 | 21.30 | ok |
| 4096 | 1 | G LCSH(DSpark) | 23.2/23.2 | 2.491 | 21.30 | ok |
| 4096 | 2 | S AR | 17.2 | 1.000 | 100.00 | 原始记录 |
| 4096 | 2 | S LoopSpec | 24.2 | 4.753 | 99.61 | 原始记录 |
| 4096 | 2 | S LoopCache | 29.2 | 2.886 | 23.67 | 原始记录 |
| 4096 | 2 | S Floodgate | 36.0 | 2.417 | 58.62 | 原始记录 |
| 4096 | 2 | S LCS_v2 | 47.2 | 3.500 | 85.59 | 原始记录 |
| 4096 | 2 | S Hybrid_LCS_DFlash_K8 | 42.8 | 3.263 | 69.88 | 原始记录 |
| 4096 | 2 | G AR | 21.2/21.5 | 1.000 | — | ok |
| 4096 | 2 | G LCS | 34.4/40.8 | 2.457 | 20.81 | ok |
| 4096 | 2 | G LCSH(DFlash) | 38.6/39.5 | 2.663 | 23.76 | ok |
| 4096 | 2 | G LCSH(DSpark) | 38.5/39.4 | 2.663 | 23.76 | ok |
| 4096 | 4 | S AR | 26.8 | 1.000 | 100.00 | 原始记录 |
| 4096 | 4 | S LoopSpec | 32.9 | 4.645 | 99.02 | 原始记录 |
| 4096 | 4 | S LoopCache | 58.9 | 3.528 | 31.18 | 原始记录 |
| 4096 | 4 | S Floodgate | — | — | — | oom:true |
| 4096 | 4 | S LCS_v2 | — | — | — | oom:true |
| 4096 | 4 | S Hybrid_LCS_DFlash_K8 | — | — | — | oom:true |
| 4096 | 4 | G AR | 34.8/35.4 | 1.000 | — | ok |
| 4096 | 4 | G LCS | 65.1/67.7 | 2.655 | 23.64 | ok |
| 4096 | 4 | G LCSH(DFlash) | 64.3/67.4 | 2.732 | 24.75 | ok |
| 4096 | 4 | G LCSH(DSpark) | 58.8/64.5 | 2.599 | 22.84 | ok |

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
| huginn | AR (0.90) | 2048 | 2 | 23.6 | 23.9 | 18.7 | 1.000 | — | ok |
| huginn | AR (0.90) | 2048 | 4 | 41.5 | 42.5 | 29.3 | 1.000 | — | ok |
| huginn | AR (0.90) | 2048 | 8 | 72.2 | 73.8 | 42.5 | 1.000 | — | ok |
| huginn | AR (0.90) | 2048 | 11 | 80.9 | 82.3 | 45.7 | 1.000 | — | ok |
| huginn | AR (0.90) | 2048 | 12 | — | — | — | — | — | configured_kv_capacity_limit |
| huginn | AR (0.90) | 4096 | 1 | 12.0 | 12.0 | 9.7 | 1.000 | — | ok |
| huginn | AR (0.90) | 4096 | 2 | 21.2 | 21.5 | 14.4 | 1.000 | — | ok |
| huginn | AR (0.90) | 4096 | 4 | 34.8 | 35.4 | 20.1 | 1.000 | — | ok |
| huginn | LCS (0.90) | 2048 | 1 | 37.3 | 37.3 | 27.6 | 3.765 | 39.49 | ok |
| huginn | LCS (0.90) | 2048 | 2 | 51.9 | 58.1 | 35.0 | 3.320 | 33.15 | ok |
| huginn | LCS (0.90) | 2048 | 4 | 87.7 | 96.0 | 48.0 | 3.186 | 31.24 | ok |
| huginn | LCS (0.90) | 2048 | 8 | 130.3 | 153.0 | 57.9 | 3.210 | 31.57 | ok |
| huginn | LCS (0.90) | 2048 | 11 | 169.2 | 189.4 | 64.6 | 3.208 | 31.54 | ok |
| huginn | LCS (0.90) | 2048 | 12 | — | — | — | — | — | configured_kv_capacity_limit |
| huginn | LCS (0.90) | 4096 | 1 | 23.4 | 23.4 | 15.9 | 2.491 | 21.30 | ok |
| huginn | LCS (0.90) | 4096 | 2 | 34.4 | 40.8 | 20.2 | 2.457 | 20.81 | ok |
| huginn | LCS (0.90) | 4096 | 4 | 65.1 | 67.7 | 27.9 | 2.655 | 23.64 | ok |
| huginn | LCSH(DFlash) (0.90) | 2048 | 1 | 40.1 | 40.1 | 29.1 | 4.097 | 44.24 | ok |
| huginn | LCSH(DFlash) (0.90) | 2048 | 2 | 50.6 | 60.6 | 34.1 | 3.417 | 34.53 | ok |
| huginn | LCSH(DFlash) (0.90) | 2048 | 4 | 82.4 | 93.5 | 46.0 | 3.195 | 31.36 | ok |
| huginn | LCSH(DFlash) (0.90) | 2048 | 8 | 127.4 | 147.5 | 57.2 | 3.277 | 32.54 | ok |
| huginn | LCSH(DFlash) (0.90) | 2048 | 11 | 160.2 | 182.6 | 62.6 | 3.226 | 31.81 | ok |
| huginn | LCSH(DFlash) (0.90) | 2048 | 12 | — | — | — | — | — | configured_kv_capacity_limit |
| huginn | LCSH(DFlash) (0.90) | 4096 | 1 | 23.2 | 23.2 | 15.8 | 2.491 | 21.30 | ok |
| huginn | LCSH(DFlash) (0.90) | 4096 | 2 | 38.6 | 39.5 | 21.5 | 2.663 | 23.76 | ok |
| huginn | LCSH(DFlash) (0.90) | 4096 | 4 | 64.3 | 67.4 | 27.5 | 2.732 | 24.75 | ok |
| huginn | LCSH(DSpark) (0.90) | 2048 | 1 | 40.0 | 40.0 | 29.2 | 4.097 | 44.24 | ok |
| huginn | LCSH(DSpark) (0.90) | 2048 | 2 | 50.5 | 60.5 | 34.3 | 3.417 | 34.53 | ok |
| huginn | LCSH(DSpark) (0.90) | 2048 | 4 | 82.1 | 93.2 | 46.2 | 3.195 | 31.36 | ok |
| huginn | LCSH(DSpark) (0.90) | 2048 | 8 | 126.8 | 146.5 | 57.0 | 3.252 | 32.17 | ok |
| huginn | LCSH(DSpark) (0.90) | 2048 | 11 | 159.7 | 182.2 | 63.0 | 3.234 | 31.91 | ok |
| huginn | LCSH(DSpark) (0.90) | 2048 | 12 | — | — | — | — | — | configured_kv_capacity_limit |
| huginn | LCSH(DSpark) (0.90) | 4096 | 1 | 23.2 | 23.2 | 15.8 | 2.491 | 21.30 | ok |
| huginn | LCSH(DSpark) (0.90) | 4096 | 2 | 38.5 | 39.4 | 21.5 | 2.663 | 23.76 | ok |
| huginn | LCSH(DSpark) (0.90) | 4096 | 4 | 58.8 | 64.5 | 26.6 | 2.599 | 22.84 | ok |
| ouro | AR (0.90) | 2048 | 1 | 36.6 | 36.6 | 30.5 | 1.000 | — | ok |
| ouro | AR (0.90) | 2048 | 2 | 68.2 | 69.9 | 46.1 | 1.000 | — | ok |
| ouro | AR (0.90) | 2048 | 4 | 117.9 | 122.4 | 68.0 | 1.000 | — | ok |
| ouro | AR (0.90) | 2048 | 8 | 187.9 | 193.8 | 90.8 | 1.000 | — | ok |
| ouro | AR (0.90) | 2048 | 16 | 268.9 | 274.6 | 107.1 | 1.000 | — | ok |
| ouro | AR (0.90) | 2048 | 20 | 294.5 | 299.5 | 110.4 | 1.000 | — | ok |
| ouro | AR (0.90) | 2048 | 21 | — | — | — | — | — | configured_kv_capacity_limit |
| ouro | AR (0.90) | 4096 | 1 | 32.5 | 32.5 | 22.2 | 1.000 | — | ok |
| ouro | AR (0.90) | 4096 | 4 | 96.3 | 99.5 | 39.4 | 1.000 | — | ok |
| ouro | AR (0.90) | 4096 | 8 | 138.0 | 141.3 | 45.6 | 1.000 | — | ok |
| ouro | LCS (0.90) | 2048 | 1 | 128.2 | 128.2 | 73.9 | 3.432 | 81.08 | ok |
| ouro | LCS (0.90) | 2048 | 2 | 222.1 | 223.0 | 99.3 | 3.479 | 82.65 | ok |
| ouro | LCS (0.90) | 2048 | 4 | 290.4 | 336.0 | 110.5 | 3.024 | 67.46 | ok |
| ouro | LCS (0.90) | 2048 | 8 | 458.7 | 519.1 | 127.0 | 3.079 | 69.29 | ok |
| ouro | LCS (0.90) | 2048 | 16 | 603.5 | 668.5 | 132.4 | 3.074 | 69.14 | ok |
| ouro | LCS (0.90) | 2048 | 20 | 675.6 | 740.1 | 137.5 | 3.105 | 70.17 | ok |
| ouro | LCS (0.90) | 2048 | 21 | — | — | — | — | — | configured_kv_capacity_limit |
| ouro | LCS (0.90) | 4096 | 1 | 132.0 | 132.0 | 45.2 | 3.848 | 94.95 | ok |
| ouro | LCS (0.90) | 4096 | 4 | 316.4 | 323.7 | 56.3 | 3.708 | 90.27 | ok |
| ouro | LCS (0.90) | 4096 | 8 | 453.2 | 457.9 | 59.6 | 3.763 | 92.10 | ok |
| ouro | LCSH(DFlash) (0.90) | 2048 | 1 | 182.4 | 182.4 | 89.7 | 5.292 | 61.31 | ok |
| ouro | LCSH(DFlash) (0.90) | 2048 | 2 | 287.0 | 296.5 | 107.1 | 5.292 | 61.31 | ok |
| ouro | LCSH(DFlash) (0.90) | 2048 | 4 | 307.4 | 391.5 | 109.5 | 4.097 | 44.24 | ok |
| ouro | LCSH(DFlash) (0.90) | 2048 | 8 | 476.9 | 571.0 | 127.1 | 4.251 | 46.44 | ok |
| ouro | LCSH(DFlash) (0.90) | 2048 | 16 | 602.2 | 675.8 | 134.9 | 4.164 | 45.20 | ok |
| ouro | LCSH(DFlash) (0.90) | 2048 | 19 | 647.3 | 717.7 | 136.3 | 4.125 | 44.64 | ok |
| ouro | LCSH(DFlash) (0.90) | 2048 | 20 | — | — | — | — | — | configured_kv_capacity_limit |
| ouro | LCSH(DFlash) (0.90) | 4096 | 1 | 202.7 | 202.7 | 51.4 | 6.350 | 76.43 | ok |
| ouro | LCSH(DFlash) (0.90) | 4096 | 4 | 360.8 | 414.2 | 57.5 | 5.184 | 59.77 | ok |
| ouro | LCSH(DFlash) (0.90) | 4096 | 8 | 502.1 | 569.9 | 59.7 | 5.319 | 61.71 | ok |
| ouro | LCSH(DSpark) (0.90) | 2048 | 1 | 189.5 | 189.5 | 92.5 | 5.522 | 64.60 | ok |
| ouro | LCSH(DSpark) (0.90) | 2048 | 2 | 268.4 | 291.1 | 106.9 | 5.184 | 59.77 | ok |
| ouro | LCSH(DSpark) (0.90) | 2048 | 4 | 306.0 | 385.6 | 112.7 | 4.164 | 45.20 | ok |
| ouro | LCSH(DSpark) (0.90) | 2048 | 8 | 455.2 | 553.3 | 124.4 | 4.198 | 45.69 | ok |
| ouro | LCSH(DSpark) (0.90) | 2048 | 16 | 579.0 | 633.0 | 132.8 | 4.113 | 44.48 | ok |
| ouro | LCSH(DSpark) (0.90) | 2048 | 19 | 630.4 | 719.5 | 134.5 | 4.125 | 44.64 | ok |
| ouro | LCSH(DSpark) (0.90) | 2048 | 20 | — | — | — | — | — | configured_kv_capacity_limit |
| ouro | LCSH(DSpark) (0.90) | 4096 | 1 | 212.2 | 212.2 | 51.9 | 6.684 | 81.20 | ok |
| ouro | LCSH(DSpark) (0.90) | 4096 | 4 | 381.8 | 421.7 | 57.5 | 5.522 | 64.60 | ok |
| ouro | LCSH(DSpark) (0.90) | 4096 | 8 | 503.4 | 595.8 | 60.3 | 5.319 | 61.71 | ok |
| raven | AR (0.90) | 2048 | 1 | 33.3 | 33.3 | 29.2 | 1.000 | — | ok |
| raven | AR (0.90) | 2048 | 2 | 64.6 | 66.5 | 46.8 | 1.000 | — | ok |
| raven | AR (0.90) | 2048 | 4 | 122.8 | 128.6 | 77.3 | 1.000 | — | ok |
| raven | AR (0.90) | 2048 | 8 | 225.2 | 235.2 | 109.0 | 1.000 | — | ok |
| raven | AR (0.90) | 2048 | 16 | 397.7 | 413.8 | 142.7 | 1.000 | — | ok |
| raven | AR (0.90) | 2048 | 24 | 547.6 | 568.0 | 163.3 | 1.000 | — | ok |
| raven | AR (0.90) | 2048 | 32 | 664.5 | 686.3 | 168.3 | 1.000 | — | ok |
| raven | AR (0.90) | 2048 | 48 | 842.8 | 865.4 | 182.8 | 1.000 | — | ok |
| raven | AR (0.90) | 2048 | 64 | 864.1 | 879.7 | 182.4 | 1.000 | — | ok |
| raven | AR (0.90) | 2048 | 80 | 1009.5 | 1027.2 | 190.2 | 1.000 | — | ok |
| raven | AR (0.90) | 2048 | 82 | 1010.5 | 1026.8 | 189.6 | 1.000 | — | ok |
| raven | AR (0.90) | 2048 | 83 | — | — | — | — | — | configured_kv_capacity_limit |
| raven | AR (0.90) | 4096 | 1 | 30.8 | 30.8 | 24.3 | 1.000 | — | ok |
| raven | AR (0.90) | 4096 | 4 | 112.0 | 116.9 | 54.1 | 1.000 | — | ok |
| raven | AR (0.90) | 4096 | 8 | 200.5 | 209.0 | 70.9 | 1.000 | — | ok |
| raven | AR (0.90) | 4096 | 16 | 330.8 | 342.0 | 83.8 | 1.000 | — | ok |
| raven | LCS (0.90) | 2048 | 1 | 155.8 | 155.8 | 85.3 | 6.684 | 81.20 | ok |
| raven | LCS (0.90) | 2048 | 2 | 243.9 | 250.5 | 108.3 | 6.273 | 75.32 | ok |
| raven | LCS (0.90) | 2048 | 4 | 369.9 | 427.5 | 123.9 | 5.873 | 69.61 | ok |
| raven | LCS (0.90) | 2048 | 8 | 587.2 | 685.9 | 153.5 | 5.890 | 69.86 | ok |
| raven | LCS (0.90) | 2048 | 16 | 793.6 | 864.4 | 152.2 | 5.873 | 69.61 | ok |
| raven | LCS (0.90) | 2048 | 24 | 974.1 | 1075.2 | 161.8 | 5.907 | 70.10 | ok |
| raven | LCS (0.90) | 2048 | 32 | 1069.9 | 1193.9 | 165.4 | 5.890 | 69.86 | ok |
| raven | LCS (0.90) | 2048 | 33 | 1107.9 | 1208.4 | 162.9 | 5.932 | 70.46 | ok |
| raven | LCS (0.90) | 2048 | 40 | 1158.0 | 1278.7 | 166.3 | 5.832 | 69.03 | ok |
| raven | LCS (0.80) | 2048 | 48 | 1154.1 | 1221.5 | 165.9 | 5.850 | 69.29 | ok |
| raven | LCS (0.90) | 2048 | 48 | 1167.0 | 1220.6 | 166.9 | 5.867 | 69.53 | ok |
| raven | LCS (0.90) | 2048 | 56 | 1243.6 | 1289.0 | 167.0 | 5.875 | 69.65 | ok |
| raven | LCS (0.80) | 2048 | 64 | 1222.2 | 1241.2 | 167.4 | 5.843 | 69.19 | ok |
| raven | LCS (0.90) | 2048 | 64 | 1220.6 | 1221.1 | 166.1 | 5.854 | 69.34 | ok |
| raven | LCS (0.90) | 2048 | 65 | — | — | — | — | — | cuda_oom |
| raven | LCS (0.90) | 2048 | 66 | — | — | — | — | — | cuda_oom |
| raven | LCS (0.90) | 2048 | 68 | — | — | — | — | — | cuda_oom |
| raven | LCS (0.80) | 2048 | 72 | 1242.6 | 1179.7 | 168.7 | 5.835 | 69.08 | ok |
| raven | LCS (0.90) | 2048 | 72 | — | — | — | — | — | cuda_oom |
| raven | LCS (0.80) | 2048 | 73 | — | — | — | — | — | configured_kv_capacity_limit |
| raven | LCS (0.80) | 2048 | 74 | — | — | — | — | — | configured_kv_capacity_limit |
| raven | LCS (0.80) | 2048 | 76 | — | — | — | — | — | configured_kv_capacity_limit |
| raven | LCS (0.80) | 2048 | 80 | — | — | — | — | — | configured_kv_capacity_limit |
| raven | LCS (0.90) | 4096 | 1 | 117.3 | 117.3 | 53.6 | 5.292 | 61.31 | ok |
| raven | LCS (0.90) | 4096 | 4 | 292.5 | 306.2 | 72.6 | 4.815 | 54.50 | ok |
| raven | LCS (0.90) | 4096 | 8 | 445.5 | 466.1 | 78.3 | 4.850 | 55.00 | ok |
| raven | LCS (0.90) | 4096 | 16 | 554.9 | 585.1 | 79.8 | 4.881 | 55.45 | ok |
| raven | LCSH(DFlash) (0.90) | 2048 | 1 | 152.6 | 152.6 | 85.7 | 6.684 | 81.20 | ok |
| raven | LCSH(DFlash) (0.90) | 2048 | 2 | 240.0 | 242.8 | 106.3 | 6.431 | 77.59 | ok |
| raven | LCSH(DFlash) (0.90) | 2048 | 4 | 365.3 | 407.6 | 127.8 | 5.942 | 70.60 | ok |
| raven | LCSH(DFlash) (0.90) | 2048 | 8 | 563.7 | 628.8 | 144.2 | 5.942 | 70.59 | ok |
| raven | LCSH(DFlash) (0.90) | 2048 | 16 | 725.6 | 786.2 | 151.9 | 5.907 | 70.10 | ok |
| raven | LCSH(DFlash) (0.90) | 2048 | 24 | 897.5 | 948.2 | 158.3 | 5.901 | 70.02 | ok |
| raven | LCSH(DFlash) (0.90) | 2048 | 32 | 988.0 | 1035.6 | 165.9 | 5.865 | 69.50 | ok |
| raven | LCSH(DFlash) (0.90) | 2048 | 33 | 1002.0 | 1050.5 | 161.1 | 5.903 | 70.04 | ok |
| raven | LCSH(DFlash) (0.90) | 2048 | 40 | 1055.5 | 1103.8 | 166.4 | 5.843 | 69.18 | ok |
| raven | LCSH(DFlash) (0.80) | 2048 | 48 | 1056.2 | 1047.8 | 165.4 | 5.822 | 68.89 | ok |
| raven | LCSH(DFlash) (0.90) | 2048 | 48 | 1047.4 | 1038.1 | 160.8 | 5.817 | 68.81 | ok |
| raven | LCSH(DFlash) (0.90) | 2048 | 56 | 1114.4 | 1104.0 | 167.3 | 5.813 | 68.76 | ok |
| raven | LCSH(DFlash) (0.90) | 2048 | 60 | 1120.9 | 1090.2 | 170.6 | 5.817 | 68.81 | ok |
| raven | LCSH(DFlash) (0.90) | 2048 | 62 | 1125.2 | 1080.6 | 169.7 | 5.841 | 69.16 | ok |
| raven | LCSH(DFlash) (0.90) | 2048 | 63 | — | — | — | — | — | cuda_oom |
| raven | LCSH(DFlash) (0.80) | 2048 | 64 | 1122.0 | 1087.2 | 166.2 | 5.814 | 68.77 | ok |
| raven | LCSH(DFlash) (0.90) | 2048 | 64 | — | — | — | — | — | cuda_oom |
| raven | LCSH(DFlash) (0.80) | 2048 | 69 | 1161.9 | 1051.2 | 165.4 | 5.840 | 69.14 | ok |
| raven | LCSH(DFlash) (0.80) | 2048 | 70 | — | — | — | — | — | configured_kv_capacity_limit |
| raven | LCSH(DFlash) (0.80) | 2048 | 80 | — | — | — | — | — | configured_kv_capacity_limit |
| raven | LCSH(DFlash) (0.90) | 4096 | 1 | 111.1 | 111.1 | 51.1 | 5.186 | 59.80 | ok |
| raven | LCSH(DFlash) (0.90) | 4096 | 4 | 275.9 | 283.7 | 70.4 | 4.815 | 54.50 | ok |
| raven | LCSH(DFlash) (0.90) | 4096 | 8 | 395.7 | 419.7 | 76.0 | 4.781 | 54.02 | ok |
| raven | LCSH(DFlash) (0.90) | 4096 | 16 | 511.3 | 532.4 | 80.4 | 4.918 | 55.97 | ok |
| raven | LCSH(DSpark) (0.90) | 2048 | 1 | 152.0 | 152.0 | 83.7 | 6.684 | 81.20 | ok |
| raven | LCSH(DSpark) (0.90) | 2048 | 2 | 239.3 | 242.0 | 105.2 | 6.431 | 77.59 | ok |
| raven | LCSH(DSpark) (0.90) | 2048 | 4 | 358.9 | 402.4 | 123.2 | 5.942 | 70.60 | ok |
| raven | LCSH(DSpark) (0.90) | 2048 | 8 | 568.6 | 634.7 | 141.9 | 6.012 | 71.60 | ok |
| raven | LCSH(DSpark) (0.90) | 2048 | 16 | 736.0 | 798.4 | 147.0 | 5.994 | 71.34 | ok |
| raven | LCSH(DSpark) (0.90) | 2048 | 24 | 905.0 | 977.7 | 153.3 | 5.953 | 70.76 | ok |
| raven | LCSH(DSpark) (0.90) | 2048 | 32 | 1006.7 | 1090.3 | 162.5 | 5.955 | 70.78 | ok |
| raven | LCSH(DSpark) (0.90) | 2048 | 33 | 1014.8 | 1085.2 | 155.0 | 5.975 | 71.07 | ok |
| raven | LCSH(DSpark) (0.90) | 2048 | 40 | 1072.9 | 1157.1 | 163.7 | 5.901 | 70.01 | ok |
| raven | LCSH(DSpark) (0.80) | 2048 | 48 | 1060.7 | 1091.6 | 167.3 | 5.864 | 69.49 | ok |
| raven | LCSH(DSpark) (0.90) | 2048 | 48 | 1062.3 | 1096.9 | 165.7 | 5.873 | 69.61 | ok |
| raven | LCSH(DSpark) (0.90) | 2048 | 56 | 1130.5 | 1152.3 | 163.3 | 5.851 | 69.30 | ok |
| raven | LCSH(DSpark) (0.90) | 2048 | 60 | 1145.6 | 1144.9 | 165.3 | 5.902 | 70.03 | ok |
| raven | LCSH(DSpark) (0.90) | 2048 | 62 | 1140.4 | 1099.9 | 165.1 | 5.905 | 70.07 | ok |
| raven | LCSH(DSpark) (0.90) | 2048 | 63 | — | — | — | — | — | cuda_oom |
| raven | LCSH(DSpark) (0.80) | 2048 | 64 | 1136.5 | 1108.8 | 161.4 | 5.879 | 69.70 | ok |
| raven | LCSH(DSpark) (0.90) | 2048 | 64 | — | — | — | — | — | cuda_oom |
| raven | LCSH(DSpark) (0.80) | 2048 | 69 | 1193.9 | 1087.4 | 172.6 | 5.899 | 69.99 | ok |
| raven | LCSH(DSpark) (0.80) | 2048 | 70 | — | — | — | — | — | configured_kv_capacity_limit |
| raven | LCSH(DSpark) (0.80) | 2048 | 80 | — | — | — | — | — | configured_kv_capacity_limit |
| raven | LCSH(DSpark) (0.90) | 4096 | 1 | 110.5 | 110.5 | 50.4 | 5.186 | 59.80 | ok |
| raven | LCSH(DSpark) (0.90) | 4096 | 4 | 275.1 | 284.2 | 71.7 | 4.861 | 55.16 | ok |
| raven | LCSH(DSpark) (0.90) | 4096 | 8 | 395.2 | 417.8 | 77.7 | 4.804 | 54.34 | ok |
| raven | LCSH(DSpark) (0.90) | 4096 | 16 | 504.3 | 526.3 | 80.4 | 4.882 | 55.46 | ok |

## 2K容量与峰值（主矩阵0.90预算）

| 模型 | 方法 | 最大成功B | 紧邻失败B/类型 | 最高整批tok/s（B） | 最高live-B tok/s（B） |
|---|---|---:|---|---:|---:|
| ouro | AR | 20 | 21/configured_kv_capacity_limit | 294.5（20） | 299.5（20） |
| ouro | LCS | 20 | 21/configured_kv_capacity_limit | 675.6（20） | 740.1（20） |
| ouro | LCSH(DFlash) | 19 | 20/configured_kv_capacity_limit | 647.3（19） | 717.7（19） |
| ouro | LCSH(DSpark) | 19 | 20/configured_kv_capacity_limit | 630.4（19） | 719.5（19） |
| raven | AR | 82 | 83/configured_kv_capacity_limit | 1010.5（82） | 1027.2（80） |
| raven | LCS | 64 | 65/cuda_oom | 1243.6（56） | 1289.0（56） |
| raven | LCSH(DFlash) | 62 | 63/cuda_oom | 1125.2（62） | 1104.0（56） |
| raven | LCSH(DSpark) | 62 | 63/cuda_oom | 1145.6（60） | 1157.1（40） |
| huginn | AR | 11 | 12/configured_kv_capacity_limit | 80.9（11） | 82.3（11） |
| huginn | LCS | 11 | 12/configured_kv_capacity_limit | 169.2（11） | 189.4（11） |
| huginn | LCSH(DFlash) | 11 | 12/configured_kv_capacity_limit | 160.2（11） | 182.6（11） |
| huginn | LCSH(DSpark) | 11 | 12/configured_kv_capacity_limit | 159.7（11） | 182.2（11） |

### Raven图捕获余量补测（0.80预算）

降低KV池预算为phase图留空间，target深度与KV正确性策略不变。保留0.90原始失败；下表是独立配置；额外二分补测确认了相邻成功/失败边界，仍不把未测的每个整数点当成吞吐样本。

| 方法 | 最大已测成功B | 首个已测失败B/类型 | 整批峰值tok/s（B） | live-B峰值tok/s（B） |
|---|---:|---|---:|---:|
| LCS | 72 | [(73, 'configured_kv_capacity_limit')] | 1242.6（72） | 1241.2（64） |
| LCSH(DFlash) | 69 | [(70, 'configured_kv_capacity_limit')] | 1161.9（69） | 1087.2（64） |
| LCSH(DSpark) | 69 | [(70, 'configured_kv_capacity_limit')] | 1193.9（69） | 1108.8（64） |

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

- 原生AR的融合层和完整深度图保留，本轮没有修改Raven/Huginn原生模型算子或启用invariant。配对AR实测见上表。
- Ouro Hybrid的phase0 early pivot和完整head/context复用提高了接受长度；DFlash与DSpark的收益取决于B和上下文。B16仍未稳定显著快于LCS，不能称达到全部吞吐目标。
- R32的合并K加载、独立tail块和精简中间logits已实现。Raven高并发吞吐与图容量有改善；Huginn关键点收益很小，未达到独立版B1目标。接受长度差异也包含stream初态与固定初态、服务停止口径的差异，不能仅归因于一个内核。
- Huginn完整target KV本身大；旧单进程混载无关融合权重额外占显存。当前干净进程的KV容量拒绝、图初始化CUDA OOM分别保留，不能互换标签。引擎先拒绝准入时不继续制造无效大B OOM。
- 当前已验证TP1、BF16、Triton、page1、禁用radix/overlap的greedy服务及mixed-depth连续到达。未完成采样分布/困惑度、通用多TP Hybrid或长期SLA验收。
- 未修改保护实验目录、SpecForge、LoopCache-official或原权重；没有diffusion重训或正式loopspec分支晋升。

## 证据与复现

- evidence/supervision4/audit.json：最终一致性审计；evidence/supervision4/completion-state.json：GPU释放记录。
- sglang-results.csv：完整精简表；evidence/supervision4/matrix-progress.json：重复值、精确启动命令/提交/权重、容量和错误索引。
- evidence/supervision4/quality-complete.json：strict/边界/停止证据、完整质量prompt IDs与模板、CDB和phase profile。
- evidence/standalone三份JSON：原始六方法结果，OOM和Gate原样保留（包括Ouro Floodgate的63/64）。
- 远端原始输出IDs/流式事件/日志在 /homes/ruoxi07/lcs-lcsh-20261202/e45 至 e46，逐点绝对路径见CSV/JSON。
- 远端源码 /homes/ruoxi07/repo/sglang-lcsv2-bf16/python；解释器 /homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/venv/bin/python。
