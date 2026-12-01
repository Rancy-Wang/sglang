# LCS-v2 BF16：第10轮阶段报告

**状态：未通过验收。** 已实现原生四Tick worker、Paged MQ attention、dec2、延迟提交、采样拒绝和TP2整周期CUDA Graph；greedy/采样接受长度、Host开销及完整logits一致性尚未全部达标。不存在可交付的已验收LCS五系统速度结论。当前代码提交为 `4570aab2aa96008970d8ce0fb013fc2a64b59395`，开发/验证预算已用10/10；本报告不是正式分支晋升批准。

## 实现与边界

- `python/sglang/srt/speculative/lcs_v2_worker.py`：复用原生recurrent scheduler进行请求接纳、prefill、流式输出与结束；全部活跃decode请求共享一个四Tick cycle。GPU常驻请求bank，周期末发布实际接受长度。
- `python/sglang/srt/speculative/lcs_v2/runtime.py`：Tick0为B×4，其余为B×5；每Tick48层，完整R4。target独立延续hidden；draft重新从embedding开始，不能把carried draft state交给target。Tick1/2 refinement与pivot，最后严格验证后一次批量提交四depth KV。
- `python/sglang/srt/layers/attention/lcs_v2.py`：req_to_token分页映射，MQ1/4/5，BM16/BN32、Split-K，融合prefix LSE和异构尾窗。仅前两层draft读KV0，其余共享KVut；权重、hidden和所有KV均BF16，无KV量化。FP32累加/softmax/lm-head输出沿用配对数值配置。
- `python/sglang/srt/speculative/lcs_v2/sampling.py`：实际q所有权、标准拒绝/正残差抽样、最大耦合refinement；greedy历史token后缀复用不用于sampling。
- `python/sglang/srt/speculative/lcs_v2/linear.py`：小M invariant GEMM，沿用基线K累加顺序；prefill维持原实现。120组模型形状与bias/graph mutation逐bit核验。
- 本轮将四个静态Tick区域录入一个完整cycle graph，并打包结果、批量future-length发布。在线替换权重需要重启，以避免派生embedding缓存失效。

当前支持边界为Ouro R4/48层、CUDA、BF16、triton attention、page_size=1、禁用radix/overlap。拒绝尚未支持的penalty、grammar、logit_bias等请求，不能声称通用SGLang所有特性已覆盖。标准启动脚本见 [launch_lcs_bf16.sh](launch_lcs_bf16.sh)，评测入口见 [run_service.py](run_service.py)。

## 第10轮已确认结果

| 核验 | 结果 | 判定 |
|---|---|---|
| MQ1/4/5对FP32参考 | 最大误差0.007560 / 0.008980 / 0.009228 | 通过<0.01 |
| 生命周期与完整周期graph | eager/graph、greedy/sampling、padding、owner重用、EOS、提交 | 通过合成oracle |
| 拒绝采样统计 | 单步max误差0.001605；3/5-token联合分布0.001040/0.000915，样本各131072 | 通过所测分布；不是任意分布的数学证明 |
| small-M GEMM | 120组逐bit相同；bias/graph mutation通过 | 通过 |
| A12 greedy γ，BS1/8 | 3.097561 / 3.001477 | 均未达3.1 |
| A12 sampling γ，BS1/8 | 3.298701 / 2.975110 | BS8未达3.0 |
| A12 BS8 Host，TP0/1中位 | 0.357449 / 0.337523 ms | 未达0.2 ms |
| 常规greedy完整128 IDs相等 | A12 BS1=2/2，BS8=9/16；A10 BS1=2/2，BS8=8/16 | BS8逐token不相同；须另看同前缀并列审计 |

Host区间包含完整worker prepare、graph launch、结果发布，仅扣除显式CUDA completion等待；诊断日志写入在计时之外。未开启PyTorch Profiler。A12 BS8每rank38个满BS周期，TP0/1均值0.357334/0.341199ms，最大0.381028/0.375328ms。较第9轮A10约0.67–0.70ms有改善，但跨主机数字不作为精确加速比；A10本轮同卡中位0.380020/0.377120ms也未达门槛。

第10轮同前缀teacher-forcing审计：BS1的254个位置无argmax分叉；BS8的2032个位置11处分叉，均在AR候选logprob差的一BF16 ULP内，非并列分叉0。ULP按LCS target logit幅值计算。完整logits非bit-exact：共同top4相对AR winner中心化差异最大BS1=0.326907、BS8=3.231028，不能把argmax结论替代用户要求的logits一致。强制发布AR token的审计不计入正常生成、γ或吞吐。采样18条均128tokens，tokenizer解码非空、无Unicode替换字符，抽查为正常数学推理文本；日志未见NaN报错，但未记录模型每一层所有张量的有限性。

## 第10轮Profiler拆解

A12原物理GPU4/5，输入2048，BS8/16各先64token预热再128token诊断。仅统计TP0 CPU `recurrent::lcs_v2.cycle`完整区间内启动的GPU kernels，排除prefill；不将GPU annotation重复区间再计一遍。周期计数与recurrent JSONL一致。因服务接纳/退出期间包含部分BS，此表为整个诊断请求组的kernel构成，不能充当稳定满BS吞吐。

| 请求组BS | 周期数 | GEMM | Paged MQ | Tail merge | AllReduce | RMSNorm | 其他 |
|---|---|---|---|---|---|---|---|
| 8 | 71 | 42.68% | 34.97% | 2.01% | 4.12% | 6.23% | 9.99% |
| 16 | 109 | 44.07% | 35.70% | 1.88% | 3.93% | 5.50% | 8.91% |

BS8/16累计kernel时间3124.64/5527.67ms；累计时间不是wall latency，不能直接从此反推E2E吞吐。Paged MQ仍占约35%，兼容AR的BF16 QK舍入残差有额外计算成本；GEMM占约43–44%。下一阶段先核实数值路径再优化这两项。Tail merge约2%、AllReduce约4%，当前证据不支持把它们当作主要瓶颈。

启用Profiler时，BS8两rank prepare中位0.154/0.158ms、publish中位0.448/0.449ms；这些数字包含Profiler扰动，不能替代独立Host gate。未启用Profiler的实际控制开销及门槛失败见上表。BS16 TP1 recurrent JSONL导出为空，保留为不完整证据；GPU拆解只使用完整TP0 trace，不假定TP1相同。全量摘要含kernel次数/累计时间、CUDA API、CPU均值/中位/最大值，见 [profile-breakdown.json](evidence/r10/a12/profile-breakdown.json)。

## 五系统对齐状态表

下表为A12同一对GPU4/5、TP2、Lin2048/4096、Lout512、ignore_eos、greedy、每cell完整512预热+3次测量的decode tok/s。四基线引用任务1已冻结证据，不重新估算。**LCS尚未满足前置正确性/γ门槛，未执行正式矩阵；128-token功能测试及原型吞吐不得填入此表。**

| Lin | BS | AR | DFlash | LoopCache | LoopSpec_fixed | LCS-v2 BF16 |
|---|---|---|---|---|---|---|
| 2048 | 1 | 20.09 | 23.28 | 49.13 | 53.31 | 未执行 |
| 2048 | 2 | 38.18 | 38.60 | 88.10 | 90.72 | 未执行 |
| 2048 | 4 | 71.11 | 76.07 | 172.61 | 146.35 | 未执行 |
| 2048 | 8 | 131.04 | 130.89 | 269.65 | 201.27 | 未执行 |
| 2048 | 16 | 228.60 | 237.76 | 415.58 | 285.09 | 未执行 |
| 2048 | 32 | 373.35 | invalid_decode_barrier | 532.61 | 350.64 | 未执行 |
| 4096 | 1 | 18.80 | 19.10 | 50.34 | 51.77 | 未执行 |
| 4096 | 2 | 35.42 | 24.69 | 90.13 | 79.26 | 未执行 |
| 4096 | 4 | 65.64 | 50.06 | 164.34 | 126.55 | 未执行 |
| 4096 | 8 | 115.00 | 87.72 | 244.82 | 166.76 | 未执行 |
| 4096 | 16 | 189.22 | 158.73 | 362.77 | 219.50 | 未执行 |
| 4096 | 32 | kv_pool_oom | invalid_decode_barrier | invalid_decode_barrier | kv_pool_oom | 未执行 |

`kv_pool_oom`为容量失败；`invalid_decode_barrier`表示不能以该结果证明完整目标BS并行吞吐。43个有效基线点及其prefill/admission、decode、E2E、token数、显存和三次原始测量见 [任务1结果](../2026-12-01-gpu-metadata/results.json) 与 [任务1报告](../2026-12-01-gpu-metadata/report.md)。当前不存在LCS的1.7–2.4×实测验收结论。

数值配置与任务1相同：invariant GEMM、BF16权重/hidden/KV、FP32 lm-head输出。LoopCache官方环境与原生SGLang环境不同，沿用任务1的明确边界；DFlash/LoopCache没有证明与AR逐token相同。完整prompt IDs/Thinking模板沿用任务1inputs.json，两阶段已核对完全一致；源checkpoint未修改。

## 复现与证据

- 本地独立worktree：`/Users/x.puppet/.codex/worktrees/lcsv2-bf16/sglang`。
- A10/A12共享、仅本任务使用的clone：`/homes/ruoxi07/repo/sglang-lcsv2-bf16`；Git通过`loopspec-test`同步。未修改`~/repo/sglang`或正式`loopspec`分支。
- A10功能GPU0/1；A12最终配对GPU4/5，UUID `GPU-25a02b46-4353-43fa-acf3-62bedbd98cb6` / `GPU-77884f42-7b1e-cd9f-5040-d63776da5190`。所有运行前检查占用，未终止他人进程。
- 远端任务根：`/homes/ruoxi07/experiments/loopspec/2026-12-01-lcsv2-bf16`。A10 `oracle-r10.json`、`linear-r10.json`、`cycle-r10.json`、`correctness/lcs-r10-host/`；A12在`a12/`下保存`correctness/lcs-r10-host/`、`sampling/lcs-r10/`、`audit/lcs-r10/`、`profile/lcs-r10/`。
- 所有服务目录保存launch.json（完整命令/SHA/环境/卡UUID）、preflight、execution、GPU清理、每请求IDs与事件。小型核验摘要收录 [evidence/r10](evidence/r10)；大型trace保留远端。第一条A10 driver因既有fixture的模型symlink路径字符串不匹配退出1；按原symlink参数重跑，checkpoint本体相同，未改源码/fixture。

## 下一阶段建议（仅提案，尚未实施）

1. 目的：补齐greedy/采样γ、严格数值一致与Host门槛，再做正式配对矩阵，不先承诺速度。
2. 步骤：分离第10轮历史草稿保留与图合并的影响，针对实际拒绝位置统计pivot/chain损失；对sampling保留无损概率所有权证明与联合分布测试；沿同前缀逐层定位剩余数值漂移；将Host逐request结果封装/allocator释放进一步批量化。
3. 范围：LCS runtime/worker/attention及原生recurrent发布接口，补充针对性oracle；不修改AR target、不量化KV、不降总depth。
4. 成功标准：保持原全部门槛及完整12个LCS矩阵cell；OOM点明确失败，不缩小到有利BS。
5. 风险：Host优化破坏output ownership；调高草稿复用引入sampling选择偏差；数值修正抵消TC带宽收益；真实LoopCache吞吐可能高于当前设计。
6. 验证：每候选静态+相关GPU oracle+BS1/8正常生成与同前缀审计；原物理GPU独立Host/Profile；全部正确性门槛后512预热+3轮BS1..32双长度矩阵。需用户明确追加预算后才能开始第11轮。

## 清理与提交状态

本轮audit/profile驱动exit0。A12终检2026-12-01 12:09:06 UTC GPU4/5均0MiB，无compute进程、31544无监听；A10终检12:10:28 UTC GPU0/1均0MiB，无compute进程、31543无监听。SSH持久会话保留，未断开跳板。小型清理快照见evidence/r10；旧轮本地原始副本保存在`/tmp/loopspec-lcsv2-01a23122-raw-evidence/`，远端原始证据保留。
