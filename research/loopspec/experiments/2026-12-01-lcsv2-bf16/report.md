# LCS-v2 BF16：A10最终配对验收报告

**状态：按任务1冻结的客户端wall decode口径及用户调整后的正确性/Host标准，最终验收完成。** 五系统矩阵、贪心/采样γ、1-ULP审计、独立Host统计、Profiler与最终GPU清理均已完成。下表全部来自本次A10同卡实测。

LCS在11个有效组合的decode吞吐全部超过LoopSpec_fixed，倍率为2.086–2.504×；四个BS8/16组合均超过1.7×。对LoopCache的11个有效decode组合为1.259–2.569×。**整请求E2E有5个组合慢于LoopCache，不能宣称整请求全面领先。** 对DFlash的10个有效点，decode为2.771–7.682×；对AR的11个有效点为2.273–6.683×，两者整请求E2E也全部领先。正常生成γ、采样文本、Host统计及1-ULP审计已通过；本结论不等于含prefill的整请求E2E全面优于LoopCache。

## 配置、来源与计时口径

- 同一对A10 NVIDIA A100-SXM4-80GB GPU0/1，TP=2、BF16权重/hidden/所有KV；没有KV Cache量化。物理UUID、NVLink拓扑及驱动见[硬件证据](evidence/final-a10/hardware-provenance.json)。
- Ouro-2.6B-Thinking，完整4次循环×48层。任务1冻结拼接AIME25输入及Thinking模板逐字节复用，[fixture证据](evidence/final-a10/fixture-provenance.json)的SHA256为`063745989431b68df89b157bbf960395f9b814bd50ba169a00abd6d2874b50bf`。
- Lin=2048/4096，Lout=512，BS=1/2/4/8/16/32，greedy、ignore_eos=True，每个组合512-token预热及3次完整512-token测量。KV容量失败和并发计时无效均单独标记，不赋吞吐值。
- LCS被测checkout为`5eae4d46bc27ee68297c27025d53de5fe3694e3e`，`python/sglang`与算法冻结提交`0ab88db247009f4e3813a8ea9057963737dd8a4e`完全相同。AR/DFlash/LoopSpec_fixed采用任务1冻结SGLang实现`55bd66a5b0a3f2021b73a24831d2593417b521d9`；LoopCache官方实现为`e8bb649c260dce7ece85958ce1288b131596c74e`，保留任务1独立环境。
- 默认dec4由用户批准；显式dec2消融仍可用。用户批准1-BF16-ULP argmax等价及Host中位/均值门槛。QK rounding微调已停止。

Decode是全部请求拿到首token后，剩余输出tokens除以客户端wall时间；包含请求退出阶段，既不是GPU kernel-only时间，也不代表始终满BS。整请求E2E是全部输出tokens除以首次提交至最后响应时间，包含接纳与prefill。两种口径分别报告，不互相替代。

## 五系统实测总表

### Decode吞吐（tok/s，三次中位数）

| Lin | BS | AR | DFlash | LoopCache | LoopSpec_fixed | LCS-v2 BF16 |
|---|---|---|---|---|---|---|
| 2048 | 1 | 19.33 | 23.02 | 48.76 | 51.78 | 125.24 |
| 2048 | 2 | 36.99 | 38.22 | 87.65 | 88.47 | 196.36 |
| 2048 | 4 | 68.80 | 75.71 | 172.47 | 144.67 | 330.77 |
| 2048 | 8 | 127.69 | 130.49 | 266.45 | 197.88 | 495.50 |
| 2048 | 16 | 225.01 | 236.79 | 411.30 | 283.61 | 656.21 |
| 2048 | 32 | 368.86 | invalid_decode_barrier | 510.82 | 350.33 | 838.56 |
| 4096 | 1 | 18.14 | 18.93 | 50.00 | 50.61 | 121.21 |
| 4096 | 2 | 34.48 | 24.51 | 89.78 | 76.92 | 188.27 |
| 4096 | 4 | 63.66 | 49.91 | 163.86 | 124.68 | 272.43 |
| 4096 | 8 | 113.93 | 87.43 | 243.13 | 164.19 | 369.76 |
| 4096 | 16 | 187.31 | 158.09 | 360.08 | 217.29 | 453.27 |
| 4096 | 32 | kv_pool_oom | invalid_decode_barrier | invalid_decode_barrier | kv_pool_oom | kv_pool_oom |

### 整请求E2E吞吐（tok/s，三次中位数）

| Lin | BS | AR | DFlash | LoopCache | LoopSpec_fixed | LCS-v2 BF16 |
|---|---|---|---|---|---|---|
| 2048 | 1 | 18.61 | 22.01 | 45.78 | 46.61 | 99.88 |
| 2048 | 2 | 34.36 | 35.49 | 82.78 | 74.71 | 140.15 |
| 2048 | 4 | 60.16 | 65.28 | 159.29 | 111.15 | 195.70 |
| 2048 | 8 | 100.67 | 102.47 | 236.97 | 138.72 | 242.63 |
| 2048 | 16 | 151.64 | 158.33 | 348.65 | 175.24 | 274.08 |
| 2048 | 32 | 207.00 | invalid_decode_barrier | 421.77 | 196.98 | 298.73 |
| 4096 | 1 | 16.88 | 17.54 | 43.98 | 41.96 | 80.60 |
| 4096 | 2 | 30.28 | 22.26 | 80.01 | 58.07 | 106.76 |
| 4096 | 4 | 50.56 | 41.33 | 140.37 | 81.85 | 126.66 |
| 4096 | 8 | 78.02 | 63.63 | 196.31 | 96.53 | 143.34 |
| 4096 | 16 | 106.29 | 94.61 | 271.23 | 112.44 | 155.47 |
| 4096 | 32 | kv_pool_oom | invalid_decode_barrier | invalid_decode_barrier | kv_pool_oom | kv_pool_oom |

![A10五系统配对吞吐](evidence/final-a10/comparison/throughput.png)

[完整比较数据](evidence/final-a10/comparison/comparison.json)包含三次范围、TTFT/TPOT/显存及每系统启动来源；误差棒为min/max，不是置信区间。[四基线原始审计](evidence/final-a10/paired-baselines-audited.json)覆盖48个cell；加上LCS，共60个cell，其中54个有效、3个KV OOM、3个计时无效。旧`paired-baselines.json`仅为保留的旧审计器输出，不能用于最终结论。

`kv_pool_oom`为真实KV容量边界；`invalid_decode_barrier`表示请求在全体首token计时屏障前完成，不能证明所要求的完整BS吞吐。LCS有效cell的282条正式请求共144384输出tokens，均完整512tokens；[原始SSE独立重算](evidence/final-a10/lcs/raw-measurement-audit.json)与保存的decode/E2E一致。

整请求E2E落后LoopCache的点为2048/BS16、32与4096/BS4、8、16。它们的LCS TPOT均更低，但TTFT明显更高，例如4096/BS16为33731.83ms对7496.22ms。TTFT含接纳与prefill，不能仅凭该数值归因到具体GPU kernel；逐点原始中位数见[延迟分解](evidence/final-a10/loopcache-latency-diagnosis.json)。

## 正确性与Host验收

A10最终正常生成的贪心/采样γ及独立Host统计均达到用户认可的门槛；同前缀1-ULP审计已完成。每个BS运行两轮，BS1为2条请求、BS8为16条请求，每条128tokens。γ采用TP0实际发布decode tokens/周期，排除prefill首token；不重复计入TP1，也不计teacher-forcing审计。

| 检查 | BS1 | BS8 | 结果 |
|---|---|---|---|
| 贪心γ≥3.1 | 254/78 = 3.256410 | 2032/654 = 3.107034 | 通过 |
| T=1、top-p=.7，γ≥3.0 | 254/79 = 3.215190 | 2032/667 = 3.046477 | 通过 |
| 128-token完整输出 | 2/2 | 16/16 | 两种模式均通过 |
| 同前缀AR 1-ULP argmax | 254位置，0分叉 | 2032位置，6处ULP内分叉 | ULP外分叉0/0，通过 |

[功能统计](evidence/final-a10/functional-final-a10-r31b.json)与[原始输出/启动来源](evidence/final-a10/functional-provenance-final-a10-r31b.json)均已保存。18条采样输出token ID均在词表内，解码非空、无Unicode替换字符，人工阅读预览为正常数学推理文本；[文本检查](evidence/final-a10/sampling-text-final-a10-r31b.json)中日志NaN/Inf匹配为0。该日志扫描不等于监控模型每层全部激活。

Host未开启Profiler或logit tracing，统计保留全部380个rank周期，包括首次请求、服务预热与过渡batch。完整worker控制区间仅扣除显式GPU完成等待；外层scheduler不在该计时区间。

| 活跃BS / rank | 样本数 | 中位ms | 均值ms | 最大ms |
|---|---|---|---|---|
| 1 / TP0 | 100 | 0.174685 | 0.187312 | 0.500051 |
| 1 / TP1 | 100 | 0.180440 | 0.187069 | 0.332800 |
| 8 / TP0 | 67 | 0.186521 | 0.188663 | 0.291440 |
| 8 / TP1 | 67 | 0.188950 | 0.190586 | 0.304429 |
| 全部周期 / 两rank | 380 | 0.184595 | 0.191821 | 0.500051 |

全部周期及BS1/8各rank的中位/均值均<0.2ms，但不是每个周期都低于0.2ms：最大0.500051ms。过渡batch的BS2/3/4/6合并中位和均值超过0.2ms，BS5中位0.201300ms；这些样本未删去，完整分组统计保留在JSON中，不能宣称所有活跃BS分组都通过。

最终算子源码未变，沿用[R27单算子核验](evidence/r27/oracle-r27.json)：MQ1/4/5对FP32参考max_err分别0.007560/0.008980/0.009228，均<0.01，分页延迟提交与Graph长度变化通过。[R31完整周期与联合分布oracle](evidence/r31-precheck/cycle-final-r31.json)覆盖eager/Graph、greedy/sampling、EOS、padding、owner重用和采样联合分布。有限统计检查不能证明任意分布。原始完整logits非bit-exact；用户批准的是AR自身BF16幅值下的一ULP argmax等价，teacher-forcing审计不计入γ或吞吐。

[最终原始AR top4同前缀审计](evidence/final-a10/target-audit-final-a10-r31b.json)覆盖254/2032个decode位置，无AR winner丢出LCS top4的情况；BS8的6处argmax分叉，其AR原始gap均小于AR自身一BF16 ULP。共同top4中心化差最大为1.659234/3.359610，不能把argmax等价解释为完整logits一致。审计明确teacher forcing并与正常生成、γ和速度测量分离；[两侧来源与清理](evidence/final-a10/audit-provenance-final-a10-r31b.json)保留被测SHA和命令。

## 实现与支持边界

- `lcs_v2_worker.py`保留原生scheduler活跃batch，全局锁步四Tick，GPU常驻请求状态和紧凑结果发布，消除跨深度lane管理。
- `lcs_v2/runtime.py`的Tick0为B×4，Tick1/2/3为B×5，每Tick完整48层。target独立延续hidden，draft从embedding开始；Tick1/2执行handoff和interior pivot，精确验证与EOS/剩余长度裁剪后批量提交四depth KV。
- `kernels/ops/attention/lcs_v2.py`通过req_to_token读取BF16分页主池，MQ1/4/5、BM16/BN32、自适应Split-K，单核融合prefix splits与异构尾窗/LSE。默认前4层spec读KV0，其余44层共享KVut；保留dec2配置。verify QK保留AR舍入兼容计算，不能等同于只做一次Tensor-Core QK的理想原型。
- `sampling.py`保存实际q，执行标准接受/正残差拒绝采样与最大耦合refinement；只保留根仍有效的当前草稿链。FP32 softmax/lm-head及FP64概率累加不属于KV量化。
- 全部四Tick录入完整cycle CUDA Graph，TP2 AllReduce在图内，采样uniform每周期轻量同步。小M invariant GEMM与原生AR累加顺序对齐；prefill保持原实现。

支持Ouro R4/48层、CUDA、BF16、triton、page_size=1、禁用radix/overlap的本次冻结配置。不支持的penalty、grammar、logit_bias等请求显式拒绝。在线替换权重后需重启派生缓存；没有宣称覆盖全部SGLang模型或功能。

## Profiler拆解

A10同一对GPU、相同被测SHA，Lin2048，BS8/16各64-token预热+128-token诊断。四份TP0/TP1 trace完整，通过CPU cycle launch与CUPTI correlation筛选decode，逐周期断言dec4的204个MQ stage1，排除prefill及重复GPU annotation。包含请求接纳/退出的部分batch，不能把累计kernel时间当稳定满BS的wall latency，也不能用Profiler CPU计时替代独立Host门槛。

| BS | rank | 周期数 | 累计kernel ms | GEMM | Paged MQ | Tail merge | AllReduce | RMSNorm | 其他 |
|---|---|---|---|---|---|---|---|---|---|
| 8 | TP0 | 54 | 2153.92 | 38.51% | 36.43% | 2.30% | 4.62% | 6.93% | 11.20% |
| 8 | TP1 | 54 | 2151.57 | 39.09% | 36.50% | 2.32% | 3.91% | 6.97% | 11.21% |
| 16 | TP0 | 64 | 3319.29 | 33.08% | 46.01% | 2.00% | 4.23% | 5.51% | 9.16% |
| 16 | TP1 | 64 | 3317.18 | 33.45% | 46.16% | 2.01% | 3.70% | 5.51% | 9.16% |

主要GPU成本为Paged MQ与GEMM，尤其BS16的前缀注意力约46%。Tail merge约2%，AllReduce约3.7–4.6%，当前证据不支持把后两者当作首要瓶颈。用户要求停止的QK rounding微调未再继续。

完整Kernel / Overlap Opportunity / Fuse Opportunity三表见[BS8 TP0](evidence/final-a10/profile/b8-tp0/triage.txt)和[BS16 TP0](evidence/final-a10/profile/b16-tp0/triage.txt)，由仓库`llm-torch-profiler-analysis`统一工具生成。Graph内Python位置均为unresolved/cudaGraphLaunch；没有额外运行graph-off映射，因此不猜测源码归因。两组Overlap表均无超过1%报告阈值的可归因项，Fuse表均未匹配到中等置信度且有源码证据的融合机会；这不表示不存在优化空间。

[双rank汇总](evidence/final-a10/profile/profile-summary.json)保留精确计数和CPU诊断明细；[trace清单与SHA256](evidence/final-a10/profile/provenance.json)同时记录原始和筛选后文件，原始trace未改写。完整文件位于远端`a10-final/profile/lcs-final-a10-r31b/`，筛选结果位于`a10-final/profile-analysis/`。

## 复现、交付与清理

启动入口：[launch_lcs_bf16.sh](launch_lcs_bf16.sh)。本次完整环境变量、模型/草稿路径及suite命令见[实际调用记录](evidence/final-a10/suite-invocation.json)，使用任务1已有venv/CUDA兼容环境。完整验收入口：[run_final_pair.py](run_final_pair.py)，每阶段固定源码SHA和GPU UUID，并检查卡占用；矩阵通过[run_service.py](run_service.py)设置与任务1相同的批量接纳配置。五系统报告/图分别由[compare_five_systems.py](compare_five_systems.py)和[plot_five_systems.py](plot_five_systems.py)从原始结果生成。

远端独立worktree为`/homes/ruoxi07/repo/sglang-lcsv2-bf16`；未修改`~/repo/sglang`或正式`loopspec`分支。最终证据根为`/homes/ruoxi07/experiments/loopspec/2026-12-01-lcsv2-bf16/a10-final`，attempt为`final-a10-r31b`；各服务目录保留启动参数、SHA、环境、preflight、execution、每请求IDs/SSE及gpu-after，完整trace留远端。

所有测量服务均已结束。最终驱动退出0；2026-12-01 18:11:58 UTC核实A10 GPU0/1均0MiB、无计算进程、31544端口无监听，见[最终清理](evidence/final-a10/final-gpu-cleanup.json)。逐项结论见[验收清单](acceptance-audit.md)与[机器可读证据核对](evidence/final-a10/completion-audit.json)。开发轮次和失败候选保留在[历史报告](development-history.md)及[任务记录](record.md)，不用于填补最终数据。
