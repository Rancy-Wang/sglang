# SpecVQ / SpecVQ+ 大 batch 变慢诊断

2026-11-30；生产代码 60b1a27ba，运行 checkout 6b443af46（python 目录一致）。本次为既有候选的源码审计、日志分析和 profiling，没有修改生产代码，累计候选仍 13/13。

**已经证实：当前压缩 attention 的执行时间高于 LoopSpec 的 BF16 attention；lane 展开后的 batch 超出了 SpecVQ+ 已优化路径的覆盖范围。缓存容量下降并没有直接转化为更快的 attention。历史 BS8 表接近两倍的整体降速，不能全部归因于下面的 kernel 时间。**

## 原始服务结果与可排除的解释

主表为每个 BS 前 BS 题、正常 EOS、最多新增 32768、TP2/DP1、decode CUDA Graph。只统计所有请求至少产生 2 token 到第一条请求最终 token 的满并发区间，排除 prefill 和并发下降长尾。

| BS | BF16 tok/s | LoopSpec tok/s | SpecVQ tok/s | SpecVQ+ tok/s |
| --- | ---: | ---: | ---: | ---: |
| 1 | 49.63 | 100.88 | 90.04 | 85.58 |
| 2 | 96.87 | 148.00 | 141.75 | 134.61 |
| 4 | 185.55 | 201.84 | 199.54 | 174.63 |
| 8 | 290.76 | 303.20 | 142.87 | 152.42 |

不是所有 batch 都低于 BF16：BS1/2 仍加速，BS4 仅 SpecVQ+ 低于 BF16，明显回退在 BS8。BS8 的原始 LoopSpec 本来只有 1.043× 的服务吞吐收益，额外开销很容易吃掉这一小段收益。

BS8 首批完整输出的 accepted/tested 分别为 95.695%、95.473%、95.429%；cycles/verified 为 1.1295、1.1360、1.1375。接受率变化不足以解释两倍差距。分析跳过 server 两条 8-token warmup，核对 verified 数等于输出数减去每条的首 token。完整批次的接受率不冒充满并发区间的精确接受率。

由首个完成请求的 cycle 数估算，旧表满并发墙钟约为 20.74 / 43.61 / 42.46 ms/cycle。它包含 host 和服务等待，并非 CUDA kernel 时间。不同方法 EOS 时间不同，统计的上下文分布也不同。

## 同卡对 profile：A12 GPU5/7

三方法顺序运行、同一 A100-SXM4-80GB 卡对、TP2。原 AIME25 前8题的完整 input IDs 与正式输入逐项一致，长度为 59/187/141/83/110/105/174/148。每题新增1024用于限定诊断长度，所有24条均完成1024、client exit0，无 retraction。诊断 client 为既有 profile_workload.py，每题一个并发 HTTP 请求；正式 benchmark 使用一次 batched HTTP 请求。因此此处不是替代正式主表的吞吐数据。

通过现有 /start_profile 接口，在 scheduler step700开始采64步；每个采样 step 均8个请求存活。生成进度约449–614 token，lane position约540–764；三方法并非相同输出轨迹，但处在相近历史长度。实际20–32个 lane，core graph 填充至32行。每个 step 是48个 core layer的一次循环推进，不是一次完整4循环 AR forward，也不等于每请求都输出一个 token。

| 项目，ms/loop step，TP0 | LoopSpec | SpecVQ | SpecVQ+ |
| --- | ---: | ---: | ---: |
| 完整 step 墙钟 | 21.047 | 22.203 | 27.600 |
| prepare_rows CPU 区间 | 6.728 | 6.530 | 6.484 |
| core graph GPU stream 区间 | 8.711 | 10.442 | 15.949 |
| readout graph GPU stream 区间 | 0.486 | 0.454 | 0.464 |
| attention kernel 合计 | 3.074 | 4.758 | 10.191 |
| 其中 BF16 stage1 | 2.794 | — | — |
| 其中纯 VQ stage1 | — | 2.250 | — |
| 其中独立 HP stage1 | — | 2.205 | — |
| 其中残差混合 stage1（含 HP） | — | — | 10.029 |
| attention 归约 | 0.280 | 0.237 | 0.162 |
| LSE fill | — | 0.067 | — |
| 历史 VQ 编码 kernel | — | 0.127 | 0.131 |
| 残差编码 kernel | — | — | 0.059 |
| cudaStreamSynchronize CPU 等待 | 7.340 | 9.060 | 14.741 |
| cudaGraphLaunch 次数/step | 2 | 2 | 2 |

时间不能纵向求和：attention 包含在 core graph 中；CPU synchronize 与 GPU 工作重叠，不能再当独立额外开销加一次。图区间包含节点间空隙，kernel 合计取 trace 中 GPU kernel 的 duration。TP1完整 step 为20.907/22.142/27.520ms，与TP0接近。

attention 比 LoopSpec 分别慢约1.55×、3.32×。VQ编码和残差编码只有0.1–0.2ms/step；item约0.02ms，nonzero约0.10–0.14ms。它们值得优化，但该 trace 不支持“编码同步是此次主要瓶颈”的说法。更多 CPU synchronize 时间主要表现为等待较长 GPU core，不能据此断言 CPU 计算变慢。

GPU进程每秒采样，仅观察到本次三组TP进程。所有 Decode batch 日志均 graph=True；Prefill batch 的 graph=False 不计作 decode fallback。profile本身有开销，不能据此生成无profiler的正式速比。

随后在原测试主机A13的空闲GPU4/5重新做完整三方法配对（不是将A12基线与A13候选拼接）。全部client exit0、每题1024 token、每方法64个满8请求step、decode graph=True；GPU逐秒记录仅本次TP进程。原正式BS8使用GPU6/7，当前该卡对仍运行原BS16任务，未中断。

| A13复核，ms/loop step，TP0 | LoopSpec | SpecVQ | SpecVQ+ |
| --- | ---: | ---: | ---: |
| 完整step墙钟 | 20.501 | 23.205 | 28.836 |
| prepare_rows CPU区间 | 6.451 | 6.830 | 7.057 |
| core graph GPU stream区间 | 8.651 | 10.912 | 16.141 |
| attention kernel合计 | 3.066 | 4.706 | 10.174 |

A13同样支持attention变慢这一机制：完整step分别增加13.2%和40.7%，attention增加53.5%和231.8%。它仍未复现旧表SpecVQ约2×的整体回退。因此目前不能宣称历史差距已全部归因，也不能将旧表SpecVQ+略快于SpecVQ解释成其attention更快。

## 具体实现问题

1. **请求 BS 与 kernel batch 混用。** worker.init_cuda_graphs 将 graph sizes 扩展到 width×BS。当前 width=4，BS8通常落入32行graph，BS16可能64行。SpecVQAttention.forward 的 payload gate 却仅允许 `4 <= batch <= 16`。BS8采样实际没有进入 payload_stage1，而是 residual stage1 fallback。原优化文件的 PAYLOAD_SPLITS 也仅13行，对应4..16；不能仅删除if条件，否则会越界或采用未验证分块。

2. **纯 VQ 保留了独立而昂贵的 HP 路径。** 每层执行 LSE fill、量化区 stage1、HP stage1、60槽归约。HP固定12 split；量化区占后48槽。本次配置是HP64+256，实际边界按page8对齐，和此前论文口径8+64不同。约320个保留token的HP部分耗2.205ms，已接近BF16处理当前完整历史的stage1 2.794ms。缩小窗口会改变数值，应单独验证，不能作为无损实现优化直接替换。

3. **压缩码本的加载与重建不是免费。** 纯VQ R1每个CTA先搬K码本约64KiB，再搬V码本约64KiB；使用约98,952 bytes shared memory、512线程。短量化区的索引很少，但整表搬运、同步、softmax和RoPE仍存在。码本global load可能命中L2，不把这些字节全部当作HBM流量。trace自带occupancy估计对该大shared-memory kernel曾报0，与实际执行矛盾，故不采用此occupancy字段作为结论。

4. **深度混合限制了跨行共享。** specvq_cuda.py明确强制纯VQ走R1：相邻lane可能使用不同loop depth的码本，不能原封不动使用standalone R2共享码本。当前存储压缩并未合并不同lane的attention；它们依然各自读索引、码本/残差、RoPE表并做QK/PV。应在保留slot/depth/rollback语义的前提下探索按depth分组，而不是直接把R1改R2。

5. **VQ+ fallback有额外gather、INT4解包和重建成本。** 当前row4每次读index、中心、packed residual、scale，再恢复4维，随后做pre-RoPE变换和attention。fallback实测512线程、84 registers/thread；优化payload合并pair8/pv16载入及FMA并约束资源，但32行没有覆盖。GEMM、RMSNorm、MLP activation的耗时没有对应倍增，瓶颈集中在attention。

6. **图外host路径仍然偏重。** worker._prepare_rows逐lane验证prefix、构造完整chain并生成GPU tensor；量化路径还逐request编码、item检查、动态nonzero和HP回收。CUDA Graph已经覆盖core和readout，却没有覆盖这些host操作。它们三者共同约6.5ms的prepare成本解释了为何只加快attention不能获得理想整体速比，但这组trace没有显示VQ独有的CPU准备翻倍。

## 为什么减少KV存储不等于减少同等比例的attention耗时

以一个head、一个历史token、一次loop的K+V payload计算，暂不计HP、码本、RoPE表和中间结果：

| 表示 | 逻辑读payload |
| --- | ---: |
| BF16 | 2×128×2 = 512 bytes |
| 0.5bit联合VQ索引 | 32+32 = 64 bytes |
| VQ+ INT4残差、scale和索引 | 64+128+16 = 208 bytes |

0.5bit的32×容量比针对四个loop一起存储；单个loop仍重新读取联合索引，所以不是每次attention读取量32×下降。VQ+仅上述payload已是BF16的约40.6%，理想payload减少约2.46×。此外当前pre-RoPE表示需要读cos/sin、进行查表和重建；BF16历史K已经在写入时旋转。码本/L2/shared-memory流量、标量指令、寄存器、split和归约都可能抵消减少的KV读量。没有硬件带宽counter时，不宣称已经量化HBM瓶颈比例。

## 证据边界与后续优先级

历史BS8的0.491×/0.524×保留为当时服务观测，不把它当作已证明的固有kernel加速比。A12相近进度的完整step只慢5.5%/31.1%，没有复现整个旧表的约2×回退。不同EOS/上下文分布、主机时间段、卡对及HTTP提交方式均需区分，不能强行将剩余差额归给CPU或attention。

优先改动建议（本次没有实施）：先扩展并验证32/64 lane的payload与split策略；再处理HP固定12split和量化/HP合并；然后按depth组织多query复用码本；最后批量化图外编码/元数据和增量维护prefix。验证应同时包含固定历史长度的kernel/step配对与正常EOS服务吞吐，所有decode开graph，连续记录GPU占用和时钟。只有实测收益才能确认这些改动有效。

另有独立失败：加长诊断prompt的8并发prefill触发HP workspace不足（need3283、available2288）。它发生在正式AIME输入之外，保留失败日志，不将其当作本次正式BS8降速的原因。A12最初GPU1/3的第二轮诊断又遇到其他用户10:04:31 UTC开始占卡，该组已停止并排除；未终止他人进程。上述有效A12数据来自之后GPU5/7的全新配对。

## 工件与源码定位

- 远端根目录：`/homes/ruoxi07/experiments/loopvq/2026-11-30-specvq`。
- 有效A12 trace：`diagnosis-profile-aime-clean/{loopspec,specvq,specvqplus}/capture/trace/`，每方法TP0/TP1的gzip trace和recurrent JSONL；完整launch命令及每秒GPU记录在同目录上层。
- A13复核trace：`diagnosis-profile-a13`；本地轻量汇总`evidence/diagnosis-aime-a13-profile-analysis.json`与`diagnosis-aime-a13-verification.json`。
- 短输入交叉检查：`diagnosis-profile-short`；受干扰/失败诊断分别为`diagnosis-profile-aime`、`diagnosis-profile-existing`。
- 本地轻量证据：`evidence/diagnosis-existing-logs.json`、`diagnosis-short-profile-analysis.json`、`diagnosis-kernel-resources.json`、`diagnosis-aime-a12-profile-analysis.json`、`diagnosis-aime-a12-verification.json`。大型trace不进入Git。
- 源码：`python/sglang/kernels/ops/loopvq/specvq_attention.py:75,103,112`；`specvq_cuda.py:1`；`official_quant_cuda.py:101,127,226`；`official_hp.py:37`；`residual_attention_paged_cuda.py:38`；`residual_attention_payload_cuda.py:116`；`python/sglang/srt/speculative/loopspec/worker.py:88,177`；`python/sglang/srt/mem_cache/specvq_pool.py:95,105`。
