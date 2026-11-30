# SpecVQ / SpecVQ+ 接入与 AIME25 吞吐

## 身份与预算
- 用户请求：将 LoopVQ / LoopVQ+ 接入 LoopSpec，比较 BF16 / LoopSpec / SpecVQ / SpecVQ+。
- 2026-11-30；新接入任务；基线 e53118d1c5bbce57f1f1c3c3a8a74641c1df0774；官方 LoopSpec 41aa710ed7c9ce908cffa03597be5d1df19d7b56。
- 分支 loopspec-test；正式分支不晋升。原预算10轮，用户追加最多3轮，累计上限13；当前候选11/13，默认性能路径及强制decode CUDA Graph验收；已完成候选结果见下文。
- 输出口径用户确认：正常 EOS，最多新增 32768；greedy，AIME25 30 题各一次，TP2，BS 1/2/4/8/16。HP 64+256。

## 修改前六项计划
1. 目的：共享四轮联合压缩的已提交历史，减少多 lane 历史 KV 读取；独立保留未验证的 BF16 KV。
2. 步骤：接入逻辑槽与紧凑 HP 物理槽、联合编码/残差/回收；实现按行 depth 的直接读取 kernel；验证 AR 对照、分支回滚和 graph；再真实服务配对测速。
3. 范围：新增 specvq_pool / specvq attention，修改 kv_cache_hook/configurator、Ouro、Triton dispatch、recurrent scheduler 与 LoopSpec worker；新增本目录验证和 benchmark 工具。
4. 成功标准：编码仅覆盖完整四轮提交 KV；每个 query 使用由位置决定的窗口，与调度无关；释放不破坏任何 lane；混合 depth 对显式重建 reference 误差受控；greedy speculative 对相同量化 AR target 检查 token ID/停止位置；graph/eager 一致。报告四方法实测，速度提升不是预设通过条件。
5. 风险：浅 depth 错配码本；跨窗口调度导致 target 漂移；回滚悬垂引用；CUDA stream 生命周期；混合读取重建开销；BS16 BF16 容量不足。先验证明确的单 stream 调度，再根据证据扩展。
6. 验证：本地 AST/CPU 单测；A10 经 X5，当前 8 张 A100-SXM4-80GB 空闲；tmux 执行 kernel CUDA 对照和 TP2 短 serve；完整验证后同机同卡对 AIME25。主表 pure decode（服务 token 时间戳剔除 prefill），独立保存 TTFT/E2E、实际 token、实际并发、接受率、峰值显存和错误；容量不足不偷偷降低 BS。各方法同配置/同 prompt IDs/相同 EOS。

## 候选 1/10
- 假设：逻辑 slot 保持稳定，depth 编码仍复用 Timeline；额外 HP indirection 可使历史压缩后释放 BF16，且不改 lane.prefix。
- 量化边界：对绝对 query position p，量化 [64, max(64, floor((p-256)/8)*8))；按最前 lane 预编码、按最后 lane 释放 HP，避免由全局提交时机决定数值。
- 首版动态 depth Triton reader 作为可验证接入实现；尚不能把性能称为已优化 CUDA reader 的性能。
- 初始实验要求 disable_overlap_schedule；不假装已验证跨 stream 回收。
- 目标主机 A10；账户 ruoxi07；X5 master /tmp/vqacc-status-x5.sock -> A10 /tmp/specvq-a10.sock；交互 session 26159。
- 远端 repo /homes/ruoxi07/repo/sglang-vqplus-kernel；模型 /homes/ruoxi07/experiments/loopspec/tp2-20261106/models/Ouro-2.6B-Thinking。
- 环境 /homes/ruoxi07/experiments/loopvq/2026-11-23-reproduction/envs/sglang-loopvq-test/bin/python。
- 日志计划 /homes/ruoxi07/experiments/loopvq/2026-11-30-specvq；CUDA/服务验证：未执行。

### 第 1 轮结果
- 内核源码 8242d9bef；计划内服务 harness 5d938c1c9。AST、bash -n、diff --check 均 exit 0。
- A10 kernel-r1.exit=0，14 个 case，长度 1/320/321/328/329/2048/32769，R4 depth 混合，纯 VQ/INT4，max_abs <=1.90735e-6，graph=eager exact。compressed HP 映射置零且 sink 为 NaN，结果仍有限正确。
- 服务 VQ/VQ+ 启动失败：model_executor/pool_configurator.py 仍拒绝 page1；BF16 启动成功但客户端健康检查错误地解析空 body，尚未生成验证样本。不是算法正确性通过。

## 候选 2/10
- 范围：pool_configurator 计入 SpecVQ 固定 HP workspace、per-token 映射，允许 page1；修复 harness 空 HTTP body；验证输出按 attempt 分目录，保留首轮证据。
- 内核不改；继续同机 TP2 AR/spec 配对验收，成功标准不变。

### 第 2 轮结果
- 0ca91992d，AST/bash/diff 检查 exit0。pool sizing 已通过，VQ+ 完成模型加载与紧凑缓存分配。
- graph capture 失败：OuroModel.advance_batch 使用 inherited forward_prepare_native，绕过 OuroAttention.forward 的 raw-K/RoPE 接口。SpecVQ reader 因缺少 RoPE 明确拒绝执行，未产生结果。
- BF16 harness 的端口处于 TIME_WAIT（未设 SO_REUSEADDR）；VQ GPU2 被另一个任务使用，资源保护拒绝启动。均无成功服务比较。并行其他任务提交 4967d1970 仅新增独立实验文件，本任务未改动。

## 候选 3/10
- 修改 Ouro mixed core：SpecVQ 单个混合深度 group 使用 Ouro 原有层 forward，保留共享投影、MLP 与 layer norms，raw K 按行 depth 进入紧凑缓存，RoPE cache 传入 reader。
- harness socket 设置 SO_REUSEADDR，attempt 显式命名；换空闲 GPU6/7 验证纯 VQ，不干扰 GPU2 作业。
- 继续原先验收，不放宽精度或生成长度要求。

### 第 3 轮结果
- 767d72653：三组 AR/spec 服务均启动并完成四个 fixture 的生成，无 SpecVQ 缓存/回收报错。
- 严格 token 对照失败：short 一致，boundary/reuse/uneven 不一致。BF16 也在 long fixture 第26个输出 token 分歧（1120 vs963）。同一个普通 BF16 AR，在 BS1 和 BS2 下该位置也不同；需区分数值拓扑与算法错误，不能仅凭能生成判定通过。
- BF16 harness 在最终已结束的 server 后等待全卡对空闲，被另一任务占用卡对触发 timeout；原始全部响应已保存，可独立对照。未干预另一个任务。

## 候选 4/10（数值诊断）
- 不改生成模型、量化目标或成功标准。测试服务器统一单个8-row decode graph桶（max_running_requests=8；实际请求仍1/2），消除 AR B1 与 speculative 多lane 的 core GEMM形状差异。此配置仅诊断，不作吞吐基线。
- 保存 top5 token logprobs 定位 greedy边界；清理只等待自己的服务进程，不等待随后占卡的其他作业。
- 服务仍在 A10 空闲卡对；GPU0/1和2已有其他作业，避开。

### 第4轮结果
- 6f062c9de；A10 固定core8诊断：纯VQ short/boundary/reuse/uneven 全部 token exact，涵盖5条完整输出序列；r3的首个第26token分歧消失。
- BF16 short/boundary/reuse exact；uneven中长输入第55token分歧，top2 AR logprob -0.6824/-0.8074，spec两个候选均-0.7402（BF16 logit舍入后并列）。finish()仅匹配exact row bucket，诊断8桶下AR2/readout1..4均退到不同shape eager LM head，需进一步排查。
- A11 所有GPU有2.1–2.4GiB进程占用，未使用。A12 GPU0/1/2/3/6/7空闲；GPU4/5另有作业；RAM约1.9TiB可用。A12经X5 master /tmp/specvq-a12.sock，session68112；共享repo/evidence已现场核实。

## 候选5/10
- RecurrentRunner.finish 选择最小可容纳endpoint数的graph，并按实际token数切片（复用现有replay裁剪），避免仅exact bucket覆盖导致未捕获readout和不同GEMM shape。
- 继续固定core8诊断，用同bucket finish排除readout拓扑；不改变FP32/BF16设定、prompt或greedy。
- A12空闲卡对分别做BF16、纯VQ、VQ+ AR/spec；模型/环境/源码路径共享已核实，验收结果不跨机器拼接性能。

### 第5轮结果
- 058c21a01，A12：VQ、VQ+四fixture全部token exact；BF16仍只有uneven失败，第55token并列情况不变。因此“只有LM head形状导致”未被证实，保留该反证。
- 独立kernel memcheck（A10 GPU6）exit0，ERROR SUMMARY:0 errors；kernel未改，覆盖14项原对照。
- 新源码证据：Triton get_num_kv_splits_triton 用batch全局max/min seq_lens决定当前行分块，spec较新lane可改变target的分块，即便core graph8固定。VQ reference split固定8，不存在该耦合。

## 候选6/10
1. 目的：消除optimized Ouro BF16跨行split耦合，接入已验证standalone CUDA算术的mixed-depth读路径，防止测量参考Triton代替优化实现。
2. 步骤：固定optimized Ouro的KV splits为显式配置；SpecVQ按行depth适配官方R1和HP；SpecVQ+适配page-head residual R1/payload；回收元数据按Req生命周期管理。按层0一次生成tier metadata，保留捕获稳定buffer。
3. 范围：triton_backend、SpecVQPool、独立specvq CUDA adapter及metadata，更新服务测试/独立kernel对照。现有standalone CUDA实现保持不变，source transform有唯一anchor断言。
4. 验收：与相同分块的原reader逐depth对照，空/尾部/异长/四depth/40K/Graph；固定core/readout/splits诊断对AR token exact；再正常graph桶逐项记录差异及性能。压缩cache不触碰拒绝分支。
5. 风险：depth pointer stride、page-head addressing、FP16纯VQ vsBF16 residual book、原CUDA算术与首版reference舍入不同；不得只改label就声称优化reader。
6. 验证：A12 BF16 split诊断先行；CUDA oracle/memcheck及TP2服务再行；依旧完整30题AIME25和四方案公平配对，尚未启动正式benchmark。

### 第6轮分项进度
- 1f6231fce，A12 GPU0/1 BF16固定core8/readout8/split8，四fixture全部token exact；serve-bf16-r6.exit=0。此前uneven第55token分歧消失，支持跨行split耦合原因。
- 本轮计划内CUDA adapter已实现，准备运行未改standalone reader逐行oracle；保留其原算术，纯VQ用R1，residual用page-head R1及已接受payload范围。按Req弱引用跟踪历史，重新prefill时清零，避免RID/slot复用继承编码边界。
- 新验证命令：tmux内 run_cuda_adapter.sh <空闲GPU> adapter-r6；测试1/320/321/328/329/2048/32769/40960，混合depth和B1/2/4/8/16/64，逐bit及graph对照；尚未得到GPU结果。
- 正式benchmark脚本准备：固定30题AIME25 checkpoint chat IDs，正常EOS（无额外字符串stop），temperature0/top_p1，新增32768，上下文40960。BF16采用原始page8全forward graph，另外三组page1 CDB；相同disable-overlap，分别如实记录服务路径。AR page1仅正确性诊断，不把人为pad8的诊断速度放入主表。
- cohort提交，每题出现至少2token后的最晚时刻作为decode起点，扣除所有行已产生的token；最后token为终点。固定队列不补新题；末批不足BS如实记录。读取真实meta.num_retractions，发生回退不得报纯decode成功。CPU构造事件验证prefill平移不改变decode rate、快行起点前token被扣除、retraction拒收，exit0。
- AIME25正式实验以acceptance.json中的验证源码为门槛，目前门槛未签发，未启动正式生成。
- 计划内第二层服务验证已参数化：--graph-profile natural，恢复1/2/4/8/16 graph桶，新增4/8/16请求的异长fixture，BF16 AR切回原生page8；fixed8诊断仍原样保留。此阶段必须重新检查输出，不能用固定批形状通过代替自然lane形状通过。

- CUDA adapter独立对照完成：49e7d5f6a，A12 GPU6，adapter-r6.exit=0，28项全部逐bit一致且graph exact，最长40960，最大B64，R4 depth混合。后续同代码memcheck和TP2模型服务仍待完成。


### 第6轮补充结果与第7轮计划
- adapter-memcheck-r6：同28项CUDA oracle，ERROR SUMMARY:0 errors；纯VQ固定core8 TP2服务四fixture逐token一致，serve-vq-r6.exit=0。自然graph桶与VQ+服务结果仍在收集。
1. 目的：统一原生BF16与LoopSpec的optimized语义，避免把额外RoPE/MLP收益归因于压缩KV。
2. 源码证据：OuroModel.advance_batch 的非SpecVQ分支调用继承自Llama的forward_prepare_native，经OuroRotaryEmbedding.forward落到native RoPE；并调用layer.mlp(x)未传forward_batch，使OuroMLP.optimized条件不满足。原生BF16和SpecVQ则使用fused decode RoPE/SiLU。
3. 修改：单个覆盖全部行的CDB group统一调用advance_loop；仍由Timeline编码各行depth，权重和KV平面语义不变。多group旧接口保留，不对无关执行路径扩展假设。
4. 范围：models/ouro.py的advance_batch；本目录轮次记录。既有CUDA kernel、量化参数、模型、EOS均不变。
5. 风险：BF16旧CDB舍入与optimized路径不同，既有固定8结果不能沿用作新BF16正确性证明；新source必须重测，不能混用测试中间pull后的程序。
6. 验证：等待第6轮已启动的服务全部退出再pull；第7轮BF16原生page8 AR对LoopSpec、SpecVQ和SpecVQ+各自AR对Spec，自然graph1/2/4/8/16并含异长。记录首次分歧和top5，严格通过后才签发benchmark gate。

- 第6轮VQ+固定8服务也全部exact，exit0。自然桶BF16失败（short/batch8通过，其余存在token差异），保留comparison.json；源码RoPE/MLP路径差异已纳入第7轮修复。
- 发现并行另一项实验也频繁pull共享checkout。第7轮开始使用独立远端clone /homes/ruoxi07/repo/sglang-specvq（同一fork、同一loopspec-test分支、只由Git同步），避免两项作业在AR/spec启动之间改变源码。旧checkout和其他作业保留；脚本、PYTHONPATH和sglang.__file__必须指向新clone。每次启动检查python源码仍与该验证起始SHA一致。


### 第7轮结果
- 0496430a5生产改动，测试起始b3bad9eed（python与0496430a5相同），独立clone成功隔离。BF16自然桶short/boundary/reuse/uneven/batch4全部exact，仅batch8/16失败；VQ自然桶B4/8/16失败，VQ+在boundary/reuse/batch4失败，其余通过。
- 首次分歧全部落在相同长prompt的第26或55个输出token。失败一侧top2 logprob精确相等，另一侧差0.125（对应BF16 logit步长）；已记录top5原始响应。不能据此声称全部数值等价。
- 独立clone初次fetch因partial clone promisor未继承而unresolved deltas；配置其origin.promisor/partialclonefilter后常规Git fetch/ff merge成功。未改驱动/系统；Python导入需source已有环境再指定新PYTHONPATH。

## 候选8/10
1. 目的：检验greedy分歧是否被最终BF16 logits舍入成并列放大，同时保留各图桶正常尺寸。
2. 步骤：使用现有--enable-fp32-lm-head选项；所有AR/spec/量化方法一致。该实现用BF16输入权重的torch.mm(out_dtype=float32)，不创建FP32权重副本，不改模型深度、KV精度或采样。
3. 范围：本目录服务验证CLI/launcher，benchmark显式记录同一logits配置；不修改attention或训练参数。
4. 标准：仍逐token比较所有既有fixture，含自然B1/2/4/8/16；不删除第26/55token问题prompt，不缩短输出。
5. 风险：上游GEMM与attention分块也可能造成误差，FP32输出未必解决；不能先宣告通过。BF16主表须注明FP32 logits以避免与历史默认BF16 logits混淆。
6. 验证：A10 GPU4/5、6/7与A12 GPU0/1，tmux natural-r8；结果与r7并列保留。通过后才沿同样配置跑正式AIME25，记录实际速度而不预设开销。

- A12在r8启动前被其他作业占满（每卡10–14GiB）。资源检查阻止本任务启动server；不干预他人作业，纯VQ验证改到A10空闲GPU0/1，attempt natural-r8-a10；BF16/残差仍A10 GPU4/5、6/7。此为资源迁移，不新增代码候选轮次。

### 第8轮结果
- 9b8af54a4，三组FP32 logits自然桶仍未全部exact：BF16 boundary/reuse/batch4/batch16；VQ boundary/reuse/uneven/batch8；VQ+仅uneven失败。原第26/55 BF16并列问题消失，但首次分歧移到第31或39token，top2真实分差约0.02–0.05。因此“仅最终BF16舍入”假设不成立；正式benchmark gate仍未签发。

## 候选9/10
1. 目的：隔离GEMM本身的batch形状相关归约差异，区分它与KV读写/验证错误。
2. 步骤：先用独立BF16线性矩阵检查模型各投影形状，逐项比较cuBLAS允许/禁止reduced-precision reduction，输入首行完全相同，B1对B2/4/8/16/32/64；根据证据选择是否将全FP32归约配置用于服务验证。
3. 范围：新增check_gemm/run_gemm；若有证据支持，在Ouro optimized初始化设置BF16 GEMM不允许低精度中间归约（所有方法统一）。attention、prompt、训练权重和KV不改。
4. 标准：不能把probe的误差降低称为端到端通过；仍要求全部既有自然桶服务fixture对照，并保留真实首次分歧。
5. 风险：禁用低精度归约不能保证不同cuBLAS算法FP32求和顺序相同；若独立probe反证则不无依据消耗完整serve；后续需明确batch-invariant GEMM诊断与正常性能路径的区别。
6. 验证：A10空闲单卡tmux进行60个shape/设置组合，不跑他人的卡；之后在原卡对进行同口径服务对照。当前已用9/10，未授权第11轮。

- 首个GEMM探针为通用代表shape，并非全部实际Ouro TP2尺寸：True/False在down K5504差异852/2048降到2/2048，证明此设置可改变batch一致性，但不能拿这些比例代表实际模型。现场读取config后实际shape为(3072,2048)、(2048,1024)、(5632,2048)、(2048,2816)、(24576,2048)，将同探针按config重测，保留通用结果，不覆盖证据。

- 实际Ouro TP2尺寸探针exit0：MLP down [2048,2816]在B64相对B1从808/2048个BF16输出不同降到2/2048；其他投影仍有少数舍入差异。按第9轮计划加入完整服务对照，不宣称全模型已修复。
- 用任务专属hook和SPECVQ_GEMM_FULL_PRECISION=1设置，避免改变其他Ouro任务默认配置。仅本任务server和其TP子进程生效，日志打印已禁用；所有对照方法相同。natural-r9保持FP32 logits，增加full-reduce，不改变测试样本。


### 第9轮结果
- 0109df145，A10自然桶BF16仍失败（boundary/reuse/batch4/8/16）；同一AR服务自身在batch改变时第31/39token分歧，证明不涉及推测也能触发。三组完整结果继续保留natural-r9。

## 候选10/10
1. 目的：用batch不变的算术隔离剩余生成分歧，检验lane/KV语义；这是本预算最后候选，不把低精度归约关闭当作充分证明。
2. 步骤：任务hook仅覆盖CUDA aten mm/addmm/mm.dtype，用现有persistent Triton GEMM并保留转置权重stride，避免每次复制权重。量化reader在显式环境开关下使用不依赖batch的partition，residual统一R1/32 splits，纯VQ按本行长度与固定OCC选择splits。
3. 范围：任务hooks、服务/benchmark配置、独立GEMM探针；specvq_attention.py添加默认关闭的数值审计模式。BF16 static split8、模型权重、R4、EOS、prompt不变。
4. 标准：GEMM实际模型尺寸B1..64逐bit不变；全部既有服务fixtures自然graph逐token/停止位置一致；不得删除失败fixture或以固定pad8替代自然桶验收。
5. 风险：persistent GEMM和固定attention splits可能降低速度；结果如通过也只适用于明示的batch-invariant配置，不能冒充默认cuBLAS性能。prefill/TP通信可能还存在其他数值差异。若失败停止改代码并报告，不开启第11轮。
6. 验证：本地AST/bash/CPU timing，Git同步独立clone；A10空闲单卡GEMM以及3个TP2配对服务在tmux运行，保留退出码和首分歧。正式AIME25仍要求验收通过。

- 第9轮最终：BF16 2/7 fixture通过，VQ 2/7通过，VQ+ 6/7通过，三组exit1；独立GEMM归约误差降低并不等于完整生成相同。三组失败证据保留。

### 第10轮分项进度
- 230c4fc68，A10 GPU3独立GEMM 60项全部逐bit一致，BF16/FP32输出、五个实际Ouro TP2尺寸、B1对B2/4/8/16/32/64，gemm-r10-invariant.exit=0。
- natural-r10首次三组因A10新的8卡训练作业抢占而在资源保护处退出，未启动模型；属于环境阻塞。A11八卡有进程、A12八卡训练、A13八卡有进程、X5两卡有进程，均未干预。
- A10随后自行释放，使用相同提交重试natural-r10-retry：BF16 GPU4/5、VQ GPU0/1、VQ+ GPU6/7；normal EOS、自然图桶、原fixtures均保留。AR自身跨batch长prompt对照已无之前的31/39token分歧，仍等待spec完成，尚未签发正式throughput门槛。

### 第10轮验收结果
- 230c4fc6800bbe44f3a18576616bf2107678c57b，A10 natural-r10-retry：BF16、VQ、VQ+各7/7 fixture全部逐token相同，三组exit0。21组fixture、99对序列、9216个配对生成token（每侧）。AR/spec均实际启用invariant hook，3个进程的安装日志已核对。
- attention分块与GEMM固定后的结果支持此前浮点分块差异解释；它不等于默认cuBLAS/动态分块路径逐token通过。默认路径r9失败仍保留，不能覆盖。
- acceptance.json已签发，绑定230c4fc68、FP32 logits、full reduction、invariant math；联合独立CUDA 28项40K/64row oracle与memcheck0、GEMM60项及服务对照验收。本预算10/10，不再做新算法候选。
- 正式AIME25启动命令均在A10 tmux specvq-20261130：run_benchmark.sh 1 0,1 31400；2 2,3 31420；4 4,5 31440；8 6,7 31460，最后一组成功后同卡对运行16 6,7 31460。BS16暂排队，四组服务正在初始化，尚无完整throughput cell。每个BS内四方法顺序同机同卡运行；不会跨机器拼接加速比。
- 吞吐明确为已验收invariant配置：native BF16模型/全forward graph，LoopSpec BF16，SpecVQ 0.5bit，SpecVQ+ 0.5bit+INT4残差。VQ+本配置固定R1/32分块，不称作默认payload动态策略的最佳速度。

- 实际正式服务已启动并产生stream事件，TP2/full CUDA graph核对通过，BS1/2/4/8首批持续生成，暂无完成cell。此时未发生retraction。数值审计配置BF16 BS1约20tok/s；相同诊断prompt原r9约53tok/s、r10约22tok/s（服务log，不能当AIME25最终结果）。
- 已向用户明确说明性能偏差，并询问主表是否改回默认高性能配置及额外最多3轮授权；等待明确回答，未擅自改gate或进入第11轮。当前固定归约任务与日志保留。


## 用户追加授权与候选11/13
- 用户明确选择“默认高性能路径；授权额外最多3轮”，并要求所有测试开启CUDA Graph。
1. 目的：交付默认高性能主表，明确区分逐token一致性证据和正常浮点归约性能，所有decode forward必须走graph。
2. 步骤：停止并归档invariant吞吐；新native门槛保存用户授权、r10 audit证据和r7/r9反例；全部方法恢复默认BF16 logits/cuBLAS/dynamic split。增加decode graph失败即停保护；BS16四方法短stream验证后排正式BS8/16，BS1/2/4直接运行已验证测量路径。
3. 范围：recurrent_runner.execute_core/finish以及model_runner.forward只增加默认关闭的graph要求；本目录benchmark/report/launcher，新增smoke运行选项。算子、KV生命周期、模型和codebook均不改。
4. 成功标准：native四方法均完整服务、实际decode graph无eager fallback，normal EOS新增32768、30题一次、TP2，纯decode无retraction才报速比；不宣称native逐token一致。
5. 风险：动态图桶覆盖、长输出容量、GPU共享资源；固定归约的约20tok/s不作native基线，也不将未完成或中断样本记为完整结果。
6. 验证：本地AST/bash/CPU计时；Git同步独立clone；A10 tmux native BS16 smoke max128生成，完整context/缓存配置相同；正式四方法同机同卡对，检查命令、server_info、graph guard及decode日志。实际GPU busy则拒绝启动。
- invariant任务使用tmux逐窗口Ctrl-C停止，保留完整/部分输出；shell EXIT标记0不能代表完成，state.json为failed/中断且未达到30题，不采纳其正式结果。工件移至throughput-invariant-diagnostic，acceptance-invariant.json保留。

- 第11轮60b1a27ba已push/pull，AST/bash/CPU timing通过。A10被8卡训练占满、A11八卡训练中，改用A12空闲1/3与5/7；A13空闲4/5与6/7。各卡对nvidia compute-apps为空、RAM/端口核对通过；两机共享独立repo均60b1a27ba。
- 已提交tmux命令：A12 native-bs1=BS1 GPU1,3；native-smoke-bs2=BS16 smoke GPU5,7成功后BS2。A13 native-bs4=BS4 GPU4,5；native-bs8-16=BS8 GPU6,7成功后BS16。均specvq-20261130会话。尚待服务启动/graph保护/首批输出实际验证，不能称整表完成。
- 新acceptance.json记录audit_passed/native_performance_authorized，并显式native_token_exact=false；默认性能配置fp32_lm_head/full_precision_reduction/invariant_math均false，require_cuda_graph=true。用户已接受数值差异，不将该门槛称作native token-exact通过。

### 第11轮实测进度与持久跟进
- native BS16短测四方法全部完成（各16条×最多128新增token），cuda_graph_verified=true，均无retraction。此短测不能填入正式32K上限主表。BF16/LoopSpec/SpecVQ/SpecVQ+的短测日志速率分别653.90/400.84/414.69/347.22tok/s，仅作服务烟测，不代表长输出结论。
- 2026-11-30约11:49（UTC+8）核对：正式BF16 BS1已完成3/30、BS4完成8/30；BS2与BS8首cohort生成中；BS16仍排在A13 BS8之后。完整20个throughput cell均未交付，不能给最终speedup。
- SSH跳板与全部旧目标会话曾断开，等30秒后一次恢复X5成功，再经该master恢复A12/A13，tmux任务未重启且继续推进。当前X5 session14389、socket /tmp/specvq-x5-recovery.sock、shell262845；A12 session19891、socket /tmp/specvq-a12-r11.sock、shell3552780；A13 session31050、socket /tmp/specvq-a13-r11.sock、shell3847736。旧20413/26159/64931/68112/90412均已失效，不声称在线。
- 已建立当前线程30分钟跟进specvq-aime25（ACTIVE）：检查实测进度、退出码、graph和retraction，保持累计13轮上限，不重复样本。完成并同步最终Markdown/metadata至本地后暂停；明确失败先报告。此跟进不恢复旧准确率实验。

### 跟进 2026-11-30 12:23（UTC+8）
- 无源码或行为配置修改，仍候选11/13。X5/A12/A13原持久连接存活，tmux任务仍运行，无重复启动。
- 完整cohort进度：BF16 BS1 7/30、BS2 10/30、BS4 8/30、BS8 8/30；BS16仍排队，其他方法尚未进入正式测量。部分当前cohort内已有EOS/长度完成，但未据此冒称整cohort完成。
- 发现容量回退：A13 BF16 BS4在04:11:12 UTC撤回1个请求；BS8在04:17:50及04:22:13 UTC各撤回1个请求（TP0/TP1重复日志算同一事件）。当前缓存上限81920，总上下文40960，TP2、A100-80GB；长答案达到新增32768，导致多个请求的总KV超过本次已分配池。BS4恢复请求的SSE meta.num_retractions=1，BS8部分被撤回请求尚未恢复，不能仅用最后一条仍为0的客户端元数据误判无回退。
- BS1/2尚未观察到回退。所有四个在运行的baseline日志均无decode graph False。A13每个测试GPU仅1个本任务TP进程，没有其他作业共同占用测试卡，排除本次“多进程抢卡”猜测。
- 含retraction的cell不得输出有效纯decode速比；现有汇总会标容量回退。继续保留完整输出和后续方法，未擅自降低BS/输出上限/改TP，也未修改正在运行的源码。最终还需核对共同decode起点实际活跃请求数，防止把容量等待造成的较小实际并发标成名义BS。容量受限是测试终态结果，不应为了凑齐数字无限重跑；所有cell进入终态后交付表及N/A原因。
- 证据：远端heartbeat-20261130-0423.json（完整状态/回退日志/当前SSE末事件）、各BS bf16/server.log与cohort events；轻量snapshot同步本地evidence。

### 跟进 2026-11-30 14:23（UTC+8）
- 仍11/13，仅只读核查/记录。BF16完整cohort进度BS1 12/30、BS2 28/30、BS4 28/30；BS8 BF16已30/30完成，420620输出token，含回退故valid_pure_decode=false、decode_tokens_per_second=null，已核验30题ID、长度及graph并同步native-bs8-bf16-summary.json。
- BS8已进入LoopSpec并完成首8题。该方法在06:13:49、06:17:17、06:24:00 UTC也各撤回1个请求，明确受到当前81920 token BF16 KV池容量限制；不能为该cell报有效纯decode速比。未观察到CUDA graph回退或Python异常。
- 当前各卡仅各自任务TP进程；现有tmux/SSH均存活，未重启或重复生成，BS16继续排队。证据heartbeat-20261130-0623.json及LoopSpec server.log。


## 用户缩减样本与候选12/13
1. 目的：按用户新要求，每个BS仅前BS题、单cohort，四方法同题；停止旧30题队列。
2. 步骤：保留旧输出；严格核对同机同卡/命令/源码/输入/graph后复用已完成cohort-00，新目录throughput-single，仅补缺失方法；BS16仍原A13卡对排队。
3. 范围：benchmark_aime25.py、run_benchmark.sh、report_throughput.py与本记录；生产python源码不变。
4. 标准：各cell恰BS个唯一ID0..BS-1、正常EOS/新增32768、TP2、decode graph；回退或共同decode起点实际并发不足不报有效率。
5. 风险：单批仍可能容量回退；不能用30题平均替代单批数字，不能将被中断的后续批混入。保留旧数据证据。
6. 验证：本地AST/bash/已有计时测试及复用防误配检查；Git同步专用clone，检查原卡对无残留/端口空闲；tmux启动single模式，首批复用无重复生成，检查graph/退出码。仍原native门槛、source60b1a27ba，新增harness_source记录本轮SHA。

### 第12轮同步与单批切换
- 6b443af46，AST/bash/计时单测exit0，已push/pull专用clone，生产python目录与60b1a27ba无差异。旧30题tmux队列Ctrl-C停止，未删除原数据。
- 新throughput-single严格校验旧首批输入、command、源提交、同host/GPU UUID、decode graph日志与SSE重算计时；起点必须BS个活跃请求。BS4、BS8已有BF16/LoopSpec首批通过复用。先前30题中的容量回退发生在后续批次，不影响无回退首批；单批表不使用30题平均。
- 发现A12 GPU5/7其他用户tinaw进程3695785/3695786自06:31:55 UTC存在，与旧BS2 LoopSpec首批06:32后重叠，故该方法完整目录移至excluded-bs2-loopspec-shared-gpu保留exclusion.json，不采纳性能，待空闲重测。旧BF16 BS2整30题末尾也有重叠风险，撤回38.33作为可信完整基线；本次采用更早、未共享的首批34.8211。
- A13 GPU4/5/6/7其他用户作业07:24:03 UTC开始，晚于保留首批结束。新single-bs4与single-bs8-16在tmux自动waiting_gpu，避免抢占；BS16跟在BS8后，同卡对。A12 GPU1/3空闲，GPU5/7忙。跟进automation已切换为单批口径、12/13，不再跑旧30题。

## 候选13/13：用户要求所有整理数据排除并发下降长尾
1. 目的：正式主表改满并发decode区间，旧整批平均仅作为辅助证据。
2. 步骤：读取既有首批SSE；起点所有row至少2token，终点最早最终token到达，扣除起点前计数；所有方法同公式，无需重复生成。
3. 范围：新增独立report_full_batch.py及任务记录；不修改正在运行的benchmark/生产代码。
4. 标准：正确处理异步首token、speculative计数跳跃、EOS后并发下降、起点前已结束row；无回退/graph/共享GPU等验收要求不变。保留时长、token、上下文起止及被排除长尾。
5. 风险：不同方法自然输出长度和统计窗口仍不相同；满并发结果不是同历史长度kernel对照，BS1无并发下降尾部可删。短区间明确显示时长。
6. 验证：本地合成事件手算边界+AST，Git同步独立分析checkout，既有实测BS2重算应96.8734而非34.8211。不pull运行中的clone，不新增GPU测试。更新automation用新主表，旧表保留为辅助。

### 第13轮结果
- 9c3f7a239，合成事件4项检查通过（扣除起点前计数、speculative跳跃、平移prefill不变、起点已结束拒绝、BS1无尾）；生产源码/正在运行的clone未变。独立分析clone /homes/ruoxi07/repo/sglang-specvq-report 已通过Git同步到此提交，report_full_batch.py实测exit0。
- 满并发重算BF16 BS1/2/4/8为49.6270/96.8734/185.5521/290.7569 tok/s，BS2与手工事件分解完全一致。LoopSpec为100.8757/147.9959/201.8438/303.1966附近（精确值以metadata为准）；不使用旧整批平均算主表加速比。
- BS1四方法全部完成exit0，SpecVQ90.0381、SpecVQ+85.5769附近；BS2 SpecVQ完成，SpecVQ+启动。日志均无decode eager/RuntimeError，当前A12卡对没有其他用户计算进程。BS4/8仍等待原A13卡对，BS16排队。
- 输出throughput-full-batch.md及throughput-full-batch-metadata.json；主表均排除并发下降长尾，辅助记录实际区间、计数、上下文起止与原整批吞吐。automation已改为此口径；累计13/13，不再新增未授权候选。

### 跟进 2026-11-30 17:29（UTC+8）
- BS16 BF16仍生成，GPU6/7各仅本任务TP进程，graph日志全部True，无代码异常。09:04:07起发生5次KV池容量retraction，证据heartbeat-20261130-0929.json，尚不提供未完成cell速率。
- 区间核对：16条请求全部达到2token在0.530626s，第一条完成在106.387465s；首次server retraction在更晚的09:04:07，客户端首次带retraction标记在660.327972s。此次回退发生在已排除的长尾。必须区分“整批存在回退”与“满并发计时区间受回退影响”，不能据此声称早期满并发区间被重prefill污染。
- 当前report_full_batch.py仍沿用整批valid_pure_decode/retraction保守门槛，最终会将此cell标无效；如要改成仅区间内回退的精确门槛，需要明确记录新的候选和追加预算（现13/13）。继续既有实验/保留证据，不擅自改gate或第14轮。不将之后的长尾回退混入满并发速度。

### 降速诊断 2026-11-30 18:23（UTC+8）
- 用户要求查明SpecVQ/SpecVQ+低于BF16原因。本次审计既有候选，并调用既有profile_workload.py和/start_profile接口采trace，无生产源码、kernel或benchmark gate修改，候选仍13/13。
- BS8整批接受率95.695/95.473/95.429%，无接受率崩塌；源码与trace共同确认graph为32lane，SpecVQ+的4..16 payload门槛未覆盖，实际走residual fallback。纯VQ每层LSE fill、VQ、固定12split HP、60slot归约；本次HP64+256，不是此前8+64。
- A12 GPU5/7三方法配对：原AIME25前8题input IDs完全一致，每条1024 token，采step700起64步；LoopSpec/SpecVQ/SpecVQ+完整step21.047/22.203/27.600ms，attention3.074/4.758/10.191ms。A13空闲GPU4/5重新做三方法配对：20.501/23.205/28.836ms，attention3.066/4.706/10.174ms。两个配对均每秒GPU进程审计，无其他计算作业；全部client exit0、无retraction、decode graph=True。A13原GPU6/7的BS16继续，未中断或共享其GPU。
- trace只解释相近历史长度下的实现代价，不替代正式throughput：诊断为8个并发HTTP请求/新增1024，正式为batched HTTP/正常EOS新增32768。实际lane position约540–764。图内外时间重叠不相加；CPU等待增加不能重复计为独立CPU瓶颈。历史0.491x/0.524x保留为旧服务观测，约2x整体回退尚未完整归因，两机复核均未重现该幅度。
- 保留两项诊断排除：长padding prefill触发HP容量need3283/available2288；A12最初GPU1/3组遇其他用户10:04:31 UTC开始占卡，停止本任务server group3906372及队列，不碰对方作业，该配对不采纳。随后换5/7完整重跑；各诊断launch-record、client exit、双TP trace、原始日志留远端root/diagnosis-profile-*。
- 详细分析与优化优先级见slowdown-diagnosis.md；轻量profile分析、验收、历史acceptance汇总同步本地evidence。大型trace不入Git。此次只提交报告和记录，不pull运行中的clone。

### 用户停止测试和监控（2026-11-30）
- 按用户明确要求，已删除specvq-aime25自动跟进，向A13 single-bs8-16发送Ctrl-C。harness退出码130；server723920与TP724251/724259均退出，GPU6/7无残留计算进程，队列窗口已结束。A12亦无本任务测试进程；不启动后续SpecVQ/SpecVQ+ BS16。
- BS16 BF16完整结果、LoopSpec部分输出和全部诊断日志保留。原state.json的failed/空error来自人为中断，不能称算法失败或测试完成。远端user-stop.json记录停止原因；等待用户安排后续工作，不自动恢复。

### 用户重新授权详细性能诊断（2026-11-30，旧矩阵及监控仍停止）
1. 目的：区分已保留standalone优化、新lane形状覆盖缺口与depth/slot适配本身的代价。
2. 步骤：重读原R13/F18/F22验收；拆解既有真实服务trace；用既有check_cuda_adapter.build构造固定输入，在同卡CUDA graph中直接调用未修改的R1/payload/standalone入口，分别考察B16/32/64、N0/320/640/2048、depth、地址局部性、HP及context。
3. 范围：只读生产源码与既有函数的诊断调用、输出证据和报告；不修改生产实现或正式benchmark脚本，不恢复自动监控。原候选预算13/13不重置，不新增优化候选。
4. 标准：配对算子输入/partition一致，检查output/partials/LSE，计时使用预热后交替graph replay；把随机受控fixture与真实模型trace分开，不将模型合成fixture作为准确率证据。
5. 风险：缓存热度、寄存器/occupancy、插桩扰动、其他GPU作业；不同split数的性能不自动代表数值相同。B32 payload正target仅诊断，不能直接推广负target生产策略。零长度仅测空CTA成本，不能与有效attention线性相减当硬件counter。
6. 验证：A10优先卡0现场空闲；tmux隔离诊断，逐秒记录选卡进程；raw命令/JSON留远端diagnosis-operator，轻量证据回本地。实际硬件counter若无权限则明确未测，不编造stall百分比。X5新持久session68600/socket /tmp/specvq-diag-x5.sock；A10 session29863/socket /tmp/specvq-diag-a10.sock，经X5转发；旧会话/ControlMaster已失效。

### 详细诊断完成（2026-11-30 23:27，UTC+8）
- 未改生产源码。A10 GPU0完成17组残差算子及4组纯VQ配对，分别两次运行，第二次每case至少1.5秒交替预热；operator/quant exit0，所有配对partial/LSE及非空残差output逐位一致。既有算子正target入口仅用于诊断，没有开启新的默认dispatch。
- B32/N640残差stage1：原standalone R1 94.624us，depth-adapted R1 150.112us，payload正target1 78.880us；同输入、split、FP精度/INT4格式、int64 loc。cuobjdump及CUDA Driver occupancy查询确认64→84regs/thread、最大2→1CTA/SM；payload40regs、3CTA/SM。源于动态depth地址适配的实际编译/执行代价已证实。
- 真实A13trace中VQ+新增GPU kernel时间89.7%来自attention，stage1占其attention98.4%。固定32物理split带来大量空CTA；B32全空stage1仍56.160us。混合depth/分散地址额外成本已做受控探针，但不是实际服务地址分布。40K容量和大HP不支持作为VQ+主要原因；纯VQ adapter R1与standalone R1接近，R2优势取决于形状，修正此前笼统推断。
- 选卡进程审计未观察到外部作业；记录频率随负载变化，核心结论使用同case轮换配对。ncu权限探针ERR_NVGPUCTRPERM，不能报告硬件stall/带宽百分比。首次occupancy查询未创建实际CUDA context而失败，建立tensor后API返回码全0；报告采用后者。
- evidence/deep-*已同步本地，完整报告efficiency-audit.md。诊断tmux任务和进程/时钟采集均已结束，GPU0无计算进程；旧矩阵和自动跟进未恢复。下一步优化尚未实施，原候选计数仍13/13。
