# C08：把残差重构提前合进码本的方案

本文解释已经完成的 C06/C08/C09/C10/C11 实验，不启动新的 codec 迭代。这里的 C08 指 `conditional_consume256`，即冻结 C06 编码方式、使用 F02 consume256 骨架的 reader；不是较慢的 `conditional_loc_only` 变体。

C08 得到了一个明确的局部结果：在 layer 23、四个 loop 的已测 attention 上，它比实际原始 VQ 更接近 BF16，reader 延迟也达到原始 VQ 附近。代价同样明确：它没有保住当前 INT4 残差的精度，2K 样本的输出 RMSE 是当前 INT4 的 11.19–14.38 倍；解码表更大，在线编码尚未实现，完整模型精度与服务吞吐尚未验证。它适合继续作为新存储格式的集成研究对象，不能直接替换当前 INT4 并宣称无精度损失。

## 1. 当前 INT4 做什么，C08 改了什么

每个 head 有 128 个通道，切成 32 个四维小组。现有 LoopVQ 把同一小组在四个 loop 的值联合编码，四个 loop 共用一个 8-bit 父索引 `p`；不同 loop 从父码本中读取各自的四维片段。这里冻结的是 **residual-ft 版本**的父码本和父索引算法，不能把它称为原始训练 VQ 码本。

设 `b[u,h,g,p]` 是 loop `u`、head `h`、四维组 `g`、父索引 `p` 对应的 BF16 父向量。当前残差路径还为每个 loop 存逐元素 INT4 `z`，每 32 维存一个 FP16 scale `s`。其重构大意是：

\[
e=x-b,\qquad
s=\max\{\operatorname{FP16}(\max_{d\in G32}|e_d|/7),\operatorname{tiny}_{FP16}\},
\]

\[
z_d=\operatorname{clip}(\operatorname{round}(e_d/s),-7,7),\qquad
\widehat x_d=b_d+s z_d.
\]

attention 内需要读父索引、INT4 字节和 scale，解开每个 nibble、转成浮点，再做残差乘加。K 的 FP32 重构值经过 FP32 RoPE 后舍入为 BF16；V 的重构值舍入为 BF16。正式 reader 中的显式 FMA 与舍入顺序也属于数值合同，以上公式只描述编码关系。[当前量化参考](../offline_lut_screen.py)、[生产残差编码器](../../../../../python/sglang/kernels/ops/loopvq/residual_encode.py)

C08 为每个父向量学习 16 个四维子向量选择，其中第 0 个固定代表“残差为零”。为每个 `(K/V, loop, head, group, parent)` 拟合 15 个可变残差中心 `r_j`，然后提前合成为 BF16 表：

\[
r_0=0,\qquad
T[u,h,g,p,j]=\operatorname{BF16}(b[u,h,g,p]+r[u,h,g,p,j]),
\quad j\in\{0,\ldots,15\}.
\]

缓存只需额外存每四维一个 4-bit 子索引 `j`。reader 将 `p` 与 `j` 合成寄存器索引 `(p << 4) | j`，直接取出四个 BF16 值。**父向量与残差的合成在构建码本时已经完成**；attention 不再读取 scale，也不再做逐元素 INT4 残差恢复。

```mermaid
flowchart LR
    P[四个 loop 共享的父索引 p] --> I[组合索引 16p+j]
    J[当前 loop 的子索引 j] --> I
    I --> T[预合成 BF16 四维表项]
    T --> K[K: RoPE 后舍入 BF16]
    T --> V[V: 直接参加 PV]
```

这是 **1 bit/元素的残差索引**，加上跨四个 loop 摊销后的父索引，总共 **1.5 bit/元素的 KV 载荷**。它不是逐元素的二值残差：一个 4-bit 编号选择整个四维向量，向量的四个分量都可以不同。它也不是把 K/V 历史缓存成完整 BF16；每个 token 仍只保存压缩索引。

## 2. 表怎么训练，子索引怎么选

C06 只使用 layer 23 的 2K 快照。请求 0–7 用于拟合，请求 8–15 留作验证；编码区间为 `[8,1984)`，开头 8 个 token 和末尾 64 个 token 保持 HP BF16。每个 head/group 有 `8 × 1976 = 15,808` 个训练向量。父索引保持现有生产 encoder 的结果，不因训练子表而更换。

一个父索引至少出现 64 次，且来自至少 4 个训练请求，才允许学习它的 15 个子中心。否则该父索引的 16 个表项全部等于父向量。拟合执行 16 轮 Lloyd 更新：按**导出后的 BF16 表值**分配样本，再更新可变残差中心；每轮都把 `r_0` 重新置零。最终还独立检查所有第 0 项与父向量完全一致。[`fit_conditional` 和 `support_census`](../offline_conditional_screen.py)

该拟合目标是四维重构 SSE，不是 attention 输出损失，也没有重新训练模型权重。验证请求的真实 K/V 只用于正常编码时选择已有候选，不参与更新表。C08 每四维只有 16 个固定候选；当前 INT4 则保留逐 token 的动态范围和每四维四个独立 INT4 值。这解释了两者表达能力的差别，但不能仅据此认定实测精度损失的唯一原因，或保证扩大训练集就能消除差距。

只有约 4% 的父索引槽位满足支持条件，但数据使用非常集中。验证数据中落到可训练槽位的比例是 K **97.2578%**、V **96.7258%**。因此，当前精度未达到 INT4 不能简单归因为“大多数 token 都退回了父向量”。这个统计也不能证明换层、换分布后仍有相同覆盖。[C06 支持统计](../evidence/c06-conditional-layer23.json)

**V 的选择较直接。** 固定父索引，在 16 个 BF16 四维候选里，选择与实际 BF16 V 的平方误差最小者。候选 0 永远存在。

**K 的选择需要考虑 RoPE。** NeoX RoPE 将通道 `d` 与 `d+64` 配对。两个四维组形成四个 RoPE 对、总计八个实际通道。因此实现联合枚举两组子索引的 `16 × 16 = 256` 种组合，使用实际位置的 FP32 cos/sin，先做 RoPE，再舍入 BF16，最后比较这八维的真实 served SSE：

\[
(j_a,j_b)=\arg\min_{i,j\in[0,15]}
\left\|\operatorname{BF16}\!\left(R_t[T_{p_a,i};T_{p_b,j}]\right)
-\operatorname{BF16}(R_t x)\right\|_2^2.
\]

这里 `R_t` 表示四对通道在位置 `t` 的 RoPE，实际实现保持既定乘法、加法及舍入顺序。该选择器包含 `(0,0)`，不是分别选两个四维组后假定 RoPE 不影响误差。V 使用 16 项选择，K 使用 256 项联合选择；两者的在线成本不同。[`select_k`、`select_v`、`packed_decode`](../offline_conditional_screen.py)

零子项给出的严格保底范围是：**同一 residual-ft BF16 父向量基线下，每个已检查的 K 八维组、V 四维组，served 重构 SSE 不增加。** 它不保证 attention 的 softmax、输出向量或模型任务精度不退化，更不保证达到当前 INT4。当前 INT4 的逐 token 动态 scale 和逐元素残差并不包含在这 16 个固定子候选里。

K 还增加了一个与当前 INT4 不同的舍入点：C08 表项在 RoPE 前已经是 BF16；当前 INT4 先在 FP32 中合成，再做 RoPE 和 BF16 舍入。这是新 codec 合同的一部分。C08 已按这个合同训练、选择和验证，不能把它说成旧 INT4 的逐 bit 加速实现。

## 3. attention 真正省掉了哪些操作

[`conditional_source.py`](../conditional_source.py) 在 F02/F05 源码上做受控替换。C08 的获选版本以 F02 `consume256` 为母体，继续使用相同的 HP 路径、K RoPE、split 策略、softmax/PV 和最终 merge。

每个四维组一次 `uint2` 读取取得 8 B、四个 BF16 表值。K 的两个 RoPE 配对组仍各读一个表项。V 路径也按每四维取表，随后做 PV 累积。运行时删除的是：

- FP16 scale 的读取和转 FP32；
- 每个残差元素的 signed INT4 解码和整数转浮点；
- 每个元素的 `scale × residual + parent` 恢复；
- V 恢复结果再次舍入 BF16的操作，因为表值已是 BF16。

仍然存在父索引读取、子索引 nibble 解包、两者组合、表项 gather、BF16 转 FP32，以及后续 attention 计算。表扩大后可能增加访问成本；不能仅凭指令减少就宣布加速。实际结果见下文。

此 reader 目前显式限制 **B16 / N2048 / 本地 H8 / D128 / SM80 / page-head 布局**。它是 task-local extension 直接调用原型；没有把生产 `residual_bits` 改成新格式，也没有接入完整服务调度。ABI 中保留的 scale 参数只是未使用的占位；测试进程仍保有原 INT4 对照缓冲。

## 4. 存储、读取和表大小的完整账本

以下均合计 K+V，单位为一个 **coded token / head / loop**；每个 K 或 V 向量为 128 维。四个 loop 共用的父索引按四份摊销计入存储。读取列表示一个 loop 所需的逻辑索引/残差载荷，不把共享父索引的容量摊销误当成读取摊销。

| 方案 | 父索引存储摊销 | 残差或子索引 | scale | 合计存储 | 每 loop 逻辑载荷读取 | 总载荷 bit/元素 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 原始 VQ | 16 B | 0 | 0 | 16 B | 64 B | 0.5 |
| 当前 INT4 | 16 B | 128 B | 16 B | **160 B** | **208 B** | 5.0 |
| C08 | 16 B | 32 B | 0 | **48 B** | **96 B** | 1.5 |
| C09 直接 uint16 索引 | 不单独保存 | 128 B 总索引 | 0 | 128 B | 128 B | 4.0 |

父索引是 K/V 各 `32 × 1 B`，共 64 B，在四个 loop 间共享，故存储摊销为 16 B。当前每个 K/V 的 INT4 为 64 B，四个 group32 scale 为 8 B；C08 每个 K/V 的 32 个子索引压成 16 B。这给出存储减少 **70%**、逻辑载荷读取减少 **53.85%**。这些百分比不包含码本、HP、Q、RoPE、页索引、partial/LSE、输出，也不是实测 DRAM 流量或带宽收益。[C06 accounting](../evidence/c06-conditional-layer23.json)、[C09 format accounting](../evidence/c09-a13-kernel.json)

表的固定开销则增加。一个 kind、一个 loop、8 个本地 head 的 C08 表大小为：

\[
8\times32\times256\times16\times4\times2
=8\ \mathrm{MiB}.
\]

| 解码表范围 | 当前父表 | C08 预合成表 |
| --- | ---: | ---: |
| 一层、一个 loop、K+V | 1 MiB | 16 MiB |
| 一层、四个 loop、K+V | 4 MiB | 64 MiB |
| 48 层、四个 loop、单个 TP2 rank | **192 MiB** | **3072 MiB = 3 GiB** |

这里仅是**解码表**。现有生产 pool 还保存联合四个 loop 的父索引搜索表 `cb16_enc`，每 rank 另需 192 MiB；C08 仍需父索引搜索，所以这份表不能省略。若未来删除旧的独立父解码表，C08 的编码父表加预合成表是 3264 MiB；这仍不含 HP、KV 载荷、模型权重、临时张量和 allocator 开销。现有原型为比较保留了多份 baseline/control，因此不能把 3 GiB 或 3264 MiB 称为原型实际总显存。[pool 分配和 `get_kv_size_bytes`](../../../../../python/sglang/srt/mem_cache/loopvq_pool.py)、[生产容量计算](../../../../../python/sglang/srt/model_executor/pool_configurator.py)

**固定表与 token 容量的理论交点。** 只比较当前 INT4 与未来移除旧父解码表后的 C08，并令父编码表、HP 和其他固定项相同，额外解码表为 2880 MiB。每个全模型 coded token 在一个 TP2 rank 节省：

\[
(160-48)\times8\times4\times48=172032\ \mathrm{B}.
\]

因此交点为：

\[
N_{\mathrm{arena}}=\frac{2880\times2^{20}}{172032}
=17554.2857.
\]

`N_arena` 是**跨 batch 合计的压缩 arena 行容量**，不是单条上下文长度。若做按实际占用的理想账本，也可以换成合计活跃 coded token，但必须说明这是理想容量比较。生产 pool 预分配 `quant_size = 8 × (ceil(size/8)+1)`，有页对齐和额外保留页；空闲行仍占显存。不能拿实时 B×N 直接声称进程显存已节省。未来还必须把 C08 的 cell size、固定表大小及 guard page 同步写入 allocator/planner，不能仅替换 reader。

以 B16/N2048、HP8+64 为例，活跃 coded token 为 `16×1976=31,616`。按上述理想账本，48 层每 rank 的载荷节省扣除新增表后约 **2307 MiB**；这是推导值，不是完整服务显存测量。

## 5. 精度实测：必须同时看两条基线

精度目标在实验中分成两个门：

- **A：比实际原始训练 VQ 更接近同一个 BF16 teacher attention 输出。** 原始 VQ 使用其独立原码本、FP16 表和真实 `OfficialAttention` reader，不能用 residual-ft 父向量替代它。
- **B：不差于当前 INT4 残差。** 离线筛选要求 attention 输出 BF16 RMSE 和 softmax KL 均不增加。C08 实际 reader 还独立比较输出 RMSE；它没有暴露原始 VQ 内部 QK/KL，因此不捏造这些指标。

BF16 teacher 使用捕获的真实 Q 和 BF16 历史 K/V，在同一个 FP32 attention 参考路径下计算输出并舍入 BF16。下面为 C08 实际 reader、held-out 请求 8–15、layer 23、N2048 的结果；loop 编号为 0–3。RMSE 越小越接近该 teacher。

| loop | 原始 VQ 输出 RMSE | 当前 INT4 输出 RMSE | C08 输出 RMSE | C08 / 原始 VQ | C08 / 当前 INT4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.01589638 | 0.00026404 | 0.00331385 | 0.20847 | 12.55078 |
| 1 | 0.02091978 | 0.00018480 | 0.00206736 | 0.09882 | 11.18724 |
| 2 | 0.02492541 | 0.00030751 | 0.00372272 | 0.14935 | 12.10606 |
| 3 | 0.01766176 | 0.00030273 | 0.00435202 | 0.24641 | 14.37570 |

所以 C08 的误差只有原始 VQ 的 **9.88%–24.64%**，但当前 INT4 的误差又只有 C08 的约 **1/14.38–1/11.19**。不能把“C08 比原始 VQ 精度好”改写成“C08 保留了当前 INT4 精度”。C06 同 codec 的 KL 是当前 INT4 的 **47.44–89.00 倍**，也未过 B。[C08 实际 reader 数值](../evidence/c08-a13-repeat2.json)、[C06 KL 和双门](../evidence/c06-conditional-layer23.json)

C11 保持 C06 表和选择器完全冻结，不重新拟合，增加 1K、4K、8K 的 held-out 请求测试：

| 上下文 | 四个 loop 的输出 RMSE / 原始 VQ | 输出 RMSE / 当前 INT4 | A | B |
| --- | ---: | ---: | ---: | ---: |
| 1024 | 0.22979–0.43112 | 8.61925–11.25260 | 4/4 | 0/4 |
| 4096 | 0.05251–0.11751 | 5.13724–11.66197 | 4/4 | 0/4 |
| 8192 | 0.01683–0.06689 | 5.40418–11.62061 | 4/4 | 0/4 |

这支持“在更长和更短的这些快照上，A 仍成立、B 仍失败”。C11 的 candidate 是同编码恢复值的物化 attention 参考，不是宣称 B16/N2K reader 已支持并测快全部新长度。验证仍只覆盖 layer 23、每请求每 loop 的末 token query，以及 **BF16 teacher 历史**；没有将 C08 误差反馈到下一层、下一 loop、后续生成 token。[C11 结果](../evidence/c11-frozen-context-quality.json)、[冻结验证源](../frozen_conditional_quality.py)

训练和验证请求不同，检查到的最长公共训练/验证前缀为 17 token。跨上下文的同一验证请求则共享 1007 或 4079 token 的前缀；96 个 query 实例并非 96 个独立 prompt。以上 RMSE/KL 不是困惑度、任务正确率或全模型生成质量，误差比也不是模型准确率百分比。

## 6. reader 速度实测，以及测量覆盖了什么

下表各行只比较同一实验内的配对结果，硬件为 A13 NVIDIA A100-SXM4-80GB、SM80。单位为每次 attention 的中位延迟；负百分比表示该次实验中 C08 更快。

| 实验协议 | 原始 VQ | C08 consume256 | 相对原始 VQ |
| --- | ---: | ---: | ---: |
| C08 repeat2，四个 loop 的 64 MiB 表轮转 | 102.385604 μs | 102.073598 μs | −0.30474% |
| C10，四个 loop，统一 inner=1 | 103.219199 μs | 102.489603 μs | −0.70684% |
| C10，48 组不同表地址 × 四个 loop，共 192 次 attention | 101.939201 μs | 101.425068 μs | −0.50435% |

C08 单 loop 的热表测量仍比原始 VQ 慢 **0.1188%–0.4766%**，也在 3% 以内。另一个 `conditional_loc_only` 版本在同一 repeat2 四 loop 测量中慢 **7.3698%**，因此推荐的是 `consume256`，不能把两种实现混称都达标。[C08 repeat2](../evidence/c08-a13-repeat2.json)

C10 用每层独立分配的 48 份表，按真实 Ouro 的 loop 外层、core layer 内层顺序执行；所有计时 arm 都同样复制各自的表。原始 VQ 的解码表共 192 MiB，C08 共 3 GiB。1536 份独立分配的原始位和地址均检查通过。它针对大表地址集合的压力，复用了 layer 23 的 Q/KV/HP，并没有实际运行 48 层不同权重和不同数据。[C10 结果](../evidence/c10-a13-cache-stress.json)、[C10 计时源](../cache_stress_probe.py)

计时包括 HP/量化 attention、partial/LSE 和最终归约；metadata 在两个协议前一致预刷新，刷新、编码、表分配均不计入该 reader 计时。C08 repeat2 与 C10 使用不同 graph inner，不混池计算绝对加速比。C08 观测到的四 loop 表地址 sector 覆盖约 5.408 MiB，小于分配的 64 MiB；这也是补做 C10 的原因。地址 census 不是 L2 miss、命中率或实测 DRAM 流量，不能据此断言具体 cache 瓶颈。

采用的 C08 repeat2 与 C10 监控分别有 44 和 199 次采样，任务 exit 0、监控完成、无外来或身份未知 GPU 进程。早先网络中断、监控不完整的 C08 首次结果不是这里的采用依据。[C08 监控](../evidence/c08-a13-repeat2-ownership.json)、[C10 监控](../evidence/c10-a13-ownership.json)

因此，这里得到的是 **新 codec reader 接近原始 VQ 的实测点**。它不等于完整服务吞吐通过，也不替代“不改残差格式”的 F 系列目标；约 0.5% 的单次实验中位差也不构成跨设备、跨负载恒定更快的保证。

## 7. 训练和在线 flush 的成本不能省略

C06 完整离线拟合/筛选/写盘耗时 23.18 s，torch 峰值分配 2,176,841,216 B；这是一层和当前小训练集的实验总耗时，不是全模型训练成本。C08 repeat2 每个 loop 对全部 16 请求执行 Python/Torch 子索引选择、打包、恢复和检查，未计时的准备区间为 **1.411–1.508 s**。这些区间包含验证与同步，既不是优化后的 encoder 延迟，也不能按 token 数直接缩放为线上八 token flush 延迟。[C06](../evidence/c06-conditional-layer23.json)、[C08](../evidence/c08-a13-repeat2.json)

生产 decode 当前每八个 token 将旧 HP 页编码到压缩区：先联合四个 loop 找父索引，再产生 INT4 残差。若部署 C08，仍需要父索引搜索，随后为每个 loop 执行 K 的 256 组合搜索和 V 的 16 候选搜索，再存 child nibble。**预合成只消除了 attention 内的恢复，不会免费消除新 token 的编码工作。** `[16×16]` 联合 K 搜索目前是质量筛选用的精确枚举实现，尚无生产 CUDA encoder 或线上周期性 flush 测量。

还有一个具体的接口工作：K 的 served-loss 选择依赖 token 的绝对 RoPE 位置。现有 flush plan 传递 `src_hp_slot`、`dst_quant_slots`、`valid_mask`，并未显式带位置；allocator 虽然在构造 `flush_updates` 时知道逻辑 `start`，新 encoder 仍需安全传递对应位置，不能把会复用的 HP 环形槽位直接当成 RoPE 位置。原型使用快照中的已知位置，尚未完成这个服务接线。[`vq_flush_k/v`](../../../../../python/sglang/srt/mem_cache/loopvq_pool.py)、[flush plan 构造](../../../../../python/sglang/srt/mem_cache/loopvq_allocator.py)

## 8. C09 与 C08 的关系，以及选择范围

C09 保留 C08 所有 BF16 表值，按每个 head/group 的原始 16-bit 位模式精确去重，再让缓存直接保存 uint16 表项编号。它省掉 reader 的父/子两次索引读取与组合，并压小表；没有提升 C08 的精度。检查覆盖 8,388,608 个原表向量，实际 reader 输出/partial/LSE 与 C08 完全一致。

当前 layer 23 表的 K 最大 unique 数为 541，V 为 511；采用 K pitch 544、V pitch 512。四 loop K/V 表从 64 MiB 缩到 **8.25 MiB**，若其他层也使用这一 pitch，48 层就是 **396 MiB**。这是 layer 23 的统计和外推，不是全部层拟合后的保证。[C09 census](../evidence/c09-table-census.json)、[转换器与 reader probe](../compact_conditional_probe.py)

C09 在同一 C10 192 次序列中为 **101.213336 μs**，比 C08 的 101.425068 μs 快约 **0.20876%**。但 C09 直接索引总计 **4 bit/元素**，每 token/head/loop 存 128 B，而 C08 是 48 B；不能把 C08 的 1 bit 残差容量标签沿用到 C09。

以当前 31,616 个活跃 coded token 做理想账本，C09 相对 C08 每 core layer 增加 77.1875 MiB 载荷、减少 55.75 MiB 解码表，净增 **21.4375 MiB**；48 层为 **1029 MiB/rank**，还没有计 encoder 映射。当前 C09 encoder 实际仍读取 C08 展开表做子项选择，再通过映射改写 direct ID；每层映射另需 16 MiB，48 层外推 768 MiB。因此“396 MiB 解码表 + 768 MiB 映射”不能冒充当前完整 C09 encoder 的总表占用，展开表依赖尚未去掉。[C09 实测及 accounting](../evidence/c09-a13-kernel.json)

在 B16/N2K 及较多合计 KV 的方向上，C08 更适合作为第一个完整模型集成实验：已测 reader 几乎同速，缓存载荷较小。对于较小预分配 arena、固定大表占用更敏感的场景，未来能直接通过 compact 表与映射执行选择的 C09 encoder 值得考虑；该 encoder 尚未实现和测量。不能只按 0.21% 的 reader 数字选择全模型部署方案。

## 9. 当前建议和证据边界

若要求保住当前 INT4 的精度，应继续保留 INT4，并使用固定格式优化路线。C08 的 B 门已经明确失败；不能为了 reader 速度把这项退化隐藏掉。

若用户接受“比原始 VQ 更接近 BF16、attention 接近原始 VQ”的新格式目标，C08 已提供值得继续集成的实测方案。下一次完整集成必须同时覆盖所有 48 层的表拟合、独立任务/困惑度与生成质量、压缩历史反馈、真实八 token flush encoder、绝对位置传递、各 batch/context 的 dispatch 与 fallback，以及实际 pool/planner 和服务吞吐。现在不宣称这些项目已经通过，也不继续启动新的 codec 实验。

主要冻结来源：C06 拟合与选择器提交 `566e5dbfdae91706353ef9b3a84159a12bba6a19`；采用的 C08 repeat2 提交 `3205b828ffa616628966c533df91c3f0f2b45ebb`；C09 提交 `22e4a782c04f3f525e4bea9de932a88acb387a38`；C10/C11 提交 `bb841ead6b84d111c16141868293e9b82aa53412`。所有 reader/跨上下文测试重用同一 C06 表，SHA-256 为 `94df6794bd791c6606b99540aada5fb55fe7677933eda1ccce6094880cb612df`。各 JSON 同时记录快照、原始/残差码本和 helper 哈希，避免把不同训练 bundle 或不同数值合同拼成一个结论。
