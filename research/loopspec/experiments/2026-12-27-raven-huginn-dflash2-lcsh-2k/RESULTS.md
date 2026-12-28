# Raven 与 Huginn 的 Stage 2 DFlash2 评测

**门禁通过，56 单元主表进行中。** 以下均为 A13 的门禁实测。正式数据按 6 个 benchmark、2 种解码策略和指定 batch 分组，在同一物理 GPU 上依次测 AR、Pure DFlash2、LCSH。正式结果将以 56 份完整单元记录和 216 个分段方法状态为准。

运行提交 `5fd83a2299127e577f016b9c98b0ea5bdf2f6d46`，目标固定 R=32、position 初始化，使用 BF16、DFlash2 块长 8、LCSH 验证宽度 8。冻结输入沿用 Track A。Raven 原始续写的停止 ID 为 128001、128009，Huginn 为 65505、65508。软件环境见 [A13](evidence/r3-environment-a13.json) 和 [A12](evidence/r3-environment-a12.json)。

## Gate 0　五个特征、RoPE 与草稿

在 A13 A100-SXM4-80GB 上，[Raven](evidence/r3-gate0-raven.json) 和 [Huginn](evidence/r3-gate0-huginn.json) 的五个预填充特征、固定与混合阶段写入、目标 logits、独立构造的五层旋转缓存和单步草稿 logits 均测得最大绝对差 0。Raven 的 llama3 配置无需改写。单步对照共用 PagedMQAttention 的注意力几何，分别执行 Pure 的模型 forward 与 HybridTailGraph。端到端服务另由 Gate 1 覆盖。

## Gate 1　同卡 HTTP SSE 短测

每组为 MATH-500 前两题，B1，单次预热 32，逐题最多 128 个输出 token。速度使用请求流的整段 decode tokens/s，倍速为该方法除以同 UUID 配对 AR。AL 为去掉每条首 token 后的输出总数除以活跃行验证次数，包含每轮的额外 token。LCSH greedy 门禁额外在图中保存验证器分数，独立重放读回，主表关闭探针。

| 模型 | 策略 | AR tok/s | Pure 倍速 | Pure AL | LCSH 倍速 | LCSH AL | LCSH tail 次数 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Raven | greedy | 36.98 | 3.73× | 5.40 | 4.65× | 7.06 | 9 |
| Raven | sampling | 36.64 | 3.69× | 5.40 | 3.76× | 6.05 | 26 |
| Huginn | greedy | 13.37 | 4.39× | 4.79 | 4.32× | 5.64 | 26 |
| Huginn | sampling | 13.32 | 3.94× | 4.31 | 4.46× | 6.05 | 26 |

[Raven](evidence/r3-gate1-raven.json) 和 [Huginn](evidence/r3-gate1-huginn.json) 的 12 个测点共 1,387 次 decode 全部命中 CUDA Graph，零回撤。两个加速方法的 greedy 输出相互一致，停止位与 AR 均相同。Huginn 和 AR 对齐 256/256，Raven 为 255/256。Raven 第一题第 3 个 token 处，AR 的 16533 和 37942 同为 16.625，选择了 16533。两种验证器将 37942 评为 16.75，领先 0.125，恰好一个 BF16 间隔。各自选择均为目标 argmax，随后全对齐。详见[逐位比较](evidence/r3-greedy-comparison.json)。采样使用 T=1、top_p=0.7、top_k=-1。接受与残差的[分层单测](evidence/r3-cpu.txt)通过，短测只能检验服务路径和接受率。

## Gate 2　长序列容量

选 MATH-500 最长的一组输入，尾批用最后四题。每条强制生成 2,048 个 token，忽略停止符。下表中三项数值始终按 AR、Pure、LCSH 排列。

| 模型及实际 B | 各方法输出量 | 并发峰值 | 满载秒数 | 整段 decode tok/s | 回撤 |
| --- | ---: | --- | --- | --- | --- |
| Raven 16 | 32,768 | 16 / 16 / 16 | 74.02 / 32.97 / 21.23 | 442.45 / 619.52 / 1,482.56 | 0 / 0 / 0 |
| Huginn 8 | 16,384 | 8 / 8 / 8 | 209.88 / 42.38 / 43.27 | 78.02 / 81.91 / 255.62 | 0 / 0 / 0 |
| Huginn 尾批 4 | 8,192 | 4 / 4 / 4 | 171.21 / 31.74 / 34.41 | 47.82 / 103.39 / 178.13 | 0 / 0 / 0 |

[Huginn B16 full](evidence/r3-gate2-huginn-capacity.json) 实测全深度 KV 池为 24,115 个 token，16 条满长请求合计需要 40,565 个位置。服务允许 17 个请求，实际先 9 路再 7 路，没有达到满载，触发 CapacityError，AR 记 capacity，两个加速方法记 blocked_ar。主表将对每个 full 段实际运行 AR 后独立判定，尾批单列。

Huginn B8 的 Pure 仅 1.05×，AL 2.11，8 条中 7 条在前 635 个位置内已生成停止符。强制继续生成使测量包含大量停止符后的输出。[首次停止位置](evidence/r3-gate2-stop-diagnostics.json)、[Raven 原始汇总](evidence/r3-gate2-raven.json)、[Huginn 原始汇总](evidence/r3-gate2-huginn.json) 可供复核。

## 主表归档

共享目录为 `/homes/ruoxi07/local/lcs/data_for_paper/max2048/raven-huginn-dflash2-lcsh-5fd83a2299127e577f016b9c98b0ea5bdf2f6d46/`。在此目录中核对 status.json、main-summary.csv、matrix-status.csv、excluded-units.csv 和 heartbeat-a12.json、heartbeat-a13.json。原始请求与服务日志保留在集群。执行历史见[任务记录](record.md)。

## 主表的 greedy 差异与补充重放

**这组倍速描述标准 BF16 服务的实测吞吐，无法据此宣称与 AR 逐 token 无损。** 下表将同一题的不同批量、不同轮次分别计为一次请求。差异指请求中至少有一个输出 ID 或停止状态不同，停止差异包含长度或停止原因变化。首差中位位置从零起算，只统计有差异的请求。

| 模型 | 方法 | 差异请求 / 总请求 | 差异比例 | 停止差异 | 首差中位位置 | 首 token 不同 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Raven | Pure | 3,176 / 5,329 | 59.60% | 1,989 | 90 | 7 |
| Raven | LCSH | 3,192 / 5,329 | 59.90% | 2,044 | 88 | 4 |
| Huginn | Pure | 1,789 / 4,673 | 38.28% | 1,462 | 76 | 2 |
| Huginn | LCSH | 1,828 / 4,673 | 39.12% | 1,505 | 76.5 | 1 |

所有 B1 组的第一个 token 都与 AR 一致。完整统计见[请求级核对](evidence/r6-greedy-and-reassignment.json)。对 GSM8K B1，按两方法首差相同、首差不同、仅 Pure 首差、仅 LCSH 首差四组，从各模型每组取按原顺序最早的两条且首差在第 1 至 127 位的请求。每条独立重放至多 128 个 token，使用与主表相同的输入、停止符、模型与运行提交。诊断在主表之外进行，重放速度不计入主表。

- [Raven](evidence/r6-raven-scores.json) 与 [Huginn](evidence/r6-huginn-scores.json) 的 16 条请求、三种方法共 48 条前缀均与各自主表输出相同。AR 及两验证器共核对 5,982 个目标选择位置，均选中本路径 argmax。
- 24 处方法相对 AR 的首差全部复现。22 处符合双侧前两名同分或分差不超过一个 BF16 间隔的检查。另两处有一侧的另一候选排第三，分差达到两个间隔。两例各候选自身的跨路径分数移动均为一个间隔。该现象与有限精度下的排序变化相符，不能推断所有请求的分歧都来自量化。
- Raven 第 11 题（索引从 0 起）第 102 位，AR 的 24735、25392 同为 23.0，LCSH 分别为 22.875、23.125。Huginn 第 2 题第 32 位，AR 的 2453、305 分别为 16.5、16.25，Pure 则同为 16.375。这两处均保留为超出原门限的例外。该样本按差异选取，不能估计总体近同分占比，也不能解释大批量的首 token 差异。

## 运行与样本取舍

Huginn 的 HumanEval 与 MATH-500 在 B16 的两种模式下均发生真实 AR 容量失败，见[主表现场日志摘要](evidence/r6-main-capacity.json)。自然停止时这四个服务的 decode 日志中最高观测并发为 14，KV 池容量为 24,114 至 24,117，压力测试另见 Gate 2。没有为缺失的 full 段计算加速比。

Raven HumanEval B8 采样首次在 A12:6 完成 full 后、开始尾批前遭抢占。为避免跨卡拼接，在复测前已将原尝试的绑定、原始结果、三个旧方法点和当时的表单独归档。所有方法和两个分段从头在 A13:1 同一 UUID 重跑。其余 55 个单元的 210 个方法状态与重派前逐文件 SHA256 相同。
