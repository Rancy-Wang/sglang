# Raven 与 Huginn 的 Stage 2 DFlash2 评测

**56/56 个单元已结算，216 个方法段中 204 个有效，共 60,012 个有效请求，零回撤。Huginn B16 整批中有 4 个 AR 容量不足，对应 8 个加速测点缺配对基线。16 个 B4 尾段单独列出。**

[同卡汇总](main-summary.csv) · [分段状态](matrix-status.csv) · [排除清单](excluded-units.csv) · [记录](record.md)

## 主要结果

在 A12 和 A13 的 NVIDIA A100-SXM4-80GB 上，Raven 的 28 个可配对整批均由 LCSH 取得最高解码吞吐，Huginn 的 24 个可配对整批均由 Pure DFlash2 取得最高解码吞吐。Huginn 上 LCSH 的接受长度中位数更高，但每秒输出的 token 更少。

下表按数据集与批量组合等权统计。先用同卡 AR 计算每个整批的倍速，再对各列分别取中位数。排除 16 个尾批和 4 个 Huginn B16 容量不足的整批，逐项结果保留在后文。

| 模型 | 策略 | 有效整批 | Pure 倍速 | Pure AL | LCSH 倍速 | LCSH AL |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Raven | greedy | 14 | 3.36× | 6.32 | 5.17× | 7.70 |
| Raven | sampling | 14 | 2.65× | 5.17 | 4.57× | 7.29 |
| Huginn | greedy | 12 | 5.51× | 6.35 | 4.93× | 6.49 |
| Huginn | sampling | 12 | 4.81× | 5.49 | 4.37× | 5.72 |

**标准 BF16 服务的 greedy 输出未达到逐 token 一致。** 计入尾批后，Raven 两种加速方法各有约 60% 的请求与 AR 的输出或停止状态不同，Huginn 约为 38% 至 39%。分歧会改变后续生成和停止长度。下文给出停止差异和 24 处首差的重放结果。采样检查覆盖接受与残差单测、在线接受率及服务执行路径，未证明完整输出分布等价。

按同一 UUID 上的整段 decode tokens/s 计算每行倍速。AL 为每活跃行验证周期的输出 token 数，去掉预填充首 token。上限 2,048，按停止符结束，MT-Bench 第二轮共用 AR 历史并遵守上下文预算。BBH 全部排除。各行的 GPU UUID、接受率、prefill、decode、端到端时间及 token 数见汇总 CSV。

## Raven-Llama-3.2

- dflash2 的 greedy 对比共 5,329 条，有 3,176 条输出或停止状态与 AR 存在差异，含 1,989 条停止位置或原因不同。
- lcsh-dflash2 的 greedy 对比共 5,329 条，有 3,192 条输出或停止状态与 AR 存在差异，含 2,044 条停止位置或原因不同。

| 数据集 | 策略 | B / 分段 | GPU | AR tok/s | Pure 倍速 | AL | LCSH 倍速 | AL |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| AIME25 | greedy | 1 | A13:1 | 35.41 | 3.23× | 5.70 | 5.13× | 7.58 |
| AIME25 | sampling | 1 | A12:6 | 35.35 | 2.60× | 4.61 | 4.57× | 7.18 |
| MT-Bench | greedy | 1 | A13:6 | 34.03 | 3.07× | 6.39 | 5.31× | 7.69 |
| MT-Bench | sampling | 1 | A13:3 | 34.15 | 2.32× | 4.68 | 4.46× | 6.89 |
| HumanEval | greedy | 1 | A12:6 | 35.03 | 3.72× | 6.92 | 5.32× | 7.80 |
| HumanEval | sampling | 1 | A13:5 | 34.75 | 3.10× | 5.74 | 4.74× | 7.32 |
| HumanEval | greedy | 2 | A12:0 | 56.65 | 3.61× | 6.98 | 5.28× | 7.81 |
| HumanEval | sampling | 2 | A13:4 | 54.89 | 2.87× | 5.66 | 5.09× | 7.42 |
| HumanEval | greedy | 4 | A13:2 | 104.49 | 3.17× | 6.91 | 4.99× | 7.80 |
| HumanEval | sampling | 4 | A13:3 | 100.92 | 2.42× | 5.60 | 4.55× | 7.42 |
| HumanEval | greedy | 8 | A13:4 | 195.05 | 2.68× | 6.96 | 4.53× | 7.81 |
| HumanEval | greedy | 8 尾批 4 | A13:4 | 81.40 | 3.67× | 6.81 | 5.07× | 7.65 |
| HumanEval | sampling | 8 | A13:1 | 194.55 | 2.06× | 5.87 | 3.78× | 7.39 |
| HumanEval | sampling | 8 尾批 4 | A13:1 | 74.58 | 4.11× | 6.38 | 5.96× | 7.29 |
| HumanEval | greedy | 16 | A13:3 | 356.29 | 2.15× | 6.99 | 3.48× | 7.81 |
| HumanEval | greedy | 16 尾批 4 | A13:3 | 81.33 | 3.68× | 6.81 | 5.07× | 7.65 |
| HumanEval | sampling | 16 | A13:5 | 341.81 | 1.64× | 5.70 | 3.09× | 7.46 |
| HumanEval | sampling | 16 尾批 4 | A13:5 | 74.46 | 4.03× | 6.04 | 6.55× | 7.21 |
| MATH-500 | greedy | 1 | A12:6 | 35.61 | 3.64× | 6.26 | 5.19× | 7.68 |
| MATH-500 | sampling | 1 | A13:2 | 35.53 | 3.06× | 5.16 | 4.61× | 7.22 |
| MATH-500 | greedy | 2 | A13:5 | 45.84 | 3.56× | 6.21 | 5.17× | 7.67 |
| MATH-500 | sampling | 2 | A12:6 | 46.39 | 3.03× | 5.18 | 4.86× | 7.29 |
| MATH-500 | greedy | 4 | A13:3 | 65.76 | 3.46× | 6.20 | 5.18× | 7.68 |
| MATH-500 | sampling | 4 | A13:7 | 69.13 | 2.74× | 5.14 | 4.56× | 7.27 |
| MATH-500 | greedy | 8 | A12:0 | 103.69 | 3.28× | 6.10 | 5.05× | 7.67 |
| MATH-500 | greedy | 8 尾批 4 | A12:0 | 62.91 | 4.25× | 5.79 | 4.59× | 7.41 |
| MATH-500 | sampling | 8 | A13:4 | 105.72 | 2.57× | 5.14 | 4.26× | 7.29 |
| MATH-500 | sampling | 8 尾批 4 | A13:4 | 108.97 | 1.51× | 5.03 | 2.65× | 7.55 |
| MATH-500 | greedy | 16 | A12:7 | 195.86 | 2.84× | 6.24 | 4.37× | 7.67 |
| MATH-500 | greedy | 16 尾批 4 | A12:7 | 63.00 | 4.78× | 6.19 | 6.37× | 7.61 |
| MATH-500 | sampling | 16 | A13:5 | 172.39 | 2.32× | 5.19 | 3.98× | 7.29 |
| MATH-500 | sampling | 16 尾批 4 | A13:5 | 65.02 | 2.69× | 5.80 | 4.14× | 7.57 |
| MBPP | greedy | 1 | A13:6 | 35.54 | 3.43× | 6.07 | 5.19× | 7.71 |
| MBPP | sampling | 1 | A13:7 | 35.28 | 2.70× | 4.71 | 4.61× | 7.21 |
| GSM8K | greedy | 1 | A13:1 | 35.48 | 3.83× | 6.82 | 5.23× | 7.74 |
| GSM8K | sampling | 1 | A12:3 | 35.39 | 2.96× | 5.11 | 4.58× | 7.18 |

## Huginn-3.5B

- dflash2 的 greedy 对比共 4,673 条，有 1,789 条输出或停止状态与 AR 存在差异，含 1,462 条停止位置或原因不同。
- lcsh-dflash2 的 greedy 对比共 4,673 条，有 1,828 条输出或停止状态与 AR 存在差异，含 1,505 条停止位置或原因不同。

| 数据集 | 策略 | B / 分段 | GPU | AR tok/s | Pure 倍速 | AL | LCSH 倍速 | AL |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| AIME25 | greedy | 1 | A12:0 | 13.07 | 5.08× | 5.76 | 4.70× | 6.08 |
| AIME25 | sampling | 1 | A13:6 | 12.96 | 4.67× | 5.31 | 4.31× | 5.66 |
| MT-Bench | greedy | 1 | A12:6 | 13.03 | 4.52× | 5.17 | 4.32× | 5.60 |
| MT-Bench | sampling | 1 | A13:5 | 12.99 | 3.50× | 3.93 | 3.42× | 4.49 |
| HumanEval | greedy | 1 | A13:1 | 13.07 | 5.86× | 6.69 | 5.16× | 6.68 |
| HumanEval | sampling | 1 | A13:5 | 13.18 | 4.91× | 5.46 | 4.42× | 5.85 |
| HumanEval | greedy | 2 | A13:6 | 14.82 | 5.95× | 6.65 | 5.08× | 6.49 |
| HumanEval | sampling | 2 | A13:4 | 16.89 | 5.03× | 5.52 | 4.55× | 5.78 |
| HumanEval | greedy | 4 | A12:6 | 17.14 | 6.14× | 6.86 | 5.27× | 6.66 |
| HumanEval | sampling | 4 | A13:5 | 24.59 | 4.80× | 5.23 | 3.88× | 5.63 |
| HumanEval | greedy | 8 | A13:1 | 22.62 | 5.60× | 6.79 | 5.19× | 6.62 |
| HumanEval | greedy | 8 尾批 4 | A13:1 | 33.05 | 6.10× | 6.61 | 5.06× | 6.55 |
| HumanEval | sampling | 8 | A13:2 | 31.80 | 4.83× | 5.55 | 3.74× | 5.67 |
| HumanEval | sampling | 8 尾批 4 | A13:2 | 41.86 | 2.67× | 4.96 | 2.60× | 5.67 |
| HumanEval | greedy | 16 | 见状态表 | capacity | blocked_ar | — | blocked_ar | — |
| HumanEval | greedy | 16 尾批 4 | A12:7 | 33.03 | 6.08× | 6.61 | 5.05× | 6.55 |
| HumanEval | sampling | 16 | 见状态表 | capacity | blocked_ar | — | blocked_ar | — |
| HumanEval | sampling | 16 尾批 4 | A12:0 | 25.88 | 5.32× | 5.52 | 2.46× | 4.62 |
| MATH-500 | greedy | 1 | A12:0 | 13.10 | 5.56× | 6.34 | 5.02× | 6.51 |
| MATH-500 | sampling | 1 | A12:7 | 13.07 | 5.08× | 5.74 | 4.51× | 5.93 |
| MATH-500 | greedy | 2 | A13:4 | 17.20 | 5.59× | 6.35 | 4.94× | 6.41 |
| MATH-500 | sampling | 2 | A13:3 | 16.74 | 5.11× | 5.72 | 4.52× | 5.87 |
| MATH-500 | greedy | 4 | A13:1 | 24.40 | 5.46× | 6.37 | 4.91× | 6.49 |
| MATH-500 | sampling | 4 | A12:7 | 23.38 | 5.09× | 5.71 | 4.46× | 5.92 |
| MATH-500 | greedy | 8 | A12:3 | 36.22 | 5.12× | 6.35 | 4.81× | 6.49 |
| MATH-500 | greedy | 8 尾批 4 | A12:3 | 31.54 | 6.67× | 6.93 | 5.15× | 6.64 |
| MATH-500 | sampling | 8 | A13:7 | 33.36 | 4.66× | 5.67 | 4.62× | 5.92 |
| MATH-500 | sampling | 8 尾批 4 | A13:7 | 27.42 | 3.19× | 5.33 | 5.27× | 6.27 |
| MATH-500 | greedy | 16 | 见状态表 | capacity | blocked_ar | — | blocked_ar | — |
| MATH-500 | greedy | 16 尾批 4 | A13:6 | 31.46 | 6.69× | 6.93 | 6.26× | 6.97 |
| MATH-500 | sampling | 16 | 见状态表 | capacity | blocked_ar | — | blocked_ar | — |
| MATH-500 | sampling | 16 尾批 4 | A13:5 | 29.41 | 3.96× | 4.57 | 4.63× | 5.33 |
| MBPP | greedy | 1 | A13:5 | 13.22 | 5.33× | 5.92 | 4.63× | 6.04 |
| MBPP | sampling | 1 | A13:2 | 13.27 | 4.31× | 4.76 | 4.04× | 5.36 |
| GSM8K | greedy | 1 | A13:5 | 13.30 | 5.00× | 5.53 | 4.17× | 5.46 |
| GSM8K | sampling | 1 | A13:2 | 13.29 | 4.55× | 5.01 | 3.90× | 5.18 |

完整主表只记录 greedy 首差和停止差异，未逐条采集 logits。下方门禁中的同分分析只适用于复验过的样例。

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

[Huginn B16 full](evidence/r3-gate2-huginn-capacity.json) 实测全深度 KV 池为 24,115 个 token，16 条满长请求合计需要 40,565 个位置。服务允许 17 个请求，实际先 9 路再 7 路，没有达到满载，触发 CapacityError，AR 记 capacity，两个加速方法记 blocked_ar。主表对每个 full 段实际运行 AR 后独立判定，尾批单列。

Huginn B8 的 Pure 仅 1.05×，AL 2.11，8 条中 7 条在前 635 个位置内已生成停止符。强制继续生成使测量包含大量停止符后的输出。[首次停止位置](evidence/r3-gate2-stop-diagnostics.json)、[Raven 原始汇总](evidence/r3-gate2-raven.json)、[Huginn 原始汇总](evidence/r3-gate2-huginn.json) 可供复核。

## 主表归档

按[最终状态](evidence/r6-final-status.json)，A12 完成 17 个单元，A13 完成 39 个。逐份复查 39,330 个批次文件，60,012 个请求 ID 均唯一，输入与原始数据摘要、同卡绑定及 204 个测点的重算指标均一致，见[核对结果](evidence/r6-raw-verification.json)。

本次 [CPU 回归](evidence/r3-cpu.txt)通过 Raven/Huginn 5 项、Dory 7 项和 Ouro 4 项。额外运行的历史迁移测试 test_raven.py 有 2 个错误、1 个失败，均在基线 caf809e724 复现。[基线对照](evidence/r1-legacy-comparison.txt)记录了缺少 vllm、旧权重夹具缺 layout 和层数期望不同的问题。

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
