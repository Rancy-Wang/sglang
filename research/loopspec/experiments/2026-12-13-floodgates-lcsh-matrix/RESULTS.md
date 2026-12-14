# Floodgates 与 LCSH-DFlash2 验收进度

**原生服务验收中，Stage 2 未启动。** 使用独立执行器得到的 fg-plain、fg-fixed、fg-cost 数字以及跨时钟比值均已作废。旧版 CSV 与 record.md 只留作审计存档，不能用于主表、验收或加速比。

## 当前验收范围

仅使用主表的七个数据集。Floodgates 与官方配对、LCS 与 LCSH-DFlash2 对照均取 MATH-500、HumanEval 的固定前 16 题。每项 B=1、2、4、8、16，每批重复三次，Greedy 和 Sampling 分开。四个模型的七集冒烟均为 B=1，另用 GSM8K B=1 检查 Sampling 分布。不再生成、读取或调度任何额外前缀，也不另占卡测试长序列。模型的滑动窗口配置保留。

同物理 GPU 的 SGLang 方法统一走 /generate，官方实现只作独立的算法与耗时分解对照。精确同分须有计时 AR 原始分数且停止一致，非零首差同时受 1% 和 1 BF16 ULP 限制。历史混合任务数据不合入新计划。

## 七集实测进度，3466201c6

12 月 14 日 11:44 北京时间。新版已启动，尚未通过全部验收。 [已完成的方法汇总](stage1-native-3466201c6.csv) 共 12 行。同一行比较使用同一主机、物理 UUID 和输入，完整 UUID 见 CSV。G 为 Greedy，S 为 Sampling。

四模型 Greedy 的 AR、Fixed、Cost 已有七集短样本，每项均完成 8 请求。完整组验收还要看其余方法。A12 的两组 Ouro 在切换至 LoopSpec 时，原卡出现其他进程，启动被拦截，已重新排入原 UUID 队列。

### 七集短样本

每集取首条，MT-Bench 两轮，B=1，每项合计 8 请求。吞吐按解码 token 总数除以整批对齐窗口总秒数。抽样冒烟只检查运行和计量，另做分布检验。

|模型|模式|方法|UUID|tok/s|对 AR 倍率|长度|接受率 %|精确同分|非零近并列|可比位置|未决|
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Huginn-3.5B|G|ar|39c78864|13.10|1.00|1.00|—|0|0|170|0|
|Huginn-3.5B|G|fg-fixed|39c78864|29.13|2.22|2.38|12.1|0|0|170|0|
|Huginn-3.5B|G|fg-cost|39c78864|29.66|2.26|2.38|27.7|0|0|170|0|
|Ouro-1.4B-Thinking|G|ar|5a664f81|74.59|1.00|1.00|—|0|0|192|0|
|Ouro-1.4B-Thinking|G|fg-fixed|5a664f81|243.13|3.26|3.76|37.5|1|1|162|0|
|Ouro-1.4B-Thinking|G|fg-cost|5a664f81|243.70|3.27|3.76|43.5|1|1|162|0|
|Ouro-2.6B-Thinking|G|ar|25a02b46|40.23|1.00|1.00|—|0|0|192|0|
|Ouro-2.6B-Thinking|G|fg-fixed|25a02b46|142.51|3.54|4.18|44.9|0|0|192|0|
|Ouro-2.6B-Thinking|G|fg-cost|25a02b46|142.21|3.53|4.18|50.2|0|0|192|0|
|Raven-Llama-3.2|G|ar|0018860f|35.19|1.00|1.00|—|0|0|192|0|
|Raven-Llama-3.2|G|fg-fixed|0018860f|77.66|2.21|2.59|15.3|1|0|171|0|
|Raven-Llama-3.2|G|fg-cost|0018860f|78.70|2.24|2.52|28.6|0|0|192|0|

## 上一版真实数据诊断，394d5b2d7

以下仅保留此版的七集短样本及真实问题的首差证据。原组已停止派工。B=4 原生与官方 Fixed 各有 2 次 2 ULP 首差，均未通过。A12 GPU-5a664f81 上，原生 MATH-500 的索引 15 在输出位置 34 两次选择 288，计时 AR 选择 35457，两词分别为 21.625、21.875。官方的两次超限来自另外两题。均以零为起始索引。此版的结果不能签发主表。

### 七集短样本历史快照

12 月 14 日 11:22 北京时间。[逐方法汇总](stage1-native-394d5b2d7.csv) 是同卡测量，另有[已结束各组的逐数据集汇总](stage1-by-dataset-394d5b2d7.csv)。G 为 Greedy，S 为 Sampling。七集各取首条，MT-Bench 两轮，B=1，每项合计 8 个请求。吞吐为解码 token 总数除以整批对齐窗口总秒数。UUID 仅显示前八位，完整 UUID、原始计数、时长和输入摘要在 CSV。短样本不替代采样分布检验。

|模型|模式|方法|UUID|tok/s|对 AR 倍率|长度|接受率 %|精确同分|非零近并列|可比位置|未决|
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Huginn-3.5B|G|ar|dd758a5b|13.27|1.00|1.00|—|0|0|170|0|
|Huginn-3.5B|G|fg-fixed|dd758a5b|28.82|2.17|2.38|12.1|0|0|170|0|
|Huginn-3.5B|G|fg-cost|dd758a5b|29.46|2.22|2.38|28.1|0|0|170|0|
|Huginn-3.5B|G|loopspec|dd758a5b|29.26|2.21|0.09|78.4|0|0|170|0|
|Huginn-3.5B|G|lcs|dd758a5b|37.41|2.82|3.60|52.9|0|0|170|0|
|Ouro-1.4B-Thinking|G|ar|0018860f|80.41|1.00|1.00|—|0|0|192|0|
|Ouro-1.4B-Thinking|G|fg-fixed|0018860f|243.10|3.02|3.76|37.5|1|1|162|0|
|Ouro-1.4B-Thinking|G|fg-cost|0018860f|244.31|3.04|3.76|43.1|1|1|162|0|
|Ouro-1.4B-Thinking|G|loopspec|0018860f|155.72|1.94|0.66|87.5|0|0|192|0|
|Ouro-1.4B-Thinking|G|lcs|0018860f|220.87|2.75|2.92|84.6|1|0|183|0|
|Ouro-2.6B-Thinking|G|ar|77884f42|42.29|1.00|1.00|—|0|0|192|0|
|Ouro-2.6B-Thinking|G|fg-fixed|77884f42|141.94|3.36|4.18|44.9|0|0|192|0|
|Ouro-2.6B-Thinking|G|fg-cost|77884f42|141.70|3.35|4.18|50.2|0|0|192|0|
|Ouro-2.6B-Thinking|G|loopspec|77884f42|109.46|2.59|0.78|95.1|0|1|180|0|
|Ouro-2.6B-Thinking|G|lcs|77884f42|117.39|2.78|2.88|81.6|1|0|171|0|
|Ouro-2.6B-Thinking|G|dflash2|77884f42|79.49|1.88|2.97|30.6|1|0|171|0|
|Ouro-2.6B-Thinking|G|lcsh-dflash2|77884f42|139.13|3.29|3.68|45.9|1|0|171|0|
|Raven-Llama-3.2|G|ar|c078abcf|34.65|1.00|1.00|—|0|0|192|0|
|Raven-Llama-3.2|G|fg-fixed|c078abcf|74.13|2.14|2.59|15.3|1|0|171|0|
|Raven-Llama-3.2|G|fg-cost|c078abcf|75.12|2.17|2.52|28.8|0|0|192|0|
|Raven-Llama-3.2|G|loopspec|c078abcf|87.63|2.53|0.16|95.7|2|0|170|0|
|Raven-Llama-3.2|G|lcs|c078abcf|115.41|3.33|4.84|83.4|2|0|170|0|
|Huginn-3.5B|S|ar|dd758a5b|13.29|1.00|1.00|—|—|—|—|—|
|Huginn-3.5B|S|fg-fixed|dd758a5b|23.46|1.77|1.96|8.6|—|—|—|—|
|Huginn-3.5B|S|fg-cost|dd758a5b|23.93|1.80|1.96|16.8|—|—|—|—|
|Ouro-1.4B-Thinking|S|ar|0018860f|79.74|1.00|1.00|—|—|—|—|—|
|Ouro-1.4B-Thinking|S|fg-fixed|0018860f|241.82|3.03|3.91|40.4|—|—|—|—|
|Ouro-1.4B-Thinking|S|fg-cost|0018860f|239.24|3.00|3.91|42.6|—|—|—|—|
|Ouro-1.4B-Thinking|S|loopspec|0018860f|111.59|1.40|0.66|85.9|—|—|—|—|
|Ouro-1.4B-Thinking|S|lcs|0018860f|173.11|2.17|2.71|84.7|—|—|—|—|
|Ouro-2.6B-Thinking|S|ar|77884f42|41.74|1.00|1.00|—|—|—|—|—|
|Ouro-2.6B-Thinking|S|fg-fixed|77884f42|129.46|3.10|3.91|40.7|—|—|—|—|

### 计时 AR 与重放核对

- B=2 MATH-500 第二行，5-0-1.json 的索引 58。计时赢家 1048，重放赢家 11495，计时两词均为 20.75。精确同分单列。
- B=2 HumanEval 第二行，10-0-0.json 的索引 43。计时请求中 4420 为 22.500、378 为 22.375。重放时两者同为 22.375。使用计时原始分数，该首差计入非零 1 ULP。其余两次计时与重放均选择 378。上个提交的同一位置缺少证据，仍未豁免。
- Raven 的 LoopSpec、LCS 各有 2/170 处精确同分，非零首差均为 0，停止一致。LoopSpec 的周期按 Pipeline.plan 推进计数，部分周期没有提交，长度可小于 1。

## 主表口径

**12 月 14 日修订**　只有 MATH-500 和 HumanEval 测五档 B，AIME25 与其余四集仅 B=1。旧 AIME25 批量记录只用于追溯前检。A12 和 A13 都已双向验证共享 NFS 目录 `/homes/ruoxi07/local/lcs/data_for_paper`。正式产物按代码 SHA 分目录，包含组内原始 JSON、设备绑定、日志、主表状态、汇总 CSV 和 RESULTS.md。Git 中保留轻量汇总，分支仅为 loopspec-test。

[120 组状态 CSV](matrix-status.csv) 是计划账本。实际完成 0/120，未生成主表实测 CSV。两种 Floodgates 调度分列，共 660 个模型、数据集、B、模式与方法的组合。尾批保留并按实际行数单列。每组的 AR 及全部方法绑定同机、同物理 UUID、同提交、同一输入及环境。常规 BF16，Greedy T=0、k=1，Sampling T=1、p=0.7。正式测量计划每次生成最多 128 个 token，计入 prefill 首 token，遇 EOS 停止。

- accept_length = emit_per_row = decode_tokens / active_row_cycles。输出按 EOS 与预算截断，排除 prefill 首 token，包含 correction 或 bonus。accepted_draft_tokens 另记原始接受数，accept_rate 分母为送验草稿数。LoopSpec 使用 worker 的 tested，LCS 使用实际宽度，DFlash2 使用每次 7 个提议槽。AR 的接受率留空。
- verify_cycles 是整批验证次数。active_row_cycles 是每轮实际活跃行数之和。服务端未暴露全局批次数时留空。prefill、decode、E2E 秒数和 token 数分别保留。
- whole_decode_tok_s 从所有请求收到首个输出到最后完成，扣除窗口开始时已产出的 token。unaligned_decode_tok_s 从最早首 token 到最后完成，使用全部 decode 输出。live_B_tok_s 在所有 B 行仍活跃的窗口计数，结束于第一行完成。离线引擎以 prefill 完成为统一起点。
- SGLang 方法统一使用 http-stream，官方使用 official-engine，后者不计算相对 SGLang AR 的比值。Floodgates 按请求记录 CUDA 事件，按服务内唯一 cycle 去重计算 draft_ms、verify_ms，ms_per_cycle 使用未截断解码窗口。官方分解基于原生校准。B>1 Sampling 与 B1 Cost Sampling 为官方批量引擎接官方采样算子的扩展参考。
