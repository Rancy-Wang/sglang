# Floodgates 与 LCSH-DFlash2 验收进度

2026-12-14 北京时间，当前实验 d128e16d8，分支 loopspec-test。**A12 已领卡，Stage 1 有未解释的 Greedy 首差，主表关闭。** A13 没有满足条件的空卡。

昨夜 00:35:30 至 05:11:20 共 1,656 轮双机快照，无合格卡，未派工。监控提前消失，未留下退出码。09:43 重启后 A12 八卡均执行过任务，56 次共同快照后为换版本正常停止。09:55:47 新版监控启动，09:56:10 再派出八组。两机每 10 秒同时检查 16 卡，监控只派 Stage 1。

|旧输入 Greedy 初测|AR 与无草拟全深度对照严格一致|进度|
|---|---:|---|
|Ouro-2.6B|7/8|MT-Bench 首 token 不同，暂停|
|Ouro-1.4B|8/8|LoopSpec 8/8，LCS 7/8|
|Huginn|8/8|LoopSpec、LCS、Fixed 8/8，Cost 7/8|
|Raven|7/8|MATH-500 第 3 个 token 不同，暂停|

7 个数据集含 MT-Bench 两轮，单次上限 24 token。Ouro-1.4B 的 Fixed、Cost 亦为 7/8，三种首差均为 HumanEval 的第 15 个 token。Huginn Cost 首差在 GSM8K 的第 15 个 token。

### 旧输入对齐前检（A12，8579b81e5，Greedy）

|B|2K 严格相同|AIME25 严格相同|HumanEval 严格相同|2K AR tok/s|2K 无草拟 tok/s|
|---:|---:|---:|---:|---:|---:|
|1|3/3|0/3|3/3|36.77|51.19|
|2|6/6|0/6|0/6|72.25|91.60|
|4|12/12|6/12|6/12|125.85|154.50|
|8|24/24|15/24|12/24|197.87|237.30|
|16|48/48|24/48|27/48|279.36|325.40|

分母为 B × 3 次重复。2K 是同一条 2048 token 输入复制到 B 行。吞吐为累计 whole_decode_tokens / 累计 decode_s，AR 用流式服务，fg-plain 用无草拟的离线全深度引擎，accept_length 均为 1。五组均在前检中止，不能据此声称 Floodgates 对齐或计算官方加速比。[初测 142 行汇总](stage1-8579b81e5.csv) 逐数据集列出已完成方法，全部标记为未验收，包含 2K、两轮 MT-Bench 在内的计数和分母。

### 新输入复测（0126f8f63）

旧批次所有方法使用相同预分词 ID。两款 Ouro 各有 52 条输入与原始 tokenizer.json 不同。使用服务的分词组件重建，36,416 条首轮输入及 2K 逐条比对 checkpoint 通过，六个文件哈希改变。首差诊断在额外的非计时请求中读取 AR top 8 原始 logits，要求同前缀、胜者复现、同停止、差值 ≤1 BF16 ULP。每方法每组首差率按可比 token 位置计，超过 1% 或有未解释差异则暂停。严格差异和原因分别保留。

### 同卡官方对照初测（0126f8f63，新分词、旧批量计划）

A12 第 5 卡 GPU-77884f42-7b1e-cd9f-5040-d63776da5190。下表为 Ouro-2.6B-Thinking 的 B=2 Greedy，每项三次中位数，按官方 / 移植版排列。均为离线图。保留历史 AIME25 对照，新版正式计划不含该批量。

|输入|策略|whole tok/s|ms/cycle|接受长度|draft ms|verify ms|
|---|---|---:|---:|---:|---:|---:|
|2K|fixed|525.267 / 525.026|30.223 / 30.237|7.938 / 7.938|6.831 / 6.831|23.960 / 26.338|
|2K|cost|332.421 / 332.611|29.388 / 29.371|4.885 / 4.885|6.835 / 6.844|23.043 / 23.033|
|AIME25|fixed|288.624 / 288.755|25.883 / 25.872|4.233 / 4.233|6.831 / 6.831|23.960 / 26.338|
|AIME25|cost|325.019 / 325.297|25.209 / 25.188|4.456 / 4.456|6.835 / 6.844|23.199 / 23.173|
|HumanEval|fixed|244.785 / 244.889|25.941 / 25.930|3.299 / 3.299|6.831 / 6.831|23.960 / 26.338|
|HumanEval|cost|251.262 / 251.442|25.272 / 25.254|3.299 / 3.299|6.835 / 6.844|23.204 / 23.176|

此卡这六个点的吞吐与 ms/cycle 达到预设门槛。Fixed 的 2K 加权回放 verify 值较高，尚待新版复测和分析。其他批量及 Sampling 未完成，不能据此确认整体对齐。

|输入|LCS tok/s|LCSH tok/s|LCS 接受长度|LCSH 接受长度|
|---|---:|---:|---:|---:|
|2K|123.872|64.358|1.814|1.024|
|AIME25|221.974|298.427|2.822|4.379|
|HumanEval|231.331|251.463|3.098|3.848|

LCS 与 LCSH 均为流式服务，使用同组设备与输入。原合成 2K 由大量重复字母构成，五档共 93 行 AR 从首 token 起连续生成 128 个 EOS（ID 2，固定长度禁停）。B=2 的 LCSH 2K 双提升门槛失败。该样本反映重复 EOS 条件下的开销，不能推断自然文本接受率。

[230 行分项实测](stage1-0126f8f63.csv) 记录有完整方法输出的全部点。Ouro-1.4B 两模式及 Huginn Greedy 冒烟通过。Raven LoopSpec 和 LCS 各有 2/170 处精确同分首差，超出本轮 1% 上限。Ouro-2.6B 的窗口测试被未找到 g++ 阻断。B=1 的单请求官方计时适配报错，B=4、8、16 各有未解释首差。所有点均未获主表批准。

### 现行矩阵（d128e16d8）

A12 与 A13 的新版双机监控于 10:06:08 启动，A12 已认领四模型 Greedy 和 2K、MATH-500、HumanEval 的独立对齐组。安装路径及版本见 [实验记录](record.md)。主表计划在两机 NFS 读回校验通过，当前无正式测量。

## 已核实资产

|模型|完整 target|原生停止 ID|Floodgates 匹配权重|DFlash2|
|---|---|---|---|---|
|Ouro-2.6B-Thinking|48 层 × 4|2|LoopFlow，k=8|2.6B 权重已核验|
|Ouro-1.4B-Thinking|24 层 × 4|2|LoopFlow，k=8|pending DFlash2 training|
|Huginn-3.5B|R32|65505、65508|RavenSelf，k=12，shift|不在范围|
|Raven-Llama-3.2|R32|128001、128008|RavenSelf，k=12，shift|不在范围|

四个 target 的真实权重文件经 meta 严格加载。Raven 的原配置 EOS 65505 映射到普通词，按 SGLang 真实 tokenizer 和附加停止条件配对。Thinking checkpoint 使用各自的模板并启用 thinking。完整路径、版本和 SHA 见 [record.md](record.md)。

|数据集|每模型首轮数|测量 B|2.6B / 1.4B 最长输入|Huginn 最长输入|Raven 最长输入|
|---|---:|---|---:|---:|---:|
|GSM8K|1319|1|210|194|186|
|MATH-500|500|1、2、4、8、16|935|1009|757|
|AIME25|30|1|861|987|800|
|HumanEval|164|1、2、4、8、16|417|434|392|
|MBPP|500|1|73|66|48|
|BBH|6511|1|590|586|550|
|MT-Bench|80|1|394|377|350|

[输入审计 CSV](input-audit.csv) 为 28 个文件的行数、首轮最大 token 长度和 SHA256。共 36,416 条首轮输入。MT-Bench 的第二轮等待各组 AR 首轮历史，所有方法共用。单独构造了保留 Thinking 后缀的 2048 token 输入。

## 已执行检查

|项目|证据|结果|
|---|---|---|
|Floodgates 原生离线引擎|CPU 采样、拒绝残差、ragged、停止、权重防错 6 测，含 6 万次采样与 2 万次并列边界测试|CPU 通过，部分 CUDA 初测已执行|
|SGLang AR 同分布检查|5、257、49152、65536、128256 个词的概率向量，覆盖并列和随机 BF16 logits|CPU 逐元素相等，待 GPU 实际生成检验|
|批量 Sampling 参考|固定官方 SHA 的 probs_cand 和 verify，包含零宽、部分宽度、全接受与拒绝|CPU 通过，批量引擎未测|
|LCSH-DFlash2|实权重 10 个卷积、16 路条件选择器、已知头和残差|CPU 通过，CUDA 滑窗边界未测|
|SGLang 服务|四模型配置与 tokenizer，70 个启动参数组合|4 个模型 AR 已实测|
|双机调度|8 项调度测试及两机 4 个共同 tick|双机重启后 A12 已实际领卡|

## GPU 门禁

|对照|Greedy|Sampling|状态|
|---|---|---|---|
|四模型七集 AR、LoopSpec、LCS、Floodgates Fixed/Cost|部分已测|1.4B 初测通过|尚未通过 8 个冒烟组|
|2.6B Pure DFlash2、LCSH-DFlash2|未测|未测|随冒烟组测，滑窗边界须通过|
|四模型同题输出分布|不适用|未测|4 个组，每方法 128 次|
|2.6B Fixed 对官方|B1/2/4/8/16|B1 原生，B2/4/8/16 扩展|旧 B2 有初测|
|2.6B Cost 对官方|B1/2/4/8/16|B1/2/4/8/16 扩展|旧 B2 有初测|
|2.6B LCSH 对同卡 LCS|B1/2/4/8/16|B1/2/4/8/16|旧 B2 合成 2K 失败|

SGLang 目标分布按 PyTorch AR 的排序前缀保留 token。官方的 top-p 保留边界处全部并列项，SGLang Floodgates 仅草稿 q 沿用这一规则，接受和残差使用 AR 的目标 p。输出统计必须区分这项差异。

扩展参考在只读官方 BatchEngine 外接官方 sampling_ops，单列为 official-batch+sampling_ops。原生 B1 Sampling 用 OuroSampleEngine。修订后预热再做三次配对测量覆盖 2K、MATH-500 和 HumanEval，2K 输出固定 128 个 token。验收暂按每档中位吞吐 ≥ 对照 95%、ms/cycle ≤ 对照 105%，另核对接受长度、接受率、draft_ms 和 verify_ms。LCSH 需比同卡 LCS 同时改善吞吐和有效接受长度。Greedy 首差必须核查相同前缀的 BF16 near-tie，未经解释不通过。Sampling 对比输出分布及接受与残差，不要求同 seed 序列一致。

## 主表口径

**12 月 14 日修订**　只有 MATH-500 和 HumanEval 测五档 B，AIME25 与其余四集仅 B=1。旧 AIME25 批量记录只用于追溯前检。A12 和 A13 都已双向验证共享 NFS 目录 `/homes/ruoxi07/local/lcs/data_for_paper`。正式产物按代码 SHA 分目录，包含组内原始 JSON、设备绑定、日志、主表状态、汇总 CSV 和 RESULTS.md。Git 中保留轻量汇总，分支仅为 loopspec-test。

[120 组状态 CSV](matrix-status.csv) 是计划账本。实际完成 0/120，未生成主表实测 CSV。两种 Floodgates 调度分列，共 660 个模型、数据集、B、模式与方法的组合。尾批保留并按实际行数单列。每组的 AR 及全部方法绑定同机、同物理 UUID、同提交、同一输入及环境。常规 BF16，Greedy T=0、k=1，Sampling T=1、p=0.7。正式测量计划每次生成最多 128 个 token，计入 prefill 首 token，遇 EOS 停止。

- accept_length = emit_per_row = decode_tokens / active_row_cycles。输出按 EOS 与预算截断，排除 prefill 首 token，包含 correction 或 bonus。accepted_draft_tokens 另记原始接受数，accept_rate 分母为送验草稿数。LoopSpec 使用 worker 的 tested，LCS 使用实际宽度，DFlash2 使用每次 7 个提议槽。AR 的接受率留空。
- verify_cycles 是整批验证次数。active_row_cycles 是每轮实际活跃行数之和。服务端未暴露全局批次数时留空。prefill、decode、E2E 秒数和 token 数分别保留。
- whole_decode_tok_s 从所有请求收到首个输出到最后完成，扣除窗口开始时已产出的 token。unaligned_decode_tok_s 从最早首 token 到最后完成，使用全部 decode 输出。live_B_tok_s 在所有 B 行仍活跃的窗口计数，结束于第一行完成。离线引擎以 prefill 完成为统一起点。
- SGLang Floodgates 为原生离线图执行器，其他 SGLang 基线通过本机流式服务。报告保留 clock 列，跨接口的服务开销需一并说明。Floodgates 与官方效率门禁只比较离线引擎。draft_ms、verify_ms 为图回放校准与实际 bucket 加权诊断，ms_per_cycle 为 decode 实时时间除以循环数。
