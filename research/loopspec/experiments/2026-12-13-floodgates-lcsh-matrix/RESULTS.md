# Floodgates 与 LCSH-DFlash2 正式主表

<!-- paired-repair -->
## A10 / A11 同卡补测与主表覆盖

12 月 17 日 16:38:01 北京时间，新增配对队列完成 35/48 组、188/238 个方法分段，11 组持锁、2 组等待原卡、0 组待领、0 组失败。主表累计结算 117/120 组。完整同卡 Sampling 配对 73/75，含 LCS 59/60、2.6B v2 LCSH 14/15。2.6B v2 LCSH 共 28/30，1.4B v2 Pure DFlash2 22/30、LCSH 20/30。

[120 组覆盖](paired-coverage-20261217.csv) · [新队列](paired-status-20261217.csv) · [分段实测及同卡倍率](paired-summary-20261217.csv)

archive 沿用已结算原组，paired 取同一新 UUID 的完整配对，pending 尚缺数据。每行倍率只引用该组、该分段的实际 AR。原组已结算时，新版对照保留在独立队列。下方历史版本统计单独保留，不能累加。

原始结果位于 `/homes/ruoxi07/local/lcs/data_for_paper/paired-20261217/`。Greedy 用 `f4df24412`，Sampling 用 `38ef3afe0`。2.6B、1.4B 的 onpolicy100k 草稿分别为 `a93330778835`、`b2be9bfeee9e`。1.4B 同卡新测 AR、Pure DFlash2 和 LCSH。尾批另列，必须包含尾批才计入完整点。

|新队列|持锁|已结组|已测分段|总分段|
|---|---:|---:|---:|---:|
|Ouro-1.4B-Thinking greedy|4|10/15|40|57|
|Ouro-1.4B-Thinking sampling|4|10/15|41|57|
|Ouro-2.6B-Thinking greedy|1|6/7|41|46|
|Ouro-2.6B-Thinking sampling|2|7/9|46|58|
|Raven-Llama-3.2 sampling|0|2/2|20|20|

<!-- /paired-repair -->

**Ouro-1.4B-Thinking 已完成 30 组七方法实测。** Pure DFlash2 与 LCSH 使用初版 v1（1 epoch，13,961 步），权重 SHA256 为 `b0425e9305dcb921112d8fd8390f65a3f240c6baae26bc1ac456bc5a269b9ce2`。原 22 组 44 点全部沿用，后 8 组新增 16 点。[独立阶段的 22 组测量](ouro14-dflash2-summary-f4df24412.csv) 和 [原组绑定](ouro14-base-eligibility-f4df24412.csv) 保留为历史快照。全部 210 个完整方法点和 56 条尾批记录见 [七方法主表](main-summary-f4df24412.csv)。

**Stage 2 已于 12 月 14 日 12:53 北京时间启动。** 封版提交 `f4df24412d13df3fed18efb5ce4325cfb342a71f`。A10、A12、A13 均已开始写入实测 JSON。独立离线执行器得到的 fg-plain、fg-fixed、fg-cost 数据和跨时钟比值已作废。

**旧版 Raven-Llama-3.2 的 B=16 Sampling 保留两处 OOM。** 新运行时在 A10 5 号原卡保持静态显存比例 0.88，HumanEval、MATH-500 诊断均已通过。旧版 AR、LoopSpec 分别有 10 批和 31 批整批记录，两个独立尾批没有 AR。重测实测值单独发布。

## Sampling 诊断与版本

运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e` 仅更改 LCS 系列。旧对照为 `f4df24412d13df3fed18efb5ce4325cfb342a71f`。调度与报表版本独立。LCSH 对照同时把 2.6B 草稿从 v1 `82de99a05300009e2c8c4d2d75de1cc57d633c81d04b3c74028304b7db44d49e` 更新到 v2 `a93330778835c7962924a322a62b5f57e3a8fc0d513c5d31e4f027b9a2ca5a6c`，两项变化共同影响结果。

下表是开启 CUDA Events 的短诊断。取前 6 个整批（Raven B16 取前 5 批）的 HTTP 周期中位数，单批为 1000 × unaligned_decode_s / max(各行 spec_verify_ct)。后四列为暖身时满行回放各阶段中位数之和，单位均为 ms。草稿和目标列仅包含相应的概率计算，提交列含验证。9 组各 31 个解码位置的 nucleus_audit 逐位通过，测试使用真实数据集样本，未另加 2K。

|模型与方法|数据集|B|主机与卡|旧周期|新周期|满行回放|草稿 q|目标 p|验证提交|
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
|Ouro-1.4B LCS|MATH-500|16|A10 6|未配对|20.32|18.90|0.51|1.04|0.39|
|Ouro-2.6B LCS|HumanEval|16|A13 1|43.29|38.32|31.27|0.48|0.99|0.42|
|Ouro-2.6B LCSH|HumanEval|16|A13 1|52.95|46.67|38.43|0.53|1.77|0.77|
|Ouro-2.6B LCSH|MATH-500|16|A13 2|51.68|42.40|39.25|0.52|1.76|0.78|
|Huginn LCS|HumanEval|16|A13 3|190.08|165.18|178.37|1.29|2.52|0.37|
|Huginn LCS|MATH-500|16|A10 7|186.32|173.28|178.19|1.30|2.53|0.37|
|Raven LCS|HumanEval|8|A10 7|77.19|59.14|52.68|2.34|2.15|0.42|
|Raven LCS|HumanEval|16|A10 5|OOM|82.75|76.32|3.45|4.65|0.53|
|Raven LCS|MATH-500|16|A10 5|OOM|82.11|76.33|3.45|4.65|0.53|

**Ouro-1.4B B=16 达到了额外个位数毫秒的目标。** A10 0、1 号卡释放后，在历史 Greedy 的原卡上补做了新版 LCS Sampling 单独诊断。按相同输入哈希取 MATH-500 前 6 个整批，对照已有 Greedy。两列的中位数之差与逐批差值的中位数分列，单位为 ms/周期。

|模型|A10 原卡|历史 Greedy|新 Sampling|中位数之差|逐批差值中位数|
|---|---|---:|---:|---:|---:|
|Ouro-1.4B|0 · 28724466|17.92|20.30|+2.38|+2.32|
|Huginn|1 · 148b5edb|180.63|173.81|−6.83|+1.41|

两种模式输出长度和活跃行轨迹可以不同，Huginn 的负差值不足以说明 Sampling 比 Greedy 快。1.4B 的 6 号卡也仅作诊断，满行回放中模型部分为 15.39 ms，其余约 3.51 ms。正式 1.4B Sampling 仍绑定 A10 3 号卡，关闭 profile。未重跑 Greedy。

GPU 上的 12 万样本拒绝与残差统计、变宽块和 top-p 单测通过。另对 17 个无告警的整批方法各抽前 128 条，按原卡、原输入与 AR 比较第 1、2、3、5、8 个 token 和输出长度。每项 1,999 次置换，最小 p 为 0.134。这是混合输入抽查，同一提示重复采样的检验另见历史记录。

**12 月 17 日 01:44 北京时间撤回 4 次存在 GPU 争用告警的运行。** 后台进程继承了忽略 SIGINT 的设置，旧保护记录了告警，未及时停止服务。涉及 A13 7 号卡上的 2.6B HumanEval B1 两个方法、Raven BBH B1 LCS，以及 A10 3 号卡上的 1.4B MATH-500 B16 LCS。此前已发布的 [两行 HumanEval 数据](sampling-quarantine-38ef3afe0.csv) 仅供追溯，已从汇总和上述抽查剔除。原始证据位于新 SHA 的 `quarantine/round53/`。当前汇总只接纳在原机原卡重新测得的有效数据。

**Sampling 同卡 AR 覆盖核查，12 月 17 日 07:51 北京时间。** 95 个分段的原卡绑定和输入 SHA256 全部吻合。LCS 与 LCSH 复用同组 AR，故共涉及 76 份独立分段输入，其中 72 份有有效 AR。以下 4 份输入共影响 6 个方法点。

|主机及 GPU|缺 AR 的分段|影响的方法|处理|
|---|---|---|---|
|A12 2 号|Ouro-2.6B HumanEval B=8，尾批 4 条|LCS、v2 LCSH|160 条整批有 AR，尾批可实测，尾批倍率留空|
|A13 4 号|Ouro-2.6B MT-Bench B=1，80 组两轮|LCS、v2 LCSH|原卡整批没有有效 AR，等待原 AR|
|A10 5 号|Raven MATH-500、HumanEval B=16，尾批各 4 条|两个数据集的 LCS|尾批均已实测，尾批倍率留空|

在原 AR 归档不变、现有调度规则不变的条件下，75 个方法点中最多能测完 73 个，最多 69 个能配齐整批及尾批 AR（LCS 56 个、v2 LCSH 13 个）。这是覆盖上限，实际进度见[分段状态](sampling-status-38ef3afe0.csv)。整批倍率仅使用本组同卡整批 AR。

**A13 显存核查，12 月 17 日。** [逐卡记录](a13-idle-audit-20261217.csv) 覆盖 03:00 至 12:33:50。1–7 号卡有 21,569 个利用率为零、无计算进程且 pmon 明确为空的卡次，其中 21,566 个落在各自的 9–11 MiB 众数，73 次可比较的作业间隔后均回到原值。现有证据支持稳定的逐卡静息读数。普通权限的 fuser 在作业进入后采集，无法排除不可见句柄。MT-Bench 绑定的 4 号卡 2,458 个静息卡次均为 9 MiB，无一符合 ≤4 MiB 的准入条件。12:30:50 七卡均已出现计算进程。

**12 月 17 日原卡续跑快照。** [13:48 三机核对的 46 个分段](resume-status-20261217.csv) 按方法、整批与尾批列出剩余请求。1 次批请求可含多条样本，MT-Bench 两轮分计。下表只列未结工作量，不增加实测点。

|任务|原卡|剩余批请求|恢复条件|
|---|---|---:|---|
|原主表 Greedy 4 组|A12 1、3、4、6|8,328|原卡放行后从断点继续，保留未结方法已写入的 735 份请求|
|Ouro-2.6B v2 LCSH Greedy 7 组|A12 1、3、4、6|2,338|同卡原组先结算|
|新版 Sampling 16 个分段|A12 0、2、5、7|4,676|原卡放行后接续，LCS 和 v2 LCSH 各 2,338 次|
|MT-Bench Sampling 2 个分段|A13 4|320|缺原卡 AR，继续等待|

截至 14:04，13:04:00 至 14:03:50 的 360 对 A12/A13 快照均显示 16 张卡有计算进程。两份 4 MiB 准入日志均无报错。A10 4–7 号卡空闲，无相应待派绑定。

<!-- sampling-retest -->
## Sampling 重测进度

12 月 17 日 14:04:42 北京时间，重测已测完 59/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 50/60，Ouro-2.6B v2 LCSH 有 7/15。按整批和尾批分开计，0 个在跑，16 个待派，75 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。

Ouro-2.6B v2 LCSH 已配齐 15/30 组。Greedy 为 8/15（`f4df24412`），Sampling 为 7/15（`38ef3afe0`）。仅合计覆盖数，吞吐和倍率分版本报告。下方旧版 30 组账本中的 Sampling 已暂停。

见[批次与原卡](sampling-status-38ef3afe0.csv)、[分批实测与同卡对照](sampling-summary-38ef3afe0.csv)。原始数据位于 `/homes/ruoxi07/local/lcs/data_for_paper/38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e/`。
缺 AR 不报倍率，尾批单列。旧版本表格中的 Sampling 等待项已暂停。Ouro-1.4B 暂不重测 LCSH，Ouro-2.6B 仅测 v2 LCSH 和 LCS。

|模型|数据集|申请 B|批次|方法|卡号 UUID 前缀|AR|旧 tok/s|新 tok/s|新 / AR|旧接受长度|新接受长度|
|---|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|
|Ouro-2.6B-Thinking|MATH-500|8|full|lcsh-dflash2|a13 2fdfd4e0|332.569|662.445|992.426|2.984|3.792|4.559|
|Ouro-2.6B-Thinking|MATH-500|8|tail|lcsh-dflash2|a13 2fdfd4e0|179.836|422.372|631.953|3.514|3.878|4.792|
|Ouro-2.6B-Thinking|MATH-500|8|full|lcs|a13 2fdfd4e0|332.569|662.889|801.651|2.410|3.060|3.064|
|Ouro-2.6B-Thinking|MATH-500|8|tail|lcs|a13 2fdfd4e0|179.836|91.831|471.550|2.622|2.936|2.988|
|Ouro-2.6B-Thinking|MATH-500|16|full|lcsh-dflash2|a13 1264edf7|610.936|903.731|1530.644|2.505|3.819|4.558|
|Ouro-2.6B-Thinking|MATH-500|16|tail|lcsh-dflash2|a13 1264edf7|179.108|91.168|631.177|3.524|3.791|4.792|
|Ouro-2.6B-Thinking|MATH-500|16|full|lcs|a13 1264edf7|610.936|1052.892|1308.726|2.142|3.074|3.070|
|Ouro-2.6B-Thinking|MATH-500|16|tail|lcs|a13 1264edf7|179.108|95.514|443.828|2.478|3.256|3.024|
|Ouro-2.6B-Thinking|AIME25|1|full|lcsh-dflash2|a13 1264edf7|45.591|137.155|186.328|4.087|3.806|4.739|
|Ouro-2.6B-Thinking|AIME25|1|full|lcs|a13 1264edf7|45.591|122.203|130.294|2.858|3.031|3.041|
|Ouro-2.6B-Thinking|HumanEval|1|full|lcsh-dflash2|a13 9fea3133|46.193|131.075|183.064|3.963|3.599|4.618|
|Ouro-2.6B-Thinking|HumanEval|1|full|lcs|a13 9fea3133|46.193|123.347|130.300|2.821|3.028|3.026|
|Ouro-2.6B-Thinking|HumanEval|16|full|lcsh-dflash2|a13 2fdfd4e0|594.773|651.933|1504.575|2.530|3.523|4.393|
|Ouro-2.6B-Thinking|HumanEval|16|tail|lcsh-dflash2|a13 2fdfd4e0|177.645|367.868|561.787|3.162|3.342|4.417|
|Ouro-2.6B-Thinking|HumanEval|16|full|lcs|a13 2fdfd4e0|594.773|896.922|1278.282|2.149|3.020|3.043|
|Ouro-2.6B-Thinking|HumanEval|16|tail|lcs|a13 2fdfd4e0|177.645|95.561|429.589|2.418|2.807|3.079|
|Ouro-2.6B-Thinking|MBPP|1|full|lcsh-dflash2|a13 5c246b45|46.504|124.545|172.909|3.718|3.410|4.330|
|Ouro-2.6B-Thinking|MBPP|1|full|lcs|a13 5c246b45|46.504|120.974|128.089|2.754|2.953|2.959|
|Ouro-2.6B-Thinking|BBH|1|full|lcsh-dflash2|a13 ed8ecaa8|46.242|—|169.058|3.656|—|4.256|
|Ouro-2.6B-Thinking|BBH|1|full|lcs|a13 ed8ecaa8|46.242|—|119.961|2.594|—|2.785|
|Ouro-1.4B-Thinking|GSM8K|1|full|lcs|a10 70c9272b|87.056|193.242|213.087|2.448|2.763|2.757|
|Ouro-1.4B-Thinking|MATH-500|1|full|lcs|a10 70c9272b|87.141|196.235|215.552|2.474|2.812|2.798|
|Ouro-1.4B-Thinking|MATH-500|2|full|lcs|a10 70c9272b|173.298|316.001|392.972|2.268|2.806|2.804|
|Ouro-1.4B-Thinking|MATH-500|4|full|lcs|a10 70c9272b|336.113|558.779|713.158|2.122|2.798|2.789|
|Ouro-1.4B-Thinking|MATH-500|8|full|lcs|a10 70c9272b|635.373|1007.256|1277.385|2.010|2.790|2.807|
|Ouro-1.4B-Thinking|MATH-500|8|tail|lcs|a10 70c9272b|339.328|576.719|732.106|2.158|2.807|2.791|
|Ouro-1.4B-Thinking|MATH-500|16|full|lcs|a10 70c9272b|1156.784|1466.284|2059.808|1.781|2.808|2.797|
|Ouro-1.4B-Thinking|MATH-500|16|tail|lcs|a10 70c9272b|338.140|580.747|735.383|2.175|2.886|2.791|
|Ouro-1.4B-Thinking|AIME25|1|full|lcs|a10 70c9272b|82.972|199.945|216.976|2.615|2.880|2.841|
|Ouro-1.4B-Thinking|HumanEval|1|full|lcs|a10 70c9272b|86.612|196.237|215.945|2.493|2.819|2.812|
|Ouro-1.4B-Thinking|HumanEval|2|full|lcs|a10 70c9272b|172.263|320.632|388.308|2.254|2.808|2.783|
|Ouro-1.4B-Thinking|HumanEval|4|full|lcs|a10 70c9272b|333.317|574.024|710.725|2.132|2.789|2.812|
|Ouro-1.4B-Thinking|HumanEval|8|full|lcs|a10 70c9272b|620.730|844.024|1246.700|2.008|2.802|2.811|
|Ouro-1.4B-Thinking|HumanEval|8|tail|lcs|a10 70c9272b|332.069|113.052|708.491|2.134|2.886|2.731|
|Ouro-1.4B-Thinking|HumanEval|16|full|lcs|a10 70c9272b|1118.486|1020.740|2033.109|1.818|2.816|2.802|
|Ouro-1.4B-Thinking|HumanEval|16|tail|lcs|a10 70c9272b|333.135|549.491|659.122|1.979|2.646|2.660|
|Ouro-1.4B-Thinking|MBPP|1|full|lcs|a10 70c9272b|87.478|185.772|204.040|2.332|2.650|2.636|
|Ouro-1.4B-Thinking|BBH|1|full|lcs|a10 70c9272b|87.041|170.867|188.387|2.164|2.446|2.450|
|Ouro-1.4B-Thinking|MT-Bench|1|full|lcs|a10 70c9272b|86.902|154.408|172.063|1.980|2.234|2.262|
|Huginn-3.5B|GSM8K|1|full|lcs|a10 e6c98e24|13.350|37.850|38.789|2.906|3.769|3.772|
|Huginn-3.5B|MATH-500|1|full|lcs|a10 e6c98e24|13.339|40.273|41.372|3.102|4.012|4.022|
|Huginn-3.5B|MATH-500|2|full|lcs|a10 575dd5f1|24.607|64.180|68.966|2.803|3.985|4.021|
|Huginn-3.5B|MATH-500|4|full|lcs|a10 e6c98e24|48.300|106.364|115.643|2.394|4.022|4.003|
|Huginn-3.5B|MATH-500|8|full|lcs|a10 575dd5f1|93.767|177.353|191.255|2.040|4.026|4.033|
|Huginn-3.5B|MATH-500|8|tail|lcs|a10 575dd5f1|52.410|45.592|82.106|1.567|4.496|3.869|
|Huginn-3.5B|MATH-500|16|full|lcs|a10 e6c98e24|177.389|256.467|279.022|1.573|3.995|4.001|
|Huginn-3.5B|MATH-500|16|tail|lcs|a10 e6c98e24|52.437|104.208|146.736|2.798|4.303|4.417|
|Huginn-3.5B|AIME25|1|full|lcs|a10 7d4b6573|13.035|39.768|39.240|3.010|4.026|3.848|
|Huginn-3.5B|HumanEval|1|full|lcs|a10 575dd5f1|13.284|42.025|44.680|3.363|4.197|4.325|
|Huginn-3.5B|HumanEval|2|full|lcs|a10 575dd5f1|21.895|62.838|66.254|3.026|4.298|4.208|
|Huginn-3.5B|HumanEval|4|full|lcs|a10 575dd5f1|37.956|100.195|101.712|2.680|4.177|4.097|
|Huginn-3.5B|HumanEval|8|full|lcs|a10 575dd5f1|71.775|157.611|175.794|2.449|4.158|4.339|
|Huginn-3.5B|HumanEval|8|tail|lcs|a10 575dd5f1|29.762|85.374|139.224|4.678|4.176|5.821|
|Huginn-3.5B|HumanEval|16|full|lcs|a13 5c246b45|133.986|208.252|251.005|1.873|4.296|4.205|
|Huginn-3.5B|HumanEval|16|tail|lcs|a13 5c246b45|47.231|120.535|125.940|2.666|4.667|4.257|
|Huginn-3.5B|MBPP|1|full|lcs|a10 575dd5f1|13.345|39.738|40.103|3.005|3.955|3.896|
|Huginn-3.5B|BBH|1|full|lcs|a10 575dd5f1|13.293|33.401|34.169|2.570|3.333|3.328|
|Huginn-3.5B|MT-Bench|1|full|lcs|a10 e6c98e24|13.312|32.990|34.716|2.608|3.290|3.496|
|Raven-Llama-3.2|GSM8K|1|full|lcs|a10 82009e07|36.602|142.671|151.102|4.128|6.584|6.508|
|Raven-Llama-3.2|MATH-500|1|full|lcs|a10 82009e07|36.533|144.640|154.883|4.239|6.674|6.662|
|Raven-Llama-3.2|MATH-500|2|full|lcs|a10 82009e07|66.775|218.365|265.565|3.977|6.714|6.610|
|Raven-Llama-3.2|MATH-500|4|full|lcs|a10 82009e07|125.789|357.437|478.219|3.802|6.657|6.612|
|Raven-Llama-3.2|MATH-500|8|full|lcs|a10 82009e07|244.027|569.306|797.064|3.266|6.638|6.580|
|Raven-Llama-3.2|MATH-500|8|tail|lcs|a10 82009e07|107.742|41.052|496.059|4.604|5.953|7.471|
|Raven-Llama-3.2|MATH-500|16|full|lcs|a10 82009e07|460.420|—|1114.333|2.420|—|6.646|
|Raven-Llama-3.2|MATH-500|16|tail|lcs|a10 82009e07|—|—|469.310|—|—|7.189|
|Raven-Llama-3.2|AIME25|1|full|lcs|a10 7d4b6573|36.290|140.876|150.909|4.158|6.511|6.519|
|Raven-Llama-3.2|HumanEval|1|full|lcs|a10 82009e07|36.418|138.879|148.152|4.068|6.413|6.385|
|Raven-Llama-3.2|HumanEval|2|full|lcs|a10 82009e07|71.827|199.040|270.896|3.771|6.338|6.337|
|Raven-Llama-3.2|HumanEval|4|full|lcs|a10 82009e07|141.195|336.186|509.958|3.612|6.375|6.447|
|Raven-Llama-3.2|HumanEval|8|full|lcs|a10 e6c98e24|266.150|521.128|846.528|3.181|6.465|6.375|
|Raven-Llama-3.2|HumanEval|8|tail|lcs|a10 e6c98e24|142.470|306.361|564.244|3.960|6.077|6.959|
|Raven-Llama-3.2|HumanEval|16|full|lcs|a10 82009e07|499.531|—|1126.493|2.255|—|6.397|
|Raven-Llama-3.2|HumanEval|16|tail|lcs|a10 82009e07|—|—|510.635|—|—|6.195|
|Raven-Llama-3.2|MBPP|1|full|lcs|a10 82009e07|36.747|138.251|148.644|4.045|6.375|6.393|
|Raven-Llama-3.2|BBH|1|full|lcs|a13 9fea3133|36.649|134.002|142.572|3.890|6.197|6.143|
|Raven-Llama-3.2|MT-Bench|1|full|lcs|a10 82009e07|36.404|133.762|143.906|3.953|6.174|6.199|
<!-- /sampling-retest -->

**Ouro-1.4B-Thinking 纯 LCS Sampling 已配齐 15/15 组。** A10 3 号卡上，新版 `38ef3afe0` 的 15 个整批均快于同卡 AR 和旧 LCS `f4df24412`。逐组用 `whole_decode_tok_s` 相除后等权取几何平均，新版为 **AR 的 2.180 倍、旧 LCS 的 1.237 倍**。相对 AR 最低为 MATH-500 B=16 的 1.781 倍，最高为 AIME25 B=1 的 2.615 倍。整批合计 1,501,605 个解码 token，按 582,488 个活跃行周期计算，接受长度为 2.578。按 919,117 / 1,190,013 计算，草稿接受率为 77.24%。

四个尾批的实际 B 均为 4，各自使用对应原组的 AR，均未计入上述整批统计。HumanEval B=8 的旧 LCS 尾批有一行在输出第 127 和 128 个 token 之间间隔 3.680 秒，整批吞吐为 113.052 tok/s，活跃行吞吐为 646.711 tok/s。保留原始观测。该尾批相对旧 LCS 的 6.267 倍受这一次停顿影响，不能外推到整个数据集。每组只统计一次有效测量，未估计重复运行的波动。

**Ouro-1.4B 的三组 B=1 同卡复核。** A10 3 号卡的 2,319 条输入均逐一比对了 AR、旧 LCS 与新版 LCS 的归档。MATH-500、MBPP、GSM8K 的新版整批吞吐分别为 215.552、204.040、213.087 tok/s，较各自旧 LCS 提高 9.84%、9.83%、10.27%。三组都使用 128 个输出 token 的上限，所有请求均达到上限。倍率仅适用于本次 Sampling 口径。

**Ouro-1.4B MATH-500 B=16 的有效整批已在原卡补齐。** 12 月 17 日 06:40 A10 3 号卡释放后，控制器重新采集 31 个整批（496 题），与撤回的争用记录分开保存。新版 LCS Sampling 整批吞吐 2059.808 tok/s，活跃行吞吐 2357.925 tok/s，接受长度 2.797。同卡 AR 为 1156.784 tok/s，新版为其 1.781 倍，较旧 LCS 的 1466.284 tok/s 提高 40.48%。以上数字只含整批，另 4 条尾批单独统计。

**Ouro-2.6B BBH Sampling 同卡对照。** A13 4 号卡的 6,511 条 B=1 请求使用同一份 AR 结果（46.242 tok/s）。在 `38ef3afe0` 下，LCS 为 119.961 tok/s（2.594× AR），LCSH v2 为 169.058 tok/s（3.656× AR）。该组 LCSH v2 的吞吐比 LCS 高 40.93%，接受长度分别为 4.256 和 2.785。旧运行时没有这两个方法的完整 Sampling 实测，旧版对比留空。

**Huginn-3.5B LCS Sampling 已配齐 15/15 组。** 按每组的 `whole_decode_tok_s` 与同机同卡、同输入的 AR 和旧 LCS 分别相除，再对 15 个倍率等权取几何平均。四个独立尾批只单列。新版相对 AR 为 **2.578×**，每组都快于 AR。相对旧 LCS 为 **1.059×**，15 组中 14 组吞吐提高。HumanEval B=16 的增幅最大，从 208.252 增至 251.005 tok/s（+20.53%）。AIME25 B=1 从 39.768 降至 39.240 tok/s（−1.33%），接受长度从 4.026 降至 3.848。结果来自本次 Sampling 实测，未做重复试验来估计波动。

## Ouro-1.4B-Thinking 初版 DFlash2 的同卡结果

每组先用同一主机、同一物理 GPU 和相同输入的 AR 整批吞吐作分母，再对各组倍率取等权几何平均。Greedy 和 Sampling 各 15 组。尾批单独记录。A10 完成 29 组，A13 完成 GSM8K Greedy。

|解码模式|AR|LoopSpec|LCS|FG Fixed|FG Cost|Pure DFlash2|LCSH|
|---|---:|---:|---:|---:|---:|---:|---:|
|Greedy|1.000×|1.256×|2.393×|2.549×|2.598×|1.674×|2.485×|
|Sampling|1.000×|0.974×|1.762×|2.363×|2.413×|1.533×|1.828×|
|全部 30 组|1.000×|1.106×|2.053×|2.454×|2.504×|1.602×|2.131×|

按未舍入的整批吞吐排名，FG Fixed 在 14 组最快，FG Cost 在 10 组最快，LCSH 在 4 组最快，LCS 在 2 组最快。LCSH 在 22 组超过 LCS，领先全部方法的 4 组为 Greedy 下的 HumanEval B=1、2、4 和 MBPP B=1。LCSH 唯一低于 AR 的点是 HumanEval B=16 Sampling，实测 1,042.96 对 1,118.49 tok/s，倍率 0.932×。

GSM8K Greedy 的 LCSH 共 1,319 条，分两段写入。第 600 条在让卡告警前约 0.11 秒落盘，无法排除外部作业刚启动时短暂重叠。正式值保留全部样本，为 265.61 tok/s。仅作敏感性检查时去掉上一次单进程巡检至告警间落盘的 8 条，得到 265.51 tok/s。详见 [实验记录](record.md)。

<!-- ouro26-v2 -->
## Ouro-2.6B-Thinking 的 LCSH 同卡对照

Ouro-2.6B-Thinking v2 LCSH 完成 8/30 组，0 组持有任务锁，12 组等待原卡，10 组等待原组结算，0 组失败。已单列 3/8 个尾批。

v2 为 100k on-policy 训练 3 轮的第 4,689 步，权重 SHA256 为 `a93330778835c7962924a322a62b5f57e3a8fc0d513c5d31e4f027b9a2ca5a6c`。v1 为 `82de99a05300009e2c8c4d2d75de1cc57d633c81d04b3c74028304b7db44d49e`。
仅追加 LCSH。原主表保留 720 点。见[原卡与进度](ouro26-dflash2-a93330778835-status-f4df24412.csv)和[逐组对照](ouro26-dflash2-a93330778835-summary-f4df24412.csv)。
原始结果保存在 `/homes/ruoxi07/local/lcs/data_for_paper/f4df24412d13df3fed18efb5ce4325cfb342a71f/ouro26-dflash2-a93330778835/`。

两版均用相同输入、同机同 UUID 的 AR 和 http-stream 整批吞吐计算倍率。尾批独立计算。接受长度为解码 token 数除以活跃行周期。

|数据集|申请 B|模式|批次与实测 B|原卡|AR tok/s|v1 tok/s|v2 tok/s|v1 / AR|v2 / AR|v1 接受长度|v2 接受长度|
|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|
|MATH-500|8|greedy|full 8|a13 · 1264edf7|339.958|932.769|1008.106|2.744|2.965|4.088|4.466|
|MATH-500|8|greedy|tail 4|a13 · 1264edf7|181.161|578.263|630.823|3.192|3.482|4.198|4.456|
|MATH-500|16|greedy|full 16|a13 · 9fea3133|618.949|1484.854|1587.854|2.399|2.565|4.075|4.485|
|MATH-500|16|greedy|tail 4|a13 · 9fea3133|183.785|575.262|633.075|3.130|3.445|4.198|4.456|
|AIME25|1|greedy|full 1|a13 · 9fea3133|46.410|171.521|183.890|3.696|3.962|4.215|4.520|
|HumanEval|1|greedy|full 1|a13 · 59f5ff86|45.931|161.660|186.106|3.520|4.052|3.972|4.544|
|HumanEval|16|greedy|full 16|a13 · 59f5ff86|600.012|1436.804|1573.264|2.395|2.622|3.940|4.433|
|HumanEval|16|greedy|tail 4|a13 · 59f5ff86|178.133|531.567|571.674|2.984|3.209|3.708|4.233|
|MBPP|1|greedy|full 1|a13 · 59f5ff86|46.952|156.573|178.400|3.335|3.800|3.789|4.329|
|BBH|1|greedy|full 1|a13 · 16632623|46.609|151.521|166.605|3.251|3.575|3.693|4.063|
|MT-Bench|1|greedy|full 1|a13 · 5c246b45|46.488|128.414|139.800|2.762|3.007|3.179|3.459|

<!-- /ouro26-v2 -->

**A13 的 BBH 计时核验。** 两组均保留全部 6,511 条请求。6 号卡 Ouro-2.6B v2 LCSH Greedy 有 9 条在让卡告警前不足 1 秒落盘，最近相距约 42 毫秒。7 号卡 Raven LCS Sampling 有 1 条距告警约 855 毫秒。仅凭文件时间无法排除短暂重叠。作为敏感性分析，分别扣除这些请求，前者吞吐从 166.605 变为 166.626 tok/s，后者从 142.572 变为 142.571 tok/s。正式倍率仍按原卡全样本计算。详见[巡检记录](record.md)。

## 正式队列，12 月 17 日 14:03:52 北京时间

已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 663/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。

Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。

[已结算主表](main-summary-f4df24412.csv) 共 808 行，[方法进度](completed-methods-f4df24412.csv) 共 841 行，含独立尾批。[分组账本](matrix-status.csv) 按主机、UUID 和输入配对。让卡到原卡恢复排队之间可能短暂出现 failed。

### 占卡与重试

12 月 17 日 14:04:44 读取各机巡检。空闲候选取最近设备采样和 pmon 无占用的交集。派发、竞争告警、恢复排队和 CPU 清理按事件累计，同一组可能多次重试。

|主机|已绑定|已结算|空闲候选|派发|竞争告警|自动恢复成功|CPU 清理|
|---|---:|---:|---:|---:|---:|---:|---:|
|A12|14|6|0|16|9|8|0|
|A13|21|19|0|7519|2866|2476|543|
|A10|85|83|4|198|43|39|0|

12 月 17 日 11:34 起，派工要求显存不超过 4 MiB、利用率 0%、无计算进程且 pmon 无占用。此前 32 MiB 口径的实测和准入记录保留。A12 和 A13 保留原 10 秒配对检查，另设约 2 秒的双机检查，供 A13 快速派发未启动组。A10 独立检查八卡，12 月 15 日获准追加 4–7 号卡，两个控制器分别管理 0–3 和 4–7 号卡。A12 在 12 月 14 日 14:07 有外部作业进入，曾另行核验两组并手动恢复排队。部分方法曾在让卡前数秒写入批次，边界时间见 [实验记录](record.md)。

### 已结算组的整批吞吐

每行只比较请求批量的 whole_decode_tok_s，倍率以同行同卡 AR 为准。单位为 tok/s。

|模型|数据集|B|模式|机器 · UUID|AR|LoopSpec|LCS|FG Fixed|FG Cost|Pure DFlash2|LCSH|最快方法|同卡倍率|
|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
|Ouro-2.6B-Thinking|MATH-500|2|greedy|a12 · 39c78864|93.93|187.48|258.56|294.70|294.57|183.31|303.94|LCSH|3.24×|
|Ouro-2.6B-Thinking|MATH-500|2|sampling|a12 · dd758a5b|92.54|157.01|217.41|272.92|271.64|164.36|230.89|FG Fixed|2.95×|
|Ouro-2.6B-Thinking|MATH-500|4|greedy|a12 · 0018860f|182.63|288.44|480.23|526.78|528.43|327.77|547.64|LCSH|3.00×|
|Ouro-2.6B-Thinking|MATH-500|4|sampling|a12 · 70859fd0|179.40|247.52|396.03|484.91|480.57|297.73|408.26|FG Fixed|2.70×|
|Ouro-2.6B-Thinking|MATH-500|8|greedy|a13 · 1264edf7|339.96|410.53|850.40|888.70|922.18|521.02|932.77|LCSH|2.74×|
|Ouro-2.6B-Thinking|MATH-500|8|sampling|a13 · 2fdfd4e0|332.57|351.58|662.89|804.27|838.90|474.23|662.45|FG Cost|2.52×|
|Ouro-2.6B-Thinking|MATH-500|16|greedy|a13 · 9fea3133|618.95|493.08|1410.09|1296.29|1456.31|801.69|1484.85|LCSH|2.40×|
|Ouro-2.6B-Thinking|MATH-500|16|sampling|a13 · 1264edf7|610.94|476.84|1052.89|1164.40|1298.86|716.56|903.73|FG Cost|2.13×|
|Ouro-2.6B-Thinking|AIME25|1|greedy|a13 · 9fea3133|46.41|113.04|137.97|160.51|160.78|99.68|171.52|LCSH|3.70×|
|Ouro-2.6B-Thinking|AIME25|1|sampling|a13 · 1264edf7|45.59|95.98|122.20|152.12|152.21|87.97|137.16|FG Cost|3.34×|
|Ouro-2.6B-Thinking|HumanEval|1|greedy|a13 · 59f5ff86|45.93|110.45|136.08|129.14|129.14|90.08|161.66|LCSH|3.52×|
|Ouro-2.6B-Thinking|HumanEval|1|sampling|a13 · 9fea3133|46.19|93.62|123.35|122.57|122.34|81.75|131.08|LCSH|2.84×|
|Ouro-2.6B-Thinking|HumanEval|2|greedy|a12 · 0018860f|93.24|183.58|255.31|236.36|236.96|167.11|293.99|LCSH|3.15×|
|Ouro-2.6B-Thinking|HumanEval|2|sampling|a12 · 70859fd0|91.54|154.55|212.33|220.79|221.74|148.18|217.27|FG Cost|2.42×|
|Ouro-2.6B-Thinking|HumanEval|16|greedy|a13 · 59f5ff86|600.01|510.00|1384.95|1042.13|1190.90|735.76|1436.80|LCSH|2.39×|
|Ouro-2.6B-Thinking|HumanEval|16|sampling|a13 · 2fdfd4e0|594.77|457.48|896.92|962.38|1063.39|640.69|651.93|FG Cost|1.79×|
|Ouro-2.6B-Thinking|MBPP|1|greedy|a13 · 59f5ff86|46.95|110.29|136.20|123.31|123.39|92.92|156.57|LCSH|3.33×|
|Ouro-2.6B-Thinking|MBPP|1|sampling|a13 · 5c246b45|46.50|93.36|120.97|116.24|116.36|81.66|124.55|LCSH|2.68×|
|Ouro-2.6B-Thinking|BBH|1|greedy|a13 · 16632623|46.61|104.52|128.66|142.47|142.27|98.06|151.52|LCSH|3.25×|
|Ouro-2.6B-Thinking|MT-Bench|1|greedy|a13 · 5c246b45|46.49|96.10|117.91|113.84|114.06|81.11|128.41|LCSH|2.76×|
|Ouro-1.4B-Thinking|GSM8K|1|greedy|a13 · 16632623|88.63|164.05|233.59|352.24|350.31|201.53|265.61|FG Fixed|3.97×|
|Ouro-1.4B-Thinking|GSM8K|1|sampling|a10 · 70c9272b|87.06|119.87|193.24|320.39|319.24|181.43|228.27|FG Fixed|3.68×|
|Ouro-1.4B-Thinking|MATH-500|1|greedy|a10 · 28724466|88.75|167.94|237.59|296.33|294.99|182.16|264.68|FG Fixed|3.34×|
|Ouro-1.4B-Thinking|MATH-500|1|sampling|a10 · 70c9272b|87.14|124.44|196.23|270.97|269.82|165.33|213.90|FG Fixed|3.11×|
|Ouro-1.4B-Thinking|MATH-500|2|greedy|a10 · 28724466|178.40|262.96|435.84|523.58|519.60|325.81|465.38|FG Fixed|2.93×|
|Ouro-1.4B-Thinking|MATH-500|2|sampling|a10 · 70c9272b|173.30|193.07|316.00|475.92|478.56|292.97|336.58|FG Cost|2.76×|
|Ouro-1.4B-Thinking|MATH-500|4|greedy|a10 · 28724466|346.07|380.62|806.68|935.08|930.97|585.50|836.24|FG Fixed|2.70×|
|Ouro-1.4B-Thinking|MATH-500|4|sampling|a10 · 70c9272b|336.11|287.82|558.78|841.87|832.36|528.43|585.40|FG Fixed|2.50×|
|Ouro-1.4B-Thinking|MATH-500|8|greedy|a10 · 28724466|653.96|527.15|1467.94|1584.15|1645.70|942.22|1442.01|FG Cost|2.52×|
|Ouro-1.4B-Thinking|MATH-500|8|sampling|a10 · 70c9272b|635.37|424.56|1007.26|1387.66|1427.80|830.47|991.37|FG Cost|2.25×|
|Ouro-1.4B-Thinking|MATH-500|16|greedy|a10 · 28724466|1192.07|643.30|2397.50|2348.91|2614.01|1444.38|2277.91|FG Cost|2.19×|
|Ouro-1.4B-Thinking|MATH-500|16|sampling|a10 · 70c9272b|1156.78|545.43|1466.28|1970.18|2217.42|1258.21|1203.19|FG Cost|1.92×|
|Ouro-1.4B-Thinking|AIME25|1|greedy|a10 · 28724466|84.42|163.48|237.38|284.48|283.55|172.94|262.67|FG Fixed|3.37×|
|Ouro-1.4B-Thinking|AIME25|1|sampling|a10 · 70c9272b|82.97|121.89|199.94|266.49|266.17|162.96|212.28|FG Fixed|3.21×|
|Ouro-1.4B-Thinking|HumanEval|1|greedy|a10 · 28724466|88.28|167.51|235.86|234.14|233.16|163.09|260.09|LCSH|2.95×|
|Ouro-1.4B-Thinking|HumanEval|1|sampling|a10 · 70c9272b|86.61|124.18|196.24|215.91|216.01|144.66|202.33|FG Cost|2.49×|
|Ouro-1.4B-Thinking|HumanEval|2|greedy|a10 · 28724466|178.10|263.81|429.85|422.03|425.33|296.72|459.97|LCSH|2.58×|
|Ouro-1.4B-Thinking|HumanEval|2|sampling|a10 · 70c9272b|172.26|192.53|320.63|392.47|390.57|263.71|322.86|FG Fixed|2.28×|
|Ouro-1.4B-Thinking|HumanEval|4|greedy|a10 · 28724466|342.75|376.45|794.68|758.77|761.17|546.76|807.07|LCSH|2.35×|
|Ouro-1.4B-Thinking|HumanEval|4|sampling|a10 · 70c9272b|333.32|290.60|574.02|682.17|697.78|486.86|558.04|FG Cost|2.09×|
|Ouro-1.4B-Thinking|HumanEval|8|greedy|a10 · 28724466|639.81|513.26|1413.05|1279.43|1331.64|864.89|1398.50|LCS|2.21×|
|Ouro-1.4B-Thinking|HumanEval|8|sampling|a10 · 70c9272b|620.73|407.03|844.02|1142.03|1193.54|765.51|935.02|FG Cost|1.92×|
|Ouro-1.4B-Thinking|HumanEval|16|greedy|a10 · 28724466|1147.01|598.45|2344.20|1883.74|2132.60|1294.24|2231.79|LCS|2.04×|
|Ouro-1.4B-Thinking|HumanEval|16|sampling|a10 · 70c9272b|1118.49|518.55|1020.74|1607.78|1822.81|1154.16|1042.96|FG Cost|1.63×|
|Ouro-1.4B-Thinking|MBPP|1|greedy|a10 · 28724466|89.16|162.43|227.73|219.53|218.89|162.21|239.31|LCSH|2.68×|
|Ouro-1.4B-Thinking|MBPP|1|sampling|a10 · 70c9272b|87.48|117.95|185.77|204.89|204.76|142.48|189.11|FG Fixed|2.34×|
|Ouro-1.4B-Thinking|BBH|1|greedy|a10 · 28724466|88.62|149.94|214.81|250.23|249.44|171.26|224.47|FG Fixed|2.82×|
|Ouro-1.4B-Thinking|BBH|1|sampling|a10 · 70c9272b|87.04|104.43|170.87|231.54|231.63|151.58|189.79|FG Cost|2.66×|
|Ouro-1.4B-Thinking|MT-Bench|1|greedy|a10 · 28724466|88.53|142.37|200.60|205.36|205.33|148.00|196.34|FG Fixed|2.32×|
|Ouro-1.4B-Thinking|MT-Bench|1|sampling|a10 · 70c9272b|86.90|97.68|154.41|193.36|191.53|132.76|168.17|FG Fixed|2.22×|
|Huginn-3.5B|GSM8K|1|greedy|a10 · 148b5edb|13.38|29.56|42.10|37.64|38.03|—|—|LCS|3.15×|
|Huginn-3.5B|GSM8K|1|sampling|a10 · e6c98e24|13.35|26.65|37.85|35.65|35.81|—|—|LCS|2.84×|
|Huginn-3.5B|MATH-500|1|greedy|a10 · 148b5edb|13.37|32.14|45.03|39.26|39.92|—|—|LCS|3.37×|
|Huginn-3.5B|MATH-500|1|sampling|a10 · e6c98e24|13.34|28.82|40.27|36.78|37.52|—|—|LCS|3.02×|
|Huginn-3.5B|MATH-500|2|greedy|a10 · cb6f61c7|25.28|44.80|75.48|64.42|66.49|—|—|LCS|2.99×|
|Huginn-3.5B|MATH-500|2|sampling|a10 · 575dd5f1|24.61|39.28|64.18|59.49|61.02|—|—|LCS|2.61×|
|Huginn-3.5B|MATH-500|4|greedy|a10 · 148b5edb|49.47|73.97|128.31|105.79|115.13|—|—|LCS|2.59×|
|Huginn-3.5B|MATH-500|4|sampling|a10 · e6c98e24|48.30|63.74|106.36|98.15|105.06|—|—|LCS|2.20×|
|Huginn-3.5B|MATH-500|8|greedy|a10 · 148b5edb|95.65|120.30|213.51|177.33|197.13|—|—|LCS|2.23×|
|Huginn-3.5B|MATH-500|8|sampling|a10 · 575dd5f1|93.77|104.83|177.35|161.57|179.79|—|—|FG Cost|1.92×|
|Huginn-3.5B|MATH-500|16|greedy|a10 · 148b5edb|179.21|166.89|312.45|236.83|315.96|—|—|FG Cost|1.76×|
|Huginn-3.5B|MATH-500|16|sampling|a10 · e6c98e24|177.39|152.13|256.47|217.32|283.91|—|—|FG Cost|1.60×|
|Huginn-3.5B|AIME25|1|greedy|a10 · 148b5edb|13.15|33.12|44.70|34.82|35.46|—|—|LCS|3.40×|
|Huginn-3.5B|AIME25|1|sampling|a10 · 7d4b6573|13.03|28.81|39.77|33.40|33.83|—|—|LCS|3.05×|
|Huginn-3.5B|HumanEval|1|greedy|a10 · cb6f61c7|13.25|39.09|50.36|45.13|45.55|—|—|LCS|3.80×|
|Huginn-3.5B|HumanEval|1|sampling|a10 · 575dd5f1|13.28|31.31|42.03|37.11|39.09|—|—|LCS|3.16×|
|Huginn-3.5B|HumanEval|2|greedy|a10 · 148b5edb|21.54|52.83|80.53|70.40|71.94|—|—|LCS|3.74×|
|Huginn-3.5B|HumanEval|2|sampling|a10 · 575dd5f1|21.89|42.50|62.84|56.50|59.09|—|—|LCS|2.87×|
|Huginn-3.5B|HumanEval|4|greedy|a10 · 148b5edb|39.28|83.11|131.46|109.47|117.99|—|—|LCS|3.35×|
|Huginn-3.5B|HumanEval|4|sampling|a10 · 575dd5f1|37.96|63.52|100.20|87.76|94.91|—|—|LCS|2.64×|
|Huginn-3.5B|HumanEval|8|greedy|a10 · 148b5edb|73.74|127.26|204.86|175.75|188.89|—|—|LCS|2.78×|
|Huginn-3.5B|HumanEval|8|sampling|a10 · 575dd5f1|71.77|102.24|157.61|129.13|142.98|—|—|LCS|2.20×|
|Huginn-3.5B|HumanEval|16|greedy|a13 · 9fea3133|137.77|169.56|305.70|238.63|308.19|—|—|FG Cost|2.24×|
|Huginn-3.5B|HumanEval|16|sampling|a13 · 5c246b45|133.99|127.78|208.25|184.48|235.83|—|—|FG Cost|1.76×|
|Huginn-3.5B|MBPP|1|greedy|a10 · cb6f61c7|13.32|33.94|43.75|33.33|33.94|—|—|LCS|3.29×|
|Huginn-3.5B|MBPP|1|sampling|a10 · 575dd5f1|13.34|30.15|39.74|30.72|31.27|—|—|LCS|2.98×|
|Huginn-3.5B|BBH|1|greedy|a10 · cb6f61c7|13.27|28.13|38.43|34.38|34.84|—|—|LCS|2.90×|
|Huginn-3.5B|BBH|1|sampling|a10 · 575dd5f1|13.29|24.66|33.40|30.41|30.66|—|—|LCS|2.51×|
|Huginn-3.5B|MT-Bench|1|greedy|a10 · cb6f61c7|13.25|28.71|39.40|28.00|28.62|—|—|LCS|2.97×|
|Huginn-3.5B|MT-Bench|1|sampling|a10 · e6c98e24|13.31|25.56|32.99|25.99|26.35|—|—|LCS|2.48×|
|Raven-Llama-3.2|GSM8K|1|greedy|a10 · 7d4b6573|36.93|122.49|165.72|109.40|112.09|—|—|LCS|4.49×|
|Raven-Llama-3.2|GSM8K|1|sampling|a10 · 82009e07|36.60|104.36|142.67|95.40|98.61|—|—|LCS|3.90×|
|Raven-Llama-3.2|MATH-500|1|greedy|a10 · 7d4b6573|36.88|127.76|169.17|114.95|117.73|—|—|LCS|4.59×|
|Raven-Llama-3.2|MATH-500|1|sampling|a10 · 82009e07|36.53|105.10|144.64|98.35|101.89|—|—|LCS|3.96×|
|Raven-Llama-3.2|MATH-500|2|greedy|a10 · 7d4b6573|65.26|159.88|286.85|191.40|193.00|—|—|LCS|4.40×|
|Raven-Llama-3.2|MATH-500|2|sampling|a10 · 82009e07|66.78|127.75|218.37|162.62|168.40|—|—|LCS|3.27×|
|Raven-Llama-3.2|MATH-500|4|greedy|a10 · 7d4b6573|127.83|251.22|543.02|334.61|344.62|—|—|LCS|4.25×|
|Raven-Llama-3.2|MATH-500|4|sampling|a10 · 82009e07|125.79|197.15|357.44|268.30|277.94|—|—|LCS|2.84×|
|Raven-Llama-3.2|MATH-500|8|greedy|a10 · 7d4b6573|241.81|383.59|913.56|551.82|601.91|—|—|LCS|3.78×|
|Raven-Llama-3.2|MATH-500|8|sampling|a10 · 82009e07|244.03|316.95|569.31|433.87|472.26|—|—|LCS|2.33×|
|Raven-Llama-3.2|MATH-500|16|greedy|a10 · 7d4b6573|463.93|472.15|1304.84|742.21|980.77|—|—|LCS|2.81×|
|Raven-Llama-3.2|AIME25|1|greedy|a10 · 7d4b6573|36.76|120.88|161.72|97.62|100.73|—|—|LCS|4.40×|
|Raven-Llama-3.2|AIME25|1|sampling|a10 · 7d4b6573|36.29|99.48|140.88|94.42|89.58|—|—|LCS|3.88×|
|Raven-Llama-3.2|HumanEval|1|greedy|a10 · 7d4b6573|36.75|125.45|167.76|114.16|117.10|—|—|LCS|4.57×|
|Raven-Llama-3.2|HumanEval|1|sampling|a10 · 82009e07|36.42|100.05|138.88|88.68|90.54|—|—|LCS|3.81×|
|Raven-Llama-3.2|HumanEval|2|greedy|a10 · 7d4b6573|73.81|163.38|317.48|201.98|203.89|—|—|LCS|4.30×|
|Raven-Llama-3.2|HumanEval|2|sampling|a10 · 82009e07|71.83|125.10|199.04|153.13|152.30|—|—|LCS|2.77×|
|Raven-Llama-3.2|HumanEval|4|greedy|a10 · 7d4b6573|145.08|263.27|596.32|352.79|363.45|—|—|LCS|4.11×|
|Raven-Llama-3.2|HumanEval|4|sampling|a10 · 82009e07|141.19|195.36|336.19|255.73|268.24|—|—|LCS|2.38×|
|Raven-Llama-3.2|HumanEval|8|greedy|a10 · 7d4b6573|273.01|377.12|1009.89|572.75|626.86|—|—|LCS|3.70×|
|Raven-Llama-3.2|HumanEval|8|sampling|a10 · e6c98e24|266.15|308.09|521.13|418.79|426.41|—|—|LCS|1.96×|
|Raven-Llama-3.2|HumanEval|16|greedy|a13 · 16632623|521.36|425.49|1447.72|789.33|1015.54|—|—|LCS|2.78×|
|Raven-Llama-3.2|MBPP|1|greedy|a10 · 7d4b6573|37.02|122.30|163.63|88.22|91.23|—|—|LCS|4.42×|
|Raven-Llama-3.2|MBPP|1|sampling|a10 · 82009e07|36.75|102.92|138.25|76.80|79.67|—|—|LCS|3.76×|
|Raven-Llama-3.2|BBH|1|greedy|a10 · 7d4b6573|36.84|115.50|158.66|98.85|102.22|—|—|LCS|4.31×|
|Raven-Llama-3.2|BBH|1|sampling|a13 · 9fea3133|36.65|94.47|134.00|78.86|81.84|—|—|LCS|3.66×|
|Raven-Llama-3.2|MT-Bench|1|greedy|a10 · 7d4b6573|36.80|118.52|161.41|99.09|103.44|—|—|LCS|4.39×|
|Raven-Llama-3.2|MT-Bench|1|sampling|a10 · 82009e07|36.40|95.95|133.76|70.84|72.79|—|—|LCS|3.67×|

### 完整方法点

每个方法点覆盖全部原题和轮次。此处只列完整方法点的 full 数据，CSV 另列尾批、耗时与计数。活跃吞吐仅统计全部行同时解码时段。没有共同解码时段时，活跃时长与计数均为零，吞吐在 CSV 留空，表中以 — 表示。接受长度按 decode_tokens / active_row_cycles 计算，与 emit_per_row 一致。LoopSpec 可能推进但不提交 token，长度可小于 1。

|模型|数据集|B|模式|方法|机器 · UUID|整批请求数|整批 tok/s|活跃 tok/s|接受长度|接受率 %|同卡倍率|
|---|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|
|Ouro-2.6B-Thinking|GSM8K|1|greedy|AR|a12 · 25a02b46|1319|46.70|46.70|1.00|—|1.00|
|Ouro-2.6B-Thinking|GSM8K|1|sampling|AR|a12 · 5a664f81|1319|46.27|46.27|1.00|—|1.00|
|Ouro-2.6B-Thinking|MATH-500|1|greedy|AR|a12 · c078abcf|500|46.72|46.72|1.00|—|1.00|
|Ouro-2.6B-Thinking|MATH-500|1|greedy|LoopSpec|a12 · c078abcf|500|116.28|116.28|0.78|91.27|2.49|
|Ouro-2.6B-Thinking|MATH-500|1|greedy|LCS|a12 · c078abcf|500|139.70|139.70|3.11|80.06|2.99|
|Ouro-2.6B-Thinking|MATH-500|1|greedy|FG Fixed|a12 · c078abcf|500|166.07|166.07|4.51|45.04|3.55|
|Ouro-2.6B-Thinking|MATH-500|1|greedy|FG Cost|a12 · c078abcf|500|165.81|165.81|4.51|51.77|3.55|
|Ouro-2.6B-Thinking|MATH-500|1|sampling|AR|a12 · 77884f42|500|46.25|46.25|1.00|—|1.00|
|Ouro-2.6B-Thinking|MATH-500|1|sampling|LoopSpec|a12 · 77884f42|500|96.99|96.99|0.77|90.56|2.10|
|Ouro-2.6B-Thinking|MATH-500|1|sampling|LCS|a12 · 77884f42|500|125.16|125.16|3.06|86.12|2.71|
|Ouro-2.6B-Thinking|MATH-500|1|sampling|FG Fixed|a12 · 77884f42|500|154.17|154.17|4.30|42.24|3.33|
|Ouro-2.6B-Thinking|MATH-500|1|sampling|FG Cost|a12 · 77884f42|500|154.11|154.11|4.30|46.15|3.33|
|Ouro-2.6B-Thinking|MATH-500|2|greedy|AR|a12 · 39c78864|500|93.93|93.57|1.00|—|1.00|
|Ouro-2.6B-Thinking|MATH-500|2|greedy|LoopSpec|a12 · 39c78864|500|187.48|195.07|0.78|91.27|2.00|
|Ouro-2.6B-Thinking|MATH-500|2|greedy|LCS|a12 · 39c78864|500|258.56|270.06|3.11|80.15|2.75|
|Ouro-2.6B-Thinking|MATH-500|2|greedy|FG Fixed|a12 · 39c78864|500|294.70|320.04|4.53|45.26|3.14|
|Ouro-2.6B-Thinking|MATH-500|2|greedy|FG Cost|a12 · 39c78864|500|294.57|320.30|4.52|52.99|3.14|
|Ouro-2.6B-Thinking|MATH-500|2|greedy|Pure DFlash2|a12 · 39c78864|500|183.31|197.45|2.94|28.36|1.95|
|Ouro-2.6B-Thinking|MATH-500|2|greedy|LCSH|a12 · 39c78864|500|303.94|328.23|4.17|46.84|3.24|
|Ouro-2.6B-Thinking|MATH-500|2|sampling|AR|a12 · dd758a5b|500|92.54|92.19|1.00|—|1.00|
|Ouro-2.6B-Thinking|MATH-500|2|sampling|LoopSpec|a12 · dd758a5b|500|157.01|162.99|0.77|90.51|1.70|
|Ouro-2.6B-Thinking|MATH-500|2|sampling|LCS|a12 · dd758a5b|500|217.41|225.46|3.08|86.55|2.35|
|Ouro-2.6B-Thinking|MATH-500|2|sampling|FG Fixed|a12 · dd758a5b|500|272.92|299.06|4.34|42.77|2.95|
|Ouro-2.6B-Thinking|MATH-500|2|sampling|FG Cost|a12 · dd758a5b|500|271.64|295.09|4.28|46.63|2.94|
|Ouro-2.6B-Thinking|MATH-500|2|sampling|Pure DFlash2|a12 · dd758a5b|500|164.36|178.89|2.71|24.90|1.78|
|Ouro-2.6B-Thinking|MATH-500|2|sampling|LCSH|a12 · dd758a5b|500|230.89|243.82|3.84|41.97|2.49|
|Ouro-2.6B-Thinking|MATH-500|4|greedy|AR|a12 · 0018860f|500|182.63|181.60|1.00|—|1.00|
|Ouro-2.6B-Thinking|MATH-500|4|greedy|LoopSpec|a12 · 0018860f|500|288.44|306.22|0.78|91.33|1.58|
|Ouro-2.6B-Thinking|MATH-500|4|greedy|LCS|a12 · 0018860f|500|480.23|517.65|3.12|80.29|2.63|
|Ouro-2.6B-Thinking|MATH-500|4|greedy|FG Fixed|a12 · 0018860f|500|526.78|610.40|4.53|45.23|2.88|
|Ouro-2.6B-Thinking|MATH-500|4|greedy|FG Cost|a12 · 0018860f|500|528.43|611.63|4.52|55.18|2.89|
|Ouro-2.6B-Thinking|MATH-500|4|greedy|Pure DFlash2|a12 · 0018860f|500|327.77|373.83|2.93|28.22|1.79|
|Ouro-2.6B-Thinking|MATH-500|4|greedy|LCSH|a12 · 0018860f|500|547.64|624.83|4.18|46.99|3.00|
|Ouro-2.6B-Thinking|MATH-500|4|sampling|AR|a12 · 70859fd0|500|179.40|178.40|1.00|—|1.00|
|Ouro-2.6B-Thinking|MATH-500|4|sampling|LoopSpec|a12 · 70859fd0|500|247.52|265.00|0.77|90.69|1.38|
|Ouro-2.6B-Thinking|MATH-500|4|sampling|LCS|a12 · 70859fd0|500|396.03|429.61|3.08|86.66|2.21|
|Ouro-2.6B-Thinking|MATH-500|4|sampling|FG Fixed|a12 · 70859fd0|500|484.91|563.96|4.34|42.81|2.70|
|Ouro-2.6B-Thinking|MATH-500|4|sampling|FG Cost|a12 · 70859fd0|500|480.57|558.28|4.28|47.95|2.68|
|Ouro-2.6B-Thinking|MATH-500|4|sampling|Pure DFlash2|a12 · 70859fd0|500|297.73|340.20|2.73|25.12|1.66|
|Ouro-2.6B-Thinking|MATH-500|4|sampling|LCSH|a12 · 70859fd0|500|408.26|459.48|3.87|42.40|2.28|
|Ouro-2.6B-Thinking|MATH-500|8|greedy|AR|a13 · 1264edf7|496|339.96|337.79|1.00|—|1.00|
|Ouro-2.6B-Thinking|MATH-500|8|greedy|LoopSpec|a13 · 1264edf7|496|410.53|436.81|0.78|91.26|1.21|
|Ouro-2.6B-Thinking|MATH-500|8|greedy|LCS|a13 · 1264edf7|496|850.40|944.73|3.10|79.78|2.50|
|Ouro-2.6B-Thinking|MATH-500|8|greedy|FG Fixed|a13 · 1264edf7|496|888.70|1067.43|4.54|45.29|2.61|
|Ouro-2.6B-Thinking|MATH-500|8|greedy|FG Cost|a13 · 1264edf7|496|922.18|1115.55|4.52|57.68|2.71|
|Ouro-2.6B-Thinking|MATH-500|8|greedy|Pure DFlash2|a13 · 1264edf7|496|521.02|605.62|2.94|28.28|1.53|
|Ouro-2.6B-Thinking|MATH-500|8|greedy|LCSH|a13 · 1264edf7|496|932.77|1092.51|4.09|52.96|2.74|
|Ouro-2.6B-Thinking|MATH-500|8|sampling|AR|a13 · 2fdfd4e0|496|332.57|330.44|1.00|—|1.00|
|Ouro-2.6B-Thinking|MATH-500|8|sampling|LoopSpec|a13 · 2fdfd4e0|496|351.58|380.39|0.77|90.65|1.06|
|Ouro-2.6B-Thinking|MATH-500|8|sampling|LCS|a13 · 2fdfd4e0|496|662.89|769.46|3.06|86.01|1.99|
|Ouro-2.6B-Thinking|MATH-500|8|sampling|FG Fixed|a13 · 2fdfd4e0|496|804.27|959.10|4.30|42.20|2.42|
|Ouro-2.6B-Thinking|MATH-500|8|sampling|FG Cost|a13 · 2fdfd4e0|496|838.90|1011.18|4.30|50.98|2.52|
|Ouro-2.6B-Thinking|MATH-500|8|sampling|Pure DFlash2|a13 · 2fdfd4e0|496|474.23|550.71|2.74|25.37|1.43|
|Ouro-2.6B-Thinking|MATH-500|8|sampling|LCSH|a13 · 2fdfd4e0|496|662.45|802.48|3.79|47.82|1.99|
|Ouro-2.6B-Thinking|MATH-500|16|greedy|AR|a13 · 9fea3133|496|618.95|614.97|1.00|—|1.00|
|Ouro-2.6B-Thinking|MATH-500|16|greedy|LoopSpec|a13 · 9fea3133|496|493.08|539.53|0.78|91.22|0.80|
|Ouro-2.6B-Thinking|MATH-500|16|greedy|LCS|a13 · 9fea3133|496|1410.09|1588.91|3.11|79.80|2.28|
|Ouro-2.6B-Thinking|MATH-500|16|greedy|FG Fixed|a13 · 9fea3133|496|1296.29|1581.62|4.54|45.29|2.09|
|Ouro-2.6B-Thinking|MATH-500|16|greedy|FG Cost|a13 · 9fea3133|496|1456.31|1788.65|4.48|62.66|2.35|
|Ouro-2.6B-Thinking|MATH-500|16|greedy|Pure DFlash2|a13 · 9fea3133|496|801.69|947.30|2.94|28.28|1.30|
|Ouro-2.6B-Thinking|MATH-500|16|greedy|LCSH|a13 · 9fea3133|496|1484.85|1760.08|4.08|52.72|2.40|
|Ouro-2.6B-Thinking|MATH-500|16|sampling|AR|a13 · 1264edf7|496|610.94|606.93|1.00|—|1.00|
|Ouro-2.6B-Thinking|MATH-500|16|sampling|LoopSpec|a13 · 1264edf7|496|476.84|513.38|0.77|90.58|0.78|
|Ouro-2.6B-Thinking|MATH-500|16|sampling|LCS|a13 · 1264edf7|496|1052.89|1257.94|3.07|86.50|1.72|
|Ouro-2.6B-Thinking|MATH-500|16|sampling|FG Fixed|a13 · 1264edf7|496|1164.40|1379.53|4.31|42.42|1.91|
|Ouro-2.6B-Thinking|MATH-500|16|sampling|FG Cost|a13 · 1264edf7|496|1298.86|1563.01|4.29|54.32|2.13|
|Ouro-2.6B-Thinking|MATH-500|16|sampling|Pure DFlash2|a13 · 1264edf7|496|716.56|845.35|2.71|24.95|1.17|
|Ouro-2.6B-Thinking|MATH-500|16|sampling|LCSH|a13 · 1264edf7|496|903.73|1232.45|3.82|48.28|1.48|
|Ouro-2.6B-Thinking|AIME25|1|greedy|AR|a13 · 9fea3133|30|46.41|46.41|1.00|—|1.00|
|Ouro-2.6B-Thinking|AIME25|1|greedy|LoopSpec|a13 · 9fea3133|30|113.04|113.04|0.77|90.94|2.44|
|Ouro-2.6B-Thinking|AIME25|1|greedy|LCS|a13 · 9fea3133|30|137.97|137.97|3.09|79.24|2.97|
|Ouro-2.6B-Thinking|AIME25|1|greedy|FG Fixed|a13 · 9fea3133|30|160.51|160.51|4.38|43.08|3.46|
|Ouro-2.6B-Thinking|AIME25|1|greedy|FG Cost|a13 · 9fea3133|30|160.78|160.78|4.39|52.71|3.46|
|Ouro-2.6B-Thinking|AIME25|1|greedy|Pure DFlash2|a13 · 9fea3133|30|99.68|99.68|3.08|30.34|2.15|
|Ouro-2.6B-Thinking|AIME25|1|greedy|LCSH|a13 · 9fea3133|30|171.52|171.52|4.21|47.55|3.70|
|Ouro-2.6B-Thinking|AIME25|1|sampling|AR|a13 · 1264edf7|30|45.59|45.59|1.00|—|1.00|
|Ouro-2.6B-Thinking|AIME25|1|sampling|LoopSpec|a13 · 1264edf7|30|95.98|95.98|0.78|91.23|2.11|
|Ouro-2.6B-Thinking|AIME25|1|sampling|LCS|a13 · 1264edf7|30|122.20|122.20|3.03|85.44|2.68|
|Ouro-2.6B-Thinking|AIME25|1|sampling|FG Fixed|a13 · 1264edf7|30|152.12|152.12|4.28|41.81|3.34|
|Ouro-2.6B-Thinking|AIME25|1|sampling|FG Cost|a13 · 1264edf7|30|152.21|152.21|4.28|46.68|3.34|
|Ouro-2.6B-Thinking|AIME25|1|sampling|Pure DFlash2|a13 · 1264edf7|30|87.97|87.97|2.76|25.46|1.93|
|Ouro-2.6B-Thinking|AIME25|1|sampling|LCSH|a13 · 1264edf7|30|137.16|137.16|3.81|41.50|3.01|
|Ouro-2.6B-Thinking|HumanEval|1|greedy|AR|a13 · 59f5ff86|164|45.93|45.93|1.00|—|1.00|
|Ouro-2.6B-Thinking|HumanEval|1|greedy|LoopSpec|a13 · 59f5ff86|164|110.45|110.45|0.77|90.64|2.40|
|Ouro-2.6B-Thinking|HumanEval|1|greedy|LCS|a13 · 59f5ff86|164|136.08|136.08|3.06|78.38|2.96|
|Ouro-2.6B-Thinking|HumanEval|1|greedy|FG Fixed|a13 · 59f5ff86|164|129.14|129.14|3.53|32.33|2.81|
|Ouro-2.6B-Thinking|HumanEval|1|greedy|FG Cost|a13 · 59f5ff86|164|129.14|129.14|3.53|40.55|2.81|
|Ouro-2.6B-Thinking|HumanEval|1|greedy|Pure DFlash2|a13 · 59f5ff86|164|90.08|90.08|2.73|25.15|1.96|
|Ouro-2.6B-Thinking|HumanEval|1|greedy|LCSH|a13 · 59f5ff86|164|161.66|161.66|3.97|43.95|3.52|
|Ouro-2.6B-Thinking|HumanEval|1|sampling|AR|a13 · 9fea3133|164|46.19|46.19|1.00|—|1.00|
|Ouro-2.6B-Thinking|HumanEval|1|sampling|LoopSpec|a13 · 9fea3133|164|93.62|93.62|0.75|89.28|2.03|
|Ouro-2.6B-Thinking|HumanEval|1|sampling|LCS|a13 · 9fea3133|164|123.35|123.35|3.03|85.73|2.67|
|Ouro-2.6B-Thinking|HumanEval|1|sampling|FG Fixed|a13 · 9fea3133|164|122.57|122.57|3.42|30.82|2.65|
|Ouro-2.6B-Thinking|HumanEval|1|sampling|FG Cost|a13 · 9fea3133|164|122.34|122.34|3.41|35.18|2.65|
|Ouro-2.6B-Thinking|HumanEval|1|sampling|Pure DFlash2|a13 · 9fea3133|164|81.75|81.75|2.49|21.60|1.77|
|Ouro-2.6B-Thinking|HumanEval|1|sampling|LCSH|a13 · 9fea3133|164|131.08|131.08|3.60|38.41|2.84|
|Ouro-2.6B-Thinking|HumanEval|2|greedy|AR|a12 · 0018860f|164|93.24|92.88|1.00|—|1.00|
|Ouro-2.6B-Thinking|HumanEval|2|greedy|LoopSpec|a12 · 0018860f|164|183.58|190.69|0.77|90.71|1.97|
|Ouro-2.6B-Thinking|HumanEval|2|greedy|LCS|a12 · 0018860f|164|255.31|265.07|3.08|79.15|2.74|
|Ouro-2.6B-Thinking|HumanEval|2|greedy|FG Fixed|a12 · 0018860f|164|236.36|251.02|3.53|32.30|2.54|
|Ouro-2.6B-Thinking|HumanEval|2|greedy|FG Cost|a12 · 0018860f|164|236.96|251.82|3.53|40.30|2.54|
|Ouro-2.6B-Thinking|HumanEval|2|greedy|Pure DFlash2|a12 · 0018860f|164|167.11|176.59|2.73|25.24|1.79|
|Ouro-2.6B-Thinking|HumanEval|2|greedy|LCSH|a12 · 0018860f|164|293.99|313.02|3.98|44.00|3.15|
|Ouro-2.6B-Thinking|HumanEval|2|sampling|AR|a12 · 70859fd0|164|91.54|91.19|1.00|—|1.00|
|Ouro-2.6B-Thinking|HumanEval|2|sampling|LoopSpec|a12 · 70859fd0|164|154.55|160.19|0.75|89.68|1.69|
|Ouro-2.6B-Thinking|HumanEval|2|sampling|LCS|a12 · 70859fd0|164|212.33|219.71|3.01|85.39|2.32|
|Ouro-2.6B-Thinking|HumanEval|2|sampling|FG Fixed|a12 · 70859fd0|164|220.79|236.83|3.45|31.15|2.41|
|Ouro-2.6B-Thinking|HumanEval|2|sampling|FG Cost|a12 · 70859fd0|164|221.74|232.71|3.39|34.14|2.42|
|Ouro-2.6B-Thinking|HumanEval|2|sampling|Pure DFlash2|a12 · 70859fd0|164|148.18|157.39|2.47|21.46|1.62|
|Ouro-2.6B-Thinking|HumanEval|2|sampling|LCSH|a12 · 70859fd0|164|217.27|227.78|3.58|38.08|2.37|
|Ouro-2.6B-Thinking|HumanEval|4|greedy|AR|a12 · 39c78864|164|180.55|179.54|1.00|—|1.00|
|Ouro-2.6B-Thinking|HumanEval|4|greedy|LoopSpec|a12 · 39c78864|164|277.68|293.49|0.77|90.68|1.54|
|Ouro-2.6B-Thinking|HumanEval|4|greedy|LCS|a12 · 39c78864|164|467.45|504.63|3.07|78.50|2.59|
|Ouro-2.6B-Thinking|HumanEval|4|greedy|FG Fixed|a12 · 39c78864|164|424.45|476.53|3.55|32.49|2.35|
|Ouro-2.6B-Thinking|HumanEval|4|greedy|FG Cost|a12 · 39c78864|164|428.63|476.31|3.55|43.08|2.37|
|Ouro-2.6B-Thinking|HumanEval|4|sampling|AR|a12 · dd758a5b|164|177.29|176.30|1.00|—|1.00|
|Ouro-2.6B-Thinking|HumanEval|4|sampling|LoopSpec|a12 · dd758a5b|164|238.64|255.13|0.75|89.55|1.35|
|Ouro-2.6B-Thinking|HumanEval|4|sampling|LCS|a12 · dd758a5b|164|385.04|416.53|3.02|85.01|2.17|
|Ouro-2.6B-Thinking|HumanEval|4|sampling|FG Fixed|a12 · dd758a5b|164|397.11|444.05|3.45|31.25|2.24|
|Ouro-2.6B-Thinking|HumanEval|16|greedy|AR|a13 · 59f5ff86|160|600.01|596.12|1.00|—|1.00|
|Ouro-2.6B-Thinking|HumanEval|16|greedy|LoopSpec|a13 · 59f5ff86|160|510.00|538.57|0.77|90.70|0.85|
|Ouro-2.6B-Thinking|HumanEval|16|greedy|LCS|a13 · 59f5ff86|160|1384.95|1543.82|3.06|78.59|2.31|
|Ouro-2.6B-Thinking|HumanEval|16|greedy|FG Fixed|a13 · 59f5ff86|160|1042.13|1183.60|3.55|32.52|1.74|
|Ouro-2.6B-Thinking|HumanEval|16|greedy|FG Cost|a13 · 59f5ff86|160|1190.90|1346.20|3.52|50.59|1.98|
|Ouro-2.6B-Thinking|HumanEval|16|greedy|Pure DFlash2|a13 · 59f5ff86|160|735.76|849.06|2.74|25.33|1.23|
|Ouro-2.6B-Thinking|HumanEval|16|greedy|LCSH|a13 · 59f5ff86|160|1436.80|1679.13|3.94|50.41|2.39|
|Ouro-2.6B-Thinking|HumanEval|16|sampling|AR|a13 · 2fdfd4e0|160|594.77|590.85|1.00|—|1.00|
|Ouro-2.6B-Thinking|HumanEval|16|sampling|LoopSpec|a13 · 2fdfd4e0|160|457.48|489.18|0.75|89.69|0.77|
|Ouro-2.6B-Thinking|HumanEval|16|sampling|LCS|a13 · 2fdfd4e0|160|896.92|1230.70|3.02|85.26|1.51|
|Ouro-2.6B-Thinking|HumanEval|16|sampling|FG Fixed|a13 · 2fdfd4e0|160|962.38|1065.54|3.47|31.44|1.62|
|Ouro-2.6B-Thinking|HumanEval|16|sampling|FG Cost|a13 · 2fdfd4e0|160|1063.39|1227.63|3.46|45.31|1.79|
|Ouro-2.6B-Thinking|HumanEval|16|sampling|Pure DFlash2|a13 · 2fdfd4e0|160|640.69|753.78|2.46|21.18|1.08|
|Ouro-2.6B-Thinking|HumanEval|16|sampling|LCSH|a13 · 2fdfd4e0|160|651.93|1132.47|3.52|43.32|1.10|
|Ouro-2.6B-Thinking|MBPP|1|greedy|AR|a13 · 59f5ff86|500|46.95|46.95|1.00|—|1.00|
|Ouro-2.6B-Thinking|MBPP|1|greedy|LoopSpec|a13 · 59f5ff86|500|110.29|110.29|0.74|89.00|2.35|
|Ouro-2.6B-Thinking|MBPP|1|greedy|LCS|a13 · 59f5ff86|500|136.20|136.20|3.01|77.27|2.90|
|Ouro-2.6B-Thinking|MBPP|1|greedy|FG Fixed|a13 · 59f5ff86|500|123.31|123.31|3.35|29.92|2.63|
|Ouro-2.6B-Thinking|MBPP|1|greedy|FG Cost|a13 · 59f5ff86|500|123.39|123.39|3.34|37.68|2.63|
|Ouro-2.6B-Thinking|MBPP|1|greedy|Pure DFlash2|a13 · 59f5ff86|500|92.92|92.92|2.58|23.02|1.98|
|Ouro-2.6B-Thinking|MBPP|1|greedy|LCSH|a13 · 59f5ff86|500|156.57|156.57|3.79|41.25|3.33|
|Ouro-2.6B-Thinking|MBPP|1|sampling|AR|a13 · 5c246b45|500|46.50|46.50|1.00|—|1.00|
|Ouro-2.6B-Thinking|MBPP|1|sampling|LoopSpec|a13 · 5c246b45|500|93.36|93.36|0.73|88.18|2.01|
|Ouro-2.6B-Thinking|MBPP|1|sampling|LCS|a13 · 5c246b45|500|120.97|120.97|2.95|84.17|2.60|
|Ouro-2.6B-Thinking|MBPP|1|sampling|FG Fixed|a13 · 5c246b45|500|116.24|116.24|3.24|28.55|2.50|
|Ouro-2.6B-Thinking|MBPP|1|sampling|FG Cost|a13 · 5c246b45|500|116.36|116.36|3.24|33.11|2.50|
|Ouro-2.6B-Thinking|MBPP|1|sampling|Pure DFlash2|a13 · 5c246b45|500|81.66|81.66|2.31|18.96|1.76|
|Ouro-2.6B-Thinking|MBPP|1|sampling|LCSH|a13 · 5c246b45|500|124.55|124.55|3.41|35.59|2.68|
|Ouro-2.6B-Thinking|BBH|1|greedy|AR|a13 · 16632623|6511|46.61|46.61|1.00|—|1.00|
|Ouro-2.6B-Thinking|BBH|1|greedy|LoopSpec|a13 · 16632623|6511|104.52|104.52|0.70|86.36|2.24|
|Ouro-2.6B-Thinking|BBH|1|greedy|LCS|a13 · 16632623|6511|128.66|128.66|2.87|72.44|2.76|
|Ouro-2.6B-Thinking|BBH|1|greedy|FG Fixed|a13 · 16632623|6511|142.47|142.47|3.89|36.96|3.06|
|Ouro-2.6B-Thinking|BBH|1|greedy|FG Cost|a13 · 16632623|6511|142.27|142.27|3.89|45.19|3.05|
|Ouro-2.6B-Thinking|BBH|1|greedy|Pure DFlash2|a13 · 16632623|6511|98.06|98.06|2.88|27.38|2.10|
|Ouro-2.6B-Thinking|BBH|1|greedy|LCSH|a13 · 16632623|6511|151.52|151.52|3.69|39.75|3.25|
|Ouro-2.6B-Thinking|BBH|1|sampling|AR|a13 · ed8ecaa8|6511|46.24|46.24|1.00|—|1.00|
|Ouro-2.6B-Thinking|BBH|1|sampling|LoopSpec|a13 · ed8ecaa8|6511|84.33|84.33|0.66|83.08|1.82|
|Ouro-2.6B-Thinking|MT-Bench|1|greedy|AR|a13 · 5c246b45|160|46.49|46.49|1.00|—|1.00|
|Ouro-2.6B-Thinking|MT-Bench|1|greedy|LoopSpec|a13 · 5c246b45|160|96.10|96.10|0.65|82.27|2.07|
|Ouro-2.6B-Thinking|MT-Bench|1|greedy|LCS|a13 · 5c246b45|160|117.91|117.91|2.67|65.56|2.54|
|Ouro-2.6B-Thinking|MT-Bench|1|greedy|FG Fixed|a13 · 5c246b45|160|113.84|113.84|3.11|26.86|2.45|
|Ouro-2.6B-Thinking|MT-Bench|1|greedy|FG Cost|a13 · 5c246b45|160|114.06|114.06|3.11|37.24|2.45|
|Ouro-2.6B-Thinking|MT-Bench|1|greedy|Pure DFlash2|a13 · 5c246b45|160|81.11|81.11|2.45|21.06|1.74|
|Ouro-2.6B-Thinking|MT-Bench|1|greedy|LCSH|a13 · 5c246b45|160|128.41|128.41|3.18|32.19|2.76|
|Ouro-1.4B-Thinking|GSM8K|1|greedy|AR|a13 · 16632623|1319|88.63|88.63|1.00|—|1.00|
|Ouro-1.4B-Thinking|GSM8K|1|greedy|LoopSpec|a13 · 16632623|1319|164.05|164.05|0.67|84.38|1.85|
|Ouro-1.4B-Thinking|GSM8K|1|greedy|LCS|a13 · 16632623|1319|233.59|233.59|2.83|71.87|2.64|
|Ouro-1.4B-Thinking|GSM8K|1|greedy|FG Fixed|a13 · 16632623|1319|352.24|352.24|5.03|51.78|3.97|
|Ouro-1.4B-Thinking|GSM8K|1|greedy|FG Cost|a13 · 16632623|1319|350.31|350.31|5.03|56.10|3.95|
|Ouro-1.4B-Thinking|GSM8K|1|greedy|Pure DFlash2|a13 · 16632623|1319|201.53|201.53|3.22|32.42|2.27|
|Ouro-1.4B-Thinking|GSM8K|1|greedy|LCSH|a13 · 16632623|1319|265.61|265.61|3.70|39.75|3.00|
|Ouro-1.4B-Thinking|GSM8K|1|sampling|AR|a10 · 70c9272b|1319|87.06|87.06|1.00|—|1.00|
|Ouro-1.4B-Thinking|GSM8K|1|sampling|LoopSpec|a10 · 70c9272b|1319|119.87|119.87|0.60|78.46|1.38|
|Ouro-1.4B-Thinking|GSM8K|1|sampling|LCS|a10 · 70c9272b|1319|193.24|193.24|2.76|81.40|2.22|
|Ouro-1.4B-Thinking|GSM8K|1|sampling|FG Fixed|a10 · 70c9272b|1319|320.39|320.39|4.76|48.25|3.68|
|Ouro-1.4B-Thinking|GSM8K|1|sampling|FG Cost|a10 · 70c9272b|1319|319.24|319.24|4.76|50.52|3.67|
|Ouro-1.4B-Thinking|GSM8K|1|sampling|Pure DFlash2|a10 · 70c9272b|1319|181.43|181.43|2.95|28.48|2.08|
|Ouro-1.4B-Thinking|GSM8K|1|sampling|LCSH|a10 · 70c9272b|1319|228.27|228.27|3.87|42.26|2.62|
|Ouro-1.4B-Thinking|MATH-500|1|greedy|AR|a10 · 28724466|500|88.75|88.75|1.00|—|1.00|
|Ouro-1.4B-Thinking|MATH-500|1|greedy|LoopSpec|a10 · 28724466|500|167.94|167.94|0.69|85.48|1.89|
|Ouro-1.4B-Thinking|MATH-500|1|greedy|LCS|a10 · 28724466|500|237.59|237.59|2.87|72.71|2.68|
|Ouro-1.4B-Thinking|MATH-500|1|greedy|FG Fixed|a10 · 28724466|500|296.33|296.33|4.21|41.09|3.34|
|Ouro-1.4B-Thinking|MATH-500|1|greedy|FG Cost|a10 · 28724466|500|294.99|294.99|4.20|50.55|3.32|
|Ouro-1.4B-Thinking|MATH-500|1|greedy|Pure DFlash2|a10 · 28724466|500|182.16|182.16|2.92|28.01|2.05|
|Ouro-1.4B-Thinking|MATH-500|1|greedy|LCSH|a10 · 28724466|500|264.68|264.68|3.70|39.84|2.98|
|Ouro-1.4B-Thinking|MATH-500|1|sampling|AR|a10 · 70c9272b|500|87.14|87.14|1.00|—|1.00|
|Ouro-1.4B-Thinking|MATH-500|1|sampling|LoopSpec|a10 · 70c9272b|500|124.44|124.44|0.63|81.36|1.43|
|Ouro-1.4B-Thinking|MATH-500|1|sampling|LCS|a10 · 70c9272b|500|196.23|196.23|2.81|81.60|2.25|
|Ouro-1.4B-Thinking|MATH-500|1|sampling|FG Fixed|a10 · 70c9272b|500|270.97|270.97|4.03|38.76|3.11|
|Ouro-1.4B-Thinking|MATH-500|1|sampling|FG Cost|a10 · 70c9272b|500|269.82|269.82|4.03|44.02|3.10|
|Ouro-1.4B-Thinking|MATH-500|1|sampling|Pure DFlash2|a10 · 70c9272b|500|165.33|165.33|2.72|25.08|1.90|
|Ouro-1.4B-Thinking|MATH-500|1|sampling|LCSH|a10 · 70c9272b|500|213.90|213.90|3.65|39.00|2.45|
|Ouro-1.4B-Thinking|MATH-500|2|greedy|AR|a10 · 28724466|500|178.40|177.74|1.00|—|1.00|
|Ouro-1.4B-Thinking|MATH-500|2|greedy|LoopSpec|a10 · 28724466|500|262.96|273.60|0.69|85.50|1.47|
|Ouro-1.4B-Thinking|MATH-500|2|greedy|LCS|a10 · 28724466|500|435.84|456.61|2.87|72.90|2.44|
|Ouro-1.4B-Thinking|MATH-500|2|greedy|FG Fixed|a10 · 28724466|500|523.58|569.58|4.21|41.07|2.93|
|Ouro-1.4B-Thinking|MATH-500|2|greedy|FG Cost|a10 · 28724466|500|519.60|564.28|4.20|50.70|2.91|
|Ouro-1.4B-Thinking|MATH-500|2|greedy|Pure DFlash2|a10 · 28724466|500|325.81|354.08|2.92|28.08|1.83|
|Ouro-1.4B-Thinking|MATH-500|2|greedy|LCSH|a10 · 28724466|500|465.38|505.71|3.70|39.85|2.61|
|Ouro-1.4B-Thinking|MATH-500|2|sampling|AR|a10 · 70c9272b|500|173.30|172.65|1.00|—|1.00|
|Ouro-1.4B-Thinking|MATH-500|2|sampling|LoopSpec|a10 · 70c9272b|500|193.07|204.52|0.63|81.27|1.11|
|Ouro-1.4B-Thinking|MATH-500|2|sampling|LCS|a10 · 70c9272b|500|316.00|335.49|2.81|81.58|1.82|
|Ouro-1.4B-Thinking|MATH-500|2|sampling|FG Fixed|a10 · 70c9272b|500|475.92|515.95|4.02|38.54|2.75|
|Ouro-1.4B-Thinking|MATH-500|2|sampling|FG Cost|a10 · 70c9272b|500|478.56|515.84|4.01|44.76|2.76|
|Ouro-1.4B-Thinking|MATH-500|2|sampling|Pure DFlash2|a10 · 70c9272b|500|292.97|317.45|2.70|24.74|1.69|
|Ouro-1.4B-Thinking|MATH-500|2|sampling|LCSH|a10 · 70c9272b|500|336.58|355.58|3.66|39.28|1.94|
|Ouro-1.4B-Thinking|MATH-500|4|greedy|AR|a10 · 28724466|500|346.07|344.19|1.00|—|1.00|
|Ouro-1.4B-Thinking|MATH-500|4|greedy|LoopSpec|a10 · 28724466|500|380.62|402.79|0.69|85.44|1.10|
|Ouro-1.4B-Thinking|MATH-500|4|greedy|LCS|a10 · 28724466|500|806.68|877.64|2.87|72.92|2.33|
|Ouro-1.4B-Thinking|MATH-500|4|greedy|FG Fixed|a10 · 28724466|500|935.08|1084.19|4.21|41.13|2.70|
|Ouro-1.4B-Thinking|MATH-500|4|greedy|FG Cost|a10 · 28724466|500|930.97|1082.73|4.20|53.44|2.69|
|Ouro-1.4B-Thinking|MATH-500|4|greedy|Pure DFlash2|a10 · 28724466|500|585.50|674.62|2.92|28.06|1.69|
|Ouro-1.4B-Thinking|MATH-500|4|greedy|LCSH|a10 · 28724466|500|836.24|970.15|3.72|40.12|2.42|
|Ouro-1.4B-Thinking|MATH-500|4|sampling|AR|a10 · 70c9272b|500|336.11|334.26|1.00|—|1.00|
|Ouro-1.4B-Thinking|MATH-500|4|sampling|LoopSpec|a10 · 70c9272b|500|287.82|314.22|0.63|81.26|0.86|
|Ouro-1.4B-Thinking|MATH-500|4|sampling|LCS|a10 · 70c9272b|500|558.78|631.27|2.80|81.29|1.66|
|Ouro-1.4B-Thinking|MATH-500|4|sampling|FG Fixed|a10 · 70c9272b|500|841.87|967.46|4.03|38.71|2.50|
|Ouro-1.4B-Thinking|MATH-500|4|sampling|FG Cost|a10 · 70c9272b|500|832.36|965.97|3.98|46.73|2.48|
|Ouro-1.4B-Thinking|MATH-500|4|sampling|Pure DFlash2|a10 · 70c9272b|500|528.43|604.29|2.71|24.93|1.57|
|Ouro-1.4B-Thinking|MATH-500|4|sampling|LCSH|a10 · 70c9272b|500|585.40|655.47|3.66|39.25|1.74|
|Ouro-1.4B-Thinking|MATH-500|8|greedy|AR|a10 · 28724466|496|653.96|649.93|1.00|—|1.00|
|Ouro-1.4B-Thinking|MATH-500|8|greedy|LoopSpec|a10 · 28724466|496|527.15|558.62|0.69|85.53|0.81|
|Ouro-1.4B-Thinking|MATH-500|8|greedy|LCS|a10 · 28724466|496|1467.94|1630.94|2.88|73.08|2.24|
|Ouro-1.4B-Thinking|MATH-500|8|greedy|FG Fixed|a10 · 28724466|496|1584.15|1910.43|4.22|41.15|2.42|
|Ouro-1.4B-Thinking|MATH-500|8|greedy|FG Cost|a10 · 28724466|496|1645.70|1992.31|4.19|55.77|2.52|
|Ouro-1.4B-Thinking|MATH-500|8|greedy|Pure DFlash2|a10 · 28724466|496|942.22|1104.37|2.92|28.02|1.44|
|Ouro-1.4B-Thinking|MATH-500|8|greedy|LCSH|a10 · 28724466|496|1442.01|1727.32|3.67|45.78|2.21|
|Ouro-1.4B-Thinking|MATH-500|8|sampling|AR|a10 · 70c9272b|496|635.37|631.49|1.00|—|1.00|
|Ouro-1.4B-Thinking|MATH-500|8|sampling|LoopSpec|a10 · 70c9272b|496|424.56|468.02|0.64|81.85|0.67|
|Ouro-1.4B-Thinking|MATH-500|8|sampling|LCS|a10 · 70c9272b|496|1007.26|1129.19|2.79|81.11|1.59|
|Ouro-1.4B-Thinking|MATH-500|8|sampling|FG Fixed|a10 · 70c9272b|496|1387.66|1646.10|4.01|38.52|2.18|
|Ouro-1.4B-Thinking|MATH-500|8|sampling|FG Cost|a10 · 70c9272b|496|1427.80|1718.54|4.00|49.12|2.25|
|Ouro-1.4B-Thinking|MATH-500|8|sampling|Pure DFlash2|a10 · 70c9272b|496|830.47|966.59|2.68|24.57|1.31|
|Ouro-1.4B-Thinking|MATH-500|8|sampling|LCSH|a10 · 70c9272b|496|991.37|1156.10|3.60|44.50|1.56|
|Ouro-1.4B-Thinking|MATH-500|16|greedy|AR|a10 · 28724466|496|1192.07|1184.95|1.00|—|1.00|
|Ouro-1.4B-Thinking|MATH-500|16|greedy|LoopSpec|a10 · 28724466|496|643.30|679.10|0.69|85.52|0.54|
|Ouro-1.4B-Thinking|MATH-500|16|greedy|LCS|a10 · 28724466|496|2397.50|2686.87|2.87|72.62|2.01|
|Ouro-1.4B-Thinking|MATH-500|16|greedy|FG Fixed|a10 · 28724466|496|2348.91|2819.11|4.22|41.15|1.97|
|Ouro-1.4B-Thinking|MATH-500|16|greedy|FG Cost|a10 · 28724466|496|2614.01|3195.74|4.15|60.61|2.19|
|Ouro-1.4B-Thinking|MATH-500|16|greedy|Pure DFlash2|a10 · 28724466|496|1444.38|1731.22|2.93|28.13|1.21|
|Ouro-1.4B-Thinking|MATH-500|16|greedy|LCSH|a10 · 28724466|496|2277.91|2786.62|3.66|45.53|1.91|
|Ouro-1.4B-Thinking|MATH-500|16|sampling|AR|a10 · 70c9272b|496|1156.78|1149.79|1.00|—|1.00|
|Ouro-1.4B-Thinking|MATH-500|16|sampling|LoopSpec|a10 · 70c9272b|496|545.43|596.43|0.63|81.38|0.47|
|Ouro-1.4B-Thinking|MATH-500|16|sampling|LCS|a10 · 70c9272b|496|1466.28|1811.41|2.81|81.58|1.27|
|Ouro-1.4B-Thinking|MATH-500|16|sampling|FG Fixed|a10 · 70c9272b|496|1970.18|2347.53|4.03|38.74|1.70|
|Ouro-1.4B-Thinking|MATH-500|16|sampling|FG Cost|a10 · 70c9272b|496|2217.42|2658.33|4.00|54.55|1.92|
|Ouro-1.4B-Thinking|MATH-500|16|sampling|Pure DFlash2|a10 · 70c9272b|496|1258.21|1497.42|2.69|24.60|1.09|
|Ouro-1.4B-Thinking|MATH-500|16|sampling|LCSH|a10 · 70c9272b|496|1203.19|1709.49|3.60|44.60|1.04|
|Ouro-1.4B-Thinking|AIME25|1|greedy|AR|a10 · 28724466|30|84.42|84.42|1.00|—|1.00|
|Ouro-1.4B-Thinking|AIME25|1|greedy|LoopSpec|a10 · 28724466|30|163.48|163.48|0.69|85.59|1.94|
|Ouro-1.4B-Thinking|AIME25|1|greedy|LCS|a10 · 28724466|30|237.38|237.38|2.89|73.46|2.81|
|Ouro-1.4B-Thinking|AIME25|1|greedy|FG Fixed|a10 · 28724466|30|284.48|284.48|4.07|39.12|3.37|
|Ouro-1.4B-Thinking|AIME25|1|greedy|FG Cost|a10 · 28724466|30|283.55|283.55|4.06|48.94|3.36|
|Ouro-1.4B-Thinking|AIME25|1|greedy|Pure DFlash2|a10 · 28724466|30|172.94|172.94|2.95|28.37|2.05|
|Ouro-1.4B-Thinking|AIME25|1|greedy|LCSH|a10 · 28724466|30|262.67|262.67|3.70|40.10|3.11|
|Ouro-1.4B-Thinking|AIME25|1|sampling|AR|a10 · 70c9272b|30|82.97|82.97|1.00|—|1.00|
|Ouro-1.4B-Thinking|AIME25|1|sampling|LoopSpec|a10 · 70c9272b|30|121.89|121.89|0.64|82.07|1.47|
|Ouro-1.4B-Thinking|AIME25|1|sampling|LCS|a10 · 70c9272b|30|199.94|199.94|2.88|83.26|2.41|
|Ouro-1.4B-Thinking|AIME25|1|sampling|FG Fixed|a10 · 70c9272b|30|266.49|266.49|3.98|37.96|3.21|
|Ouro-1.4B-Thinking|AIME25|1|sampling|FG Cost|a10 · 70c9272b|30|266.17|266.17|3.98|44.59|3.21|
|Ouro-1.4B-Thinking|AIME25|1|sampling|Pure DFlash2|a10 · 70c9272b|30|162.96|162.96|2.84|26.68|1.96|
|Ouro-1.4B-Thinking|AIME25|1|sampling|LCSH|a10 · 70c9272b|30|212.28|212.28|3.63|38.73|2.56|
|Ouro-1.4B-Thinking|HumanEval|1|greedy|AR|a10 · 28724466|164|88.28|88.28|1.00|—|1.00|
|Ouro-1.4B-Thinking|HumanEval|1|greedy|LoopSpec|a10 · 28724466|164|167.51|167.51|0.69|85.68|1.90|
|Ouro-1.4B-Thinking|HumanEval|1|greedy|LCS|a10 · 28724466|164|235.86|235.86|2.86|72.61|2.67|
|Ouro-1.4B-Thinking|HumanEval|1|greedy|FG Fixed|a10 · 28724466|164|234.14|234.14|3.33|29.65|2.65|
|Ouro-1.4B-Thinking|HumanEval|1|greedy|FG Cost|a10 · 28724466|164|233.16|233.16|3.32|38.94|2.64|
|Ouro-1.4B-Thinking|HumanEval|1|greedy|Pure DFlash2|a10 · 28724466|164|163.09|163.09|2.71|24.87|1.85|
|Ouro-1.4B-Thinking|HumanEval|1|greedy|LCSH|a10 · 28724466|164|260.09|260.09|3.64|39.09|2.95|
|Ouro-1.4B-Thinking|HumanEval|1|sampling|AR|a10 · 70c9272b|164|86.61|86.61|1.00|—|1.00|
|Ouro-1.4B-Thinking|HumanEval|1|sampling|LoopSpec|a10 · 70c9272b|164|124.18|124.18|0.63|81.35|1.43|
|Ouro-1.4B-Thinking|HumanEval|1|sampling|LCS|a10 · 70c9272b|164|196.24|196.24|2.82|82.03|2.27|
|Ouro-1.4B-Thinking|HumanEval|1|sampling|FG Fixed|a10 · 70c9272b|164|215.91|215.91|3.21|28.16|2.49|
|Ouro-1.4B-Thinking|HumanEval|1|sampling|FG Cost|a10 · 70c9272b|164|216.01|216.01|3.21|33.70|2.49|
|Ouro-1.4B-Thinking|HumanEval|1|sampling|Pure DFlash2|a10 · 70c9272b|164|144.66|144.66|2.46|21.20|1.67|
|Ouro-1.4B-Thinking|HumanEval|1|sampling|LCSH|a10 · 70c9272b|164|202.33|202.33|3.45|36.29|2.34|
|Ouro-1.4B-Thinking|HumanEval|2|greedy|AR|a10 · 28724466|164|178.10|177.43|1.00|—|1.00|
|Ouro-1.4B-Thinking|HumanEval|2|greedy|LoopSpec|a10 · 28724466|164|263.81|274.58|0.69|85.65|1.48|
|Ouro-1.4B-Thinking|HumanEval|2|greedy|LCS|a10 · 28724466|164|429.85|451.42|2.84|71.63|2.41|
|Ouro-1.4B-Thinking|HumanEval|2|greedy|FG Fixed|a10 · 28724466|164|422.03|449.52|3.31|29.45|2.37|
|Ouro-1.4B-Thinking|HumanEval|2|greedy|FG Cost|a10 · 28724466|164|425.33|451.41|3.33|38.53|2.39|
|Ouro-1.4B-Thinking|HumanEval|2|greedy|Pure DFlash2|a10 · 28724466|164|296.72|316.80|2.71|24.80|1.67|
|Ouro-1.4B-Thinking|HumanEval|2|greedy|LCSH|a10 · 28724466|164|459.97|496.94|3.62|38.82|2.58|
|Ouro-1.4B-Thinking|HumanEval|2|sampling|AR|a10 · 70c9272b|164|172.26|171.63|1.00|—|1.00|
|Ouro-1.4B-Thinking|HumanEval|2|sampling|LoopSpec|a10 · 70c9272b|164|192.53|202.29|0.63|81.15|1.12|
|Ouro-1.4B-Thinking|HumanEval|2|sampling|LCS|a10 · 70c9272b|164|320.63|336.28|2.81|81.75|1.86|
|Ouro-1.4B-Thinking|HumanEval|2|sampling|FG Fixed|a10 · 70c9272b|164|392.47|415.14|3.24|28.56|2.28|
|Ouro-1.4B-Thinking|HumanEval|2|sampling|FG Cost|a10 · 70c9272b|164|390.57|414.93|3.23|34.50|2.27|
|Ouro-1.4B-Thinking|HumanEval|2|sampling|Pure DFlash2|a10 · 70c9272b|164|263.71|282.66|2.48|21.49|1.53|
|Ouro-1.4B-Thinking|HumanEval|2|sampling|LCSH|a10 · 70c9272b|164|322.86|339.65|3.50|36.87|1.87|
|Ouro-1.4B-Thinking|HumanEval|4|greedy|AR|a10 · 28724466|164|342.75|340.88|1.00|—|1.00|
|Ouro-1.4B-Thinking|HumanEval|4|greedy|LoopSpec|a10 · 28724466|164|376.45|397.50|0.69|85.69|1.10|
|Ouro-1.4B-Thinking|HumanEval|4|greedy|LCS|a10 · 28724466|164|794.68|863.32|2.85|72.20|2.32|
|Ouro-1.4B-Thinking|HumanEval|4|greedy|FG Fixed|a10 · 28724466|164|758.77|851.98|3.32|29.64|2.21|
|Ouro-1.4B-Thinking|HumanEval|4|greedy|FG Cost|a10 · 28724466|164|761.17|852.91|3.31|42.47|2.22|
|Ouro-1.4B-Thinking|HumanEval|4|greedy|Pure DFlash2|a10 · 28724466|164|546.76|613.55|2.71|24.93|1.60|
|Ouro-1.4B-Thinking|HumanEval|4|greedy|LCSH|a10 · 28724466|164|807.07|945.50|3.61|38.74|2.35|
|Ouro-1.4B-Thinking|HumanEval|4|sampling|AR|a10 · 70c9272b|164|333.32|331.48|1.00|—|1.00|
|Ouro-1.4B-Thinking|HumanEval|4|sampling|LoopSpec|a10 · 70c9272b|164|290.60|314.18|0.63|80.82|0.87|
|Ouro-1.4B-Thinking|HumanEval|4|sampling|LCS|a10 · 70c9272b|164|574.02|628.61|2.79|81.53|1.72|
|Ouro-1.4B-Thinking|HumanEval|4|sampling|FG Fixed|a10 · 70c9272b|164|682.17|755.35|3.18|27.75|2.05|
|Ouro-1.4B-Thinking|HumanEval|4|sampling|FG Cost|a10 · 70c9272b|164|697.78|774.40|3.21|36.94|2.09|
|Ouro-1.4B-Thinking|HumanEval|4|sampling|Pure DFlash2|a10 · 70c9272b|164|486.86|543.58|2.49|21.68|1.46|
|Ouro-1.4B-Thinking|HumanEval|4|sampling|LCSH|a10 · 70c9272b|164|558.04|625.01|3.46|36.37|1.67|
|Ouro-1.4B-Thinking|HumanEval|8|greedy|AR|a10 · 28724466|160|639.81|635.94|1.00|—|1.00|
|Ouro-1.4B-Thinking|HumanEval|8|greedy|LoopSpec|a10 · 28724466|160|513.26|544.43|0.69|85.94|0.80|
|Ouro-1.4B-Thinking|HumanEval|8|greedy|LCS|a10 · 28724466|160|1413.05|1599.69|2.85|72.09|2.21|
|Ouro-1.4B-Thinking|HumanEval|8|greedy|FG Fixed|a10 · 28724466|160|1279.43|1478.32|3.35|29.98|2.00|
|Ouro-1.4B-Thinking|HumanEval|8|greedy|FG Cost|a10 · 28724466|160|1331.64|1537.28|3.31|45.82|2.08|
|Ouro-1.4B-Thinking|HumanEval|8|greedy|Pure DFlash2|a10 · 28724466|160|864.89|997.68|2.72|25.06|1.35|
|Ouro-1.4B-Thinking|HumanEval|8|greedy|LCSH|a10 · 28724466|160|1398.50|1671.57|3.57|44.16|2.19|
|Ouro-1.4B-Thinking|HumanEval|8|sampling|AR|a10 · 70c9272b|160|620.73|616.92|1.00|—|1.00|
|Ouro-1.4B-Thinking|HumanEval|8|sampling|LoopSpec|a10 · 70c9272b|160|407.03|448.32|0.63|81.23|0.66|
|Ouro-1.4B-Thinking|HumanEval|8|sampling|LCS|a10 · 70c9272b|160|844.02|1123.73|2.80|81.29|1.36|
|Ouro-1.4B-Thinking|HumanEval|8|sampling|FG Fixed|a10 · 70c9272b|160|1142.03|1298.55|3.23|28.54|1.84|
|Ouro-1.4B-Thinking|HumanEval|8|sampling|FG Cost|a10 · 70c9272b|160|1193.54|1367.94|3.24|39.63|1.92|
|Ouro-1.4B-Thinking|HumanEval|8|sampling|Pure DFlash2|a10 · 70c9272b|160|765.51|862.90|2.49|21.60|1.23|
|Ouro-1.4B-Thinking|HumanEval|8|sampling|LCSH|a10 · 70c9272b|160|935.02|1087.35|3.43|41.70|1.51|
|Ouro-1.4B-Thinking|HumanEval|16|greedy|AR|a10 · 28724466|160|1147.01|1140.16|1.00|—|1.00|
|Ouro-1.4B-Thinking|HumanEval|16|greedy|LoopSpec|a10 · 28724466|160|598.45|640.68|0.69|85.73|0.52|
|Ouro-1.4B-Thinking|HumanEval|16|greedy|LCS|a10 · 28724466|160|2344.20|2687.71|2.87|73.00|2.04|
|Ouro-1.4B-Thinking|HumanEval|16|greedy|FG Fixed|a10 · 28724466|160|1883.74|2162.39|3.34|29.85|1.64|
|Ouro-1.4B-Thinking|HumanEval|16|greedy|FG Cost|a10 · 28724466|160|2132.60|2494.20|3.31|48.97|1.86|
|Ouro-1.4B-Thinking|HumanEval|16|greedy|Pure DFlash2|a10 · 28724466|160|1294.24|1571.41|2.70|24.76|1.13|
|Ouro-1.4B-Thinking|HumanEval|16|greedy|LCSH|a10 · 28724466|160|2231.79|2749.41|3.61|44.87|1.95|
|Ouro-1.4B-Thinking|HumanEval|16|sampling|AR|a10 · 70c9272b|160|1118.49|1112.02|1.00|—|1.00|
|Ouro-1.4B-Thinking|HumanEval|16|sampling|LoopSpec|a10 · 70c9272b|160|518.55|571.34|0.64|81.63|0.46|
|Ouro-1.4B-Thinking|HumanEval|16|sampling|LCS|a10 · 70c9272b|160|1020.74|1808.51|2.82|82.16|0.91|
|Ouro-1.4B-Thinking|HumanEval|16|sampling|FG Fixed|a10 · 70c9272b|160|1607.78|1812.17|3.24|28.44|1.44|
|Ouro-1.4B-Thinking|HumanEval|16|sampling|FG Cost|a10 · 70c9272b|160|1822.81|2100.88|3.21|44.02|1.63|
|Ouro-1.4B-Thinking|HumanEval|16|sampling|Pure DFlash2|a10 · 70c9272b|160|1154.16|1330.49|2.47|21.41|1.03|
|Ouro-1.4B-Thinking|HumanEval|16|sampling|LCSH|a10 · 70c9272b|160|1042.96|1638.31|3.42|41.59|0.93|
|Ouro-1.4B-Thinking|MBPP|1|greedy|AR|a10 · 28724466|500|89.16|89.16|1.00|—|1.00|
|Ouro-1.4B-Thinking|MBPP|1|greedy|LoopSpec|a10 · 28724466|500|162.43|162.43|0.66|83.11|1.82|
|Ouro-1.4B-Thinking|MBPP|1|greedy|LCS|a10 · 28724466|500|227.73|227.73|2.74|68.48|2.55|
|Ouro-1.4B-Thinking|MBPP|1|greedy|FG Fixed|a10 · 28724466|500|219.53|219.53|3.11|26.79|2.46|
|Ouro-1.4B-Thinking|MBPP|1|greedy|FG Cost|a10 · 28724466|500|218.89|218.89|3.10|34.93|2.45|
|Ouro-1.4B-Thinking|MBPP|1|greedy|Pure DFlash2|a10 · 28724466|500|162.21|162.21|2.51|21.99|1.82|
|Ouro-1.4B-Thinking|MBPP|1|greedy|LCSH|a10 · 28724466|500|239.31|239.31|3.32|34.33|2.68|
|Ouro-1.4B-Thinking|MBPP|1|sampling|AR|a10 · 70c9272b|500|87.48|87.48|1.00|—|1.00|
|Ouro-1.4B-Thinking|MBPP|1|sampling|LoopSpec|a10 · 70c9272b|500|117.95|117.95|0.59|76.97|1.35|
|Ouro-1.4B-Thinking|MBPP|1|sampling|LCS|a10 · 70c9272b|500|185.77|185.77|2.65|78.25|2.12|
|Ouro-1.4B-Thinking|MBPP|1|sampling|FG Fixed|a10 · 70c9272b|500|204.89|204.89|3.04|25.86|2.34|
|Ouro-1.4B-Thinking|MBPP|1|sampling|FG Cost|a10 · 70c9272b|500|204.76|204.76|3.04|31.73|2.34|
|Ouro-1.4B-Thinking|MBPP|1|sampling|Pure DFlash2|a10 · 70c9272b|500|142.48|142.48|2.26|18.28|1.63|
|Ouro-1.4B-Thinking|MBPP|1|sampling|LCSH|a10 · 70c9272b|500|189.11|189.11|3.21|32.58|2.16|
|Ouro-1.4B-Thinking|BBH|1|greedy|AR|a10 · 28724466|6511|88.62|88.62|1.00|—|1.00|
|Ouro-1.4B-Thinking|BBH|1|greedy|LoopSpec|a10 · 28724466|6511|149.94|149.94|0.60|78.79|1.69|
|Ouro-1.4B-Thinking|BBH|1|greedy|LCS|a10 · 28724466|6511|214.81|214.81|2.60|63.39|2.42|
|Ouro-1.4B-Thinking|BBH|1|greedy|FG Fixed|a10 · 28724466|6511|250.23|250.23|3.57|32.78|2.82|
|Ouro-1.4B-Thinking|BBH|1|greedy|FG Cost|a10 · 28724466|6511|249.44|249.44|3.57|40.96|2.81|
|Ouro-1.4B-Thinking|BBH|1|greedy|Pure DFlash2|a10 · 28724466|6511|171.26|171.26|2.78|26.03|1.93|
|Ouro-1.4B-Thinking|BBH|1|greedy|LCSH|a10 · 28724466|6511|224.47|224.47|3.13|31.43|2.53|
|Ouro-1.4B-Thinking|BBH|1|sampling|AR|a10 · 70c9272b|6511|87.04|87.04|1.00|—|1.00|
|Ouro-1.4B-Thinking|BBH|1|sampling|LoopSpec|a10 · 70c9272b|6511|104.43|104.43|0.50|67.76|1.20|
|Ouro-1.4B-Thinking|BBH|1|sampling|LCS|a10 · 70c9272b|6511|170.87|170.87|2.45|74.34|1.96|
|Ouro-1.4B-Thinking|BBH|1|sampling|FG Fixed|a10 · 70c9272b|6511|231.54|231.54|3.45|31.24|2.66|
|Ouro-1.4B-Thinking|BBH|1|sampling|FG Cost|a10 · 70c9272b|6511|231.63|231.63|3.45|36.98|2.66|
|Ouro-1.4B-Thinking|BBH|1|sampling|Pure DFlash2|a10 · 70c9272b|6511|151.58|151.58|2.52|22.09|1.74|
|Ouro-1.4B-Thinking|BBH|1|sampling|LCSH|a10 · 70c9272b|6511|189.79|189.79|3.23|32.86|2.18|
|Ouro-1.4B-Thinking|MT-Bench|1|greedy|AR|a10 · 28724466|160|88.53|88.53|1.00|—|1.00|
|Ouro-1.4B-Thinking|MT-Bench|1|greedy|LoopSpec|a10 · 28724466|160|142.37|142.37|0.57|75.01|1.61|
|Ouro-1.4B-Thinking|MT-Bench|1|greedy|LCS|a10 · 28724466|160|200.60|200.60|2.45|58.08|2.27|
|Ouro-1.4B-Thinking|MT-Bench|1|greedy|FG Fixed|a10 · 28724466|160|205.36|205.36|2.92|24.48|2.32|
|Ouro-1.4B-Thinking|MT-Bench|1|greedy|FG Cost|a10 · 28724466|160|205.33|205.33|2.92|35.78|2.32|
|Ouro-1.4B-Thinking|MT-Bench|1|greedy|Pure DFlash2|a10 · 28724466|160|148.00|148.00|2.46|21.27|1.67|
|Ouro-1.4B-Thinking|MT-Bench|1|greedy|LCSH|a10 · 28724466|160|196.34|196.34|2.77|26.25|2.22|
|Ouro-1.4B-Thinking|MT-Bench|1|sampling|AR|a10 · 70c9272b|160|86.90|86.90|1.00|—|1.00|
|Ouro-1.4B-Thinking|MT-Bench|1|sampling|LoopSpec|a10 · 70c9272b|160|97.68|97.68|0.46|61.60|1.12|
|Ouro-1.4B-Thinking|MT-Bench|1|sampling|LCS|a10 · 70c9272b|160|154.41|154.41|2.23|68.08|1.78|
|Ouro-1.4B-Thinking|MT-Bench|1|sampling|FG Fixed|a10 · 70c9272b|160|193.36|193.36|2.88|23.87|2.22|
|Ouro-1.4B-Thinking|MT-Bench|1|sampling|FG Cost|a10 · 70c9272b|160|191.53|191.53|2.84|30.91|2.20|
|Ouro-1.4B-Thinking|MT-Bench|1|sampling|Pure DFlash2|a10 · 70c9272b|160|132.76|132.76|2.27|18.48|1.53|
|Ouro-1.4B-Thinking|MT-Bench|1|sampling|LCSH|a10 · 70c9272b|160|168.17|168.17|2.89|27.93|1.94|
|Huginn-3.5B|GSM8K|1|greedy|AR|a10 · 148b5edb|1319|13.38|13.38|1.00|—|1.00|
|Huginn-3.5B|GSM8K|1|greedy|LoopSpec|a10 · 148b5edb|1319|29.56|29.56|0.10|78.27|2.21|
|Huginn-3.5B|GSM8K|1|greedy|LCS|a10 · 148b5edb|1319|42.10|42.10|4.03|51.35|3.15|
|Huginn-3.5B|GSM8K|1|greedy|FG Fixed|a10 · 148b5edb|1319|37.64|37.64|3.08|17.66|2.81|
|Huginn-3.5B|GSM8K|1|greedy|FG Cost|a10 · 148b5edb|1319|38.03|38.03|3.08|29.19|2.84|
|Huginn-3.5B|GSM8K|1|sampling|AR|a10 · e6c98e24|1319|13.35|13.35|1.00|—|1.00|
|Huginn-3.5B|GSM8K|1|sampling|LoopSpec|a10 · e6c98e24|1319|26.65|26.65|0.09|76.35|2.00|
|Huginn-3.5B|GSM8K|1|sampling|LCS|a10 · e6c98e24|1319|37.85|37.85|3.77|65.58|2.84|
|Huginn-3.5B|GSM8K|1|sampling|FG Fixed|a10 · e6c98e24|1319|35.65|35.65|2.95|16.54|2.67|
|Huginn-3.5B|GSM8K|1|sampling|FG Cost|a10 · e6c98e24|1319|35.81|35.81|2.94|23.29|2.68|
|Huginn-3.5B|MATH-500|1|greedy|AR|a10 · 148b5edb|500|13.37|13.37|1.00|—|1.00|
|Huginn-3.5B|MATH-500|1|greedy|LoopSpec|a10 · 148b5edb|500|32.14|32.14|0.11|81.37|2.40|
|Huginn-3.5B|MATH-500|1|greedy|LCS|a10 · 148b5edb|500|45.03|45.03|4.32|55.54|3.37|
|Huginn-3.5B|MATH-500|1|greedy|FG Fixed|a10 · 148b5edb|500|39.26|39.26|3.22|18.93|2.94|
|Huginn-3.5B|MATH-500|1|greedy|FG Cost|a10 · 148b5edb|500|39.92|39.92|3.23|33.12|2.99|
|Huginn-3.5B|MATH-500|1|sampling|AR|a10 · e6c98e24|500|13.34|13.34|1.00|—|1.00|
|Huginn-3.5B|MATH-500|1|sampling|LoopSpec|a10 · e6c98e24|500|28.82|28.82|0.10|79.43|2.16|
|Huginn-3.5B|MATH-500|1|sampling|LCS|a10 · e6c98e24|500|40.27|40.27|4.01|68.99|3.02|
|Huginn-3.5B|MATH-500|1|sampling|FG Fixed|a10 · e6c98e24|500|36.78|36.78|3.05|17.41|2.76|
|Huginn-3.5B|MATH-500|1|sampling|FG Cost|a10 · e6c98e24|500|37.52|37.52|3.07|26.86|2.81|
|Huginn-3.5B|MATH-500|2|greedy|AR|a10 · cb6f61c7|500|25.28|26.76|1.00|—|1.00|
|Huginn-3.5B|MATH-500|2|greedy|LoopSpec|a10 · cb6f61c7|500|44.80|47.94|0.11|81.43|1.77|
|Huginn-3.5B|MATH-500|2|greedy|LCS|a10 · cb6f61c7|500|75.48|84.34|4.32|55.57|2.99|
|Huginn-3.5B|MATH-500|2|greedy|FG Fixed|a10 · cb6f61c7|500|64.42|73.14|3.24|19.14|2.55|
|Huginn-3.5B|MATH-500|2|greedy|FG Cost|a10 · cb6f61c7|500|66.49|76.64|3.21|36.21|2.63|
|Huginn-3.5B|MATH-500|2|sampling|AR|a10 · 575dd5f1|500|24.61|26.77|1.00|—|1.00|
|Huginn-3.5B|MATH-500|2|sampling|LoopSpec|a10 · 575dd5f1|500|39.28|42.27|0.10|79.59|1.60|
|Huginn-3.5B|MATH-500|2|sampling|LCS|a10 · 575dd5f1|500|64.18|72.73|3.98|68.67|2.61|
|Huginn-3.5B|MATH-500|2|sampling|FG Fixed|a10 · 575dd5f1|500|59.49|67.83|3.03|17.28|2.42|
|Huginn-3.5B|MATH-500|2|sampling|FG Cost|a10 · 575dd5f1|500|61.02|71.95|3.04|29.27|2.48|
|Huginn-3.5B|MATH-500|4|greedy|AR|a10 · 148b5edb|500|49.47|52.89|1.00|—|1.00|
|Huginn-3.5B|MATH-500|4|greedy|LoopSpec|a10 · 148b5edb|500|73.97|84.72|0.11|81.34|1.50|
|Huginn-3.5B|MATH-500|4|greedy|LCS|a10 · 148b5edb|500|128.31|153.32|4.30|55.26|2.59|
|Huginn-3.5B|MATH-500|4|greedy|FG Fixed|a10 · 148b5edb|500|105.79|129.50|3.24|19.08|2.14|
|Huginn-3.5B|MATH-500|4|greedy|FG Cost|a10 · 148b5edb|500|115.13|140.42|3.22|38.35|2.33|
|Huginn-3.5B|MATH-500|4|sampling|AR|a10 · e6c98e24|500|48.30|52.65|1.00|—|1.00|
|Huginn-3.5B|MATH-500|4|sampling|LoopSpec|a10 · e6c98e24|500|63.74|74.16|0.10|79.48|1.32|
|Huginn-3.5B|MATH-500|4|sampling|LCS|a10 · e6c98e24|500|106.36|132.42|4.02|69.05|2.20|
|Huginn-3.5B|MATH-500|4|sampling|FG Fixed|a10 · e6c98e24|500|98.15|119.81|3.06|17.56|2.03|
|Huginn-3.5B|MATH-500|4|sampling|FG Cost|a10 · e6c98e24|500|105.06|129.79|3.04|30.86|2.18|
|Huginn-3.5B|MATH-500|8|greedy|AR|a10 · 148b5edb|496|95.65|102.50|1.00|—|1.00|
|Huginn-3.5B|MATH-500|8|greedy|LoopSpec|a10 · 148b5edb|496|120.30|140.10|0.11|81.36|1.26|
|Huginn-3.5B|MATH-500|8|greedy|LCS|a10 · 148b5edb|496|213.51|258.73|4.32|55.68|2.23|
|Huginn-3.5B|MATH-500|8|greedy|FG Fixed|a10 · 148b5edb|496|177.33|223.75|3.25|19.21|1.85|
|Huginn-3.5B|MATH-500|8|greedy|FG Cost|a10 · 148b5edb|496|197.13|247.27|3.22|39.88|2.06|
|Huginn-3.5B|MATH-500|8|sampling|AR|a10 · 575dd5f1|496|93.77|101.82|1.00|—|1.00|
|Huginn-3.5B|MATH-500|8|sampling|LoopSpec|a10 · 575dd5f1|496|104.83|120.86|0.10|79.17|1.12|
|Huginn-3.5B|MATH-500|8|sampling|LCS|a10 · 575dd5f1|496|177.35|218.86|4.03|69.26|1.89|
|Huginn-3.5B|MATH-500|8|sampling|FG Fixed|a10 · 575dd5f1|496|161.57|200.89|3.02|17.22|1.72|
|Huginn-3.5B|MATH-500|8|sampling|FG Cost|a10 · 575dd5f1|496|179.79|224.92|3.02|30.34|1.92|
|Huginn-3.5B|MATH-500|16|greedy|AR|a10 · 148b5edb|496|179.21|193.20|1.00|—|1.00|
|Huginn-3.5B|MATH-500|16|greedy|LoopSpec|a10 · 148b5edb|496|166.89|190.50|0.11|81.40|0.93|
|Huginn-3.5B|MATH-500|16|greedy|LCS|a10 · 148b5edb|496|312.45|361.59|4.31|55.53|1.74|
|Huginn-3.5B|MATH-500|16|greedy|FG Fixed|a10 · 148b5edb|496|236.83|281.36|3.22|18.98|1.32|
|Huginn-3.5B|MATH-500|16|greedy|FG Cost|a10 · 148b5edb|496|315.96|386.72|3.21|38.40|1.76|
|Huginn-3.5B|MATH-500|16|sampling|AR|a10 · e6c98e24|496|177.39|192.09|1.00|—|1.00|
|Huginn-3.5B|MATH-500|16|sampling|LoopSpec|a10 · e6c98e24|496|152.13|180.12|0.10|79.43|0.86|
|Huginn-3.5B|MATH-500|16|sampling|LCS|a10 · e6c98e24|496|256.47|300.25|3.99|68.56|1.45|
|Huginn-3.5B|MATH-500|16|sampling|FG Fixed|a10 · e6c98e24|496|217.32|256.08|3.03|17.30|1.23|
|Huginn-3.5B|MATH-500|16|sampling|FG Cost|a10 · e6c98e24|496|283.91|348.49|3.06|30.84|1.60|
|Huginn-3.5B|AIME25|1|greedy|AR|a10 · 148b5edb|30|13.15|13.15|1.00|—|1.00|
|Huginn-3.5B|AIME25|1|greedy|LoopSpec|a10 · 148b5edb|30|33.12|33.12|0.11|82.99|2.52|
|Huginn-3.5B|AIME25|1|greedy|LCS|a10 · 148b5edb|30|44.70|44.70|4.33|55.81|3.40|
|Huginn-3.5B|AIME25|1|greedy|FG Fixed|a10 · 148b5edb|30|34.82|34.82|2.87|15.87|2.65|
|Huginn-3.5B|AIME25|1|greedy|FG Cost|a10 · 148b5edb|30|35.46|35.46|2.87|32.04|2.70|
|Huginn-3.5B|AIME25|1|sampling|AR|a10 · 7d4b6573|30|13.03|13.03|1.00|—|1.00|
|Huginn-3.5B|AIME25|1|sampling|LoopSpec|a10 · 7d4b6573|30|28.81|28.81|0.10|80.42|2.21|
|Huginn-3.5B|AIME25|1|sampling|LCS|a10 · 7d4b6573|30|39.77|39.77|4.03|69.19|3.05|
|Huginn-3.5B|AIME25|1|sampling|FG Fixed|a10 · 7d4b6573|30|33.40|33.40|2.80|15.28|2.56|
|Huginn-3.5B|AIME25|1|sampling|FG Cost|a10 · 7d4b6573|30|33.83|33.83|2.80|25.73|2.60|
|Huginn-3.5B|HumanEval|1|greedy|AR|a10 · cb6f61c7|164|13.25|13.25|1.00|—|1.00|
|Huginn-3.5B|HumanEval|1|greedy|LoopSpec|a10 · cb6f61c7|164|39.09|39.09|0.13|88.20|2.95|
|Huginn-3.5B|HumanEval|1|greedy|LCS|a10 · cb6f61c7|164|50.36|50.36|4.86|65.69|3.80|
|Huginn-3.5B|HumanEval|1|greedy|FG Fixed|a10 · cb6f61c7|164|45.13|45.13|3.73|23.11|3.41|
|Huginn-3.5B|HumanEval|1|greedy|FG Cost|a10 · cb6f61c7|164|45.55|45.55|3.72|37.36|3.44|
|Huginn-3.5B|HumanEval|1|sampling|AR|a10 · 575dd5f1|164|13.28|13.28|1.00|—|1.00|
|Huginn-3.5B|HumanEval|1|sampling|LoopSpec|a10 · 575dd5f1|164|31.31|31.31|0.11|83.15|2.36|
|Huginn-3.5B|HumanEval|1|sampling|LCS|a10 · 575dd5f1|164|42.03|42.03|4.20|72.33|3.16|
|Huginn-3.5B|HumanEval|1|sampling|FG Fixed|a10 · 575dd5f1|164|37.11|37.11|3.08|17.55|2.79|
|Huginn-3.5B|HumanEval|1|sampling|FG Cost|a10 · 575dd5f1|164|39.09|39.09|3.21|27.24|2.94|
|Huginn-3.5B|HumanEval|2|greedy|AR|a10 · 148b5edb|164|21.54|26.83|1.00|—|1.00|
|Huginn-3.5B|HumanEval|2|greedy|LoopSpec|a10 · 148b5edb|164|52.83|58.45|0.13|88.22|2.45|
|Huginn-3.5B|HumanEval|2|greedy|LCS|a10 · 148b5edb|164|80.53|92.70|4.86|65.73|3.74|
|Huginn-3.5B|HumanEval|2|greedy|FG Fixed|a10 · 148b5edb|164|70.40|84.42|3.75|23.26|3.27|
|Huginn-3.5B|HumanEval|2|greedy|FG Cost|a10 · 148b5edb|164|71.94|87.99|3.72|40.98|3.34|
|Huginn-3.5B|HumanEval|2|sampling|AR|a10 · 575dd5f1|164|21.89|26.65|1.00|—|1.00|
|Huginn-3.5B|HumanEval|2|sampling|LoopSpec|a10 · 575dd5f1|164|42.50|47.27|0.12|84.34|1.94|
|Huginn-3.5B|HumanEval|2|sampling|LCS|a10 · 575dd5f1|164|62.84|75.54|4.30|73.58|2.87|
|Huginn-3.5B|HumanEval|2|sampling|FG Fixed|a10 · 575dd5f1|164|56.50|69.47|3.09|17.64|2.58|
|Huginn-3.5B|HumanEval|2|sampling|FG Cost|a10 · 575dd5f1|164|59.09|75.55|3.19|29.96|2.70|
|Huginn-3.5B|HumanEval|4|greedy|AR|a10 · 148b5edb|164|39.28|52.52|1.00|—|1.00|
|Huginn-3.5B|HumanEval|4|greedy|LoopSpec|a10 · 148b5edb|164|83.11|101.97|0.13|88.09|2.12|
|Huginn-3.5B|HumanEval|4|greedy|LCS|a10 · 148b5edb|164|131.46|166.25|4.89|66.08|3.35|
|Huginn-3.5B|HumanEval|4|greedy|FG Fixed|a10 · 148b5edb|164|109.47|152.95|3.77|23.42|2.79|
|Huginn-3.5B|HumanEval|4|greedy|FG Cost|a10 · 148b5edb|164|117.99|165.91|3.76|42.96|3.00|
|Huginn-3.5B|HumanEval|4|sampling|AR|a10 · 575dd5f1|164|37.96|52.09|1.00|—|1.00|
|Huginn-3.5B|HumanEval|4|sampling|LoopSpec|a10 · 575dd5f1|164|63.52|78.98|0.11|83.92|1.67|
|Huginn-3.5B|HumanEval|4|sampling|LCS|a10 · 575dd5f1|164|100.20|132.74|4.18|72.26|2.64|
|Huginn-3.5B|HumanEval|4|sampling|FG Fixed|a10 · 575dd5f1|164|87.76|133.20|3.24|18.96|2.31|
|Huginn-3.5B|HumanEval|4|sampling|FG Cost|a10 · 575dd5f1|164|94.91|142.67|3.26|31.89|2.50|
|Huginn-3.5B|HumanEval|8|greedy|AR|a10 · 148b5edb|160|73.74|101.25|1.00|—|1.00|
|Huginn-3.5B|HumanEval|8|greedy|LoopSpec|a10 · 148b5edb|160|127.26|160.53|0.13|87.99|1.73|
|Huginn-3.5B|HumanEval|8|greedy|LCS|a10 · 148b5edb|160|204.86|266.39|4.82|65.07|2.78|
|Huginn-3.5B|HumanEval|8|greedy|FG Fixed|a10 · 148b5edb|160|175.75|262.89|3.75|23.23|2.38|
|Huginn-3.5B|HumanEval|8|greedy|FG Cost|a10 · 148b5edb|160|188.89|285.27|3.70|44.20|2.56|
|Huginn-3.5B|HumanEval|8|sampling|AR|a10 · 575dd5f1|160|71.77|100.19|1.00|—|1.00|
|Huginn-3.5B|HumanEval|8|sampling|LoopSpec|a10 · 575dd5f1|160|102.24|132.05|0.11|84.13|1.42|
|Huginn-3.5B|HumanEval|8|sampling|LCS|a10 · 575dd5f1|160|157.61|223.70|4.16|72.07|2.20|
|Huginn-3.5B|HumanEval|8|sampling|FG Fixed|a10 · 575dd5f1|160|129.13|203.67|3.06|17.37|1.80|
|Huginn-3.5B|HumanEval|8|sampling|FG Cost|a10 · 575dd5f1|160|142.98|234.91|3.05|30.51|1.99|
|Huginn-3.5B|HumanEval|16|greedy|AR|a13 · 9fea3133|160|137.77|188.56|1.00|—|1.00|
|Huginn-3.5B|HumanEval|16|greedy|LoopSpec|a13 · 9fea3133|160|169.56|215.58|0.13|88.06|1.23|
|Huginn-3.5B|HumanEval|16|greedy|LCS|a13 · 9fea3133|160|305.70|374.23|4.84|65.54|2.22|
|Huginn-3.5B|HumanEval|16|greedy|FG Fixed|a13 · 9fea3133|160|238.63|343.23|3.77|23.46|1.73|
|Huginn-3.5B|HumanEval|16|greedy|FG Cost|a13 · 9fea3133|160|308.19|471.33|3.75|43.07|2.24|
|Huginn-3.5B|HumanEval|16|sampling|AR|a13 · 5c246b45|160|133.99|186.12|1.00|—|1.00|
|Huginn-3.5B|HumanEval|16|sampling|LoopSpec|a13 · 5c246b45|160|127.78|156.44|0.11|82.80|0.95|
|Huginn-3.5B|HumanEval|16|sampling|LCS|a13 · 5c246b45|160|208.25|323.53|4.30|73.40|1.55|
|Huginn-3.5B|HumanEval|16|sampling|FG Fixed|a13 · 5c246b45|160|184.48|263.95|3.15|18.15|1.38|
|Huginn-3.5B|HumanEval|16|sampling|FG Cost|a13 · 5c246b45|160|235.83|368.61|3.07|30.91|1.76|
|Huginn-3.5B|MBPP|1|greedy|AR|a10 · cb6f61c7|500|13.32|13.32|1.00|—|1.00|
|Huginn-3.5B|MBPP|1|greedy|LoopSpec|a10 · cb6f61c7|500|33.94|33.94|0.11|83.56|2.55|
|Huginn-3.5B|MBPP|1|greedy|LCS|a10 · cb6f61c7|500|43.75|43.75|4.21|56.36|3.29|
|Huginn-3.5B|MBPP|1|greedy|FG Fixed|a10 · cb6f61c7|500|33.33|33.33|2.74|14.70|2.50|
|Huginn-3.5B|MBPP|1|greedy|FG Cost|a10 · cb6f61c7|500|33.94|33.94|2.75|26.78|2.55|
|Huginn-3.5B|MBPP|1|sampling|AR|a10 · 575dd5f1|500|13.34|13.34|1.00|—|1.00|
|Huginn-3.5B|MBPP|1|sampling|LoopSpec|a10 · 575dd5f1|500|30.15|30.15|0.10|81.19|2.26|
|Huginn-3.5B|MBPP|1|sampling|LCS|a10 · 575dd5f1|500|39.74|39.74|3.96|69.13|2.98|
|Huginn-3.5B|MBPP|1|sampling|FG Fixed|a10 · 575dd5f1|500|30.72|30.72|2.54|13.01|2.30|
|Huginn-3.5B|MBPP|1|sampling|FG Cost|a10 · 575dd5f1|500|31.27|31.27|2.55|20.30|2.34|
|Huginn-3.5B|BBH|1|greedy|AR|a10 · cb6f61c7|6511|13.27|13.27|1.00|—|1.00|
|Huginn-3.5B|BBH|1|greedy|LoopSpec|a10 · cb6f61c7|6511|28.13|28.13|0.09|77.40|2.12|
|Huginn-3.5B|BBH|1|greedy|LCS|a10 · cb6f61c7|6511|38.43|38.43|3.71|48.21|2.90|
|Huginn-3.5B|BBH|1|greedy|FG Fixed|a10 · cb6f61c7|6511|34.38|34.38|2.84|15.67|2.59|
|Huginn-3.5B|BBH|1|greedy|FG Cost|a10 · cb6f61c7|6511|34.84|34.84|2.83|29.24|2.63|
|Huginn-3.5B|BBH|1|sampling|AR|a10 · 575dd5f1|6511|13.29|13.29|1.00|—|1.00|
|Huginn-3.5B|BBH|1|sampling|LoopSpec|a10 · 575dd5f1|6511|24.66|24.66|0.09|73.77|1.86|
|Huginn-3.5B|BBH|1|sampling|LCS|a10 · 575dd5f1|6511|33.40|33.40|3.33|62.79|2.51|
|Huginn-3.5B|BBH|1|sampling|FG Fixed|a10 · 575dd5f1|6511|30.41|30.41|2.52|12.96|2.29|
|Huginn-3.5B|BBH|1|sampling|FG Cost|a10 · 575dd5f1|6511|30.66|30.66|2.51|20.48|2.31|
|Huginn-3.5B|MT-Bench|1|greedy|AR|a10 · cb6f61c7|160|13.25|13.25|1.00|—|1.00|
|Huginn-3.5B|MT-Bench|1|greedy|LoopSpec|a10 · cb6f61c7|160|28.71|28.71|0.10|77.74|2.17|
|Huginn-3.5B|MT-Bench|1|greedy|LCS|a10 · cb6f61c7|160|39.40|39.40|3.80|47.24|2.97|
|Huginn-3.5B|MT-Bench|1|greedy|FG Fixed|a10 · cb6f61c7|160|28.00|28.00|2.31|11.14|2.11|
|Huginn-3.5B|MT-Bench|1|greedy|FG Cost|a10 · cb6f61c7|160|28.62|28.62|2.32|26.47|2.16|
|Huginn-3.5B|MT-Bench|1|sampling|AR|a10 · e6c98e24|160|13.31|13.31|1.00|—|1.00|
|Huginn-3.5B|MT-Bench|1|sampling|LoopSpec|a10 · e6c98e24|160|25.56|25.56|0.09|74.99|1.92|
|Huginn-3.5B|MT-Bench|1|sampling|LCS|a10 · e6c98e24|160|32.99|32.99|3.29|58.39|2.48|
|Huginn-3.5B|MT-Bench|1|sampling|FG Fixed|a10 · e6c98e24|160|25.99|25.99|2.16|9.79|1.95|
|Huginn-3.5B|MT-Bench|1|sampling|FG Cost|a10 · e6c98e24|160|26.35|26.35|2.15|19.17|1.98|
|Raven-Llama-3.2|GSM8K|1|greedy|AR|a10 · 7d4b6573|1319|36.93|36.93|1.00|—|1.00|
|Raven-Llama-3.2|GSM8K|1|greedy|LoopSpec|a10 · 7d4b6573|1319|122.49|122.49|0.20|96.97|3.32|
|Raven-Llama-3.2|GSM8K|1|greedy|LCS|a10 · 7d4b6573|1319|165.72|165.72|6.75|92.05|4.49|
|Raven-Llama-3.2|GSM8K|1|greedy|FG Fixed|a10 · 7d4b6573|1319|109.40|109.40|3.65|22.67|2.96|
|Raven-Llama-3.2|GSM8K|1|greedy|FG Cost|a10 · 7d4b6573|1319|112.09|112.09|3.65|34.68|3.04|
|Raven-Llama-3.2|GSM8K|1|sampling|AR|a10 · 82009e07|1319|36.60|36.60|1.00|—|1.00|
|Raven-Llama-3.2|GSM8K|1|sampling|LoopSpec|a10 · 82009e07|1319|104.36|104.36|0.20|96.91|2.85|
|Raven-Llama-3.2|GSM8K|1|sampling|LCS|a10 · 82009e07|1319|142.67|142.67|6.58|94.97|3.90|
|Raven-Llama-3.2|GSM8K|1|sampling|FG Fixed|a10 · 82009e07|1319|95.40|95.40|3.33|19.90|2.61|
|Raven-Llama-3.2|GSM8K|1|sampling|FG Cost|a10 · 82009e07|1319|98.61|98.61|3.36|28.17|2.69|
|Raven-Llama-3.2|MATH-500|1|greedy|AR|a10 · 7d4b6573|500|36.88|36.88|1.00|—|1.00|
|Raven-Llama-3.2|MATH-500|1|greedy|LoopSpec|a10 · 7d4b6573|500|127.76|127.76|0.21|97.81|3.46|
|Raven-Llama-3.2|MATH-500|1|greedy|LCS|a10 · 7d4b6573|500|169.17|169.17|6.89|93.59|4.59|
|Raven-Llama-3.2|MATH-500|1|greedy|FG Fixed|a10 · 7d4b6573|500|114.95|114.95|3.84|24.33|3.12|
|Raven-Llama-3.2|MATH-500|1|greedy|FG Cost|a10 · 7d4b6573|500|117.73|117.73|3.81|40.62|3.19|
|Raven-Llama-3.2|MATH-500|1|sampling|AR|a10 · 82009e07|500|36.53|36.53|1.00|—|1.00|
|Raven-Llama-3.2|MATH-500|1|sampling|LoopSpec|a10 · 82009e07|500|105.10|105.10|0.20|97.36|2.88|
|Raven-Llama-3.2|MATH-500|1|sampling|LCS|a10 · 82009e07|500|144.64|144.64|6.67|95.40|3.96|
|Raven-Llama-3.2|MATH-500|1|sampling|FG Fixed|a10 · 82009e07|500|98.35|98.35|3.43|20.84|2.69|
|Raven-Llama-3.2|MATH-500|1|sampling|FG Cost|a10 · 82009e07|500|101.89|101.89|3.45|32.60|2.79|
|Raven-Llama-3.2|MATH-500|2|greedy|AR|a10 · 7d4b6573|500|65.26|74.02|1.00|—|1.00|
|Raven-Llama-3.2|MATH-500|2|greedy|LoopSpec|a10 · 7d4b6573|500|159.88|169.11|0.21|97.77|2.45|
|Raven-Llama-3.2|MATH-500|2|greedy|LCS|a10 · 7d4b6573|500|286.85|332.80|6.87|93.28|4.40|
|Raven-Llama-3.2|MATH-500|2|greedy|FG Fixed|a10 · 7d4b6573|500|191.40|236.58|3.84|24.29|2.93|
|Raven-Llama-3.2|MATH-500|2|greedy|FG Cost|a10 · 7d4b6573|500|193.00|236.38|3.83|31.72|2.96|
|Raven-Llama-3.2|MATH-500|2|sampling|AR|a10 · 82009e07|500|66.78|72.53|1.00|—|1.00|
|Raven-Llama-3.2|MATH-500|2|sampling|LoopSpec|a10 · 82009e07|500|127.75|132.97|0.20|97.43|1.91|
|Raven-Llama-3.2|MATH-500|2|sampling|LCS|a10 · 82009e07|500|218.37|236.57|6.71|95.76|3.27|
|Raven-Llama-3.2|MATH-500|2|sampling|FG Fixed|a10 · 82009e07|500|162.62|198.55|3.43|20.83|2.44|
|Raven-Llama-3.2|MATH-500|2|sampling|FG Cost|a10 · 82009e07|500|168.40|202.36|3.47|28.66|2.52|
|Raven-Llama-3.2|MATH-500|4|greedy|AR|a10 · 7d4b6573|500|127.83|145.28|1.00|—|1.00|
|Raven-Llama-3.2|MATH-500|4|greedy|LoopSpec|a10 · 7d4b6573|500|251.22|277.26|0.21|97.78|1.97|
|Raven-Llama-3.2|MATH-500|4|greedy|LCS|a10 · 7d4b6573|500|543.02|649.51|6.89|93.50|4.25|
|Raven-Llama-3.2|MATH-500|4|greedy|FG Fixed|a10 · 7d4b6573|500|334.61|442.01|3.82|24.15|2.62|
|Raven-Llama-3.2|MATH-500|4|greedy|FG Cost|a10 · 7d4b6573|500|344.62|449.62|3.83|34.10|2.70|
|Raven-Llama-3.2|MATH-500|4|sampling|AR|a10 · 82009e07|500|125.79|142.33|1.00|—|1.00|
|Raven-Llama-3.2|MATH-500|4|sampling|LoopSpec|a10 · 82009e07|500|197.15|215.69|0.20|97.32|1.57|
|Raven-Llama-3.2|MATH-500|4|sampling|LCS|a10 · 82009e07|500|357.44|438.90|6.66|95.25|2.84|
|Raven-Llama-3.2|MATH-500|4|sampling|FG Fixed|a10 · 82009e07|500|268.30|357.66|3.43|20.81|2.13|
|Raven-Llama-3.2|MATH-500|4|sampling|FG Cost|a10 · 82009e07|500|277.94|368.39|3.38|28.91|2.21|
|Raven-Llama-3.2|MATH-500|8|greedy|AR|a10 · 7d4b6573|496|241.81|274.74|1.00|—|1.00|
|Raven-Llama-3.2|MATH-500|8|greedy|LoopSpec|a10 · 7d4b6573|496|383.59|425.85|0.21|97.86|1.59|
|Raven-Llama-3.2|MATH-500|8|greedy|LCS|a10 · 7d4b6573|496|913.56|1099.31|6.87|93.38|3.78|
|Raven-Llama-3.2|MATH-500|8|greedy|FG Fixed|a10 · 7d4b6573|496|551.82|755.84|3.83|24.27|2.28|
|Raven-Llama-3.2|MATH-500|8|greedy|FG Cost|a10 · 7d4b6573|496|601.91|825.90|3.81|41.85|2.49|
|Raven-Llama-3.2|MATH-500|8|sampling|AR|a10 · 82009e07|496|244.03|268.04|1.00|—|1.00|
|Raven-Llama-3.2|MATH-500|8|sampling|LoopSpec|a10 · 82009e07|496|316.95|343.84|0.20|97.33|1.30|
|Raven-Llama-3.2|MATH-500|8|sampling|LCS|a10 · 82009e07|496|569.31|727.69|6.64|95.26|2.33|
|Raven-Llama-3.2|MATH-500|8|sampling|FG Fixed|a10 · 82009e07|496|433.87|587.67|3.43|20.85|1.78|
|Raven-Llama-3.2|MATH-500|8|sampling|FG Cost|a10 · 82009e07|496|472.26|670.41|3.43|34.98|1.94|
|Raven-Llama-3.2|MATH-500|16|greedy|AR|a10 · 7d4b6573|496|463.93|523.60|1.00|—|1.00|
|Raven-Llama-3.2|MATH-500|16|greedy|LoopSpec|a10 · 7d4b6573|496|472.15|504.47|0.21|97.83|1.02|
|Raven-Llama-3.2|MATH-500|16|greedy|LCS|a10 · 7d4b6573|496|1304.84|1550.79|6.89|93.69|2.81|
|Raven-Llama-3.2|MATH-500|16|greedy|FG Fixed|a10 · 7d4b6573|496|742.21|973.38|3.81|24.11|1.60|
|Raven-Llama-3.2|MATH-500|16|greedy|FG Cost|a10 · 7d4b6573|496|980.77|1333.96|3.80|47.25|2.11|
|Raven-Llama-3.2|AIME25|1|greedy|AR|a10 · 7d4b6573|30|36.76|36.76|1.00|—|1.00|
|Raven-Llama-3.2|AIME25|1|greedy|LoopSpec|a10 · 7d4b6573|30|120.88|120.88|0.20|96.74|3.29|
|Raven-Llama-3.2|AIME25|1|greedy|LCS|a10 · 7d4b6573|30|161.72|161.72|6.59|89.87|4.40|
|Raven-Llama-3.2|AIME25|1|greedy|FG Fixed|a10 · 7d4b6573|30|97.62|97.62|3.26|19.29|2.66|
|Raven-Llama-3.2|AIME25|1|greedy|FG Cost|a10 · 7d4b6573|30|100.73|100.73|3.23|37.92|2.74|
|Raven-Llama-3.2|AIME25|1|sampling|AR|a10 · 7d4b6573|30|36.29|36.29|1.00|—|1.00|
|Raven-Llama-3.2|AIME25|1|sampling|LoopSpec|a10 · 7d4b6573|30|99.48|99.48|0.19|96.22|2.74|
|Raven-Llama-3.2|AIME25|1|sampling|LCS|a10 · 7d4b6573|30|140.88|140.88|6.51|94.48|3.88|
|Raven-Llama-3.2|AIME25|1|sampling|FG Fixed|a10 · 7d4b6573|30|94.42|94.42|3.30|19.67|2.60|
|Raven-Llama-3.2|AIME25|1|sampling|FG Cost|a10 · 7d4b6573|30|89.58|89.58|3.02|29.99|2.47|
|Raven-Llama-3.2|HumanEval|1|greedy|AR|a10 · 7d4b6573|164|36.75|36.75|1.00|—|1.00|
|Raven-Llama-3.2|HumanEval|1|greedy|LoopSpec|a10 · 7d4b6573|164|125.45|125.45|0.20|97.58|3.41|
|Raven-Llama-3.2|HumanEval|1|greedy|LCS|a10 · 7d4b6573|164|167.76|167.76|6.84|92.90|4.57|
|Raven-Llama-3.2|HumanEval|1|greedy|FG Fixed|a10 · 7d4b6573|164|114.16|114.16|3.81|24.24|3.11|
|Raven-Llama-3.2|HumanEval|1|greedy|FG Cost|a10 · 7d4b6573|164|117.10|117.10|3.79|40.62|3.19|
|Raven-Llama-3.2|HumanEval|1|sampling|AR|a10 · 82009e07|164|36.42|36.42|1.00|—|1.00|
|Raven-Llama-3.2|HumanEval|1|sampling|LoopSpec|a10 · 82009e07|164|100.05|100.05|0.19|96.33|2.75|
|Raven-Llama-3.2|HumanEval|1|sampling|LCS|a10 · 82009e07|164|138.88|138.88|6.41|93.94|3.81|
|Raven-Llama-3.2|HumanEval|1|sampling|FG Fixed|a10 · 82009e07|164|88.68|88.68|3.10|17.94|2.44|
|Raven-Llama-3.2|HumanEval|1|sampling|FG Cost|a10 · 82009e07|164|90.54|90.54|3.06|28.25|2.49|
|Raven-Llama-3.2|HumanEval|2|greedy|AR|a10 · 7d4b6573|164|73.81|73.58|1.00|—|1.00|
|Raven-Llama-3.2|HumanEval|2|greedy|LoopSpec|a10 · 7d4b6573|164|163.38|165.05|0.20|97.55|2.21|
|Raven-Llama-3.2|HumanEval|2|greedy|LCS|a10 · 7d4b6573|164|317.48|330.02|6.83|92.44|4.30|
|Raven-Llama-3.2|HumanEval|2|greedy|FG Fixed|a10 · 7d4b6573|164|201.98|236.64|3.79|24.02|2.74|
|Raven-Llama-3.2|HumanEval|2|greedy|FG Cost|a10 · 7d4b6573|164|203.89|236.67|3.79|32.31|2.76|
|Raven-Llama-3.2|HumanEval|2|sampling|AR|a10 · 82009e07|164|71.83|72.11|1.00|—|1.00|
|Raven-Llama-3.2|HumanEval|2|sampling|LoopSpec|a10 · 82009e07|164|125.10|126.90|0.19|96.55|1.74|
|Raven-Llama-3.2|HumanEval|2|sampling|LCS|a10 · 82009e07|164|199.04|223.78|6.34|93.00|2.77|
|Raven-Llama-3.2|HumanEval|2|sampling|FG Fixed|a10 · 82009e07|164|153.13|176.97|3.02|17.22|2.13|
|Raven-Llama-3.2|HumanEval|2|sampling|FG Cost|a10 · 82009e07|164|152.30|177.15|2.98|23.50|2.12|
|Raven-Llama-3.2|HumanEval|4|greedy|AR|a10 · 7d4b6573|164|145.08|144.37|1.00|—|1.00|
|Raven-Llama-3.2|HumanEval|4|greedy|LoopSpec|a10 · 7d4b6573|164|263.27|272.88|0.20|97.46|1.81|
|Raven-Llama-3.2|HumanEval|4|greedy|LCS|a10 · 7d4b6573|164|596.32|636.04|6.81|92.01|4.11|
|Raven-Llama-3.2|HumanEval|4|greedy|FG Fixed|a10 · 7d4b6573|164|352.79|450.59|3.83|24.35|2.43|
|Raven-Llama-3.2|HumanEval|4|greedy|FG Cost|a10 · 7d4b6573|164|363.45|458.03|3.80|35.22|2.51|
|Raven-Llama-3.2|HumanEval|4|sampling|AR|a10 · 82009e07|164|141.19|141.14|1.00|—|1.00|
|Raven-Llama-3.2|HumanEval|4|sampling|LoopSpec|a10 · 82009e07|164|195.36|204.56|0.19|96.27|1.38|
|Raven-Llama-3.2|HumanEval|4|sampling|LCS|a10 · 82009e07|164|336.19|422.22|6.38|93.53|2.38|
|Raven-Llama-3.2|HumanEval|4|sampling|FG Fixed|a10 · 82009e07|164|255.73|328.26|3.00|17.06|1.81|
|Raven-Llama-3.2|HumanEval|4|sampling|FG Cost|a10 · 82009e07|164|268.24|335.98|3.01|25.40|1.90|
|Raven-Llama-3.2|HumanEval|8|greedy|AR|a10 · 7d4b6573|160|273.01|271.47|1.00|—|1.00|
|Raven-Llama-3.2|HumanEval|8|greedy|LoopSpec|a10 · 7d4b6573|160|377.12|408.13|0.20|97.49|1.38|
|Raven-Llama-3.2|HumanEval|8|greedy|LCS|a10 · 7d4b6573|160|1009.89|1092.89|6.87|93.07|3.70|
|Raven-Llama-3.2|HumanEval|8|greedy|FG Fixed|a10 · 7d4b6573|160|572.75|747.16|3.78|23.97|2.10|
|Raven-Llama-3.2|HumanEval|8|greedy|FG Cost|a10 · 7d4b6573|160|626.86|842.29|3.81|43.05|2.30|
|Raven-Llama-3.2|HumanEval|8|sampling|AR|a10 · e6c98e24|160|266.15|266.05|1.00|—|1.00|
|Raven-Llama-3.2|HumanEval|8|sampling|LoopSpec|a10 · e6c98e24|160|308.09|326.49|0.19|96.35|1.16|
|Raven-Llama-3.2|HumanEval|8|sampling|LCS|a10 · e6c98e24|160|521.13|706.34|6.46|94.22|1.96|
|Raven-Llama-3.2|HumanEval|8|sampling|FG Fixed|a10 · e6c98e24|160|418.79|524.34|2.98|16.94|1.57|
|Raven-Llama-3.2|HumanEval|8|sampling|FG Cost|a10 · e6c98e24|160|426.41|580.63|2.89|29.06|1.60|
|Raven-Llama-3.2|HumanEval|16|greedy|AR|a13 · 16632623|160|521.36|518.48|1.00|—|1.00|
|Raven-Llama-3.2|HumanEval|16|greedy|LoopSpec|a13 · 16632623|160|425.49|483.17|0.20|97.45|0.82|
|Raven-Llama-3.2|HumanEval|16|greedy|LCS|a13 · 16632623|160|1447.72|1504.14|6.85|93.13|2.78|
|Raven-Llama-3.2|HumanEval|16|greedy|FG Fixed|a13 · 16632623|160|789.33|975.72|3.83|24.35|1.51|
|Raven-Llama-3.2|HumanEval|16|greedy|FG Cost|a13 · 16632623|160|1015.54|1336.33|3.79|48.13|1.95|
|Raven-Llama-3.2|MBPP|1|greedy|AR|a10 · 7d4b6573|500|37.02|37.02|1.00|—|1.00|
|Raven-Llama-3.2|MBPP|1|greedy|LoopSpec|a10 · 7d4b6573|500|122.30|122.30|0.20|96.85|3.30|
|Raven-Llama-3.2|MBPP|1|greedy|LCS|a10 · 7d4b6573|500|163.63|163.63|6.66|90.73|4.42|
|Raven-Llama-3.2|MBPP|1|greedy|FG Fixed|a10 · 7d4b6573|500|88.22|88.22|2.94|16.59|2.38|
|Raven-Llama-3.2|MBPP|1|greedy|FG Cost|a10 · 7d4b6573|500|91.23|91.23|2.93|30.66|2.46|
|Raven-Llama-3.2|MBPP|1|sampling|AR|a10 · 82009e07|500|36.75|36.75|1.00|—|1.00|
|Raven-Llama-3.2|MBPP|1|sampling|LoopSpec|a10 · 82009e07|500|102.92|102.92|0.19|96.42|2.80|
|Raven-Llama-3.2|MBPP|1|sampling|LCS|a10 · 82009e07|500|138.25|138.25|6.37|93.39|3.76|
|Raven-Llama-3.2|MBPP|1|sampling|FG Fixed|a10 · 82009e07|500|76.80|76.80|2.68|14.30|2.09|
|Raven-Llama-3.2|MBPP|1|sampling|FG Cost|a10 · 82009e07|500|79.67|79.67|2.68|23.67|2.17|
|Raven-Llama-3.2|BBH|1|greedy|AR|a10 · 7d4b6573|6511|36.84|36.84|1.00|—|1.00|
|Raven-Llama-3.2|BBH|1|greedy|LoopSpec|a10 · 7d4b6573|6511|115.50|115.50|0.18|95.69|3.13|
|Raven-Llama-3.2|BBH|1|greedy|LCS|a10 · 7d4b6573|6511|158.66|158.66|6.46|88.03|4.31|
|Raven-Llama-3.2|BBH|1|greedy|FG Fixed|a10 · 7d4b6573|6511|98.85|98.85|3.30|19.82|2.68|
|Raven-Llama-3.2|BBH|1|greedy|FG Cost|a10 · 7d4b6573|6511|102.22|102.22|3.30|34.90|2.77|
|Raven-Llama-3.2|BBH|1|sampling|AR|a13 · 9fea3133|6511|36.65|36.65|1.00|—|1.00|
|Raven-Llama-3.2|BBH|1|sampling|LoopSpec|a13 · 9fea3133|6511|94.47|94.47|0.18|95.23|2.58|
|Raven-Llama-3.2|BBH|1|sampling|LCS|a13 · 9fea3133|6511|134.00|134.00|6.20|92.39|3.66|
|Raven-Llama-3.2|BBH|1|sampling|FG Fixed|a13 · 9fea3133|6511|78.86|78.86|2.75|14.98|2.15|
|Raven-Llama-3.2|BBH|1|sampling|FG Cost|a13 · 9fea3133|6511|81.84|81.84|2.77|24.51|2.23|
|Raven-Llama-3.2|MT-Bench|1|greedy|AR|a10 · 7d4b6573|160|36.80|36.80|1.00|—|1.00|
|Raven-Llama-3.2|MT-Bench|1|greedy|LoopSpec|a10 · 7d4b6573|160|118.52|118.52|0.19|96.26|3.22|
|Raven-Llama-3.2|MT-Bench|1|greedy|LCS|a10 · 7d4b6573|160|161.41|161.41|6.58|89.98|4.39|
|Raven-Llama-3.2|MT-Bench|1|greedy|FG Fixed|a10 · 7d4b6573|160|99.09|99.09|3.31|19.87|2.69|
|Raven-Llama-3.2|MT-Bench|1|greedy|FG Cost|a10 · 7d4b6573|160|103.44|103.44|3.33|37.53|2.81|
|Raven-Llama-3.2|MT-Bench|1|sampling|AR|a10 · 82009e07|160|36.40|36.40|1.00|—|1.00|
|Raven-Llama-3.2|MT-Bench|1|sampling|LoopSpec|a10 · 82009e07|160|95.95|95.95|0.18|95.41|2.64|
|Raven-Llama-3.2|MT-Bench|1|sampling|LCS|a10 · 82009e07|160|133.76|133.76|6.17|92.18|3.67|
|Raven-Llama-3.2|MT-Bench|1|sampling|FG Fixed|a10 · 82009e07|160|70.84|70.84|2.47|12.58|1.95|
|Raven-Llama-3.2|MT-Bench|1|sampling|FG Cost|a10 · 82009e07|160|72.79|72.79|2.44|22.01|2.00|

正式数据位于 A10、A12、A13 共享的 `/homes/ruoxi07/local/lcs/data_for_paper/f4df24412d13df3fed18efb5ce4325cfb342a71f`。原始 JSON、任务日志和中断记录均保留在 NFS。

## 封版冒烟，独立于主表

按用户最新授权，同提交五组最小冒烟通过。两种模式的 Ouro-2.6B-Thinking 各取四个真实数据集首题，B=1，最多 32 个输出 token。其余三款模型各取 MATH-500 首题验证 AR。全部在 A12 运行。详见 [19 行明细](release-smoke-f4df24412.csv)。Greedy 的 AR 回放及 Pure DFlash2 首差均为零，停止一致。此前四模型分布检验与官方对齐结果在历史章节单列。

|模式|数据集|GPU 前缀|AR tok/s|Pure DFlash2 tok/s|同卡倍率|ms/周期|接受长度|接受率 %|
|---|---|---|---:|---:|---:|---:|---:|---:|
|greedy|GSM8K|c078abcf|47.03|81.52|1.73|27.16|2.21|20.41|
|greedy|MATH-500|c078abcf|47.17|95.07|2.02|27.17|2.58|22.62|
|greedy|HumanEval|c078abcf|47.02|96.75|2.06|29.13|2.82|27.27|
|greedy|BBH|c078abcf|47.31|128.49|2.72|26.81|3.44|42.86|
|sampling|GSM8K|5a664f81|46.46|92.94|2.00|27.79|2.58|25.00|
|sampling|MATH-500|5a664f81|46.41|80.19|1.73|27.61|2.21|17.35|
|sampling|HumanEval|5a664f81|46.21|104.52|2.26|29.66|3.10|31.43|
|sampling|BBH|5a664f81|46.70|94.19|2.02|27.43|2.58|27.38|

另三款 AR 吞吐依次为 Ouro-1.4B 89.52、Huginn 13.39、Raven 37.27 tok/s。此次仅在 forward_extend 补齐 hf_reference 条件。上一版融合路径已关闭部分层的旧舍入标志，本次验证的是封版服务的实际周期和相对同卡 AR 的收益，不能把历史版本的周期差归因于这一行。没有追加长输入或 2K 测试。

## 放行口径

精确同分与非零近并列分别记账。低比例且不超过 2 BF16 ULP 的近并列仅作审计，保留 1 ULP 内、超过 1 至 2 ULP、最大偏差、是否停止一致和原始比较位置。LCSH 的个别吞吐回退如实报告。封版只复核五组快速冒烟，不重新执行旧版 22 组门槛。下方旧结果保留当时的验收判定，均不进入正式主表。

## 历史候选 d587dccda

12 月 14 日 12:35 启用共享 Ouro 融合路径，四模型 Greedy 七集短样本共 4 组通过，见 [逐集结果](stage1-by-dataset-d587dccda.csv)。按用户封版授权停止其余重复验收。

## 七集实测进度，203016a32

12 月 14 日 12:46 北京时间。完成 16/22 组，通过 12 组，未通过 4 组。 [已完成的方法汇总](stage1-native-203016a32.csv) 共 134 行。[完整组的逐数据集明细](stage1-by-dataset-203016a32.csv) 由远端按原始事件汇总。同一行比较使用同一主机、物理 UUID 和输入，完整 UUID 见 CSV。G 为 Greedy，S 为 Sampling。

两个 Ouro 的全部 SGLang 方法统一采用优化 BF16 主干与 CUDA BF16 输入、FP32 输出的 LM head。LCSH 对 B≥8 用 8 槽 DFlash2 草拟、前 7 槽目标验证，B≤4 验证 8 槽。原生 Floodgates 的图校准长度来自该组最长真实提示，未发送额外校准请求。新旧提交不合计。每个 SHA 的原始验收数据均在 `/homes/ruoxi07/experiments/loopspec/2026-12-13-floodgates-lcsh-matrix/stage1/<SHA>/`。

1.4B 同一前六个词后，128 次采样中 AR、LoopSpec、LCS、Fixed、Cost 各有 38、47、40、43、43 次选择词 38615，五条路径的另一个候选均为 1644。1.4B 早前的 top-p 分歧在本次检验中没有复现。B=8 Greedy 的 LCSH 对 LCS 中位吞吐提升分别为 5.7% 和 7.0%，长度提升分别为 27.6% 和 28.8%，同组仍有首差超限。

停派时共有 16 组整组结果。四模型的 128 次采样检验均通过，最小 p 为 0.029。20 个 Greedy 原生 Floodgates 方法点相对 HTTP AR 的整批倍率为 1.760–3.560。相对对应官方参考，长度变化为 −2.814% 至 +1.070%，接受率变化为 −1.723 至 +4.776 个百分点。B=16 在原生及官方 Fixed、Cost 均已完成后，按封版指令中断了后面的 LCS。四个旧版未通过组按原门槛保留。这里只展示已完成的方法，各版本独立计数。

### 诊断提交 659fec17f 的原生 GPU trace

A12 的 MATH-500 首批，Greedy 最多生成 24 个 token。各批内所有方法共用同一物理 UUID。单独通过服务的 profiler API 和 /generate 采样，切片覆盖首至末个解码标记。内核时长为切片内 GPU 事件时长之和，事件可能重叠，也可能夹有后续请求的 prefill。该数据只用于定位优化方向，不计入验收。

|B|方法|UUID 前缀|内核合计 ms|切片跨度 ms|GEMM %|归一化 %|识别到的解码注意力 %|
|---:|---|---|---:|---:|---:|---:|---:|
|1|AR|5a664f81|525.4|623.0|71.7|12.4|7.3|
|1|Fixed|5a664f81|115.9|124.4|70.4|11.5|10.1|
|16|AR|77884f42|603.2|704.6|63.9|10.3|17.6|
|16|Fixed|77884f42|461.7|486.3|62.3|6.8|8.7|
|16|LCS|77884f42|307.0|328.0|61.3|9.5|17.1|
|16|LCSH-DFlash2|77884f42|307.7|327.8|60.2|8.8|17.4|

B=16 Fixed 的 other 分类另含 51.3 ms 的 _ouro_attention。原始 trace 路径见诊断目录下每个方法的 0-0-0.json 中的 kernel_profile.trace。

### GSM8K 采样分布检验

每项为 128 次生成中，各被检位置与长度置换检验 p 值的最小值。小于 0.001 记为未通过。横线表示此处没有适用结果。

|模型|UUID|LoopSpec|LCS|Fixed|Cost|DFlash2|LCSH|官方 Fixed|官方扩展 Cost|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Huginn-3.5B|39c78864|0.5505|0.2340|0.5660|0.5660|—|—|—|—|
|Ouro-1.4B|39c78864|0.6425|0.9335|0.8735|0.8735|—|—|—|—|
|Ouro-2.6B|5a664f81|0.8285|0.8280|0.9580|0.9580|0.9520|0.2410|0.3610|0.5510|
|Raven-Llama-3.2|0018860f|0.0510|0.0290|0.2970|0.4720|—|—|—|—|

### Greedy 超限首差

数据题号从 1 开始，输出位置从 0 开始。次数按重复出现计，实测分数取对应计时请求。表内只列超限项。

|模型|B|方法|集|题号|位置|AR ID|对照 ID|分差|1 ULP|次数|
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
|Ouro-2.6B|1|ref-cost|MATH-500|6|92|5510|338|0.24891|0.12500|3|
|Ouro-2.6B|1|ref-cost|MATH-500|16|19|265|260|0.12694|0.12500|3|
|Ouro-2.6B|1|ref-cost|HumanEval|11|126|22911|1195|0.17772|0.12500|3|
|Ouro-2.6B|2|ref-fixed|MATH-500|10|37|2966|2656|0.15961|0.12500|3|
|Ouro-2.6B|4|ref-fixed|MATH-500|7|34|1303|253|0.15088|0.12500|3|
|Ouro-2.6B|4|ref-fixed|MATH-500|10|37|2966|2656|0.15961|0.12500|1|
|Ouro-2.6B|4|ref-fixed|MATH-500|10|37|2966|2656|0.13150|0.12500|2|
|Ouro-2.6B|4|ref-fixed|HumanEval|5|33|549|506|0.13220|0.12500|3|
|Ouro-2.6B|4|ref-fixed|HumanEval|6|77|7964|354|0.16295|0.12500|3|
|Ouro-2.6B|4|ref-cost|MATH-500|10|37|2966|2656|0.15961|0.12500|1|
|Ouro-2.6B|4|ref-cost|MATH-500|10|37|2966|2656|0.13150|0.12500|2|
|Ouro-2.6B|8|ref-cost|MATH-500|10|37|2966|2656|0.15961|0.12500|2|
|Ouro-2.6B|8|ref-cost|MATH-500|10|37|2966|2656|0.16214|0.12500|1|
|Ouro-2.6B|8|ref-cost|HumanEval|13|98|30|28|0.13416|0.12500|3|
|Ouro-2.6B|8|fg-cost|MATH-500|16|35|281|1130|0.13362|0.12500|2|

### Ouro-2.6B-Thinking 与官方对齐

整批和活跃行吞吐的单位为 tok/s。倍率仅为同卡 HTTP 整批吞吐之比。草拟和验证为每周期毫秒的中位数。最后一列按整个组列出服务与官方各自的未决数量，同一组的两行不重复累计。

|模式|调度|B|数据|UUID|AR|FG 整批|FG 活跃|倍率|FG 长度|官方长度|FG 接受率 %|官方接受率 %|草拟|验证|组未决 FG/官方|
|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|G|Fixed|1|MATH-500|c078abcf|42.77|152.27|152.27|3.56|4.47|4.51|44.3|45.3|5.83|22.68|0/0|
|G|Fixed|1|HumanEval|c078abcf|42.73|116.01|116.01|2.71|3.40|3.44|30.4|31.1|5.83|22.70|0/0|
|G|Cost|1|MATH-500|c078abcf|42.77|151.79|151.79|3.55|4.46|4.57|50.8|52.5|5.89|22.64|0/9|
|G|Cost|1|HumanEval|c078abcf|42.73|115.98|115.98|2.71|3.40|3.49|36.5|37.9|5.90|22.64|0/9|
|G|Fixed|2|MATH-500|dd758a5b|86.20|269.64|293.54|3.13|4.51|4.52|44.8|45.3|6.05|23.60|0/3|
|G|Fixed|2|HumanEval|dd758a5b|86.19|213.88|224.66|2.48|3.42|3.41|30.7|30.5|6.07|23.66|0/3|
|G|Cost|2|MATH-500|dd758a5b|86.20|265.84|295.47|3.08|4.49|4.51|53.5|52.7|6.12|23.48|0/0|
|G|Cost|2|HumanEval|dd758a5b|86.19|214.81|225.96|2.49|3.43|3.40|39.0|37.1|6.14|23.50|0/0|
|G|Fixed|4|MATH-500|70859fd0|167.82|488.94|562.36|2.91|4.46|4.54|44.3|45.8|6.40|24.83|0/12|
|G|Fixed|4|HumanEval|70859fd0|168.33|399.63|423.15|2.37|3.45|3.45|31.1|31.2|6.41|24.87|0/12|
|G|Cost|4|MATH-500|70859fd0|167.82|488.45|565.07|2.91|4.42|4.53|54.4|52.4|6.45|24.61|0/3|
|G|Cost|4|HumanEval|70859fd0|168.33|404.76|425.77|2.40|3.46|3.45|41.0|36.2|6.48|24.58|0/3|
|G|Fixed|8|MATH-500|25a02b46|317.29|822.04|998.78|2.59|4.51|4.48|45.0|44.5|7.15|27.79|0/0|
|G|Fixed|8|HumanEval|25a02b46|316.79|692.46|736.72|2.19|3.45|3.46|31.1|31.3|7.26|28.18|0/0|
|G|Cost|8|MATH-500|25a02b46|317.29|859.67|1020.36|2.71|4.43|4.52|56.6|55.0|7.29|26.40|2/6|
|G|Cost|8|HumanEval|25a02b46|316.79|736.77|773.14|2.33|3.47|3.46|43.2|42.1|7.36|26.37|2/6|
|G|Fixed|16|MATH-500|77884f42|579.42|1232.81|1447.41|2.13|4.42|4.50|44.0|44.7|9.19|35.71|0/2|
|G|Fixed|16|HumanEval|77884f42|575.20|1012.22|1095.04|1.76|3.40|3.40|30.5|30.5|9.46|36.70|0/2|
|G|Cost|16|MATH-500|77884f42|579.42|1311.39|1672.92|2.26|4.40|4.53|61.0|61.9|9.07|30.13|0/0|
|G|Cost|16|HumanEval|77884f42|575.20|1177.70|1264.00|2.05|3.40|3.43|48.2|48.4|9.68|30.66|0/0|

### 官方校准和服务计时

以下均为批次中位数。服务周期使用未截断 HTTP 解码时长，服务 draft 和 verify 取 CUDA 事件，官方分阶段耗时使用原仓库校准值。官方 tok/s 仅供分解核查，不用于计算相对服务 AR 的倍率。时间单位为毫秒。

|模式|B|数据集|调度|服务周期|服务 draft|服务 verify|官方 tok/s|官方周期|官方 draft|官方 verify|
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
|G|1|MATH-500|cost|29.28|5.89|22.64|198.42|22.78|5.11|18.26|
|G|1|HumanEval|cost|29.28|5.90|22.64|150.48|22.79|5.11|18.25|
|G|1|MATH-500|fixed|29.26|5.83|22.68|130.58|34.39|16.41|18.51|
|G|1|HumanEval|fixed|29.29|5.83|22.70|98.24|34.55|16.41|18.51|
|G|2|MATH-500|cost|33.29|6.12|23.48|348.62|23.57|5.71|19.15|
|G|2|HumanEval|cost|32.61|6.14|23.50|276.40|23.56|5.71|19.10|
|G|2|MATH-500|fixed|33.29|6.05|23.60|334.67|24.11|5.71|19.77|
|G|2|HumanEval|fixed|32.72|6.07|23.66|269.74|24.17|5.71|19.77|
|G|4|MATH-500|cost|34.38|6.45|24.61|604.42|25.95|6.58|21.20|
|G|4|HumanEval|cost|34.08|6.48|24.58|494.78|25.75|6.58|21.22|
|G|4|MATH-500|fixed|34.57|6.40|24.83|573.15|27.31|6.58|22.52|
|G|4|HumanEval|fixed|34.37|6.41|24.87|468.16|27.13|6.58|22.52|
|G|8|MATH-500|cost|37.30|7.29|26.40|1022.75|29.66|7.95|24.29|
|G|8|HumanEval|cost|36.93|7.36|26.37|863.82|29.06|7.95|24.28|
|G|8|MATH-500|fixed|38.49|7.15|27.79|912.12|32.76|7.95|27.15|
|G|8|HumanEval|fixed|38.58|7.26|28.18|791.15|32.13|7.95|27.15|
|G|16|MATH-500|cost|45.09|9.07|30.13|1571.09|38.04|12.05|30.99|
|G|16|HumanEval|cost|45.14|9.68|30.66|1350.02|36.71|12.05|30.81|
|G|16|MATH-500|fixed|51.31|9.19|35.71|1279.02|45.39|10.64|38.44|
|G|16|HumanEval|fixed|50.85|9.46|36.70|1122.46|44.15|10.64|38.44|

### LCS 与 LCSH-DFlash2 对照

两项指标均为批次中位数。

|模式|B|数据|UUID|LCS tok/s|LCSH tok/s|LCS 长度|LCSH 长度|
|---|---:|---|---|---:|---:|---:|---:|
|G|1|MATH-500|c078abcf|129.60|160.49|3.10|4.17|
|G|1|HumanEval|c078abcf|132.02|168.35|3.17|4.38|
|G|2|MATH-500|dd758a5b|244.12|279.25|3.16|4.23|
|G|2|HumanEval|dd758a5b|246.72|286.76|3.17|4.23|
|G|4|MATH-500|70859fd0|458.98|495.97|3.16|4.18|
|G|4|HumanEval|70859fd0|469.16|507.57|3.22|4.25|
|G|8|MATH-500|25a02b46|807.69|853.97|3.10|3.96|
|G|8|HumanEval|25a02b46|862.06|922.55|3.21|4.13|

### 七集短样本

每集取首条，MT-Bench 两轮，B=1，每项合计 8 请求。吞吐按解码 token 总数除以整批对齐窗口总秒数。抽样冒烟只检查运行和计量，另做分布检验。

|模型|模式|方法|UUID|tok/s|对 AR 倍率|长度|接受率 %|精确同分|非零近并列|可比位置|未决|
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Huginn-3.5B|G|ar|5a664f81|13.40|1.00|1.00|—|0|0|170|0|
|Huginn-3.5B|G|fg-fixed|5a664f81|29.13|2.17|2.38|12.1|0|0|170|0|
|Huginn-3.5B|G|fg-cost|5a664f81|29.66|2.21|2.38|28.0|0|0|170|0|
|Huginn-3.5B|G|loopspec|5a664f81|29.43|2.20|0.09|78.4|0|0|170|0|
|Huginn-3.5B|G|lcs|5a664f81|37.61|2.81|3.60|52.9|0|0|170|0|
|Ouro-1.4B-Thinking|G|ar|39c78864|81.37|1.00|1.00|—|0|0|192|0|
|Ouro-1.4B-Thinking|G|fg-fixed|39c78864|246.07|3.02|3.76|38.5|0|0|192|0|
|Ouro-1.4B-Thinking|G|fg-cost|39c78864|247.64|3.04|3.76|43.9|0|0|192|0|
|Ouro-1.4B-Thinking|G|loopspec|39c78864|159.20|1.96|0.67|88.0|0|0|192|0|
|Ouro-1.4B-Thinking|G|lcs|39c78864|218.50|2.69|2.88|85.1|0|0|192|0|
|Ouro-2.6B-Thinking|G|ar|77884f42|42.73|1.00|1.00|—|0|0|192|0|
|Ouro-2.6B-Thinking|G|fg-fixed|77884f42|136.66|3.20|4.00|42.1|0|0|192|0|
|Ouro-2.6B-Thinking|G|fg-cost|77884f42|136.36|3.19|4.00|46.8|0|0|192|0|
|Ouro-2.6B-Thinking|G|loopspec|77884f42|109.28|2.56|0.77|94.6|0|1|171|0|
|Ouro-2.6B-Thinking|G|lcs|77884f42|116.65|2.73|2.83|79.9|0|0|192|0|
|Ouro-2.6B-Thinking|G|dflash2|77884f42|81.66|1.91|3.02|30.4|0|0|192|0|
|Ouro-2.6B-Thinking|G|lcsh-dflash2|77884f42|143.22|3.35|3.76|47.9|0|0|192|0|
|Raven-Llama-3.2|G|ar|0018860f|37.00|1.00|1.00|—|0|0|192|0|
|Raven-Llama-3.2|G|fg-fixed|0018860f|77.65|2.10|2.59|15.3|1|0|171|0|
|Raven-Llama-3.2|G|fg-cost|0018860f|78.32|2.12|2.52|28.8|0|0|192|0|
|Raven-Llama-3.2|G|loopspec|0018860f|101.45|2.74|0.16|95.7|2|0|170|0|
|Raven-Llama-3.2|G|lcs|0018860f|118.88|3.21|4.84|83.4|2|0|170|0|
|Huginn-3.5B|S|ar|5a664f81|13.37|1.00|1.00|—|—|—|—|—|
|Huginn-3.5B|S|fg-fixed|5a664f81|23.69|1.77|1.96|8.6|—|—|—|—|
|Huginn-3.5B|S|fg-cost|5a664f81|24.09|1.80|1.96|17.0|—|—|—|—|
|Huginn-3.5B|S|loopspec|5a664f81|33.09|2.48|0.11|86.0|—|—|—|—|
|Huginn-3.5B|S|lcs|5a664f81|33.04|2.47|3.29|63.7|—|—|—|—|
|Ouro-1.4B-Thinking|S|ar|39c78864|79.80|1.00|1.00|—|—|—|—|—|
|Ouro-1.4B-Thinking|S|fg-fixed|39c78864|215.46|2.70|3.47|35.1|—|—|—|—|
|Ouro-1.4B-Thinking|S|fg-cost|39c78864|216.84|2.72|3.47|37.7|—|—|—|—|
|Ouro-1.4B-Thinking|S|loopspec|39c78864|127.90|1.60|0.68|87.5|—|—|—|—|
|Ouro-1.4B-Thinking|S|lcs|39c78864|178.64|2.24|2.75|84.8|—|—|—|—|
|Ouro-2.6B-Thinking|S|ar|77884f42|41.99|1.00|1.00|—|—|—|—|—|
|Ouro-2.6B-Thinking|S|fg-fixed|77884f42|130.64|3.11|3.91|41.2|—|—|—|—|
|Ouro-2.6B-Thinking|S|fg-cost|77884f42|130.73|3.11|3.91|42.3|—|—|—|—|
|Ouro-2.6B-Thinking|S|loopspec|77884f42|96.15|2.29|0.79|95.1|—|—|—|—|
|Ouro-2.6B-Thinking|S|lcs|77884f42|108.44|2.58|2.88|89.6|—|—|—|—|
|Ouro-2.6B-Thinking|S|dflash2|77884f42|68.74|1.64|2.56|24.4|—|—|—|—|
|Ouro-2.6B-Thinking|S|lcsh-dflash2|77884f42|123.17|2.93|3.61|44.2|—|—|—|—|
|Raven-Llama-3.2|S|ar|0018860f|36.64|1.00|1.00|—|—|—|—|—|
|Raven-Llama-3.2|S|fg-fixed|0018860f|59.97|1.64|2.09|9.8|—|—|—|—|
|Raven-Llama-3.2|S|fg-cost|0018860f|54.69|1.49|1.83|15.8|—|—|—|—|
|Raven-Llama-3.2|S|loopspec|0018860f|88.96|2.43|0.16|95.7|—|—|—|—|
|Raven-Llama-3.2|S|lcs|0018860f|117.38|3.20|5.41|96.8|—|—|—|—|

## 3466201c6 对照数据

12 月 14 日 12:19 北京时间。完成 17/22 组，通过 12 组，未通过 5 组。 [已完成的方法汇总](stage1-native-3466201c6.csv) 共 138 行。[完整组的逐数据集明细](stage1-by-dataset-3466201c6.csv) 由远端按原始事件汇总。同一行比较使用同一主机、物理 UUID 和输入，完整 UUID 见 CSV。G 为 Greedy，S 为 Sampling。

3466201c6 采用 BF16 输出和 8 槽 LCSH 验证。20 个 Greedy 配对点均有可核查的吞吐和接受统计。原生服务比同卡 HTTP AR 快 1.77 至 3.70 倍，逐点中位吞吐之比为 1.77 至 3.58 倍。相对官方的长度差为 −2.02% 至 +2.57%，接受率差为 −1.81 至 +3.91 个百分点。下表的 Greedy 差异和 LCSH 吞吐问题仍阻止验收。B=2 原生 Fixed 在一次启动 OOM 后已于原卡恢复。 此版本的 1.4B 分布检验未通过，原调度依赖四模型的分布结果，未派发 5 个 Sampling 代表集组。旧监控已停止，17 个组全部保留。Greedy 计时 AR 与未记录 logits 的控制组吞吐比中位数在 0.9967 至 1.0003 之间，未对数值做补偿。

### GSM8K 采样分布检验

每项为 128 次生成中，各被检位置与长度置换检验 p 值的最小值。小于 0.001 记为未通过。横线表示此处没有适用结果。

|模型|UUID|LoopSpec|LCS|Fixed|Cost|DFlash2|LCSH|官方 Fixed|官方扩展 Cost|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Huginn-3.5B|dd758a5b|0.5505|0.2340|0.5660|0.5660|—|—|—|—|
|Ouro-1.4B|5a664f81|0.0005|0.9060|0.0005|0.0005|—|—|—|—|
|Ouro-2.6B|25a02b46|0.4980|0.8885|0.6800|0.6800|0.9825|0.0580|0.5190|0.8120|
|Raven-Llama-3.2|0018860f|0.0510|0.0290|0.2970|0.4720|—|—|—|—|

### Greedy 超限首差

数据题号从 1 开始，输出位置从 0 开始。次数按重复出现计，实测分数取对应计时请求。表内只列超限项。

|模型|B|方法|集|题号|位置|AR ID|对照 ID|分差|1 ULP|次数|
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
|Ouro-2.6B|1|fg-fixed|MATH-500|6|28|967|623|0.25000|0.12500|3|
|Ouro-2.6B|1|ref-cost|MATH-500|6|92|5510|338|0.25000|0.12500|3|
|Ouro-2.6B|1|fg-cost|MATH-500|6|28|967|623|0.25000|0.12500|3|
|Ouro-2.6B|1|lcs|MATH-500|6|28|967|623|0.25000|0.12500|3|
|Ouro-2.6B|4|ref-fixed|MATH-500|7|34|1303|253|0.25000|0.12500|1|
|Ouro-2.6B|4|ref-fixed|HumanEval|6|77|7964|354|0.25000|0.12500|2|
|Ouro-2.6B|4|fg-cost|MATH-500|15|90|1675|1048|0.25000|0.12500|2|
|Ouro-2.6B|4|lcs|HumanEval|4|15|5461|3630|0.25000|0.12500|2|
|Ouro-2.6B|8|lcsh-dflash2|MATH-500|3|64|2396|1517|0.25000|0.12500|3|
|Ouro-2.6B|16|fg-cost|MATH-500|4|26|2026|359|0.25000|0.12500|1|
|Ouro-2.6B|16|lcsh-dflash2|MATH-500|4|26|2026|359|0.25000|0.12500|1|

### 其余未通过项

LCSH 两项中位数需分别高于同卡 LCS。Fixed、Cost 的接受率与长度差值为原生服务减官方。

|模型|B|模式|集|方法|指标或原因|差值|
|---|---:|---|---|---|---|---:|
|Ouro-2.6B|16|G|MATH-500|lcsh-dflash2|whole_decode_tok_s_median|—|
|Ouro-2.6B|16|G|HumanEval|lcsh-dflash2|whole_decode_tok_s_median|—|
|Ouro-2.6B|8|G|MATH-500|lcsh-dflash2|whole_decode_tok_s_median|—|

### 1.4B 核采样分歧取证

取证提交 055fdb8f6，A12 的 GPU-39c78864-d732-8bfa-43f0-8180d77e086c，同一 GSM8K 首题及输出前缀 `[39122,28,1303,506,963,30]`。表中为索引 6 截断前目标 logits 及 top-p 保留结果。AR 用相同 PyTorch 排序与截断规则重算，其他路径直接读取验收用目标分布。取证增加同步，排除所有速度指标。

|方法|1644|378|38615|第二个保留词|其概率|
|---|---:|---:|---:|---:|---:|
|AR|20.500|19.750|19.750|378|0.3208|
|LoopSpec|20.500|19.625|19.750|38615|0.3208|
|LCS|20.500|19.625|19.625|378|0.2942|
|Fixed|20.500|19.625|19.750|38615|0.3208|
|Cost|20.500|19.625|19.750|38615|0.3208|

3466201c6 独立的 128 次重复统计在索引 7 的置换检验中，LoopSpec、Fixed 和 Cost 均为 p=0.0005，LCS 为 0.906。Greedy 的精确同分豁免不适用于此分布差异。

### Ouro-2.6B-Thinking 与官方对齐

整批和活跃行吞吐的单位为 tok/s。倍率仅为同卡 HTTP 整批吞吐之比。草拟和验证为每周期毫秒的中位数。最后一列按整个组列出服务与官方各自的未决数量，同一组的两行不重复累计。

|模式|调度|B|数据|UUID|AR|FG 整批|FG 活跃|倍率|FG 长度|官方长度|FG 接受率 %|官方接受率 %|草拟|验证|组未决 FG/官方|
|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|G|Fixed|1|MATH-500|c078abcf|41.85|154.96|154.96|3.70|4.55|4.51|45.9|45.3|5.83|22.68|3/0|
|G|Fixed|1|HumanEval|c078abcf|42.74|116.56|116.56|2.73|3.42|3.44|30.6|31.1|5.84|22.71|3/0|
|G|Cost|1|MATH-500|c078abcf|41.85|154.48|154.48|3.69|4.54|4.57|52.7|52.5|5.89|22.65|3/3|
|G|Cost|1|HumanEval|c078abcf|42.74|116.56|116.56|2.73|3.42|3.49|37.0|38.1|5.90|22.65|3/3|
|G|Fixed|2|MATH-500|70859fd0|83.00|275.91|300.29|3.32|4.61|4.52|46.1|45.3|6.05|23.61|0/0|
|G|Fixed|2|HumanEval|70859fd0|85.98|214.46|226.48|2.49|3.45|3.41|31.2|30.5|6.06|23.66|0/0|
|G|Cost|2|MATH-500|70859fd0|83.00|272.20|297.06|3.28|4.54|4.51|54.3|53.7|6.13|23.52|0/0|
|G|Cost|2|HumanEval|70859fd0|85.98|215.78|231.05|2.51|3.49|3.40|39.9|38.1|6.15|23.50|0/0|
|G|Fixed|4|MATH-500|dd758a5b|167.51|492.59|572.00|2.94|4.55|4.54|45.6|45.8|6.39|24.77|0/3|
|G|Fixed|4|HumanEval|dd758a5b|167.93|395.94|432.51|2.36|3.48|3.45|31.7|31.2|6.39|24.78|0/3|
|G|Cost|4|MATH-500|dd758a5b|167.51|499.54|575.56|2.98|4.58|4.53|55.2|52.3|6.45|24.52|2/0|
|G|Cost|4|HumanEval|dd758a5b|167.93|392.35|429.70|2.34|3.43|3.45|40.1|36.2|6.48|24.56|2/0|
|G|Fixed|8|MATH-500|70859fd0|316.85|844.18|1010.83|2.66|4.55|4.48|45.5|44.5|7.19|27.93|0/0|
|G|Fixed|8|HumanEval|70859fd0|316.27|699.30|750.71|2.21|3.51|3.46|31.9|31.3|7.22|28.01|0/0|
|G|Cost|8|MATH-500|70859fd0|316.85|838.83|1040.34|2.65|4.47|4.52|55.9|54.3|7.24|26.43|0/0|
|G|Cost|8|HumanEval|70859fd0|316.27|712.41|774.30|2.25|3.42|3.46|43.4|41.7|7.32|26.29|0/0|
|G|Fixed|16|MATH-500|77884f42|578.98|1248.32|1508.69|2.16|4.59|4.50|45.5|44.7|9.15|35.50|0/0|
|G|Fixed|16|HumanEval|77884f42|575.67|1017.40|1108.50|1.77|3.45|3.40|31.2|30.5|9.44|36.52|0/0|
|G|Cost|16|MATH-500|77884f42|578.98|1384.80|1690.23|2.39|4.50|4.47|62.4|61.8|9.32|30.57|1/0|
|G|Cost|16|HumanEval|77884f42|575.67|1140.50|1270.99|1.98|3.38|3.40|47.3|49.1|9.57|30.31|1/0|

### 官方校准和服务计时

以下均为批次中位数。服务周期使用未截断 HTTP 解码时长，服务 draft 和 verify 取 CUDA 事件，官方分阶段耗时使用原仓库校准值。官方 tok/s 仅供分解核查，不用于计算相对服务 AR 的倍率。时间单位为毫秒。

|模式|B|数据集|调度|服务周期|服务 draft|服务 verify|官方 tok/s|官方周期|官方 draft|官方 verify|
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
|G|1|MATH-500|cost|29.31|5.89|22.65|198.92|22.78|5.11|18.26|
|G|1|HumanEval|cost|29.30|5.90|22.65|150.44|22.79|5.11|18.25|
|G|1|MATH-500|fixed|29.27|5.83|22.68|130.58|34.39|16.39|18.52|
|G|1|HumanEval|fixed|29.29|5.84|22.71|98.24|34.55|16.39|18.52|
|G|2|MATH-500|cost|33.37|6.13|23.52|347.80|23.61|5.72|19.17|
|G|2|HumanEval|cost|32.73|6.15|23.50|276.22|23.57|5.72|19.11|
|G|2|MATH-500|fixed|33.41|6.05|23.61|335.03|24.11|5.72|19.76|
|G|2|HumanEval|fixed|32.72|6.06|23.66|269.74|24.16|5.72|19.76|
|G|4|MATH-500|cost|34.61|6.45|24.52|604.11|25.95|6.57|21.18|
|G|4|HumanEval|cost|33.97|6.48|24.56|494.38|25.75|6.57|21.20|
|G|4|MATH-500|fixed|34.80|6.39|24.77|571.96|27.38|6.57|22.61|
|G|4|HumanEval|fixed|34.24|6.39|24.78|466.90|27.20|6.57|22.61|
|G|8|MATH-500|cost|37.20|7.24|26.43|1022.15|29.67|7.92|24.29|
|G|8|HumanEval|cost|36.70|7.32|26.29|863.20|29.06|7.92|24.28|
|G|8|MATH-500|fixed|38.83|7.19|27.93|910.67|32.83|7.91|27.18|
|G|8|HumanEval|fixed|38.36|7.22|28.01|789.52|32.19|7.91|27.18|
|G|16|MATH-500|cost|46.09|9.32|30.57|1532.73|37.88|10.09|30.80|
|G|16|HumanEval|cost|44.47|9.57|30.31|1324.75|36.52|10.09|30.59|
|G|16|MATH-500|fixed|51.08|9.15|35.50|1278.71|45.40|10.12|38.46|
|G|16|HumanEval|fixed|50.64|9.44|36.52|1122.40|44.16|10.12|38.46|

### LCS 与 LCSH-DFlash2 对照

两项指标均为批次中位数。

|模式|B|数据|UUID|LCS tok/s|LCSH tok/s|LCS 长度|LCSH 长度|
|---|---:|---|---|---:|---:|---:|---:|
|G|1|MATH-500|c078abcf|127.26|157.72|3.06|4.10|
|G|1|HumanEval|c078abcf|137.53|170.65|3.30|4.46|
|G|2|MATH-500|70859fd0|239.04|286.48|3.10|4.27|
|G|2|HumanEval|70859fd0|254.77|281.73|3.26|4.06|
|G|4|MATH-500|dd758a5b|438.15|496.78|3.15|4.18|
|G|4|HumanEval|dd758a5b|462.67|539.40|3.11|4.17|
|G|8|MATH-500|70859fd0|794.88|784.79|3.09|4.12|
|G|8|HumanEval|70859fd0|824.26|881.49|3.21|4.21|
|G|16|MATH-500|77884f42|1260.21|1244.27|3.06|4.11|
|G|16|HumanEval|77884f42|1466.37|1295.97|3.24|4.15|

### 七集短样本

每集取首条，MT-Bench 两轮，B=1，每项合计 8 请求。吞吐按解码 token 总数除以整批对齐窗口总秒数。抽样冒烟只检查运行和计量，另做分布检验。

|模型|模式|方法|UUID|tok/s|对 AR 倍率|长度|接受率 %|精确同分|非零近并列|可比位置|未决|
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Huginn-3.5B|G|ar|39c78864|13.10|1.00|1.00|—|0|0|170|0|
|Huginn-3.5B|G|fg-fixed|39c78864|29.13|2.22|2.38|12.1|0|0|170|0|
|Huginn-3.5B|G|fg-cost|39c78864|29.66|2.26|2.38|27.7|0|0|170|0|
|Huginn-3.5B|G|loopspec|39c78864|29.41|2.24|0.09|78.4|0|0|170|0|
|Huginn-3.5B|G|lcs|39c78864|37.59|2.87|3.60|52.9|0|0|170|0|
|Ouro-1.4B-Thinking|G|ar|5a664f81|74.59|1.00|1.00|—|0|0|192|0|
|Ouro-1.4B-Thinking|G|fg-fixed|5a664f81|243.13|3.26|3.76|37.5|1|1|162|0|
|Ouro-1.4B-Thinking|G|fg-cost|5a664f81|243.70|3.27|3.76|43.5|1|1|162|0|
|Ouro-1.4B-Thinking|G|loopspec|5a664f81|156.97|2.10|0.66|87.5|0|0|192|0|
|Ouro-1.4B-Thinking|G|lcs|5a664f81|221.83|2.97|2.92|84.6|1|0|183|0|
|Ouro-2.6B-Thinking|G|ar|25a02b46|40.23|1.00|1.00|—|0|0|192|0|
|Ouro-2.6B-Thinking|G|fg-fixed|25a02b46|142.51|3.54|4.18|44.9|0|0|192|0|
|Ouro-2.6B-Thinking|G|fg-cost|25a02b46|142.21|3.53|4.18|50.2|0|0|192|0|
|Ouro-2.6B-Thinking|G|loopspec|25a02b46|43.33|1.08|0.78|95.1|0|1|180|0|
|Ouro-2.6B-Thinking|G|lcs|25a02b46|118.26|2.94|2.88|81.6|1|0|171|0|
|Ouro-2.6B-Thinking|G|dflash2|25a02b46|80.32|2.00|2.97|30.6|1|0|171|0|
|Ouro-2.6B-Thinking|G|lcsh-dflash2|25a02b46|140.20|3.48|3.68|45.9|1|0|171|0|
|Raven-Llama-3.2|G|ar|0018860f|35.19|1.00|1.00|—|0|0|192|0|
|Raven-Llama-3.2|G|fg-fixed|0018860f|77.66|2.21|2.59|15.3|1|0|171|0|
|Raven-Llama-3.2|G|fg-cost|0018860f|78.70|2.24|2.52|28.6|0|0|192|0|
|Raven-Llama-3.2|G|loopspec|0018860f|101.47|2.88|0.16|95.7|2|0|170|0|
|Raven-Llama-3.2|G|lcs|0018860f|118.90|3.38|4.84|83.4|2|0|170|0|
|Huginn-3.5B|S|ar|39c78864|13.34|1.00|1.00|—|—|—|—|—|
|Huginn-3.5B|S|fg-fixed|39c78864|23.70|1.78|1.96|8.6|—|—|—|—|
|Huginn-3.5B|S|fg-cost|39c78864|24.09|1.81|1.96|16.9|—|—|—|—|
|Huginn-3.5B|S|loopspec|39c78864|33.04|2.48|0.11|86.0|—|—|—|—|
|Huginn-3.5B|S|lcs|39c78864|33.05|2.48|3.29|63.7|—|—|—|—|
|Ouro-1.4B-Thinking|S|ar|5a664f81|79.94|1.00|1.00|—|—|—|—|—|
|Ouro-1.4B-Thinking|S|fg-fixed|5a664f81|242.62|3.03|3.91|40.4|—|—|—|—|
|Ouro-1.4B-Thinking|S|fg-cost|5a664f81|243.61|3.05|3.91|42.6|—|—|—|—|
|Ouro-1.4B-Thinking|S|loopspec|5a664f81|125.55|1.57|0.66|85.9|—|—|—|—|
|Ouro-1.4B-Thinking|S|lcs|5a664f81|174.78|2.19|2.71|84.7|—|—|—|—|
|Ouro-2.6B-Thinking|S|ar|25a02b46|42.44|1.00|1.00|—|—|—|—|—|
|Ouro-2.6B-Thinking|S|fg-fixed|25a02b46|132.41|3.12|3.91|40.7|—|—|—|—|
|Ouro-2.6B-Thinking|S|fg-cost|25a02b46|129.88|3.06|3.91|42.0|—|—|—|—|
|Ouro-2.6B-Thinking|S|loopspec|25a02b46|95.12|2.24|0.78|94.6|—|—|—|—|
|Ouro-2.6B-Thinking|S|lcs|25a02b46|108.12|2.55|2.88|89.6|—|—|—|—|
|Ouro-2.6B-Thinking|S|dflash2|25a02b46|67.71|1.60|2.52|24.1|—|—|—|—|
|Ouro-2.6B-Thinking|S|lcsh-dflash2|25a02b46|118.21|2.79|3.47|42.0|—|—|—|—|
|Raven-Llama-3.2|S|ar|0018860f|36.64|1.00|1.00|—|—|—|—|—|
|Raven-Llama-3.2|S|fg-fixed|0018860f|59.87|1.63|2.09|9.8|—|—|—|—|
|Raven-Llama-3.2|S|fg-cost|0018860f|54.68|1.49|1.83|15.7|—|—|—|—|
|Raven-Llama-3.2|S|loopspec|0018860f|88.64|2.42|0.16|95.7|—|—|—|—|
|Raven-Llama-3.2|S|lcs|0018860f|117.44|3.21|5.41|96.8|—|—|—|—|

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

[120 组状态 CSV](matrix-status.csv) 记录了分组状态。两种 Floodgates 调度分列，共 720 个模型、数据集、B、模式与方法的组合。尾批保留并按实际行数单列。每组的 AR 及全部方法绑定同机、同物理 UUID、同提交、同一输入及环境。常规 BF16，Greedy T=0、k=1，Sampling T=1、p=0.7。正式测量计划每次生成最多 128 个 token，计入 prefill 首 token，遇 EOS 停止。

- accept_length = emit_per_row = decode_tokens / active_row_cycles。输出按 EOS 与预算截断，排除 prefill 首 token，包含 correction 或 bonus。accepted_draft_tokens 另记原始接受数，accept_rate 分母为送验草稿数。LoopSpec 使用 worker 的 tested，LCS 使用实际宽度，DFlash2 使用每次 7 个提议槽。AR 的接受率留空。
- verify_cycles 是整批验证次数。active_row_cycles 是每轮实际活跃行数之和。服务端未暴露全局批次数时留空。prefill、decode、E2E 秒数和 token 数分别保留。
- whole_decode_tok_s 从所有请求收到首个输出到最后完成，扣除窗口开始时已产出的 token。unaligned_decode_tok_s 从最早首 token 到最后完成，使用全部 decode 输出。live_B_tok_s 在所有 B 行仍活跃的窗口计数，结束于第一行完成。离线引擎以 prefill 完成为统一起点。
- SGLang 方法统一使用 http-stream，官方使用 official-engine，后者不计算相对 SGLang AR 的比值。Floodgates 按请求记录 CUDA 事件，按服务内唯一 cycle 去重计算 draft_ms、verify_ms，ms_per_cycle 使用未截断解码窗口。官方分解基于原生校准。B>1 Sampling 与 B1 Cost Sampling 为官方批量引擎接官方采样算子的扩展参考。
