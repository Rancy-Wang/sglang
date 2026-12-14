# Floodgates 与 LCSH-DFlash2 验收进度

**原生服务验收中，Stage 2 未启动。** 旧版 Floodgates 绕开了 SGLang 目标和调度，所有历史 fg-plain、fg-fixed、fg-cost 数字以及跨时钟比值均已作废。旧版 CSV 与 record.md 只留作审计存档，不能用于主表、验收或加速比。

当前验收使用同一物理 UUID 上经 SGLang /generate 获得的 HTTP 流式结果。官方实现单列，仅核对算法和耗时分解。真实 2048 token 前缀、MATH-500 与 HumanEval 各测五个 batch 和两种解码。精确同分单列，非零首差保留 1% 与 1 BF16 ULP 上限。10:23 北京时间旧派工已停止。

昨夜 00:35:30 至 05:11:20 共 1,656 轮双机快照，无合格卡，未派工。监控提前消失，未留下退出码。09:43 重启后 A12 八卡均执行过任务，56 次共同快照后为换版本正常停止。09:55:47 新版监控启动，09:56:10 再派出八组。两机每 10 秒同时检查 16 卡，监控只派 Stage 1。

## 原生服务 Stage 1

12 月 14 日 10:54 北京时间，实验提交 `621f004f1`。[已完成方法的逐项汇总](stage1-native-621f004f1.csv) 包含 43 行。**以下均为阶段测量，尚未通过整组门禁。** A12 为 A100-SXM4-80GB，物理 UUID 显示前八位，完整值见 CSV。G 为 Greedy，S 为 Sampling。表中 tok/s 按整批对齐窗口的 token 总数除以总秒数，倍率只用同卡、同输入的 SGLang 服务。短样本和对齐样本分开汇总。

### 七集短样本，B1

每个方法 8 请求，MT-Bench 含两轮。长度按解码 token 除以活跃行周期。原始接受率在截断前统计。未决包含非豁免差异超限或证据缺失，精确同分单列。

|模型|模式|调度|UUID|AR tok/s|FG tok/s|倍率|长度|接受率 %|同分|非零近并列|可比位置|未决|
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Huginn-3.5B|G|Cost|70859fd0|13.09|29.13|2.23×|2.38|28.3|0|0|170|0|
|Ouro-1.4B-Thinking|G|Cost|0018860f|77.31|230.34|2.98×|3.76|43.0|1|1|162|0|
|Ouro-2.6B-Thinking|G|Cost|5a664f81|40.01|135.20|3.38×|4.18|50.3|0|0|192|0|
|Raven-Llama-3.2|G|Cost|c078abcf|35.28|75.14|2.13×|2.52|28.9|0|0|192|0|
|Huginn-3.5B|G|Fixed|70859fd0|13.09|28.60|2.18×|2.38|12.1|0|0|170|0|
|Ouro-1.4B-Thinking|G|Fixed|0018860f|77.31|225.77|2.92×|3.76|37.5|1|1|162|0|
|Ouro-2.6B-Thinking|G|Fixed|5a664f81|40.01|136.16|3.40×|4.18|44.9|0|0|192|0|
|Raven-Llama-3.2|G|Fixed|c078abcf|35.28|74.29|2.11×|2.59|15.3|1|0|171|0|

### Ouro-2.6B-Thinking 代表集，每组 3 次

2K 为 e38 的四条原始 2048 token 前缀，取前 B 行或循环复用。官方仅核对接受统计，B1 Fixed Sampling 用官方原生实现，多行 Sampling 和 B1 Cost Sampling 用官方批引擎外接官方采样算子。末两列是 SGLang 每次请求组内平均周期耗时的中位数，单位 ms。

|模式|调度|B|输入|UUID|AR tok/s|FG tok/s|倍率|FG 长度|官方长度|FG 接受率 %|官方接受率 %|草拟|验证|
|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|G|Fixed|1|2K|25a02b46|35.37|188.25|5.32×|6.68|6.68|75.0|71.7|6.71|26.55|
|G|Fixed|1|MATH-500|25a02b46|40.95|153.98|3.76×|4.70|4.38|50.0|45.3|5.84|22.68|
|G|Fixed|1|HumanEval|25a02b46|40.70|112.09|2.75×|3.43|3.43|30.4|30.4|5.86|22.73|
|G|Fixed|2|2K|dd758a5b|68.56|367.18|5.36×|6.86|6.86|76.0|76.0|7.32|28.87|
|G|Fixed|2|MATH-500|dd758a5b|82.52|242.07|2.93×|4.31|4.31|42.2|43.6|6.06|23.57|
|G|Fixed|2|HumanEval|dd758a5b|81.95|184.87|2.26×|3.17|3.30|27.2|29.4|6.08|23.65|
|G|Fixed|4|2K|77884f42|121.05|379.63|3.14×|5.69|5.71|59.9|60.4|7.90|31.36|
|G|Fixed|4|MATH-500|77884f42|161.11|473.54|2.94×|4.58|4.58|47.3|47.3|6.35|24.51|
|G|Fixed|4|HumanEval|77884f42|161.09|374.90|2.33×|3.51|3.60|32.2|33.2|6.38|24.64|


### 验收观察

- Greedy 四模型的 Fixed 与 Cost 均完成七集短样本，未发现超过门槛的首差。Raven 的 Fixed 在本提交有一处精确同分，Cost 无首差。
- B1 Fixed 在真实 2K 和 HumanEval 上与官方接受长度相同。MATH-500 为 4.70 对 4.38，偏差约 7.4%，超过 5% 复核线。FG、官方相对 AR 最早分叉的索引分别是 88 和 94，差值均为 0.125。
- B2 HumanEval 的两次计时 AR 在第 2 行索引 43 选择 4420，三次重放均选择 378，重放时这两个词的 logits 均为 22.375。计时请求缺少原始 logits，不能认定为精确同分。B4 官方 Fixed 也有一次未能复现 AR 赢家。接受统计和 Greedy 验收分开报告。
- 初版 c8be1dd55 连接到原生配置时失败，已修复。d128e16d8 的 Raven LoopSpec 和 LCS 各 2/170 精确同分仅用于历史审计。不同提交不拼接。

## 主表口径

**12 月 14 日修订**　只有 MATH-500 和 HumanEval 测五档 B，AIME25 与其余四集仅 B=1。旧 AIME25 批量记录只用于追溯前检。A12 和 A13 都已双向验证共享 NFS 目录 `/homes/ruoxi07/local/lcs/data_for_paper`。正式产物按代码 SHA 分目录，包含组内原始 JSON、设备绑定、日志、主表状态、汇总 CSV 和 RESULTS.md。Git 中保留轻量汇总，分支仅为 loopspec-test。

[120 组状态 CSV](matrix-status.csv) 是计划账本。实际完成 0/120，未生成主表实测 CSV。两种 Floodgates 调度分列，共 660 个模型、数据集、B、模式与方法的组合。尾批保留并按实际行数单列。每组的 AR 及全部方法绑定同机、同物理 UUID、同提交、同一输入及环境。常规 BF16，Greedy T=0、k=1，Sampling T=1、p=0.7。正式测量计划每次生成最多 128 个 token，计入 prefill 首 token，遇 EOS 停止。

- accept_length = emit_per_row = decode_tokens / active_row_cycles。输出按 EOS 与预算截断，排除 prefill 首 token，包含 correction 或 bonus。accepted_draft_tokens 另记原始接受数，accept_rate 分母为送验草稿数。LoopSpec 使用 worker 的 tested，LCS 使用实际宽度，DFlash2 使用每次 7 个提议槽。AR 的接受率留空。
- verify_cycles 是整批验证次数。active_row_cycles 是每轮实际活跃行数之和。服务端未暴露全局批次数时留空。prefill、decode、E2E 秒数和 token 数分别保留。
- whole_decode_tok_s 从所有请求收到首个输出到最后完成，扣除窗口开始时已产出的 token。unaligned_decode_tok_s 从最早首 token 到最后完成，使用全部 decode 输出。live_B_tok_s 在所有 B 行仍活跃的窗口计数，结束于第一行完成。离线引擎以 prefill 完成为统一起点。
- SGLang 方法统一使用 http-stream，官方使用 official-engine，后者不计算相对 SGLang AR 的比值。Floodgates 按请求记录 CUDA 事件，按服务内唯一 cycle 去重计算 draft_ms、verify_ms，ms_per_cycle 使用未截断解码窗口。官方分解基于原生校准。B>1 Sampling 与 B1 Cost Sampling 为官方批量引擎接官方采样算子的扩展参考。
