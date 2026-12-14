# Floodgates 与 LCSH-DFlash2 验收进度

**原生服务重构中，Stage 2 未启动。** 旧版 Floodgates 绕开了 SGLang 目标和调度，所有历史 fg-plain、fg-fixed、fg-cost 数字以及跨时钟比值均已作废。旧版 CSV 与 record.md 只留作审计存档，不能用于主表、验收或加速比。

当前验收使用同一物理 UUID 上经 SGLang /generate 获得的 HTTP 流式结果。官方实现单列，仅核对算法和耗时分解。真实 2048 token 前缀、MATH-500 与 HumanEval 各测五个 batch 和两种解码。精确同分单列，非零首差保留 1% 与 1 BF16 ULP 上限。10:23 北京时间旧派工已停止。

昨夜 00:35:30 至 05:11:20 共 1,656 轮双机快照，无合格卡，未派工。监控提前消失，未留下退出码。09:43 重启后 A12 八卡均执行过任务，56 次共同快照后为换版本正常停止。09:55:47 新版监控启动，09:56:10 再派出八组。两机每 10 秒同时检查 16 卡，监控只派 Stage 1。

## 原生服务 Stage 1

12 月 14 日 10:38 北京时间，提交 `c8be1dd55`。四模型适配器严格匹配，A12、A13 的 36,416 条输入和 4 条真实 2048 token 前缀通过审计。官方采样算子 CPU 对照通过。A12 已领八张 A100，先做全深度 AR 和独立非计时重放，A13 继续联查。

|A12 卡号|物理 UUID 前八位|Greedy 组|
|---:|---|---|
|0|5a664f81|Ouro-2.6B 对齐 B1|
|1|c078abcf|Ouro-2.6B 七集冒烟|
|2|70859fd0|Raven 七集冒烟|
|3|39c78864|Ouro-1.4B 七集冒烟|
|4|25a02b46|Huginn 七集冒烟|
|5|77884f42|Ouro-2.6B 对齐 B8|
|6|0018860f|Ouro-2.6B 对齐 B2|
|7|dd758a5b|Ouro-2.6B 对齐 B4|

四模型在 c8be1dd55 的 Greedy 冒烟均通过 AR 预检。Floodgates 尚未进入首个请求，启动时通用通信配置误将适配器当作独立模型。该版不得用于验收，正在修复并按新提交重新配对。

只读历史复核显示，d128e16d8 的 Raven LoopSpec 和 LCS 各有 2/170 个精确同分，非零首差都为 0，停止一致。新提交独立验收。

## 主表口径

**12 月 14 日修订**　只有 MATH-500 和 HumanEval 测五档 B，AIME25 与其余四集仅 B=1。旧 AIME25 批量记录只用于追溯前检。A12 和 A13 都已双向验证共享 NFS 目录 `/homes/ruoxi07/local/lcs/data_for_paper`。正式产物按代码 SHA 分目录，包含组内原始 JSON、设备绑定、日志、主表状态、汇总 CSV 和 RESULTS.md。Git 中保留轻量汇总，分支仅为 loopspec-test。

[120 组状态 CSV](matrix-status.csv) 是计划账本。实际完成 0/120，未生成主表实测 CSV。两种 Floodgates 调度分列，共 660 个模型、数据集、B、模式与方法的组合。尾批保留并按实际行数单列。每组的 AR 及全部方法绑定同机、同物理 UUID、同提交、同一输入及环境。常规 BF16，Greedy T=0、k=1，Sampling T=1、p=0.7。正式测量计划每次生成最多 128 个 token，计入 prefill 首 token，遇 EOS 停止。

- accept_length = emit_per_row = decode_tokens / active_row_cycles。输出按 EOS 与预算截断，排除 prefill 首 token，包含 correction 或 bonus。accepted_draft_tokens 另记原始接受数，accept_rate 分母为送验草稿数。LoopSpec 使用 worker 的 tested，LCS 使用实际宽度，DFlash2 使用每次 7 个提议槽。AR 的接受率留空。
- verify_cycles 是整批验证次数。active_row_cycles 是每轮实际活跃行数之和。服务端未暴露全局批次数时留空。prefill、decode、E2E 秒数和 token 数分别保留。
- whole_decode_tok_s 从所有请求收到首个输出到最后完成，扣除窗口开始时已产出的 token。unaligned_decode_tok_s 从最早首 token 到最后完成，使用全部 decode 输出。live_B_tok_s 在所有 B 行仍活跃的窗口计数，结束于第一行完成。离线引擎以 prefill 完成为统一起点。
- SGLang 方法统一使用 http-stream，官方使用 official-engine，后者不计算相对 SGLang AR 的比值。Floodgates 按请求记录 CUDA 事件，按服务内唯一 cycle 去重计算 draft_ms、verify_ms，ms_per_cycle 使用未截断解码窗口。官方分解基于原生校准。B>1 Sampling 与 B1 Cost Sampling 为官方批量引擎接官方采样算子的扩展参考。
