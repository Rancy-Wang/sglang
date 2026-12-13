# 四模型对齐进度

Stage 0 数据和权重清单见 [record.md](record.md)。四个 target 均找到匹配的 Floodgates drafter。未启动 Stage 2。空白表示未测，不计为零。

|模型|AR、LoopSpec、LCS|Floodgates|Pure DFlash2、LCSH-DFlash2|
|---|---|---|---|
|Ouro-2.6B-Thinking|未测|待验证|待验证|
|Ouro-1.4B-Thinking|未测|待验证|pending DFlash2 training|
|Huginn-3.5B|未测|待验证|不在范围|
|Raven-Llama-3.2|未测|待验证|不在范围|

4×(5+2×5)×2 = 120 个同机同 UUID 组。AIME25 和 HumanEval 测五档 B，其余测 B1。Greedy T=0、k=1，Sampling T=1、p=0.7。verify_cycles 是批次验证调用数，active_row_cycles 是各轮实际活跃行之和。accept_length = emit_per_row = 实际 decode 输出数 / active_row_cycles，排除 prefill 首 token，含补采或 bonus，按 EOS 和长度截断。accepted_draft_tokens 另记验证器原始接受数，accept_rate 的分母是实际送验的 draft 槽位。整批吞吐使用整批全部有效 decode 输出和完成全批的时间，满 B 吞吐单独保留全部 B 行仍活跃期间的分子和分母。未暴露的计数不得反推。
