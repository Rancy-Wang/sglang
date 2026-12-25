# Ouro LoopCache auto · 2048 Greedy

运行时 `036086449b4e8cc917f63ec78fc726b1868d28ec`。已结算 4/28 单元、16/72 方法段，完整配对 6/36 段。
归档 `/homes/ruoxi07/local/lcs/data_for_paper/max2048/loopcache-auto-036086449b4e8cc917f63ec78fc726b1868d28ec`。冻结输入来自 d10137c0ea0ea5743f51e4e85d2ecda45e2b0571。仅六集，排除 BBH。仅支持 Greedy，Sampling 不适用。
每段在同一物理 UUID 依次测 AR、auto。MT-Bench 第二轮复用同卡 AR 历史。tail 独立，批量为 4。
吞吐为对齐整批 token 总数除以 decode 总秒数。活跃行、计数、时间与 UUID 见 main-summary.csv。
γ 为 decode tokens / 活跃请求 tick，深度折算为 4γ。1+3 表示该段实际使用过两挡，分挡 tick 和晋级请求数见 CSV。
已核验配对的首差 521，停止差异 274，回退 0。
高速差异按请求保留在 audit.json，严格核验另见 gate-audit.csv。

|模型|数据集|B|分段|实际 B|机器与卡|挡位|AR tok/s|auto tok/s|倍率|γ|4γ|首差|停差|
|---|---|---:|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| ouro14 | AIME25 | 1 | full | 1 | a11:5 | 1 | 81.23 | 160.87 | 1.980 | 0.805 | 3.222 | 30 | 0 |
| ouro14 | HumanEval | 4 | full | 4 | a13:5 | 1+3 | 257.89 | 354.44 | 1.374 | 0.547 | 2.187 | 164 | 88 |
| ouro14 | HumanEval | 8 | full | 8 | a11:7 | 1+3 | 439.29 | 520.04 | 1.184 | 0.548 | 2.193 | 159 | 92 |
| ouro14 | HumanEval | 8 | tail | 4 | a11:7 | 1+3 | 241.68 | 351.78 | 1.456 | 0.554 | 2.217 | 4 | 2 |
| ouro14 | HumanEval | 16 | full | 16 | a11:4 | 1+3 | 701.28 | 665.90 | 0.950 | 0.547 | 2.187 | 160 | 90 |
| ouro14 | HumanEval | 16 | tail | 4 | a11:4 | 1+3 | 232.46 | 321.84 | 1.384 | 0.534 | 2.136 | 4 | 2 |
