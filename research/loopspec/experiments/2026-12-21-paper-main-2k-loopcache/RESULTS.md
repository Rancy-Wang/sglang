# LoopCache 2K 增量轨启动报告

运行提交 `6945db2eba0464403b360baca9ae793445c5dc0a`，分支 `loopspec-test`。两个模型的短测及 B16 容量门禁已通过。首批正式评测从 Ouro-2.6B-Thinking 的 AIME25 Greedy B=1 开始。下表仅为启动验收，正式单元须在同一 GPU UUID 先做完 AR，再做 LoopCache，核验后才计算倍率。

## 同卡短测

MATH-500 每模型两条 B=1 短请求，上限 48 token。整批速率按两条请求的计时 token 总和除以 decode 秒数总和计算。每个模型的 AR 与 LoopCache 来自同一张卡和同一提交。

| 模型 | 设备 | AR tok/s | LoopCache tok/s | 请求步图回放 | 每步 γ | 等效四圈 γ | 首差 / 停止差 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ouro-2.6B-Thinking | A12 GPU 4 | 47.15 | 123.27 | 110/110 | 0.8545 | 3.4182 | 0 / 0 |
| Ouro-1.4B-Thinking | A13 GPU 2 | 90.03 | 175.56 | 121/121 | 0.7769 | 3.1074 | 0 / 0 |

Ouro-2.6B 的独立容量测试在 A12 GPU 4 强制每条生成 2048 token。16 个 RID 在 worker 的实际合批峰值均为 16。总输出 32768，扣除首 token 后 32752，整批对齐后计时 32721。Decode 用时 100.124 秒，整批 326.80 tok/s，16 路同时活跃时 339.73 tok/s。37852/37852 请求步回放，回退 0。容量探测没有配对长 AR，不报告加速比。

- [逐项门禁明细](launch-gates.csv)包含 GPU UUID、时长、token、核验数与接受数。每步 γ 为 `sum(decode_tokens) / sum(steps)`，包含不发射的请求步。等效四圈 γ 是前者的四倍。两者均按全体请求总量计算，不等同于块验证算法每轮接受长度。
- [冻结输入核对](launch-inputs.csv)覆盖原 `d10137c0ea` 对应两个模型的 14 份数据和 2 份模板。MT-Bench 第二轮由增量轨同卡 AR 第一轮回答构建历史，两个方法复用相同 token 序列。
- 四圈 Ouro、Greedy T=0 / k=1 / p=1、原生 Method 1。正式 SSE 预热 32 token 忽略 EOS，实测上限 2048，保留 stop ID 2。每个正式分段记录 Greedy 首差与停止审计，回退必须为 0。

## 归档与进度口径

`/homes/ruoxi07/local/lcs/data_for_paper/max2048/loopcache-6945db2eba0464403b360baca9ae793445c5dc0a/`

| 文件 | 内容 |
| --- | --- |
| `comparison.csv` | 与原轨并列的 190 行。两轨倍率各用本轨同卡 AR。38 行适用，38 行 Ouro Sampling 标为 N/A (greedy-only)，三款不支持模型共 114 行 N/A |
| `matrix-status.csv`、`method-points.csv` | 60 个同卡单元，含独立尾批、BBH 分片共 136 个物理方法点 |
| `main-summary.csv`、`status.json` | 30 组、38 个逻辑分段、76 个方法段。AIME25、MT-Bench、HumanEval、MATH-500、MBPP、GSM8K 结算后才派 BBH。每模型 BBH 须 16 片覆盖 6511 条，逐片同卡，整体以计时 token 总数除以 decode 总时间 |
| `jobs/`、`services/`、`gates/`、`admission/` | 逐请求原始数据、服务命令与日志、验收、拿锁后实时准入证据 |

A12 仅 0–7，A13 仅 1–7。一个增量单元持续持有原轨的 `locks/<GPU UUID>`。发现外部进程会退出本轨服务并隔离未确认数据。已在 A13 GPU 6 实际触发一次，未计入成绩。原轨仍在运行，原归档只参与冻结输入校验、状态与并列表读取和授权的瞬时设备锁。

## 正式启动快照

2026-12-21 01:24:50（UTC+8）附近，两台增量控制器均已放行。已绑定 2/60 个调度单元，结算 0/76 个方法段，首批均为 AIME25 Greedy B=1。下表的速率仅描述每个模型第一条正式 AR 请求。

| 模型 | 正式设备 | AR 已返回 / 共 | 守卫确认后发布 | 首条输出 | 首条整批 tok/s | 回退 |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| Ouro-2.6B-Thinking | A12 GPU 4 | 4 / 30 | 3 | 1782，正常停止 | 43.64 | 0 |
| Ouro-1.4B-Thinking | A12 GPU 0 | 2 / 30 | 1 | 2048，达到上限 | 82.49 | 0 |

[设备绑定与进程](launch-bindings.csv)和[首批四条已核验的请求](launch-requests.csv)是启动时点的存档。服务返回与写入正式 raw 之间有一次守卫复查，待确认文件不计入已发布数。A13 的 1.4B 门禁 AR 不参与 A12 正式分母。实时进度以独立归档的 `status.json`、`jobs/*/*/*/progress.json` 与各方法的 `raw/` 为准。
