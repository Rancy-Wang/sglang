# 五模型主表 · max_new_tokens=2048

## 首批启动核验

运行提交 `d10137c0ea0ea5743f51e4e85d2ecda45e2b0571`。正式结果独立保存在 `/homes/ruoxi07/local/lcs/data_for_paper/max2048/d10137c0ea0ea5743f51e4e85d2ecda45e2b0571/`。以下为时间点快照。NFS 上的 `heartbeat-a12.json`、`heartbeat-a13.json` 反映当前活动进程，`matrix-status.csv` 与 `method-points.csv` 记录分段状态，`main-summary.csv` 只纳入已结算结果。

两机控制器通过共享 NFS 的原子绑定文件分配工作。A12 0–7 共 8 张 A100-SXM4-80GB 首批均已预热并运行 AIME25 B=1 的正式 AR。A13 1–7 有外部计算进程，控制器在线等待，0 号卡排除。A12 显存上限 4 MiB，A13 上限 32 MiB，另需利用率 0、compute-apps 空和 pmon 空。竞争时仅停止当前服务并隔离未经守卫确认的输出。续跑须使用原主机与 UUID。

## 正式任务口径

- 150 个逻辑组，190 个整批与尾批分段，722 个方法分段，共 449920 条计划请求。两款 Ouro 各 5 种方法，Huginn、Raven、Dory 各 3 种。所有模型排除 Floodgates。七个数据集全部使用原始测试集。
- 先派 AIME25、MT-Bench、HumanEval、MATH-500、MBPP、GSM8K。六集全部处理后才派 BBH。每个模型每种模式 BBH 拆成 16 个互斥片，故实际派发 300 单元、1292 方法点。缺片时不计算 BBH 全集速度，完整后用总 whole_decode_tokens 除以总 decode_s。每片保留同卡 AR 和候选方法的配对记录。
- Greedy 用 T=0、k=1、p=1，Sampling 用 T=1、k=-1、p=0.7。BF16 高速，HTTP /generate SSE。预热 32 忽略 EOS，正式按模型停止符或长度结束。MT-Bench 同组共享 AR 的第一轮回答，仅 Huginn 第二轮使用 min(2048, max(1, 4096 − prompt_len − 16))。B=8/16 的余 4 条独立计时。回退、容量不足或 OOM 不进入正常倍率。
- whole_decode_tok_s 在整批最后一个首 token 到达后计至整批结束。live_B_tok_s 仅计全 B 活跃区间。accept_length 为 decode_tokens / active_row_cycles，正式报告同时保留 prefill、decode、E2E、接受与验证计数、Greedy 首差和停止位置审计。Sampling 核对逐请求协议。

## 启动前实机门禁

A12 共 8/8 通过。下表只表示独立的 Ouro-2.6B LCSH B=16 容量探测，两模式均用 MATH-500 最长的 16 条输入，强制生成到 2048。其余 6 项为短验收。详细数值见 [launch-gates.csv](launch-gates.csv)。所有探测均排除在正式汇总之外。

| 模式 | A12 GPU | 输出 token | 峰值并发 | 回退 | whole tok/s | live B tok/s | accept_length |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 0 | 32768 | 16 | 0 | 1270.09 | 1404.44 | 5.078 |
| Sampling | 1 | 32768 | 16 | 0 | 1073.11 | 1253.97 | 4.646 |

## 首批 AIME25 B=1 的 AR 请求

2026-12-20T16:22:48+00:00 的守卫确认快照中，共有 27 条已发布请求，完整方法分段 0/722。表内吞吐只取各卡第一条已发布请求。尚无可报告的配对倍率。破折号表示采集快照时守卫确认目录尚无已发布文件。具体绑定和计时见 [launch-status.csv](launch-status.csv)。

| A12 卡 | 组 | 已发布 | 首条输出 token | 首条 whole tok/s | 首条回退 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | ouro26-greedy-AIME25-b1 | 2/30 | 1782 | 43.59 | 0 |
| 1 | ouro26-sampling-AIME25-b1 | 2/30 | 2048 | 42.91 | 0 |
| 2 | ouro14-greedy-AIME25-b1 | 6/30 | 2048 | 82.57 | 0 |
| 3 | ouro14-sampling-AIME25-b1 | 6/30 | 2048 | 81.36 | 0 |
| 4 | huginn-greedy-AIME25-b1 | 0/30 | — | — | — |
| 5 | huginn-sampling-AIME25-b1 | 0/30 | — | — | — |
| 6 | raven-greedy-AIME25-b1 | 4/30 | 2048 | 35.15 | 0 |
| 7 | raven-sampling-AIME25-b1 | 7/30 | 845 | 35.99 | 0 |

两条 Huginn 首请求均已返回 2048 token、零回退，快照时尚在 pending，未计入已发布数。首批八个服务均在运行。尚未开始的组按同一协议自动接续，A13 的派发时间取决于外部任务释放。
