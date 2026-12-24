# 五模型主表 · max_new_tokens=2048

## 2026-12-24 六集结算

**140/140 个单元已结算，684 个方法段中 672 个有有效实测。** 运行提交 `d10137c0ea0ea5743f51e4e85d2ecda45e2b0571`，结算 driver `1658d87b9e`。最后一次自动导出于 23:40:45 UTC+8 完成，Track A 控制器已正常退出。所有有效方法段共 198,566 个请求，均为 HTTP SSE、零回退。方法点的整批速度与本段同机同卡 AR 配对。

| 模型 | 已结算单元 | 有效方法段 / 计划 | 未取得有效读数 |
|---|---:|---:|---|
| Ouro-2.6B-Thinking | 28 | 180/180 | 无 |
| Ouro-1.4B-Thinking | 28 | 180/180 | 无 |
| Huginn-3.5B | 28 | 96/108 | 4 个 AR 容量不足，8 个对应方法缺 AR |
| Raven-Llama-3.2 | 28 | 108/108 | 无 |
| Dory 1.0-4B | 28 | 108/108 | 无 |

Huginn 的容量限制发生在 MATH-500 和 HumanEval 的 B=16 整批，两种解码模式均受影响。对应 LoopSpec 和 LCS 不计算倍率，独立的 B=4 尾批按实际结果报告。六集覆盖 AIME25、MT-Bench、HumanEval、MATH-500、MBPP 和 GSM8K。BBH 全部 160 个分片已排除，其中 12 个历史结算片未计入以上结果。

[调度状态](matrix-status.csv) · [同卡方法汇总](main-summary.csv) · [排除清单](excluded-units.csv) · [现场记录](record.md)

### 最后结算的 Dory MATH-500 Sampling B=16

所有行在 A12 的 `GPU-70859fd0-1839-71a2-2ad4-76f495f0d055` 上完成。496 条整批和 4 条尾批分别配对，逐方法核验请求 ID、输入、计时、采样参数、停止原因与 raw 哈希。

| 分段 | 方法 | 整批 tok/s | 活跃 tok/s | accept_length | 整批倍率 |
|---|---|---:|---:|---:|---:|
| B=16 | AR | 365.81 | 443.32 | 1.000 | 1.000× |
| B=16 | LoopSpec | 342.39 | 416.20 | 0.847 | 0.936× |
| B=16 | LCS | 636.64 | 812.05 | 3.496 | 1.740× |
| 尾批 B=4 | AR | 103.34 | 120.86 | 1.000 | 1.000× |
| 尾批 B=4 | LoopSpec | 149.22 | 174.35 | 0.839 | 1.444× |
| 尾批 B=4 | LCS | 227.71 | 257.29 | 3.437 | 2.204× |

## 历史首批启动核验

正式结果保存在 `/homes/ruoxi07/local/lcs/data_for_paper/max2048/d10137c0ea0ea5743f51e4e85d2ecda45e2b0571/`。以下保留最初七集方案和首批数据，当前范围与结算数以上方六集表和 NFS 的 `status.json` 为准。旧主机心跳仅记录各自主控退出前的最后一次巡检。

两机控制器通过共享 NFS 的原子绑定文件分配工作。A12 0–7 共 8 张 A100-SXM4-80GB 首批均已预热并运行 AIME25 B=1 的正式 AR。A13 1–7 有外部计算进程，控制器在线等待，0 号卡排除。A12 显存上限 4 MiB，A13 上限 32 MiB，另需利用率 0、compute-apps 空和 pmon 空。竞争时仅停止当前服务并隔离未经守卫确认的输出。续跑须使用原主机与 UUID。

## 最初七集方案（已于 12 月 24 日取消 BBH）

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
