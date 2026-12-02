# 三模型六方法收尾记录

## 身份与预算
- 用户指定 A12；复用 X5 session 55991 → A12 session 4900。
- 本地基线 ad5e92f8154692182617dbbc392a8348cc88603a，分支 loopspec-test。
- 前序累计轮次未包含于交接；不将未知历史清零。用户于本次聊天明确授权「忽略预算的限制」，取消本次收尾的十轮上限。以下以 continuation-c1 起记录接手后的候选。
- 禁止干预存活训练/评测；GPU 4/5/7 禁用。GPU 6 已出现其他用户任务，同样不使用。
- 原始目录 /homes/ruoxi07/experiments/three-models-6methods-20261202；四个受保护依赖目录只读。
- Huginn v3 自然结束，FINAL VAL std_tau=1.785 / pfx_tail=0.531，checkpoint 已保存。
- 原 Raven PID 2472095 自行报错退出，原始日志 logs/bench_raven.log；Phase A 缓存完整保存。
- Huginn 原评测 PID 2483628 / GPU 0 正在运行，等待自然结束，不修改其文件。

## 修改前六项计划
1. 目的：修复 LCS_v2 Q_VER=8 与默认 d_head=3 所需 G=10 不相容的调用错误。
2. 步骤：记录原始脚本快照和 hash，仅将两个 LCS_v2 调用显式设 d_head=4，使 G=8；通过 Git 同步独立源码目录，复用既有 Phase A 缓存。
3. 范围：scripts/bench_r32_6methods.py 的 gate 与 full matrix 两个调用；不改任何原始脚本、依赖、模型、checkpoint、gate 断言或其他方法。
4. 成功标准：现有 gate 完成，Raven 9 行与 Huginn 7 行各含六方法；OOM 如实记录；逐点 parity 未测试的不能称通过。无性能提升阈值。
5. 风险：d_head 决定草拟分组，影响 LCS 性能，必须标注；其他潜在 gate/内存错误保留原始失败证据。
6. 验证：本地 compile 与原始脚本差异审核；loopspec-test commit/push，在 A12 独立 worktree pull；每次 launch 前检查 GPU 0 MiB、内存/进程/端口；先复跑已退出 Raven，Huginn 自行退出后若同错再复用该候选。解码吞吐不冒称含 prefill 的 E2E。

## continuation-c1（开始）
- 原始脚本 SHA256: 8d81c7d27bc1a1d52dd298977740be5f82e798c3737e988261e2adc945b40956
- 错误: p12_hybrid_v2_r32.py:871 AssertionError (8, 10)。
- d_head=4 对应 group_loops=[4]*8，保持 target 32 次循环与 Q_VER=8。
- d_tail、share_mode 和所有其他参数沿用原调用默认值；fixed_tail=0。
- GPU 验证待执行。
- c1 本地 compile/diff 通过；提交 61f4052afa2a8edf7ea0014030a173cba1b8d4cb 已 push，A12 独立 source worktree 同 SHA。
- Raven c1 GPU 1 / PID 2492369，复用 Phase A，退出码 1：通过 Floodgate/LCS gate 后，Hybrid 调用不存在的 p12._r32_store_ver_spec_kernel。

## continuation-c2（开始）
- 目的：修复 Hybrid verify-pipe 与只读 p12 依赖的接口不匹配。
- 步骤与范围：仅本任务 benchmark 副本，将不存在的 KV store kernel 替换为 p12 原实现的四次分片 copy_；prelude 用同样的按 g-1 槽位 copy_，避免长度为 1 的索引张量在 B>1 时越界与 contiguous 后仍使用原 stride；Huginn freqs 按 token 维切片。
- 成功标准与验证：仍为原 gate 断言和完整矩阵，先本地 compile/diff，再原 GPU 从缓存重跑；失败保留独立 c2 日志。
- 风险：KV 槽位错位直接影响 target parity，因此不得放宽 gate；使用 p12 的同一内存布局作对照。
- 不修改任何受保护依赖与运行中的原 Huginn 脚本。
- c2 提交 0ca7ef9b59b142ae37011197b56757f3bce830b6；Raven PID 2495933 在所有现有 gate 通过后，B=4 Hybrid 发生 CUBLAS_STATUS_EXECUTION_FAILED，退出码 1，日志 bench_raven_c2.log。
- 原 Huginn PID 2483628 自行退出码 1，同 Q_VER/G 错误；缓存完整。随后 GPU 0 运行 c2，日志 bench_huginn_c2.log。

## continuation-c3（开始）
- 目的：修复 Hybrid 调用 p12 kernel 时的确定性越界；p12._gpu_init_ver_tm_kernel 无条件写 40 列，merge kernel 无条件读 16 个 spec KV 槽。
- 步骤/范围：只扩大 Hybrid tm_u 末维 28→40、spec_k/spec_v 与 zero_spec_k/zero_spec_v 槽位 8→16；其他方法不变。
- 成功标准：原 gate 不变，B>1 与完整矩阵完成；无性能门槛。
- 风险：历史 c2 gate 所在运行含越界，不能据其数值下结论；必须完整重跑 Phase B。
- 验证：本地 compile/diff；等待当前 Huginn c2 自然退出后再 pull，GPU 0 MiB 后从 Phase A 缓存复跑。
- c3 提交 830c0e88faadd9bf3d5f80dcea38bafa59423c4a；本地 compile/diff 通过，A12 source worktree 同 SHA。
- Huginn c2 自然退出码 0，但结果因已确认缓冲区越界作废，原 JSON 另存 huginn_6methods.c2-invalid-buffer.json。
- c3 Raven GPU 1 / logs/bench_raven_c3.log、Huginn GPU 0 / PID 2506234 / logs/bench_huginn_c3.log；均从 Phase A 缓存复跑，最终退出码均为 0。
- 三模型矩阵精确匹配：7/9/7 行 × 6 方法，132 项数值 + 6 项 OOM，无 missing；Phase A 对应方法与缓存逐项完全一致。
- 6 OOM 均为 Huginn 的 2048/B8 和 4096/B4，方法 Floodgate/LCS/Hybrid。
- GPU 最终检查时间 2026-12-02T17:53:30+08:00，0/1/2/3/6 均 0 MiB，交接训练/评测和本次重跑进程均已退出，未发送终止信号。
- 原 benchmark SHA256 与接手时相同；四个受保护目录源码未编辑。正式 loopspec 分支未晋升。
- 环境实查 torch=2.8.0+cu128 / transformers=4.57.1 / triton=3.4.0 / sglang=0.5.5；sglang.__file__ 位于该 conda 环境的 site-packages。本任务是独立脚本评测，不是 SGLang v0.5.22 验收。
- 完整结果、gate 限制、指标口径和失败候选说明见 report.md；源结果 hash 与 GPU 快照见 evidence/completion-audit.json。

## 最终状态
- 下述完成状态为 c3 快照；用户随后明确指定完整 LCS_v2_M8_Fair 参数，继续 c4 复测，以新结果替代对应报告。
- 运行与全量汇总完成；OOM 及未覆盖的逐点正确性检查如实保留。
- Ouro Floodgate p0 63/64，不能称全矩阵无损通过；Raven/Huginn 现有 2k/B1 gates 64/64。
- 保留 X5/A12 持久会话；没有停止其他任务。

## 初步数据审计
- Ouro Floodgate gate p0=63/64、p1=64/64，原脚本显式放行 (index=26, AR=4, FG=3)；不称全量正确性通过。
- 所有 full matrix 没有逐行 token parity 记录；Raven/Huginn gate 在 2k/B1/64 token，仅 Hybrid 4k 测速度未测 parity。
- LoopSpec R32 gamma 是 recurrence 归一化吞吐，不是统一每 verifier 接受长度。
- Floodgate/Hybrid accept_rate 分母为检查至首个拒绝的候选次数，不是全部产生的 draft 数。
- 本任务使用历史 prompt token 序列，未新应用 Thinking chat template；gen_len=128 为脚本阈值，部分循环以 batch 累计 token 判停并可能超额。

## continuation-c4：完整 Fair 参数（开始）
1. 目的：响应用户监控同步中的明确参数要求，将 LCS_v2 对齐 p12 LCS_v2_M8_Fair。c3 只显式 d_head=4，仍用默认 d_tail=2/share_all 和大批量 QUEST，不能等同 Fair。
2. 步骤：归档 c3 结果；两处调用显式 Q_VER=8,d_head=4,d_tail=4,use_quest=False,top_p=12,share_mode="none",full_check_groups=1,fast_coda=True,adaptive_tail=False,fixed_tail=0；同步并复用 Phase A 缓存重跑。
3. 范围：版本化 scripts/bench_r32_6methods.py 的两个 LCS 调用和 row use_quest 配置标记。Ouro、其他方法实现、原始脚本和受保护目录源码不变。
4. 标准：原 gate 不放宽，Raven 9/Huginn 7 配置完整，每配置六方法或明确 OOM；更新报告与原始 JSON。
5. 风险：Fair 参数改变速度、内存及大批量行为，因此不能沿用 c3 排名，也不混合新旧 Phase B 数值。
6. 验证：本地 compile/diff；loopspec-test commit/push/pull；A12 GPU 1/0 启动前确认 0 MiB，复查内存/进程/端口；全矩阵完成后核验日志退出码、缓存 hash、GPU 释放。
- 原 Huginn PID 2483628 已自然退出，当前无本任务 GPU 进程；不重启或中断任何存活任务。
- 保留用户取消轮次预算上限的授权，继续编号 c4，不重置任务历史。
- c4 提交 165e36a50146ed4bcad13ca7a870c4cd0aa0a6e7，本地 compile/diff 通过，push/pull 后远端 HEAD 一致。
- Raven PID 2519910 / GPU 1、Huginn PID 2519997 / GPU 0，分别 logs/bench_raven_c4.log 与 logs/bench_huginn_c4.log，最终退出码均 0；两个 LCS gate 均 64/64。
- 结果仍为 23 配置、138 项：132 项数值与 6 项 OOM，无缺失；所有 R32 row.use_quest=False；三份 Phase A hash 不变且方法数据逐项一致。
- 最新排名：Ouro Hybrid 7/7；Raven LCS 8/9、Hybrid 1/9；Huginn LCS 3/7、Hybrid 2/7、LoopCache 2/7。旧 c3 结果及排名保留为历史，不混合。
- 2026-12-02T18:08:29+08:00，GPU 0/1/2/3/6 均 0 MiB，本轮进程已自然退出；未操作 4/5/7。
- 当前报告与 evidence/{raven,huginn}_6methods.json 已更新到 c4；最新审计为 evidence/completion-audit-c4.json，旧 completion-audit.json 为 c3 历史。
