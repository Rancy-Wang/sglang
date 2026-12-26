## 接手记录 · 2026-12-26

实验分支 `loopspec-test`，起点 `10fe6af4263426f2b5380a72210154bf457bcf23`，官方只读参考 `41aa710ed7c9ce908cffa03597be5d1df19d7b56`。独立任务，未发现同名历史记录。未授权晋升。候选 1/10，进行中。

用户限定 A12/A13，经 X5 (ruoxi，35185) 跳转至 ruoxi07 的 A12 (2725)、A13 (89115)。排除 A10/A11、A12:1、A13:0。04:02:07 UTC 三检 A12 无空卡，A13:3/4 已有计算进程，6/7 分别 11/12 MiB、0% 且无进程。两机 home 同一 NFS，主仓库 ddtree 保持原样。使用独立 Git 工作树，按 loopspec-test 精确 SHA 锁定，保留旧工作树。每次调度核对两机 GPU UUID、util、compute-apps、pmon、内存、swap、进程和端口。A13 <32 MiB、A12 <4 MiB。模型在 /homes/ruoxi07/models，环境为 /homes/ruoxi07/experiments/loopspec/2026-12-04-ouro-dflash2-b8-full/venv，CUDA 使用 tp2-20261106/environment 下 compat 和 cuda13/nvidia/cu13。

### 修改前计划与第 1/10 轮假设
原始日志目录 /homes/ruoxi07/experiments/loopspec/2026-12-26-lcsh-opt4-ablation/。

1. 依据 A13 上 2026-12-26-dory-lcsh-profile-agy 的 microbench、profile_results、trace_summary、paper_baseline 检验 tile、早期 pivot 与 target 排序开销，保持原默认值。无新 profiling 和 bank 改写。
2. 放行私有 4 阶段 DFlash2 W7，增加可选 Phase 0 残差 root 与 Phase 1 耦合，切换大批次 R9 group4，独立算末行 append 的 draft q。对 4b 做 FP32 等价性检验，不能证明则禁用。
3. 限于 srt/speculative/lcs_utils.py、lcs_info.py、必要的 lcs_worker.py、相关 attention/验证约束以及本目录测试和评测脚本。禁止 LoopCache 改动。
4. 冻结 HumanEval 全部 164 题，Ouro-2.6B-Thinking 4 步与 Dory 4 循环 per_loop、post_kv_repeats=1，onpolicy100k。B=1/2/4/8/16，greedy 与 T=1,p=.7，实际 EOS/stop，最多 2048。每组同卡 AR/LCS/Baseline W8/V1 (2+4a)/V2 (V1+3)/V3 (V1+1)，V4 仅当 4b 通过。输出 CSV/Markdown 吞吐、双基准、AL、周期、reset、宽度、回放和回撤。只观察加速，零回撤，门禁未通过不声称无损。
5. 重点防旧根条件、跨分支复用、proposal 分布错配、私有 KV 越界及 FP32 cutoff 变化。诊断与计时分离。
6. python -m py_compile、unittest，远端隔离环境验证 import、AR、greedy token 与停止、nucleus 位级、残差和统计分布，预热后同卡单次全量配对，分别统计输入输出、prefill、decode、E2E，附首差和失败记录。

### 1/10 验证及 2/10 修改前

本地候选未提交。py_compile=0，uv run --offline --no-project --with torch --with ruff python test_opt4.py -v 退出 1。W7、tile、early pivot、同 token 换边强制 reset、拒绝与残差统计以及 4a 完整输出逐位相等均通过。4b 对照测试错误假设 16 维均匀分布的 topk 一定与 sort 不同，实际一致。扩大排查得到反例：CPU Torch 2.15.0、2 threads、seed=1、131072 正态 logits，取 k=65536 的质量 0.842033565，仍有 41467 个 FP32 元素不同。49152 等值 logits、k=34407 支持集也不同。不允许 V4 入队。此结论针对该截断重排方案，并不证明不存在其他等价方法。

2/10 仅修改测试中的反例及编写同一计划的远端门禁、矩阵脚本，保留 4a 精确相等和拒绝采样检验，记录服务器 SHA、同卡标识、日志、吞吐和首差。禁止推送近似 target。

2/10 本地验证通过。uv run --offline --no-project --with torch --with ruff python test_opt4.py -v 退出 0，4/4，含 120000 样本 × 3 组、同 token 换根、判据等号与逐位核对。py_compile=0。共享脚本 dispatch.py 为组内换服务保留双机三检。每模型先运行 B8 gate，逐方法 AR、LCS、Baseline、V1、V2、V3。先比 32 个 greedy ID、stop 及 sampling B1 64 token 的全深 nucleus，额外隔离 CUDA rejection gate。放行后运行 20 个完整同卡组。计数开关 SGLANG_LCSH_COUNTERS 通过固定 D2H 回传 Phase 1 后唯一可能的重置 start=1，统计活跃 verify 行对应的 captured graph。AR 使用服务日志中的 CUDA Graph 样本。按每条请求首末事件区间之和 / active_row_cycles 统计 ms/cycle。

### 2/10 远端与第 3/10 轮修改前

59efa2aa68 同步至 A12/A13 共享独立工作树 /homes/ruoxi07/repo/sglang-lcsh-opt4。r2 两个 gate 的 run.py 均退出 1，collect_d 引入旧 bench 时把 12 月 13 日目录放在 sys.path 第 1 位，导致同名 dispatch 导错。未执行 GPU 检查。3/10 只改 run.py，在引入 bench 前绑定本目录对应的调度模块，复测全部原门禁、无放宽。

### 3/10 远端与第 4/10 轮修改前

9643dd5f09 两模型在 A13:3 正确导入实验工作树和 A100。cuda_gate.py 退出 1，49152、W7、B1 完整输出有逐位差异，未放行矩阵。4/10 检验 CUDA 归约 launch 形状的影响。仅省略末行排序，对 W 行 softmax 和排序，再将 FP32 cumsum 与归一化归约恢复到 W+1 行，最后独立生成 draft q。比较原完整 p 逐位及 support，保留未补形状的诊断，实际服务仍检查 AR nucleus。其余逻辑不变。重新运行本地 CPU 和 GPU 同门禁。

### 4/10 进度与已计划的归档

候选 f38de36f11566311216eb62ee83fa0fa600ada8d，本地 4/4 测试、py_compile=0。A12/A13 独立工作树同 SHA，r4 两机控制器 PID 1756467 / 2484449，调度入口为 ../2026-12-26-paper-motivation-figs/dispatch.py。A13:1 与 A13:3 的隔离 cuda_gate.py 均通过 12 个组合（V=49152/131072，W=7/8，B=1/8/16）。49152 W7 B1 未补形状有 14270 个差异，最大 1.1642e-10，131072 W8 B16 有 1677245 个差异，恢复后均为 0。CUDA 150000 次抽样，p=(.31,.19,.50)，两次经验频率分别为 (.30949,.18871,.50181) 和 (.31076,.18871,.50053)。尚需通过真实服务门禁。

按原计划添加独立的 report.py。它只读每轮每组的 JSON，按 164 题完整性、SHA、卡、模式和首次差异重算汇总，对未完成或失败状态只呈现覆盖率，禁止将短门禁或存量基线数据填作消融值。脚本不改变运行行为。

### 第 4 轮的争用与第 5/10 轮修改前

r4 在 A13 多次出现准入后新增外部 GPU PID，独占检查令我方服务退出（server_exit=-15，runner=1，BlockingIOError）。受影响的证据保存在 interrupted 下，r4-retry1 的双机 PID 1795141、2584321。0a1b1bfd6c 包含汇总脚本，本地 py_compile 与空目录只生成 0/120 的覆盖状态均退出 0。

1. 第 5/10 轮解决易失空卡上反复从第一步开始的问题，仍使用完整功能、分布和配对门禁。
2. 单独为本任务建立双机调度入口。将同一次候选的独立 CUDA、两模型 AR 验证、各方法验证拆成带依赖的作业。仅缺卡或新进程这类有证据的基础设施抢占可自动重排。完成单次请求并通过首末独占检查后才落盘，不跨卡复用性能样本。
3. 仅本目录下调度、run.py、report.py 与相关脚本测试，复用任务二只读 census，候选模型内核不变。
4. 保持两模型、每模型五个 batch、两种模式、六种方法共 120 单元。门禁必须有相同 SHA 的 CUDA 逐位及抽样检验、AR 重复、32 个 greedy ID 与 stop、64 token 上限 nucleus 审计。功能对照在同型号 A100 完成，所有速度严格同 UUID，未完成组不算加速。
5. 防止双机竞领、失效快照、外进程混入，保留入场与失败记录。训练外竞争独立于算法错误，后者禁止自动重试。
6. 本地 py_compile、uv 原有分布测试与隔离队列测试，独立 worktree 固定提交，双端执行调度入口。核验各阶段退出码，达标后才开放 20 个完整配对组。计时与正确性口径保持原计划。

补充现场证据与第 5 轮范围。A13:3 的 r4 Dory AR double greedy diff=[]，decode=248，sampling decode=63，两者零回撤。切到 LCS 的 admit 报 Errno 98，runner=1，ss 显示 26100 有 TIME-WAIT 且无监听者。第 5 轮每次启动使用已核验的不同可用端口，避免串联服务复用旧端口失败。

第 5 轮本地验证。py_compile 退出 0，test_queue_opt.py 两项全过（依赖、SHA、双领、同 UUID 续批、异卡隔离、算法错误不重试），test_opt4.py 4/4，report.py 空目录 0/120，均退出 0。r4 仅剩尚未获准启动服务的 Ouro gate 客户端，切换时撤回此等待进程，保留全部证据。新调度 queue_opt.py r5，异常退出 75 表示外部占卡或失去准入，可重排。仅同 UUID、同主机、同 SHA 已完成的同批记录可续用。功能验证在相同硬件型号上按模型比较，不跨卡计算速度。
