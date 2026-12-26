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

### 第 5/10 轮现场结果与第 6/10 轮修改前

f57a2eb6fd5d2d39cadb9a2161b12b8c5a5e81cd 的 queue_opt.py r5，A12 PID 1821828，A13 PID 2660861，工作树 /homes/ruoxi07/repo/sglang-lcsh-opt4。隔离 CUDA gate A13:6 退出 0，两次 15 万样本拒绝采样与 12 个 logits 形状逐位一致性通过。两个 checkAR-8 在 A13:3、5 退出 0，Greedy 双测 diff=[]，各 63 个 Sampling decode 位置有审计，零回撤。Ouro LCS A13:6 退出 1，lane 6、从 0 起的 19 号输出 AR 为 284、LCS 为 9075，相同前缀，均停在 32。LCS 的 Sampling 63/63 精确。Ouro V1 在 A13:5、V2 在 A13:6 均退出 0，Greedy diff=[]、Sampling 63/63 精确、图回放 12/12。不是吞吐数据。

A13:3 的 Baseline 首次启动被另一个服务占入，主进程提前退出，发现独立会话 SID 2711865 内仍有本次启动的孤儿 scheduler 2733467。已按本用户、工作目录、SID、退出记录清理并确认 GPU 不再有此 PID。旧端口 TIME_WAIT 令队列首次选卡约推迟 47 秒。

1. 第 6/10 轮要定位未优化参照的 Greedy 首差，防止把失败检查当成性能证据，解决中断时遗留子进程与端口等待。原有算法、分布门禁和优化默认值不变。
2. 既有 AR 审计与 LCS_TARGET 采集首差前缀的 top logits，保留每个差异的两个 token、索引与停止。独立保存每个方法每种模式的门禁。先验证全深 AR 可重复，再逐个检查全部方法。分布、回撤、失败进程、Greedy 首差均不可抹掉。
3. 改本目录 run.py、queue_opt.py、report.py 及其隔离测试。进程清理只限本任务新建进程组。尝试可用端口并复核双机准入。
4. 人工限定仍为 20 个组 × 六个方法 × 164 题 × 最多 2048 token。Greedy 导出全量逐 token 与停止诊断，短测或全量任一失败标记 different，绝不发布失败方法的加速比或无损结论。仅通过 Sampling 逐位、频率和 AR 门禁的同卡配对可作 Sampling 性能比较，Greedy 首差未解决不能宣称整体通过。任何运行错误均保持阻断。
5. 检查计数错位、相同前缀与假阳性，避免将不同批次浮点差异直接认定为原因。保持计时与取证分离。
6. py_compile、CPU 原 4 项分布与 tile 测试、队列隔离与失败传播验证、Git 固定新 SHA、三检后重放 CUDA/AR、6 方法独立审计，再按原指标完整检查并生成诊断与合格结果。不中断在途的 r5 有效工作。

第 5 轮补充。Ouro Baseline A13:3 退出 0，Greedy 首差为零，Sampling 63/63 个位置 p 逐位一致，14/14 图回放，12/14 次 Phase 1 重置。V1 与 V2 为 2/12。短门禁不作为 AL 或速度消融。A12:2 于 04:46:58 UTC 准入，随后其他进程入场，04:47:30 退出 75 后重排。未触碰 A12:1 或 A13:0。

第 6 轮本地 py_compile、git diff --check、3 项队列含差异传播测试、4 项分布/存储测试、空目录报告退出 0。AR 复测或概率审计失败一律不允许启动矩阵。Greedy 短测有首差时单元退出码 2，不产生 pass.json。审计完成只写 checked.json，按方法和模式列明各自结论，全量 Greedy 诊断仍有任一差异或短测未过则组也以 2 退出，失败的单元既不作为分子也不作为分母。明确保留首差和停止差异。

### 候选第 6/10 轮在途

第 5 轮其余结果见 [gates-r5.csv](gates-r5.csv)。Dory V2 于 04:50:30 UTC 退出 1，Greedy 两个首差（lane 1 offset 30 为 16925/3330，lane 2 offset 15 为 5048/26812，两侧 32 token）。Sampling 63/63 逐位一致，未判为整体通过。两个模型已有失败，旧调度在本机没有在途服务后分别退休。退出 75 的中断项不视为已完成。

当前新 SHA 4504ba1be6ab68070619081391eb0582352a48ed。新独立检出 /homes/ruoxi07/repo/sglang-lcsh-opt4-r6（A12/A13 共用 NFS），.py 文件均来自 Git。2026-12-26 04:51 UTC 启动 queue_opt.py r6，A12 PID 1889642、A13 PID 2875729，日志 /homes/ruoxi07/experiments/loopspec/2026-12-26-lcsh-opt4-ablation/r6-a12.log、r6-a13.log，心跳 r6/a12.json 与 r6/a13.json。04:51:57 UTC 独立 CUDA 门禁 A13:5 退出 0。后续必须核对实时 PID、心跳与目录再推进，不重复派发。

每轮取证命令在新检出工作区用 CUDA_VISIBLE_DEVICES="" python research/loopspec/experiments/2026-12-26-lcsh-opt4-ablation/report.py "$o/r6" "$o/summary-r6"，o 为上述远端消融目录。将当轮 gates.csv、ablation.md 和 ablation.csv 归档到本目录。短测的图回放率、重置与接受数仅为功能证据。实测主表要求同卡每方法 164 条完整记录。采样基于 T=1、top_p=0.7，停止 ID 为 Ouro [2] 和 Dory [2,11]。尾批按实际题数保留。各方法的首轮服务用 launch.json 核对精确命令、DFlash2-onpolicy100k SHA、开关、主机和 UUID，inputs.json 冻结模板来源、所有题目 token 和停止条件。原始日志与启动参数仅在远端留存。

### 2026-12-26 13:18:30 UTC+8 阶段归档

第 6/10 轮继续运行，实验提交仍为 4504ba1be6。Dory AR A13:6 于 05:04:49 UTC 退出 0，双测无差异，保留两次 Greedy 分数和 63 条 Sampling 审计。A13:4 V2 与 A13:6 Baseline 分别于 05:14:10、05:16:23 UTC 退出 2。各有相同的 2/8 个首差，长度与停止无差异，两个方法全序列互比差异 0/8。相同前缀的 AR top1 与 top2 之差为 0.0318985、0.3146572，两个 LCSH 方法的 top1 和 top2 顺序均颠倒，分差为 0.0413780、0.0318966，首差原始证据的 SHA-256 同为 1ebb4433f1d60d72e1a1fb0119a10cb4d4a341a0922b4ad3c2d3e8fe7439176a。短测没有证据把这两处差异单独归给 Opt 3。相同目标 logits 下，两版 Sampling 均有 63/63 个位置与 PyTorch nucleus 参考逐位一致，未证明整个模型的输出分布与 AR 一致。不得宣布无损或选定版本。

双机 r6 在 05:18:34 UTC 复核 79 份 admission.json，均符合准入限制。A12:0 一次、A12:2 四次、A13:1 十五次、A13:3 十九次、A13:4 四次、A13:5 十五次、A13:6 十九次、A13:7 两次。其时两机共有 74 次退出 75 并保留重排证据。待有持续空闲资源才可能完成完整配对。

本地 [MD](ablation.md) 与 [CSV](ablation.csv) 是明确标注时间的覆盖快照，非最终性能表。远端 report.py 退出 0，生成基础覆盖 0/120；在模型 checked.json 尚未齐备时，程序会将任一非 0/75 状态汇总为模型级 failed，不能用于逐模式解读。快照的 gate 列与标题用同次 [gates.csv](gates.csv) 的逐方法、逐模式实测结论列示。所有性能列仍留空。各模型集齐 checked.json 后按程序的细分判据重新生成，原始证据独立保留。不能把快照中的 short-pass 当成某个全量 batch 的验收结果。后续以队列最新日志为准，不覆盖或重启还在跑的任务。

### 定期跟进方式

云端同名检查 2026-12-26 05:17 UTC 运行后报告无此 Mac 工作区与 SSH 环境，已自行暂停，未派发。为实现原任务的定期汇报，在 Mac 本机已有 Codex heartbeat 目录为本对话 01a2b082 新建独立检查，每 20 分钟检查当前连接、双机心跳与最新真实产物。范围仅为本任务，避免重复派发，禁止跨会话误判、触及排除卡或修改实验参数。校验本地会话 ID、TOML 语法及后续实际触发；若不可用需明确报告。此项只是跟进通知设置，独立于 GPU 队列，无候选改动。

13:22 UTC+8，已验证 Mac 本机定时检查处于 ACTIVE，绑定本地当前对话，首个计划时间 13:41:58 UTC+8。登记不等于触发，首次实际执行尚未确认。远端两个调度器独立保活，最近四次 A12:2 在准入后失去独占均退出 75，未计为完整组。A12 与 A13 均无新增合格卡。已核实 X5、A12、A13 三个 ControlMaster 存活；后续先核对实际会话状态。远端 r6 仍在运行，未结束预算，未推正式分支。

## 第 7/10 轮计划，2026-12-26 10:06 UTC，实施前

1. 目的。解除 Dory W7 的图捕获阻塞，保留 r6 Ouro 在途和已完成组的证据，交付可核验的阶段结果与后续跟进。
2. 步骤。修复 private tail 发布和索引的非二次幂宽度，扩充边界测试。独立 r7 只运行 Dory，同 SHA 重做 CUDA、AR 和五方法门禁后自动扇出十组。并行汇总 r6，检查本机唤醒与独立结果刷新。
3. 范围。python/sglang/kernels/ops/kvcache/recurrent_tail.py、本目录 cuda_gate.py、queue_opt.py、相关测试及只读汇总、跟进脚本和表格。保持 r6 工作树、原始失败目录与 LoopCache 不变。
4. 成功标准。4/7/8 宽边界、拒绝和 dummy 行隔离正确，V3 捕获通过，精确 nucleus 及残差通过，生成带逐方法判据的 checked.json。全量按 164 题 × 6 方法，检查 stops、逐 token 首差、回放率、零回缩；有差异只报诊断吞吐比，不计为无损通过。
5. 风险。七槽补齐错误会跨行或误写拒绝槽，两个轮次并存可能抢卡，原始吞吐不可替代正确性。r6 05:30:46 UTC A13:7 V3/server.log 在 publish_private_tail 断言宽度仅 4/8，随后 SIGQUIT、05:30:53 清理父进程导致外层 -9。此前可用 44.85 GB，内核日志无权限，无 CUDA OOM 证据。V3 是 W7/R8，BR64 是 V2 的候选。
6. 验证。离线 uv run 测试、python3 test_queue_opt.py、py_compile、diff --check，Git 仅推 loopspec-test。A12/A13 通过 X5 保活，在隔离 cu13、原 venv 以 queue_opt.py r7 dory 执行，逐派发双方普查。r6 三个在途组全程排除。用 report.py 复核 r6、r7 和 CSV 逐题证据，在 Mac 核对 heartbeat 实际触发记录，检查自动汇总可重入。

### r6 Ouro 7/10 快照与 r7 验证，10:10 UTC

- 9389e8d401 独立工作树 /homes/ruoxi07/repo/sglang-lcsh-opt4-r7。py_compile、test_opt4.py 5/5、test_queue_opt.py 4/4、git diff --check 均退出 0。A12/A13 共用 r7，控制器起始 PID 3505324、4084723。A13:1 CUDA gate 退出 0，4/7/8 槽索引和发布、两词表 12 组精确还原及 150000 次残差抽样通过。A13:4 AR 退出 0，已并发启动其余短测。r6 仍由原调度器执行，未补写 r6/checked.json。
- r6 证据留在 [原短测](gates-r6.csv) 和 /homes/ruoxi07/experiments/loopspec/2026-12-26-lcsh-opt4-ablation/r6。先以 report.py r6 summary-r6-wake 验证，再用 5b751bf79b 的 snapshot.py r6 r7 summary-r67 分别调用原 report.build 输出 [综合表](ablation.md)。两个命令退出 0。各自版本内配对，原始分子与分母来自相同 SHA 和 GPU UUID，未跨轮拼接。
- 42 个有完整计时的方法单元中，22 个通过（18 个 Sampling、4 个 Greedy AR）。Greedy B=2/4/8/16 五个非 AR 方法共 3280 对逐题记录，3214 对首差或停止不一致，其中 1876 对停止位置或原因不同，逐条重算与原 diffs 相符。不能声称 Greedy 无损。Sampling B4 的 V1 为 494.972 tok/s，B8 的 V2 为 763.649，B16 的 V3 为 1067.145。相对 Baseline 依次为 +0.89%、+2.36%、+5.84%，各仅一次整集计时。V2 的大 tile 仅对符合 head dim 的路径生效，不能把 Ouro 的 V1/V2 差别归因于该 tile。

### 第 7 轮计划内的异步汇总细化（仅报告，不修改实验行为）

1. 本机 heartbeat 的 nominal 固定为 13:41:58 +08，last_run 为空，未找到运行记录，重试时刻实际后移。目标是结果交付不依赖该唤醒。
2. A13 CPU 进程从两个固定 SHA 的门禁和完整退出标记增量生成快照，原子发布压缩小表。Mac 独立进程只用已检查存活的 X5/A13 主连接取回数据。
3. 范围仅本目录 follow.py、snapshot.py 及五份结果文件，Mac 用任务专属 launchd 单次作业。监视器不申请 GPU、不重跑实验、不终止作业。
4. 验收包含实测产出、校验、精准提交推送、重复检查不重复提交、20/20 后停止。空缺和失败保持可见。
5. 风险包括连接失效、Mac 休眠和同仓库并发。拒收少组、变更已完成组、分支不符、目标路径脏、来源 SHA 不符的结果，断连不自行登录，保留日志供恢复。
6. 先 py_compile 和本地历史快照重读，再用真实双机数据核验。Git 仅 Mac 上的 loopspec-test，显式列出五个路径，远端只读实验和写汇总。

### r7 解锁，10:19 UTC

10:12:40 UTC V3 正常完成，两项服务均有结果，退出 2。Greedy lane 5 的第 7 个零基位置（模型位置 116）在相同前缀下 2000 和 12270 交换，32/32 token。Sampling 精确 63/63。10:16 UTC 末生成 r7/opt-dory-gate-8/checked.json。AR 退出 0，LCS/Baseline/V1/V2/V3 退出 2，各有 1/2/2/2/1 处前两名交换，Sampling 五项共 315 次精确审计。没有伪造 pass.json，Greedy 保留独立诊断。十组全量配对入队，10:17:02 A13:4 开始 Sampling B16。A12:0 Greedy B16 在准入失败后退出 75 重排。所有争卡导致的中断均保留在相应 r7/interrupted 下，按同一物理 GPU 恢复或整组重做。

10:17:34 UTC Ouro Sampling B2 退出 0，A13:6 在下一秒派发 Dory Sampling B8。r6 已实测八组，仍有两个 B1 组在途。[对比](ablation.md) 计 48 个完整方法单元，28 个通过门禁。B2 V1 为 299.515 tok/s，3.945× AR、1.411× LCS，较 Baseline 增 3.03%。在已完成的四组 Ouro Sampling 中，V1 的 P1 reset 由约 76% 降至约 36%，next_width=4 从约 20% 提升至约 52%。B16 V3 相对 V1 的 AL 下降（4.756 至 4.550），但 ms/cycle 从 56.005 降至 50.896。尚未选择或启用默认优化。

A13 通过 Git 独立检出 a7acc4598e 到 /homes/ruoxi07/repo/sglang-lcsh-opt4-report-r7，启动无 CUDA 的 follow.py collect，初始 PID 4123578。目录同原始实验根，日志 report-r67.log，原子结果 paired-r67.json.gz。Mac 端以本任务独立 loopspec-test 稀疏检出执行 follow.py sync，每 5 分钟检查一次，20 组后停止，最多运行 48h。重试只复用本对话现存主连接，Mac 睡眠、网络或 Git 并发可能延迟本地推送，远端收集独立继续。Mac 端校验退出 0，已真实推送并核对 565eacaad0（门禁）和 bfd8666bab（第 8 组）。只更新五个表格证据路径。主工作区采用受限 fast-forward 同步。

云端跟进任务缺失此 Mac 工作区已暂停。本机 20 分钟 heartbeat 有初次 nominal 和推迟的 next_run，无 last_run 和运行记录；13:41 左右 Desktop 连接日志仍有心跳。确认本机任务未进入执行阶段，未发现证明具体推迟原因的日志。独立汇总不依赖这个唤醒机制。

### 第 8/10 轮，2026-12-26 12:04 UTC，仅本机结果同步计划

1. 目的。隔离检出落后于同分支其他实验已推送的三个提交时，原保护拒绝发布，重复发生会延迟新组汇总。保留精准路径和非强推约束。
2. 步骤。仅对本任务干净稀疏检出，在确认上游 HEAD 是已验证的后继且中间提交未碰本目录时快进。再次核对后仅提交已授权的五份表格。切换本机同步进程，保留同一 SSH 主连接。
3. 范围。仅 follow.py 的 Mac 端和 test_follow.py，记录结果。本轮不生成 GPU 候选，r6/r7 源码、在途服务和 CPU 汇总保持原 SHA。
4. 验收。其他目录新增提交时能安全快进，任务路径变化、脏检出、分叉、非专用稀疏检出均不得快进或误推。重复同份表格不新增提交。
5. 风险。并发移动 ref 或本地编辑导致覆盖。快进前后比较 SHA、路径、工作区，拒绝非快进，不 rebase 不强推。冲突保留证据，人工复核。
6. 验证。临时本地 Git 练习仓测试、py_compile、diff --check、已有跟进校验、重启隔离 Mac 同步作业，现场确认同一批已发布结果不重复提交。预算从 7/10 延续至 8/10，计算结果版本仍为 r6 Ouro、r7 Dory。

在上述计划前，12:01:25 UTC Dory Sampling B8 退出 0，已查明邻接提交仅涉及其他实验目录，快进独立检出后 88f1fa792c 成功推送第 12 组。先前 651cdd31b8 实测 Ouro 10/10 组，4100 对 Greedy 中 4019 对输出或停止不一致，其中 2321 对停止差异，五个 Sampling 组通过。Dory B8/B16 中 V3 分别为 427.146/664.545 tok/s，较对应 Baseline 高 18.11%/25.25%，分别为 LCS 的 1.0265/0.9950 倍。其余尚未齐备。

第 8 轮本地 py_compile=0，python3 test_follow.py -v 退出 0，临时浅克隆与稀疏检出覆盖相邻目录推进、重复检查、同目录修改后又回退、脏文件、分叉、非稀疏和错误分支，六个测试通过。python3 follow.py validate 在 12 组表格上退出 0。需在 Mac 稀疏检出快进本次明确授权的脚本更新，重新加载后检查实际日志。无 GPU 重跑。

### 第 9/10 轮修改前 · 2026-12-27 00:01 +08

1. 目的。消除 A12 上预检进程本身带来的 4 MiB 占用。沿用本任务第 8 轮以后的记录，Ouro 已完成 10/10，Dory 已完成 4/10。A13 继续跑原任务，未触碰 A12:1、A13:0、A10、A11，未重复做只读 GPU 性能分析。
2. 步骤。原 A12 控制器 PID 3505324 的三个客户端在复查前反复退出 75。15:58 UTC 的 fuser、进程映射与 UUID 都确认客户端打开了相应 GPU，4 MiB、0%、无计算进程，不能通过原来严格小于 4 MiB 的准入。独立环境检查中 CUDA_VISIBLE_DEVICES 为空时原 SHA 的 sglang.__file__ 正确，无 /dev/nvidia 映射。让调度器仅给客户端传物理 UUID 标识，隐藏其 CUDA 设备，向模型服务和独立 CUDA 门禁的子进程明确恢复原 UUID。
3. 范围。仅本目录 queue_opt.py、run.py、test_queue_opt.py 和记录。独立 Git 驱动检出，固定运行时为 sglang-lcsh-opt4-r7 的 9389e8d4017c41386f543e7d82e514216c240901。驱动与运行时分开记账，不修改现有检出、两轮门禁、推理源码、输入、计时方法或五张增量汇总表的代码。
4. 验收。A12 先核实旧进程身份，仅交接尚无服务的预检客户端，保证 A13 持续在跑。核对驱动和运行时 SHA、包加载路径、真实服务器环境、同卡六方法、首批 JSON、图回放和回撤。A12 的显存阈值、零进程、pmon 与利用率条件不变。
5. 风险。不能让隐藏设备的环境传给 GPU 服务，也不能让两套控制器竞领或把 A13 被抢占的未完成片段借到 A12。原始中断记录保留，只有同 UUID 同 SHA 的完整批可复用。A13 的在跑进程与快照服务不重启。
6. 验证。运行 test_queue_opt、test_follow、test_opt4、py_compile、git diff --check，Git 推送 loopspec-test，远端克隆独立新驱动。X5 会话 32839 至 A12 98700 和 A13 96414。复验原运行时与驱动的 python/sglang 差异为空，并在原 r7 队列观察启动及正式批次。保留所有失败尝试，禁止放宽门禁。

### 完结复核 · 2026-12-27 05:10 +08

- 第 8 轮 1629c9fc3c 仅改 Mac 同步保护，临时仓库六测通过，真实并发提交已多次快进。第 9 轮由并行会话以 49e806b309 交接 A12，原客户端在无服务的预检阶段退出 75 时停止旧控制器，新客户端隐藏 CUDA，服务保留物理 UUID。A12 的 B4 Sampling、B2 Greedy、B2 Sampling 分别在 4、5、6 号卡准入，均为 0 MiB、0%、无计算进程，使用 r7 运行时。A13 未中断。控制日志 r7-a12-driver9.log、r7-a13.log，服务各自的 launch.json 记录 UUID 与 SHA。未进入本任务第 10 轮。
- 2026-12-26 21:06:18 UTC 最后一组 Dory Sampling B2 退出 0。两个调度器已自然结束。两个模型各 5 个 Sampling 组退出 0，5 个 Greedy 组退出 2。全部 20 组有 164 题 × 6 方法，120 个方法单元中 70 个通过，50 个有差异。采齐与通过分别计数。详见 [版本选择和限制](RESULTS.md) 与 [全表](ablation.md)。
- A13 CPU 汇总 21:06:47 UTC 生成 20/20 的 paired-r67.json.gz。Mac 在 21:07:59 UTC 核实 d895087944dd9d6b080548a95a50e604d5da0955 已在 loopspec-test，独立同步作业退出 0。主工作区已快进。原对话 heartbeat 在执行前反复推迟，没有运行记录。交付后本机该任务的 TOML 设为 PAUSED，未改应用数据库。交付靠独立检查完成。
- 共享实验根目录下用 snapshot.py r6 r7 verify-final-UUaYnj4X 独立复算，再运行 follow.py validate，退出 0。ablation.csv、ablation.md、gates.csv、gate_diffs.json、greedy_pairs.csv 五份 SHA-256 与本地 Git 表格完全一致。核对 60 个 r6 服务、42 个 A13 r7 服务、18 个 A12 r7 服务的记录，组内没有跨 UUID、模型或运行时拼接。核验 8,200 对首差与停止、所有比值、120 行零回缩与回放率、摘要 10 行的舍入结果。未推送正式分支，未改默认优化。

<a id="paired-greedy"></a>

### 第 9/10 轮复核 · 同卡 Greedy 两组对照

本轮只核验结果与调度客户端。没有追加候选、修改推理实现或变更默认设置。第 9 轮驱动完整提交为 `49e806b3096176b58aa3d4d78a5523bfa8c1bf9c`，A12 使用独立检出 `/homes/ruoxi07/repo/sglang-lcsh-opt4-driver-01a26ffa-r9`。首次以 linked worktree 为 reference 的 clone 失败，改用 Git 公共目录后成功。模型服务固定在 `/homes/ruoxi07/repo/sglang-lcsh-opt4-r7`。A12 交接前等所有旧客户端自然退出，确认无在跑服务和锁，旧控制器 PID 3505324 交接给 1769675。退出 75 的旧尝试留在 r7/interrupted，最终复核只读完整目录。

- 本地 `python3 -m unittest test_queue_opt test_follow -q` 通过 11/11，`uv run --offline --no-project --with torch --with ruff python test_opt4.py -q` 通过 5/5，A12 `python -B -m unittest test_queue_opt -q` 通过 5/5。`git diff --exit-code 9389e8d401 49e806b309 -- python/sglang` 与 `python3 follow.py validate .` 退出 0，后者返回 20 组。
- 通过 X5 在 A13 仅用 CPU 逐个核对 120 份 launch.json 与 7,656 份 batch JSON。每组 164 题的输入 ID 顺序与 Track A 的 d10137c0ea 冻结输入完全一致。逐批检查解码参数、实际批量、服务记录的权重 SHA、版本开关、主机、UUID 和提交。19,680 条请求合计输出 35,765,314 个 token，含每条请求的首 token。重新累加整批 decode token 与 decode 时间、活跃行时间和周期数，吞吐、AL、ms/cycle 及记录的图回放率均与 CSV 相符，退出 0。五份导出文件与 paired-r67.json.gz 内对应文本的 SHA-256 相同。

#### 对照一 · 同卡 AR

每个单元格以 820 次为分母，分别列出输出或停止不同的次数、其中停止不同的次数。原始逐题记录见 [greedy_pairs.csv](greedy_pairs.csv)。

| 模型 | LCS | Baseline LCSH | V1 | V2 | V3 |
|---|---:|---:|---:|---:|---:|
| Ouro-2.6B | 810 / 461 | 800 / 462 | 798 / 467 | 799 / 462 | 812 / 469 |
| Dory 1.0-4B | 820 / 219 | 817 / 217 | 817 / 216 | 817 / 216 | 819 / 214 |

在有差异的比较中，Ouro 有 212 次、Dory 有 629 次首差发生在前 32 个生成位置。首差索引从 0 起计，中位数分别为 208、157。不同方法在相同题上的结果相关，以上计数不能充当独立样本的显著性检验。

#### 对照二 · 同卡原版 LCSH

从 r6/opt-ouro26-greedy-* 与 r7/opt-dory-greedy-* 的各版本目录按批次起始题号依次读取 batch-*.json，按同一题号比较完整 output_ids 列表，长度不同也计入。每项以 164 题为分母。这里只比 token 序列，停止原因另见对照一。

| B | Ouro V1 | Ouro V2 | Ouro V3 | Dory V1 | Dory V2 | Dory V3 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 0 | 164 | 0 | 0 | 157 |
| 2 | 0 | 0 | 162 | 0 | 0 | 164 |
| 4 | 60 | 55 | 162 | 42 | 52 | 159 |
| 8 | 53 | 31 | 160 | 33 | 26 | 164 |
| 16 | 38 | 20 | 160 | 44 | 5 | 164 |

B=1、2 时 V1 与 V2 都复现了 Baseline 的全部 token，但 Baseline 自身与 AR 有大量不同。B≥4 时，连仅改变 Sampling 路径的 V1 在 Greedy 下也出现差异。本次单次全量测量无法区分运行间波动与代码影响。V3 改变验证宽度，在两个模型的每种批量下至少 157 题与 Baseline 不同，不能依据吞吐批准 Greedy 切换。若继续排查，优先在固定同一前缀与活跃行布局下重复 Baseline，并保存首差处的目标 logits，再判断误差来源。

#### 关联图表复现

[Motivation A–D](../2026-12-26-paper-motivation-figs/RESULTS.md) 仍按其原第 4 轮结果交付。独立核对 A13 的 12 份原始 CSV 后在临时目录用 `python3 plot.py` 重画，退出 0，4 份汇总 CSV 与 12 份 PNG 均逐字节一致。图 D 合计 77,455 个验证周期，采用 W8、512 token 上限的独立测量，不能并入这里的 2,048 token 消融。
