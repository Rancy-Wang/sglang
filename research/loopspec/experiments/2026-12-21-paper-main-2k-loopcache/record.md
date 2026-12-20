# 2026-12-21-paper-main-2k-loopcache · 原生 LoopCache 增量轨

## 身份与预算

单独立项，从 1/10 起计。当前 4/10，双模型门禁已通过，正式队列运行中。唯一分支 loopspec-test，基线 34ef6c7e8cfdeabf6627047d85c53c2af3ea39dc（已验证包含 2c15a7d638）。官方 LoopSpec 41aa710ed7c9ce908cffa03597be5d1df19d7b56 只读。原项目预算仍为 5/10。无正式分支晋升授权。

## 修改前六项计划 · 1/10

1. **目的**　原生四圈 Ouro LoopCache Method 1 只有 Greedy 可用，通用 metrics_reporter 对流水线接受长度返回 NaN。补全每请求实测，独立并列进入 2048 论文表。
2. **步骤**　复用原有 counts.tolist() 已回到 CPU 的结果逐 tick 记账，结束时一次输出。验证冻结输入与模板。新检出部署，先双模型同卡短验收及 2.6B B16 长容量探测，证据齐全后才允许正式调度。前六集依次优先 AIME25、MT-Bench、HumanEval、MATH-500、MBPP、GSM8K，全结算后各模型 BBH 16 片。
3. **范围**　运行时仅 python/sglang/srt/speculative/loopcache/worker.py 的观测计数与日志。新增本目录 protocol.py、runner.py、controller.py、汇总和单测。原 2K 检出与权重只读，原归档仅对明确授权的 locks/<UUID> 使用同一瞬时独占锁。所有输入副本、日志、结果与并列表在 /homes/ruoxi07/local/lcs/data_for_paper/max2048/loopcache-<完整提交>/。原 128 归档不使用。
4. **成功标准**　两款 Ouro × Greedy 各 15 full + 4 tail，共 30 组、38 段、76 方法段（60 个含分片的调度单元、136 物理方法点，47360 次正式请求）。其他三模型及 Sampling 标为 N/A。方法间同提交、同卡、同输入（含 MT 第二轮 AR 历史），零回退。gamma_per_tick = sum(decode_tokens)/sum(steps)，depth_equivalent_gamma 是前者的四倍。保留 accepted/verified、整批与全活跃速率、各时段耗时与计数、Greedy 首差和停止差异。BBH 只汇总完全覆盖的 6511 条。
5. **风险**　旧 worker 服务换挡时可能出现短暂空闲。检查旧任务活动状态、共享 UUID 目录原子互斥、加锁后二次判空，竞争只退出本服务，绝不删他人的锁。限制 A12 0–7（≤4 MiB）、A13 1–7（≤32 MiB），利用率 0、无计算进程、pmon 空。拒绝错 RID、漏计、重复统计与跨版本分母。
6. **验证**　本机 ruff、compileall、unittest、git diff --check，模拟非发射 tick、精确计数、锁竞争与失效。仅经 X5 到用户指定的 A12/A13，新建 /homes/ruoxi07/repo/sglang-01a26ffa-max2048-loopcache，Git 同步后复核 HEAD、sglang.__file__、环境与输入。两模型按主表 BF16 optimized、fused sandwich、FP32 LM head、8 KV splits、Triton、PyTorch、full graph、0.88 固定显存比例启动。短样本核验回放、同卡 AR 差异与停止，独立强制输出 16×2048 检验容量。正式 SSE 预热 32 忽略 EOS，正式 2048 上限与原 EOS，T=0/k=1/p=1。

## 1/10 现场证据

- 本地已 ff-only 拉取 origin/loopspec-test。A12/A13 经本会话 X5 ControlMaster 持久转发。UTC 2026-12-20 16:47，原控制器 3779049 和 2387828 心跳存活，A12 全部占用，A13 有外部进程并有旧任务派发。A10/A11 不在范围。
- 只读核对 devices.py 和现场目录。旧锁为 /homes/ruoxi07/local/lcs/data_for_paper/max2048/d10137c0ea0ea5743f51e4e85d2ecda45e2b0571/locks/GPU-<UUID>/owner.json，目录 mkdir 独占，服务结束自动释放。旧 manifest 两机 SHA-256 均为 6e674f1d03f7856617260345d817f05861980ba53bd0d3f9af69fc3601f95c1d。
- 源码中 Method 1 每个 dynamic step 都执行一次 core 与 finish，只有 final 为真才发射。Method 2/3 在提交前也有非发射步。原计数元组包含提交、已检、正确三个宿主整数。图回放可由 RecurrentRunner 的强制 graph 开关以及每请求图步数复核。

### 1/10 结果与 2/10 修改前计划

首轮本地草案未提交。ruff 退出 1（导入、未显式导出、布尔式与测试上下文格式），compileall 与 git diff --check 退出 0。unittest 退出 1，4/6 通过。macOS /var 与 /private/var 不同，临时目录模拟未解析真实路径。锁测试只模拟了 protocol 的主机，底层 devices 仍取本地主机。

2/10 目的为准确模拟真实路径与设备锁。步骤为修正 fixture、整理导入及显式导出，保留原身份判据。范围为本目录脚本与 worker 导入。目标为全部离线检查通过后部署独立检出。风险是旧脚本的导入顺序及实际设备竞争。按首轮全部验证命令复验，不修改原任务。

### 2/10 阶段结果与 3/10 修改前计划

- ff8e81a2f16f1ffb527672bfd2bc1682d6c2f159 已推送并在独立检出部署。uvx --offline ruff check --isolated、python3 -m compileall -q、python3 -m unittest discover -s 本目录、git diff --check 全为 0，本地及双机 unittest 各 6/6。两机运行环境和路径核验通过。prepare 成功，16 个输入与模板文件同旧归档逐文件一致，重新渲染通过。A12 GPU 2 同卡 AR、Method 1 短测输出逐 token 相同，图回放 110/110。现场已见共享锁阻断原控制器的新候选，没有同时启动两个服务。
- 3/10 **目的**　核实真实并发。CDB 调度器分单请求发布，通用 Decode batch 日志连续 128 条均显示 1，不能证明合批规模。**步骤**　在 worker 用现有 pairs 的宿主长度记录每个请求实际参与的最大合批数，逐 RID 校验，保留通用值。**范围**　仅 LoopCache worker 观测、本目录 runner 与单测。**成功标准**　容量段所有 16 个 RID 均有同一 16 路回放证据、32768 个输出、全程零回退、公共活跃时长为正。**风险**　并发统计不可由 HTTP 请求数或配置值代替，不得新增设备同步。**验证**　核对旧探测结果，重跑离线命令、双机单测及新 SHA 两模型完整门禁。原控制器及主表保持运行。

### 3/10 结果与 4/10 修改前计划

3/10 未提交。compileall 与 unittest 6/6 退出 0，ruff 退出 1（PLR1730 峰值表达式），git diff --check 退出 2（记录末空行）。4/10 目的为通过静态检查，步骤为峰值更新采用 max() 并整理记录。范围只涉及 worker.py 与本记录。成功标准与 3/10 一致，主要风险是合批计数误判。复验四项离线命令与新检出两款 Ouro、B16 门禁并跟进首批正式派发。

### 2/10 实机收尾与 4/10 部署

- 2/10 的 ff8e81a2f1 容量试验保留在 max2048/loopcache-ff8e81a2f16f1ffb527672bfd2bc1682d6c2f159/gates/ouro26/1797785864915949352/。A12 GPU 2（GPU-70859fd0-1839-71a2-2ad4-76f495f0d055）强制 32768 个输出，38035/38035 请求步图回放，回退 0，全活跃 89.173 秒。通用发布峰值为 1，runner 退出 1（B16 capacity），未启动正式测量。确定 gate-failed.json 已落盘、无活动子进程后，核对 UID、cwd、argv、心跳与 pidfd，仅退出本次失败探测的两个空闲增量控制器 4059895、2548382。
- 旧控制器在服务初始化窗口尝试的候选出现 FileExistsError 和 DEFER，原控制器已有重试队列。已核实其命中双方同一 UUID 目录，没有第二个 GPU 服务启动。增量轨在原控制器有尚未结算的活动单元时不入场，仅在原单元已落 settled 或无活动 worker 时争锁。未向原控制器 3779049、2387828 或原 worker 发信号。
- 4/10，6945db2eba0464403b360baca9ae793445c5dc0a。ruff check --isolated、compileall、unittest 6/6、git diff --check 退出 0。git push origin HEAD:refs/heads/loopspec-test 及独立检出 git pull --ff-only origin loopspec-test 均退出 0，双机 unittest 各 6/6 退出 0。额外本地内存模拟，初次假数据缺 raw_hash 触发 KeyError，按真实结果格式带齐字段后两模型均能按 16 个互斥片归并，缺片和异卡拒绝。无模拟结果入库。
- 新检出 /homes/ruoxi07/repo/sglang-01a26ffa-max2048-loopcache，NFS s1-ib:/data_raid5/NFS/home。两机导入该检出 python/sglang/__init__.py。解释器 /homes/ruoxi07/experiments/loopspec/2026-12-04-ouro-dflash2-b8-full/venv/bin/python，Torch 2.14.1+cu130、Triton 3.8.0、Transformers 5.19.0、sglang 0.5.22。用户指定仅 A12 与 A13，均经 X5。
- UTC 2026-12-20 17:02，controller.py prepare 输出两模型 validated。manifest SHA-256 为 d00d8efdd18fb3e99a2e064a84525422ce2f2b11ac0a3798124d2c89185d4a31。核对 16/16 个冻结文件内容相同且独立存储。controller.py control 两机 PID 为 4111806 和 2572028，等待合规卡重验。本轨锁内复查及每服务预检证据见 admission/、preflight.json。

### 4/10 双机验收与首批绑定

- 2026-12-21 01:08（UTC+8），A13 GPU 6 获锁后 11 MiB、0%、无应用、pmon 空。探测启动时外部进程进入，守卫退出本轨 AR 2606695，runner 返回 75。证据见 gates/ouro26/1797786480164549531/ar/exit.json 与 yield-*.rejected/。没有采用此次测量，没有清理外部 PID。
- 01:16，两款模型在各自物理卡依次完成 AR 和 LoopCache。A12 GPU 4、A13 GPU 2 锁内显存分别为 0/9 MiB，两卡利用率 0%、无应用、pmon 空。两组均有 preflight、command、info、service.log。核验命令时首次字面比较因监听端口不同未通过，端口分别 18004→18012、18002→18010。剔除动态端口后仅增加 --speculative-algorithm LOOPCACHE --loopcache-method 1。两服务均确认 optimized、fused sandwich、FP32 lm_head、splits 8、mem_fraction_static 0.88、Triton、PyTorch。CUDA Graph 由强制回放开关与每 RID graph_steps 双验，未改推理参数或内核。
- A13 GPU 2 的 gates/ouro14/1797787005884983588/ 与 A12 GPU 4 的 gates/ouro26/1797787003006384684/ 均已写 pass.json 到各自上级。短测 4 个请求、192 个输出 token 完全一致，首差 0、停止差 0、回退 0，231/231 请求步图回放。容量段 16 个唯一 RID 各 2048 个输出，实测峰值均为 16，通用发布值 1，公共窗口 89.062 秒。零回退、37852/37852 图回放，明细见 launch-gates.csv。
- 01:20:46 自动放行并绑定 ouro26-greedy-AIME25-b1，持有同卡主锁，顺序 AR → LoopCache。A13 GPU 2 通过短门禁后已归还，由原轨使用。未改变 d10137c0ea 工作树或历史结果。循环中的主表与增量控制器按设计常驻，退出码待任务结束。

### 4/10 正式启动验收

2026-12-21 01:22:51（UTC+8）A12 GPU 0 在原组落 settled 后通过锁内复查，绑定 ouro14-greedy-AIME25-b1。01:24:50 附近两卡共返回 6 个请求，其中 4 个已过守卫复查。另用 protocol.workspace、inputs、bind 与 measure2k.check 只读复核这四条，退出 0。两模型首条输出分别为 1782 和 2048，均无回退。两个正式服务已经逐一核对原轨共享锁、本轨服务锁、控制器心跳与预检 PID。A12 原轨当时另有 6 卡在跑，A13 原轨 7 卡在跑，两机增量控制器 gates_passed 均为真。未触碰 A13 GPU 0。

正式数据目录为 `/homes/ruoxi07/local/lcs/data_for_paper/max2048/loopcache-6945db2eba0464403b360baca9ae793445c5dc0a/`。运行检出保持在 6945db2eba，记录与轻量 CSV 另提交到 loopspec-test，以 git archive 写入该数据目录下的 launch-<记录提交> 子目录。新轨 2/60 单元已绑定，0/76 方法段结算，尚无正式配对倍率。后续两控制器按同一共享锁和原卡绑定自动续跑，分片与方法结果分别进入 method-points.csv 和 main-summary.csv，与原轨并列的 comparison.csv 共 190 行。独立任务本次使用 4/10 轮，原主表计数保持 5/10。
