# 2026-12-21-paper-main-2k-loopcache · 原生 LoopCache 增量轨

## 身份与预算

单独立项，1/10，进行中。唯一分支 loopspec-test，基线 34ef6c7e8cfdeabf6627047d85c53c2af3ea39dc（已验证包含 2c15a7d638）。官方 LoopSpec 41aa710ed7c9ce908cffa03597be5d1df19d7b56 只读。原项目预算仍为 5/10。无正式分支晋升授权。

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
