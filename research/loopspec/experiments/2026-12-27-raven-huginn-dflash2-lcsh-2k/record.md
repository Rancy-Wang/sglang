# Raven-Llama-3.2 与 Huginn-3.5B Stage 2 DFlash2 + LCSH 2K

任务 2026-12-27-raven-huginn-dflash2-lcsh-2k，已结算 56/56，已使用 6/10 轮。仅 loopspec-test。基线 caf809e7242eb56fea2fe5c18bbe16b19728bd8f，参照 Dory 49f758fb1e 和 12-20 Track A，未改官方参考实现。无正式分支授权。保留工作区已有技能、文档和未跟踪文件。详见[结果及限制](RESULTS.md)。

## 修改前计划

1. 目的　在固定完整 R=32 下使用 Stage 2 DFlash2 和统一 LCSH，保持 Pure DFLASH 与旧 R32 .pt、Ouro、Dory 行为。
2. 步骤　按逻辑层注册 pre/core/post 五个 tap，支持深度覆盖、行切片及混合阶段。分开 R32 架构与 legacy bundle，保留 phase 1 refine。补单测、GPU 对照、带锁测试和矩阵调度。先 Gate 0，再 Gate 1、2，全部通过才放行主表。随轮次记录证据并推送。
3. 范围　python/sglang/srt/models/raven.py 的 RavenForCausalLM，speculative/lcs_utils.py 的 HybridDraft、lcs_worker.py 的预填充、lcs_info.py 的 CycleGraph/R32CycleGraph/HybridTailGraph。新增 test/registered/unit/spec/test_raven_lcsh_unit.py 和本目录的 protocol.py、runner.py、controller.py、验证脚本、记录与轻量证据。复用既有注意力、采样算法和 Track A 请求与计时逻辑。
4. 成功标准　两模型 Pure/统一预填充和 fixed/mixed 五 tap 值及槽位正确，RoPE 全表和单步 logits 最大绝对差为 0。回归零失败。HTTP SSE greedy 对齐 token 和停止位，若分歧则逐项查证 BF16 边界。采样检验接受和残差分布、AL 与 tail_calls，核验 CUDA graph 全覆盖、零回撤和相对 AR 显著加速。Raven B16 强制 32768 输出、满载 16，Huginn B8 强制 16384 输出，均有正 live_B_seconds。Huginn B16 full 实测容量，真实失败记 capacity/blocked_ar，另测 B4 tail。56 个单元各自同 UUID 配对，保留排除和失败。
5. 风险　层号与深度不同、混合阶段串行与并行写错行、旧适配器覆盖、Raven llama3 RoPE、Huginn 55 头与 KV 容量、BF16 近同分、NFS 争抢及服务器残留。按许可索引预检，独占 Track A locks/<uuid>，冲突立即 rc=75 释放，只管理本任务子进程。
6. 验证计划　git diff --check，python3 -m compileall，CPU unittest/pytest 运行 Raven、Dory、Ouro 和协议用例。在 A13 隔离 checkout 和指定 venv，验证 sglang.__file__、commit、导出 SHA256、冻结输入、GPU/进程/内存/swap/端口。用 controller.py prepare，runner.py 执行 Gate 0/1/2，controller.py control 和 export 在 A12、A13 动态派发。固定 BF16、position、seed=0、预热 32、生成上限 2048、Huginn 上下文 4096 及 MT 第二轮预算，greedy T0/k1/p1 和 sampling T1/k-1/p0.7，停词 Raven 128001/128009，Huginn 65505/65508。所有 B 均为块宽 8、验证宽 8。排除 BBH，按 Track A 分段，AR → Pure → LCSH。记录 SSE prefill/decode/E2E、token、AL、相同物理卡的整段 decode tokens/s 比及审计差异。

## 1/10 · 统一 tap 与分流、验证及测评入口

- 假设与范围　当前分流对所有 huginn_raven 误要求旧 bundle 且硬编码五个旧特征。按上方范围复用现有架构和测量逻辑。
- 指定机器　只经 ruoxi@X5 的保活 ControlMaster 转发至 ruoxi07@A12、A13。用户禁用 A10、A11 及 A13:0。首次会话 X5 69581、A12 78416、A13 17518，socket 目录 /tmp/rhlcsh.KwQyJ5uC。只查 A12:0..7、A13:1..7。起始 A12 全忙，A13:2 有进程，A13:1/5 无计算进程，启动前须重新检查。两机 /homes 是同一 NFS，Track A manifest SHA256 为 6e674f1d03f7856617260345d817f05861980ba53bd0d3f9af69fc3601f95c1d。
- 实验路径　计划使用 /homes/ruoxi07/repo/sglang-raven-huginn-lcsh-2k，模型在 /homes/ruoxi07/models，环境 /homes/ruoxi07/experiments/loopspec/2026-12-04-ouro-dflash2-b8-full/venv/bin/python。A13 包版本 torch 2.14.1+cu130、transformers 5.19.0、triton 3.8.0、sglang 0.5.22。日志根 /homes/ruoxi07/local/lcs/data_for_paper/max2048/raven-huginn-dflash2-lcsh-<运行提交>。
- 实施　接入五 tap、分离 legacy_r32、保留 phase 1 refine 与宽度 8。新增 CPU、独立 RoPE 和固定/混合阶段差分、服务图回放断言、Track A 互斥及矩阵派单脚本。Track A 的 Raven 旧停止位是 128008。本任务按 Stage 2 和交接明确使用 128009，原输入和原模板不改。Gate 0 使用同一个 PagedMQAttention 的几何和已验证的上下文 KV 隔离两种模型构造与执行差异，独立 Pure forward 对照实际 HybridTailGraph.run。原生双服务端到端另在 Gate 1 核验。
- 本地验证　git diff --check、python3 -m compileall -q、python3 test_protocol.py（3 项）、python3 2026-12-04-ouro-dflash2-b8-full/test_profile_contract.py 均 rc=0。macOS myenv 启动 test_raven_lcsh_unit.py 因缺 orjson 返回 1，转 A13 隐藏 CUDA 的 CPU 测试。uvx --offline ruff check --ignore E402 返回 1，发现 runner.py 缺少 os 导入、重导出、排序和字典样式问题。先在干净候选上检查 CPU 与输入，再修复。GPU 未启动。
- 本地、origin、A13/A12 共享 clone 均为 cae339155d6719ab2ab5beb15e6b358bf5318276。git push origin HEAD:refs/heads/loopspec-test、git pull --ff-only origin loopspec-test 均 rc=0。下文 $R 为本任务目录，$W 为 /homes/ruoxi07/experiments/loopspec/2026-12-27-raven-huginn-dflash2-lcsh-2k，$ROOT 为上述归档根附完整运行 SHA。两机 sglang.__file__ 均为隔离 clone 下 python/sglang/__init__.py。
- A13 CUDA_VISIBLE_DEVICES=""，python -m unittest discover -v -s test/registered/unit/spec -p 'test_*_lcsh_unit.py' 12/12，另对 research/loopspec/experiments/2026-10-25-native-migration-plan 按 test_ouro.py 执行 4/4，均 rc=0。附加旧 test_raven.py rc=1，5 项中有 2 错 1 失败（CPU 缺 vllm、旧 WeightFixture 无 layout、旧 coda 要求 9 层而当前为 6）。A12 隐藏 CUDA 在独立原始 caf809e724 CPU worktree 复现完全相同的 3 项，见 $W/legacy-raven-baseline.log 与 $W/cpu-<SHA>.log。不改旧测试。串行命令在此停止，协议本地已独立通过。
- A13 python $R/controller.py prepare 和 export 均 rc=0。双模型配置、tokenizer、模板、6 套冻结输入与导出文件 SHA256 通过，manifest 摘要 4048475b36c9b994ef9e115ba6d20436a4016fbd62279f1479ebdeaf8a42cb34。主表未放行。
- Gate 0　python $R/runner.py gate0 5 huginn 和 gate0 5 raven 各 rc=0，A13 A100-SXM4-80GB GPU-59f5ff86-90f7-34a8-f400-c047533e8548。此前 Raven 在 1、2 两卡遇到其他进程均主动退让，父进程 rc=75，锁已释放。五个 prefill tap、target logits、8 个 fixed 和 9 个 mixed 步的所有槽位、5 层独立 RoPE 全表、投影及上下文 K/V、单步 draft hidden、全词表 logits、selector unary 均 max_abs_diff=0。Raven llama3 的 factor 32、theta 500000 等参数正确，保留 Qwen3Config。证据见 evidence/r1-gate0-*.json 及其 service 路径。后续修复实验入口再测。

## 2/10 · 修复服务脚本及门禁退避

- 开始前　上一轮证据 f0a9962fdae4d31c43beac5f607f259ee94117e4 已推送。按原六项计划，不改四个运行模块和验收标准。修复 runner.py 的 os.SEEK_END、导入与 lint，controller.py 增加 A13 自动派发门禁，只有 rc=75 的资源冲突自动退避，算法或验证失败停止后续门禁。新增 GPU 只从许可空卡取得。复跑本地和 A13 单测、两模型 Gate 0..2 及满足前置时的 56 单元。
- 提交 303f75f9374fccf44670f8f07b7db8d95eb030a7，push、ls-remote、共享 clone pull --ff-only 和 HEAD 检查 rc=0。后续证据提交不拉入运行树。本地 uvx --offline ruff check、compileall、git diff --check、test_protocol.py、Ouro test_profile_contract.py 均 rc=0。
- A13 复跑 Raven/Huginn 5、Dory 7、Ouro 4、协议 3 项均过，rc=0。A12、A13 同一指定 venv，python $R/controller.py prepare 均 rc=0，A13 export rc=0，清单 SHA256 f068d127e21241baa3a961c498c63159d36faa6fe966bb77779b6e44192ffd66。见 evidence/r2-cpu.txt、r2-environment-*.json 和 r1-legacy-comparison.txt。
- A13 python -u $R/controller.py gates，外层 PID 2301840，日志 $W/gates-303f75f9374fccf44670f8f07b7db8d95eb030a7.log。Gate 0 的 3 次启动遇到竞争 rc=75，后续 runner.py gate0 2 raven 和 gate0 2 huginn 均 rc=0。A100-SXM4-80GB GPU-1264edf7-8c15-8b2e-b454-a4c38b2f1978，evidence/r2-gate0-*.json 与第 1 轮的两模型结果除 UUID 外逐字段相同，差值均为 0。已进入 Gate 1，主表仍锁定。
- Gate 1 首次 Raven B1 greedy A13:2 同卡，MATH-500 前两条各生成 128。AR / Pure / LCSH 解码分别 36.964 / 137.379 / 171.893 tok/s，AL 1 / 5.404 / 7.056。CUDA Graph 254/254、47/47、36/36，tail 9，均零回撤。首条在从零计第 2 位出现 16533 对 37942，两种加速方法首差相同，两条都在长度上限停止。evidence/r2-gate1-raven-greedy.json。采样前 rc=75 退让。首差未存目标分数，不认定为 BF16，不放行主表。第 2 轮继续收集已启动的服务证据，独立准备下轮本地诊断。
- 收尾　A13:1 再现 Raven 同一首差，A13:2 Huginn 两条 128 的三方 token 和停止位全同，AR/Pure/LCSH 分别 13.359 / 58.738 / 57.868 tok/s，AL 1 / 4.792 / 5.644，254 / 53 / 45 个 decode 全图回放，tail 26，零回撤。见 evidence/r2-gate1-huginn-greedy.json 和 r2-gate1-raven-greedy-retry.json。最后两次均在切换采样前检查冲突 rc=75。已暂停第 2 轮新派单，在确认无子任务、无本轮 GPU 锁后仅结束本任务待机 controller PID 2339828，外层 gate_rc=143。Gate 1 未通过，Gate 2 与主表未启动。

## 3/10 · 首差与中断恢复

- 启动前　按原计划 Gate 1 的 BF16 首差必须拿到同前缀分数。只改任务目录的 graph_audit.py、runner.py、controller.py、协议单测等诊断和调度脚本。保留原两条输入和长度、原始逐 token 和停止位结果、原生高速 BF16 与全部回归。独立重放 greedy 请求，在真实 AR 与两种验证器处读取已提交位置的目标 top-k，排除错选和错位。核验输出复现与每步本路径 argmax，只有同前缀两名候选在两侧均属同分或一个 BF16 量化间隔以内才可作近同分判断，仍披露 token 分歧，其他异常不放行。另为门禁保存同一运行 SHA、manifest、UUID、输入及方法下完成且未被抢占的独立测点，防止反复抢占时丢弃已完成测点。不得跨 UUID 汇总。风险为探针干扰计时或错用未验证行，仅在门禁中增加诊断请求并与计时分开。按同一 CPU、Gate 0→1→2 顺序复验。第 2 轮控制器暂停新派单，已启动的任务自然结束或 rc=75 后再同步新提交。
- 实施　给 Gate 1 添加独立 SSE greedy 重放、位置校验和 top-8 双边比较。生成的第 0 位校验预填充结果一致，其后逐位校验本路径 argmax。LCSH 仅在 greedy 门禁图中保留最后阶段的 logits 副本，读回在额外诊断请求发生。所有主表请求无诊断。完成的单项通过校验、退出和清洁检查后按不可变键存储，优先续接原卡。上一轮 A13:1 自有服务刚退出时，驱动报 10 MiB、利用率 86%、无计算客户，按规则仍 rc=75。成功退出后间隔两秒再做下一次新检查，未调整准入阈值。
- 本地 uvx --offline ruff check、git diff --check、python3 -m compileall -q、python3 $R/test_protocol.py（5 项）、python3 $E/2026-12-04-ouro-dflash2-b8-full/test_profile_contract.py 均 rc=0。准备在第 2 轮服务全部退出后同步。
- 运行提交 5fd83a2299127e577f016b9c98b0ea5bdf2f6d46，git push origin HEAD:refs/heads/loopspec-test、git ls-remote、A13 共享 clone pull --ff-only 与 HEAD 确认 rc=0。A13 和 A12 的 $PY $R/controller.py prepare 均 rc=0，清单 SHA256 33972516b6913dab79e470f67ad0a4811ff5666faafca3a3940e2259f497e71b。A13 export rc=0，CPU unittest discover -s test/registered/unit/spec -p 'test_*_lcsh_unit.py' 12、-s $E/2026-10-25-native-migration-plan -p test_ouro.py 4、test_protocol.py 5，均 rc=0。见 evidence/r3-cpu.txt 和 r3-environment-*.json。$PY -u $R/controller.py gates 外层 PID 2935447，日志 $W/gates-5fd83a2299127e577f016b9c98b0ea5bdf2f6d46.log。
- Gate 0 的 runner.py gate0 5 raven 和 gate0 2 huginn 均 rc=0。两份 evidence/r3-gate0-*.json 与第 2 轮除物理卡 UUID 外逐字段一致，五 tap、fixed/mixed 所有相位、独立 RoPE 缓存、上下文 KV、草稿隐层和 logits 最大差 0。Raven 为 GPU-59f5ff86-90f7-34a8-f400-c047533e8548，Huginn 为 GPU-1264edf7-8c15-8b2e-b454-a4c38b2f1978。Gate 1 已启动。
- Gate 1　A13 同卡 MATH-500 前两条 B1、预热 32、每条生成 128。runner.py gate1 5 raven 和 gate1 2 huginn 均 rc=0，UUID 与本轮 Gate 0 一致。12 个测点的 decode 计数 1387/1387 命中图，无 eager 计数、零回撤。额外断言 Pure 目标与草稿回放、selector folded 及 LCSH mixed-depth 和 HybridTailGraph 的 replay，实际 tail 调用分别为 Raven 9 / 26，Huginn 26 / 26（greedy / sampling）。计时口径为独立 SSE 请求的 whole_decode_tok_s。见 evidence/r3-gate1-{raven,huginn}.json，原始事件、重放、top-8 和完整日志保存在各 service 字段指向的 A13 路径。
- Greedy　独立重放与原请求逐位和停止状态一致，两种加速方法相互一致。Huginn 每种相对 AR 256/256，Raven 各 255/256，同一处差异，停止均为 length 128。相同前缀 [271,334] 后首条第 2 位（从 0 计），AR 的 16533、37942 都是 16.625，选较小 ID。两种验证器的 16533 为 16.625，37942 为 16.75，差 0.125 即一个 BF16 间隔，第三名仅 14.9375。AR 每条核对 128 位 argmax，验证器各 127 位并单独核对第一个 token，两方都选自身目标最大分，之后没有更多差异。按用户允许的 BF16 同分情形通过，保留非逐位一致的结论。见 evidence/r3-greedy-comparison.json。
- Sampling　依据 CPU 接受与残差分布用例及在线接受率、输出、停止状态作短测检查，未用相同 seed 的序列相等性验收。Pure / LCSH 接受率 Raven 0.6383 / 0.7439，Huginn 0.4794 / 0.7361。该样本量不支持宣称完整模型分布精确等价。
- 门禁的配对 decode 倍速和 AL（Pure，LCSH）为 Raven greedy（3.7255× / 5.4043，4.6489× / 7.0556）、sampling（3.6890× / 5.4043，3.7553× / 6.0476），Huginn greedy（4.3939× / 4.7925，4.3221× / 5.6444）、sampling（3.9387× / 4.3051，4.4553× / 6.0476）。仅为 B1 短测，LCSH greedy 图额外保留验证器分数，主表无此探针。已启动 Gate 2，主表尚未放行。
- Gate 2　A13 runner.py gate2 5 raven 与 gate2 2 huginn 均 rc=0，controller.py gates 最终 gate_rc=0。证据为 evidence/r3-gate2-*.json。按 AR / Pure / LCSH 顺序，Raven B16 每种 32768 输出，峰值均 16，满载 74.02 / 32.97 / 21.23 秒。Huginn B8 每种 16384 输出，峰值均 8，满载 209.88 / 42.38 / 43.27 秒。Huginn B4 尾批每种 8192 输出，峰值均 4，满载 171.21 / 31.74 / 34.41 秒。上述测点回撤均为零。Huginn B8 Pure 的强制 2048 整段 81.91 tok/s（1.05×、AL 2.11），7/8 条在前 635 位已经出现停止符，区分于自然停止主表。
- A13:2 的 Huginn B16 full 真实触发 measure2k.CapacityError（retraction or requested batch did not overlap），KV 限额 24115，最长 16 条满长共 40565 个位置，服务允许 17 请求但 decode 仅观测到 9 和 7 路，无 16 路重叠。无明确 retraction 日志，正常退出。AR 为 capacity，另外两种 blocked_ar。主表会逐单元实测，B4 尾批继续跑。
- 2026-12-28 00:37 新加坡时间，六份 pass.json 已齐且主控返回 0 后，用两机持久窗口在固定共享运行树执行 nohup "$PY" -u "$R/controller.py" control，日志 $W/control-{a12,a13}-5fd83a2299127e577f016b9c98b0ea5bdf2f6d46.log。A12 PID 302566，A13 PID 3275805。两机心跳有效，属于运行中，尚无最终退出码。完整目录 /homes/ruoxi07/local/lcs/data_for_paper/max2048/raven-huginn-dflash2-lcsh-5fd83a2299127e577f016b9c98b0ea5bdf2f6d46/，控制器按绑定、完成点和结算变动导出 status.json 和 3 份 CSV。$W=/homes/ruoxi07/experiments/loopspec/2026-12-27-raven-huginn-dflash2-lcsh-2k。A12 0..7 全忙待机，A13:1、2、5 首次准入均无计算客户且利用率 0。先绑定 Raven greedy、Huginn sampling、Huginn greedy 的 GSM8K B1。1、5 后续竞争 rc=75，保留原 UUID 重试。2 已写出通过监测的原始请求。
- 主表未完成。后续按本轮同一运行 SHA 跟进，已启用本地条件检查。不要将证据提交拉入运行树。完成后重验 56 绑定、72 段、216 状态和同卡条件，取回 3 份 CSV，更新 RESULTS.md、record.md 并推送。当前 RESULTS.md 仅汇总门禁。

## 4/10 · 本地归档与结果复核

- 目的　定时任务的首次检查实际没有挂载当前 Mac 目录和持久连接，任务已暂停。改用本机执行只读远端检查和满足条件后的本地收尾。两台控制器运行正常，原始结果在增加，本轮不修改实验方案和运行树。
- 步骤　经本对话已验证的 ControlMaster 读取进度。只有 56 单元全部封口后才读取正式快照、检查 CSV 和原始归约证据、补齐 RESULTS.md 与记录，在授权范围内提交并推送。完成后自动停止。未完成只更新 Git 外的状态。用户其他改动不入提交。
- 范围　仅在本任务目录增加 finalize.py、test_finalize.py 和记录。运行与主表 SHA 固定为 5fd83a2299127e577f016b9c98b0ea5bdf2f6d46，不向 A12、A13 运行 clone 拉入归档脚本或后续文档。
- 成功标准　拒绝混用 UUID、缺行、错误容量状态、错误输入/草稿、非零回撤、错配倍率和未封口数据。56 绑定、72 个段、216 方法状态完整；只能将 Huginn B16 full 真实容量失败排除，保留 B4 尾段。生成可核查的速度、AL、首差和停止位统计，归档仅限指定文件。
- 风险　长时间测评中本机休眠或 SSH 失效，复用通道失效后不新建独立连接。分支、文件和工作区可能有其他人修改，预检失败拒绝覆盖或推送。大文件只留集群。
- 验证　Mac python3 离线合成全矩阵正反例、test_protocol.py、ruff、compileall、git diff --check。对在跑的真实快照只读检查，核实远端准入、进度和本地未提前写正式表。正式阶段再检查运行 SHA、manifest、门禁、配对和结果，核验推送后的远端 SHA。
- 第 4 轮验证　git diff --check、compileall、test_protocol.py 5 项、Ouro test_profile_contract.py、test_finalize.py 3 项均 rc=0。模拟全矩阵只在临时目录生成，临时 Git 仓库完成 5 文件提交和本地 bare 仓库推送，保留无关的暂存文件。拒绝了错卡、缺失凭据、假 capacity、哈希、速度、回撤等反例。python3 $R/finalize.py /tmp/rhlcsh.KwQyJ5uC 在真实运行数据上 rc=0，复核清单与 6 份门禁，正确识别 0/56，未提前写入 CSV。uvx --offline ruff check rc=1，PLW1510 要求 explicit check，UP017 要求 datetime.UTC。下一轮只修复这些静态检查。

## 5/10 · 归档脚本静态检查

- 上轮提交 177994c5feda7791fc4a3a4915ac443934b43d20，推送和 ls-remote 核实 rc=0。本轮只在 finalize.py 显式设置复用连接健康检查 subprocess.run(check=False)，保留返回码判断，改用 Python 3.11+ 的 datetime.UTC。范围及目的为通过第 4 轮静态检查，行为、发布条件和 GPU 运行树不变。风险为旧 Python 版本兼容，Mac 实测 Python 3.13.3。按第 4 轮原标准重跑静态检查、正反例、临时 Git 和真实未完成快照。通过后启动本地只读进度跟踪与条件归档。
- Mac Python 3.13.3 上 uvx --offline ruff check、compileall、git diff --check、test_protocol.py 5 项、Ouro test_profile_contract.py、test_finalize.py 3 项和 python3 $R/finalize.py /tmp/rhlcsh.KwQyJ5uC 均 rc=0。临时数据分支的 56/56、204 complete + 4 capacity + 8 blocked_ar 仅用于测试结果归档，未写入真实数据目录。现场预检读到 0/56、3 个绑定和两个正常心跳，并比对冻结 manifest 与 6 份 pass.json 通过。后续条件发布仍需等待实测封口。
- 第 5 轮提交 23c3df041983e90a101e1057dfa12705e4cf9d7e，push 和 ls-remote rc=0。Mac 的条件归档命令为 python3 -u $R/finalize.py /tmp/rhlcsh.KwQyJ5uC --watch --publish。每 600 秒用已经存活的 X5 与 A13 或 A12 复用连接读取进度，不登录新会话。状态和日志在该临时目录的 progress.json、archive.log，成功推送后记录 published.json。该进程需要本机运行和复用通道有效，连接失效时只等待，无 SSH 直连回退。任务文件改变或本地与 fork 的 loopspec-test 分支不一致时拒绝自动发布。正式结果仍应以封口后复核和实际 push 回执为准。

## 6/10 · 主表首差补充核对及最后一个单元的重派

- 现场记录　Mac 后台首次 nohup 在工具结束时被回收，已改用持久终端 11954、PID 40603，验证每 600 秒读取进度成功。2026-12-28 17:57 左右新加坡时间，旧三个会话均断开 rc=255。X5 原代理端口拒绝连接，限次恢复仍失败，停止 SSH。23:21 端口恢复可达，重建保活 X5 44137、A13 25567、A12 93887，沿用相同 socket 目录。两机 control 原 PID 未变，绑定和工作树未漂移，期间从 7 个单元推进到 24 个。2026-12-29 02:22 已 55/56，201 个有效、4 个 capacity、8 个 blocked_ar，3 个待做。仅在确认无发布、PID 与参数匹配后结束本任务本地等待进程，防止它与新增记录和人工结算抢写。后续由同一 finalize.py 复核、发布。
- 目的　B1 短测不能代表长序列 greedy 输出。大样本中两种加速均出现较多首差。用实际前缀补证。同时消除未完成的 Raven HumanEval B8 sampling 因 A12:6 被抢占而长期搁置的问题。
- 步骤　保护未完成单元原始证据，不变更既有结果内容。在两控制器暂停取单、心跳无 active、任务与导出锁下，无损归档唯一未结算单元的首轮绑定、进度、points、jobs 和表快照，原 services 留在原位，恢复调度，从 AR 重跑整个单元（full 和 tail 共六点）。原卡若先恢复且已续跑就保留原配对。按两种方法首差相同、各自独有、两者首差不同四组，从每模型 GSM8K B1 greedy 中按输入顺序各取 2 条在第 1 至 127 位有首差的请求，重放到 128 以内，核对已保存的原始输出和同前缀目标分数。
- 范围　只新增本目录 replay_greedy.py 与测试、记录和轻量诊断。新脚本从独立的 Git driver 读入，工作目录、SGLang 模块、主表命令、权重、运行 SHA 和主表归约代码保持原样。服务器只允许 A13:1..7，按共享锁准入与退避。
- 成功标准　主表依然 56 个有效绑定、72 段、216 方法状态，最后一个完整单元单一 UUID，不从旧尝试取局部速度或 token，55 个已封口单元不变。逐案例给出与原请求复现情况、首差位置、两侧目标分数及 BF16 间隔，不能还原的差异不臆断原因。诊断不改变任何主表数据与验收规则。
- 风险　跨卡混合、旧尝试覆盖、诊断污染主表、选样偏差。保留首轮证据和同一运行树，原 UUID 结果全部排除，诊断数据留独立目录，选样仅分析案例。
- 验证　Mac 运行 ruff、compileall、合成分组选例、test_protocol.py 与 test_finalize.py。核验远端清单、固定 git HEAD、sglang.__file__，复用 runner.probe 的 HTTP SSE、回放与目标 argmax 校验；输出 ID 按位置对照原样本。正式锁定与发布沿用 finalize.py。
- 重派　A12:6 由别的进程使用。Raven sampling HumanEval B8 原卡 GPU-0018860f-1a7d-12a8-fd44-1cb92a511fa0 在 tail AR 前退避。暂停并确认两机无 active、55 个已结算，持该 key 与导出锁，仅移动该未完成尝试到共享归档下 superseded/raven-sampling-HumanEval-b8/a12-6-incomplete/，保留原表、完整 jobs、3 个旧点、进度、原绑定、213 个原点散列和原 services，校验后恢复。重派命令 rc=0。A13:1 新获锁并从头复测全部 6 个点，UUID 为 GPU-2fdfd4e0-0061-0667-2ca0-5ea499ad4e02。此尝试不引用旧 AR、原始请求或指标。
- Mac ruff、compileall、git diff --check、test_replay_greedy.py（1）、test_protocol.py（5）、test_finalize.py（3）、Ouro test_profile_contract.py 全部 rc=0。脚本以固定运行树为 cwd，独立 driver 只提供新重放入口。
- 诊断提交 add565e6d2781298cb2eb1fb37cbd779bae7482b，push 与 ls-remote rc=0。A13 单分支稀疏 driver $REPO-driver-add565e6d2 仅签出 replay_greedy.py，origin、branch、HEAD、脚本 SHA256 2661e21979f826e3ede8c1774261ca3c5651516eb8808d69a87de251aa8d9b72 与本机匹配。以干净运行树 $REPO 为 cwd，PYTHONPATH=$REPO/python，sglang.__file__ 指向固定的 5fd83a2299127e577f016b9c98b0ea5bdf2f6d46。执行 $PY -u $DR/$R/replay_greedy.py raven 2 与 huginn 5 均 rc=0。日志 $W/{raven-2,huginn-5}-add565e6d2781298cb2eb1fb37cbd779bae7482b.log。补证独立于计时，未修改主表或先前三道门禁。
- 16 条抽样的 48 个输出前缀与原结果全同。共核对 5982 个目标 argmax，24 处首差全部复现，其中 23 处至少一侧同分，22 处满足双侧前两名且分差不超过一个间隔。Raven 11/102 LCSH 与 Huginn 2/32 Pure 另两处在一侧排至第三且差两个间隔，各候选自身仅移动一个间隔。保留这两个超阈值样例，不能宣称整表逐 token 无损。见 evidence/r6-{raven,huginn}-scores.json 和 RESULTS.md。完整 greedy 的首差、停止位置及四个实际容量服务的现场证据均已归档。已按 SHA256 核验前 55 单元的 210 个点未变和原尝试 3 个点保存完整。等待重派单元后复核全部数据。

### 第 6 轮复核与归档准备

- 诊断结果提交 d1b8fa289c4b06975a4e583cda511290992283ca，git push 与 ls-remote rc=0。A13:1 的 Raven sampling HumanEval B8 已完整重测。A12 结算 17 个单元、A13 结算 39 个。两个后台控制器均已结束，最后心跳均为 pending=0、active={}，后台退出码未单独回收。运行树仍为 5fd83a2299127e577f016b9c98b0ea5bdf2f6d46。
- A13 在固定运行树执行 nice -n 12 "$PY" - "$R" "$ROOT" all，通过 protocol.manifest、inputs、m.batches、old.batch_rows、old.check 逐文件核对冻结输入、历史、生成参数及停止协议，检查服务 preflight、UUID、revision、权重摘要、环境、seed、宽度及预热。逐批重算输入和 raw 哈希，检查所有请求 ID 唯一，old.reduce_rows 重算结果与各方法点逐字段相同。日志 $W/raw-verify-all-$SHA.log，末行仅在全部断言完成后输出。对末行 204 个测点、39,330 份原始批次、60,012 个独立请求 ID 及运行提交的复核 rc=0，见 [重算摘要](evidence/r6-raw-verification.json)。
- A13 上 "$PY" -u "$R/controller.py" export rc=0。重复导出三份 CSV 的 SHA256 保持一致。[封口状态](evidence/r6-final-status.json) 为 56/56、204 complete、4 capacity、8 blocked_ar。Mac 上 python3 "$R/finalize.py" /tmp/rhlcsh.KwQyJ5uC 正式快照只读核验 rc=0。下一步使用同命令加 --publish 归档，保持运行树不变。

## 正式结算

- 2026-12-28T19:17:56.528677+00:00 运行提交 5fd83a2299127e577f016b9c98b0ea5bdf2f6d46。finalize.py 对状态、门禁和 CSV 的核验 rc=0。56/56 个单元已结算，216 个方法段中 204 个有效，共 60,012 个有效请求，零回撤。Huginn B16 整批中有 4 个 AR 容量不足，对应 8 个加速测点缺配对基线。16 个 B4 尾段单独列出。
- 归档前核对每个测点与绑定、result.json 或容量证据、草稿权重哈希、请求数、输入配对、时间、倍速和 AL。CSV SHA256 为 matrix-status.csv 8c651391d66af3600fb00d50d813baaefc87b4654564eedb87d741eefb062534，main-summary.csv dbe8087270d05a6311df3404076c2bde3005e572e646ba48f2624b6af4d5fdfd，excluded-units.csv 57df930f3734a69ad107d5a97f3fd95364550d0b2c0a0f2b57e10e65f5a5d771。
- 轻量证据提交 4f8fa108a4f86d603fd830a3da62f732e8c90a53。首次 git diff --cached --check 因记录末尾多一空行返回 2，移除空行后复查、push、ls-remote 均 rc=0。Mac 上 python3 "$R/finalize.py" /tmp/rhlcsh.KwQyJ5uC --publish rc=0，仅提交两份 Markdown 和三份 CSV，origin/loopspec-test 与本地回执均为 afbfbca42ea5e1b737a5ffc5ad8e43ee72f70568。
- shasum -a 256、git show HEAD、git diff --check、本地 CSV 和文档链接复查均 rc=0。三份文件与 A13 导出及 Git 内容一致。最大文件 main-summary.csv 为 185,834 字节。按每组可配对 full 段独立重算速度、AL 和中位数，Raven 28/28 由 LCSH 领先，Huginn 24/24 由 Pure 领先。已将摘要、greedy 局限和历史测试差异写入 RESULTS.md。本轮止于 6/10，未改动运行树。
