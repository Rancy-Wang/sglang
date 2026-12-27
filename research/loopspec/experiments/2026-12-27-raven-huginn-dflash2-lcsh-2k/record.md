# Raven-Llama-3.2 与 Huginn-3.5B Stage 2 DFlash2 + LCSH 2K

任务 2026-12-27-raven-huginn-dflash2-lcsh-2k，进行中。仅 loopspec-test。基线 caf809e7242eb56fea2fe5c18bbe16b19728bd8f，参照 Dory 49f758fb1e 和 12-20 Track A，未改官方参考实现。预算 10 轮，无正式分支授权。保留工作区已有技能、文档和未跟踪文件。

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
