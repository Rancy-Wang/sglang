# 任务记录：Dory 1.0-4B DFlash2 + LCSH 适配、效率对齐与 2K 主表全空闲卡调度

## 身份与预算

- 任务 ID / 用户请求：`2026-12-23-dory-dflash2-lcsh-2k` — “Dory的一个stage2后的dflash2版本已经训练出来了。请把所有空闲卡继续占上，跑完所有主表内容，并把dory的Dflash代码，LCSH代码写好适配（记住按照总体性原则，适配好模型就行，无需再重写算法代码），对齐效率。适配后把Pure dflash2和lCSH加入主表测试。”
- 状态：进行中
- 代码基线 SHA：`97d8b5daa8043218b29951de23b255d33997280a`
- 参考 LoopSpec SHA：`41aa710ed7c9ce908cffa03597be5d1df19d7b56`
- 分支：`loopspec-test`
- 已用轮次：6/10（沿用交接预算，含四机扩容）
- 用户新增预算或正式分支批准：无（严禁触碰正式分支 `loopspec`）

## 修改前计划

1. **修改目的**：
   Dory Stage 2 DFlash2 checkpoint（`/homes/ruoxi07/models/NVIDIA-Nemotron-Labs-Dory1.0-4B-DFlash2-onpolicy100k`，`model.safetensors` SHA-256 `6f2e9b8cdce5349bfa0a721174798ab6b229770f95f6c03968b05a1ef170a754`）已就绪，Pure DFlash2（`--speculative-algorithm DFLASH`）已在 `362c68c49e` 适配验证。本任务遵循“仅做通用模型侧与接口适配、不重写 LCSH 算法代码”原则，为 Dory 1.0-4B（`total_ut_steps=4, per_loop`）打通 `LCSH + DFlash2` 推理与效率对齐，并占满 A10/A11/A12 全部空闲 A100-80GB GPU 推进 2K 论文主表（含 Track A 剩余单元及新增 Dory `dflash2` + `lcsh-dflash2`）。
2. **修改步骤**：
   - 建立 A11 持久 ControlMaster，备份归档 Track A 被 `wenkunh` 阻塞在 A13 `2/3/4/6` 的 6 个残缺绑定以立即释放 A12 空闲卡。
   - 在 `DoryConfig` / `DoryForCausalLM` 中允许 `LCSH`、加载权重时刷新缩放 `_dflash_head`、扩展 `DoryBackbone.section()` 支持按深度/行切片/多深度通用捕获逻辑 tap（无硬编码层号）。
   - 在 `RecurrentRunner` / `RecurrentScheduler` 中支持 extend/prefill 阶段跨 `pre`/`core`/`post` 通用捕获 `capture_recurrent_taps` 并透传至 `finish_recurrent_prefill`。
   - 在 `lcs_utils.py` / `lcs_info.py` / `lcs_worker.py` 中解耦 `private_kv` 与 legacy `r32` 及 `use_shallow_head_context`，复用 `get_dflash_lm_head()`、`get_dflash_noise_embedding_scale()` 与 `logical_attention_layers` 校验，兼容 `20Q:5KV` GQA，`SharedPagedTailAttention` 对 `dim=256, rows>5` 采用 `group=2`（保持 `br=32`），开启 Dory greedy phase-0 early pivot 与 `strict_hybrid_head`。
   - 新增 CPU 单测 `test_dory_lcsh_unit.py`、GPU 对齐与效率验证脚本 `verify_dory_lcsh.py` 及多机共享锁 2K 主表脚本（`protocol.py` / `runner.py` / `controller.py`）。
   - 在 A10 干净独立克隆 `/homes/ruoxi07/repo/sglang-dory-dflash2-lcsh-2k` 上完成 tap 一致性、greedy/sampling 正确性、CUDA Graph 与 `B=16, L=2048` 容量门禁、效率对齐与 Ouro 回归检查，随后在 A10/A11/A12 全部空闲卡启动 2K 主表。
3. **修改范围**：
   - `python/sglang/srt/configs/dory.py`
   - `python/sglang/srt/models/dory.py`
   - `python/sglang/srt/model_executor/recurrent_runner.py`
   - `python/sglang/srt/managers/scheduler_components/recurrent.py`
   - `python/sglang/srt/speculative/lcs_utils.py`
   - `python/sglang/srt/speculative/lcs_info.py`
   - `python/sglang/srt/speculative/lcs_worker.py`
   - `test/registered/unit/spec/test_dory_lcsh_unit.py`
   - `research/loopspec/experiments/2026-12-23-dory-dflash2-lcsh-2k/`
   - **明确非目标**：不重写 `selector_tail` / `verify_block` / `PagedMQAttention` / `DFlash2DraftModel` 算法核心；不触碰正式分支 `loopspec`；不修改运行中的 Track A checkout `/homes/ruoxi07/repo/sglang-01a26ffa-max2048`；不碰 `A13:0` 及他人进程。
4. **预期效果**：
   - Dory `LCSH` prefill 与 decode 5 路 tap `[7, 47, 67, 87, 94]` 与 Pure `DFLASH` 比特级一致（`max_abs_diff == 0.0`）。
   - Greedy / Sampling（`T=1.0, top_p=0.7`）正确、停止条件 `[2, 11]` 一致、`num_retractions == 0`、`B=1/2/4/8/16` 全尺寸捕获 CUDA Graph（含 `SGLANG_LCS_PRECAPTURE_SAMPLING=1`）、`B=16, L=2048` 满载 `32768` output tokens 零抢占。
   - 同卡配对下 Dory `LCSH` 效率与 Pure `DFlash2` / `LCS` 对齐；Ouro-2.6B `LCSH` 无回归。
   - A10/A11/A12 全部空闲 GPU 投入 2K 主表测试。
5. **风险**：
   - `SharedPagedTailAttention` 在 `dim=256, rows=9` 下的寄存器/共享内存占用（用 `group=2` 维持 `br=32` 规避，并在 A10 实测 profile）。
   - `lm_head` 缩放融合与 `noise_embedding_scale` 精度差异（通过 `get_dflash_lm_head()` 与 `noise_embedding * scale` 对齐 Pure `DFLASH`）。
   - 多控制器并行时的 GPU 锁竞争或跨 SHA 混拼（复用 `BASE/locks/<uuid>` 原子锁，各组严格单一 SHA 与同卡 AR 配对）。
6. **验证计划**：
   - 本地：`python3 -m py_compile`、`pytest -q test/registered/unit/spec/test_dory_lcsh_unit.py`、`git diff` 审查。
   - 远端（按 `A10 > A11 > A12 > A13 > X5` 优先选 A10，经 X5 ControlMaster）：核对 `sglang.__file__` 与 SHA，执行 `verify_dory_lcsh.py`（Gate 1 tap parity、Gate 2 AR/DFLASH/LCS/LCSH 正确性 + 容量 + `B=1/2/4/8/16` 效率对比 + `SGLANG_LCS_CYCLE_PROFILE=1`、Gate 3 Ouro 回归）。

## 候选记录

- 轮次：1/10
- 修改前证据与假设：Pure DFlash2 已在 `dory.py` 实现 `get_dflash_lm_head()`、`get_dflash_noise_embedding_scale()` 与 `DoryBackbone.section()` tap 捕获；`lcs_utils.py`/`lcs_info.py`/`lcs_worker.py` 原先将 `private_kv` 等同于 legacy `huginn_raven` R32，导致 Dory LCSH 无法复用标准 `DFlash2DraftModel` 与 `R32CycleGraph` 捕获。假设解耦 `private_kv` / `r32` / `use_shallow_head_context` 并补齐通用 `capture_recurrent_taps` 即可完整适配且保持零算法重写。
- 具体修改：待提交（Step 1 进行中）
- 所选实验机、账户、跳转方式、跳过高优先级机器的原因：A12（用户于 `2026-12-23 11:36+08` 明确指令：“别占用A10的卡，先只占用A12-A13所有空闲卡”，故跳过 A10/A11；在 A12/A13 全部空闲 A100-SXM4-80GB 上执行，严禁触碰 `A13:0` 及他人进程），账户 `ruoxi07`，经 X5 ControlMaster 跳转。
- 远端仓库、模型、环境与日志绝对路径：
  - 仓库：`/homes/ruoxi07/repo/sglang-dory-dflash2-lcsh-2k`
  - 目标模型：`/homes/ruoxi07/models/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16`
  - Draft 模型：`/homes/ruoxi07/models/NVIDIA-Nemotron-Labs-Dory1.0-4B-DFlash2-onpolicy100k`
  - 验证日志：`/homes/ruoxi07/experiments/loopspec/2026-12-23-dory-dflash2-lcsh-2k/round1-a12/`
  - 主表输出：`/homes/ruoxi07/local/lcs/data_for_paper/max2048/dory-dflash2-lcsh-<sha>/`
- 本地提交 SHA / origin SHA / 所选实验机 SHA：待记录
- 模型、配置/hash、recurrence、dtype、seed、sampling、backend：`Dory1.0-4B-BF16`, `n_recurrent_loops=4, per_loop, post_kv_repeats=1`, `bfloat16`, `seed=0`, sampling `T=1.0, top_p=0.7`, `triton`, `STOPS=[2, 11]`
- GPU UUID/占用、Python executable、包路径和版本、环境或镜像：待记录
- 命令与退出码：待记录
- 日志及输出路径：待记录
- 正确性（token ID、首个差异、cache/rollback、sampling）：待记录
- 性能（prefill/decode/E2E、token 数、tokens/s、accept/restart、显存）：待记录
- 验证结论：未执行
- 下一步：完成 Step 1–2 修改、本地验证与提交后在 A10 执行 Round 1/10 验证。

## 最终汇报

- 待完成。

## 2026-12-23 交接与 1/10 复核

本次以用户交接明确指定的 1/10 为起点，保留 49f758fb1e 至 c2b57719d658ebfd7bf62cae1ba2a48cfd146552 的所有历史提交与早期失败。原计划中多机范围及旧的下一步已被用户最新要求替代。当前仅 A12 0–7 与 A13 1–7，禁止 A13:0，排除 A10/A11。原 Track A 和 LoopCache 各自计数不变。

- UTC 03:53:56，经同一 X5 保活跳板，核实 UID、cwd、argv、heartbeat、stdout、进程会话、旧仓库 d10137c0ea 与 6 项归档后，仅向 A12 3815339 pidfd 发送 SIGTERM，原环境原命令续启 campaign2k.py control 为 2741603，退出检查 0。四个独立 worker 2106276、2610002、3784379、3817360 均保留。A12:3 领取 ouro14-greedy-HumanEval-b2，A12:5 领取 ouro14-sampling-MATH-500-b1。A13 211549 存活。未改旧检出。
- 已核对 7 份运行时差分。Dory 仅启用四圈 per_loop，经原生捕获接口传 pre/core/post，沿用验证、残差、KV、selector 和 CUDA Graph。gate1e/parity.json 的 64 token 五路特征及 logits 最大绝对差均为 0。原 helper 无 token_rows，gate1 至 gate1d 留存。gate3.log 中 Ouro 两模式 216.29/185.64 tok/s，接受长度 5.3125/4.7222。原 6/6 为交接证据。独立 sha256sum 权重与配置均符合 protocol.py 固定值。
- A12:0 的 lcsh_sat 与 A12:5 的 fast 均已完成双模式 16×2048、32768 输出、峰值 16、零回退。A12:2 的 gate2_paired 仍跑，已在核实其私有锁、GPU 客户端与父进程后为 2644799 按 pidfd 生命周期使用原 devices.lease 增补共享锁，避免换挡重入。不同物理卡的数值不用于倍率。512 token 长 Greedy 的原脚本只统计整句不同数，尚不足以判别首差来源，不作严格一致结论。

## 2/10 修改前六项计划

1. 目标是确保同卡调度与容量统计正确，检验 Dory Pure 的验证分块开销，消除 Ouro 可选关闭浅层特征时空掩码回归。
2. 仅为 Dory DFLASH 八槽目标验证在 SM80 提供更窄的现有 Triton tile，用同卡同输入对照选档，保留掩码和 KV 语义。修正 gate1 token_rows。用现有独占锁、放行证据、轮询与子任务身份保护 Track A 在途单元。
3. 范围限 srt/layers/attention/triton_backend.py、kernels/ops/attention/extend_attention.py、srt/speculative/lcs_info.py 和 lcs_utils.py 的接口分支、本目录编排、单测与记录。无算法重写，不改原主表工作树。
4. 成功标准为 60 单元、30 组、38 分段、114 逻辑方法段、204 分片方法点。B16 满载、正确性与零回退不放宽，收益需实测，未证明更快不启用优化。验证同卡 AR，无跨版本拼接。
5. 风险包括 NFS 争锁、重启后在途子进程不在 heartbeat、跨批 BF16 首差、调用路径未命中和空卡被他人使用。遇竞争只退出私有服务，保留证据。
6. 本机 compileall、ruff、单测、git diff --check。新干净检出复核 SHA、包路径、manifest、权重和输入。A12/A13 按共享锁拿卡，先同卡验证小样本、实际图回放、两种方法双模式饱和与 Pure A/B，再自动进入正式 SSE 同卡配对。

### 双机接管与同卡诊断

- 两机经 X5 连接，使用原有隔离环境 `/homes/ruoxi07/experiments/loopspec/2026-12-04-ouro-dflash2-b8-full/venv/bin/python`。旧轨 `d10137c0ea` 控制器 A12 2741603、A13 211549。UTC 04:02，A12:1 原任务 ouro14-sampling-GSM8K-b1 结算，Track A 累计 128/300、632/722 逻辑方法段。已结单元中有 4 个 capacity、8 个 blocked_ar 物理点，不能把 settled 当作方法全部实测。A12:2 的临时验证曾在换服务时被旧调度器预绑定 3 个单元，均因共享锁退让，04:03:41 复核三者正式 raw 都为零。未删除任何归档或改写原绑定。
- 按用户要求核对 `362c68c49e`。该提交为 Dory 验证报告。Ouro 的 `pure_cli/ouro_pure_alias.py` 将 DFLASH2 转至 DFLASH 并仅允许 Ouro 权重。Dory 使用同一 DFLASH 原生 worker 与 8 槽草稿，Dory 专用的四圈配置与原 Track A 相同。使用 Triton、8 splits、BF16、PyTorch sampling、page 1、禁用 radix / overlap，静态显存比例 0.85，context 8192，max_total_tokens 65536，B16 时 max_running_requests 17。Ouro 专属 LM head、sandwich 与 rounding 配置不适用于 Dory。A12:2 的 Pure Greedy 日志中 507 张量、target 与 draft 均捕获 1/2/4/8/16，selector 已折叠，40 条 Decode batch 均命中图，21 条图外记录是 Prefill。B16 饱和 Greedy 135.60、Sampling 119.18 tok/s，峰值 16，无请求回退。
- 重用 `c2b57719d6` 的 verify_dory_lcsh.launch_server、共享 UUID 锁与 sampling_guard，A12:1 对 LCS 和 LCSH 同开 SGLANG_LCS_CYCLE_PROFILE=1。日志和逐请求证据在 `/homes/ruoxi07/experiments/loopspec/2026-12-23-dory-dflash2-lcsh-2k/round1-a12/r1-ab-1/`，见 [同卡阶段统计](round1-profile.csv)。MATH-500 前 B 条、Greedy、32 token 预热、上限 512，以下为诊断值，不计入正式 2048 汇总。

| B | 方法 | 整批 tok/s | 活跃 tok/s | 接受长度 | 四阶段 replay 合计 ms | 尾图 ms | 全员活跃结束至最后完成 s |
|---:|---|---:|---:|---:|---:|---:|---:|
| 8 | LCS | 457.99 | 511.57 | 3.476 | 53.29 | — | 1.330 |
| 8 | LCSH | 503.25 | 566.56 | 4.656 | 62.23 | 1.665 | 1.675 |
| 16 | LCS | 799.02 | 858.89 | 3.482 | 62.92 | — | 1.501 |
| 16 | LCSH | 787.66 | 875.77 | 4.532 | 79.59 | 2.025 | 2.040 |

仅取该 B 全行活跃的 GPU Events。四阶段 replay 为各自中位数之和，model / post / lm_head 为嵌套计时，不能叠加。B16 接受长度约 +30.2%，每轮回放约 +29.7%，额外 18.69 ms 里约 16.67 ms 来自较宽的四阶段主图。尾图内 selector 仅约 0.675 ms。所有行均达到 512，LCSH 最后部分多耗 0.539 s，抵消全员活跃部分少用的 0.392 s。暂不改动选择器和验证算法。

### 2/10 实施与部署

- `189c26a40392af4f2b50c8a8f82c59862b03e6a4`，仅向 origin/loopspec-test 推送。除任务脚本、单测与记录，改动为 Dory 的 DFLASH TARGET_VERIFY 可选 SM80 16×64 / 4 warps 分块、保留原 Ouro 消融零特征缓冲区和原有非 DFlash2 pivot。默认通用参数不变，Dory 单独 A/B 决策。同卡 16×128 要求输出 token、停止原因均一致，整批与活跃吞吐均更快才选小块。正式测量关闭周期 profile。修正 gate1 辅助参数和 34→38 逻辑段分母。OOM 或容量不足只留失败证据，不结算，不换 B。
- 本地 python3 -m compileall -q、git diff --cached --check、ruff check --isolated --select F,E9 --ignore F841、python3 test_increment.py 均退出 0，4/4。初检 F 报告旧内核未使用局部变量 offs_n 和 4 个无用导入，已清理导入，未改无关旧内核。新检出 `/homes/ruoxi07/repo/sglang-dory-dflash2-lcsh-2k-r2` 通过 git pull --ff-only 指定 SHA，工作树干净。A12 同脚本 4/4，A13 CUDA_VISIBLE_DEVICES 为空执行 pytest -p no:cacheprovider -q --disable-warnings test_dory_lcsh_unit.py test_hybrid.py，9 passed，22 warnings，退出 0。torch 2.14.1+cu130、triton 3.8.0、transformers 5.19.0、sglang 0.5.22。
- controller.py prepare 退出 0。新归档 `/homes/ruoxi07/local/lcs/data_for_paper/max2048/dory-dflash2-lcsh-189c26a40392af4f2b50c8a8f82c59862b03e6a4/`。manifest SHA256 `58a8b8cf17e8f2a0079bdef79c1f13c9851ffa9d7fbefdf64770a9593d6e0cac`，权重 SHA256 `6f2e9b8cdce5349bfa0a721174798ab6b229770f95f6c03968b05a1ef170a754`。原有 7 集文件与模板独立复制并核验哈希。主表所有分片锁定 host/index/UUID、提交、manifest 与每批输入，AR 输出固定 MT-Bench 的第二轮历史。16 个 BBH 子片合并前按键逐一核验同卡 AR，按 token 与秒数分别求和。全表 60 单元，204 物理方法段，114 逻辑方法段。
- UTC 04:06 两机独立 setsid 控制器 A12 2833130、A13 2683085。每轮检查后休眠 1 秒，另查原主控重启前的独立 worker，准入后通过 BASE/locks/GPU-… 独占并复查，m.devices.supervised 每服务保护。同一块卡必须无进程、pmon 明确空、util=0、A12 ≤4 MiB 或 A13 ≤32 MiB，A13:0 永久排除。A13:2 虽显示 0% 但显存 54 MiB 且 pmon 有 4 个图形进程，排除。A12:1 在剖析结束后由新控制器自动进入门禁 0，正式执行仍以四项 pass.json 为准。

- 补充 CPU 核验退出 0，A13 的 test_hybrid.py（head、条件 q、Greedy、前缀、残差和拒绝后缀）、test_2k.py 7/7、test_increment.py 4/4。第 1 轮 A12:2 同卡套件已结束，独占锁按 pidfd 正常释放，2 号卡接续 Gate 2。逐服务核查 preflight 见 [round1-gates.csv](round1-gates.csv)，47408a2730、7ddbc70ce1、1976e6ff9c 到 c2b57719d6 仅改验证辅助脚本，运行时代码相同。A12:5 附加 LCSH 启动中曾受让卡保护中断，不纳入通过证据。
- A12:1 第 2 轮 Gate 0（1797998839488512918）同卡 16×128，按 MATH-500 输入长度降序，默认 64×64/8 与候选 16×64/4 的整批吞吐分别为 214.07 和 774.85，活跃吞吐 257.60 和 1081.52，0 回退。首个输出均与 AR 相符，但两种 Pure 输出之间有 9/16 条出现后续差异。门禁拒绝采用该候选。与 AR 相比默认 10/16，候选 8/16，不能据此证明差异全是 BF16。保留本轮门禁证据，不启动本轮正式服务。

## 3/10 修改前六项计划

1. 目标是找到不改变目标验证结果的较快实例，区分 Triton 归约顺序与服务调度差异。
2. 固定 Q、K、V、索引、位置、窗口，实测同一 extend 内核的多个 SM80 配置。候选先验证输出逐元素相同，再做同卡端到端对比。
3. 范围为上轮两个 attention 文件的分块参数、任务目录内的 CPU 测试、GPU 诊断和准入编排。沿用原算法和主表协议。
4. 成功标准为滑窗与全注意力逐元素一致、同卡 16×128 的完整输出和停止原因相同、整批与全员活跃同时提速，四项 16×2048 继续强制 32768 输出、峰值 16、无回退。
5. 防止共享锁跨轨竞争、异步请求带来的批形变化、未获验收的配置混入正式数据。上轮仅结束本轨放行，保留所有旧数据。不得占用被排除的卡。
6. compileall、ruff、test_increment、CPU 非回归、全新独立检出和 manifest。通过原有准入和让卡保护执行 CUDA Graph 微测与 HTTP SSE 复验，保留原始证据，按新提交单独归档。

### 3/10 复验与运行

- 运行版本 `6dbf9f2b457d942716edd130acd6fb00b0c493fc`。本地 compileall、ruff check --isolated --select F,E9 --ignore F841、git diff --cached --check、test_increment.py 6/6 均为 0。A12 在 `/homes/ruoxi07/repo/sglang-dory-dflash2-lcsh-2k-r3` 执行 git pull --ff-only 指定 SHA，确认新检出、分支和 sglang.__file__。prepare、队列单测退出 0。A13 复核共享检出，CUDA_VISIBLE_DEVICES 为空，原 Dory 与 Hybrid pytest 9/9、test_2k.py 7/7、test_increment.py 6/6，退出 0。
- 两机 manifest SHA256 均为 `cab95f42fc7590f52c2295d28a1e595964b22660a96bb569747c1faceaae3a03`。根目录 `/homes/ruoxi07/local/lcs/data_for_paper/max2048/dory-dflash2-lcsh-6dbf9f2b457d942716edd130acd6fb00b0c493fc/`。UTC 04:17 通过 setsid 启动 controller.py control，A12 2917673、A13 2727098。两个新主控均独立持有本轨主机锁。原第 2 轮 pause 后等待在测项自然结束，通过该轮 probe.lock 保留未启动项，未运行正式点。核验第 2 轮主控 PID、uid、argv、cwd、输出、无活跃子进程和新心跳后，按 pidfd 退休两个空闲旧主控，所有门禁原件保留。Track A 2741603 与 211549 未受影响。
- A12:1、2 的新门禁 worker 为 2925371、2927883。A12:7 原 Huginn Sampling GSM8K 完成后，3.58 s 内完成新轨入场复查，worker 2932172。A12:7 以本轮提交的 gate1_tap_parity 内嵌代码在 devices.supervised 下直接运行，退出 0，64 token 的五个 tap 及 logits 均为精确 0 差异，证据在 taps/parity.json。
- A12:1 通过 12 组固定 BF16 输入、同一 CUDA Graph 回放方式评估 6 种配置，见 [72 条核对照](round3-tiles.csv)。布局写成 query 行数 × warps，KV 列数固定为 64。默认 64×8 和候选 32×8 在 12 项上完全相等，16×4 在 B16 下有 13 个 BF16 元素差异。B16 采用 1024 滑窗、前缀从 1020 跨到 1035 时，默认中位 4.9747 ms，32×8 为 0.3698 ms。证据支持默认滑窗分块存在开销，未采集硬件寄存器 spill 计数。
- 短对照沿用 MATH-500 最长的相同 16 条输入。仅诊断时以单个预分词 SSE 批次固定送入顺序，重用 bench.http_metrics 和 bench.counts，正式任务维持原并发请求。默认与 32×8 生成 2048 个 token 全相同，544 个活跃行周期，接受长度 3.7353，整批 207.396→726.011，活跃 259.279→1003.651 tok/s。新旧 Pure 分别相对 AR 有相同的 8/16 首差，最早零基位置 15。LCSH 对 A12:2 自有 AR 为 10/16，最早位置 2。固定长度均无停止差，不能代替自然 EOS 一致性验证。参见 [逐行审计](gate-first-diffs.csv)。
- A12:2 的旧 Track A 在轮间切换时因 UUID 已持锁出现 FileExistsError，3 个旧单元均在等待约 15 分钟的重试。04:24:33 在新门禁释放后核实零原始点、原绑定、当前进程与实时准入，使用旧提交已有的 campaign2k.spawn 在同卡续跑 dory-sampling-MATH-500-b16，PID 2974967。主控仍在，未改旧检出和原始绑定。新主控的 heartbeat.primary 识别了此独立 worker。其余两个原绑定 dory-greedy-GSM8K-b1 与 raven-greedy-MATH-500-b8 暂等此卡，保留前六集优先级。

### 正式启动与保护检查

- UTC 04:27:17，当前提交通过 4/4 容量门禁。四项 `gates/{0,1,2,3}/pass.json` 各 32768 输出、峰值 16、0 回退。A12:1 Pure Greedy / Sampling 使用 32×8，531.64 / 429.44 tok/s。A12:2 LCSH Greedy 674.08，A12:7 LCSH Sampling 520.86。A12:7 上额外以相同输入和采样参数复核 AR，413.70 tok/s，倍率 1.259×。原始计数见 [满载门禁](round3-saturation.csv)，各轮素材见 [诊断索引](verification.csv)。同卡比较以 UUID 和输入哈希为准，其他行不拼接分母。
- A12:7 使用同一版 verify_dory_lcsh.gate3_ouro_smoke 复跑 Ouro-2.6B v2。Greedy 215.71 tok/s、5.3125，Sampling 185.15 tok/s、4.7222，均 256 输出、0 回退，与交接版同口径接受长度相同。该短冒烟不替代其他模型完整回归。
- A12:1 主表 dory-greedy-AIME25-b1 由 PID 2925371 接续，A12:7 dory-sampling-AIME25-b1 由 PID 3004463 接续。两机回读 runner.gated、环境、manifest、主表绑定和服务 preflight。UTC 04:28:47 逐卡核对两轨 11 个 worker 的 PID、共享锁 owner、实际主机、UUID、服务 revision 全部一致，两轨活动集合无重叠。A12 0/2/3/4/5/6 与 A13 1/5/7 为原主表，A12 1/7 为新增轨。A13 2/3/4/6 有外部使用，未接触 A13:0、A10、A11。控制器存活，退出码待最终结算。
- 复核 7 个数据集独立副本与原文件逐项哈希匹配，样本数 30/80/164/500/500/1319/6511（AIME25、MT-Bench 两轮、HumanEval、MATH-500、MBPP、GSM8K、BBH）。核对 generation_config 的 [2, 11] 和模型参数，重新构建三种启动命令只在 Pure 指定 32×8。Git 内仅同步 [204 行启动快照](matrix-status.csv) 和轻量证据，持续进度以同 SHA NFS 根目录下 status.json、matrix-status.csv、method-points.csv、main-summary.csv 与各服务原始文件为准。
- UTC 04:31:31 复核 AIME25 两种模式的 `jobs/<key>/full/ar/raw/00000-0.json`。均已从 pending 经守卫确认写入 raw。runner.check、输入 token 列表、输入摘要、设备、请求计数、HTTP SSE、停止配置和文件 SHA256 都已复查，2 条各 2048 个输出、0 回退。Greedy 32.708、Sampling 32.451 tok/s，仅为 [首请求](first-ar.csv)，不是组均值。Track A 为 129/300 与 636/722，新轨 0/60，两组进行中。原轨与新轨后台控制器持续轮询，两机 PID 和绑定一致，剩余任务尚未完结。结果及门禁局限见 [RESULTS.md](RESULTS.md)。

## 2026-12-24 四机扩容 · 4/10 修改前六项计划

基线 f79811b8a65a4c8c8d8df17f54e817a402f5f850。用户本次明确授权 A10:1–7、A11:0–7、A12:0–7、A13:1–7。两轨分别沿用 6/10 和 4/10。
1. 目的为在不打断 A12/A13 的 15 个 worker 下扩容，避免已绑定的慢单元阻塞其他卡的 BBH。
2. 核实 A10 旧 128-token 空闲守护并用 pidfd 定点退役。先在独立 driver 检出预检，再按 A12/A13 主控热切换、导出核验、A10/A11 双轨接入的顺序部署。A10:0 全程保留，A13:0 排除，A11 仅监测并等待四项判空。
3. 涉及两个实验目录下的 matrix2k.py、campaign2k.py、protocol.py、controller.py、调度辅助及单测和记录。改为按未绑定的非 BBH 任务判断优先级，控制器识别存活的独立 worker。只改调度，不改模型、算法、测量口径、冻结检出、原始结果和 manifest。
4. 验收需两轨原 SHA、输入、目录、绑定和同卡 AR 不变。七张 A10 卡各有独立服务和 >80% 利用率，A11 避让外部作业，原卡 worker 延续，A12 导出可识别新绑定。已确认两版 python/sglang 相差 31 个文件，应在各自实际运行目录逐一比对对应提交，并单查本次 driver 增量为空。
5. 风险包括跨轨争用、父进程重启后子进程失联、NFS 锁竞争及旧导出拒绝新主机。保留 UUID 共享锁和服务让卡守卫，在派发前跨轨互斥，锁后复查实时 GPU 状态。只向核验后的旧主控 PID 发 TERM，不向进程组发信号。
6. 本地执行 ruff、compileall、unittest、git diff --check。经 X5 复用四机终端，只用 loopspec-test 推送和 Git 检出。检查 sglang.__file__、manifest SHA、用户、端口、内存、GPU、compute-apps、pmon、心跳、绑定、serving preflight 和 CSV。保持 2048 上限、原模板和停止条件、双模式、零回退与同机 UUID 配对。

### 4/10 结果及 5/10 修改前计划

- 候选在本地 f79811b8a6 基础上验证。原 A10 的 5 个 PID 及另 16 个重复实例均属 ruoxi07，12 月 15–16 日以独立 SID 启动，日志位于 f4df24412 或已 pause 的 38ef3afe0。旧表无 A10 运行点，后续 paired-20261217 为 48/48。首次同时检查时遇到短时 nvidia-smi 查询，未发信号。逐个等到查询结束并复核后，仅向 21 个核准空闲旧守护的 pidfd 发 SIGTERM，退出 0，剩余 0。身份快照见 /homes/ruoxi07/experiments/loopspec/2026-12-20-paper-main-2k/scale-20261224/idle-a10.json。
- 本地 compileall、ruff format --check、diff --check、两套 unittest 11/11 和 6/6 退出 0。仓库默认 ruff check 退出 1，测试文件有 23 个 C408，含既有写法。未部署该中间候选。
1. 清除测试代码的字典构造规范问题。
2. 逐项替换仅含命名参数的 dict 调用，格式化并审查 diff。
3. 仅限两套 test_2k.py、test_increment.py 的上述写法和记录，保留前一候选调度逻辑。
4. 要求默认检查零错误且全部 17 项仍通过，四机验收条件保持。
5. 防范误改字典键值和测试强度，不采用忽略规则。
6. 重跑全部离线命令，按上轮顺序在 X5 后四台机器实测。

### 5/10 部署与 6/10 修改前计划

- 本地、origin 与独立 driver /homes/ruoxi07/repo/sglang-2k-driver-d9bf2276ec 一致，提交 d9bf2276ec83b43c66dfc8bfc69437503f2f6bb1。默认 ruff、格式检查、compileall、diff --check 和 17 项单测退出 0。四机分别在各自冻结 cwd 以对应 PYTHONPATH 跑 11+6 单测、门禁回读和 sglang 路径检查，全部通过。未重新运行任何门禁 GPU 任务。
- 06:53 UTC 只向核验后的 A12 2741603/2917673 与 A13 211549/2727098 主控 PID 各发一次 TERM。切换前后 15 个 worker 的 PID、启动时间、绑定和 UUID 锁相同，子进程独立 SID。A12:3 在切换前已自然退出旧单元，原日志 exit 0，改由 2464568 接续。两台旧主机先启动，A12 重新导出后才启动 A10/A11。06:54:30 UTC，A10:1–7 获得 Track A 首批 7 个 BBH 分片，状态 CSV 新增 29 个绑定方法点，A11 全卡避让 siqic。06:55:43 七卡利用率为 96/92/92/92/99/98/97%，各有一个自有 sglang::scheduler。06:56:49 审计 71 条 AR 原始请求通过，含 2048 长度和自然停止，所有回退为 0。见 scale-20261224/a10-confirmed-1798095409294784108.json。
- 06:56:13 UTC，A12 Dory 主控一次捕获 unexpected or duplicate worker，跳过该轮，下一轮恢复，服务和唯一 UUID 锁正常。只读采样复现 PID 2552973 在 SID 1470398 短暂继承 runner.py 命令行，2 ms 后是 nvidia-smi 查询。没有重复推理、KeyError 或主机范围异常。
1. 消除 fork 到 exec 之间的重复检测误报，保证持续巡检。
2. 读取 ps 的 pid、sid 和完整命令。所有正式 worker 都以 start_new_session 创建，只认独立会话首进程，同时接管第一版独立 driver 启动的 worker。
3. 仅改 campaign2k.py 的进程识别、test_increment.py 和两处记录。保持资源范围、真实冲突检查、双锁、运行时及数据不变。
4. 继承命令行的子进程不重复计数，两个真实会话抢同卡仍须拒绝，切换前后核对 22 个自有 worker。
5. 风险是漏识别旧路径，部署前新旧扫描结果应与账本一致，旧 driver 保持原位，保留外部竞争让卡。
6. 默认 lint、compileall、unittest、git diff 及四机干净预检，分轨仅切换自有控制器，检查两轨心跳、实际进程与导出。

### 6/10 四机接管验收 · 2026-12-24 15:03 UTC+8

- 最终调度提交 `9b124e0510a68e6580ced1d7ee7b25638e6255f4`，独立稀疏检出 `/homes/ruoxi07/repo/sglang-2k-driver-9b124e0510`。两轨共用 CARDS 和按 PID/SID 的检查。默认 Ruff、格式、compileall、diff --check、11+7 项单测，本地及四机的适用检查均退出 0。验证守卫的 fork 子进程不会重复计数，不同 SID 的真实重复 worker 仍触发拒绝。
- 仅主控按轨逐一替换，保留 22/22 个独立 worker。原 Dory 的 14 个 worker 继续使用 `6dbf9f2b457d942716edd130acd6fb00b0c493fc`，其余 8 个为 Track A `d10137c0ea0ea5743f51e4e85d2ecda45e2b0571`。各自冻结目录相对指定 pin 的 python/sglang 均为零差异，本次两次 driver 提交也未改动 python/sglang。两版历史树本来相差 31 个文件，按运行目录分别核对。Dory manifest 仍为 `cab95f42fc7590f52c2295d28a1e595964b22660a96bb569747c1faceaae3a03`。
- Dory 28/60 单元结算，120 个物理方法点完成，30 个绑定待完成、54 个未绑定。A12 实际导出已验证，状态及 CSV 同一口径。两轨使用原 NFS 根目录和已有 AR 配对。A10 首批由 Track A 领取 7 个 BBH 片。A11 两轨处于全忙避让，实际空卡释放尚待发生。新一版无重复 worker 或导出异常。

| 主机 | Track A 主控 PID | Dory 主控 PID | 运行 worker | 状态 |
|---|---:|---:|---:|---|
| A10 | 2918578 | 2920582 | 7 | 1–7 号卡均为 Track A BBH。0 号保留 |
| A11 | 2707445 | 2708471 | 0 | 原 8 个 siqic 计算进程仍在，双轨轮询 |
| A12 | 2577791 | 2580369 | 8 | Track A 在 2 号卡，另外 7 卡为 Dory |
| A13 | 3295603 | 3305235 | 7 | 1–7 号均为 Dory，0 号排除 |

[四机部署、原始证据路径和 471 条 A10 首批核验](../2026-12-20-paper-main-2k/record.md)。控制器持续派发，保留全部 2K 原始记录、冻结提交和同卡规则。正式分支未晋升。

## 2026-12-24 取消 BBH · 7/10 修改前六项计划

1. 按 23:25 UTC+8 指令撤出所有 BBH，继续按原 GPU 和输入完成六个数据集。已先停四机八个调度进程，再让经过 PID、会话、UUID、锁、服务日志及绑定核实的 27 个 BBH worker 退出。
2. 保留完整冻结矩阵和 manifest 的逐字节校验。派发、绑定恢复、心跳、完成判定和 CSV 只看活跃单元。对已绑定、已结算及未领取的 BBH 均拒绝派发，另列排除清单。
3. 修改 runner.py、controller.py、test_increment.py 和共用的 Track A 队列工具、记录和轻量汇总。只在 loopspec-test 开发并单独检出 driver。两个 runtime、manifest、原始记录和权重不动。
4. 有效 28 单元、108 方法段，排除 32 片。只在 A12 运行控制器，本轨只跟进 1、5 号卡原绑定直至结算。其余机器不重启。
5. 主要风险为旧 worker 未被认出、旧 BBH 结果混入分母、重派和误伤同卡服务。核对旧 driver 路径与进程 SID、PID 启动时间、原锁、既有文件哈希及导出状态。保留历史容量和缺 AR 标记。
6. 本地执行 Ruff、compileall、unittest discover 和 git diff --check。经 X5 在 A12 新检出复查两个 pin、sglang.__file__、manifest、单测与导出，跟踪存量服务和进度。四机复查 compute-apps、pmon、利用率与锁，不做性能或算法改动。

### 7/10 验证与 8/10 修改前六项计划 · 2026-12-24 23:42 UTC+8

- 候选 `1658d87b9e9838d8319d9898f094199b3cf71e61` 从两轨移出 BBH。本地与 A12 各运行 test_2k.py 13 项、Dory test_increment.py 8 项与共用选队的 LoopCache 6 项，全部退出 0。compileall、Ruff format --check、Ruff E9/F/I 和 git diff --check 退出 0。全文件 Ruff 检查在 Dory runner.py 返回 1，逐行对比上一提交发现仍为原有 5 处 C408，调度改动未增加警告。
- 独立目录 `/homes/ruoxi07/repo/sglang-2k-driver-1658d87b9e`，仅在 A12 启动 3240823 和 3240824。23:37 首次导出分别为 139/140 和 26/28。A12:2 的 PID 3048204 于 23:40:42.653 正常结算，约 0.39 秒后旧一轮轮询仍派出 PID 3257179。它检测到已有全部分段，日志为 0 字节，退出 0，未启动服务或重跑请求。Track A 于 23:40:45 完成 140/140 后主控自行退出。该竞态和 BBH 无关。
1. 防止最后一个活跃单元在控制器读取目录与 worker 退出之间完成，造成无效子进程。
2. 在 UUID 派发锁内按原绑定直接读取结算文件，已结算则跳过；绑定不一致拒绝启动。两轨共用判定。
3. 仅改 campaign2k.py、controller.py、对应两个单测、记录与汇总。保留原绑定、两套 manifest、runtime、全部服务和采集实现。
4. 模拟在准入阶段完成的单元，启动次数为零，保留 140/28 口径、BBH 排除与原卡续跑能力。Track A 不再启动，只切换运行中的 Dory 控制器。
5. 风险为误判文件缺失、遗漏真中断、误停存量 worker。只对文件不存在允许恢复，核验进程身份、原 PID、锁与 UUID。
6. 两轨运行 Ruff、compileall、单测和 git diff --check。新 driver 通过 Git 干净检出，A12 复核测试和双轨哈希，Dory 接管后核对心跳、CSV 和四机无 BBH 重拉。

### 8/10 验收 · 2026-12-24 23:45 UTC+8

- 取消 BBH 的 driver 为 `1658d87b9e9838d8319d9898f094199b3cf71e61`，派发锁内复查结算的 driver 为 `de5d92867a2ecd6ff6005c3b1ace0620ea3eee19`，新检出目录 `/homes/ruoxi07/repo/sglang-2k-driver-de5d92867a`。只变更实验脚本和轻量记录，`git diff --exit-code 356067ca13 de5d92867a -- python/sglang` 退出 0。Dory 服务包仍从 `/homes/ruoxi07/repo/sglang-dory-dflash2-lcsh-2k-r3/python/sglang/__init__.py` 导入，运行时仍为 `6dbf9f2b457d942716edd130acd6fb00b0c493fc`。两个运行仓库均干净，旧主表、原权重和正式分支未修改。
- 先停四机 8 个旧主控，再终止经过身份核验的 27 个 BBH worker。其中本轨撤出 A10 的 4 号，A11 的 3、4、6 号，A12 的 0、3、4、6、7 号和 A13 的 4、5、6、7 号。A10、A11、A13 没有重启。共享 UUID 锁由原 worker 自行释放。原 27 卡无占用进程，利用率均 0%，pmon 空。A11:3 为 4 MiB，A13:1–7 为 9–13 MiB。[四机进程核验、显存和审计目录](../2026-12-20-paper-main-2k/record.md)。
- 两轨均于 A12 重新接管，主表最终 140/140 后退出。23:43 仅替换 Dory 轻量主控 3240824 → 3267050，切换前后确认两个独立 worker 进程启动时间、命令、SID、设备、原始锁 owner 全部一致。控制器每秒巡检，仅可按原绑定恢复未结项。结算后刷新 NFS，并在 28/28 且无活跃 worker 时退出。该轨未向其余 GPU 派发任何作业。
- 本轮修改文件的 Ruff、格式、compileall、git diff --check 均退出 0。两次运行分目录 unittest discover（本地和 A12），各 29 项通过，其中 9 项覆盖本轨，含完成后无新派发、历史 BBH 干扰及准入期间刚完成的竞态。
- Dory manifest 仍为 `cab95f42fc7590f52c2295d28a1e595964b22660a96bb569747c1faceaae3a03`。本轨 32 个 BBH 分片全部标记 excluded，其中 9 片已历史结算。23:44 账本为 26/28，106/108 方法段，29,336 个已汇总请求，逐方法段同主机、UUID、输入哈希、AR 分母与零回退核验通过。原始数据及正式表仍位于 `/homes/ruoxi07/local/lcs/data_for_paper/max2048/dory-dflash2-lcsh-6dbf9f2b457d942716edd130acd6fb00b0c493fc/`。
- 两个 GSM8K B=1 的 LCSH 方法进行中。A12:1 `GPU-c078abcf-b59b-9999-9e5f-1c89b8ae654c` 原 PID 3924173，Greedy 1,123/1,319。A12:5 `GPU-77884f42-7b1e-cd9f-5040-d63776da5190` 原 PID 4046810，Sampling 610/1,319。23:44 快照按 runner.check 逐请求验证，对照各自原卡 AR 的 binding、input_hash、input_ids、sampling_params 均一致。详见主表证据目录中的 `a12-progress-gsm8k-1798127055824220226.json`、`a12-verified-export-1798127029930180707.json` 和[汇总](RESULTS.md)。未完成的方法未计入正式速度或倍率。

### 2026-12-25 六集最终同步 · 8/10 后续核验

A12 控制器 3267050 于 02:57:21 UTC+8 最终导出 28/28、108/108，active 和 pending 均为空。仅同步证据，未变更运行配置。经 X5 复用 A12 会话，用原 driver de5d92867a 的 runner.check 逐条检查两组 GSM8K 各 1,319 个 LCSH 请求，核验同卡 AR、原始哈希、输入、停止、采样、服务 preflight 和请求 ID，退出 0。原 106 行全部相同，全表 31,974 请求零回退，108 段同 UUID、输入及倍率复算通过。Greedy 96.274 tok/s，接受长度 4.893，1,257 条首差和 912 条停止差异，保留审计边界。Sampling 82.074 tok/s，接受长度 4.276。BBH 未重新纳入。main-summary.csv 与 matrix-status.csv 的 SHA-256 分别为 939c6ee6fab9dde033e216e328e40c0eb40597aa4f6d9c7e872dded1d3a18bf1 和 8b3155e7e58255b4a678ebbfcc25a803993f8c3d462859a9ef7bd0c4df87f5b6，与 NFS 一致。
