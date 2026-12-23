# 任务记录：Dory 1.0-4B DFlash2 + LCSH 适配、效率对齐与 2K 主表全空闲卡调度

## 身份与预算

- 任务 ID / 用户请求：`2026-12-23-dory-dflash2-lcsh-2k` — “Dory的一个stage2后的dflash2版本已经训练出来了。请把所有空闲卡继续占上，跑完所有主表内容，并把dory的Dflash代码，LCSH代码写好适配（记住按照总体性原则，适配好模型就行，无需再重写算法代码），对齐效率。适配后把Pure dflash2和lCSH加入主表测试。”
- 状态：进行中
- 代码基线 SHA：`97d8b5daa8043218b29951de23b255d33997280a`
- 参考 LoopSpec SHA：`41aa710ed7c9ce908cffa03597be5d1df19d7b56`
- 分支：`loopspec-test`
- 已用轮次：1/10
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
