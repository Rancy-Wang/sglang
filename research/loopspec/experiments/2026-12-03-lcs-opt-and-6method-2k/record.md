# LoopSpec / LCS / LCSH 优化与三模型六方法 2K 对比任务记录

- 分支：`loopspec-test`（基线提交 `ee046d7e31`）
- 实验机器：`A10` (`a10.mit.edu`, `ruoxi07`, 8× NVIDIA A100-SXM4-80GB)
- 远端代码库：`/homes/ruoxi07/repo/sglang-lcsv2-bf16`
- 预算上限：10 轮（当前：`1/10`）

## 六项修改计划

1. **修改目的**：
   - 查明并修复 SGLang `LCS` / `LCSH` 相对 standalone 变慢的根因：
     - Raven/Huginn：`R32CycleGraph` 中 `spec_k/spec_v` 在 core 注意力读取时误用 `depth = phase*4 + step` 物理平面，导致读到未写入/错位深度 KV；`RavenConfig` 默认 `recurrent_init_mode="stream"` 导致草拟与验证阶段 `s_0` 不一致，使 `gamma` 显著下降。
     - Ouro：共到静态批次因分块 prefill 与交替调度永久错相，且 `fixed_phase == 0` 仍执行无效 dummy draft 行；对齐无插队批未合并完整循环回环。
   - 将 SGLang `LoopSpecWorker`（含 CUDA Graph）扩展至 `RavenForCausalLM`（`Raven-Llama-3.2` 与 `Huginn-3.5B`）。
   - 在同一机器 A10 与同一 2K prompt fixtures 上完成三模型（`Ouro-2.6B-Thinking`、`Raven-Llama-3.2`、`Huginn-3.5B`）× 六方法（`AR`、`LoopSpec`、`LoopCache`、`Floodgates`、`LCS`、`LCSH`）× `B=1/2/4/8/16`（均开 CUDA Graph）的配对评测，并核实历史 standalone LoopCache 低接受率与低吞吐原因。

2. **修改步骤**：
   - Step 1：建立本任务记录，启动 Round 1/10。
   - Step 2：
     - 2A：修复 `_private_mq_split` / `_private_tail_indices` / `prepare_role` / `R32CycleGraph.advance_model` 中 `spec` 尾槽的深度平面映射（验证槽读/写 `phase*4+step`，投机槽写/读 `step = depth % 4`）。
     - 2B：消除 Ouro `MixedCycleGraph(fixed_phase=0)` 的 dummy draft 行（仅执行 `block_width` 行），并支持 `store_bank_tail` 按 `k.shape[1]` 发射。
     - 2C：在 `RecurrentScheduler` 与 `LCSWorker` 中消除共到批的永久错相，并在无待插队 prefill 且全批同相 `phase==0` 时合并完整周期执行，同时保留动态 CDB 回退。
     - 2D：将 SGLang `LoopSpecWorker`、`config.py` 与 `MappingBank` 扩展到 `RavenForCausalLM` 并开启 CUDA Graph。
   - Step 3：本地语法与 diff 检查，提交推送 `loopspec-test`，同步到 A10，运行 Round 1 正确性（含动态 CDB `mixed_depth_execution_verified` 与 greedy parity/1-ULP 门禁）与优化验收。
   - Step 4：在 A10 部署只读官方 `MisakiTaro0414/floodgates` 与官方 BF16 drafter checkpoints，核验官方 `LoopCache`（`--method auto` / `runtime.generate` 与 `M2/M3` 对比）和 `Floodgates` CUDA Graph 路径，并导出三模型共享 2K fixture JSON。
   - Step 5：在 A10 并行独立 GPU 运行三模型 × 六方法 × `B=1/2/4/8/16` 矩阵。
   - Step 6：汇总结果生成 `comparison_2k.csv`、`RESULTS.md`，更新本记录并同步至 `loopspec-test`。

3. **修改范围**：
   - `python/sglang/kernels/ops/attention/lcs_v2.py`
   - `python/sglang/kernels/ops/kvcache/recurrent_tail.py`
   - `python/sglang/srt/speculative/lcs_utils.py`
   - `python/sglang/srt/speculative/lcs_info.py`
   - `python/sglang/srt/speculative/lcs_worker.py`
   - `python/sglang/srt/managers/scheduler_components/recurrent.py`
   - `python/sglang/srt/speculative/loopspec/config.py`
   - `python/sglang/srt/speculative/loopspec/metadata.py`
   - `python/sglang/srt/speculative/loopspec/worker.py`
   - `research/loopspec/experiments/2026-12-03-lcs-opt-and-6method-2k/*`

4. **预期效果与可检验的成功标准**：
   - 三模型 `LoopSpec`、`LCS`、`LCSH`、`LoopCache`、`Floodgates` 通过与配对 AR 的 greedy parity（或 Ouro BF16 1-ULP 边界）校验；Ouro 动态 CDB 保持 `mixed_depth_execution_verified=True`。
   - Raven `LCS B=1`（`position` init）`gamma >= 7.0`、`tok/s >= 165`；Huginn `LCS B=1`（`position` init）`gamma >= 6.0`、`tok/s >= 58`。
   - Ouro `LCS B=16` live-B `>= 720 tok/s`，`LCSH B=16` live-B `>= 760 tok/s`，消除静态共到批错相。
   - 产出完整 `L=2048` 3 模型 × 6 方法 × `B ∈ {1,2,4,8,16}` 对比表，如实记录受限于物理显存的格点（如 Huginn `B=16`）。

5. **风险**：
   - `LoopSpec` 扩展至 R32 后 CUDA Graph 桶尺寸或 `has_injection` 状态银行偏移边界错误。
   - `MixedCycleGraph(fixed_phase=0)` 仅跑 `block_width` 行时的 attention/decoupled 边界或 `HybridTailGraph` 交互问题。
   - 调度器对齐修改意外影响动态到达的 CDB 混合相位行为。
   - 官方 `Floodgates` 在 A10 既有 PyTorch 2.8.0+cu128 环境中的接口或 `TMAX` 显存适配问题。
   - Huginn `B=16` 全深度 BF16 KV 超出单卡 80GB A100 物理容量。

6. **验证计划**：
   - Round 1/10：先过单位一致性/动态 CDB 与优化门禁，再开展全矩阵评测；所有命令、提交、退出码与结果均记录在下。

---

## 迭代日志

### Round 1/10（进行中）
- 基线：`ee046d7e31` on `loopspec-test`
- 状态：准备应用 Step 2A–2D 代码修改。
