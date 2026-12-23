# 2026-12-23 Dory 1.0-4B DFlash2 Stage 2 v2（方案 A：低噪退火版）

## 身份与预算

- 任务 ID / 用户请求：`2026-12-23-dory-4b-dflash2-stage2-v2` — 执行方案 A（先做两项快速排查，再以低噪完整闭合 `<think>` 轨迹和更密监督重跑 Stage 2），严格保留已有 Stage 1 与 Stage 2（`2026-12-22`）模型并用日期区分。
- 状态：进行中（Phase 0 诊断准备）
- 代码基线 SHA：`362c68c49e6edd251ce5be0902704a8b03e5ba49`（`sglang` `loopspec-test`）；`SpecForge` `test` `74ba268618455eeee36bdbfee3d99aea989c2bef`；参考 `LoopSpec` `41aa710ed7c9ce908cffa03597be5d1df19d7b56`
- 分支：`loopspec-test`
- 已用轮次：0/10（即将进入 1/10）
- 用户新增预算或正式分支批准：无；严禁触碰 `Rancy-Wang/sglang:loopspec`（`82a851f6fe12c6e17354054fd7b160594f203b66`）和 `Rancy-Wang/SpecForge:main`（`40d8feffdc7ef77a38278802301981897bb6f250`）
- 受保护产物（只读校验，严禁覆盖）：
  - 原始目标模型：`/homes/ruoxi07/models/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16`（`model.safetensors` SHA `207483664dfef54c4c4438863260d3ba423bf3d6009b43fe84264b281e9fda23`）
  - Stage 1 模型：`/homes/ruoxi07/models/NVIDIA-Nemotron-Labs-Dory1.0-4B-DFlash2`（`model.safetensors` SHA `66763489ad9b3e246c35f219131869286155fc37e67792c2a4c0364ef7aef79e`）
  - Stage 2 v1（`2026-12-22`）：`/homes/ruoxi07/models/NVIDIA-Nemotron-Labs-Dory1.0-4B-DFlash2-onpolicy100k`（`model.safetensors` SHA `6f2e9b8cdce5349bfa0a721174798ab6b229770f95f6c03968b05a1ef170a754`）
  - 历史实验目录：`2026-12-19-dory-4b-dflash2/`（本地与远端均只读）
- 新目标导出路径：`/homes/ruoxi07/models/NVIDIA-Nemotron-Labs-Dory1.0-4B-DFlash2-onpolicy-20261223`

## 修改前计划

1. **修改目的**：上一轮 Stage 2（`2026-12-22`）使用 `T=1.0, top_p=0.95` 生成轨迹，导致平均长 `3,268` tokens、`49.9%` 撞 `4,096` 硬截断、`44.5%` 未闭合 `</think>`，配合固定 `anchors=512` 与 `gamma=7.0`，离线 `val adt` 停留在 `2.54`（`acc=42.25%`），同时 `parity6` 发现 `suite48` 上 `41/45` 处首差为同前缀目标候选分数排序互换。本任务先执行 Phase 0 三项快速诊断（量化 `top_p=0.7` 口径差、定位 `pos 7` 排序互换来源、对比 `T=0` vs `T=0.6, top_p=0.9` 生成闭合率与重复率），再基于实测锁定低噪完整闭合 `<think>` 配方重跑 Stage 2。
2. **修改步骤**：
   - Phase 0（本轮 1/10）：新增隔离目录 `2026-12-23-dory-4b-dflash2-stage2-v2/`（`env.sh`、`phase0_diag.py`、`record.md`）→ 推送 `loopspec-test` → 建立 X5 跳板长连接并按 `A10 > A11 > A12 > A13 > X5` 选机、在独立检出 `/homes/ruoxi07/repo/sglang-20261223-dory-s2v2` 同步 → 在 1 张空闲卡运行 `verify-audit`、`gen-probe`、`eval-topp` 三项诊断并回查结果。
   - Phase 1（Phase 0 复核后执行）：根据 `verify-audit` 确认无 verify bug（若有则先修复）及 `gen-probe` 选定温度（`T=0` 或 `T=0.6, top_p=0.9`）→ 8 卡生成低噪完整闭合 `<think>` 轨迹并构建去泄漏缓存 → 复用 Stage 1 种子按 `anchors=1024, gamma=4.0, GBS=128, lr=2e-4`（配合 8192 显存烟测）退火训练并实时上报 W&B → 独立导出至带日期目录 `NVIDIA-Nemotron-Labs-Dory1.0-4B-DFlash2-onpolicy-20261223` → 同卡四路配对评测 `AR / Stage 1 / Stage 2 v1 (2026-12-22) / Stage 2 v2 (2026-12-23)`。
3. **修改范围**：仅新建 `research/loopspec/experiments/2026-12-23-dory-4b-dflash2-stage2-v2/`；不修改 `2026-12-19-dory-4b-dflash2/`、不修改已有模型或 `sglang/python/`、`SpecForge` 核心代码（除非 `verify-audit` 证实存在 verify bug 并另行更新计划）。
4. **预期效果与可检验的成功标准**：
   - Phase 0：(a) 给出 `Stage 2 v1` 在 `suite48` `T=1.0, top_p=0.7` 与 `T=0.6, top_p=0.95` 的精确接受率/接受长度/吞吐；(b) 给出 `HumanEval#14 pos 7` 在 `AR graph/eager` vs `DFLASH graph/eager` 及 `one_batch` `prefill / decode_1x7 / extend_q8` 逐段（`pre / core 0..3 / post / logits`）数值差，定性是否存在 verify bug；(c) 给出 200 条分层 prompt 在 `T=0` vs `T=0.6, top_p=0.9` 下的均长、截断率、`</think>` 闭合率、尾部重复率与吞吐。
   - Phase 1（待 Phase 0 后锁定）：新轨迹截断率显著低于 v1 的 `49.9%`，三个受保护模型 SHA-256 不变，同卡配对评测下 `suite48` greedy 与 sampling 接受长度及解码吞吐稳定优于 `Stage 2 v1 (2026-12-22)`（配对 95% CI > 1）。
5. **风险**：`T=0` 下思考模型可能产生重复死循环；`anchors=1024` 在 `8192` 长度下显存上升需烟测确认不 OOM；若 `pos 7` 差异为真实 verify/SWA bug 须先修再重训；NFS `/homes` 剩余约 `2.4 TiB` 须控制新数据集与断点体量。
6. **验证计划**：本地 `py_compile`、`bash -n`、`git diff --check`；远端经本对话专属 X5 ControlMaster 跳转至最高优先级可用 A 系列卡，独立检出核对 SHA / `sglang.__file__` / `specforge.__file__` / 模型 SHA；Phase 0 在 `tmux` 单卡完成并验证退出码 `0` 与 GPU 归零；后续 8 卡阶段先跑 8192 显存与恢复烟测再进全量训练与同卡配对评测。

## 候选记录

### 1/10 · 进行中（Phase 0 诊断）

- 修改前证据与假设：基于 `2026-12-19-dory-4b-dflash2/RESULTS.md`（提交 `362c68c49e`），`Stage 2 v1` 离线 `val adt=2.54`（`acc=42.25%`）、在线 `suite48` `sampling`（`T=1.0, top_p=0.95`）为 `3.674 / 53.73 tok/s`、`greedy` 为 `3.949 / 58.43 tok/s`，`parity6` 在 `suite48` `41/45` 处观察到同前缀目标候选分数排序互换。假设：(1) `top_p=0.7` 对齐 Ouro 后 sampling 接受长度会显著回升；(2) `pos 7` 差异需区分 eager/graph 及 `q_len=1` vs `q_len=8` 逐段误差来源；(3) 降低生成温度可大幅压缩截断率并提高闭合率。
- 具体修改：新建 `env.sh`、`phase0_diag.py`、`record.md`。
- 所选实验机、账户、跳转方式、跳过高优先级机器的原因：待连接核实。
- 远端仓库、模型、环境与日志绝对路径：待核实（计划检出 `/homes/ruoxi07/repo/sglang-20261223-dory-s2v2`，任务根 `/homes/ruoxi07/experiments/loopspec/2026-12-23-dory-4b-dflash2-stage2-v2`）。
- 本地提交 SHA / origin SHA / 所选实验机 SHA：待提交。
- 验证结论：未执行。
