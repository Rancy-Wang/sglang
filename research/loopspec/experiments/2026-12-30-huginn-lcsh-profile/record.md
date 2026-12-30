# Huginn-3.5B LCSH 慢于 Pure DFlash2 的算子级与 Roofline Profile

## 六项修改计划

1. **修改目的**：在单张空闲 A100-SXM4-80GB 上对 `Huginn-3.5B`（`AR`、`Pure DFlash2`、`LCS`、`LCSH`）做实测 CUDA Event 分阶段拆解与 Roofline 微测（并补测 `Raven-Llama-3.2 B=1 Greedy` 同卡对照），定量判断 `LCSH` 比 `Pure DFlash2` 慢 `+14–19 ms/cycle` 的真正根因：究竟是 **compute-bound**、**权重带宽受限（8 个 stage 重复读 `pre`/`post`/`lm_head` 大权重）**，还是 **`55Q/55KV, head_dim=96` 注意力核低效**。
2. **修改步骤**：
   - 新增独立实验目录 `research/loopspec/experiments/2026-12-30-huginn-lcsh-profile/`，零修改 `python/sglang/`。
   - 编写无侵入 `hooks/sitecustomize.py`（仅用 `sys.monitoring` `PY_START`/`PY_RETURN`，无脆弱行号依赖），通过 `external=True` CUDA Event 在 CUDA Graph 捕获期打点 `pre`、`core_0..3`、`post_fn`、逐层 `*_attn_*`、`tail_layers`、`tail_selector`，并对 `Pure DFlash2` 记录 `draft_forward` / `target_verify` 事件。
   - 编写 `micro.py` 在同一物理 GPU 上测量 Huginn BF16 GEMM Roofline（`M=1,8,9,16,32,64,72,128`）、`55Q/55KV d=96` 注意力（`private_mq_attention` vs `decode_attention_fwd_normal`）及 `probabilities`（`V=65536`）。
   - 编写 `collect.py` 复用固定运行树 `5fd83a2299`（`/homes/ruoxi07/repo/sglang-raven-huginn-lcsh-2k`）和 Track A 冻结 `MATH-500` 输入，在单卡串行采集 Huginn `B=1/8` × `Greedy/Sampling` × `AR/Pure/LCS/LCSH`（`warmup=32`, 固定 `256` token, `ignore_eos=True`, 2 trials）及 Raven `B=1 Greedy` 对照。
   - 编写 `summarize.py` 生成紧凑摘要 `micro.csv`、`stages.csv`、`costs.csv`、`report.md`，本地通过 `test_profile_scripts.py` 单测与静态检查后推送 `loopspec-test` 并在远端独立驱动签出执行。
3. **修改范围**：仅限 `research/loopspec/experiments/2026-12-30-huginn-lcsh-profile/{record.md,hooks/sitecustomize.py,micro.py,collect.py,summarize.py,test_profile_scripts.py}` 及生成的小型摘要文件 `micro.csv`、`stages.csv`、`costs.csv`、`report.md`。绝不修改 `python/sglang/`，绝不触碰 `loopspec` 正式分支。
4. **预期效果与成功标准**：
   - `python/sglang/` 零变动；本地单测、`py_compile`、`git diff --check` 全通过。
   - 选定 A12 (`0..7`) 或 A13 (`1..7`) 的 1 张真正空闲 GPU（绝不触碰 `A10`/`A11`/`A13:0`），固定运行树 SHA `5fd83a2299` 与 `sglang.__file__` 核验通过。
   - 全部 11 次服务运行（Huginn 8 次 + Raven 3 次）`num_retractions=0`、输出 token 数精确匹配、CUDA Graph 回放生效，并拿到完整的 `pre/core/post/lm_head/attn/prob/verify_commit/tail/host` 实测 ms 拆解与 Roofline 指标（TFLOP/s、HBM GB/s、算术强度）。
5. **风险**：
   - `sys.monitoring` 钩子仅在图捕获期记录事件，若与某些内部包装不兼容可能影响捕获；通过 `AUDIT_PLAY`/`LCS_GPU_PROFILE` 日志核验，且不动生产代码。
   - `SGLANG_LCS_CYCLE_PROFILE=1` / `SGLANG_LCS_HOST_TIMING=1` 会引入少量探针与日志开销，因此绝对时间只用于同协议方法间的算子归因，不替代正式 2K 主表速度。
   - 固定长度 `256` token、`ignore_eos=True`、小样本用于稳定隔离单轮 GPU 耗时，不等同于 2K 自然停止的整体 AL 或缩批效应。
6. **验证计划**：
   - 本地：`python3 -m py_compile`、`python3 -m unittest`（`test_profile_scripts.py`）、`git diff --check`。
   - 远端（经 X5 持久连接）：`micro.py` → `collect.py` → `summarize.py`，核对 `micro.csv`/`stages.csv`/`costs.csv`/`report.md` 完整性及 `report.md` 中各子阶段求和与总图时长自洽性。

## 1/10 · 首次非侵入 Profile 与 Roofline 测量

- **假设**：Huginn 上 `LCSH` 慢于 `Pure DFlash2` 主要不是 DFlash2 尾图（约 `+2 ms`），而是 `R32CycleGraph` 将 32 圈拆成 8 个 stage 带来的重复 `pre`/`post`/`lm_head` 大权重读取，叠加 `55Q/55KV, d=96` 的 `private_mq_attention` 在 `rows=9`（`BD=128, BR=16, group=1`）下的额外耗时；在 `B=1` 仍应以 **weight-bandwidth-bound** 为主，而在 `B=8 (M=64/72)` 时 GEMM 会向 **compute-bound** 过渡。
- **范围**：新建 `research/loopspec/experiments/2026-12-30-huginn-lcsh-profile/` 全部脚本与计划记录。
- **状态**：`micro.py` 已在 A12 GPU 2（`GPU-70859fd0-1839-71a2-2ad4-76f495f0d055`）完成（140 行，`exit 0`，提交 `64d6948ec9`，需 `LD_LIBRARY_PATH=.../tp2-20261106/environment/compat`）。`collect.py 2` 预检通过后因预创建 `attempt` 目录与 `devices.supervised(..., exist_ok=False)` 冲突退出（`rc=1`）。

## 2/10 · 修复 `collect.py` `attempt` 目录创建冲突

- **范围**：仅修改 `research/loopspec/experiments/2026-12-30-huginn-lcsh-profile/collect.py` 与本记录。
- **改动**：改为仅创建 `attempt.parent`，把 `attempt` 目录创建交由 `m.devices.supervised` 执行。
- **验证**：本地 `py_compile` + `unittest` + `git diff --check`，推送后在 A12 GPU 2 清理空目录并执行 `collect.py 2` 与 `summarize.py`。
- **结果**：`huginn-greedy-ar` 与 `huginn-greedy-dflash2` 全部完成（后者捕获 `AUDIT_PURE` 600 条）；第 3 个服务 `huginn-greedy-lcs` 预检时撞上刚退出进程引发的瞬时 NVML `util=79%`（`used=0 MiB`, `active=[]`），抛出 `BlockingIOError`（`rc=1`）。此前首次从非 Git 目录启动时也因 `devices.py:preflight` 调用 `git rev-parse HEAD` 退出一次（切换至运行时仓库目录即解决）。

## 3/10 · 为 `collect.py` 增加已完成服务跳过与 NVML 瞬时滞后等待

- **范围**：仅修改 `research/loopspec/experiments/2026-12-30-huginn-lcsh-profile/collect.py` 与本记录。
- **改动**：增加 `wait_idle(card, timeout=60)`（仅在 `VRAM=0` 且无活跃计算进程时等待最多 60s 消化上一个 SGLang 退出后的 NVML 滞后）；若 `attempt` 已集齐全部 `b*-t*.json` 且 `origin.json` 匹配 `runtime_sha` 与 GPU UUID，直接 `skip_done` 复用。
- **验证**：本地 `py_compile` + `unittest` + `git diff --check`，推送后同步 A12 驱动签出、清理空 `runs/huginn-greedy-lcs`，在运行时仓库 cwd 执行 `collect.py 2` 与 `summarize.py`。
- **结果**：**全部 11 个服务采集与汇总成功（`exit 0`）**，驱动提交 `2e3e811f13`，固定运行时 `5fd83a2299`，主机 `a12.mit.edu` GPU `2`（`GPU-70859fd0-1839-71a2-2ad4-76f495f0d055`，`NVIDIA A100-SXM4-80GB`）。远端日志目录：`/homes/ruoxi07/experiments/loopspec/2026-12-30-huginn-lcsh-profile/`（仅拉取紧凑摘要 `micro.csv` 140 行、`stages.csv` 72 行、`costs.csv` 19 行、`report.md` 入库）。

## 最终结论与自洽校验

- **自洽校验**：全部 19 行 `retractions=0`；所有 `LCS`/`LCSH` 行 `n_play_captured == n_play > 0`；全部 `core_attn + core_non_attn == core`（误差 `<0.01 ms`）。
- **核心结论（是否为 compute-bound）**：
  - **`B=1`（`M=1,8,9`）：绝非 compute-bound，是纯 weight-bandwidth-bound + 8-stage 重复执行 `pre`/`post`/`lm_head` 开销！**
    - Huginn BF16 GEMM 在 `M=9` 时算术强度 `9.0 FLOP/B`（仅 A100 拐点 `153 FLOP/B` 的 `1/17`），算力利用率仅 **`3.6%–4.7%`**，而 HBM 带宽利用率达 **`61.8%–80.6%`**（`lm_head` `M=1` 达 `86.6%`）。
    - `LCSH B=1 Greedy` `graph_total=100.65 ms` vs `Pure DFlash2 80.59 ms`（**`+20.07 ms`**）：其中 8 次重复的 `pre (8.80 ms) + post (8.98 ms) + lm_head (3.55 ms) = 21.32 ms`，扣掉必需的 1 次后冗余 **`7/8 × 21.32 = 18.66 ms`（占 `+20.07 ms` 增量的 `93.0%`！）**；Sampling `B=1` 同样占 `85.8%`（`18.64 / 21.73 ms`）。
    - `tail`（slimmed DFlash2 尾图 `2.51 ms`）反而比 Pure DFlash2 的 `draft_fwd`（`3.34 ms`）快 `0.83 ms`；`core_attn` 仅 `3.08 ms`（占 `core` `4.2%`），且微测显示 `attn_private_mq` 在 `rows=8` 下比原生 Triton `decode_attention_fwd_normal` 快 **`3.20×–5.99×`**，**不是注意力核慢**。
  - **`B=8`（`M=64,72`）：开始进入带宽→算力过渡区，且存在 `M=72` 非 2 的幂 tile 量化退化。**
    - `M=64/72` 时算术强度升至 `62.5–71.0 FLOP/B`，算力利用率升至 **`24.1%–34.4%`**（约为 `M=9` 的 `7×`），`core_non_attn` 从 `70.40 ms` 升至 **`94.45 ms`（`+34.2%`）**；`qkv` 在 `M=72`（`0.1602 ms`）比 `M=64`（`0.1170 ms`）跳升 **`+36.9%`**，`o_proj` `+18.9%`、`lm_head` `+14.6%`、`adapter` `+12.0%`。
    - `LCSH B=8 Greedy` 仍然比 `Pure DFlash2` 多 `23.01 ms` 图内耗时，其中 `7/8 × (pre+post+lm_head) = 21.42 ms`（仍占 `93.1%`），另加 `stages.csv` 显示 `phase 0` `pre`、`phase 0/1/7` `post` 和 `lm_head` 各自有 `+0.41 ms / +0.075 ms` 波动（合计约 `+1.86 ms`）。但因 `B=8` 下 `LCSH` `AL` 显著高于 `Pure`（Greedy `5.50 vs 4.46`、Sampling `5.03 vs 3.77`），在固定 `256` tok `B=8` 下 `LCSH` 端到端反超 `Pure DFlash2`（Greedy `276.5 vs 224.2 tok/s`，Sampling `231.6 vs 202.7 tok/s`）。
- **与 Raven B=1 Greedy 对照**：Huginn `pre+post+lm_head = 21.32 ms` 是 Raven（`11.82 ms`）的 `1.80×`；同时 Raven `LCSH` 的 `AL` 从 `4.91 → 7.09`（`+44.3%`），远高于 Huginn 的 `5.34 → 5.96`（`+11.7%`，完整 2K MATH-500 仅 `+2.7%`），因此 Raven 能覆盖冗余权重读开销并反超 Pure（`150.1 vs 121.2 tok/s`），Huginn 则被吞没。
- **预算状态**：`3/10` 达成全部成功标准，停止迭代，不修改 `python/sglang/`。
