# 2026-12-25 Raven-Llama-3.2 & Huginn-3.5B DFlash2（block_size=8，对齐 Ouro 策略）

## 身份与预算

- 任务 ID / 用户请求：`2026-12-25-raven-huginn-dflash2` — 在 A10 和 A11 各用 8×A100，按 Ouro 配方分别训练 `Raven-Llama-3.2` 和 `Huginn-3.5B` 的 DFlash2（`block_size=8`）模型。
- 用户明确拍板（`2026-12-25 09:45 +08` / `10:06 +08` 补充指令）：
  1. **Huginn 草稿采用瘦身 H1**：`H=5280`, `40Q/8KV, head_dim=128`, `FFN=10240`, `K=16`, `max_position_embeddings=4096`（实测可训练参数 1,379,681,152，规避 `d=96` 内核坑并节省 80% 草稿 KV）。
  2. **执行方式与机器分配（`10:06 +08` 更新）**：由 Codex（`01a28e82-7e24-7d01-90ae-0e499bbb9d46`）负责执行训练，Antigravity 与 Codex 双方持续交叉检查正确性；**在 A10 与 A11 上双机并行一起训练**（**A10 8×A100：`Raven-Llama-3.2`**，**A11 8×A100：`Huginn-3.5B` H1**；A10 完成 Raven 后可协助 Huginn Stage 2 rollout/评测）。**严禁触碰 A12/A13**（保留给 `01a26ffa` 的 `LoopCache auto` 任务）。
  3. **训练预算**：两模型均**完全对齐 Ouro**（Stage 1 全量去泄露 Open-PerfectBlend 1 epoch，`GBS=64, lr=5e-4 constant + 5% warmup, anchors=512, gamma=7.0`；Stage 2 `100k` on-policy 轨迹 × 3 epochs，`lr=3e-4 -> 0 cosine`）。
- A10 Raven 与 A11 Huginn H1 均已进入正式 Stage 1，两个独立在线任务的门禁、服务端同步进度与断点见下文。
- 代码基线：
  - `SpecForge`（`test` 分支）：`74ba2686` → **`cc387c98feab6bc7a8b06d48213d519be604d528`**
  - `sglang`（`loopspec-test` 分支）：起点 `390b11aaad`
- 已用轮次为 **10/10**，剩余 0 轮。Stage 1 运行版本为 `c46973a2473202fb8e1f04ab62c0970fae90cf4e`。
- 受保护分支与模型（严禁触碰）：
  - `Rancy-Wang/sglang:loopspec`、`Rancy-Wang/SpecForge:main`
  - `/homes/ruoxi07/models/{Raven-Llama-3.2,Raven-Llama-3.2-DFlash,Huginn-3.5B,Huginn-3.5B-DFlash}` 及所有 Ouro/Dory 模型
- 目标导出目录：
  - `/homes/ruoxi07/models/Raven-Llama-3.2-DFlash2`、`.../Raven-Llama-3.2-DFlash2-onpolicy100k`
  - `/homes/ruoxi07/models/Huginn-3.5B-DFlash2`、`.../Huginn-3.5B-DFlash2-onpolicy100k`

## 修改前计划（六项）

1. **修改目的**：补齐 `SpecForge` 对 `huginn_raven` 架构（`Raven-Llama-3.2` 与 `Huginn-3.5B`）的目标权重绑定、缩放与展开层校验；在 A10 8×A100 上按 Ouro 对齐的两阶段配方训练、监控、导出并同卡配对评测两模型的 DFlash2（`block_size=8`）。
2. **修改步骤**：
   - Phase 0：在 `SpecForge` `test` 分支最小支持 `huginn_raven` + 两份 YAML preset + 单测；在 `sglang` `loopspec-test` 新建本目录；在 A10 对 Raven 与 Huginn 均完成 CPU `preflight`、原生 5-tap 捕获数值门禁、临时 DFlash2 导出与 SGLang 真实重载门禁。
   - Phase 1（`Raven-Llama-3.2`）：构建严格去泄露 PerfectBlend 缓存（`max_length=8192`）→ 8 卡 `8192` 显存/exact-resume 烟测 → 启动 Stage 1 1 epoch（W&B `raven-llama-3.2-dflash2`）→ fail-closed 导出并保留种子 → Stage 2 `100k` on-policy 轨迹与 3 epochs cosine 退火 → 导出 → 同卡配对评测。
   - Phase 2（`Huginn-3.5B`）：同上流水线（`max_length=4096`，W&B `huginn-3.5b-dflash2`）。
3. **修改范围**：
   - `SpecForge` `test`：`specforge/checkpoint/{resolve.py,target.py}`、`specforge/config/draft/{codec/target.py,architecture/features.py}`、两份 preset、`tests/test_raven_target_binding.py`。
   - `sglang` `loopspec-test`：仅新建 `research/loopspec/experiments/2026-12-25-raven-huginn-dflash2/`。核心 `python/sglang/` 预计 0 修改。
4. **预期效果与成功标准**：两模型 Phase 0 门禁退出码 `0`、8 卡 `2->8` 精确断点恢复逐位一致；Stage 1/2 训练完成计划步数、W&B 服务端 `finished`、独立目录重载推理通过、受保护模型 SHA-256 不变；同卡配对评测 `B=1` 吞吐与接受长度显著优于 AR 及 v1 DFlash。
5. **风险**：Huginn `R=32` 55-KV 显存紧凑与耗时较长（`B=16 @ L=2048` 预期仍受 80GB 限制）；Raven 为非指令基座模型（`config.json` 含错误 Huginn special IDs，已强制使用 `PreTrainedTokenizerFast` 与正确 Llama-3 IDs `128000/128001/128002/128009`）；`/homes` 空间需持续监控并保留最新中间断点。
6. **验证计划**：本地编译/YAML/diff 检查；A10 独立 `D2_VENV` 运行 `pytest`、`preflight`、`capture_worker --diagnose`、临时 SGLang 重载、8 卡 `gate_train`、正式训练 W&B 在线与 `export_model` fail-closed 核验。

## 候选记录

### 1/10 · 进行中

- 假设：`SpecForge` `huginn_raven` 补丁 + 既有 SGLang `RavenForCausalLM` / `DFlash2DraftModel` 无需改 SGLang 内核即可通过全部 Phase 0 门禁并启动 `Raven-Llama-3.2` Stage 1 训练。
- `SpecForge` `test` 已提交并推送 **`cc387c98feab6bc7a8b06d48213d519be604d528`**；A10 `D2_VENV` 运行 `test_raven_target_binding.py` + `test_dory_target_binding.py`：**`20 passed in 56.01s`**，`test_contract.py`：**`2 passed`**，W&B 在线鉴权 `529513043` 正常。
- `rh-d2-sha` 完成 `rc=0`（受保护 SHA 已存入 `$R/evidence/protected.sha256`）。`rh-d2-gate-raven` 与 `rh-d2-gate-huginn` 首次失败 `rc=1`：因 `service.py` 经 `2026-12-19-dory-loop4/serve.py` 间接导入 `bench`，触发未设置环境变量 `M` 的 `KeyError`。

### 2/10 · 进行中

- 假设：改为直接从 `2026-12-13-floodgates-lcsh-matrix` 导入 `bench` 即可解除 `M` 依赖，通过双模型 Phase 0 门禁。
- 范围：仅 `service.py` 与 `record.md`。
- 结果：`rh-d2-data-raven` 通过 `rc=0`（`train=881,041` / `483,878,360` tokens / `longest=8192` / `mask_conflicts=0`，`val=878`，`eval_match=13,737`）。双模型 `preflight.py` 与 `RavenForCausalLM` 加载均通过（Raven 权重 `2.63 GB`、`8256` KV `3.14 GB`；Huginn 权重 `6.67 GB`、`4096` KV `10.64 GB`），`capture_worker.py --diagnose` 负例断言错把 `raven.py` 允许的 `logical-1` / 非升序当作非法值导致 `rc=1`。

### 3/10 · 已替代

- 假设：按 `raven.py` 实际契约调整 `capture_worker.py` 负例断言（实际 tap 列表均严格升序且不含 `logical-1`），通过双模型捕获诊断与临时 DFlash2 SGLang 重载。
- 范围：仅 `capture_worker.py` 与 `record.md`。
- 说明：提交 `e3cd0c061b` 在 A10 执行前经代码复核发现 `capture_worker.py` 将 SpecForge 读取的 FP32 参考权重直接与 BF16 张量做 `torch.equal`，故直接由 `4/10` 替代后再运行双模型门禁。

### 4/10 · 进行中

- 假设：将 `emb_ref`/`head_ref` 转为 `torch.bfloat16` 后，`head` 与 `scale==1.0` 的 Raven `embed` 可通过逐位 `torch.equal`，Huginn `embed_scale=72.6636` 经 BF16 舍入差异在 `rtol=0.01, atol=0.0625, rel_l2 < 0.005` 内，从而通过双模型 Phase 0 门禁；同时 `env.sh` 按 `$HOST_TAG` 隔离 `PYTHONPYCACHEPREFIX` 与 `WANDB_*` 目录，避免 A10/A11 双机并行争用 NFS 缓存/SQLite。
- 范围：`capture_worker.py`、`env.sh` 与 `record.md`。
- 移交：按用户 `2026-12-25 10:06 +08` 指令，本轮同步至 A10（`/homes/ruoxi07/repo/sglang-20261225-raven-huginn-d2`）与 A11（`/homes/ruoxi07/repo/sglang-20261225-huginn-a11`）独立检出后，移交 Codex `01a28e82` 审核并执行 A10+A11 双机并行训练，Antigravity 每 30 分钟独立交叉巡检正确性。

### 4/10 · 交接独立复核

- 双机独立工作树均为 `e137e5867a`，SpecForge `test@cc387c98feab6bc7a8b06d48213d519be604d528`。通过本会话 X5 主连接访问 A10 和 A11。A10 GPU 1 一度有其他任务，未干预。A11 `sha256sum -c "$E/protected.sha256"` 返回 0，10 项通过。A11 `rh-d2-data-huginn` 仅用 CPU 写入 `$R/datasets/huginn-stage1-4096-r4`，作为待分组的原材料。
- 复核了 SpecForge resolve、target、codec、features、两份 preset、绑定测试及本目录数据、capture、service、门禁、训练、W&B、导出。R32 的 200 / 132 个逻辑层、五处 tap、H1 40Q/8KV d128、K16、4096 上限与缩放契约一致。Huginn 原始 FP32 embedding 先缩放再转 BF16 与运行时先舍入再缩放需比较相对 L2，不能放宽 head 和 Raven embedding 逐位门禁。未改 SpecForge。
- A10 `audit-r4` 按源行回查两份 index 的 NFKC 用户提示，rc=0，Raven 验证集 878 条中有 246 条与训练共享提示。原来以完整对话做划分不足以隔离用户。Raven 两份模型配置都误填 EOS 65505，SGLang 会把 generation_config 的 EOS 与 hf_config 取并集。正式准入也没有强制峰值门限。第 4 轮未进正式训练。

### 5/10 · 计划

1. 目的为消除跨集合提示重叠、误停和证据不完整时误开训的风险。
2. 按共享用户提示成组划分全量已过滤样本，校验缓存摘要与行数。用任务内独立 Raven 配置修正特殊 ID，复用同一物理卡的准入与重载检查。绑定训练门禁、验证指标和导出证据。
3. 范围限本目录数据脚本、common / service / capture_worker、gate_target / gate_train、launch / train_anneal、export_model、CPU 测试和记录，不改运行时内核和模型源文件。
4. 保持全量样本和验证配额，跨集合用户交集为零，mask 冲突为零。两机各须六例真实重载、selector 图捕获、八卡最大长度峰值严格低于 72 GiB、逐位 2→8 和 weights-only 热启动通过。
5. 重分组改变验证组成。共享盘空间有限，不能覆盖旧产物。两机独立冻结源码，避免把记录提交拉入在跑的检出。H1 若超过门限或 OOM，按用户要求改 chunk=128 后完整复验。
6. 先跑 CPU 合约、全量用户与文件审计，再在 A10 Raven / A11 Huginn 分别运行 gate_target.py 和 gate_train.py。仅通过后 launch.py --stage 1 --keep-last 2 --wandb-mode online，检查 step 0、前五步、GPU 与 W&B 远端进度。

- `rh-d2-data-huginn` 原始过滤缓存完成（rc=0）。训练 881,458 条、512,010,047 tokens、最大 4,096，验证 876 条、566,388 tokens，mask 冲突均为 0，评测命中剔除 13,737 条。分组后保持 13,773 步。
- 第 5 轮将原缓存做只读输入，只交换混合关联组中的验证行与独立训练样本，保留纯验证组。Raven 两份运行时配置独立生成，权重同文件检查，真实模型校验 BOS、合并后 EOS。v1 DFlash 与 DFlash2 分别核对每次验证 15 与 7 个候选。Mac 本地 `/opt/anaconda3/bin/python3 -B -m pytest -p no:cacheprovider --noconftest -q test_contract.py` 4 passed (2.07s)，`ruff check --no-cache --select F,E9 *.py`、`git diff --check` 均 rc=0。

### 5/10 · 结果

- 本地提交并推送 `41c5e951bfe1086f1e205b1be385dbef58b30739`，A10 与 A11 分别 `git pull --ff-only origin loopspec-test` rc=0。两机各 `$P -B -m pytest --noconftest -p no:cacheprovider -q "$T/test_contract.py"` 4 passed。首次 W&B 只读探针把 User 当字典访问出错，改用 viewer.username，`auth-{raven,huginn}-r5` rc=0，账号 529513043。
- 两机 `prepare_data.py --model-key "$k" --regroup "$A-r4" --output "$A"` 均 rc=0。独立 `verify-data-$k-r5` 同样 rc=0。按行比对全量 tokens 和 mask，另各重编码随机 256 条及 train、val 最长样本，结果均一致。均交换 246 条，训练与验证无共享用户、无 mask 冲突。证据 `$R/evidence/audit-s1-{raven,huginn}-r5.json`。
- Raven 训练 881,041 条 / 483,841,437 tokens，验证 878 条 / 576,118 tokens，用户提示数 1,115,641 / 1,483。Huginn 训练 881,458 条 / 511,956,659 tokens，验证 876 条 / 619,776 tokens，用户提示数 1,116,009 / 1,523。
- `gate_target.py --model-key "$k" --gpu 0 --dest "$G"` 两机 rc=1。A10 预检通过，可训参数 401,842,816，三例捕获 logits 和重复结果逐位一致，embedding、head 均一致。服务重载因本轮误加 `--skip-tokenizer-init` 触发原生 `patch_recurrent_tokenizer` 的必需 tokenizer 检查。A11 H1 预检通过，可训参数 1,379,681,152，GPU 0 在准入时已有 PID 1525270，被安全拦截。两机都有外部 LoopCache 作业，不干预。未开训。
- 双机 CPU 检查 `get_tokenizer` 均为 PreTrainedTokenizerFast 实例，与直接加载的 vocab 完全相同。原生 SGLang 在 scheduler、TP worker、tokenizer manager 通过 `patch_recurrent_tokenizer` 重置错误 EOS。实测 Raven 128000 / {128001}，Huginn 65504 / {65505}，请求再显式添加 128009 / 65508。

### 6/10 · 计划

1. 目的为恢复原生 tokenizer 初始化，同时保持实际停止集合准确。
2. 删除不需要的 Raven 配置视图与 skip 参数；capture 复用原生修正，检查 fast tokenizer、BOS、EOS 与请求 stop 的并集，核验服务端路径、端口和并发上限。
3. 范围仅本目录 common.py、capture_worker.py、preflight.py、service.py、test_contract.py 和 record.md。
4. 通过 CPU 回归、两机三种长度和两种采样模式的真实重载，再以相同 SHA 通过八卡逐位恢复、显存与热启动门禁。
5. 其他任务随时可占 GPU，准入或独占检查失败须停本任务并保留证据，不改变门槛。两次重载都须使用同一物理卡。
6. 运行 pytest、gate_target.py、gate_train.py，命令同第 5 轮计划。正式训练仅在本机门禁齐全后启动，核对 step 0 与前五步。
- 第 6 轮本地 CPU 回归 4 passed (1.98s)，新增拒绝混入其他模型 EOS 的负例。ruff F/E9、diff --check 均为 0。

### 6/10 · A10 目标门禁通过，A11 因竞争重试

- 双机空闲检出都已 `pull --ff-only` 到 `c46973a2473202fb8e1f04ab62c0970fae90cf4e`，SpecForge 固定 `cc387c98feab6bc7a8b06d48213d519be604d528`。本轮远端 CPU 合约测试 A10 4 passed (3.70s)，A11 4 passed (3.64s)，W&B viewer 均通过。后续记录提交不拉入这两份检出。
- A10 `rh-d2-gate-raven` 执行 `$P -u "$T/gate_target.py" --model-key raven --gpu 0 --dest "$E/gate-target-raven"`，`gate-raven-r6.rc=0`。物理卡 `GPU-28724466-676c-013c-747a-ae88ed3f11ec`，embed/head 均逐位准确，embedding rel L2=0，short / 1,025 / 2,049 各自 logits 不变，R32 结果和五处特征确定。target、draft verify CUDA graph 捕获及 selector decode folded (sampling_enabled=True) 已核实，按长度与 greedy / sampling 顺序的 spec_verify_ct 为 23、23、23、19、23、23。临时导出用于链路验证，不能代表训练后的接受率。
- A11 `gate-huginn-r6.rc=1`。预检完成且入场时 GPU 0 空闲，随后检测到 PID 1557081，保护机制终止自身服务，`$E/failed-gate-huginn-r6/diagnose/exit.json` 显示 rc=-15。重新核查 GPU 0 无进程后 10:31:52 +08 使用相同命令、提交与参数重试，证据 `gate-huginn-r6b.*`。无候选修改。A10 暂有外部进程，未占用任何八卡训练资源。

### 6/10 · 双机目标门禁完成，训练门禁分机执行

- A11 `$P -B -m pytest --noconftest -q -p no:cacheprovider "$D2_SPEC/tests/test_raven_target_binding.py"` 11 passed in 41.50s（rc=0），含双进程 CPU DTensor 行、列切分和复制。H1 `gate-huginn-r6b.rc=0`。物理卡 `GPU-7ec706d4-ff8b-5a41-ae89-0ea2488746de`。wte == lm_head，head 逐位相同，embed_scale=72.6636084983398，embedding 非逐位相同，rel L2=0.0028487833873390117 < 0.005。freqs_cis 为 FP32 (1,4096,1,48,2)，实际 KV 4,096。short / 1,025 / 2,049 logits 不变且 R32 可重复。H1 40Q / 8KV d128 K16 临时重载，target / draft verify 图与 selector folded 均有日志，六例 spec_verify_ct 为 8、4、1、1、10、13。
- 10:37:11 +08 显存、利用率、计算进程、pmon 均空闲，主机内存可用 1,932 / 1,779 GiB，共享 NFS 剩余 1.2T。10:37:17 +08 两机执行 `$P -u "$T/gate_train.py" --model-key "$k" --target-gate "$G" --dest "$C/smoke-$k-s1" --data-manifest "$A/manifest.json" --gpus 0 1 2 3 4 5 6 7 --batch "$b" --chunk 256`，A10 b=2，A11 b=1。
- A10 `smoke-raven-r6.rc=1`，GPU 1 准入发现新出现的 LoopCache PID 3679796（72,790 MiB），未启动 torchrun，保留失败证据。后续增加进程列表中未初始化 CUDA 的待加载服务及 diagnose.py 驱动检查。A11 已独立通过八卡准入并启动 first，尚未进入正式训练。

### 6/10 · 两机 2 → 8 精确恢复

- 10:43:41 +08 复核 A10 八卡均 0 MiB / 0%，pmon 无进程，LoopCache 驱动与加载进程已退出。将只有 data 和 admit 证据的失败目录保留为 `$C/blocked-raven-r6`。10:43:51 +08 同候选、同命令、同参数重试，日志 `$L/smoke-raven-r6b.log`。A11 为 `$L/smoke-huginn-r6.log`。
- 两机 first、resume、continuous 子任务均 rc=0，最大长度 8,192 / 4,096，GBS=64，chunk=256。Raven 每阶段峰值依次 25,473、24,283、25,473 MiB，Huginn 为 38,967、38,085、38,967 MiB，均低于 73,728 MiB。
- 第 2 步 128 条恢复，八卡各 rank 的批次、optimizer、RNG、步骤、学习率、metrics、游标与连续对照一致，第 8 步 512 条，epoch_cursor=1、step_in_epoch=0，两个训练路径的验证 JSON 各自 cmp rc=0。两机均已通过 gate_train.compare 并进入种子备份。
- Raven 权重张量 SHA-256 step 2 `47f0d89f72bbc293c9afa5b11b116240870891f88b9d49cf26bb6c1da62a712c`，step 8 两路均为 `ff2f775f3425d46d6533ec64e7c67d5bc2a9a48431559b661bafac61ff0c0e3f`。Huginn step 2 `3b15871369c1b9c35ba28d8928a07b0d3c2f66016c69357b37f3137b1ce81743`，step 8 两路均为 `b514c5f21491d7d31fa3317fdfc8d1fbceb5e53d3a7a3b6e1f1bd1f092e90632`。仍需分别完成 weights-only 热启动和独立导出重载。

### 6/10 · 11:05 +08，Raven 正式启动，Huginn 补验重载

- 两机 smoke warm 均 rc=0，种子 step 8 权重张量摘要匹配，重新从 step 1 / 64 条计数。Raven warm 25,473 MiB，Huginn warm 38,007 MiB。两者最坏峰值 24.88 / 38.05 GiB，保留 chunk 256。
- A10 `smoke-raven-r6b.rc=0`，独立 SGLang 重载六例 spec_verify_ct 均为 23，目标和草稿图、selector 日志存在。`formal-gates-raven-s1.json` SHA-256 为 `43f8bda364b02bdd249708f6aade14e6f07f73c2fd3d96b1428354559d038056`，额外核对与 report、缓存审计和物理卡相符。清理过期烟测大张量 35,363,946,949 字节，保留 JSON、日志、resume canonical 和重载导出，见 `$E/pruned-smoke-raven-r6.json`。再验 `sha256sum -c "$E/protected.sha256"` rc=0，10 项通过。
- A11 的四个训练子任务通过后，导出已生成。重载时 GPU 0 有其他任务 PID 1611676（71,968 MiB），准入拒绝，`smoke-huginn-r6.rc=1`。无正式准入文件。未操作其他任务。原训练门禁证据保留在 `$C/smoke-huginn-s1`。
- 11:03:07 / 11:03:18 +08 在两台机器上发现协作方已启动对应的 train 会话，未重复提交。在 A10 `rh-d2-train-raven-s1` 实际执行 `launch.py --model-key raven --stage 1 --output "$C/raven-stage1-e1" --data "$A" --gpus 0 1 2 3 4 5 6 7 --batch 2 --chunk 256 --formal-gates "$E/formal-gates-raven-s1.json" --wandb-mode online --wandb-project raven-llama-3.2-dflash2 --wandb-name raven-llama-3.2-dflash2-stage1-e1 --keep-last 2`。已确认 recipe 与 8 个 capture rank 关联，13,767 步，GBS 64，accumulation 4。在线 [Raven c9426b56](https://forge.coreweave.com/wandb/529513043-tsinghua-university/raven-llama-3.2-dflash2/runs/c9426b56)。A11 仍在复验 gate_train 尾段，会话名不代表开训。

### 6/10 · 11:09 +08，Raven 首段核验，Huginn 排队

- A10 全量 step 0 的 878 条验证 loss 12.92107582、CE 12.92053986、acc 4.960244e-7、accepted_draft_tokens 0。前 5 步分别消费 64、128、192、256、320 条，loss 13.11050、12.95994、12.66833、12.24415、11.88618，grad_norm 117.45788、114.99527、109.60908、103.63689、109.26234，日志 lr 从 1.453488e-6 增至 4.360465e-6。SG、SpecForge、训练脚本摘要、manifest、实际 UUID 和八份 R32 capture 来源均匹配。
- 首三次 W&B 只读探针因服务端 lastHistoryStep=3 尚未更新而 rc=1。随后 public history 已到 step 28，摘要报 23。独立 `$L/join-raven-r6d.log` rc=0，scan_history 对齐前 5 步 train/loss、train/grad_norm、train/lr。11:09:24 +08 本地 step 70/13,767，4,480 条，loss 8.085507、grad_norm 4.610148、lr 5.159884e-5、平均 20.20 samples/s，粗略剩余 12.05 h，尚未进入首次定期验证与保存。八卡活跃，/homes 余约 1.1T。
- A11 协作方收尾任务未开训。11:06:02 +08 GPU 0 发现 PID 1637421，`$C/smoke-huginn-s1/reload/exit.json` rc=-15，`$L/train-huginn-s1.rc` 为 1。另发现该收尾脚本尝试读取未存储的 manifest.sizes，不复用该脚本。未写入或伪造准入证据。
- 11:07:06 +08 在 A11 持久 `rh-d2-smoke-huginn` 以 pidwait 监听已有 LoopCache 控制器与子任务退出，不占 GPU，不在 shell 中轮询。等待结束后复核源码提交、分支、证据、输出路径与设备。按原参数完整重跑 gate_train.py 至 `$C/smoke-huginn-s1-retry`，日志 `$L/{admission-huginn-r6b,smoke-huginn-r6b}.{log,rc}`，不改本轮候选。仅 rc=0 且独立核对 formal-gates-huginn-s1、报告、SHA、游标、八卡峰值和六例真实重载通过，才由 `rh-d2-train-huginn-s1` 执行 launch.py 至 `$C/huginn-stage1-e1`，日志 `$L/train-huginn-s1-r6.{log,rc}`。GBS=64、micro=1、accum=8、chunk=256、keep-last=2、W&B online huginn-3.5b-dflash2 / huginn-3.5b-dflash2-stage1-e1。已确认等待进程处于 ep_poll。不可并发另起，不删除现有未验完的烟测文件。
- Codex 本会话设每小时条件巡检，按日志补记每个跨越的 500 步和异常，独立于 Antigravity。尚未验证自动巡检的首次执行结果。

### 6/10 · 11:12 +08，W&B 历史与资源复核

- `$L/history-raven-s1a.log` / `.rc` 只读核验通过（rc=0）。本地 129/13,767 步，8,256 条，平均 20.94 样本/秒。loss 7.381454、CE 6.010057、acc 0.122242、accepted_draft_tokens 0.366449、grad_norm 5.435274、lr 9.447674e-5，均为训练指标。前 129 步样本游标、有限性和 688 步预热曲线正确。W&B API 状态 running，逐项对比 1–120 步的 train/loss、train/lr、train/grad_norm 与本地一致。尚无正式断点。
- 11:12:45 +08，A11 八卡均在外部任务中，控制器 PID 1633908；本任务等待进程 1647343，未占卡，当前没有 Huginn 正式训练或在线 run。未修改或停止其他任务。共享盘剩余 1.1T。

### 6/10 · 11:20 +08，接管检查与第 250 步验证

- 两个运行检出均为 clean 的 `loopspec-test`，固定 `c46973a2473202fb8e1f04ab62c0970fae90cf4e`，未 pull。11:16:56 +08 复核 `tmux list-panes`、`nvidia-smi --query-gpu=index,memory.used,utilization.gpu` 和 compute apps。按 GPU 0–7 顺序，A10 显存 MiB 为 [25529, 25687, 25745, 25735, 25735, 25761, 25173, 25753]，利用率 % 为 [99, 99, 49, 100, 55, 100, 49, 100]。A11 为 [72068, 71938, 72094, 71884, 73076, 71838, 72364, 72566] 和 [92, 96, 97, 96, 70, 92, 97, 83]，A11 的占用均来自 LoopCache。NFS `/homes` 余 1.1T。
- A10 仅有一个 `rh-d2-train-raven-s1`，8 个训练进程与各自的捕获进程同属该任务。`formal-gates-raven-s1.json` 摘要仍为 `43f8bda364b02bdd249708f6aade14e6f07f73c2fd3d96b1428354559d038056`。再次核对首 5 步 loss、grad_norm、lr、速率与 ETA 均为有限值，启动阶段累计速率依次 3.502、6.088、8.074、9.625、10.567 样本/秒，ETA 依次约 69.88、40.20、30.30、25.42、23.15 小时。
- A10 `$L/audit-raven-val250.log` rc=0。[W&B c9426b56](https://forge.coreweave.com/wandb/529513043-tsinghua-university/raven-llama-3.2-dflash2/runs/c9426b56) 状态 running，`scan_history` 逐项核对第 1–254 步 loss / lr / grad_norm 和第 0、250 步所有验证指标。第 0 步全量 878 条 loss 12.921076、CE 12.920540、acc 4.960244e-7、accepted_draft_tokens 0。第 250 步仅 128 条快速验证，loss 6.933453、CE 5.845324、acc 0.142779、accepted_draft_tokens 0.505725。11:19:48 +08 本地 279/13,767 步，17,856 条，loss 6.379212、grad_norm 2.237298、lr 2.034884e-4、平均 21.09 样本/秒，ETA 约 11.37 小时。首个正式断点计划在第 500 步。
- A11 `rh-d2-train-huginn-s1` 的收尾进程早于 11:04:59 +08 新出现的 LoopCache 控制器 PID 1633908。11:06:02 GPU 0 上 PID 1637421 触发竞争保护，`$C/smoke-huginn-s1/reload/exit.json` 记录本次服务 rc=-15，`$L/train-huginn-s1.rc` 为 1，未执行 launch.py。没有正式 gates、step 0、训练行或 W&B run。11:17:10 +08 按最新指令核验 tmux 和父进程后，仅终止本任务等待重跑的 pidwait 1647343。`smoke-huginn-r6b` 与 `admission-huginn-r6b` rc=1 是撤队结果，未创建 retry 目录。此条取代 11:09 的整轮重试安排，禁止重跑已完成的烟测或重复启动任一正式任务。未干预外部进程。
- A11 `$L/audit-h1-evidence-1118.log` rc=0，`CUDA_VISIBLE_DEVICES=` 只读调用锁定版 `cache.verify`、`verify_stage1`、`gate_train.check_files`、`compare` 与 `common.hashes`。复核最大长度 4096、512/16 条烟测数据、四个子任务峰值、8 个 UUID、2 → 8 位级恢复、warm 和种子全目录 SHA。正式 manifest SHA-256 为 `8961219147c0922177a86c1222ad97a11148fcb8a919d8a72261fb5d18ef68e5`，既有烟测导出 5 文件，model.safetensors SHA-256 为 `7aabdb91d4c50030cac5eba86a30c23038f9e522443e98be75a44f8315a7f286`。收尾脚本中 `read(base / "data/manifest.json")["sizes"]` 会出错，应由锁定版 `cache.verify(base / "data")` 返回。仍须在 A11 独占后仅对现有导出完成六例真实重载。保留 H1 全部证据及权重，Raven 已释放约 35.36 GB 大张量，暂未追加清理。

### 7/10 · 11:23 +08，修改前计划

1. 目的为只续接 Huginn 已中断的最后一步，解决收尾脚本读取不存在的 sizes 和重复开训风险。禁止重做烟测、覆盖导出或跳过重载。
2. 在原门禁增加受限恢复入口，复用缓存校验、四个原结果、逐位 compare 和种子核验。匹配本次导出的完整文件摘要后，在空闲 A11 对原导出补验。保留竞争失败证据。仅全部成功后发布一次正式门禁。
3. 仅本目录 `gate_train.py`、`test_contract.py` 与记录。用隔离 Git 检出取得管理入口，`cd "$D2_REPO"`、source 原 env，`python -P` 从原 `D2_TASK` 引用运行模块。两个训练检出均锁定 `c46973a247`，不 pull。
4. 成功标准为 CPU 预检只读，原烟测文件及权重不变，完整核验 2 → 8、峰值 <72 GiB 和 warm，原物理卡六例真实重载及图、selector 通过，且只允许一次正式训练。
5. 防范旧证据被替换、同伴并发启动或再次争用。核对 recipe、manifest、UUID、文件摘要、现有正式任务和数据目录。无独占或缺证据时停止，不手写通过结果。
6. 本地 `pytest --noconftest -q -p no:cacheprovider test_contract.py`、ruff、diff。A11 先用禁用 GPU 的入口读取原证据。资源释放后复查独占、tmux、路径与提交，只补重载。通过才运行原 launch.py 并核验首段与在线 W&B。

- 本地 CPU 6 passed (2.19s)，包括缺失中断证据、UUID 不符、已有门禁/训练目录、摘要改变和排他发布的负例。`git diff --check` 和与第 5、6 轮相同的 `ruff check --no-cache --select F,E9 *.py` 均 rc=0。追加全规则 `ruff check --no-cache gate_train.py test_contract.py` rc=1，共 10 条，基线 6 条，新增 4 条均是 CPU 测试的 import 排序与 dict 写法。尚未运行 GPU 补验。
- 本轮管理入口的 SHA-256 为 `25545416654b1693098920b3d9fc215229ee3dcb1685098fdfc4ca90ff511169`。基于 11:18 独立审计日志中 5 个文件的路径与 SHA-256，`sha256(json.dumps(hashes, sort_keys=True).encode())` 为 `6aa8c3687cbe403a441a3eb3ca527291ffece3b08739be90c8669c5bd0f02fe4`，传给 `--resume-reload`。

### 7/10 · 11:29 +08，H1 真实产物只读复核完成

- 管理入口提交 `3f8dc149e0acac12b8b98f2bbe0e927eadc6afa9` 已推送。A11 将 `loopspec-test` 单分支稀疏检出到新目录 `$R/tools-r7`，仅使用本实验 `gate_train.py`。运行仓库、包、训练脚本和两机检查点来源仍为 `c46973a247` 与 `cc387c98fe`。两份训练检出没有 pull。
- 11:25:57–11:28:24 +08，`$L/h1-audit-r7.log` rc=0。A11 从原仓库 source env，`export PYTHONPATH="$T:$PYTHONPATH"`，`CUDA_VISIBLE_DEVICES= "$P" -B -P -u "$R/tools-r7/$x/gate_train.py" --model-key huginn --target-gate "$G" --dest "$C/smoke-huginn-s1" --data-manifest "$A/manifest.json" --gpus 0 1 2 3 4 5 6 7 --batch 1 --chunk 256 --resume-reload 6aa8c3687cbe403a441a3eb3ca527291ffece3b08739be90c8669c5bd0f02fe4 --check-only`。四段原峰值 38,967 / 38,085 / 38,967 / 38,007 MiB。完成全部文件、精确恢复、种子、数据和导出摘要检查。原退出证据仍在，未写 report、正式准入或训练目录。未重跑四段烟测。
- 11:28:41 +08 建立唯一等待任务 `rh-d2-h1-reload-wait`，`$L/h1-reload-wait-r7.log` 记录 `waiting_for_exclusive_A11`，pidwait 1824821 已确认 ep_poll。等待 LoopCache 控制器和 worker 退出，不占 GPU。确认没有重复任务且八卡均空闲后，才尝试创建唯一的 tmux 会话 `rh-d2-train-huginn-s1`。存在同伴任务、已有产物、任一卡 >4 MiB / 非零利用率或存在计算进程即停止。复核管理入口、运行提交、目标门禁、失败记录 SHA 后执行同一 `--resume-reload` 命令，去掉 CPU 限制和 `--check-only`。原失败重载证据将保留在 `reload-contested-1639234`，六例真实 GPU 重载通过才排他发布报告。
- `$L/finish-huginn-r7.log` 和 `.rc` 覆盖补验及首个正式任务，`$L/train-huginn-s1-r7.log` 只在执行 launch.py 时创建。另核对门禁与报告相同、驱动摘要、权重摘要、数据摘要、峰值及六例 spec_verify_ct 均大于零，再次核查八卡。正式命令为 `"$P" -u "$T/launch.py" --model-key huginn --stage 1 --data "$A" --output "$C/huginn-stage1-e1" --gpus 0 1 2 3 4 5 6 7 --batch 1 --chunk 256 --formal-gates "$E/formal-gates-huginn-s1.json" --keep-last 2 --wandb-mode online --wandb-project huginn-3.5b-dflash2 --wandb-name huginn-3.5b-dflash2-stage1-e1`。目前尚未执行。已更新本会话既有巡检规则，禁止并发另起。

### 7/10 · 11:33 +08，A10 Raven 第 500 步与 A11 独占准入

- Raven 运行版 `c46973a247` 未变。第 500/13,767 步消费 32,000 条，训练 loss 5.728043、CE 4.698736、acc 0.236187、accepted_draft_tokens 1.057044、grad_norm 1.307827、lr 3.640988e-4，平均 21.061 样本/秒，ETA 11.20 小时。与第 250 步同口径的 128 条快速验证 loss 6.114431、CE 5.064421、acc 0.202741、accepted_draft_tokens 0.881040。11:30:05 前 5 分钟八卡平均利用率分别为 92.1%、93.3%、93.7%、90.4%、92.4%、94.3%、92.7%、91.4%。
- 11:31:34 后调用锁定版 `gate_train.check_files` 检查 `$C/raven-stage1-e1/step-0000500`，约 6.0 GiB。model.pt、8 个 rank、8 份 profile、canonical 全文件校验通过。epoch_cursor=0，step_in_epoch=500，recipe 来源与数据摘要均与正式门禁一致。complete.json SHA-256 `07182def324a409e9bc49e21c60464d58f1a0c2a4af3dd70bde1e9d176886bad`，model.pt `f5cac43f60701b48c1b5dd0e137b1b3c3bd5f47393280aa464ab66224eacf6d7`，canonical/model.safetensors `29ef19cd7a548806d29368530d8e5c0b15f4b184df0c07fb349780a3a983998c`，元数据记录的权重张量摘要 `f0faddc6cbe420b18f47e6c34557da37cdb146ca1b6c74b862b439ce18348daf`。
- `$L/{check-raven-500,recheck-raven-500,server-raven-500}.log` 的在线核验因服务端停留在 498 步 rc=1。训练未中断，客户端 events 中 step 500 的训练、验证均存在。11:33:04 `$L/online-raven-500.log` rc=0，[W&B c9426b56](https://forge.coreweave.com/wandb/529513043-tsinghua-university/raven-llama-3.2-dflash2/runs/c9426b56) 为 running，补齐 499–526 步。合计 1–526 步 loss、grad_norm、lr 和验证 0/250/500 全部对齐。下一里程碑为 688 步预热结束及第 1,000 步断点。
- A11 的 `python -P` 实际导入检查 rc=0，common、cache、preflight、launch、gate_target、service 全部指向 `c46973a247` 原检出。`h1-reload-wait-r7.rc=0`，LoopCache 控制器退出，八卡 0–4 MiB、0% 利用率、无 compute apps。11:32:48 进入唯一会话 `rh-d2-train-huginn-s1`，先运行 `--resume-reload`。此时仍在验证已有产物，不能记作正式启动。

### 7/10 · 11:39 +08，Huginn 重载通过与正式 Stage 1 首次启动

- A11 原物理卡 `GPU-7ec706d4-ff8b-5a41-ae89-0ea2488746de`。原导出恢复入口 rc=0，原中断证据保存在 `$C/smoke-huginn-s1/reload-contested-1639234/exit.json`，SHA-256 仍为 `9fc96732f5e73713fd80cc5f75e4baa84bc9881f320a839b0a66a6164dd2e84c`。没有重做烟测、生成数据或导出。11:36:55 从实际日志确认 target verify CUDA graph end 和 DFLASH selector decode folded，11:37:00 确认 draft verify CUDA graph end。
- `reload/reload.json` passed=true，short / 1025 / 2049 按 greedy、sampling 排列的 spec_verify_ct 为 8、4、1、1、10、13，六例均由原生 65508 停止。`$E/formal-gates-huginn-s1.json` 与 `$C/smoke-huginn-s1/report.json` SHA-256 均为 `9af9460b8cf16356f3462d5fe6c995782c2dd19a8b8f2e8e62597931d34f351a`，exact_resume、warm 为真。最高 38,967 MiB，采用原 chunk 256。
- 11:37:20 +08 同一 `rh-d2-train-huginn-s1` 进入原检出 `launch.py`，PID 1859185，torchrun PID 1859711，正式输出 `$C/huginn-stage1-e1`。11:38:35 核实 recipe 为 881,458 / 876，1 epoch、13,773 步、GBS 64、8×1×8、chunk 256、warmup 5%、constant 5e-4、anchors 512、gamma 7、selector 1.0、smoke=false。command.json 核实 keep-last 2、W&B online，客户端 [Huginn cdd16601](https://forge.coreweave.com/wandb/529513043-tsinghua-university/huginn-3.5b-dflash2/runs/cdd16601) 首次 online，尚未写入首步。
- 11:38:52 +08 用 `nvidia-smi --query-compute-apps`、psutil 进程树、八份 preflight 和 command.json 对照正式 gates，两机均为 8/8 GPU、全部计算进程归属各自唯一 torchrun，rc=0。两机运行 SHA 仍为 `c46973a247`。H1 正在加载 R32 捕获进程，下一步复核 step 0、首五步和 W&B 服务端。

### 7/10 · 11:42 +08，双机首段和在线指标复核

- 11:40:47 A11 `validation-step-0.json` 为全量 876 条，loss 11.34210873、CE 11.34127998、acc 1.385778e-5、accepted_draft_tokens 9.924409e-6。8 份捕获记录的运行来源、R32、taps [1,33,65,97,129]、最大长度 4096 均匹配。正式首五步逐项读取 `training.jsonl` 如下。累计速率包含启动开销，前几步 ETA 波动较大。

| Huginn step | 样本 | loss | grad_norm | lr | 样本/秒 | ETA 小时 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 64 | 11.323208 | 18.376984 | 1.453488e-6 | 3.061 | 79.99 |
| 2 | 128 | 11.314682 | 19.058359 | 2.180233e-6 | 4.399 | 55.66 |
| 3 | 192 | 11.205415 | 18.943478 | 2.906977e-6 | 5.075 | 48.24 |
| 4 | 256 | 11.147182 | 19.560835 | 3.633721e-6 | 5.714 | 42.84 |
| 5 | 320 | 10.997210 | 19.837049 | 4.360465e-6 | 5.940 | 41.20 |

- A10 `$L/raven-warmup-688.log` rc=0，累计核验 [Raven c9426b56](https://forge.coreweave.com/wandb/529513043-tsinghua-university/raven-llama-3.2-dflash2/runs/c9426b56) 第 1–694 步 loss、lr、grad_norm。第 686 步日志 lr 为 4.992733e-4，第 687、688、689 步均为 5e-4，符合 688 步预热后的日志口径。第 702 步本地 44,928 条，loss 5.233237、grad_norm 1.196424，平均 20.797 样本/秒。
- 在两机各自的 `D2_REPO` 和 env 下用只读进程树检查，门禁、正式准入和 command.json 的 UUID 相同，全部 16 张卡每卡 1 个训练 rank 加 1 个对应捕获进程，无外部进程。A10 与 A11 物理卡 0–7 显存快照分别为 [25529,25845,25745,26065,25867,25893,25525,25753] 和 [38397,39475,38861,39129,39553,38689,38653,38645] MiB，利用率分别为 [100,100,100,53,98,99,100,100]% 和 [100,100,100,100,40,85,55,100]%。
- A11 `$L/join-huginn-r7{,b,c}.log` 的首次查询因 W&B 服务端还在 step 4 而 rc=1。11:43:18 的 `join-huginn-r7d.log` rc=0，[Huginn cdd16601](https://forge.coreweave.com/wandb/529513043-tsinghua-university/huginn-3.5b-dflash2/runs/cdd16601) 为 running，服务端第 15 步，前 5 步的 loss、grad_norm、lr 和第 0 步全量验证全部与本地一致。两机未重启、未重复开训。
- 清理先做只读预览，再逐文件核验路径、非符号链接、链接数、角色、所属任务和尺寸。H1 首五步在线确认后，仅移除烟测四个训练子目录中 39 个大张量及旧 r2/r5/r6 临时门禁的 6 个大张量，rc=0。保留完整的 H1 烟测种子（约 21 GiB）、resume canonical、实际重载导出、通过的目标门禁、日志、JSON 及全部正式产物。清单 `$E/pruned-smoke-huginn-r7.json` done=true，SHA-256 `f7e14c4ea73017cc29d01ffa73c82f29e40f93f8ee75189895352541b48052b5`。合计 102,097,828,644 字节，`/homes` 从 1.1T 升至 1.2T，仍为 99%。门禁和报告 SHA 复查未变。
- 11:44:23 +08 两机 `$L/latest-{raven,huginn}-1144.log` 均 rc=0。运行检出仍 clean 且固定 `c46973a247`。A10 本地 754/13,767 步，48,256 条，loss 4.803591、grad_norm 0.976079、lr 5e-4、20.781 样本/秒，ETA 11.13 小时，W&B 客户端 753、服务端已核对至 748。第 750 步本地 128 条快速验证 loss 5.560088、CE 4.533462、acc 0.251508、accepted_draft_tokens 1.217754。A11 本地 28/13,773 步，1,792 条，loss 7.701507、grad_norm 4.702565、lr 2.107558e-5、8.266 样本/秒，初期 ETA 29.56 小时，W&B 客户端 27、服务端已核对至 23。下一次检查 A10 第 1,000 步断点、A11 第 250 步快速验证和第 500 步断点。

### 7/10 · 2026-12-25 22:56–23:00 +08，A10 Raven Stage 1 完成及正式导出

- 本次仅操作 A10（经本对话 X5 持久连接），独立检出 `/homes/ruoxi07/repo/sglang-20261225-raven-huginn-d2` clean，直至导出校验结束均保持 `c46973a2473202fb8e1f04ab62c0970fae90cf4e`，SpecForge test `cc387c98feab6bc7a8b06d48213d519be604d528`。22:56:28 复查 GPU 0–7 空闲，未操作外部 PID 828810。下文 R 为 `/homes/ruoxi07/experiments/loopspec/2026-12-25-raven-huginn-dflash2`，E、C、L、T 对应 R 下的 evidence、checkpoints、logs 和检出内本实验目录（T）。
- `$C/raven-stage1-e1` 正式训练 rc=0，13,767 步覆盖 881,041 条，1 个完整 epoch，无信号中断。末次 878 条全量验证 loss 3.709956、CE 2.895928、acc 0.423729、accepted_draft_tokens 2.464115。[W&B c9426b56](https://forge.coreweave.com/wandb/529513043-tsinghua-university/raven-llama-3.2-dflash2/runs/c9426b56) finished，导出程序逐行检查服务端 1–13,767 步 loss/LR，末步 5e-4。
- 在检出根 source 本实验 env.sh，`tmux rh-d2-export-raven-s1` 执行 `"$D2_PYTHON" -u "$T/export_model.py" --model-key raven "$C/raven-stage1-e1" "$E/gate-target-raven" 0`。GPU 0 `GPU-28724466-676c-013c-747a-ae88ed3f11ec`，`$E/reload-raven-s1-839526` 服务 rc=0、无竞争，target/draft CUDA Graph 和 selector folded 均命中。short/1025/2049 各 greedy、sampling 的 spec_verify_ct 依次为 6/16、12/7、10/14。23:00:43 `$L/export-raven-s1.rc=0`，含独立校验 `sha256sum -c "$E/protected.sha256"` 全部 10 项 OK、hashes、gate_train.check_files 及种子清单复查。
- `/homes/ruoxi07/models/Raven-Llama-3.2-DFlash2/model.safetensors` SHA-256 `860cbf942cca1d7e28dc6ddb323be1a65f17244a427b38dcaeeb550b61f7beb2`。`$R/seed-checkpoints/raven-epoch1/model.pt` 为 `9d49dfe79ab19dd58911f918d5c281f10ee561a6b2fcdc24adca23a1fb3d1a2f`，权重张量 `2678d93c0a4d86140cf652a2ceb74b491871fb03dcc7d0ba9d6213b8925df0c1`。种子清单 SHA-256 `30c44b8700909e592c61d03b9fda200fd4cd4202f7849951c706e102deee3b0a`，`$E/raven-stage1-export.json` 为 `60300b6edffac8ca800426d207294ab6f3485ecf6d854a191261e5e0bb93a6e3`。

### 8/10 · A10 Raven Stage 2 修改前计划

1. 把已验证的 Raven Epoch 1 接入 Ouro 风格的 on-policy 退火。上轮 H1 重载恢复已占用第 7 轮，沿用原计数。
2. 先分层抽同一批 200 个独立 prompt，比对 raw continuation 和手写 Llama chat，依据有效停止、截断、重复率选格式。复用全深 R32 AR，在空闲卡分片，按 math/code/reasoning/chat 配齐 30k/20k/25k/25k，另留每域 256 条。全量审计后使用正式种子做 8 卡恢复与导出重载，再准入训练。
3. 仅本目录新增 raven_prompts.py、raven_rollout.py、raven_stage2.py 和 CPU 契约测试，按需扩展 service.py 的图批量列表。复用 prepare_data、cache、supervised、gate_target、gate_train、launch、train_anneal、export_model。不改内核、SpecForge 或任何原权重。
4. 验收要求 200 对真实生成、stops=[128001,128009]，零 MASK、零跨 Stage 2 分割用户组与旧验证用户重叠，七集审计，标签只覆盖生成段。正式训练必须有新版本目标门禁、真实 seed warm start、2→8 逐位恢复、峰值 <72 GiB 和重载证据，100k×3、GBS 64、4689 步、3e-4 cosine 至 0、W&B online。
5. 风险包括无原生模板、EOS 错配、退化续写、NFS 空间、其他进程和检出版本漂移。保留所有原始响应及拒收原因。GPU 仅用 A10 空闲物理卡，7 忙则生成排除，八卡准入不足时停止，绝不干预他人进程。
6. 验证采用本地 pytest、ruff、git diff --check，推送 loopspec-test 后只同步已完成导出的 A10。source env.sh 后用 tmux 跑生成与门禁，逐项核验 JSON、UUID、SHA、准确恢复、显存及 W&B。验证和评测前禁止把单次生成吞吐当作配对加速比。

### 8/10 · 23:07 +08，本地 CPU 与 A10 只读数据预查

- 独立归档提交 `084adacb22baffc9e7d3c9623d5e5983af9747db` 已推送。23:01:31 A10 0–6 卡空闲，卡 7 有新的外部负载（PID 839121，约 53.5k MiB），未干预。原 PID 828810 未在列表中。
- `$L/raven-source-audit.log` rc=0，6 个 parquet 与 PerfectBlend JSONL 均为 1,420,909 行。验证候选仅从两次 Stage 1 分割及 demo 以外选择，对全部用户键按 NFKC、casefold、空白归一化，只保留孤立会话。Raven tokenizer 无 chat template，独立读回 BOS/EOS 为 128000/128001，assistant header 末四个 ID 为 [128006,78191,128007,271]。
- 探测与 rollout 同用 T=0.7、top_p=0.9、top_k=-1、上限 1024，满长有效响应与自然停止分别计数，32 token 以下、重复尾部、MASK 和评测命中拒收。按合格自然停止数、合格数、较少循环及较少触顶依次选格式。原始探测不并入正式训练。
- `ruff check --no-cache --select F,E9 *.py`、`git diff --check`、`python3 -B -m pytest --noconftest -q -p no:cacheprovider test_contract.py test_raven_stage2.py`（12 passed）、`python3 -B train_anneal.py --cpu-contract` 均 rc=0。下一步只同步 A10，实测探测、分片与门禁。

### 8/10 · 23:07–23:10 +08，A10 同步和 Stage 1 历史回查

- 运行提交 `35afccbaa09e71d1cb5ebca715bb4d78219a7877` 已推送。确认导出 rc=0、A10 目录与原始 HEAD 后于 23:07:52 仅在 A10 `git pull --no-stat --ff-only origin loopspec-test`，rc=0，工作区 clean。23:08:02 `rh-d2-probe-raven-s2` 以 `"$P" -u "$T/raven_rollout.py" prepare-probe` 启动。23:08:38 `$L/cpu-raven-s2.rc=0`，原 venv 12 passed、调度检查通过，provenance 指向本检出和 `cc387c98feab6bc7a8b06d48213d519be604d528`。分组后 Stage 1 缓存重新核对 train 483,841,437 tokens、val 576,118 tokens，零 MASK。
- 回查 Stage 1 训练行与 57 份验证报告 rc=0。13,767 行步号连续，loss 与 grad_norm 全部有限，训练计时 42,253.79 秒，20.8512 样本/秒。末步 train loss 3.274954、grad_norm 0.546221。GPU 0–7 峰值 [26257,26607,26715,26539,26601,26319,27011,26523] MiB。现存断点 13,500 和 13,767。training.jsonl SHA-256 `bc0a491087eccb516f4cfe32698083a965f852c7be70e36a443d5c42739115a7`，末步 complete.json `fe3ac3f0ad1b35c79e32b6371f066454cdd0f5665276d543fb8d7c3ad1d7b2e7`，protected.sha256 清单 `730f74072ca98db38b14fdb651b798f543647ddd911198b3f11810577227a95d`。
- 只有 step 0 与 13,767 是 878 条全量验证，loss 从 12.921076 降至 3.709956。中途每 250 步抽 128 条。按 500、1000、…、13500 的顺序，事后读回的快验 loss 为 6.114、5.136、4.786、4.618、4.503、4.424、4.347、4.301、4.248、4.221、4.177、4.150、4.125、4.096、4.072、4.053、4.035、4.012、3.998、3.985、3.968、3.955、3.948、3.924、3.916、3.906、3.900。此为回查，之前的定时巡检环境未挂载本地工作区，未将其当作实时检查。

### 8/10 · 23:12:32 +08，分层提示审计

- A10 `rh-d2-audit-pool-raven-s2` 独立只读回查 rc=0。对六个 parquet 全 1,420,909 行按原始索引取回候选，逐条复核 domain、prompt、全会话用户键、Stage 1 分割、去重及七集 NFKC / 8-word / 64-char 筛查。203,401 条全部匹配，涉及 297,559 个互斥用户键。按 math/code/reasoning/chat，训练候选 60,000 / 40,000 / 48,759 / 50,000，独立验证候选 1,536 / 814 / 556 / 1,536，另有每域 50 个探测 prompt。
- `$R/prompts/raven-r32/manifest.json` SHA-256 `4fec5835b83e3fa8bcfc4ec9d4c7a398a64d916c36fded0a93d67c1e7118aff5`，同目录 probe.json 为 `f00a6a3c7b748773b7ba8abb53415496209e1636f1807cdf2ef9b5ac32dca5e3`。23:10:55 GPU 0 的 R32 AR 成功捕获 decode graph [1,2,4,8,16,24,32,40,48]。正式 rollout 须等待探测完整退出。

### 8/10 · 23:16:48–23:17:56 +08，探测通过并启动 A10 八卡正式生成

- `$L/probe-raven-s2.rc=0`，同一 GPU 0 真实执行 200 对，服务 exit rc=0、无竞争。原始响应 `$R/trajectories/raven-r32/probe-1798211361843073245/responses.jsonl` SHA-256 `4b4d9f69c979f1d3f3eba21fc4cac0d0c660cf84ed2ce67c44a51d9fd151e301`，汇总 `$R/trajectories/raven-r32/probe.json` 为 `ef3d70e946481716d37dc2b90d3dcf274190279658539b9e154fbb9e488358e0`。
- 选择 raw（BOS + 可选 system 与用户文本，双换行衔接，不添加 assistant 标签）。raw 合格 184/200，自然停止 91/200，其中合格 90，109 条达到 1024，拒收重复 12 和泄漏 4。chat 合格 179/200，自然停止 52/200，其中合格 50，148 条达到 1024，拒收短答 2、重复 16、泄漏 3。全部停止为 128001，未出现 128009 或错误的 65505。raw 合格数据平均生成 712.97 tokens，仍有 94 条有效满长样本，按 Ouro 规则保留实际生成部分，不补 EOS。以上不代表胜任度或测试集正确率。
- 23:16:49 八卡 0 MiB/0%，compute apps 为空。没有向任何外部进程发送信号。23:16:56 启动 `rh-d2-rollout-raven-s2`，复查 protected 10/10 成功。23:17:18 `"$P" -u "$T/raven_rollout.py" rollout`，锁定 R32、raw、A10 卡 0–7，分片 contract.json 为 `e24940294830e8fc63f3a6b910dffe2f0224bce58493575b99d197f7b7b51680`。
- `$L/pipeline-raven-s2.log` 顺序管理 rollout 和 `"$P" -u "$T/raven_stage2.py" build|gate|train|publish` 各阶段。每段单独执行，tmux 名依次为 `rh-d2-{rollout,cache,smoke,train,export}-raven-s2`，日志与退出码 `$L/{rollout,cache,smoke,train,export}-raven-s2.{log,rc}`。每段检查 HEAD 与 clean，失败即退出。八卡准入有外部进程将停止，不自动重试。此时仅启动生成，后续阶段待实测。

### 9/10 · 仅评测驱动，修改前计划

1. 给完成两阶段导出的 Raven 增加 A10 单 UUID 四路同口径验收。
2. 按 AR → v1 DFlash → Epoch 1 → Stage 2 顺序，在相同输入、停止条件和每批预热后执行；先校验导出报告、种子、运行版本和物理卡，再计时和逐行对照。
3. 仅本目录新增 `raven_eval.py`、`test_raven_eval.py` 和记录。驱动单独从 Git 同步，`-P` 复用 R8 的 common、service、raven_prompts 和训练运行时，禁止向活跃检出拉取。
4. L=2K 解释为每请求最多生成 2,048 tokens，自然停止。B=1/2/4/8/16，两种模式均覆盖。沿用 Ouro 的采样 T=1、top_p=0.7、top_k=-1。按批配对，输出 decode/e2e、接受长度/率、实际图回放、零回撤、greedy 完整 token/终止差异和配对 95% bootstrap 区间。
5. 旧版块宽 16，新版 8，分别按 15/7 候选校验。防止短输出掩盖并发、不同卡或模板漂移。原始差异不得过滤成通过，采样不以相同随机种子对齐 token。
6. 本地与 A10 CPU pytest、ruff、git diff --check、真实 tokenizer 冻结用例。仅当主流程、导出及重载全部成功且 GPU 0 空闲时运行 GPU 评测，保留所有输出和日志。

### 9/10 · 23:20–23:21 +08，本地评测契约与正式分片首段

- `ruff check --select F,E9 --no-cache *.py`、`git diff --check`、`python3 -B -m pytest --noconftest -q -p no:cacheprovider test_contract.py test_raven_stage2.py test_raven_eval.py` rc=0，16 passed。每方法每模式 B=1 共 56 批，其余各 8 批；MT-Bench 仅抽第一轮。除主计时外，每方法另取 4 个固定输入各 256 次双 token 短采样，记录与 AR 的经验总变差距离及整批置换检验，作为分布诊断，不作为同分布证明。
- R8 正式生成首段，A10 八卡全 ready。23:19:56 每卡利用率 97%，显存依次 49446/49470/49468/49434/49460/49472/49428/49468 MiB。23:20:08 只读复核 287 条，260 合格、22 评测命中、4 循环、1 过短。八个分片卡号一致、原始行号无重复，合格段均满足掩码与停止条件。23:21:10 已达验证 math 256 条配额。尚未启动训练。

### 9/10 · 23:21–23:26 +08，A10 评测环境与独立验证集复核

- 驱动提交 `fd2767483f2fcaf0c9c4b3d2b94af25b247ccb3d`，raven_eval.py SHA-256 `fc0d5733450af4979af1253a294724341c210f365005782fd3a19f8595d34742`。A10 独立 Git sparse clone `/homes/ruoxi07/repo/sglang-20261225-raven-eval-r9`，仅取 loopspec-test。没有向运行中的检出 pull。
- `$L/plan-raven-s2.rc=1`，初次稀疏检出缺少原有设备检查依赖，14 passed、2 failed（ModuleNotFoundError: devices）。单文件模式尝试 rc=1（cone 模式仅接受目录）。在评测检出用 `git sparse-checkout add research/loopspec/experiments/2026-12-19-dory-loop4` rc=0，cmp 确认 devices.py 与 R8 版本一致。未改任何源文件、参数、门禁或测试。原样重跑 `$L/plan-raven-s2b.rc=0`，16 passed，`"$P" -P -B -u "$U/raven_eval.py" --plan-only` 真实 tokenizer 用例通过。U 为上述评测检出同名实验目录，PYTHONPATH 首项为 R8 的 T。运行时锁定 `35afccbaa0`，SpecForge `cc387c98fe`。
- 23:23:22 `rh-d2-wait-eval-raven-s2` 通过 tmux wait-for 等待主流程退出，无 GPU 占用。只在总 rc、正式导出 rc 均为 0、报告完整、两个检出及脚本摘要正确后执行 `"$P" -P -B -u "$U/raven_eval.py"`。须再次独占 GPU 0 原物理 UUID。日志 `$L/eval-raven-s2.{log,rc}`，预期产物 `$R/results/raven-paired-2k`。尚无评测结果。
- 23:25:56 `$L/audit-val-raven-s2.rc=0`。验证候选实际生成 1,192 条，剔除评测命中 96、循环 65、过短 7，保留四域各 256 条，其中 581 自然停止，443 达到长度上限。逐条复核原始 ID、来源域、与 Stage 1 train/val 隔离、独立用户、分片、GPU UUID、提示重新编码、7 集泄漏、生成段掩码和停止条件；合格行按 (id, sha256(原始行含换行)) 排序后 json.dumps 摘要 `0df9b7bddebe1fb73b851b065bdec73a1cc3c4a788ace160bdab9ef67b3a7054`。最终缓存发布时仍须再次全量比对。
- 23:26:15 八卡每卡 128 条合格验证，已进入训练轨迹生成。八个 GPU PID 均是本次 rollout 的子进程，无共享。按 GPU 0–7 已收 143/326/284/147/327/306/229/349 条训练轨迹，合计 2,111/100,000，剔除 17 循环、14 评测命中。各卡最近 15 个图回放日志速率中位数 959/967/921/974/879/960/908/865 tok/s，当前为数学域，不能直接外推其余三域。NFS /homes 余约 1.1T。独立 A10 定时巡检已登记，首次预定 23:40，尚未验证其环境可用性。下一节点为 100k 数量与全量缓存验收，八卡门禁未运行，正式训练、W&B、第二阶段导出和配对评测均待执行。

### 10/10 · 2026-12-26 10:37 +08，最后候选实施前计划

1. 用 A10 协助 Huginn Stage 2。A10 原检出 35afccbaa0 继续 Raven 四路评测，A11 原检出 c46973a247 继续 Huginn Stage 1 与导出，均禁止 pull。新代码只部署到共享 /homes/ruoxi07/repo/sglang-20261225-huginn-s2-r10。
2. A10 空闲卡 1–7 生成，GPU 0 等待原评测退出后按原 UUID 跑 Huginn AR、旧 DFlash 和目标门禁。A11 原训练成功才导出种子。两机预检 IB、2→8 逐位恢复与热启动、正式两机训练、发布与后两路配对。仅 IB 传输预检失败可回退 A11 八卡，重新执行相应门禁。
3. 仅本目录 huginn_prompts.py、huginn_rollout.py、huginn_stage2.py、huginn_eval.py、test_huginn_stage2.py、launch.py、train_anneal.py 和本记录。SpecForge 固定 cc387c98fe。
4. 采用本地已有的 ShareGPT 用户提示，排除全量 PerfectBlend 用户键，严守七集过滤、独立验证、原生模板、4096 上限、65516 零冲突。目标 100000+1024。GBS=64，16×1×4，3 epoch、300000 样本、4689 步、3e-4 余弦至零。W&B online、摘要、重载与同机同 UUID 的两阶段评测均须验证。
5. 风险为候选不足、NFS 重名或延迟、KV 容量、IB 回落 Socket、外来作业。按节点写日志，全局 rank 原子落盘并同步，NCCL 实际 IB 证据、设备独占和依赖校验失败即停止相应路径。禁止第 11 轮。
6. 本地 ruff check --select F,E9 --no-cache *.py、git diff --check、python3 -B -m pytest --noconftest -q -p no:cacheprovider、train_anneal.py --cpu-contract，远端再核对 SHA、环境、GPU、内存、端口。以真实轨迹、精确断点、节点日志、验证曲线、重载和配对计时作为验收依据。
- 接管只读核验：Raven Stage 2 已结束，4689 步 / 300000 条，W&B 8686e826 finished，导出记录已存在。A10 GPU 0 仍在评测。A11 10:33 左右 Huginn 约 10838/13773。两机 ibp169s0f1 均在线，mlx5_0 DOWN、mlx5_1 ACTIVE。A10 CPU 日志 h10-source-audit.rc=0，PerfectBlend 排除集合 1348692 个键，ShareGPT 单取 48–4096 字符、未过滤评测时有 107528 个额外唯一用户键。

### 10/10 · 10:49 +08，候选与本地验收

- A10 只读 CPU 审计 h10-audit{2,3,4}.rc 均为 0。ShareGPT 缓存 5ddf3517c76b0b4d33be21363e5aeb2f20f723a69666ee84a38e85ab5e4bbdc0，排除全量 PerfectBlend 提示并过滤七集后为 145511 个初选用户键。按 Huginn Stage 1 train/val 共 882334 行追溯 1117532 个用户键，剔除相交的 16443 个原始会话家族，再逐键排除全量 PerfectBlend。16 字符以上的预估仅 91509 个，其中验证家族约 2110 个。实际数量以原生分词、长度和复核为准。
- 100k 指训练轨迹数。先遍历不同单轮用户提示，再重采未通过者，缺口以同提示第二条不同的随机回答补足，训练每题最多 2 条，验证严格 1 条。按家族分割，单个用户键只保留一份，全程无旧助手答案。发布时独立重演源数据筛查、逐条重编码、核对生成段 mask 及唯一提示数。原生模板，R32，T=0.7、p=0.9、上限 1024、不补 EOS。208 个 NFS 独占分片，晚到的空卡可加入。
- 本地基线 e18c5f7aa0。按 5–9 轮的 ruff check --no-cache --select F,E9 *.py、git diff --check、git diff --cached --check 均 rc=0。/opt/anaconda3/bin/python3 -B -m pytest --noconftest -q -p no:cacheprovider 全目录 25 passed (3.41s)，train_anneal.py --cpu-contract rc=0，双机和单机的 100000 样本调度均 1563 步、尾步 32 条。附加默认全规则 ruff check --no-cache huginn_*.py test_huginn_stage2.py launch.py train_anneal.py rc=1，80 项，原两文件已有 17 项。新增为导入顺序、dict 写法、抑制注释、正则标志别名和测试 lambda 风格。未改动候选或跳过计划门禁。
- 本轮只新增/修改授权 8 个文件，不在运行检出同步。IB 预检须有 Gloo 主机顺序、16 rank NCCL all-reduce=120 和逐进程 IB 日志。16 卡正式运行前独立核实最大长度烟测、真实种子、逐位 2→8、峰值 <72 GiB、重载。配对固定 GPU-28724466-676c-013c-747a-ae88ed3f11ec，B=1/2/4/8/16，greedy 与 T=1,p=.7，L=2048，输入 ≤2032。KV 回撤或满宽图缺失须显式报告对应组不完整，不出该组加速比。

### 10/10 · 10:50–10:53 +08，双机隔离部署与持久衔接

- 代码提交 `098d8d28e45228f5508143e03114b96dab33683e`，git push origin HEAD:refs/heads/loopspec-test rc=0。A10 从 fork 单分支浅克隆到 `/homes/ruoxi07/repo/sglang-20261225-huginn-s2-r10` rc=0。两机分别验证 clean、provenance、sglang.__file__、SpecForge test cc387c98fe，rc=0。没有向在用的 35afccbaa0 和 c46973a247 检出拉取提交。此后的记录提交不进入运行检出。
- 复核 Raven Stage 2 正式 exit.rc=0，4689 步，300000 样本，3 个完整 epoch。[W&B 8686e826](https://forge.coreweave.com/wandb/529513043-tsinghua-university/raven-llama-3.2-dflash2/runs/8686e826) 由导出门禁核实 finished、上传 4689。最终验证 1024 条，loss/CE/acc/accepted_draft_tokens 分别 1.52193/1.11071/0.72126/4.67167。旧验证 878 条为 3.95455/3.07729/0.41348/2.39189。导出 `Raven-Llama-3.2-DFlash2-onpolicy100k/model.safetensors` SHA-256 894dc3b718f729e2935777de63a43636535bcd4d1f4db30900d46859c7a35c85，raven-stage2-export.json 摘要 1f4d816adfac18580890d6e54286d7b8350bca6d0681a22acac88d4dc3ca50af。Raven 评测尚在执行。
- 本地 --collect-only 和完整重跑为 25 项、25 passed in 3.39s，rc=0。更正上一版记录中的计数笔误。A10 10:52:12 `$L/h10-qa.rc=0`，禁用 GPU，4 个受保护模型清单 `sha256sum -c` 全 OK，真实 tokenizer `huginn_eval.py plan` 通过，各模式 B1=56 批、B2/4/8/16 各 8 批，`train_anneal.py --cpu-contract` 和 pytest 全目录 25 passed in 6.94s。受保护清单 SHA-256 730f74072ca98db38b14fdb651b798f543647ddd911198b3f11810577227a95d。
- 10:50:34 A10 1–7 号卡全部 0 MiB / 0%，唯一 compute app 在 GPU 0；可用内存 1.9 TiB，swap 8 GiB 已用满，/dev/shm 余 989 GiB，/homes 余 1006 GiB。10:51:02 通过 tmux `rh-d2-rollout-huginn-s2` 在新检出 source env.sh 并运行 `"$P" -u "$T/huginn_rollout.py" rollout --gpus 1 2 3 4 5 6 7`，成功才进入 `build`。原始目标单独生成，不读取 Stage 1 导出。10:52:52 核实训练/验证提示池 88850/2094，pool manifest SHA-256 a17af931f34d04415ee6aed0e9b541cd05ea55b03a56a35fd5960867407d966a，生成契约 SHA-256 84d26fd78f19d584f975236162e70bbb9de6c61a8b80b7867e71bac55e33edcf。
- A10 `rh-d2-wait-gpu0-huginn` 已注册 tmux wait-for，`rh-d2-signal-raven-gpu0` 监听原评测 pane PID 931498。须有 exit=0 和 summary，原 UUID、独占检查通过才跑 `huginn_eval.py part1` → `gate_target.py --model-key huginn --gpu 0 --dest "$E/gate-target-huginn-s2"` → 若有剩余工作再 join 0。切换评测方法时短暂空卡不会触发接管。
- A11 `rh-d2-export-huginn-s1-h10` 等待原训练 pane PID 1852638 与 finish-huginn-r7.rc=0，先以 c46973a247 复核权重并 `export_model.py --model-key huginn "$U" "$E/gate-target-huginn" 0`，检查报告、种子和保护清单，然后切换到独立新检出，若仍有工作则 join 0–7。10:52:52 A11 [Huginn Stage 1](https://forge.coreweave.com/wandb/529513043-tsinghua-university/huginn-3.5b-dflash2/runs/cdd16601) 10991/13773，已消费 703424 条。尚未导出。
- 两机各自 `rh-d2-pipeline-huginn-s2-a10` / `rh-d2-pipeline-huginn-s2-a11` 于 10:52:30 启动 `huginn_stage2.py coordinate`。控制器仅等待三个前置流程的原子 .rc、输入与设备准入，尚无 IB/烟测/正式训练结果。以上任务的独立日志、退出码在 `$R/logs/<去掉 rh-d2- 前缀的会话名>.{log,rc}`。

### 10/10 · 10:54–10:56 +08，实卡与首批核对

- 10:54:57 七个 Huginn AR 服务均 ready，CUDA Graph 开启。10:55:21–10:55:28 禁用 GPU 的只读首段复核 `$L/h10-early.rc=0`。对 GPU 1–7 分别读取 6/6/3/11/5/8/11 条，共 50 条、7024 输出 token。核对 UUID、契约、原生模板重编码、验证家族、用户键、7 集、停止和掩码。40 条合格且自然停止，过短 9 条、命中评测 1 条被拒绝。10:56:11 初始验证分片共写 145 条，130 合格、13 过短、2 评测命中。各卡最近 15 个图回放速率中位数合计约 1000 tok/s，仅为生成日志快照，不能当配对评测或最终产能。
- 10:56:20 两机同秒 `nvidia-smi` 核验 16/16 A100 有效工作。A10 0–7 按卡序显存 MiB 为 35512/60454/60890/60510/59696/60758/60510/60004，利用率为 98/99/99/100/98/99/99/99%。GPU 0 为 Raven epoch1 B1 greedy；其余为 Huginn AR。A11 为 42539/39789/39697/39673/41359/39733/39707/39431 MiB，利用率为 100/100/100/100/100/100/100/80%。A11 Stage 1 已 11005/13773，704320 条、8.41 样本/s，按当前日志约剩 5h51m。/homes 余 1005 GiB。
- 11000 步里程碑 `$L/h10-wandb-11k.rc=0`，前 11000 条 loss、grad_norm 非有限值 0，当前 loss=2.730241、grad_norm=0.142508、lr=0.0005。128 条快验 loss=3.12714、CE=2.50987、acc=0.45775、accepted_draft_tokens=2.72111。10:56:21 `$L/h10-verify-h1-11k.rc=0`，原检出只读 check_files 验证 canonical、8 份 profile、8 份 rank 文件和 model.pt。step-0011000 的 complete.json SHA-256 为 fe1f3b75450ffb6bdb384b82cf7759a4007cc1d9d2e0012a62dc29e9d3f871ba，model.pt 为 887e5b7e7896cb99a8543f2570e0b8a355913166e291b6e609aef6f24bc9a50a。W&B API 再查 Raven finished/4689，Huginn running/11001，本地已报 11003。
- 尚未完成 100k、Huginn Stage 1 导出、A10 Part 1 和目标门禁。双机控制器处于等待状态，没有启动 Stage 2 优化器。下一步按已登记的依赖衔接，预算 10/10 已用完，不得自行改码开第 11 轮。
