# 2026-12-23 Dory 1.0-4B DFlash2 Stage 2 v2（方案 A：低噪退火版）

## 身份与预算

- 任务 ID / 用户请求：`2026-12-23-dory-4b-dflash2-stage2-v2` — 执行方案 A（先做两项快速排查，再以低噪完整闭合 `<think>` 轨迹和更密监督重跑 Stage 2），严格保留已有 Stage 1 与 Stage 2（`2026-12-22`）模型并用日期区分。
- 状态：已按用户指令暂停（Phase 1 rollout 中途停止，A10 全部 8 卡已释放，已生成轨迹保留可断点续跑）
- 代码基线 SHA：`362c68c49e6edd251ce5be0902704a8b03e5ba49`（`sglang` `loopspec-test`）；`SpecForge` `test` `74ba268618455eeee36bdbfee3d99aea989c2bef`；参考 `LoopSpec` `41aa710ed7c9ce908cffa03597be5d1df19d7b56`
- 分支：`loopspec-test`
- 已用轮次：4/10（本次按用户指令停机存档不计新候选轮次）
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
- 机器为首选 A10，ruoxi07 经专属 X5 ControlMaster 跳转，接管时复用保活通道。运行时 S=/homes/ruoxi07/repo/sglang-20261223-dory-s2v2，任务根 R=/homes/ruoxi07/experiments/loopspec/2026-12-23-dory-4b-dflash2-stage2-v2，历史只读根 O=/homes/ruoxi07/experiments/loopspec/2026-12-19-dory-4b-dflash2，SpecForge=/homes/ruoxi07/repo/SpecForge-dory-test，Python=/homes/ruoxi07/experiments/loopspec/2026-12-04-ouro-dflash2-b8-full/venv/bin/python。
- 1/10 提交及 A10 运行时均为 97d8b5daa8043218b29951de23b255d33997280a。接管复查时远端分支已前进至 c2b57719d658ebfd7bf62cae1ba2a48cfd146552，含其他实验的 Dory 改动。脚本检出 D=/homes/ruoxi07/repo/sglang-20261223-dory-s2v2-driver（git clone --single-branch -b loopspec-test，rc=0）与固定运行时 S 分离。
- 接管前 `sha256sum` 核验 rc=0，见 $R/evidence/takeover.sha256。三份模型均符合上表，$O/seed-checkpoints/epoch1/model.pt 为 7d87ac9b03a8fb25581ee39fff5ac4554776031636d6e772e3fcc72a75122972。新导出路径不存在。
- `phase0_diag.py verify-audit --gpu 0` rc=0，$R/results/phase0/verify-audit.json。HumanEval#14 pos 7 同前缀，AR graph/eager 均为 12270，logp [-0.757026,-0.822545]，DFLASH v1 graph/eager 均为 2000，[-0.793509,-0.775406]，单次完整 prefill 选 2000，[-0.792946,-0.774843]，分差一致，绝对 logp 略有差异。逐词与完整 prefill 的 pre、core 0…3、post RMSE 分别为 5.94e-5、3.38e-5、3.22e-5、3.96e-5、4.19e-5、4.78e-4，post cosine 0.999708，logits RMSE 0.05317。符合 BF16 路径差异放大的解释。HumanEval#1 四路 32 tokens 一致。独立 q8 子项捕获到 spec_info 缺失的 AttributeError 却返回 rc=0，需补测。未据个例推断全局 parity 或修改内核。

### 2/10 · 修改前计划（2026-12-23 03:54 UTC）

1. 补齐真实 q8 对照，获得严格闭合的低噪训练、验证数据，保留原始诊断。
2. 使用原生 DFlashVerifyInput 补跑相同输入并让失败上抛。等待两个用户会话自然退出、rc=0、释放显卡，按 200 条探针规则选温度。若 4096 两档都不达条件，保持同组输入、相同温度候选，补测 8192 上下文剩余长度，仍不达标则暂停全量并报告。生成尽量利用剩余上下文以减少截断，按固定域配额选取，不放宽严格过滤。
3. 仅本目录 env.sh、phase0_diag.py、recipe.py、rollout.py、检查用例及记录。读取固定 S 中的旧 service、devices、cache、prepare_prompts、formal 等。旧目录和模型不写入。
4. 通过 q8 状态与目标 token 比较，八卡分片后得到 math/code/reasoning/chat 30000/20000/25000/25000，val 每域 256。全部 stop、EOS、13 合规，零截断、尾部死循环、MASK、七集命中、验证用户及关联组交叉。
5. 风险包括旧脚本默认目录、跨提交漂移、各域可用率及 NFS。锁定运行时与 SpecForge，核对受保护摘要。仅使用旧冻结池，若单域不足则停止，保留可复核的逐条轨迹。按已观察到的耗时不预设扩为 150k。
6. 本机 bash -n、Python 编译、过滤边界测试、git diff --check。A10 执行 tmux 下的 q8、必要的补充探针、rollout 和缓存复检，保存 stdout、退出码、GPU UUID、采样配置和数据摘要。先验空闲与端口，使用原租约及外部进程守卫，训练另行过门禁。

- 本地使用 /tmp/ls-01a28e82-d2-cpu/bin/python，固定旧模块路径。bash -n env.sh、Python compile 全部本目录脚本、ruff check --select F,E9（新增三个模块）、pytest -p no:cacheprovider -q --noconftest test_rollout.py（2 passed）、git diff --check 均 rc=0。

- 2/10 本地、origin、A10 脚本同步为 5ca177e57b75ce3ab8da83cc9d4fe0706ef39e2a，git push origin HEAD:refs/heads/loopspec-test、git pull --ff-only origin loopspec-test 均成功。固定 S 和 SpecForge 未动。下文命令默认在 D 的本实验目录 source ./env.sh 后以 $D2_PYTHON -u 运行，长任务 tmux dory-s2v2-01a28e82-<名称>，日志 $R/logs/<名称>.{log,rc}。
- A10 GPU 0（GPU-28724466-676c-013c-747a-ae88ed3f11ec）空闲复查后执行 recipe.py 0 q8-r2，rc=0、contested=null、用时 52.63 s，已释放。$R/results/phase0/q8-r2/result.json 中 HumanEval#14/#1 两项 ok，argmax 2000/9960，均与单次 prefill 及 DFLASH 服务一致。#14 q8 两候选 logits 19.632975/19.651077 与 prefill 相同，完整 logits RMSE 0.044935，post RMSE 0.000436，cosine 0.999758。#1 完整 logits RMSE 0.038757。已补足原 q8 诊断，不声称全部 logits 逐位一致。生成候选仍在等待原两路探针，下一轮仅先本地准备训练。

### 3/10 · 修改前计划（2026-12-23 03:59 UTC）

1. 以只读 Stage 1 权重初始化 v2 独立训练，落实实际 objective、三套验证与 8 卡精确恢复。
2. 复用冻结 S 中的采集、设备准入、FSDP、断点比较与 W&B。训练在新目录适配 GBS、监督、种子、验证集与门禁。先本地检查，再以 8192 长度合成数据在八卡连续和恢复运行，真数据上复验热启动后正式训练。
3. 仅新增本目录 anneal_v2.py、train_v2.py、launch_v2.py 及记录。固定 SpecForge 74ba2686 和 S，不在旧目录写缓存。2/10 的生成和建缓存脚本保持原候选。
4. anchors=1024，gamma=4，8×2×8=128，100000 行每轮 782 步，尾批 32，三轮 2346 步恰好 300000 行。0.05 预热，cosine 2e-4→0。第 0 与末步三套全验证，v2 每 250 步抽查和轮末全验。W&B dory-1.0-4b-dflash2 / dory-4b-stage2-v2-20261223-cosine-e3。
5. 风险为显存、动态编译 PGO、旧权重载入和 W&B 断点续传。整卡超 70 GiB 或 OOM 走预设 128 分块重新烟测；任何恢复不等、数据或凭据异常均拦截正式训练。
6. 本地编译、CPU 逐样本覆盖及 git diff --check。A10 tmux 中先用 chunk=256，8 卡同种子 2→8 与连续 8 步，逐项比较批次、特征、优化器、RNG、权重、指标。重查冻结分组、三份缓存和四项受保护 SHA。独立 weights-only 热启一步，正式运行要求输出、断点 SHA、验证点和服务端 W&B 都可核查。

- 补记 2/10 的只读输入核查。A10 identity-r2（sources、protected）、cpu-pre-r2（屏蔽 GPU，W&B viewer 及 torch.load weights_only=True）均 rc=0。实际导入 $S/python/sglang/__init__.py 和 /homes/ruoxi07/repo/SpecForge-dory-test/specforge/__init__.py。W&B 在线凭据可用，种子读取 81 项，参数张量 SHA-256 bfdda3ab240114b807ebccadf3621b8ea083d79f18102aa46898147023efcb91。既有导出、种子文件清单逐件通过。
- 3/10 本地 zsh 首次将 ruff 文件列表当单一路径，rc=2，改用逐个路径后 rc=0。首次 train_v2.py --help 的本地模拟环境未传 ROOT，rc=1，补齐 env.sh 已有的 ROOT/PAPER/REPO 后 rc=0。ruff check --select F,E9、Python 编译、anneal_v2.py --cpu-contract、git diff --check 均 rc=0；三个 epoch 各覆盖 100000 行一次。
- 本机 CPU 上用固定 SpecForge CosineAnnealingWarmupLR 跑 2346 步。初次把瞬时最大值按 2e-4 的 1e-9 相对误差断言，rc=1。复核原生调度器的切换点后，用逐步解析值验证 rc=0，最大绝对误差 4.34e-19。预热 117 步，记录步 116、117、118 分别为 0.0002、0.0002000000993229835、0.0002，末步为 0。切换步的极小增量来自原生嵌套调度器 get_lr，配置保持 lr=2e-4，未更改 SpecForge 或训练逻辑。

- 3/10 本地、origin 及 A10 D 检出均为 819f40a52114cbb7de7e9f79f240dace28f1b3a4，git push、git pull --ff-only 和远端 anneal_v2.py --cpu-contract 均 rc=0。S 不动。未启动 GPU 训练。旧 v1 验证 1024 行，legacy 1218 行。

### 4/10 · 修改前计划（2026-12-23 04:04 UTC）

1. 完成独立发布和同物理卡四路配对评测，保留所有原始证据。当前仅准备脚本，数据、烟测、训练门禁顺序不变。
2. 检查退出码和样本覆盖、断点全文件摘要及 W&B 服务端训练与三套验证，复用 export 和 reload_model，先验独立候选再独占创建新目录并重载。AR→Epoch 1→v1→v2 顺序，每批核对输入、采样参数、时间和重排计数。
3. 仅新目录的 publish_v2.py、paired_v2.py、serve_v2.py、CPU 测试和实验记录。沿用 Dory 原生 cli 及计时口径，统一更密的 decode 日志以检查满宽。无运行时或 SpecForge 修改。
4. 六文件，31/1025/2049 各两种解码均可用，保护摘要一致。每路 suite48、smoke7 加共用第二轮历史、B1/2/4/8/16 各八批，greedy、T1 p.95、T1 p.7 均跑。零回退，逐批验证满宽，严格 greedy 比 token 和完整停止条件。
5. 风险为 W&B 延迟、NFS 文件竞争、短任务漏记 Graph 和小样本不确定性。新目录独占创建，任一门禁异常即停。统计单位为对应批次，保留失败与差异。
6. CPU 复核配对重采样及拒绝不完整输入，编译和 diff 检查。训练结束后在 A10 tmux 上发布并顺序评测，计算 10000 次成对 bootstrap 的 v2/v1、v2/AR decode 与端到端比值及 v2/v1 接受指标区间，归档 RESULTS.md、paired-metrics.csv 与记录。

- 本机 ruff check --select F,E9、Python 编译、pytest -q --noconftest -p no:cacheprovider test_rollout.py test_release.py（4 passed）、git diff --check 均 rc=0。覆盖过滤及选择边界、尾批、错位和缺批拒绝、解码和端到端速率与接受指标配对、停止原因不同的严格 parity。同期 loopspec-test 上的 189c26a40392af4f2b50c8a8f82c59862b03e6a4 未改变本目录，运行时继续固定 S。
- 回填 1/10 诊断 A。用户会话 dory-s2v2-21d5-et 自然退出，phase0_diag.py eval-topp --gpu 2 rc=0，GPU-7d4b6573-1ea1-7389-a083-e9eb003347cd 归零。$R/results/phase0/eval-topp.json 中 suite48 每档 48 对，零回退。T=1 p=.7 时 AR/v1 为 33.6277/52.3453 tok/s，接受长度 3.56875、接受率 36.8440%，decode 比 1.55661 [1.47877,1.64270]。T=.6 p=.95 时 33.6519/56.2822 tok/s，3.83171、40.6600%，比 1.67248 [1.58130,1.77327]。区间为配对重采样 10000 次，seed=20261223，仅作诊断。

- 4/10 补录中的文末空行触发首次 git diff --cached --check rc=2，移除空行后 rc=0。提交 b405a52681a754576bb2cc0376c0d4d22e22bd0c 与 origin、A10 D 一致，push 和 pull --ff-only 均 rc=0。所有候选运行时仍为 97d8b5daa8。

### 1/10 诊断回收与 2/10 执行（2026-12-23 04:17 UTC）

- dory-s2v2-21d5-gp 自然结束。phase0_diag.py gen-probe --gpu 1 rc=0，$R/results/phase0/gen-probe.json，GPU-148b5edb-ba34-b6a7-fbdd-17480baea43f。两原会话和独立补测均已退出，八卡 0 MiB / 0%。
- 冻结训练池四域各 50 条。T=0 的均长 2982.58，截断 45.0%，含 13 占 58%，EOS 55%，尾部重复 0.5%，评测命中 0.5%，严格通过 54.5%，383.61 tok/s。T=.6 p=.9 的均长 2981.515，截断 40.5%，含 13 占 62.5%，EOS 59.5%，尾部重复及命中均为零，严格通过 59.5%，373.68 tok/s。四域严格通过率分别为 88/34/50/46% 和 92/38/60/48%。
- 按规则锁定 T=.6 p=.9，top_k=-1。4,096 输出上限时 code 和 chat 通过率不足冻结池一半，正式生成保留 8192 上下文，按 8191 减 prompt 长度设置输出上限，留一格并严格拒绝所有 length。仅按短探针 100k 尝试就需 27.70 小时，拒绝重采和验证还需额外时间，因此采用 100k+1024，三轮。未启动额外温度探针。

### 2026-12-24 按用户指令暂停与进度存档

- 停机时间与原因：`2026-12-24 06:07:05 UTC`（`14:07:05 +08`），按用户明确指令停止 Dory v2 训练并释放 A10 全部 8 张 A100 供其他任务使用（原话：“算了，停止dory v2的训练。先记录进度，我要用这些卡做别的事。”）。已取消半小时巡检定时任务，并向 Codex 线程 `01a28e82-7e24-7d01-90ae-0e499bbb9d46` 投递停机指令（消息 ID `01a2a6a8-ffd4-7a93-bd4f-745be2515a6e`）。
- 停机方式与 GPU 释放核验：在 A10 写入 `$R/STOPPED_BY_USER.txt` 并向 `tmux dory-s2v2-01a28e82-rollout-r2` 发送 `C-c` 后终止残余 rollout 进程树、`kill-session`，在 `$R/logs/rollout-r2.log` 追加 `[USER-STOPPED 2026-12-24 06:07:05 UTC]` 标记。核验结果：A10 8 张 A100 全部空闲（GPU 0/1/2/6/7 `0 MiB`、GPU 3/4/5 `4 MiB`，利用率均 `0%`，`nvidia-smi --query-compute-apps` 为空，无残余 `rollout.py` 或 `sglang-20261223-dory-s2v2` 进程）；其他 5 个 tmux 会话未受影响。
- 静默轨迹统计（`$R/evidence/paused-20261224.json`，快照时间 `2026-12-24 06:08:13 UTC`，共 8 个分片 `responses.jsonl`，总计 `1,525,069,411` 字节 / `du -sh` `1.6G`，`duplicate_keys=0`，`incomplete_trailing_lines=[]`）：

| 划分 / 域 | 目标配额 | 尝试数 | 严格通过数 | 剩余缺口 | 通过率 | 闭合 `</think>` 率 | 均长（全部 / 通过） | 拒绝原因 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `train/math` | 30,000 | 32,124 | 30,000 | 0 | 93.39% | 93.96% | 2,650.78 / 2,275.23 | `truncated=2064, eval_match=59, unclosed=1` |
| `train/code` | 20,000 | 31,666 | 20,000 | 0 | 63.16% | 72.55% | 5,528.90 / 4,188.78 | `truncated=11368, eval_match=297, unclosed=1` |
| `train/reasoning` | 25,000 | 3,007 | 2,536 | 22,464 | 84.34% | 86.80% | 4,466.91 / 3,860.16 | `truncated=458, eval_match=13` |
| `train/chat` | 25,000 | 0 | 0 | 25,000 | — | — | — | 未开始 |
| `val/math` | 256 | 0 | 0 | 256 | — | — | — | 未开始 |
| `val/code` | 256 | 0 | 0 | 256 | — | — | — | 未开始 |
| `val/reasoning` | 256 | 0 | 0 | 256 | — | — | — | 未开始 |
| `val/chat` | 256 | 0 | 0 | 256 | — | — | — | 未开始 |
| **合计（train）** | **100,000** | **66,797** | **52,536** | **47,464** | — | — | — | **8 分片均无 `complete.json`** |

- 分片进度（`train/reasoning` 已通过数，各分片 `math=3,750`、`code=2,500` 均已完成）：shard 0–7 分别为 `398 / 150 / 261 / 333 / 409 / 399 / 264 / 322`（总计 `2,536`）。
- 下游阶段与受保护资产确认：未构建数据集缓存（`$R/datasets/` 仅含 `hf-cache/`），未启动 8192 显存/恢复烟测与正式训练（`$R/checkpoints/` 为空），未创建导出目录 `/homes/ruoxi07/models/NVIDIA-Nemotron-Labs-Dory1.0-4B-DFlash2-onpolicy-20261223`，未开展四路评测。四个受保护权重文件（原始目标模型、Stage 1、Stage 2 v1 `onpolicy100k`、Stage 1 `model.pt` 种子）尺寸与修改时间均保持不变。
- 磁盘快照：`$R` 占用 `1.6G`，`$R/trajectories` 占用 `1.6G`；共享 `/homes` 剩余 `599G`（`100%`）。
- 断点续跑方式：后续若需恢复，先移除 `$R/STOPPED_BY_USER.txt` 并在确认 A10 八卡空闲后，在驱动目录 `D` 执行 `source ./env.sh` 并重新运行 `CUDA_VISIBLE_DEVICES= $D2_PYTHON -u rollout.py generate --q8 q8-r2`；脚本会直接读取 `$R/trajectories/{0..7}/run-*/responses.jsonl` 中已落盘的 `prompt_id` 跳过已完成样本并续采剩余配额（`train/reasoning` 剩余 `22,464`、`train/chat` `25,000` 及 `val` `1,024`）。
