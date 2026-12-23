# 2026-12-23 Dory 1.0-4B DFlash2 Stage 2 v2（方案 A：低噪退火版）

## 身份与预算

- 任务 ID / 用户请求：`2026-12-23-dory-4b-dflash2-stage2-v2` — 执行方案 A（先做两项快速排查，再以低噪完整闭合 `<think>` 轨迹和更密监督重跑 Stage 2），严格保留已有 Stage 1 与 Stage 2（`2026-12-22`）模型并用日期区分。
- 状态：进行中（Phase 0 回收与 Phase 1 本地准备）
- 代码基线 SHA：`362c68c49e6edd251ce5be0902704a8b03e5ba49`（`sglang` `loopspec-test`）；`SpecForge` `test` `74ba268618455eeee36bdbfee3d99aea989c2bef`；参考 `LoopSpec` `41aa710ed7c9ce908cffa03597be5d1df19d7b56`
- 分支：`loopspec-test`
- 已用轮次：2/10（1/10 的另外两项探针仍在运行）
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
