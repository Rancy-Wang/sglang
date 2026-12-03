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


## 2026-12-03 深度 Profile / 历史回溯接管

- 当前聊天：`01a23956-0886-7300-958a-c651c3f65fab`。
- 接管核查：本地 `loopspec-test` / `da9e85d481c309bf8d616350546bce718e7b1960`；运行时最后修改为 `34878c3e942316b121c501d50ed2bad164be1464`。无 tracked diff，其他实验未跟踪文件保留。
- 官方参考库：`41aa710ed7c9ce908cffa03597be5d1df19d7b56`，只读。
- 预算继承：已使用 Round 1/10；阶段 1–2 只读复现尚未进入 Round 2。后续脚本/测试/行为候选也计入同一预算，修改前另写候选计划。
- 用户给出的 Round 1 数值及异常视作待核对历史证据；尚未由本聊天重新实测。原记录的“进行中”不能作为 Gate A/B 通过证据。
- X5 会话：`31207`，hostname `x5`，user `ruoxi`，shell PID `4187180`，ControlPath `/Users/x.puppet/.ssh/cm-loopspec-01a23956-X5`，首次身份及 master check 成功。
- A10 指定访问：`ruoxi07@a10.mit.edu`，经上述 X5 master。首次 session `72061` 在认证提示前返回 `Connection closed by 198.18.0.32 port 22` / exit 255；未建立目标会话，未启动 GPU 任务。按技能至少间隔 30 秒后仅追加一次重试。

### 四阶段六项计划（运行时修改之前）

1. **目的**：建立 A10 同 GPU / 同 fixture ground truth，区分硬件、Torch/CUDA、历史实现、调度错相、算子及计时口径；基于证据优化并保留原生 CDB。
2. **步骤**：先核实 Standalone 脚本与环境，复现 AR/LCS_v2/Hybrid；独立 detached worktree 测 `0ab88db24`、`50c6e2146`/`f2e9bb468`、`66c280111`、`34878c3e9`，若确有回退再缩小相邻历史区间；完成事件/CUPTI/算子与 accounting 拆解后进入 Round 2，逐轮验证，最后 Gate A/B。
3. **范围**：阶段 1–2 先仅写本目录 `record.md`、`PROFILE_DIAGNOSIS.md` 与证据索引；历史源码只读。阶段 3 预定 `python/sglang/srt/speculative/lcs_worker.py` 的 trace metadata、`python/sglang/srt/utils/recurrent_trace.py` 相关接口、`python/sglang/srt/managers/scheduler_components/recurrent.py`、本目录 `bench_sglang_4methods.py`；其余 attention/graph/Markov 文件须有实测支持后逐轮列明。
4. **成功标准**：Gate A 三模型 LCS/LCSH 相应 mixed-depth / 1-ULP / branch-stop 原门禁通过；Gate B 同 A10 GPU 配对 Ouro B=1/4/8/16、Raven B=1/4/8/16、Huginn B=1/2/4/8，Ouro B16 LCSH>LCS；完整披露历史最优与 Standalone 差距，未测格点不得标通过。waterfall 各分项与残差闭合到周期，区分 stream interval、exclusive kernel time、host wall time，禁止相加重叠嵌套跨度。
5. **风险**：旧脚本与 fixture/stop policy 不匹配、不同 graph bucket/GEMM 路径、profiler 扰动、启动预热和掉批长尾、同波次识别伤害真实晚到 CDB、GPU 被他人使用。禁止终止其他进程或更换硬件拼接结果。
6. **验证**：先记录 GPU UUID/显存/进程/端口/内存/swap、Python/Torch/CUDA/sglang 路径、各源码 SHA、模型配置、模板及完整输入 IDs/hash。Standalone 原 2.8（若存在）与 2.14 环境分表；正式性能全禁 invariant，旧 invariant 只作标明的诊断消融。稳态满批、live-B、whole decode、sum(committed)>=B*128 四口径分别保存。每轮本地检查→仅本任务文件 commit/push loopspec-test→A10 pull 同 SHA→正确性→性能；记录退出码与原始日志，最终验证本任务 GPU 0 MiB。


### 接管环境与只读核查结果
- A10 正确持久 session `99168` / shell PID `1847193`，SSH_CONNECTION 来源 `18.25.6.221`（X5），ControlPath `/Users/x.puppet/.ssh/cm-loopspec-01a23956-A10`。先前两个失败是本地 `ProxyJump=none` 的参数优先级错误，实际没有复用跳板；已移除此选项，经 `ssh -G` 核实 ProxyCommand 后连接成功。全局配置未改。
- A10 源码干净 / HEAD `da9e85d48`。8 张卡均 0 MiB；固定 GPU0 UUID `GPU-28724466-676c-013c-747a-ae88ed3f11ec`。主机可用内存约 1.9 TiB，swap 7.1/8 GiB（保留此现状），/homes 可用 4.3 TiB。
- 两环境实查：`/homes/ruoxi07/anaconda3/envs/sglang/bin/python3` = Torch2.8.0+cu128/CUDA12.8；任务指定 venv = Torch2.14.1+cu130/CUDA13.0，sglang.__file__ 对应指定源码。
- 历史 detached worktree `$TASK_ROOT/bisect_wt` 已创建于 `0ab88db24`，exit0；无源码编辑。
- Dec1 已归档报告是 TP2、512-token、invariant GEMM、AR另一冻结SHA，不可当作本次TP1/native/128-token结论。
- 三份e38 fixture均4条唯一2048-token序列，显式复用历史prefix而不二次套模板；Ouro质量门禁须另用checkpoint chat template。sha256: Ouro `47df8be5bd52db10f68483980e22019a989fe32a9d260bc726e05ef790c0ec40`，Raven `0d0aa5c01f31e75a7eb9b3a452cbdc1a56cee82b2493a7434a9f7520931a2f23`，Huginn `7965fb761fb145599d382e98f928be435a9ce87409db632df389d38af3e1f18a`。
- gate_r1 result.json 实查：Ouro LCS B16 whole673.65/live722.27/gamma3.136，严格8/16 mismatch；DSpark B3b严格16/16通过；DFlash4/16 mismatch；b2b3b文件没有parity字段。不能将这些记录当作新的1-ULP门禁。
- 69.5ms是跨计时窗口gamma/live吞吐的反推值，不是直接CUDA event周期。须保留为待解释估算值。

### Round 2/10：只读实现的测量适配工具（开始）
1. 目的：原Standalone主入口会覆盖历史结果且不能选择fixture/批量/环境；提供独立可复现入口，阶段1–2保持运行时源码及参考脚本只读。
2. 步骤：本地新建测量入口，直接调用已核实的原AR/LCS/Hybrid函数；固定e38输入，独立结果路径；记录环境、源码hash、token IDs及退出状态，先AR再配对；可选CUDA event/torch.profiler诊断另跑，正常性能无profile。
3. 范围：本目录 `profile_standalone.py`、`PROFILE_DIAGNOSIS.md`、`record.md`。运行时优化仍未开始，后续候选从Round3继续，遵守同一10轮上限。
4. 成功标准：两Torch环境三模型指定batch完成或给出明确环境/正确性失败证据；可核对输入、原函数和输出；无参考文件改写，无历史结果覆盖，无性能invariant。
5. 风险：原脚本import会加载权重/编译扩展；旧Torch依赖与新环境ABI；R32原始stream初始化与SGLang position策略区别；原Standalone总提交数停止并非逐请求128。全部单独标明，不静默替换。
6. 验证：AST/diff检查→commit/push/pull同SHA→GPU0新鲜0MiB/进程/端口预检→Ouro AR/LCS/Hybrid，再Raven/Huginn；每模型每环境独立进程，错误保留退出码；profile与性能隔离。测量适配工具也计入本轮，修改后再验证按规则递增。

### Round 2/10 验证结果（结束）
- 提交 `20d728b459d1a23d0e888608d82fb853bcd50584`，本地 AST/diff 检查、push、A10 pull 均 exit0；运行时源码无改动。
- 命令形式：`CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 <python> -u research/loopspec/experiments/2026-12-03-lcs-opt-and-6method-2k/profile_standalone.py --model <model> --fixture /homes/ruoxi07/lcs-lcsh-20261202/e38/<model>-reference-fixture.json --output $TASK_ROOT/profile_r2/standalone-<env>-<model> --batches <batches>`。Ouro批1/8/16，Raven1/16，Huginn1/4。t28移除CUDA_HOME/LD_LIBRARY_PATH/PYTHONPATH，t214使用接管环境变量。输出provenance.json保存完整实参。
- t28三模型全部 exit0；数值与strict前缀差异见 PROFILE_DIAGNOSIS.md 及远端原始JSON。累计提交停止可能使部分行未达128，不把已输出前缀一致写作全长通过。
- t214 R32在Transformers5.19模型加载报错，未获得性能；Ouro原扩展Python3.11 ABI与当前3.12不符，未获得性能。属于环境兼容失败，不能写作算法失败/通过。
- 原扩展源码编译到任务独立目录：首次未发现PATH中的ninja exit1；加入现有venv/bin后exit0。参考源码与原so未改。
- 下一步：Round3修测量入口兼容及补齐历史/profile工具。轮次不重计，剩余Round3–10。

### Round 3/10：测量兼容、历史服务与算子诊断（开始）
1. **目的**：排除Transformers/扩展ABI阻塞，完成阶段1–2需要的可复现采集；保持正式运行时和参考仓库只读。
2. **步骤**：显式指定重新编译的扩展；在任务目录准备Transformers4.57.1/tokenizers0.22/hub0.36兼容覆盖层，Torch仍为指定2.14；新建服务采集入口复用现有请求解析，等待ready日志、记录每轮完整SSE、结束轮询0MiB；历史0ab的native消融仅通过显式诊断hook禁用其默认invariant安装，默认invariant结果仅标诊断；profile-only兼容hook修正metadata调用，不改变推理算子；加入无权重attention隔离基准，保存CUDAevents、Triton资源及输出误差。
3. **范围**：本目录 `profile_standalone.py`、`profile_service.py`、`profile_hooks/sitecustomize.py`、`profile_attention.py`、两份任务文档。任务目录兼容依赖与编译产物留A10，不进Git。无python/sglang运行时源码改动。
4. **成功标准**：同A10GPU0两Torch环境可运行参考函数；独立历史worktree准确选择native/legacy默认诊断；服务启动后再采样、原始token/时间完整、退出GPU0MiB；profile有实际GPU事件，算子相同输入与误差记录，未测字段明示。
5. **风险**：依赖覆盖层影响导入、hook未传播子进程、历史CLI差异、CUPTI开销、随机页布局和真实布局不同、缓存热度误差。兼容路径均显式记录；诊断耗时不混入正式性能；微基准不替代端到端验证。
6. **验证**：本地AST/diff→commit/push/pull→新环境导入/版本核查→同卡Ouro及R32参考→历史候选AR/LCS与Round1LCSH→独立CUPTI/事件与attention sweep。完整计划内多项测试为同一候选；任何后续源码修正重新计轮。先取得profile证据再进入运行时优化。
