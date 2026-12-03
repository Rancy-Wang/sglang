# LoopSpec / LCS / LCSH 优化与三模型六方法 2K 对比任务记录

- 分支：`loopspec-test`（基线提交 `ee046d7e31`）
- 实验机器：`A10` (`a10.mit.edu`, `ruoxi07`, 8× NVIDIA A100-SXM4-80GB)
- 远端代码库：`/homes/ruoxi07/repo/sglang-lcsv2-bf16`
- 预算上限：10 轮（当前：`4/10` 开始；下文原Round1历史状态保留）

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

### 用户追加：后续六方法 LoopCache 官方公平口径
- 在SGLang根因定位后，完成三模型、L2048、B1/2/4/8/16、同A10GPU0且启用CUDA Graph的六方法对比；继承同一任务预算，不重计。
- 只读官方 `/homes/ruoxi07/repo/LoopCache-official`：B1必须 `loopcache.runtime.generate` 融合单批入口，核实 fuse_ouro/fuse_native、SharedCodaFinalOriginal、prepare_fused_scheduler、ShallowLayerPool；B>=2用 `loopcache.batching.generate_batch`，warmup独立。
- 两档独立：`method="auto"`（2K按官方配置应为M1）与显式Cyclic（Ouro3，Raven/Huginn2）；总表并列或明确最快档，不把M1贴成LoopSpec。以上规则待现场源码核实，用户提供的44.4/65.4不是本次实测。
- 不沿用历史bench_ouro/bench_r32中的LoopCache测法；不累计飞行中replaced进入接受率分母。正式计时pass无统计hook；gamma=`decoded_tokens_excluding_prefill/(B*n_cycles)`，周期只在单独统计pass记录；最终参与验证的draft槽位无法直接核实时接受率写 `N/A (official unexposed)`。
- 同卡同2K fixture、greedy、max_new_tokens128、eos_ids=()；B1与paired AR做token parity；OOM完整记录不筛掉。不得为最快值改变模型深度或停止条件。

### Round3 采集进度（尚未结束）
- 提交 `d06a1dec1a3782665d5f1cc05ff9ec2bd5e8fa16`；AST/diff、push/pull exit0，A10 tracked clean；运行时仍34878c3e9。
- 兼容层pip安装目录 `profile_r3/hf457`（transformers4.57.1,tokenizers0.22.2,hub0.36.0）exit0，但原环境kernels新版本与旧hub dataclass冲突，三个Standalone入口均exit1、无可用数字。另建 `profile_r3/hf457-kernels` 安装kernels0.11.0/hub0.36.2，exit0，CPU activation import通过；第二次兼容层的Ouro已完成九格结果，见诊断文档。依赖修复未改脚本候选，不隐藏任何源码迭代。
- `profile_attention.py`首次在import后检查到自身4MiB CUDA context，exit1；未产出微基准数据。下一候选需把资源检查前置到CUDA相关导入之前；尚未修改。
- 历史0ab AR与显式native LCS exit0。后续首次尝试因probe没有SO_REUSEADDR遇到TIME_WAIT，exit1；`ss`证实无监听服务。已按一方法一个新端口31500–31506重试，不改候选源码、不覆盖失败目录。
- A10队列：compat2父PID1903485暂以SIGSTOP停在等待Ouro子PID1908216完成（保留exit status；子进程正常完成后为Z）。历史重试PID1911564等待该子进程结束，在GPU空闲检查后运行；结束自动SIGCONT1903485继续Raven/Huginn与独立profile。此为本任务队列顺序控制，不是用户任务暂停。
- 后续服务profile队列PID1916445等待compat2完成后运行，端口31601起逐方法递增，Ouro AR/LCS/DFlash/DSpark B1/16，Raven AR/LCS/DSpark B1/16，Huginn AR/LCS/DSpark B1/4。均profile-only，不将其吞吐当正式性能。
- 官方LoopCache现场只读SHA `e8bb649c260dce7ece85958ce1288b131596c74e`；已有未跟踪pycache/build/egg-info全部保留。源码确认auto在length<8192为M1，runtime单批入口确有fuse_ouro/fuse_native/coda融合。尚未运行LoopCache新矩阵。
- 01:42UTC历史重试七个单方法进程全部exit0；默认invariant结果仅诊断。f2/66/348的B16 LCS whole均值642.008/644.729/669.581，未观察到该区间回退。GPU0清理后队列自动恢复compat2的Raven/Huginn采集。详细表见诊断文档。
- 01:32UTC起主机其他GPU出现外部进程（GPU1、后续GPU4–7），未触碰；本任务继续固定GPU0，不把主机其他卡的显存归零当作本任务清理目标。所有使用过的实验卡只有GPU0。
- 官方LoopCache单批返回graph_replays；batching内部cycles不原生返回。M1一次replay是一个tick，Cyclic一次replay包含完整depth循环。后续gamma表必须明确周期单位，统计独立pass不得改计时pass；接受率无法核实时标N/A。
- Torch2.8 Ouro B1/16 AR/LCS/Hybrid独立profile也已排队，父PID1989075；等待服务profile全部结束，再使用原conda解释器并移除CUDA_HOME/LD_LIBRARY_PATH/PYTHONPATH运行同一profile_standalone候选，输出 `profile_r3/standalone-t28-ouro-profile`。用于整体版本变化的kernel分解，不混入正式吞吐。
- 02:00UTC compat2六个进程（三模型normal/profile）全部exit0，GPU0归零后服务profile队列已启动；三模型两环境的指定Standalone格点补齐，原始strict/部分长度限制保留。新的Ouro/Raven/Huginn CUPTI文件保存在各profile目录，原始trace不进Git。
- 只读分析使用仓库 `llm-torch-profiler-analysis` 技能；按CPU decode scopes及CUDA launch correlation过滤，独立JSON保存CUDA event、kernel累计、活动时间并集、重叠及host/driver剩余间隙。首批OuroB16闭合表见诊断文档。R32的通用Torch pointwise仍需细分，不把Other强行标成Norm。
- 发现CUPTI扰动：OuroB16 LCS profile范围66.256ms vs无profiler约59.6ms；下一候选需event-only校准与独立profiling消融，不能把扰动当生产开销。
- 核对实际词表：Ouro/DFlash49152、Raven128256、Huginn65536。Markov后续微基准按实际权重尺寸；151936不适用于本任务checkpoint。
- 后续六方法参考核查：官方Floodgates `/homes/ruoxi07/repo/floodgates-official` SHA `351b77a66f18b7e0bd1eee1c651e49345e34fe04`，tracked/untracked均干净；三模型官方runs/args.json与drafter文件已存在，尚未评测。官方serving脚本默认DET=1，正式性能须显式DET=0遵守本任务红线，不能沿用旧自训LoRA脚本冒充官方路径。
- Ouro LCS CUPTI运行的B16满批区间出现33次全phase0/coalesce=True，不能当作旧无profiler错相路径的实测。CUPTI在prefill前开启会改变admission节奏；该数据标记为aligned诊断。后续需在所有首token到达后开启profile，另用event-only确认初始phase分布，再比较完整周期。

### Round 4/10 计划（Round3采集结束后开始）
1. **目的**：修复Round3测量工具已证实的问题，并消除CUPTI对启动phase的干扰，补齐可用于运行时优化决策的算子与调度消融。
2. **步骤**：attention预检移至CUDA相关import之前；端口probe增加SO_REUSEADDR。Standalone增加独立event-only pass；服务在所有请求首token到达后开启profile，并提供无torch.profiler的CUDA Event pass。显式batch envelope与大prefill预算构造对齐队列；诊断hook强制不合并cycle只用于比较四次scheduler往返，所有phase以metadata核实。对LCS `split_recurrent_batch` 加测量span，验证每cycle逐请求metadata拆分/重复sampling-info构造与结果处理的host/GPU开销；当前profile中B16每cycle有16个子result加外层result。加入真实维度GEMM/Markov微基准及可复用waterfall分析，按kernel correlation和时间并集闭合；正式性能与诊断分开。
3. **范围**：本任务 `profile_attention.py`、`profile_standalone.py`、`profile_service.py`、`profile_hooks/sitecustomize.py`、新增 `profile_components.py`、`analyze_waterfall.py` 及记录文档。仍不修改python/sglang运行时或参考源码。官方六方法新入口在后续根因定位完成的候选中实现。
4. **成功标准**：attention sweep可实际产生CUDA时间、编译资源及相同数学输入误差；事件校准能解释CUPTI扰动；服务phase状态在profile前后可追溯，对齐/错相/强制逐tick不混标；GEMM行数4B/5B/8B/9B与Markov重复embedding、加法+argmax均有实测；CPU/GPU重叠不重复计时，原始trace保持。
5. **风险**：大prefill预算可能OOM，需显式记录并以相同内存预算做成对消融；延后profile仍有启动扰动，排除首个诊断周期并完整披露；微基准缓存热度不同，GEMM采用权重环/明确冷热口径，Markov按实际词表；forced-no-coalesce只作为测量变量，不能写成生产优化或削弱CDB。
6. **验证**：Round3收尾后再进入本轮；本地AST/diff→commit/push/pull→GPU0空闲预检。先算子正确性与资源，再两环境GEMM/Ouro event-only；SGLang对齐/错相、合并/逐tick、stream_interval=1与较大间隔成对测量。复用同一GPU UUID、2K fixture、native BF16与128停止；任何失败保留目录/退出码，修改后不得仍冒称同一候选。


### Round 3/10 验证结果（结束）
- d06a1dec1：历史重试7进程、当前环境Standalone三模型normal/profile共6进程、三模型服务profile共10进程、旧Torch Ouro B1/16 profile全部exit0。失败的首次兼容环境/端口/attention预检结果按前述保留；attention数据仍缺，Round3不是全项通过。
- 旧Torch最后profile目录 `profile_r3/standalone-t28-ouro-profile`，执行参数已保存在provenance；结束 `gpu-after-t28-profile.txt` 确认GPU0 UUID相同、0MiB。X5/A10持久连接保留。CPU只读trace分析不占GPU，结果写独立JSON。
- CUPTI首轮采集覆盖用户指定三模型两batch和AR/LCS/LCSH；prefill前开启导致满批相位对齐，必须标明诊断选择，不冒充错相性能。所有性能结论仍来自独立normal pass。
- 无srt运行时改动；历史采样点未发现B16回退，不声称稀疏采样证明每个未测提交均无回退。源码沿革：8d358db52引入prefill_steps配额，9aefc6d82引入跨dispatch phase状态；其组合提供错相机制，但不是已实测的速度回退commit。

### Round 4/10（开始）
- 基线d06a1dec1，执行上列六项计划；仅测量工具候选，运行时优化未开始。先记录计划再编辑，所有新增行为参数均诊断显式开启。
- 附加静态发现：纯LCS phase2走refine(law)，完整head行被使用；Hybrid greedy phase2已有只取draft行优化。不能为了减行改变纯LCS refinement算法并冒称等价性能优化。
- Round4编辑阶段补充：旧/新环境AR trace已证实attention prefix 51.507→33.829ms而GEMM约15.497→15.689ms。纳入同一尚未验证候选：`profile_attention.py --standalone-ar-only`在两环境编译同份原Q1 kernel、保存cubin资源；不归因于cuBLAS。`--events`默认不注入GraphTiming捕获节点，另设`--graph-events`明确区分额外instrumentation。CPU分析可显式排除每regime首个诊断dispatch并记录数量。
- Round4本地AST、时间区间并集、独立请求/批envelope增量SSE与first-token callback检查exit0；git diff --check exit0。完整候选已审查，后续远端GPU验证结果另记。
