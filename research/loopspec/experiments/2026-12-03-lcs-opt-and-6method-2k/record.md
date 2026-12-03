# LoopSpec / LCS / LCSH 优化与三模型六方法 2K 对比任务记录

- 分支：`loopspec-test`（基线提交 `ee046d7e31`）
- 实验机器：`A10` (`a10.mit.edu`, `ruoxi07`, 8× NVIDIA A100-SXM4-80GB)
- 远端代码库：`/homes/ruoxi07/repo/sglang-lcsv2-bf16`
- 预算上限：10 轮（当前：`7/10` 已结束；无Round8候选；下文各轮原始历史状态保留）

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
- Round4提交 `1e7dff5d309e59900896c733728e9677e6b5bae5`，push与A10 ff-only pull exit0，tracked clean、sglang.__file__对应指定worktree；CUDA不可见的measurement hook导入exit0。
- GPU资源变化：02:39UTC左右外部用户ruitaol的PID2124042占用固定GPU0（7.5GiB、持续GPU计算），其余卡也在运行外部任务。Round4 GPU实验尚未启动。仅对本任务排队父进程2129124/2130509发送SIGSTOP，防止90秒预检超时被误记为算子失败；watcher2134530每30秒检查GPU0，归0MiB后自动SIGCONT恢复。同卡约束保留，不终止他人进程。这是资源等待，不是用户要求暂停任务。
- Round4队列日志 `profile_r4/operators-queue.log` 与 `service-queue.log` 保存完整命令；前者计划两环境AR scan、三模型attention、两环境GEMM/当前Markov、两环境Ouro event-only；后者计划默认event-only、延后CUPTI、batch envelope、大prefill、无coalesce、SSE1/8、decoupled4及R32 event-only。等待GPU时CPU analyzer2129125继续处理Round3原始trace。
- 用户最新指示“寻找一切可用GPU”。02:52UTC经既有X5 master分别建立并保留A11 session76190、A12 session16276、A13 session4027，SSH_CONNECTION均来源18.25.6.221。A10八卡计算占用；A11八卡有既有任务（GPU4–7虽0%但约2445MiB，PID1348986，不终止）；X5两张5090占用；A13 GPU1–6仍有4–10MiB状态且已有其他任务。A12八张A10080GB全部0MiB、无compute-app，按优先级选择A12 GPU0 UUID GPU-5a664f81-ad65-8947-c6c2-cbb7b4b50d4e开展同卡配对补充诊断，原A10结果与验收单列，不跨卡算比值。
- A12现场确认驱动570.195.03、Torch2.14.1+cu130、模型/fixtures/旧conda/venv均存在；/homes实际挂载同一NFS，源码HEAD1e7dff5d3、loopspec-test、tracked clean、origin正确。A12输出限定 `profile_r4_a12/`，不覆盖A10 `profile_r4/`，不改变本任务轮次。
- A12算子父PID3856186，服务消融父PID3860294等待算子退出/显存归零后开始；完整命令分别保存在 `profile_r4_a12/operators-queue.log`、`service-queue.log`。复用A12 session16276，没有另开认证连接。A12额外ff-only pull exit0（共享NFS，Already up to date）。
- A12两环境AR扫描、三模型attention、当前环境GEMM/Markov、旧环境GEMM七进程均exit0；当前环境Ouro B1/16 event-only也exit0，旧环境随后运行。CSV汇总是只读分析产物，不是新行为候选。微基准Markov全部格点exact_tokens/exact_bias/tie检查通过；不替代模型Gate A。
- A10 CPU分析完成47个Round3 CUPTI格点，errors=[]，严格闭合；R32连续Norm kernel序列归属完成，AR/LCS所有pow匹配，Hybrid未匹配项保持Other。仓库新增 `WATERFALL_R3.csv`、`ATTENTION_R4_A12.csv`、`COMPONENTS_R4_A12.csv` 与文档表格；原始大型trace与cubin留远端。
- A12两环境Standalone event-only均exit0，算子队列完成后GPU0=0MiB。服务首次AR/LCS因新会话PATH缺少已有venv/bin，JIT找不到ninja，exit1；DFlash已派发到同类失败，保留execution/log，父队列3860294停止并终止以防重复派发，未终止他人或正常测量中的GPU任务。仅补PATH为已有venv/bin，无依赖安装、无源码修改；重试父PID3870641，端口31801起，独立输出 `profile_r4_a12_retry1/`。同一Round4候选，环境失败不写作算法失败。
- 核对A10旧等待队列也未带ninja PATH；为避免空闲后自动执行失效环境及后续共享worktree更新时错用候选，已取消本任务未启动的父PID2129124/2130509及watcher2134530，保留日志。A10 GPU0仍被外部计算占用，后续主动重新检查后再派发；不再声称旧自动续跑仍有效。A10 shell已补同一已有venv/bin，持久连接保留。
- A12 retry1 AR event-only B1/16 exit0。LCS与DFlash已完成B1，但B16 warmup在warmup-0完整性断言处exit1；日志仅15条新prefill请求，warmup-0未进入LCS周期。源码核查发现tokenizer_manager.create_abort_task按RID延迟2秒取消，测量工具跨batch复用warmup/rep0 RID；快路径B1结束后可能在旧取消任务执行前重用RID。保留失败，不弱化断言；后续对缺失B16/B4格点用同候选、单batch独立服务重试，未改变请求长度/fixture/算法。下一轮候选应修复唯一RID并保存异常stream细节。
- 单batch重试父PID3878263等待主服务队列完成，端口31901起；仅补缺失的大batch结果。retry1 deferred Ouro LCS、aligned event-only LCS、aligned SSE1 LCS均exit0。deferred满批32次全phase0，仍有日志锯齿；不得把锯齿本身作为永久错相证据。event-only同phase满批cdb_step61.776ms、dispatch间隔70.740ms、元数据split4.958ms/call，支持下一候选保留同phase原生batch。CUPTI split9.647ms显著受扰动，分开披露。
- A12 DSpark deferred、aligned events、SSE1/8与LCS SSE8也exit0。DSpark Event74.764ms、dispatch83.678ms、split4.872ms；满批21次全phase0。追加matched-window accounting，以相邻同RID position增量配对Event/host时间，避免全请求gamma混入局部窗口。数据与SSE观察窗口差异见PROFILE_DIAGNOSIS。
- 重试队列的附加preflight重定向目录未建立，早期shell输出该错误但继续运行；profile_service自身launch.json仍完整保存GPU/进程/free内存预检。03:32UTC创建该数据目录，后续附加快照恢复；未更改候选或掩盖退出码。03:30UTC复查A10八卡仍被外部计算占用。

- 主服务队列与单batch补跑结束：Ouro三种spec方法大batch、Raven LCS大batch补跑exit0；Huginn AR/LCS原event进程已覆盖B1/4且exit0。03:50UTC GPU0=0MiB。Raven/Huginn DSpark却在CLI解析阶段exit1：队列误将仅含checkpoint的目录传成HF draft-model，缺model_type；此前不是RID错误，也未得到这两种方法B1事件。核对Round3成功launch使用checkpoint-only，故新父PID3916836按原成功调用方式移除多余draft-model参数，独立跑RavenB1/16、HuginnB1/4。候选源码/模型权重未变，原失败完整保留。
- CPU全服务分析首轮exit0，等待上述四格后再生成final汇总。另对既有A10 AR/LCS trace按源代码中每个head前GEMM数量（Ouro AR769/LCS193，Raven833/133，Huginn561/85）逐graph核对总数并单独提取lm_head；分析父PID3915113，原trace不修改。
- 03:55UTC重新查询A10：GPU4/5/6/7全部0MiB且没有compute进程，GPU0–3仍由外部PID2219932–2219935计算。按用户“寻找一切可用GPU”采用A10 GPU6 UUID `GPU-cb6f61c7-9ca8-fe07-b00e-6f4b177a93e6`，重建该卡优化前后/Standalone配对，不与原GPU0或A12相除。主机available约2.086TB、swap使用8.50GB（记录现状，不改系统），32000–32050端口无监听。为后续候选同步期间保持基线不可变，创建只读用途detached worktree `profile_r4_driver_wt` 于1e7dff5d3；仅Git checkout，不远端编辑源码。

### Round 5/10 预定计划（等待Round4完整验证结束，尚未改源码）
1. **目的**：消除实测约5ms/cycle的同phase批次元数据拆分，修复trace签名、服务就绪/清理和同波初始prefill插队；保持真实晚到请求的原生混合phase执行。
2. **步骤**：LCS同phase batch保持原对象和SamplingBatchInfo，混phase仍沿用安全拆分；forward不再无条件逐请求拆分。首次decode前冻结已等待/分块/在途prefill cohort，只在其已有prefill可推进时延迟decode，后到请求不扩张cohort，容量不足时允许decode释放资源，空闲后重置。metadata接受并记录coalesce。bench及validate等待ready日志后再健康探测，结束轮询显存0MiB。profile入口跨B使用唯一RID，失败保存已收集stream；增加显式晚到半批诊断，等首批已输出decode token后才提交其余请求，在历史只读worktree和候选各采集真实mixed-phase满批，不伪造bank phase。Gate A开启profile时把mixed_depth证据纳入退出码。
3. **范围**：`python/sglang/srt/speculative/lcs_worker.py`、`python/sglang/srt/managers/scheduler_components/recurrent.py`；本目录`bench_sglang_4methods.py`、`profile_service.py`及新增CPU合约测试；`research/loopspec/experiments/2026-12-02-lcs-lcsh-engineering/validate_service.py`；诊断/记录文档。暂不改attention、Markov或数值计算，单独量化host候选收益；官方矩阵驱动放到后续候选。
4. **成功标准**：同phase batch身份及逐行ownership保留，mixed-phase仍正确发布完成行；初始cohort不会被无限晚到请求扩大或因容量不足死锁；三个已知工程故障不再出现。Gate A三模型LCS/LCSH保持原严格/1-ULP/branch-stop标准且mixed_depth_execution_verified=True。性能同卡同配置比较，满批split消耗应降到无SamplingBatchInfo重建的量级，正式吞吐不回退；不以日志锯齿消失代替性能证据。
5. **风险**：按batch发布可能暴露stride/seq_lens/过滤别名错误；pending工作对象身份若变化会重复执行；cohort等待可能影响TTFT及动态CDB。通过多请求不同停止长度、请求复用、混phase、分块和容量阻塞合约及服务门禁验证，失败如实保留并进入下一轮。
6. **验证**：本地AST/diff、CPU合约检查→本任务文件commit/push loopspec-test→共享远端ff-only pull核对SHA。CPU运行现有`2026-10-29-cdb-v2/test_recurrent.py`和新合约测试；CUDA不可见controller执行`validate_service.py --bf16-gate --profile-cdb --gpus 0 --recurrent-init-mode position`（Ouro不需要position覆盖），先Ouro，再Raven/Huginn。通过后用profile_service normal/event/CUPTI与Round4相同UUID、fixture、buckets、请求模式配对，OuroB1/16优先；再扩展Gate B及六方法完整矩阵。A10继续核查资源；A12补充结果始终单列，不跨卡相除。所有进程日志/退出码及最终0MiB存档。

### Round 4/10 验证结果（结束）
- 候选1e7dff5d3，运行时仍34878c3e9。A12九个算子/Standalone事件进程全部exit0；服务测量经前述保留失败与独立重试，最终补齐Ouro B1/16 AR/LCS/DFlash/DSpark、Raven B1/16 AR/LCS/DSpark、Huginn B1/4 AR/LCS/DSpark，以及Ouro调度/SSE/decoupled消融。
- checkpoint-only四进程全部exit0；`all-service-summary-final.exit=0`。03:57UTC `gpu-after-checkpoint-only.txt`证明A12 GPU0 UUID不变且0MiB；无本任务GPU进程。只读head分析30格errors=[]，已补入CSV，累计GEMM闭合校验通过。
- 本轮测量工具仍有跨B RID复用缺陷，不能称其全项正确；通过独立服务完成所需数据，Round5修复该工程问题。原始trace/失败目录保留。此轮未改任何srt运行时代码。
- A10 GPU6追加只读配对基线父PID2283096，冻结driver/runtime worktree1e7dff5d3；normal Ouro AR/LCS/DSpark B1/16各4次（足够独立重复，也使旧RID延迟abort在下一B前结束）、B16 event-only，以及Standalone Ouro当前环境B1/4/8/16。命令/预检/退出码在`profile_r4_a10_gpu6/`。此为下一运行时候选的独立冻结参照，不因主worktree后续pull改变源码。

### Round 5/10（开始）
- 基线1e7dff5d3，按上述六项计划实施；新增测试文件具体为本目录`test_host_contracts.py`。A10新卡可用后，性能与门禁优先改用GPU6（UUID已记），Gate A的`--gpus`随实际预检选择；所有比值仍必须同UUID。本地开发与冻结参照采集独立，发布候选前后核对tracked diff。
- 本地6文件AST与diff检查exit0；`python3 .../test_host_contracts.py -v`的3个采集/清理测试通过，7个native CPU测试因本机没有Torch而明确skip，待远端运行。新增晚到负载barrier仅在显式诊断参数启用时分配/设置Event，普通计时请求不承担该统计开销。26格Event汇总与30格head归属已入文档/CSV，原始trace不入Git。
- 候选 `767620a9bed206eb85895546a8417fb58e58cac0` 已push、A10 ff-only pull，均exit0；`sglang.__file__`为指定主worktree。CSV提交前统一CRLF为LF，仅文件格式变化。`CUDA_VISIBLE_DEVICES="" ... test_host_contracts.py -v`远端10项全部通过（无skip），exit0。
- 旧`2026-10-29-cdb-v2/test_recurrent.py`直接CPU运行exit1：3项调用Triton设备kernel，CUDA不可见时没有active driver；其余3项通过。显式`TRITON_INTERPRET=1`复查，5项通过、1项在重绑定后要求长度外scratch单元清零处失败（实际[18,31,0,0]、预期[18,0,0,0]）。同命令切换冻结1e7dff5d3的脚本与PYTHONPATH，得到完全相同失败，属于既有测试/实现契约差异；不改旧断言、不记全通过。原始/解释器/冻结基线日志及exit均在`round5_a10_gpu6/cpu-recurrent*`。
- Gate A父PID2312836等待冻结参照父2283096退出后串行执行Ouro LCS/DFlash/DSpark、Raven/Huginn LCS/DSpark，任一非零退出即停止派发；CUDA不可见controller、物理GPU6、native BF16、`--bf16-gate --profile-cdb`，R32显式position与checkpoint-only。完整命令在`round5_a10_gpu6/gate-queue.log`，每格单独预检/日志/退出码，尚未报通过。
- 冻结A10 GPU6参照七进程均exit0，`gpu-after-baseline.txt`为0MiB；随后Gate A按队列启动。B16当前环境Standalone聚合口径LCS847.17–848.65、Hybrid911.16–912.08tok/s；部分行不足128、部分超额，strict差异照存，不能标为每请求固定128 parity通过。
- 后续官方矩阵只读准备：LoopCache单批融合与batching实现、auto门限、ShallowLayerPool均已核对；R32官方request-bank seed1234与SGLang position seed0不同，保留原生策略并明确记录，各自与paired AR校验，不能称跨实现latent完全相同。Floodgates官方run_wave/run_continuous会截到max_new，但返回decode计时停在最后look-ahead drain之前；计划同时保留官方值及外层同步完整边界，不把超额token计吞吐。Huginn官方RavenBatchEngine的triton elementwise分支不支持interleaved RoPE，须按代码提示使用其现有inductor入口；不改官方源码。六方法驱动尚未实现/评测。
- Ouro LCS Gate A首次exit1：21请求中15项strict一致，6项第一分歧全部落在1-ULP内且停止合法，`branch_aware_passed=True`；但`mixed_depth_execution_verified=False`，不能验收。动态trace55次LCS dispatch中早期逐tick始终同phase、随后coalesce，未有混phase；后续六格按fail-fast未派发。AR与LCS清理均0MiB。使用本轮已计划的显式late-wave事件诊断（首8请求已输出decode token后才提交后8，2K B16，profile-before-prefill）定位覆盖缺口或真实回退，不取消CDB门禁。
- 晚到诊断父2338827 exit0：共173次mixed-phase dispatch，满批出现(phase0:8,phase3:8)、(phase0:8,phase1:8)等真实交错，16请求完整128token。原生共享core/GEMM CDB仍存在；原Gate固定150ms到达未覆盖它。诊断不含目标logit裁定，不能据此替代完整Gate A。

### Round 5/10 验证结果（结束，未验收）
- 候选767620a9b：新CPU合约10/10；旧timeline测试既有失败与冻结参照一致。Ouro质量1-ULP/branch-stop通过，但正式CDB门禁false导致exit1，后续模型/性能未运行。晚到事件诊断证实mixed能力保留，但尚无相同负载的完整质量门禁；本轮不得标成功。

### Round 6/10 六项计划（开始前记录）
1. **目的**：补足真实晚到CDB质量覆盖，并以官方入口实现可复核的六方法参考矩阵采集；保留Round5 host优化，不新增数值/attention/Markov候选，以便独立量化host收益。
2. **步骤**：validate动态负载首请求输出首个decode token后才允许其余请求按原间隔到达，保存barrier证据，保留原21项质量/停止判定及mixed-depth硬退出；CPU测试验证触发与不完整stream异常。新增官方reference driver，CPU控制进程逐B启动隔离子进程、预检与0MiB清理；LoopCache B1使用runtime.generate、B>=2使用generate_batch，auto/Cyclic两档、独立warmup/计时/统计pass。Floodgates使用官方图引擎与权重、native非invariant，保留官方计时和含排空的外层同步时间，截断计数到128。OOM/错误完整保存，任何parity差异显式记录。
3. **范围**：`2026-12-02-lcs-lcsh-engineering/validate_service.py`、本目录`test_host_contracts.py`及新增`bench_official_references.py`、文档/结果表。参考仓库与srt运行时均不改；R5 host候选运行时代码SHA保留可追溯。
4. **成功标准**：Gate A三模型所有计划方法各自有真实late-wave证据、mixed_depth_execution_verified=True及原质量门禁通过；官方LoopCache入口/标签/统计边界正确，B1 paired AR token检查可审计；90格六方法原始结果及LoopCache第二档补列，OOM不得隐藏；A10同UUID配对性能与waterfall闭合，Ouro B16 LCSH>LCS及差距量化。
5. **风险**：请求在首decode前结束会无法构造晚到负载，必须明确失败不能超时当通过；profiler改变节奏，要求实际trace证据。官方R32 latent策略和精度与SGLang不同，内部AR配对及跨框架差异必须分开；CUDA Graph构建时间/OOM、look-ahead排空及M1一replay一tick不能混标为稳态周期收益。统计hook仅用于独立pass并恢复。
6. **验证**：本地AST/CPU acquisition合约、审查diff→commit/push loopspec-test→A10 ff-only pull与CPU10项扩展；先同GPU6全Gate A，再normal性能和event/CUPTI与冻结基线配对；官方B1先核对入口、输出、gamma计数，再扩展B2/4/8/16并保留失败。官方引用SHA、环境、配置、完整fixtures、停止、输出、prefill/graph/decode/E2E时间及最终0MiB均落盘。已有A10冻结基线/算子只读复核可独立继续，不使用新候选替代历史源码。
- Round6本地3文件AST/diff检查exit0；扩展后的合约13项中本地6项通过、7项native因无Torch显式skip。官方统计合约验证只计generate_batch调用的graph replay，并在异常后恢复原函数。驱动对Floodgates批引擎使用现有Lcal=2048参数校准实际上下文；单批prefill/drain拆分单独diagnostic pass，计时pass不挂钩；LoopCache M1同时标注一tick gamma和depth-equivalent换算，不混入Cyclic。
- 只读冻结诊断父2346323：Ouro LCS与DSpark显式late-wave Event均exit0；随后A10 attention/components微基准，命令指定冻结脚本与PYTHONPATH。它们的provenance内Git SHA取启动cwd（主worktree767620a9b），而实际kernel/测量源码来自冻结1e7dff5d3；此路径差异由完整队列命令保留，数值kernel树在两SHA间相同，不冒称源文件来自cwd。
- Round6候选 `8385144d28353c615e5dc04f7d3a51c379d8074c`，本地commit/push与A10 ff-only pull exit0；远端CPU合约13/13无skip，exit0，日志 `round6_a10_gpu6/cpu-host-contracts.log`。srt运行时仍为Round5 host候选，没有新增数值改动。
- 冻结诊断父2346323四进程全部exit0，GPU6归0MiB；1152行attention、198行components结果入CSV。晚到对照LCS冻结/候选满批GPU tick16.1526/16.1540ms、dispatch18.4382/16.4637ms；真实mixed下host税下降，不能当无hook生产吞吐。一次CPU汇总把Gate质量目录误送B目录格式解析，包含StopIteration错误；三个late-event报告有效，错误列表完整保留，不声称该汇总errors=[]。
- Gate A父2363384在冻结诊断退出且GPU6空闲后运行，完整命令/每格退出码在 `round6_a10_gpu6/gate-queue.log`。目前Ouro LCS、DFlash exit0：两者strict均有6个first-divergence，但原1-ULP/branch-stop通过、mixed_depth_execution_verified=True，实际mixed dispatch分别165/136；未把strict写成通过。其余计划格点继续顺序运行。
- A12 GPU0补充官方入口烟测父3953798：Ouro LoopCache与Floodgates acquisition均exit0，结束0MiB。LoopCache auto M1约85.59、Cyclic M3约67.14tok/s，两个档位都在第26个token与官方eager full-depth AR strict不等；统计pass与timing输出一致，accept_rate=N/A。Floodgates plain/fixed strict通过。此为A12 API/质量检查，不进入A10最终配对加速比，也不因acquisition exit0声称LoopCache无损通过。
- A12补充R32 B1入口检查父3959440，按Raven/Huginn、LoopCache/Floodgates四进程顺序运行，输出同一 `round6_a12_reference_smoke/` 下独立目录。使用现有HF兼容路径和官方只读SHA，未改参考源码；完整命令在 `r32-queue.log`。最终A10完整矩阵待Gate A结束。

- 正式无hook性能父2395944等待Gate父2363384退出且七个exit均0后才派发，另核对HEAD=8385144d2。先Ouro B1/16 AR/LCS/DSpark四重复normal及独立Event，再三模型B1/2/4/8/16四种SGLang方法。完整命令`round6_a10_gpu6/performance-queue.log`；矩阵每方法独立服务、共享1/2/4/8/16 graph桶，若大桶容量导致小B缺失，须保留失败并用既有单格入口补齐。普通性能不使用profile hook。
- A12三模型B1官方入口六进程已全部exit0；后续父3963431用B2验证不同的batching/BatchEngine代码路径，输出`round6_a12_reference_batch_smoke/`。这是既定Round6候选的接口覆盖，不替代A10同卡最终值。
- 04:44UTC前后A10 GPU0短暂释放，拟补A10原UUID Event校准；第一次父2406353在GPU预检看到54323MiB，退出92，未启动任何CUDA模型；不视为算法失败、不终止占用进程。随后再次核实0MiB，父2410999以90秒等待/实际空闲检查启动两环境Ouro Event，输出`round6_a10_gpu0_frozen_events/`，旧失败queue.log保留。父2412634仅在这两格exit0后继续冻结Round1三模型AR/LCS/DSpark Event与R32 Standalone Event。GPU6继续用于最终性能配对，不跨UUID计算优化收益。

- Gate A五格（Ouro LCS/DFlash/DSpark、Raven LCS/DSpark）exit0且mixed=true。Huginn首次AR启动exit1：默认context8192超过checkpoint原生4096，尚未加载/执行候选；最后Huginn DSpark未派发，性能等待父2395944按设计exit90且没有运行性能。使用脚本已有`--context-length 4096`重试，独立目录`gate-huginn-*-context4096`保留原失败；纠正不适用于该模型的调用参数，候选源码未变、短质量prompt/21请求/128预算/完整R32/1-ULP与CDB门禁均不变，不扩大模型RoPE上限。
- `cuobjdump`12.8逐文件核对六个实际cubin，均exit0：Ouro当前/最快组合72 registers，Raven96，Huginn128，STACK/LOCAL均0；Triton runtime动态shared分别Ouro39168→21632bytes、Raven20736→20480、Huginn39168→39168。cuobjdump的静态SHARED=0不能代替Triton动态shared。第一次误传多文件仅输出usage，单独保留`attention-cubin-resources-first-attempt.txt`，最终有效资源输出`round5_a10_gpu6/attention-cubin-resources.txt`。

- Huginn重试父2420568，context4096 LCS已exit0，DSpark继续；替代性能父2423350等待七格有效退出码（保留原Huginn错误目录），先Ouro normal/Event；完整矩阵父2428725再等待paired-ouro-events.exit=0，按模型依次SGLang四方法B1/2/4/8/16、所需Standalone补点、官方LoopCache/Floodgates全B。命令分别保存`paired-ouro-queue.log`、`full-matrix-queue.log`，未测格不报通过。
- A10原GPU0两环境Ouro Event共12格全部完成，两个进程exit0，分析exit0/errors=[]。B16 old/new AR70.7800/53.3061ms、LCS62.3116/59.1957ms、Hybrid75.5459/69.3173ms，直接复现环境导致AR与LCS周期关系反转；后续冻结服务Event父2412634继续。该数据不参与GPU6候选收益比。
- A12 B1与B2三模型×两框架共12个controller均exit0。B1 LoopCache仅Ouro两档strict失败（token26），其余R32两档均strict通过；B2 LoopCache官方batch API无paired AR，明确N/A，六格统计pass均与timing输出一致。Floodgates B1/B2全部plain/fixed/cost（OuroB1仅plain/fixed）与其原生AR strict通过。04:54UTC所有参考检查退出、GPU0=0MiB。之后一次同型号A100理论occupancy资源查询exit0/清理0MiB，无新性能数字、无参考源码修改。

- Round6 Gate A七格全部exit0：Ouro LCS/DFlash/DSpark、Raven LCS/DSpark、Huginn原生context4096 LCS/DSpark。各21请求，strict全等分别15/15/13/16/18/18/18；first-divergence全部通过原1-ULP及branch-stop，mixed_depth_execution_verified=True，共享GEMM跨phase证据分别165/136/124/113/121/121次。原始JSON/完整命令/清理快照保留，摘要`GATE_A_R6.csv`。Huginn结束GPU6=0MiB后父2423350已启动正式normal配对；不把联合门禁通过表述成strict完全一致。

- GPU6 paired Ouro normal与Event进程均exit0。四次normal均值：AR B1/16=36.775/278.557，LCS129.260/769.236，DSpark199.618/798.028tok/s；相同GPU6冻结B16 LCS680.756、DSpark701.618，whole分别+13.00%/+13.74%，DSpark比LCS+3.74%。B16 LCS四次strict均8/16，DSpark均16/16；冻结参照具有完全相同strict状态。CSV`PAIRED_OURO_R6.csv`保存范围、原始路径、窗口分子/分母。
- 独立Event分析exit0/errors=[]：B16候选AR/LCS/DSpark GPU stream56.8596/61.8219/74.7666ms，相邻dispatch57.3921/62.4939/75.4560ms。冻结LCS/DSpark dispatch70.9910/84.2720ms；metadata split每call5.0295/5.1885→0.0553/0.0616ms。GPU基本未变、主要减少周期间host税；每call与每dispatch调用次数分别保留。
- 初始cohort也改变whole观察窗口分子：LCS1966.5→2032、DSpark1916.5→2032；分子因素+3.33%/+6.03%，窗口时长倒数因素+9.36%/+7.28%。E2E时长分别−3.25%/−3.49%，不能把整个13%以上whole提升写成GPU加速。严格同RID position增量匹配数据`performance/matched-window-accounting.json`。
- A10 GPU0冻结Event完成后，候选profile父2444471计划三模型两B的20个独立Event/CUPTI进程，Ouro额外DFlash，同一GPU0与原47格waterfall配对；命令`candidate-gpu0-profile-queue.log`。A12 CPU分析父3977485仅等20个exit0后读共享trace，CUDA不可见，不占GPU；任何非零则退出，不将部分trace写成完整成功。此为既定Round6候选验证，无数值源码修改。
- 对既有20个服务CUPTI格点Other做操作名细分，`OTHER_KERNELS_R3.csv`每行之和与最终WATERFALL_R3的Other核对通过；AR `_fwd_kernel_stage2`归merge，真实`memcpy32_post`是kernel而非GPU runtime memcpy，分开处理。所有细分属于旧Other，不重复相加。数据分析初次分类断言发现这两种名称差异，修正分析后才生成CSV；未改运行时/测量候选。
- 05:33UTC Ouro完整矩阵六个controller（SGLang四方法、官方LoopCache、官方Floodgates）均exit0，B1/2/4/8/16覆盖完成。LoopCache B1融合入口auto/Cyclic分别85.516/67.148tok/s，两档均在token26与官方eager AR strict分歧；Floodgates B1/2/4通过自身AR strict，B8/16 fixed/cost均有strict差异。所有原始token/退出码保留，采集exit0不代表parity通过。随后GPU6顺序进入Raven，GPU0候选profile也在Raven阶段。
- 静态追溯精确到`9aefc6d82`：LCS从保留batch改为`split_batch(batch)`，forward也逐请求拆分；`7368fcd62`共享图继续保留该路径。此为已测host开销的源码来源，不是已经完成相邻commit性能二分的净回退点；当前指定历史点实测无B16回退。宽路径Git pickaxe只读检索耗时过长，停止本次本地git子进程后改用定点blame/show得到上述证据，无仓库修改。
- 05:44UTC候选三模型10个Event进程全部exit0，共20格，`EVENTS_R6_A10_CANDIDATE.csv`与冻结42格单列。原A10 GPU0 Raven16 LCS/DSpark dispatch97.0282/102.2623→88.8757/93.3947ms，Huginn4 129.9109/131.6571→127.6260/129.6813ms，AR基本不变。GPU0还在Huginn CUPTI阶段，不能提前声称已释放。CPU head核对父4009979等待完整waterfall分析退出0后执行，检查每graph GEMM数量和总耗时守恒。
- 增补历史27格摘要`HISTORY_A10_GPU0.csv`：每格两次、实际SHA/源目录/同卡UUID、native/invariant诊断标签与范围均保留；0ab native B1亦完整测得121.106–121.298tok/s，未漏掉该格。
- 05:50UTC候选20个Event/CUPTI进程全部exit0，GPU0父2444471结束，`round6_a10_gpu0_candidate_profiles/gpu-after.txt`确认原UUID、0MiB。A12 CPU汇总父3977485与head核对父4009979随后均exit0：40行=20Event+20CUPTI，errors=[]、未舍入闭合误差0；12个AR/LCS格点head数量与总GEMM时间守恒。`WATERFALL_R6_A10_CANDIDATE.csv`保留20行全分项，并修正已知精确kernel名`_fwd_kernel_stage2`的merge归属；Hybrid head未未经验证单拆。A12 GPU0再次确认0MiB。
- Huginn矩阵AR的B1/2/4/8完成，B16在KV容量24724检查处拒绝，exit1；LoopSpec B1/2/4完成，B8在容量16822检查处拒绝，exit1、B16未派发。不是实际CUDA OOM。按本轮已记录的“最大桶导致小B缺失时单格补齐”验证方案，主队列结束后用同一GPU6、同SHA、同fixture/128/greedy、原脚本既有单batch入口分别复测LoopSpec B8与B16；独立B8服务仅预留至B8 graph/max-running9，保存新配置容量与原失败，不能把小并发结果贴成B8。没有改候选源码或降低质量标准，属于计划内配置对照。
- Huginn Standalone B1/2/4/8×AR/LCS/Hybrid全12格完成、exit0；LoopCache B1/2/4/8双档完成，B16 auto在原官方prefill路径CUDA OOM，worker exit2。现有worker按auto→Cyclic顺序，因此Cyclic尚未执行，不能把它记为独立OOM或双档完成。原failure.json保留。主队列/Floodgates及已排队single-B补点继续，未在活跃测量中pull新代码。

### Round 7/10 预定计划（Round6队列及单格补测收尾后开始，尚未改源码）

1. **目的**：保证官方LoopCache的两个挡位可独立启动，补齐Huginn B16 auto OOM之后尚未运行的Cyclic，避免前一挡位失败隐藏另一挡位的容量或速度。
2. **步骤**：给本地官方评测驱动增加显式`--loopcache-methods`选择，默认仍为auto与cyclic；controller将选择完整传入worker，worker仅遍历所选官方method。原auto失败目录不变，独立新输出目录运行Cyclic B16。如当前Floodgates有初始化/模式失败，先按原trace确认是否发生于公共KV分配，不把未运行模式冒称独立测量。
3. **范围**：仅本任务`bench_official_references.py`及记录/结果文档。官方LoopCache/Floodgates源码、权重、SGLang运行时和数值门禁不变。
4. **成功标准**：默认CLI行为保持两个挡位，显式cyclic只进入官方Cyclic路径；B16 Cyclic有独立provenance、原始输出或真实OOM、worker退出码、显存归零证据。成功时仍128输出、greedy、eos_ids=()、CUDA Graph、独立warmup/两次timing/单独statistics；不得以少token或小B补点。
5. **风险**：参数只传controller而未传worker、误覆盖原失败、把不同时期driver SHA与运行时混淆。保存两个SHA及完整命令，旧/新结果单列，检查实际resolved method与配置。
6. **验证**：Round6全部GPU作业结束后才开始修改；本地AST/CLI选择检查、diff审查→commit/push loopspec-test→A10 ff-only pull核对源码/导入路径→同GPU6单独Cyclic B16。若该路径OOM仍算有效容量观测，不能算性能或parity通过。运行时代码树与8385144d2核对不变，既有Gate A/性能数据保留其原SHA；本轮不把测量入口新增参数冒称新的运行时加速。

### Round 6/10 验证结果（结束）
- 候选8385144d28353c615e5dc04f7d3a51c379d8074c：Gate A七格exit0、原生mixed-depth/1-ULP/branch-stop通过；GPU0候选20个Event及20个CUPTI格点全部完成并闭合，原GPU0于05:50UTC归0MiB。
- A10 GPU6完整矩阵队列2428725及单格补测2610038均结束；两个队列末尾快照均0MiB。Huginn LoopSpec独立B8/B16仍在KV容量16822检查失败（均exit1），没有CUDA OOM，也没有输出速度。原多batch失败及独立复测均保留。Huginn Floodgates B1/2/4/8完成，B16 worker真实CUDA OOM（exit2），详细失败阶段按原trace记录，不将未运行挡位伪装为测量。
- 六方法采集退出码不代表strict parity通过；所有分歧与容量失败进入最终矩阵。Ouro配对四次normal：LCS680.756→769.236、DSpark701.618→798.028tok/s，分别+13.00%/+13.74%；AR不变，DSpark比LCS高3.74%。
- 06:43UTC GPU6=0MiB，GPU0已被外部PID2631274再次占用；使用此前已存档的05:50UTC释放证明，不终止外部进程，不声称此刻GPU0仍为0MiB。

### Round 7/10（开始）
- Round6 GPU作业均已退出，按上列六项计划实施，仅增加官方LoopCache挡位选择参数。运行时不变；保留全部Round6原结果及实际源码SHA。

- Round7本地AST、默认auto/cyclic及显式cyclic CLI路由检查exit0；git diff --check exit0。Huginn Floodgates B16原trace定位到RavenBatchEngine.__init__的公共V缓存分配（372MiB申请失败），没有任何模式目录，因此标记公共初始化OOM，fixed/cost未进入执行。

- Round7提交53160ab1f55bcce5084783222b64b843c37b6532，push与A10 ff-only pull exit0；git diff 8385144d2 HEAD -- python/sglang为空，运行时树不变，导入路径核对。Cyclic-only命令及环境完整保存于`round7_a10_gpu6/queue.log`与worker launch/provenance。

### Round 7/10 验证结果（结束）

- 提交53160ab1f55bcce5084783222b64b843c37b6532；本地AST/CLI路由/diff检查exit0，push及A10 ff-only pull exit0，运行时tree与8385144d2一致。
- 命令：`CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 PYTHONPATH=<hf457-kernels>:<hf457>:<sglang/python> <venv/python> -u research/loopspec/experiments/2026-12-03-lcs-opt-and-6method-2k/bench_official_references.py --framework loopcache --reference /homes/ruoxi07/repo/LoopCache-official --model /homes/ruoxi07/models/Huginn-3.5B --model-kind huginn --fixture /homes/ruoxi07/lcs-lcsh-20261202/e38/huginn-reference-fixture.json --output /homes/ruoxi07/experiments/loopspec/2026-12-03-lcs-opt-and-6method-2k/round7_a10_gpu6/official-loopcache-huginn-cyclic --gpu 6 --batches 16 --loopcache-methods cyclic`；完整展开环境和命令在queue.log/launch.json/provenance.json，沿用已核对CUDA13/compat。
- worker PID对应父队列2687333，实际resolved method2/Cyclic、graph_enabled=True，warmup prefill的norm_2 FP32临时量84MiB申请CUDA OOM，worker exit2。controller exit0表示采集失败账本/显存清理成功，不是性能或parity通过。旧auto失败保留，未再将Cyclic标为未执行或推断OOM。
- `round7_a10_gpu6/official-loopcache-huginn-cyclic/B16/gpu-after.json`与`gpu-after.txt`确认同GPU6 UUID、0MiB；06:47UTC再次复核0MiB，无本任务benchmark/launch_server进程或服务端口。原GPU0已于05:50UTC归零，后来由外部ruitaol PID2631274等占用，不终止。A12 GPU0于06:47UTC复核0MiB。
- 最终只读汇总170条：160 measured、7 failed（5 KV容量拒绝+2独立LoopCache OOM）、3 not_run_after_worker_failure（Floodgates公共初始化OOM）。主CSV保留两次范围、strict账本/未暴露指标、失败、实际SHA及源路径；28个成功LoopCache挡位statistics均匹配timing输出。数据汇总不构成新源码候选。
- 最终交付PROFILE_DIAGNOSIS.md、MATRIX_A10_GPU6.csv、comparison_2k.csv及各专门waterfall/accounting/history表；另提供RESULTS.md阅读入口。没有将所有2K strict差异写成通过，没有将容量失败写成速度0，没有跨GPU/环境计算优化加速比。原Gate A与指定Gate B采集完成；未通过/未裁定范围如实列出。结束本任务迭代于7/10，正式loopspec分支不变。

- 最终只读校验：67行CUPTI闭合式未舍入误差0；矩阵170个唯一键、160条均两次计时、fixture hash无缺失、LoopCache28条统计与计时输出一致；CSV结构及git diff --check均exit0。最终提交仅文档/数据，未开启Round8或重复未改变运行时的GPU测试。
