# GPU 常驻 LoopSpec 元数据与四系统对齐测试

- 任务 ID：2026-12-01-gpu-metadata；状态：进行中。
- 基线：loopspec-test@1fd5341571b1c5b092a3f9b62ed21cd1e8b6ac7d；官方 LoopSpec：41aa710ed7c9ce908cffa03597be5d1df19d7b56。
- 新工作树：/Users/x.puppet/Desktop/Undergraduate/Project/LoopSpec/sglang-gpu-metadata，初始 detached 基于 loopspec-test；发布前核实并使用 loopspec-test 分支，不混入其他提交。
- 已用轮次：0/10；正式分支未获晋升授权。
- X5：session 56137，shell 2882431，ruoxi@x5；ControlPath /tmp/loopspec-meta-x5-primary.sock。A10：session 53082，待核实身份。管理型 worktree 工具未返回，终止其编排后以 git worktree add 创建本路径。

## 修改前计划

1. 目的：根除 prepare_rows / fork / retain 对完整历史的 Python 遍历与逐 lane H2D，保持 full R=4 target、greedy/sampling 决策及 KV 所有权。
2. 步骤：请求持有固定 GPU mapping 行；prefill 一次初始化；历史以已提交前缀和有界分支尾部表示；每步传固定宽度控制包，以单 kernel 更新 mapping 和 batch metadata；验证生命周期及图回放后做服务对照。
3. 范围：python/sglang/srt/speculative/loopspec/{worker,pipeline,utils}.py、新 metadata/graph kernel、research 本任务测试与实验驱动。官方 branching/manager.py 和 graph_ops.py 只读参考；它们不在移植版调用链。
4. 成功标准：BS1/8，至少128输出 tokens，LoopSpec orig/fixed/AR BF16 greedy token IDs 与停止位置精确一致，orig/fixed接受计数一致；BS8 L2048 prepare_rows 完整 CPU/GPU 区间均 <0.3ms。BS8/16前后 profiling。四系统同卡TP2 BF16无KV量化、graph开启，2048/4096→512，BS1/2/4/8/16/32 至OOM/retraction边界，每点至少三次预热后中位数。
5. 风险：异步拒绝/提交后旧slot引用、请求row复用和graph padding；BF16 shape导致argmax分歧；官方LoopCache的TP/graph适配约束；共享GPU资源。不得弱化标准或伪造完成。
6. 验证：本地CPU生命周期oracle与静态检查 → A10>A11>A12>A13>X5选机，经X5持久会话 → CUDA mapping/graph oracle → full-depth AR与原版/修复版服务逐token对照 → profiler → 四系统矩阵。保存模板/prompt IDs/seed/stop/配置/SHA/环境/GPU UUID；pure decode和E2E分计，接受率保留分母定义，显存峰值和边界逐项记录。只清理本任务进程，最后检查所用卡是否0MiB。

## 只读发现

- 当前 worker._prepare_rows 对每lane遍历完整prefix检查materialized，并生成完整chain CUDA tensor；pipeline._child 复制完整prefix，RequestContext.retain再次扫描prefix。
- 旧6.45ms证据来自2026-11-30-specvq/efficiency-audit.md的A13 GPU4/5 trace，并非本次固定L2048实测。
- 原工作树未跟踪的其他实验数据全部保留。

## 候选 1/10（开始）

- 假设：将prefill前缀保存在每请求固定width个GPU行，只将已提交增量广播到这些行，再写入至多R个未提交slot即可精确重建每lane映射；开销不随L增长。
- 本轮范围：GPU metadata bank/kernel、SlotPrefix有界尾部、worker单控制包、retain生命周期和验证驱动。
- A10身份：ruoxi07@a10.mit.edu，shell1748609，session53082，ControlPath /tmp/loopspec-meta-a10.sock。8张A100均有活跃任务（96–100%利用率），跳过；继续A11。
- GPU验证：未执行；代码轮次：1/10，尚未验收。

### 候选1验证进展

- 本地CPU oracle六case通过（exit0），每case三波160 tokens、异步owner推进、单/双proposal及prefix完整历史oracle；compileall/diff-check exit0。
- 提交a5f2b435d，经原工作区loopspec-test fast-forward并push，远端独立clone同SHA，python包路径/hf config核实；原工作区分支与未知数据保留。同分支并行任务新增2c160c96a仅研究文件，先fast-forward后发布，未合入其他研究分支。
- A11跳过：全部8卡72–80GiB占用；A12选择GPU0/1，UUID GPU-5a664f81-ad65-8947-c6c2-cbb7b4b50d4e / GPU-c078abcf-b59b-9999-9e5f-1c89b8ae654c，两卡初始0MiB；host RAM available1.9TiB，swap427MiB。
- A12 session95315、shell884703、ControlPath /tmp/loopspec-meta-a12.sock，经已确认X5 master；目标repo /homes/ruoxi07/repo/sglang-gpu-metadata；原版worktree /homes/ruoxi07/repo/sglang-gpu-metadata-orig@1fd534157。
- A12日志 /homes/ruoxi07/experiments/loopspec/2026-12-01-gpu-metadata；CUDA oracle PID888644，cuda-oracle-r1.exit=0，全部六case通过，包括graph shapes4..32与15..120、2K/8K、回收复用。该验证不是模型token正确性验收，也不是prepare_rows性能证据。
- Python /homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/venv/bin/python；Torch2.14.1+cu130，CUDA_HOME同environment/cuda13，LD_LIBRARY_PATH首先environment/compat（目录直接含libcuda.so）。初次sglang导入未设PYTHONPATH失败，设置当前repo/python后导入/CUDA通过。
- 官方LoopCache SHA e8bb649c260dce7ece85958ce1288b131596c74e，已clone到用户指定 /homes/ruoxi07/repo/LoopCache-official。当前sglang适配器worker.py:164检查top_k=1；batching/decoder.py:20保留width=min(max_active,max(1,256//batch))。README要求SGLang0.5.9/Torch2.9.1/Transformers4.57.1，正在任务独立loopcache-env安装（PID891223）。实际width待运行记录。
- 服务驱动在同候选计划内新增；输入采用既有AIME25原文、模板边界内token截断，每请求不同；pure decode定义为所有请求首token抵达后的客户端wall interval，排除此前全部prefill，分母按该时间实际剩余tokens计算；此口径不是GPU kernel-only，profile另外测。

- 服务前资源重检阻止了GPU0/1及2/3两次启动：另一聊天的R32实验占用GPU1/2；未启动本任务模型。最终服务对固定A12 GPU4/5：GPU-25a02b46-4353-43fa-acf3-62bedbd98cb6 / GPU-77884f42-7b1e-cd9f-5040-d63776da5190。
- 首次4/5 AR启动因CUDA_HOME遗漏nvidia/cu13层而JIT失败，退出1，GPU已释放；修正CUDA_HOME=/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/cuda13/nvidia/cu13，nvcc13.0.88已核实。环境重试r1-env2，driver PID897399；生产代码未变。
- LoopCache独立环境安装完成：Torch2.9.1+cu128、Transformers4.57.1、SGLang0.5.9；必须使用官方repo及其sglang子目录的PYTHONPATH，不能继承移植repo路径。只读observer记录实际width、graph使用与每active cycle的verified emission；不把该gamma冒称accepted/tested概率。

- AR r1-env2已完成BS1/8各两次128 tokens，exit0；源码f7857f331，GPU4/5，graph True，BF16 pool full-depth capacity87107。原版自动接续因端口TIME_WAIT导致bind失败（ss确认无listener，无GPU进程），改用独立空闲端口31422重试，固定版接续31423；纯基础设施重试，不改变候选/采样/模型配置。
- 原版/固定版序列driver PID902533，日志orig-correctness-port2-driver.log及fixed-correctness-port3-driver.log。完整输出/采样/输入均留在任务目录，不以AR生成完成宣称token gate通过。

## 候选2/10（开始，数值配置明确分离）

1. 目的：候选1 metadata CUDA oracle通过，但默认cuBLAS原版本身在BS8不满足AR token-exact；不能以元数据oracle或吞吐改善代替硬门槛。
2. 步骤：保留全部native反例；服务驱动显式math-profile，使用仓库已验证的invariant GEMM/full BF16 reduction/FP32 lm-head配置，为AR、orig、fixed建立同配置新基线；继续完整128-token与接受计数核验。
3. 范围：本任务run_service.py配置及记录；使用既有2026-11-30-specvq/hooks/sitecustomize.py（不修改该历史hook）；修端口复用检查。metadata实现仍a5f2b435d未变。
4. 成功标准：仍BS1/8至少128 tokens三方精确一致、orig/fixed接受计数一致；prepare_rows仍<0.3ms；四系统矩阵所有配置明确，invariant通过不等价于native通过。
5. 风险：invariant GEMM和FP32最终head改变浮点实现与性能；模型权重/KV仍BF16、R4、RoPE/MLP融合保持，必须披露且禁止将invariant正确性配给native性能。官方LoopCache用其锁定实现单独记录数值路径。
6. 验证：新CLI静态检查与本地diff → Git同步 → 同卡4/5 AR/orig/fixed同配置重跑 → 接受/token审计；候选1 native profile仅作瓶颈诊断，不签发native正确性或正式性能结论。

原版native相对AR：BS1两次128全部相同；BS8每次8条中5条不一致，首分歧0-based11/17/43/51/65/81/103/111等，详见原始JSON。仅因已有数值分歧进入第2轮，不改名重置预算。已用轮次2/10。

- native三方完整审计落盘native-correctness.json：18条各128 tokens，AR/orig exact8/18，AR/fixed10/18，orig/fixed8/18；接受计数完整但不相同，严格gate失败。BS1均通过，差异在BS8，不能把GPU mapping oracle通过描述为native服务无损。
- native profile原版BS8 L2048：完整prepare_rows在148个8-request step上的CPU中位10.750672/10.7587065ms（TP1/0），GPU stream中位10.731424/10.739776ms。此前约7ms是不同历史trace，采用本次配对实测；GPU stream包含主机供给空隙，不等于kernel busy。
- 候选1 native profile总driver PID908022，orig端口31424，fixed31425，日志profile/{orig,fixed}-r1-native。仅诊断瓶颈，不作为native正式正确性性能验收。
- 候选2 invariant sequence PID913565，等待fixed profile完成后Git pull（要求python树仍与f7857f331一致），依次AR/orig/fixed，端口31431/31432/31433，目录correctness/{ar,orig,fixed}-r2-invariant。wrapper日志invariant-sequence.log，各方法独立exit，禁止未看到结果就报通过。
- FP32 lm-head配置在当前CUDA/BF16路径保持BF16权重/hidden，仅torch.mm(..., out_dtype=float32)输出FP32；invariant hook覆盖该op。模型/R4/KV仍为BF16，浮点readout口径与native不同，须披露。

## 候选3/10（本地开始，候选2远端冻结验证继续）

1. 目的：候选1完整prepare_rows仍1.19–1.20ms，且fresh prepare子区间0.356–0.362ms；不以mapping kernel单项快冒充完整<0.3ms。
2. 步骤：引入GPU hidden bank、稳定lane state-row租约；prepare图融合metadata kernel、Ouro embedding与state gather/select；core后一次scatter保存hidden；移除fresh逐lane克隆/拼接；先CUDA生命周期oracle再模型/Profiler。
3. 范围：metadata.py、worker.py、pipeline.py、utils.py及本任务oracle；仅当前已支持的Ouro无pre-attention/无injection路径；不改sampling/target算法。
4. 标准：沿用BS1/8三方128token与接受计数、fork/prune/commit/reuse及图回放，完整CPU/GPU prepare_rows中位<0.3ms。所有旧失败保留。
5. 风险：hidden bank过早回收、core graph共享pool覆盖、prepare图padding访问、TP embedding collective捕获；必须稳定state-row和顺序scatter，endpoint readout在共享pool复用前复制。
6. 验证：扩展独立oracle到state内容与复用，普通/graph精确一致；本地静态→Git→同GPU4/5；候选2结束前不推送/拉取本轮runtime代码，避免改变其冻结测试。已用轮次3/10（本轮验证待执行）。

- 候选2服务与严格分析均exit0：18条×128 tokens，AR/orig/fixed全部精确一致，原版/修复版18组接受统计完全一致；结果invariant-correctness-r2.json，远端冻结提交46d11c5b23360263b3ee75b0cc96b3f99cdba6f1，runtime与d6d440026相同。全使用A12 GPU4/5。native失败仍有效；后续正式矩阵使用该已验收数值配置。
- 候选3本地CPU oracle六case及compileall/diff-check通过；GPU hidden-state graph/TP模型及性能待验。

- 候选3提交4277248d13778922f42997acffb372708ce36601；CUDA oracle六case（含hidden bank + prepare graph）exit0，真实模型18×128三方exact及接受统计全部通过（invariant-correctness-r3.json，exit0）。orig/fixed配对profile正在同GPU4/5执行，目录profile/{orig,fixed}-r3-invariant；性能门槛尚待结果。
- 矩阵采集前完善同一计划内驱动：单次batch envelope提交整个BS，原生SGLang使用已有COLOCATED_BATCH_GEN防拆分；官方frontend原生批量提交。各cell具有唯一request IDs，完整512-token预热后另三次512-token测量。避免官方固定batch分组与短预热不同graph shape污染指标；不改变当前已冻结correctness/profile请求路径。采集脚本compileall/diff-check exit0，真实矩阵验证待执行。

## 候选4/10（开始）

1. 目的：候选3三方正确性通过，但BS8完整prepare_rows TP1 CPU中位0.3933035ms / GPU stream0.374384ms，不达0.3。保持硬门槛继续修复。
2. 步骤：缓存固定容量各row-count的GPU视图与ForwardBatch；prepare输出固定地址；将固定pin-memory控制包H2D一并捕获到prepare graph，每步只更新host包并一次graph replay；仍在完整prepare_rows内分配slot与组装包，不移动计时边界。
3. 范围：metadata.py、worker.py及GPU oracle对地址稳定/控制包回放检查；采集驱动不改变正确性/性能口径。
4. 标准：沿用三方BS1/8×128 tokens与接受计数精确一致，六case生命周期oracle，BS8完整CPU/GPU prepare_rows中位均<0.3ms；BS16报告同测量。
5. 风险：捕获H2D的pinned源生命周期、缓存views被重分配、ForwardBatch残留状态；保护host缓冲直至上一图完成、固定输出out写入、验证graph和eager均正确。
6. 验证：静态/CPU → Git loopspec-test → CUDA oracle → 同A12 GPU4/5 invariant真实模型 → 完整CPU+GPU profiler。候选3完整profile已结束；自动矩阵前置断言失败，未启动AR矩阵。已用4/10。

- 候选4提交b8eaa31638953409b54c7df2b863a5ab42186e8e；CPU六case、CUDA graph六case、CUDA eager六case与真实18×128 token/接受计数全通过（exit0）。BS8 profile：TP0 CPU0.2858285/GPU0.340063989ms；TP1 CPU0.288259/GPU0.270063996ms。CPU达标，TP0 GPU stream仍不达标，不进入正式矩阵。

## 候选5/10（本地开始，远端候选4 profile冻结）

1. 目的：消除prepare graph每step的TP embedding all-reduce及跨rank等待，使CPU/GPU完整区间同时<0.3ms。
2. 步骤：在初始化时用模型现有embedding前向分块重建每rank常驻全vocab BF16表（保持逐元素数值）；prepare图改为本地embedding gather；在模型load_weights成功后标记表需刷新，下一prepare前刷新，避免在线权重更新后旧embedding。初始化/更新刷新成本单独记录，不计入steady decode，也不每step搬移工作。
3. 范围：worker.py初始化/prepare binding；现有metadata bank及采样逻辑保持；oracle及真实模型逐token回归。
4. 标准：与此前相同的正确性和完整CPU/GPU <0.3ms；报告常驻表新增显存，图仍启用，BF16权重/KV和target R4不变。
5. 风险：全表额外显存、TP shard padding、在线权重更新失效；通过原模型embedding算子分块生成以保持分片语义，表固定地址更新，load_weights标记刷新。更新路径的限制如实报告。
6. 验证：静态与CPU → Git → CUDA生命周期复验 → 同GPU4/5三方128-token验收 → 完整BS8/16 profiler；候选4结束前不拉取新runtime。已用5/10。
- 只读检查发现在线更新含direct/IPC路径，会绕过model.load_weights，单一epoch hook不能保证刷新。采用仓库既有`_derived_weight_cache_error`协议阻止该常驻表存在时的在线权重替换，要求重启worker重建；避免引入跨所有更新后端的刷新改动。当前任务固定checkpoint不受影响，此限制必须在报告披露。表49152×2048×BF16=192MiB/TP rank；仅TP>1复制。

### 候选5验收与正式矩阵启动

- 发布提交55bd66a5b0a3f2021b73a24831d2593417b521d9，全部本地静态检查exit0。metadata/prefix/state bank与候选4相同，其eager+graph lifecycle证据复用；本轮改动路径由实际TP2模型再验证。
- fixed-r5-invariant 18条×128 tokens三方精确相同，接受统计完整且精确一致，analyze_correctness exit0。每rank额外embedding表0.1875GiB，运行时日志确认。
- 同GPU4/5 profile：BS8共151个完整8-request step/rank；CPU中位TP0/1=0.286569/0.284759ms，GPU stream中位0.267839998/0.266400009ms，预先定义的中位数门槛通过。CPU均值0.310243/0.308708ms、P95 0.333589/0.337769ms、最大2.579079/2.490579ms；不能声称每一步或均值均<0.3ms。完整原始统计保留。
- BS16共92个完整step/rank；CPU中位0.380133/0.383223ms，GPU stream中位0.360688/0.362768ms。与同invariant配置orig-r3-invariant的约20ms比较；旧native profile仅附录诊断。
- 阶段一按记录的中位数口径达标，停止runtime迭代。正式矩阵冻结remote HEAD55bd66a5b，A12 GPU4/5，脚本run_service.py phase=matrix，r5-invariant(ar/fixed/dflash)、r5-official(loopcache)。完整512-token预热后3轮，每cell单次batch envelope。
- 启动序列PID962730：r5-validation.exit=0后AR自动开始，AR端口31441；后续序列PID969210等待AR退出0，再fixed31442、DFlash31443、官方LoopCache31444。任何错误停止自动后续，由当前任务分析；不会把缺失数据当通过。
- preflight.json逐服务保存主机RAM/swap、GPU占用进程、端口与GPU UUID，launch.json保存精确参数和环境。12月1日08:33 A12可用RAM1.9TiB、swap427MiB；前轮清理后GPU4/5均0MiB。

### AR矩阵完成及容量边界

- ar-r5-invariant：11个可行cell各完整512-token预热+3轮，主矩阵2048输入BS1/2/4/8/16/32的decode中位20.0912/38.1840/71.1106/131.0396/228.6043/373.3509 tok/s；4096输入BS1/2/4/8/16中位18.7962/35.4209/65.6415/115.0035/189.22（精确值见JSON）。
- 4096、BS32预热发生明确KV pool OOM：2026-12-01 09:21:30两rank在alloc_token_slots申请512 slots时Available full tokens=0，RuntimeError: Out of memory. Try to lower your batch size.；并非CUDA显存分配OutOfMemoryError。客户端空stream后assert，driver exit1，execution.json仍保留passed=false，不改写失败为通过。此点为用户要求的容量边界，没有三轮有效吞吐。
- 该服务退出后GPU4/5均0MiB；AR后续自动序列因exit1停止，分析确认为预期容量边界后手动开始fixed全矩阵，PID1016817、端口31442，runtime仍55bd66a5b，未改源码/参数。
- AR完整原始数据下载evidence/ar-matrix-r5.tar.gz并解压；审计11可行cell长度/停止均正确、重复输出一致。相同请求在不同BS间完整512 tokens均一致（ar-batch-invariance.json）。collect_matrix基于明确server错误证据标记kv_pool_oom；原execution失败记录保留。
- 后处理继续按既有交付计划完善：三轮峰值显存最大值、无效/回退点实际width、完整512-token跨系统审计、可复现Markdown生成。它们不改变冻结的实验runtime或计时口径。

### LoopSpec_fixed矩阵进展

- 2048→512、BS1/2/4/8/16/32均完成完整预热和三轮：decode中位约53.31/90.72/146.35/201.27/285.09/350.64 tok/s（最终以原始JSON精确数值为准）。BS32相对AR约0.94×，保留该性能交叉，不筛除不利结果。
- 4096→512、BS1/2/4/8/16已完成三轮；BS16中位219.4969 tok/s。中途审计已完成的前10个cell，共234条完整512-token序列全部与对应AR精确一致；最终全部cell还需统一审计。
- 最终fixed容量边界：4096/BS32预热在2026-12-01 09:52:05申请512 slots失败，Available full tokens=0，driver exit1，和AR一样为KV pool OOM；服务退出GPU4/5均0MiB。全部11个可行cell最终282/282条×512 tokens与AR精确一致，三轮重复无分歧；collect_matrix/audit_tokens exit0。

### DFlash矩阵与交付后处理

- DFlash driver PID1049244，端口31443，A12 GPU4/5，原生运行提交仍55bd66a5b，block_size16、hf_reference target、同invariant数值配置。启动日志确认target/draft KV均BF16，target verify及draft CUDA Graph已捕获。首点输出与优化AR存在分歧，不将四系统长度对齐实测冒称四系统token-exact。
- 2048/BS1/2/4/8/16三轮decode中位约23.28/38.60/76.07/130.89/237.76 tok/s。BS32预热及三轮均出现首token barrier之前已有请求生成满512 tokens；日志29条运行、3条排队，无OOM/retraction证据，记为invalid_decode_barrier，不计为完整BS32吞吐。继续4096矩阵。
- 后处理代码a322ee6315e98a52dc91761417617091c09a1a23已经loopspec-test发布，新增逐token审计、独立CPU profiler annotation审计、Markdown与PNG/SVG图表生成；静态检查/AR+fixed真实数据审计/报告和绘图烟测exit0。raw evidence不进Git。发布前保留同分支其他研究提交；`git diff 55bd66a5b..a322ee631 -- python`为空，实验仍保持远端原HEAD，未中途pull。

## 候选6/10（后处理内存适配，推理代码保持候选5）

1. 目的：本地18GiB RAM，单rank profiler trace解压约1GiB；在本地解析以避免远端吞吐测量期间进行大型CPU解析，同时控制内存。
2. 步骤：复制已有原始profile到本地（远端保留）；在隔离Python环境安装ijson；流式读取traceEvents，仅保留同名CPU user_annotation；仍按PID、全调用数和顺序逐条对应recurrent metadata；生成CPU body及外层计时并列表。
3. 范围：本任务analyze_profiler_cpu.py及报告/记录；不改变推理源码、服务配置、计时边界或GPU实验数据。原始trace和tar不进入Git。
4. 成功标准：原版/修复版BS8/16两rank全部调用数严格匹配，内层duration不超过外层，完整BS筛选相同，全部统计落盘；既有token和性能门槛不变。
5. 风险：流式数值类型差异、事件筛选漏项、跨rank错配；use_float=True且保留严格PID/count/order断言，禁止用丢失事件的结果签发门槛。
6. 验证：静态检查；本地真实trace解析（记录时间/峰值RSS/退出码）；完整矩阵到齐后统一collect/audit/render。新增后处理验证保守计入总预算，当前6/10；运行时metadata候选仍第5轮、55bd66a5b。

- 原版/修复版8个rank×BS trace全部配对通过（退出0），解析分别47.20/45.04秒，最大RSS69,074,944/67,977,216 bytes。BS8完整函数CPU body均值TP0/1=0.262873/0.261795ms，中位0.239949/0.238499ms，P95 0.287789/0.285619ms；最大2.45132/2.4344ms，保留尾部抖动。外层含测量event开销的CPU均值约0.31ms仍并列保留。
- LoopCache已按原计划在GPU4/5启动method3（driver PID1109058），官方tracked源未修改；运行确认width5、图回放。新数据表明预热/首次capture峰值高于正式测量，后处理collect_matrix与报告同时保留三轮steady峰值和含完整预热的workload峰值，源测量与计时定义不变。官方BatchDecoder.cycle内部range(depth)四个tick phase，补充γ的准确单位，并核对两TP的算法计数。

### 全矩阵完成与候选6验收

- 四系统48个配置全部有测量或明确边界：43个有效配置各完整512-token预热+3轮测量；AR/LoopSpec在4096、BS32为KV pool OOM（2点），DFlash两长度BS32及LoopCache 4096/BS32为invalid_decode_barrier（3点）。本次没有CUDA allocation OOM或KV retraction，不伪造其边界。原driver execution失败与服务错误日志仍保留。
- 官方LoopCache全部实际width=5；2048/BS32为真实batch32、decode中位532.605167 tok/s；4096/BS32为18+14两组，末组首token之前前组已结束。其method3完整cycle含4个core phase，γ保留原单位并另存γ/4。TP0/1所有算法计数、实际图回放核对通过。
- 正式输出最终审计：LoopSpec对AR为282/282条完整512 tokens相同；DFlash为12/186，LoopCache为6/282；前128精确相同分别282/282、120/186、111/282。各系统自身三轮重复完全一致。只对LoopSpec签发与本次invariant AR相同输出的验收，不将其他两套系统称为token-exact加速。
- 终检2026-12-01T11:04:04.252959+00:00：A12 GPU4/5对应原UUID，均0MiB、无计算进程，final-gpu-cleanup.json passed=true。保留SSH会话，不终止他人进程。
- collect_matrix、audit_tokens、finalize_results、render_report、plot_results均使用真实全量数据验证exit0；图表已目视检查。finalize严格校验48个唯一坐标、相同GPU UUID/TP2/BF16/model/R4/输入模板fixture、CUDA graph证据、全部正确性/生命周期门槛、CPU trace同调用配对和显存终检；记录脚本及原始trace SHA256。
- 最终报告并列三轮测量与含预热峰值：后者可能包含上一配置残留缓存与释放/重建过渡（如LoopCache从2048/BS32切换至4096/BS1）。不把NVML预分配差异解释为KV压缩，也不把250ms采样峰值当作无限时间分辨率的真实瞬时上界。
- 本任务共6/10轮，其中推理实现第5轮达标，第6轮为后处理/报告验证。全部推理实测仍固定55bd66a5b；官方固定e8bb649c。没有继续修改runtime，也没有晋升loopspec正式分支。
- 最终同步发现同一loopspec-test分支新增LCS-V2开发提交（至dcc19c874），保留其提交并重放本任务后处理提交；本任务LoopSpec模块相对实测55bd未再变化。远端GPU实验checkout保持55bd冻结，新的报告/审计工具在`/homes/ruoxi07/repo/sglang-gpu-metadata-report`独立Git工作树同步，不用后续公共模块源码替换原始实测版本。最终结果以launch.json的实测SHA为准。
- 最终审计工具提交991d862bc26a1c370b6027383f30616f5fb815e1；results.json记录该提交、所有审计脚本SHA256、源trace SHA256、模型config与输入fixture哈希。report.md含48格表、两种显存口径、完整profiling与复现命令；throughput.png/svg已目视检查。最终JSON/报告48行/代码哈希/附件存在性校验exit0。仅小型汇总和图表进Git，原始日志、完整请求/内存样本与输入fixture保留远端任务目录和本地evidence。
