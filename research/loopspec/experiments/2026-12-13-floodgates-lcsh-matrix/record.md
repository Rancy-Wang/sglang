# Floodgates、LCSH-DFlash2 与四模型配对评测

## 身份与预算

任务 2026-12-13-floodgates-lcsh-matrix。仅 loopspec-test，起点与 origin 均为 185f46a0cc32217fbe1b52052f25c53aea4838bb，SGLang v0.5.22 基线 baa9befa381511cd4d56f83980951e5a45fffc6d。未批准晋升。既有未跟踪证据 7 项不纳入提交。参考 LoopSpec 41aa710ed7c9ce908cffa03597be5d1df19d7b56，LCS/test 3cc6569878b032365f3e93542e76ec3f3ef10b58，Floodgates/main 351b77a66f18b7e0bd1eee1c651e49345e34fe04，三者只读。独立于 12-04 已用尽预算的训练/导出任务，本次不改训练或旧评测。本记录截至下方最后一节，1A 第 7 轮、1B 第 5 轮、1C 第 14 轮、2 第 7 轮（仅脚本及干跑）。原 10 轮上限经用户明确授权在本窗口取消，保留各阶段累计轮数。测试脚本和运行配置随所属候选计轮。

## Stage 0 实查（2026-12-13 UTC）

- ssh -G 核实 X5 ruoxi@x5.mit.edu 与 A10–13 ruoxi07@a{10..13}.mit.edu。首个 X5 banner timeout 255，超过 30 秒后检查现存保活 ControlMaster cm-loopspec-21d5-X5，PID 41729。独立 PTY 62993 / x5 shell 3884300。只经该 socket 的 -W 通道建立保活 A10 71042/2466580、A11 12790/2563505、A12 76017/3260907、A13 60631/2375516，目标 socket ~/.ssh/ls-01a26ffa-A{10..13}，均核实 ssh 来源为 X5。快照不保证持续在线。
- 15:47:55 GPU UUID/显存/利用率和 compute-apps、free、ps、ss、df 全查。四台各 8×A100-SXM4-80GB。A10、A11、A12 全有进程，A13 七卡有进程，6 卡 GPU-16632623-0b5c-85fd-e6c4-8b7be50f1906 无进程但 11 MiB，全部跳过。四机 available RAM 各约 1.7 TiB，swap 使用 8/8/1.4/8 GiB，A10 根分区仅余 4.2G。X5 唯一可见 GPU 0 有进程，且未见官方仓库及匹配 DFlash2。
- 现场确认四机 /homes 为同一 s1-ib:/data_raid5/NFS/home，余 11T。/homes/ruoxi07/repo/sglang 是 ddtree 398fc2c72，严禁切换。独立 git clone --single-branch --branch loopspec-test --filter=blob:none --depth 1 https://github.com/Rancy-Wang/sglang.git 到 /homes/ruoxi07/repo/sglang-fg-01a26ffa。只在此 pull --ff-only。日志 ROOT=/homes/ruoxi07/experiments/loopspec/2026-12-13-floodgates-lcsh-matrix。PY=/homes/ruoxi07/experiments/loopspec/2026-12-04-ouro-dflash2-b8-full/venv/bin/python，元数据 torch 2.14.1+cu130、triton 3.8.0、transformers 5.19.0、sglang 0.5.22、flashinfer-python 0.7.1、pyarrow 26.0.0。运行前另核实源码映射。
- M=/homes/ruoxi07/models，F=/homes/ruoxi07/repo/floodgates-official/runs。通过只读 git、config、tokenizer_config、generation_config、权重及 args.json 核对。NFS 原无 Ouro-1.4B-Thinking 及对应 drafter，官方 download_checkpoints.sh 明列其 Thinking 版本。A12 后台 PID 3263048 用 huggingface_hub.cli.hf download 固定版本补齐到 ROOT/assets，logs/models.{log,exit}，exit 0。未覆盖仓库或模型。DFlash2 仅见 M/Ouro-2.6B-Thinking-DFlash2，权重 SHA256 82de99a05300009e2c8c4d2d75de1cc57d633c81d04b3c74028304b7db44d49e，5 层，taps [1,12,23,34,45]，mask=16，block=8，window=2048，conv=2/16，selector=256/16。旧 DFlash 不替代。

|模型目录|完整深度、模板和停止|Floodgates 目录和 drafter.pt SHA256|
|---|---|---|
|M/Ouro-2.6B-Thinking|48×4，Thinking，EOS 2|F/floodgates-Ouro-2.6B-Thinking e6ce91650949c9ebe5641b9e822fa03c3f4bce370f85ccbc1e80ffd6f48cd850|
|ROOT/assets/Ouro-1.4B-Thinking|24×4，Thinking，EOS 2|ROOT/assets/floodgates/floodgates-Ouro-1.4B-Thinking 022a44ac787d48c329c2e3623e96cb37edb5167491e3a42c49c19fe1bf971d59|
|M/Huginn-3.5B|R32，Huginn template，65505/65508|F/floodgates-huginn-0125 f63e83940f33a955a6607bb912d88db5e7264e6d1c8b3c1de81103617840f035|
|M/Raven-Llama-3.2|R32，无模板，原始 completion。config EOS 65505 是普通词，按服务实查配对 128001 和 128008，见 1C 5/10|F/floodgates-Recurrent-Llama-3.2-train-recurrence-32 d5577ffd10b773811c47f8874d2edec4874e9c58d95330ad6a9d6287439f2c6c|

ByteDance/Ouro-1.4B-Thinking@3aaa2224253a92ca45cf2e3d427c360e1ef9c93d model SHA256 6730581fd366f6d1689728c61637520228385cdfc17c0b24f19aa840b00565fb，MisakiTaro0414/floodgates@da3c33bd03573f846e53186e7c37e9ef6c438229。两款 Thinking 模板 SHA256 e3578d45da91b4a0515c7654f13ee92380bf835b04c30135543de3dddb817cfc，显式 enable_thinking=True、add_generation_prompt=True，确认 <think>。两款 Ouro 是 LoopFlowDrafter k8 rank64 no_noise/no_state。另两款是 RavenSelfDrafter k12 rank64 shift=true iters=1。

H=/homes/ruoxi07/experiments/loopvq/2026-11-23-reproduction/cache/huggingface/hub，D=ROOT/assets/datasets。后三个 parquet 和 MT-Bench 按固定源补齐，A10 PID 2472101，logs/datasets.{log,exit} exit 0。A10 pyarrow/json 全量逐行读回，exit 0。统一零样本，绝不放入参考解。MT-Bench 两轮以相同首轮 AR 历史构造第二轮。

|集合|文件|样本|输入字段|
|---|---|---:|---|
|GSM8K|H/datasets--openai--gsm8k/snapshots/740312add88f781978c0658806c59bc2815b9866/main/test-00000-of-00001.parquet|1319|question|
|MATH-500|H/datasets--HuggingFaceH4--MATH-500/snapshots/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be/test.jsonl|500|problem|
|AIME25|/homes/ruoxi07/.cache/huggingface/hub/datasets--math-ai--aime25/snapshots/563bb8404243c5f09de6ec262f2db674fe5bce9b/test.jsonl|30|problem|
|HumanEval|D/humaneval/openai_humaneval/test-00000-of-00001.parquet (openai/openai_humaneval 7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544)|164|prompt|
|MBPP|D/mbpp/full/test-00000-of-00001.parquet (google-research-datasets/mbpp 4bb6404fdc6cacfda99d4ac4205087b89d32030c)|500|text|
|BBH|D/bbh/*/test-00000-of-00001.parquet (lukaemon/bbh 982bb89fd79532a8ac676a61fc42eb1aeec63f99)|6511|27 子任务 input|
|MT-Bench|D/mt-bench.jsonl (lm-sys/FastChat 587d5cfa1609a43d192cedb8441cac3c17db105d fastchat/llm_judge/data/mt_bench/question.jsonl)|80|turns|

## 修改前六项计划

1. 目的。SGLang 内实现原生 Floodgates 推理和 LCSH-DFlash2 图路径，保留完整深度 target，建立有证据门禁的同 UUID 评测。禁止改变官方实现、LCS、正式分支及训练任务。
2. 步骤。1A 移植授权的单 pass 草拟与融合核、Fixed/Cost 和 ragged verifier，添加设备端精确 sampling、分阶段计时与对照。1B 接入 DFlash2 的卷积、滑窗及已知头部条件选择器，复核现有 AR/LoopSpec/DFLASH/LCS。1C 四模型七集合双模式短样本与 2K 对照，未达到标准先诊断。2 仅通过后运行完整组，原子账本持久绑定机器、UUID、配置及输入，双机同步轮询和二次确认后派工。
3. 范围。python/sglang/srt/speculative/floodgates/、lcs_utils.py、lcs_info.py、必要的 worker/arg_groups/attention 和 kernels/ops/attention/lcs_v2.py，本目录的验证、评测、调度与报告文件。参考代码按上游 Apache-2.0 保留归属并标出修改。
4. 标准。Greedy 核对 token/stop，首差须有相同前缀 BF16 near-tie 证据，未解释差异不通过。Sampling T1 p0.7，检验接受、残差、零质量、拒绝后缀和输出统计，不能要求逐 seed 一致。暂定 Floodgates 每档配对中位 tok/s ≥ 对照 95%，ms/cycle ≤ 105%，核查 emit/row 和 draft/verify ms。LCSH 需相对同卡 LCS 提高吞吐、emit/row。官方 engine_sample.py 仅支持 B1，engine_batch.py 仅 greedy。独立标示扩展参考，禁止把非原生数据标为官方实测。
5. 风险。Raven 初态必须与 SGLang 位置和 token 绑定一致，避免把官方默认不同初态当作舍入。只读已物化前缀，区分循环、层、请求和位置。拒绝后的 KV 不能被读取。Cost 不可依实际抽签决定是否纳入 proposal。Huginn 高 B 容量、JIT/图首次开销、截断与活跃行分母需分别核对。
6. 验证。每候选本地 python3 -m compileall、契约测试、git diff --check 和逐项审阅，提交 push origin HEAD:refs/heads/loopspec-test，远端 git pull --ff-only origin loopspec-test，核查 SHA 与导入。按 A10>A11>A12>A13>X5，逐次确认 GPU/进程/内存/swap/端口，不使用任何已有占用。BF16 TP1 快速模式，禁用 DET 和 invariant-linear。先 full-depth AR，再贪心和采样差分、回滚、7 集冒烟，再 2048 输入及代表样本 B=1/2/4/8/16 各预热后至少 3 次配对，保留范围及中位数，慢项用 CUDA Event、Triton profile 分解。2K 诊断固定输出 128，主表默认上限 128 含首 token 并遵循 EOS，保存模板、完整 prompt IDs、停止条件、原始输出于远端。主表只用 A12/A13，检查两机所有卡，≤4MiB、0%、无 compute-apps 才可派发。

## 1A 第 1/10 轮（修改前）

假设与范围。复用官方融合核与 CUDA Graph，重组推理所需的张量和调度，实现独立于参考仓库的 SGLang 离线批量 runner。绑定模型和权重，公开固定及成本调度、greedy 及 sampling，单独保留对照和采样统计测试。文件限 speculative/floodgates/ 和任务内测试、评测。初始状态未测试。

- 本地第一候选落地为 SGLang 内部离线接口 FloodgatesRunner，独立于服务 scheduler。新模块来自已核实官方 git 同一 SHA 的本地只读快照，推理子集保留 Apache-2.0 标识。独立的完整 depth KV、真实 N 行打包的 target，图外按活跃行统计。draft_ms、verify_ms 为同卡图回放校准中位数与按实际 bucket 次数的加权平均，ms_per_cycle 为主循环墙钟。参考对照、GPU 差分和性能尚未执行。
- git clone exit 0，初始远端 HEAD 0d3beff57。并行训练任务提交 0d3beff57、891304eff 已在同一分支推进，只涉及独立目录。没有触碰该任务。15:57 UTC 四机复查仍无空卡，15:58 X5 也在用且磁盘只余 24G。A10 空 CUDA_VISIBLE_DEVICES 读权重头部和导入核对 exit 0，缺 compat 路径会警告驱动版本，执行环境将沿用已装用户态 CUDA 13 compat。
- 本地 uvx --offline ruff check --isolated --select F,E9、python3 -m compileall -q、uv run --offline --no-project --with torch --with safetensors python test_floodgates.py -v 均 exit 0。torch 2.15.0 CPU 五测通过（6 万次采样、残差/bonus、平局/零质量、ragged、EOS 截断、权重错配）。不能视作 GPU 通过。

- 1A 第 1/10 轮代码 3274d32894c4a3b4500fac7b578c66af1725827e，本地、origin、A10 独立副本三端一致，git diff --cached --check / push / pull --ff-only 均 0。A10 PID 2495121，CUDA_VISIBLE_DEVICES="" PYTHONPATH=$REPO/python，sglang.__file__=$REPO/python/sglang/__init__.py，$PY test_floodgates.py -v && $PY check_assets.py exit 0，ROOT/logs/1a-1-cpu.{log,exit}。实际 meta 严格加载 1.4/2.6/Huginn/Raven 分别 343/679/69/117 份 drafter 张量，target 只核对索引和 embedding。下一步待硬件上的完整验证及参考配对。官方多批次 sampling 暂以扩展参考单列，不声称原生支持。

## 1B 第 1/10 轮（修改前）

1. 目的。旧 HybridDraft 固定实例化 DFlashDraftModel，HybridTailGraph 手写子层跳过 DFlash2 卷积和 selector，读全长 prefix。接通已有 DFlash2DraftModel。
2. 步骤。识别配置及严格分片加载，绑定 target LM head。复用原生卷积 prepare/finish、CandidateSelector 及真实 q。按 LCS 已知头限制前驱，保留该段原始 q。prefix 每个 query 按 L+slot-position < 2048 取 KV，临时头和双向噪声槽仍走原合并逻辑。
3. 范围。srt/arg_groups/fields/spec.py、srt/speculative/{lcs_utils,lcs_info}.py、srt/layers/attention/lcs_v2.py、kernels/ops/attention/lcs_v2.py、本目录测试。
4. 标准。头部 token 不在候选集中时保持真实前驱，greedy 和 sampling 逐槽检查，原提议概率不被覆盖，越过 2048 边界的旧 KV 不影响结果，旧版和 DSpark 默认参数兼容。GPU 吞吐及接受门禁同上。
5. 风险。半精度、mask 异形、dummy 行、Triton 特化、残差与位置、checkpoint 缺片、代码绑定共享权重。
6. 验证。本地 compileall、CPU 分布和前驱测试、diff。远端无卡导入及真实 selector、卷积和 checkpoint 检查，空卡时做真实滑窗差分和双模式服务验收。GPU 阻塞时不开始主表。

- 1B 第 1/10 轮候选按计划落地。命令 python3 -m compileall -q、uvx --offline ruff check --isolated --select F,E9 以及 uv run --no-project --offline --with torch --with safetensors python test_hybrid.py、git diff --check 均 0。已测 CPU 合成已知头、条件分布、首拒绝和残差，真实权重与 CUDA 待测。16:02:52 UTC A10/A11/A12 仍无空卡，A13 空进程的 GPU5/6 仍为 9/11 MiB，不认领。

- 1B 首轮代码 273664ee8ce25ec3be0ebad46e4f06bb02ad7b08，本地、origin 与 A10 一致。push / pull --ff-only / 核对导入均 0。A10 PID 2502594，CUDA_VISIBLE_DEVICES="" TORCH_COMPILE_DISABLE=1 $PY $D/test_hybrid.py --checkpoint /homes/ruoxi07/models/Ouro-2.6B-Thinking-DFlash2，ROOT/logs/1b-1-cpu.{log,exit} exit 0。实权重十个卷积和 16 路条件选择器通过，transformers 提示 use_fope 未识别。CPU 参考禁用编译，GPU 不继承该设置。尚未执行 test_hybrid.py --cuda 或吞吐验收。

## 1C 第 1/10 轮（修改前）

1. 目的。统一 SGLang 服务、原生离线 Floodgates 和官方对照的输入、停止和指标。
2. 步骤。冻结模板与 prompt IDs，先验证 full-depth AR，再跑同 UUID 的各方法、参考、短样本和 2K 对齐。用户已明确 B1 Sampling 用原生，B2/4/8/16 在只读官方批引擎外接官方采样算子，作为扩展参考单列，通过方可进主表。
3. 范围。本目录 prompts.py、reference.py、bench.py、验收和测试脚本。无官方源码更改。
4. 标准。四模型七集两模式全覆盖，交叉核对原始计数和截断，正确性与性能按总计划逐项配对，缺一项不放行。
5. 风险。按波次和逐行计数不同，服务排队和 HTTP 传输、EOS 和 bonus 截断、扩展参考分布与代价、异步图的计时边界可能影响公平性。分列条件、诊断与实测。
6. 验证。本地静态和合成测试，远端 CPU 全集模板、官方采样与打包边界检查。GPU 预检、AR 首差、CUDA 滑窗、短样本、回滚、统计、一卡多次预热后配对，未通过前禁止正式主表。16:07 UTC 复查四机均无合格卡。

## 1B 第 2/10 轮（修改前，与 1C 首轮共同验收）

1. 目的。tokenizer_manager 的 spec_num_proposed_drafts 是名义上限，且实际输出已做 EOS 截断，需要 LCS/LCSH 原始计数。
2. 步骤。增加裁剪前 count-1 和实际 width-1 两列，沿用原有单次 readback，按完成 phase 的请求累计到结束日志。保持原始 meta 以交叉核对。
3. 范围。lcs_info.py Context、finish 和 lcs_worker.py output_columns、publish 与结束日志。1C bench 三种服务统计来源分别解析。
4. 标准。0 ≤ 接受数 ≤ 实际送验数，保留验证次数、实际输出和名义容量。handoff 是最后的 correction，单独于可延长块的 slots，不作为独立草稿计数。
5. 风险。dummy 行、phase 和末尾 EOS 截断，原回传 layout 变更。新列只追加在尾部，不能改变输出和释放语义。
6. 验证。compileall、合成日志和宽度边界测试、已有 test_hybrid，GPU 冒烟时核对计数，无新增 device 同步。

- 1B 2/10 与 1C 1/10 本地候选。新增 prompts.py / reference.py / bench.py / safety.py / test_bench.py。python3 -m compileall -q、uvx --offline ruff check --isolated --select F,E9、uv run --offline --no-project --with torch --with safetensors python test_bench.py -v 和 test_hybrid.py、git diff --check 均 0。合成计数、不同 TTFT/EOS 活跃窗口、GPU 占用判定三测通过，官方算子只在远端实测。服务端从各请求 forward_entry 至 prefill_finished 记 prefill，缺失为 null，TTFT 单列。whole 从最晚首流事件算至最后完成并扣去起点已产出 token，unaligned 从最早首流算至最后完成取全部 decode tokens，live 从最晚首流算至第一行完成。离线引擎以 prefill 同步结束为起点。16:12:50 UTC 全卡复查无合格卡。

- 本地/远端/分支 SHA 4c92446d1b5f5618b652d9abb7aae669c9e56be0，commit / push / git pull --ff-only / import 检查均 0，A10 PID 2526503，ROOT/logs/1c-1-cpu.{log,exit}，禁用 CUDA。test_bench.py --official -v 4 测通过，含真实官方 probs_cand 和 verify 变宽、bonus、首拒绝。test_hybrid.py --checkpoint 实权重复测通过。prompts.py 正在执行。官方仓库 status --porcelain 空。当前 1A 1/10、1B 2/10、1C 1/10 均尚无 GPU 验收。1.4B-DFlash2 仍缺失。

## 1C 第 2/10 轮与 Stage 2 第 1/10 轮（修改前，仅开发和干跑）

1. 目的。防止未经验证进入主表。确保同机同 UUID 并避免重复，保留原始与对齐口径。
2. 步骤。Stage 1 先四模型完整深度 AR 与独立 plain、短样本、统计与 2K 对齐。按组绑定、哈希输入，顺序启动方法。双机读取同轮新鲜快照，锁组和 GPU 后重查，Stage 2 仅在验收有完整证据时开放。
3. 范围。本目录 bench.py、prompts.py、safety.py、reference.py、dispatch.py、report.py、test_dispatch.py。代码和测试统一版本，GPU 原始数据不进 Git。
4. 标准。120 个主表组各绑定主机、UUID、SHA、评测环境、输入、模式。按数据集保留全部样本，不足整批者同 UUID 实测单列，不能归为满 B。阶段 1 成绩须齐全、首差和 sampling 统计须复核、性能达标；任何缺项、混卡和旧快照一律阻断。
5. 风险。NFS 锁冲突、失联、异常退出、共享分支更新、DFlash2 训练检查点未完成、跨引擎计时差、短序列提前停止。不可自动重分配已绑定 UUID，不能自行消除未知进程。
6. 验证。本地单测分组、锁、门禁、防重跑、指标、时间窗和故障恢复。远端 A12、A13 仅 CPU 同步轮询演练并核对全量 prompt 文件，实际硬件合规后从 1C 验证开始。Stage 2 本轮未授权越过验收。

1C 1/10 远端整串 exit 1。两套 Ouro 和 Huginn 全部 21 个输入文件已生成；Thinking 2K 正好 2048 tokens。Raven-Llama-3.2 的 AutoTokenizer 自动执行旧 RavenConfig 在新版 transformers 下因缺 max_position_embeddings 报错。1C 2/10 将按 tokenizer_config.json 直接使用同 checkpoint 声明的 PreTrainedTokenizerFast 读取 tokenizer.json，SGLang 使用已注册的 native RavenConfig，不改 checkpoint，不换模板。

共用任务定义和绑定放在 campaign.py。1C 设 8 个冒烟组、4 个独立 Sampling 统计组（同题 128 次，长度上限 8，前 1、2、3、5、8 位与长度做 1999 次置换检验，p<0.001 提醒复查）、10 个三次配对组（2K、AIME25、HumanEval 每档都测）。固定宽度接受率差异超过 5 个百分点需复查。B1 原生固定宽度与另列 B1 Cost 扩展均保留。Stage 2 计划两个 Floodgates 策略各列，不拼接性能。

- 1C 2/10 和 Stage 2 1/10，未提交候选。uvx --offline ruff format --isolated exit 0，ruff check --select F,E9 exit 1，campaign.py 的 HERE 缺 pathlib.Path 导入。其余串联测试尚未执行，未同步至远端。

## 1C 第 3/10 轮、Stage 2 第 2/10 轮（修改前）

沿用上轮六项标准与风险。补回 campaign.py 的 pathlib.Path 导入，复测全部契约、真实输入、双机轮询，仍无权提前开始主表。

- 本地 ruff F,E9 / compileall / python3 test_dispatch.py -v 7 测 / uv run --offline --no-project --with torch --with safetensors python test_bench.py -v 3 测（官方留到远端）/ git diff --check 全部 0。含并发 8 路仅一人获锁、拒绝跨卡、尾批保留、陈旧快照、统计、门禁和 120 组 660 行（两种 Floodgates 分列）检查。16:20:35 UTC A12、A13 各八卡均有计算进程。尚无实测。

- 1C 3/10 和 Stage 2 2/10，e46cdd0acbbec0b465b2e6be8127ea2c801b9924，提交、push、远端 pull --ff-only、导入均 exit 0。A10 PID 2541784，ROOT/logs/1c-3-cpu.{log,exit} 运行 test_dispatch.py -v、test_bench.py --official -v、prompts.py、dispatch.py audit exit 0。7 + 4 项通过，四模型七集 36,416 条首轮输入及 2K 读回。门禁关闭。A12 PID 3293254、A13 PID 2520754，dispatch.py dry --cycles 4 --sha e46cdd0acbbec0b465b2e6be8127ea2c801b9924，ROOT/logs/pair-dry-2-a1{2,3}.{log,exit}，各 exit 0 但双侧可见性验收失败。A13 首先启动，三个共同 tick（179717893–895）两边写入相差 0.23–0.33 秒，A12 看到 3 轮，A13 看到 0 轮。NFS4 新文件不存在缓存与现象相符。无合格卡，未派发。

## 1C 第 4/10 轮与 Stage 2 第 3/10 轮（修改前）

沿用上一轮六项计划。目标为解决 NFS 新文件可见性和防重跑，范围 dispatch.py、campaign.py 与 test_dispatch.py。先打开固定文件，以 flock 读写同步的最新快照，再验证时间戳，另留两端的 16 卡原始快照。绑定记录必须排他创建，异常记录保留到显式同卡重试。测试并发文件锁、过期和不完整快照与同 UUID 续跑；A12、A13 干跑两端都要观察到共同轮次，否则不投入使用。无主表 GPU 运行。

- 1C 4/10 与 Stage 2 3/10 本地 ruff / compileall / test_dispatch.py -v (8 tests) / git diff --check exit 0，远端 NFS 测试待同步。A10 PID 2547068，ROOT/logs/1a-1-all-targets.{log,exit} exit 0，$PY 用 OuroMin、RavenMin(device="meta") 对四套实际 target 的 safetensors 执行 strict load，分别 531/267/76/88 个 state 条目和 R4/4/32/32。无 GPU。A10 PID 2548119，ROOT/logs/1b-2-service-cpu.{log,exit}，$PY 调用原生 get_config、get_tokenizer、patch_recurrent_tokenizer、lcs_info、lcs_worker 并比对同句 encode exit 0。16:24:57 UTC 四机无合格卡。

## 1C 第 5/10 轮（修改前）

沿用原六项计划，修正 prompts.py 的 Raven 停止契约并与上述调度候选共同同步。实际服务 patch_recurrent_tokenizer 用 tokenizer EOS 128001 覆盖旧配置 65505，附加停止符为 128008。tokenizers.Tokenizer.from_file 读原词表实证 65505 是普通词 Ġcreek，128001 和 128008 分别是 <|end_of_text|> 和 <|eom_id|>。继续用配置并集会误停。记录原配置值，统一原生停止集，逐项核对词表、重建并读回所有 prompt，严禁改模型目录。

- 1C 4/10、5/10 与 Stage 2 3/10 共用提交 5a4d7d7d67896a44fa08b01cdd020a30c42ce99e。ruff、compileall、test_dispatch.py 8 项、git diff --check、commit、push、pull --ff-only 与三端 SHA 核查均 0。A10 PID 2552421，ROOT/logs/1c-5-cpu.{log,exit}，依次用 $PY 执行 test_dispatch.py -v、test_bench.py --official -v、prompts.py 和 dispatch.py audit exit 0。8+4 测通过。36,416 个首轮 prompt、2K 2048、22 个验收组、120 个主表组，门禁关闭。按实际日志 28 个输入文件哈希汇总到 input-audit.csv。A11 PID 2597743，ROOT/logs/1c-5-parser.{log,exit}，ServerArgs.add_cli_args + parse_args(service_command(...)[3:]) 共 70 个模型、方法和 B 组合 exit 0，仅解析参数。
- A12 PID 3299714，A13 PID 2535137，$PY $D/dispatch.py dry --cycles 5 --sha 5a4d7d7d67896a44fa08b01cdd020a30c42ce99e，ROOT/logs/pair-dry-3-a1{2,3}.{log,exit} 各 0。共同 tick 179717921–924 均成功，A13 在 920、A12 在 925 缺少对端时各拒绝一轮。16:27:29 UTC 四台 A 系列共 32 卡无合格空卡。X5 16:21:22 仍有计算进程。用户 1.4B 训练任务目录已出现，未发现完成的 DFlash2 导出，禁止替换。
- 第一批 Stage 1 监控（已正常停止）使用上述已测试 SHA，A12 shell PID 3301127、A13 shell PID 2544265。$PY $D/dispatch.py stage1 --cycles 2160 --sha 5a4d7d7d67896a44fa08b01cdd020a30c42ce99e。ROOT/logs/stage1-watch-1-a12.log 与 ROOT/logs/stage1-watch-1-a13.log，各自退出时才写 .exit。第一共同 tick 179717929（16:28:10 UTC）。每 10 秒双端查询、约 6 小时派工窗口，监控退出前等待在途组。锁、绑定、命令、PID、预检、逐波次结果在 ROOT/stage1/<sha>/。不触碰任何非空卡，未通过完整验收不会启动主表。监控运行时不更新其 NFS checkout。只涉及文字和汇总表的后续提交留在本地和 origin，避免切换在测 SHA。
- 当前阶段对齐结果见 RESULTS.md。matrix-status.csv 为 120 组计划状态，不含实测速率。仅脚本、CPU 验证和监控通过，性能比较和 CUDA 验收尚待空卡。本轮实际测量有日志和 exit 才能更新为通过。

## 1A 第 2/10 轮、1B 第 3/10 轮（修改前）

- 16:31 UTC 新的分布证据。A10 PID 2564110，ROOT/logs/1a-1-tie.{log,exit} exit 0。$PY 用五个零 logits 和 p=.7 调用 SGLang layers.sampler.top_p_normalize_probs_torch、移植版 nucleus 和 LCS probabilities。前者和 LCS 的归一分布为 [0.25,0.25,0.25,0.25,0]，移植版沿用官方 tie-symmetric 为每项 0.2。虽同为 top-p，不能把它当作舍入。此前 12 次 Stage 1 两端快照均无可用卡，尚无受影响的 GPU 结果。
1. 目的。保持所选 SGLang PyTorch AR 的目标分布不变，确保所有方法拒绝采样的 p 相同。
2. 步骤。Floodgates 草稿 q 和官方对照保留官方对称并列语义；prefill、plain、零预算、验证及 bonus 用 SGLang PyTorch 排序前缀。LoopSpec 和 DFlash2 在选中 PyTorch 且仅 top-p 时按同样的 p。LCS 和 LCSH 已按该规则。部署前暂停空闲监控、检查无人占用本任务锁，换成受测 SHA 再启动监控。
3. 范围。speculative/floodgates/{sampling,runner}.py、speculative/loopspec/sampling.py、speculative/dflash_utils.py、本目录 test_floodgates.py 和跨方法 CPU 差分测试。官方代码与 AR 不动。
4. 标准。五值反例、概率并列、随机 BF16 对照 AR 全分布，包含首拒绝后的补采、全部接受后的 bonus、零宽与截断。保持其他后端、top-k 联合截断的行为。
5. 风险。把 proposal 当成 target 会引入残差偏差。全量排序的开销及其与官方 tie 语义的差异分开披露，不能偷换参考。
6. 验证。本地合成、远端 SGLang 真实 sampler、官方算子、原有 CPU 回归；GPU 实验继续按原计划。未做效率等价声明。

- 1A 2/10 与 1B 3/10 本地 ruff、compileall、uv run --offline --no-project --with torch --with safetensors python test_floodgates.py -v、git diff --check 均 exit 0。6 项通过，新增 20,000 次并列边界下接受、残差和 bonus 测试。旧版两个 stage1-watch-1 监控通过本任务的 pause 标记正常退出，均 matched 31 of 31，exit 0，0 个组认领，确认无在途任务后才允许更新专用 checkout。

- 1A 2/10 和 1B 3/10 代码 8579b81e5bcf11cee404acd4fad12190ec0c0a02，commit、push、专用 checkout pull --ff-only、导入和三端 SHA 核对 0。A10 PID 2569343，ROOT/logs/1a2-1b3-cpu.{log,exit}，test_top_p.py + test_floodgates.py -v + test_bench.py --official -v + test_dispatch.py -v + TORCH_COMPILE_DISABLE=1 test_hybrid.py --checkpoint /homes/ruoxi07/models/Ouro-2.6B-Thinking-DFlash2 + dispatch.py audit 全串 exit 0。测试后端选择模拟为 PyTorch，调用实际 sampler 的 return_filtered_probs 与实际各方法的 target 筛选函数，8×5 并列及 16×(257、49152、65536、128256) BF16 随机 logits 的归一化目标概率 atol=rtol=0 全通过。合成 6+4+8 测、真实 10 个卷积和 selector、全量输入及门禁检查通过。尚无端到端 GPU 证明。
- 2K 样本 ROOT/inputs/Ouro-2.6B-Thinking/2K.json 的 SHA256 为 e9479de86d5698255cb7c374fc8046c7289fb89d3b79e1954b0b28166bc4269d，模板保留 assistant 和 <think> 后缀。Huginn 模板 SHA256 212f717bf4150380050b542a623aae7bb00d91207c071595984eb42124d17556。各模型 contract.json 同步记录原始 EOS 与生效集合。

## 活动监控和复查入口

北京时间 2026-12-14 00:34:58 开始第二批 Stage 1 监控。A12 shell PID 3307906、Python PID 3307907，A13 shell PID 2580290、Python PID 2580291。两个原有 X5 跳转会话中分别执行 $PY $D/dispatch.py stage1 --cycles 2160 --sha 8579b81e5bcf11cee404acd4fad12190ec0c0a02。第一共同 tick 179717973（00:35:30）。A12 的前一轮因 A13 未上线跳过。每 10 秒查询两台共 16 张卡、compute-apps 和新的 DFlash2 导出目录。约 6 小时窗口，监控离开前等待已派发的当前组。每次实验前确认 checkout 和 sglang.__file__、主机、UUID、GPU 占用、free、swap、ps、ss、df。未分配时不建立 CUDA 上下文。无正式主表派工。

- 监控日志为 ROOT/logs/stage1-watch-2-a12.log 和 ROOT/logs/stage1-watch-2-a13.log，退出后查看同名 .exit。ROOT/stage1/8579b81e5bcf11cee404acd4fad12190ec0c0a02 下的 polls 保留两侧原始快照及同轮配对；每组 binding.json、full/job.json、full/cases.json、逐方法启动和返回记录、逐波次 JSON、summary.csv、result.json 与异常 failed.json 全在远端。每个方法跑完写入 done.json。失败先检查日志，再用同主机 dispatch.py stage1 --retry 加原组名解除失败状态，已完成行和设备绑定不能替换。
- 远端环境沿用既有用户目录。REPO=/homes/ruoxi07/repo/sglang-fg-01a26ffa，D=research/loopspec/experiments/2026-12-13-floodgates-lcsh-matrix，ENV0=/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment。PYTHONPATH=$REPO/python，CUDA_HOME=$ENV0/cuda13/nvidia/cu13，LD_LIBRARY_PATH=$ENV0/compat:$CUDA_HOME/lib。PY、ROOT 见 Stage 0，均导出。OMP_NUM_THREADS=4，PYTHONDONTWRITEBYTECODE=1，TOKENIZERS_PARALLELISM=false，HF_HOME=$ROOT/hf，TMPDIR=$ROOT/tmp，TRITON_CACHE_DIR、CUDA_CACHE_PATH、TORCHINDUCTOR_CACHE_DIR 分别在 ROOT/triton、ROOT/cuda、ROOT/inductor 下按 hostname 隔离。监控 CUDA_VISIBLE_DEVICES 为空，子进程由 fast_env 只开放已认领 UUID。
- 完成后由 report.py --check 逐项读取原始证据。所有未解释 greedy 差异、失败门禁和缺项一律阻止放行。复核完成使用同一份证据的 --reviewed-digest，随后才可两机并行 dispatch.py main。不因日志空白、时间经过或训练目录出现而通过门禁。仍然只用 loopspec-test。

## 2026-12-14 上午复查（北京时间，仍测 8579b81e5）

- 昨夜两端 stage1-watch-2 日志的共同快照从 179717973 到 179719628（00:35:30 至 05:11:20），各 1,656 次，均无空卡、无认领、无结果。原 PID 消失，两端均未写 .exit，退出原因不明，不能算满 6 小时。查过进程和遗留锁的属主才将 watch 目录归档为 archive-watcher-a12-3307907、archive-watcher-a13-2580291。
- 09:42 旧 62993、76017、60631 不存活，确认 X5 复用套接字 master PID 52580 可用。X5 93161（shell 395446），经此 X5 的 -W 通道建立持久 A12 75113（3830072）和 A13 76265（973040），SSH 来源都是 X5。按用户限定使用 A12、A13，未操作其他机器的训练。
- 09:42:56 两端核查全部 16 卡和计算进程。A12 0–7 均 0 MiB、0%、无进程。A13 无合格卡，无计算进程的 5、6、7 也各有 9、11、10 MiB。09:43:18 双端 nohup setsid -f 启动 $PY $D/dispatch.py stage1 --cycles 2160 --sha 8579b81e5bcf11cee404acd4fad12190ec0c0a02。ROOT/logs/stage1-dec14-0943-{a12,a13}.{log,pid,exit}。A12 3831203/3831205，A13 981332/981334，09:43:50 首个配对 tick 179721263。A12 四组 Greedy 冒烟由监控认领。
- 为同时推进独立的 Stage 1A 前检，在四张剩余空卡及随后释放的 0 号卡上调用同一提交的 campaign.run（job 为 align、greedy），独立使用设备锁、组锁、绑定、占用复查、preflight 和完整深度 AR 关卡。比默认队列的全模型 law 前置顺序早，未放行主表。ROOT/logs/align-d14-0944-b{1,2,4,8}-gpu{4,5,6,7} 与 align-d14-0947-b16-gpu0，后缀 .log/.pid/.exit。组内 full/ar-differences.json 保存首差，前检中止的组未做官方测速。

|A12 索引|UUID|本批 Greedy 组|
|---|---|---|
|0|GPU-5a664f81-ad65-8947-c6c2-cbb7b4b50d4e|Raven，结束后 2.6B B16|
|1|GPU-c078abcf-b59b-9999-9e5f-1c89b8ae654c|2.6B|
|2|GPU-70859fd0-1839-71a2-2ad4-76f495f0d055|Huginn|
|3|GPU-39c78864-d732-8bfa-43f0-8180d77e086c|1.4B|
|4|GPU-25a02b46-4353-43fa-acf3-62bedbd98cb6|2.6B B1|
|5|GPU-77884f42-7b1e-cd9f-5040-d63776da5190|2.6B B2|
|6|GPU-0018860f-1a7d-12a8-fd44-1cb92a511fa0|2.6B B4|
|7|GPU-dd758a5b-7f25-6e0d-84cf-1f58b217f9cf|2.6B B8|

- 09:50 1C 5/10 GPU。完整深度 AR 和 fg-plain 都有输出，Ouro-2.6B MT-Bench #0（2219/39122），Raven MATH-500 #2（16533/37942）两组退出 1。另两模型 fg-plain 及 LoopSpec 均 8/8 严格一致，1.4B LCS 有 1 条首差。B1/2/4/8 对齐前检分别 3/9、12/18、12/36、21/72 条出现首差，三次重复均计入，B16 正在运行。尚无原始 AR logits 证明分歧性质。
- ROOT/logs/dec14-tokenizer.log 和 dec14-ouro-token-probe.log 均 exit 0。原样 tokenizer.json 与服务 get_tokenizer 对两款 Ouro 全量文本一致。原 AutoTokenizer 在 transformers v5 替换了分词组件，每模型 GSM8K 15、HumanEval 33、MATH-500 4 条与原文件有差异。旧组全部方法共用相同预分词 ID，首差不能归因于方法间分词。保留原始 inputs，不允许新旧输入混算。

## 1C 第 6/10 轮、Stage 2 第 4/10 轮（修改前，主表仅修输入与回归）

1. 目的。用 checkpoint 原始分词组件和当前服务统一输入，在高速非确定性模式下解释或证伪首个分歧，防止重试绕过 AR 检查。
2. 步骤。全量重建并校验独立输入目录，计时以外记录 Greedy AR 同前缀 top logits。分别保留严格逐 token 差异、AR 侧差值、BF16 间隔与停止结果。每组先运行并核对完整深度 AR 和 fg-plain。Greedy 对齐前检与各模型冒烟并行。保留 Sampling 统计和主表全关卡。
3. 范围。仅本实验目录 prompts.py、bench.py、campaign.py、report.py、dispatch.py、对应测试与输入清单，以及 SGLang model_runner.py 中默认关闭的 AR 诊断入口。官方仓库、权重、解码算法、正式分支不动。
4. 标准。两款 Ouro 与 tokenizer.json 逐行一致。首差须保持同输入、同前缀、AR 胜者可复现、双方停止位置及原因相同，候选在 AR top 8 内且与 AR 最大 logit 相差至多一 BF16 ULP。按同组同方法实际可比位置（含首差、排除分叉后位置）计算，首差率须 ≤1%，严格不等记录保留。无证据、非近并列或频率过高均阻止验收。效率及分布门槛不变。
5. 风险。诊断改变时序、重复生成的前缀不一致、共享输入被覆盖、失败后 done 跳过。隔离计时、核验原始请求和诊断前缀、不同目录与 SHA 隔离、重试复验。
6. 验证。ruff、compileall、test_dispatch.py、test_bench.py、输入全量比对、dispatch.py audit。目标机 git pull --ff-only 并核对安装和 SHA，在 A12/A13 重跑 Stage 1 配对。1A 仍 2/10、1B 仍 3/10。本轮若未通过不运行 Stage 2。

- 1C 6/10 本地未提交候选基于 0fae3202b，uvx --offline ruff format --isolated exit 0，ruff check --isolated --select F,E9 exit 1（model_runner.py:405 F823，构造器异常分支局部 import os 覆盖模块导入）。python3 -m compileall、git diff --check、test_dispatch.py（9/9）、uv run --offline --no-project --with torch --with safetensors python test_bench.py（4 过，官方 1 项仅远端）均 exit 0。未部署失败候选，Stage 2 4/10 输入变更保持不动。原 8579b81e5 的 B16 前检 45/144 条有首差，exit 1。1.4B 的 LCS、两种 Floodgates 在 HumanEval #14 都为 665/750，组计算完成，3 项未通过。

## 1C 第 7/10 轮（修改前）

沿用上节六项计划和门槛。目的和步骤为去掉 model_runner.py 中覆盖模块级 os 的局部导入，验证构造器环境访问。仅这一处，不能影响原异常日志。复跑同组静态检查、CPU 用例和远端完整验收，诊断仅在独立 audit 请求运行。

- 1C 7/10 本地 ruff format/check、compileall、git diff --check、test_dispatch.py -v（9 项）和 test_bench.py -v（4 项，官方对照仅远端）均 exit 0。新旧分词目录 inputs-native-v1 与 inputs 隔离。仅 Greedy 冒烟与对齐的独立 AR 重放开启追踪，凭 rid、前缀、胜者匹配诊断，计时请求、Sampling 与正式主表不采集。

- 09:52:50 旧输入 Huginn 到最后的 fg-cost，已写本任务 pause 等待该组自然结束。两端 matched 56 of 56，监控退出码 0。Huginn 其余四个加速和对照方法严格一致，Cost 仅 GSM8K #14（330/13671）不一致。旧批次详见 stage1-8579b81e5.csv，按原始 full/job.json 与逐次 JSON 的 host、uuid、method、dataset 核对后用 report.reduce_rows 汇总，142 行，仅有完成方法，未认证。A12 / A13 均已无本任务设备和分组锁才更新 checkout。
- 1C 7/10 与 Stage 2 4/10，0126f8f63f02b7c1f3049b607cc5621811dd7d2f。本地提交、push、A12 git pull --ff-only origin loopspec-test、两机 SHA 与导入路径核验均 exit 0。A13 shell 1034937，ROOT/logs/dec14-1c7-regress.{log,exit}，$PY $D/test_dispatch.py -v、test_bench.py --official -v（9+5 过）与 sglang.__file__ 检查，exit 0。A12 shell 3851679，ROOT/logs/dec14-1c7-inputs.{log,exit}，$PY -u $D/prompts.py 及 $PY -u $D/dispatch.py audit --sha 0126f8f63f02b7c1f3049b607cc5621811dd7d2f，exit 0。36,416 条与 2K 直接逐项校验 tokenizer.json；2K 哈希不变，input-audit.csv 更新 6 个 SHA。22 组验收，120 组主表，未签发主表通行记录。
- 09:55:47 再经原持久会话启动双机 nohup setsid -f。$PY $D/dispatch.py stage1 --cycles 2160 --sha 0126f8f63f02b7c1f3049b607cc5621811dd7d2f。ROOT/logs/stage1-dec14-0955-{a12,a13}.{pid,log,exit}，A12 3853102/3853104、A13 1038323/1038325。首个共同 tick 179721337。新 SHA 重新绑定，A12 0–7 依次为 Huginn、1.4B、对齐 B4、Raven、对齐 B8、对齐 B2、2.6B、对齐 B1。UUID 见上表，同一组严禁跨版本或跨设备拼数。

## 用户修订与 NFS 实查（2026-12-14 北京时间 10:00，覆盖此前的批量和落盘计划）

- 主表仅 MATH-500、HumanEval 取 B=1/2/4/8/16。AIME25、GSM8K、MBPP、BBH、MT-Bench 均只取 B=1。后续新版 Stage 1 五档对齐也改用 2K、MATH-500、HumanEval。已派出的 AIME25 多批次仅保留为旧 Stage 1 诊断，不接受为主表或新口径对齐。
- 正式主表唯一根目录 PAPER=/homes/ruoxi07/local/lcs/data_for_paper，A12/A13 原无该目录，A12 mkdir -p 创建。两端 findmnt -T 同为 /homes，s1-ib:/data_raid5/NFS/home，nfs4，df 可用约 9.6T。inode 810451106。A12 创建探针 inode 810451112，A13 短暂负缓存后读回并写入 inode 810451115，A12 校验两份主机名和 SHA 均一致，清理本次两个唯一探针，exit 0。后续每次正式派工须检查挂载来源，拒绝本机回退。Git 小型汇总继续只走 loopspec-test。
- 0126f8f63 的 1C 7/10 远端。4 个 Greedy 全深度前检通过。2.6B MT-Bench #0 为 20.25 与 20.125，1/169，Raven MATH-500 #2 为 16.625 同分，1/171，1.4B 与 Huginn 严格全同。B1 3/912、B2 12/1206 首差在一 ULP 内；B4 6 次未找到同前缀重放，阻断。B1 ref-fixed 退出 1，reference.py:275 访问批量引擎才有的 self.last；2.6B window 退出 1，CPU 卷积调用 Inductor 找不到 g++，A12/A13 均有 /usr/bin/g++-13。两者分别属适配脚本与编译环境问题，尚未验证该窗口 CUDA 正确性。

## Stage 2 第 5/10 轮、1C 第 8/10 轮、1A 第 3/10 轮、1B 第 4/10 轮（修改前）

1. 目的。立即满足新矩阵和正式 NFS 落盘要求，修复实测前检、参考计时和编译器选择错误。Stage 2 仍限账本、干跑和测试。
2. 步骤。按 jobs(True) 生成计划与状态，调整新对齐样本；正式输出归 PAPER/<sha>，原始请求、组内日志和统计、锁、轮询、总 CSV 及报告用同一根。仅用同题同卡同排三次原始重放核对相同前缀且 AR 胜者相同的记录，所有匹配记录都须在一 ULP 内。B1 全活跃窗口使用官方整段 decode 时间。为子进程显式选现有 g++-13。
3. 范围。仅本任务 campaign.py、dispatch.py、report.py、safety.py、bench.py、reference.py、test_dispatch.py、test_bench.py、matrix-status.csv 与记录。不动参考仓库、不改解码精度和算法、不装系统软件。
4. 标准。4×2 个模型模式各有 15 组，共 120 组 660 方法点；MATH-500 B16 有 31 个整批和 4 条尾批，AIME25 无多批；正式路径逃逸、挂载漂移、跨卡、无门禁均拒绝。B1 多循环不越界，计时与验收要求不变，窗口须真实 CUDA 通过。
5. 风险。旧计划串入主表，NFS 负缓存与并发汇总覆盖，批量调度抖动改变 AR 胜者，编译器路径不一致。按 SHA 隔离、共享锁、原子替换、严格保留每次原始观测，诊断无匹配时不放行。
6. 验证。ruff、compileall、test_dispatch.py、test_bench.py，生成账本再全量核对；远端在新 SHA 执行双机路径预检、CPU 回归和 Stage 1 实测，未签发通行记录前无主表 GPU 任务。

- 1A 3/10、1B 4/10、1C 8/10、2 5/10，本地 ruff、compileall、dispatch.py matrix、git diff --check、test_dispatch.py -v（10/10）、test_bench.py -v（5 项通过，官方用例仅在远端跑）均 exit 0。独立逐行校验 MATH-500、HumanEval 分别 40 组，其他 5 集各 8 组；共 120 组、660 方法点、32 个批量行由 AIME25 改为 MATH-500。账本 SHA256 f976693c07b1789c21772e74cfd9cc4994eb548d0cd50d1fe248b56719395e39。

### 2026-12-14 10:06 新矩阵部署

- 提交 606b1a2be77d4ae095f49c7c5fd0e6a349d267fc 已推 origin/loopspec-test。为保留上版在途任务的实际环境，10:04:30 旧队列写 pause（停止继续派发，已认领组自然结束）。另在共享 NFS 创建干净的单分支 checkout /homes/ruoxi07/repo/sglang-fg-01a26ffa-paper。A12 PID 3871901，ROOT/logs/dec14-paper-git.log，git clone --single-branch --branch loopspec-test --depth=1 --filter=blob:none 与 git pull --ff-only origin loopspec-test 均 exit 0。pull 时同分支多出另一任务的训练记录，实际部署、本地和 origin 同为 d128e16d87bd25fa17dcdc8677e8abfaaccf647a。两机 git diff --quiet 606b1a2be HEAD -- python/sglang/srt "$D" 均 0，分支和状态、sglang.__file__ 为新 checkout，未改训练目录。
- A12 3873536，ROOT/logs/dec14-1c8-a12.log，$PY $D/dispatch.py paper-check --sha d128e16d87bd25fa17dcdc8677e8abfaaccf647a、sha256sum、test_dispatch.py -v 10 项、test_bench.py --official -v 6 项均通过，exit 0。A13 1083081，ROOT/logs/dec14-1c8-a13.log，dispatch.py audit、CXX=/usr/bin/g++-13 test_hybrid.py --checkpoint /homes/ruoxi07/models/Ouro-2.6B-Thinking-DFlash2，exit 0。10 个实权重卷积和 16 路候选 CPU 编译运行通过。
- A12 生成 /homes/ruoxi07/local/lcs/data_for_paper/d128e16d87bd25fa17dcdc8677e8abfaaccf647a/{matrix-status.csv,RESULTS.md}，仅 120 组计划和未开跑说明。A13 初次目录负缓存失效后重新读回。两主机和 Git 账本 SHA256 均为 f976693c07b1789c21772e74cfd9cc4994eb548d0cd50d1fe248b56719395e39，A13 cmp exit 0，两机报告 SHA256 为 010b8e325918b12ad01443445af575110bb4f6e61be9c64082416efd93ae7dc5。主表未来在对应受审 SHA 下写入 <group>/{binding.json,full,tail,summary.csv,result.json} 和顶层 summary.csv、matrix-status.csv、RESULTS.md、approval.json 以及监控、锁、配对快照和 worker 日志。主表终端日志也定向到该目录。其他 SHA 的结果不得混入。Stage 1 仍写 ROOT/stage1，不冒充主表。
- 10:06:08 两机复用原 PTY，$PY $D/dispatch.py stage1 --cycles 2160 --sha d128e16d87bd25fa17dcdc8677e8abfaaccf647a，ROOT/logs/stage1-dec14-1006-{a12,a13}.{pid,log,exit}。A12 3874236/3874238，A13 1084777/1084787。首个共同 tick 179721399（10:06:30）。两版共用设备锁。6 个新组已绑定 A12，0/1/3/4 对应 1.4B、2.6B、Raven、Huginn，6/7 为 2.6B 的 2K、MATH-500、HumanEval B1/B2。2 和 5 的旧组收尾后才可使用这两张卡。未在 A13 使用非空卡。

- 0126f8f63 两监控在 pause 后等在途组结束，A12 matched 52/53、A13 52/54，exit 0；监控成功和验收成功分开。A12 1.4B Greedy、Sampling，Huginn Greedy 无问题；Raven 的 LoopSpec、LCS 各 2/170 个首差，MATH-500 #2 及 MT-Bench #22 均为 AR 精确同分，按当前上限不通过。B4/8/16 原始一一对应重放分别 6/2/5 处未解释。A12 GPU-77884f42-7b1e-cd9f-5040-d63776da5190 的 B2 旧配对组有完整 8 方法结果，唯一两项门禁失败是 2K LCSH 接受长度与吞吐不及 LCS。该 2K 样本五档 93 行共 11,904 个 AR 输出全部为 EOS 2。经变量、UUID 和计数核验，stage1-0126f8f63.csv 导出 230 个已完成方法和数据集组合（含未通过与未审阅），三次中位数与总量口径分列，详见 RESULTS.md。旧组均不带入新对齐门禁或主表。

## 1A 第 4/10 轮（修改前，独立的 Ouro 预填充差分诊断）

- d128e16d8 的窗口测试 A12-1，full/window/*.exit.json exit 0，10 个卷积、候选选择器及 1/2047/2048/2057/4096 上下文 CUDA 对照通过。新版 Greedy 的 fg-plain 和 AR 全深度前检，四模型通过，2.6B 的 B1 0/1152、B2 8/1725（精确同分）、B4 15/3744（至多一 ULP）。B8 MATH-500 第 4 行的输出 #26 为 2026/359，AR 重放 gap 为 .25/.125/.125，ULP=.125，3 次最坏值不通过。B1 ref-fixed 九个结果的 live 与 whole 均一致，越界已修复。B1 HumanEval 的官方与移植版前 18 个完整同前缀周期都接受 36/144，#55 原始 logits 同分后分叉，全段接受率差为 7.88pp，超出 5pp。B2/B4 Fixed 逐行输出相同。两个当前失败均保留。
1. 目的。检验 B8 全深度分叉是否与预填充的 RMSNorm、RoPE 中间乘积 BF16 舍入有关。
2. 步骤。在同一个满深度离线引擎中，按组切换原融合预填充与常规 BF16 预填充。重新同 UUID 生成 SGLang AR 与独立 top8 重放，用相同提示、目标权重、图和预算测两路。仅预填充变动，推理仍走非严格高速 CUDA Graph 和普通 GEMM。
3. 范围。speculative/floodgates/{ouro,gemm}.py 和本目录 probe_prefill.py。默认策略保持原样，不替换正在跑的 d128e16d8，不更新其 checkout。
4. 标准。保持原首差、停止和一致性门槛。B8 三个数据集完整前检，不以一个 token 的改善推断全量或官方提速。诊断不得签发 Stage 1 验收。
5. 风险。新舍入可能改善个别位置却损害其他行、改变预填充耗时。保留每次请求和两路结果，记录全体首差及最坏证据。只在新 SHA 独立目录运行，不拼接旧版分数。
6. 验证。ruff、compileall、test_floodgates.py、本地 diff。已退役旧监控的专用 checkout 经 pull --ff-only 后只做实验。用现有双机快照与物理 UUID 锁复查空卡，执行 probe_prefill.py，保存完整预检、启动和退出日志。

本轮因用户纠正架构而终止，已撤回两处未提交的离线诊断改动。未验证、无退出码，保留 4/10。此前 fg-plain、fg-fixed、fg-cost 全部离线测量及相关结论作废。旧 SHA 目录与 CSV 仅供追溯。12 月 14 日 10:20 北京时间暂停 d128e16d8 的派发。逐一核实用户、命令、父进程、SHA、UUID 及锁后，对 A12 本任务四个旧 align 和两个旧 fg 子任务发出 SIGINT。10:23:37 无对齐锁，仅剩 Ouro-2.6B 标准服务冒烟收尾。两台独立 dry 监控 PID 3904020、1159617，每十秒联查，A12 空闲 0、2–7，A13 无合格卡。

## 原生服务重构计划（修改前，1A 5/10，1C 9/10，Stage 2 脚本 6/10）

1. 目的。按用户最新决定，全部 SGLang 方法共用 Scheduler、原生目标和 /generate 流式时间。删除旧静态执行器、重复目标加载、私有 KV，以及重复字母压力输入。
2. 步骤。注册 FLOODGATES，校验目标与草稿包、Fixed/Cost 参数。实现 BaseSpecWorker，共用循环预填充、目标模型及池，单次双向 [y,MASK×k] 草拟只叠加 LoRA，按生存概率和本卡耗时分配 packed 验证预算，完整 4/32 圈验证。图内执行 Greedy 或 p/q 接受和正残差抽样，仅发布已物化前缀，交给 Scheduler 停止、回收。更新同卡配对、输入版本与报告。
3. 范围。spec_info、spec_registry、server_args 的 arg_groups 字段和钩子、recurrent_runner、tokenizer_manager、spec_utils、speculative/floodgates/ 及必要的原生注意力接口。本目录 prompts、bench、campaign、dispatch、report 和对应测试。保留 MATH-500、HumanEval 多 batch，其他五集仅 B1，正式目录 /homes/ruoxi07/local/lcs/data_for_paper。官方与 LCS 仓库只读。
4. 标准。只有同机同 UUID、同输入的 http-stream 对 SGLang AR 计算提速。官方只作算法及诊断对照，B>1 Sampling 和 B1 Cost Sampling 标注扩展来源。记录接受率、长度、周期、draft/verify 毫秒。比较 Fixed 与 Cost 的接受率和长度，服务吞吐需有相对 AR 的实测收益。相同停止与已复现相同 AR 前缀上的精确同分单列豁免，非零近并列最多 1 BF16 ULP 且不超过可比位置 1%。LCSH 原有长度和吞吐双门槛、采样分布检验保留。
5. 风险。层和逻辑深度映射、同一页的读写顺序、ragged 尾部越界、请求间污染、EOS 截断、图间暂存、混合批次与服务计时失真。拒绝旧时钟、旧输入、未匹配模型、跨卡及静默回退。
6. 验证。本地 ruff、compileall、test_floodgates.py、test_bench.py、test_dispatch.py 和矩阵核对。loopspec-test 提交推送，X5 长连接经干净 checkout pull --ff-only，检查实际导入、双机 GPU/进程/端口/内存和 UUID 锁。标准 BF16 快速模式，四模型七集 Greedy 与 Sampling 冒烟、统计检验、Ouro-2.6B 的 e38 真实 2048 token（SHA256 47df8be5bd52db10f68483980e22019a989fe32a9d260bc726e05ef790c0ec40）、MATH-500、HumanEval，B=1/2/4/8/16。全项复核前不签发 Stage 2。

- 1A 5/10、1C 9/10、Stage 2 脚本 6/10，本地候选删除独立执行器、手写目标与私有 KV。spec_info 工厂返回 BaseSpecWorker，ServerArgs 从 Spec 字段构建，Scheduler 和 ModelRunner 拥有循环预填充与目标验证模块。适配器仅载入 drafter.pt，双向草拟只读最终圈前缀，Triton 按 timeline.maps 与请求页表取址。验证仅计算 B+预算个位置，图内按原始接受前缀与停止截断发布，拒绝槽归还原分配器。Fixed 一次整批读回，Cost 另读调度标量。按请求输出实际 CUDA 事件并在整批去重。服务测速使用 /generate，官方仅供核对。服务相对 AR 的整批吞吐中位数比须大于 1，接受率偏差 5 个百分点、长度相对偏差 5% 以外列为待复核。基线改为同一 SGLang AR 的独立非计时全深度日志重放。
- uvx --offline ruff format --isolated exit 0。ruff check --isolated --select F,E9 首次 exit 1，字段文件 A[类型, 帮助字符串] 被 F722 当成类型前向引用，HEAD 原文件也有 34 处，候选 35 处。未改候选，只对 fields/spec.py 排除此规则后 exit 0，保留远端 ServerArgs 构造与 CLI 实测。compileall、git diff --check、test_dispatch.py -v（10 通过）、dispatch.py matrix（120 组无变化）、uv run --offline --no-project --with torch --with safetensors python test_floodgates.py -v（7 通过）、test_bench.py -v（6 通过、官方一项留远端）均 exit 0。双机旧 watcher 均 exit 0，无旧 GPU 锁。GPU 结果待验。

### 原生服务运行与验收证据

- 1A 5/10、1C 9/10、2 6/10，c8be1dd5573dcea0aec9f53232aa09a5c2de8e1d，本地 commit、push origin HEAD:refs/heads/loopspec-test、ls-remote 和 A12 共享独立干净 checkout /homes/ruoxi07/repo/sglang-fg-01a26ffa 的 git pull --ff-only origin loopspec-test 均 exit 0。两机复用 X5 连接，A12 / A13 确认分支和同一提交，实际导入为该路径的 python/sglang/__init__.py。未触碰正式分支。使用旧记录的 PY 环境和 CXX=/usr/bin/g++-13。
- A12 的 check_assets.py 核对四模型与适配器键数 343、679、69、117（Ouro-1.4B、2.6B、Huginn、Raven）。Worker 继承、注册、ServerArgs 字段断言、test_bench.py、test_floodgates.py、test_dispatch.py、sglang.launch_server --help 均 exit 0，CLI 包含 FLOODGATES 及 --floodgates-schedule {fixed,cost}，日志 ROOT/logs/prep-c8be1dd55-a12.{log,help,exit}。test_bench.py --official -v 7 项含官方算子全部通过，exit 0，ROOT/logs/native-reference-c8be1dd55.log。
- prompts.py 生成全新 inputs-native-v2，原始模板与 e38 校验一致。四条轨迹的不同 token 数分别为 278、313、273、255。ROOT/logs/inputs-c8be1dd55.log 与 audit-c8be1dd55-{a12,a13}.log，构建、dispatch.py audit --sha 及 paper-check 均 exit 0，36,416 条标准输入，另 4×2048，22 组验收，120 组主表。正式共享目录 /homes/ruoxi07/local/lcs/data_for_paper/c8be1dd5573dcea0aec9f53232aa09a5c2de8e1d 只有计划。
- 12 月 14 日 10:38 北京时间，两台 dispatch.py stage1 --cycles 2160 --sha c8be1dd5573dcea0aec9f53232aa09a5c2de8e1d，PID 3927970 / 1229867，ROOT/logs/native-c8be1dd55-{a12,a13}.log。首轮共同快照 179721590，A12 八卡各领一组，四模型 Greedy B1 冒烟和 2.6B B1/2/4/8 Greedy 对齐。A13 无合格空卡。SHA 目录 ROOT/stage1/c8be1dd5573dcea0aec9f53232aa09a5c2de8e1d 含绑定、逐次证据、日志和原始 JSON。旧监控停派、退出后不再使用旧分数。
- 另用新版 audit_greedy 只读复核 d128e16d8 的既有原生服务 Greedy 冒烟。Raven 的 LoopSpec、LCS 均为 2/170 精确同分，非零各 0。1.4B 的 LCS 为 1/183 精确同分。2.6B 的 LCS、Pure DFlash2、LCSH 各有 1/171 精确同分，LoopSpec 为 1/180 非零近并列，命中 1 ULP 限制。所有停止匹配。只证明新豁免的判定方式，不混入新提交的验收。

### 1A 5/10 运行结果与 6/10 修改前计划

- c8be1dd55 在 A12 上全深度 AR 的四组 Greedy 冒烟和 B1/2/4/8 对齐前检均通过。Huginn、1.4B、Raven 的 fg-fixed 启动均 exit 1，原始日志位于该 SHA 下 smoke__*__greedy/full/fg-fixed/server-*.log。在 arg_groups/boundary_reduction.py:81 解析适配器目录时抛出 ValueError: Unrecognized model，未进入推理。对应版本暂停新派工，原有 AR 与官方读数仅作诊断，双机独立监控继续。1C 9/10 与主表脚本 6/10 无改动，GPU 验收未通过。
1. 目的。修复只有适配器的原生算法启动配置，避免对它调用 HF AutoConfig。
2. 步骤。FLOODGATES 沿用 target 的 boundary_reduction，保留 args.json、drafter.pt 严格验证，保留其他算法的独立草稿模型解析。
3. 范围。arg_groups/boundary_reduction.py 和 test/registered/unit/test_model_overrides.py，不改服务时钟、输入、指标、worker 计算或其他基线。
4. 标准。自动推断时不读取适配器的自有 HF 配置，EAGLE 的模型推断保持独立。四模型能经服务启动并进入真实请求。
5. 风险。通用参数路径影响其他算法，限定判断条件并跑已有回归。未结束任务使用旧 checkout，不跨 SHA 计分。
6. 验证。compileall、ruff、diff，提交拉取后执行 TestBoundaryReductionDefaults 及 dispatch.py audit，双机监控与原生 Greedy / Sampling 复验，门槛沿用上轮。

- 2.6B 的 fg-fixed 同样在启动配置处退出 1。1A 6/10 compileall、git diff --check exit 0。ruff --select F,E9 exit 1，原始 test_model_overrides.py 同样 4 处（字段帮助文本 F722、未使用 flags 三处 F841），无新增，不清理无关测试。

### 1A 6/10 服务实测（1C 9/10，主表脚本 6/10 未变）

- 提交 621f004f12682c3a3c1097e56f3cc3d6911bbff9。commit、push、ls-remote、共享干净 checkout /homes/ruoxi07/repo/sglang-fg-01a26ffa-paper 的 pull --ff-only，A12/A13 dispatch.py audit --sha 和 A12 paper-check 均 exit 0。两机导入 /homes/ruoxi07/repo/sglang-fg-01a26ffa-paper/python/sglang/__init__.py，正式 NFS 目录仍只有计划。原生服务证据位于 ROOT/stage1/621f004f12682c3a3c1097e56f3cc3d6911bbff9，下文简写 W。
- PY test/registered/unit/test_model_overrides.py TestBoundaryReductionDefaults -v 首次 exit 1，测试框架取空 CUDA_VISIBLE_DEVICES 的首字符触发 IndexError。保持候选不变，限定不可见设备编号 99 进行纯 CPU 回归，3 项全通过 exit 0。两个日志为 ROOT/logs/native-config-{,cpu-}621f004f1.log。部分测试服务完成正常退出时，NFS 临时目录清理报 Errno 39，未删除共享临时目录，单项须有完整结果和 bench 退出码 0 才采纳。
- 10:44 新双机 dispatch.py stage1 --cycles 2160 --sha 621f004f12682c3a3c1097e56f3cc3d6911bbff9 PID 3940038、1256887，ROOT/logs/native-621f004f1-{a12,a13}.log。切换时的独立只读 dry 因停止时两机快照数量不一致 A13 exit 1，A12 exit 0。新派工有自己的成对快照，逐次验证两机匹配后才可领卡。上轮 watcher 已停派，原锁自然释放。A12 新版承接 8 组。A13 仍无合格卡。
- 10:50 四个模型的 ar、fg-fixed 冒烟 bench exit 0，均为七集合计 8 请求（MT-Bench 两轮），服务 /generate，CUDA Graph。Ouro-2.6B 的窗口验证 exit 0。A12 的 Ouro-2.6B 记录原生池 48 个物理层、192 个逻辑层，Huginn/Raven 使用同一模型的 pre/core/post。实测全批吞吐为整合窗口 token 总数除以窗口总秒数。原始接受数先于 EOS 和长度截断，表中接受长度按截断后的解码 token 计。
- 10:54 同一 W，Cost 也完成四模型七集 Greedy 短样本，Fixed、Cost 合计八个方法点各 8 请求，audit_greedy 均无未解决问题。首次轻量快照共 43 行，见 stage1-native-621f004f1.csv 与 RESULTS.md。W/align__Ouro-2.6B-Thinking__2K-MATH-500-HumanEval__{1,2,4}__greedy/full/ 实测 Fixed 已落盘。B1 的 2K 为 5.32 倍，长度与官方 6.68 一致，MATH-500 长度有 7.4% 偏差。B2 首差两次 AR 胜者不能复现，重放虽为精确同分，缺少计时请求原始证据，暂不豁免。上述诊断不签发 Stage 2。

## 1C 第 9 轮观察及第 10/10 轮计划（修改前）

- 621f004f1 的 B2 HumanEval，full/ar/2-0-{1,2}.json 第 2 行位置 43 的计时胜者是 4420。独立重放三次均为 378，原前缀到 42 相同，重放两词均 22.375，无法证明当时 AR 同分。W 下 ar/ 和 fg-fixed/ 均生成原始结果、进程 exit 0，验收未通过。B1 HumanEval Cost，目标原生与参考首差在索引 55，重放一致的 AR 赢家 1138 与 1836 精确同分，之后 37 对 32 轮。B1 单题反复三次导致个别分叉影响整组长度偏差。旧 W 继续按原始程序跑完已有配对，保留所有不利观测，结果不能跨提交合并。
1. 目的。计时请求自身的 AR logits 用于证明间隔，保留额外全深度重放检查，并让每个 B 的代表集覆盖同一批真实问题。
2. 步骤。仅在 Stage 1 Greedy AR 启动诊断时标记请求。采样后在设备上异步暂存该次的原始 logits 和 winner，首个独立重放时再做 top8 和主机落盘。验证 rid、逐 token winner、停止与输入，直接使用带证据的计时 AR 作裁判，独立重放也作为一项被比较的生成。计时外保留不记录原始 logits 的原生 AR 控制窗口。每个 B 的 MATH-500 与 HumanEval 均包含原首批并扩至固定前 16 条，2K 覆盖四条真实前缀，B 大于 4 循环排满。每个 batch 保留 3 次重复。
3. 范围。model_executor/model_runner.py 的默认关闭诊断分支、bench.py、campaign.py、report.py、test_bench.py、test_dispatch.py。仅变更 Stage 1 诊断及代表集，正式矩阵、Stage 2 路径、架构、模型和解码模式不变。1A 仍 6/10，1B 4/10，Stage 2 脚本 6/10。
4. 标准。所有计时行的原始证据必须与 HTTP 请求逐 token 对应。保持直接 AR 最大值、停止、1 ULP 和 1% 的界限，精确同分单列，缺失、错行或超标阻断。保留两种调度对官方的接受长度与接受率、同卡服务加速、LCSH 和分布检验。原有测量均保留在原 SHA 下。
5. 风险。复制设备数据增加时延与显存，须限制在一批，计时内禁止 D2H、额外同步和文件操作，并输出无标记控制的耗时。更多样本和 CUDA Graph 校准增加卡时。版本切换使用空闲 checkout 和独立目录，不动训练进程。
6. 验证。ruff、compileall、test_bench.py、test_dispatch.py、git diff --check，新增精确同分、错配、停止和批量覆盖回归。经 loopspec-test push/pull，在 A12/A13 核验导入、输入、官方算子和同卡短样本、代表集及统计检验。若 10/10 仍不达标则停止修改 1C 并报告，不自动晋升或签发主表。

### 1C 10/10 本地检查

- 在本地运行 uvx --offline ruff format --isolated（仅上述 5 个实验文件）exit 0。uvx --offline ruff check --isolated --select F,E9 覆盖上述文件与 model_runner.py，exit 1，唯一一处 test_dispatch.py:242 的 F402，测试内 for key 局部变量遮蔽模块导入，不在该测试中使用导入的同名函数。保留原候选，不以第 11 轮修改消除告警。
- 原候选继续运行 python3 -m compileall -q、git diff --check、python3 test_dispatch.py -v（11 项通过）、uv run --offline --no-project --with torch --with safetensors python test_bench.py -v（7 项通过，官方用例待远端），各 exit 0。测试覆盖按 rid 拆分交错计时行、重复与外来请求、真同分、计时证据错位、独立 AR 失败阻断、16 题覆盖和控制窗口。此处不代表 GPU 验收通过。

### 1C 10/10 远端同步与原始计时证据

- 候选 394d5b2d76b8a6f022b989d6d893c71bb88460a8，1A、1B、Stage 2 脚本未改。git commit、push origin HEAD:refs/heads/loopspec-test、ls-remote 均 exit 0。原有 c8be1dd55 监控已退出，工作树干净且无活动组锁，A12 在 /homes/ruoxi07/repo/sglang-fg-01a26ffa 执行 git pull --ff-only origin loopspec-test，exit 0。A13 同一共享 checkout 核实 HEAD。A12、A13 dispatch.py audit --sha 394d5b2d76b8a6f022b989d6d893c71bb88460a8 均 exit 0，输入 36416 行和 4 条 2048 前缀。A12 的 test_bench.py --official -v 全部 8 项通过，paper-check 仅写入正式目录下该 SHA 的计划，两者均 exit 0。日志在 ROOT/logs/{audit-394d5b2d7-a12,audit-394d5b2d7-a13,official-394d5b2d7,paper-394d5b2d7}.log。
- 11:04:11 北京时间，A12 PID 3977793、A13 PID 1360382 后台执行 dispatch.py stage1 --cycles 2160 --sha 394d5b2d76b8a6f022b989d6d893c71bb88460a8，启动 exit 0，实际监控中。ROOT/logs/native-394d5b2d7-{a12,a13}.log，ROOT/stage1/394d5b2d76b8a6f022b989d6d893c71bb88460a8 下保存每次快照与任务原始记录。新双机快照匹配并派工后，11:04:38 在 621f004f1 目录设置 pause 停派，已领组保留同卡执行至收尾。两版本共享物理 UUID 互斥锁，checkout 与结果分离。
- 11:06 A12 新版原始 AR Greedy 短样本 3 组共 24 行，逐行 assert rid、原始 top8 最大值及 winner、输出一致，Ouro-2.6B 192、Ouro-1.4B 192、Huginn 170 个 token。计时/无记录控制吞吐比中位数依次 0.996、0.995、1.000。A12 /homes/ruoxi07/models 未发现 Ouro-1.4B-Thinking-DFlash2，不替换权重。
- 另存旧版 621f004f1 的 112 行方法级摘要，四模型短样本 Fixed Sampling 均已获得服务输出，B=8 Greedy Fixed/Cost 各 3 个代表集已出，B=4 Cost 真实 2K 与官方接受长度和接受率差距仍超复核线。B=4 HumanEval LCS 重放有 2 处 2 ULP。不能以单项提速宣告验收通过。

### 1A 6/10、1B 4/10、1C 10/10 配对进度，11:23 北京时间

- 394d5b2d7，Stage 1 已完成 5/22 组，四模型 Greedy 和 1.4B Sampling 的七集短样本各组无未决项。逐数据集 summary.csv 取回 189 行，SHA256 fdcb4153cc7a202eb0d0a70de54ce3e8d218ac3e11f22f6f9d555d25ee31b7db。只读校验哈希、分组 GPU、时钟、输入摘要和长度定义 exit 0。另存 32 行按方法完成的轻量汇总。计时吞吐控制比范围只描述已核对样本，未作修正系数。
- 本轮四模型短样本原始 AR 共 746 个 token。Raven 的 LoopSpec 和 LCS 各 2/170 精确同分，非零 0，停止一致，分别通过。B=2、4 的全深度 AR 独立重放与原始计时比较，分别 2 个同分和 5 个非零近并列 / 13,286 位置、9 个同分和 4 个非零近并列 / 12,736 位置，bench exit 0。代表集目录 align__Ouro-2.6B-Thinking__2K-MATH-500-HumanEval__2__greedy/full/ar，10-0-0.json 第 2 行位置 43 计时请求中 4420、378 为 22.5、22.375，重放 22.375、22.375。按计时证据计 1 ULP。5-0-1.json 第 2 行位置 58 的 1048、11495 均为 20.75，计精确同分。
- 旧 621f004f1 两机监控退出码 0，匹配快照 A12 122/122、A13 122/124。实际完成 13 个组，8 个短样本组均通过。5 个 Greedy 对齐组各有未决项，未签发主表。最终全方法摘要 149 行。B16 UUID GPU-25a02b46-4353-43fa-acf3-62bedbd98cb6 的 Fixed 和 Cost 三项均未超接受统计与首差界限。LCSH 在 B=8 MATH-500 和 B=16 两项短输入的整批中位吞吐低于 LCS。B=8 MATH-500 首批 LCSH 行结束事件数为 33、27、29、27、42、33、25、34，最长行解码 1382 ms，活跃行吞吐约 1006 对 844 tok/s，整批仅 736 对 789 tok/s。保留整批门槛不变。B=8 和 B=16 的新版复核仍需完成，尚无结论。
- 只读分解 621f004f1 的 2K 计时。B8 Fixed 单周期未截断 HTTP 为 144.39 ms，CUDA 草拟+验证 48.37 ms，各行首 token 间隔折算 96.73 ms。B16 分别为 288.53、64.84、229.86 ms。区间有重叠。不能把 prefill 交错或等待尾行的时间直接归为验证算子耗时。

### 1C 10/10 结论与新约束

- 394d5b2d7 的 B=4 Fixed，候选和参考各有两次 2 ULP 首差。A12 GPU-5a664f81-ad65-8947-c6c2-cbb7b4b50d4e，原始计时 AR 已核实。服务 MATH-500 样本索引 15（4-0-0.json、4-0-1.json 行 3）位置 34，35457 与 288 的分数分别 21.875、21.625。官方 MATH-500 索引 6（2-0-1.json 行 2）位置 34，1303 与 253 为 23.0、22.75。官方 HumanEval 索引 5（6-0-1.json 行 1）位置 77，7964 与 354 为 25.0、24.75。均为 0.25，ULP 为 0.125。原生 27/10952、官方 26/10025 非豁免首差虽低于 1%，仍因间隔超限阻断。原生与官方 B=2 Fixed 均在界限内。建议排查短上下文验证的 QK 和 PV 归约次序、批量 GEMM 和独立参考分叉。原 10 轮内未签发主表。
- 用户取消所有额外长前缀后，11:29:54 北京时间暂停该 SHA 新派工。11:30:13 两台 dispatch.py dry --cycles 2160 --sha 394d5b2d76b8a6f022b989d6d893c71bb88460a8，PID 4055673、1452086，仅成对轮询，日志 ROOT/logs/cohort-change-394d5b2d7-{a12,a13}.log。首次停止检查因未导出 shell 变量 H 提前退出，未发送信号。复核用户、任务、父进程、锁、命令、SHA、UUID 和 cwd 后，仅 pidfd SIGINT A12 该版本含废弃前缀的 4 个 align 子进程 4052113、4053974、4051093、4056403，命令 exit 0。对应任务按取消记失败，不采纳残缺组。未停止真实七集冒烟、分布检验、训练或其他任务。此前结果仅作历史追溯。
- 用户原话“本窗口不再限制预算”。本窗口后续累计计轮，保留所有历史计数，不改变正确性和效率门槛。

## 1C 第 11 轮计划（修改前，用户已取消本窗口轮数上限）

1. 目的。整个 Stage 1 只使用主表七集，彻底删除额外合成与真实 2048 前缀的构建、调度、加载和验收。
2. 步骤。隔离新的冻结目录，白名单限制输入、绑定和启动。仅 MATH-500、HumanEval 分五档使用前 16 题，冒烟七集 B1，分布检验仍用 GSM8K B1。删除额外窗口冒烟任务和旧压测模块依赖。官方单行校准用当前最长真实请求。独立算子单元测试仅以小张量验证窗口边界，不接入调度。生产 DFlash2 的滑动窗口、模型维度及 MT-Bench 上下文容量不变。
3. 范围。本任务 prompts.py、campaign.py、dispatch.py、bench.py、reference.py、report.py、test_dispatch.py、test_hybrid.py 及轻量记录。不改目标模型、算法和只读官方代码。
4. 标准。输入仅 4×7 份数据及各自契约，旧混合计划不能提交。Stage 1 仍 22 组，主表仍 120 组和 660 个方法点，来源、提示、同卡和准确性门槛不变。
5. 风险。旧缓存或混合任务误入，新最大长度改变校准耗时。按 SHA 隔离，逐份核对输入哈希，分开保留历史。不同 SHA 不拼表。
6. 验证。ruff、compileall、test_dispatch.py、test_bench.py、git diff --check，核对服务启动参数、矩阵、方法和输入。提交推送 loopspec-test 后共享空闲 checkout pull --ff-only，重建输入，两机 audit 和 A12 官方算子测试，恢复原生服务短样本及配对。

### 第 11 轮本地验证

- uvx --offline ruff format --isolated、ruff check --isolated --select F,E9、python3 -m compileall -q、git diff --check 均 exit 0。test_dispatch.py -v 12 项通过，含额外数据集拦截与真实样本覆盖，上一轮测试变量 F402 已修复。uv 离线环境 torch、safetensors 下 test_bench.py -v 7 项通过、跳过 1 个待远端的官方用例，test_hybrid.py CPU 通过，均 exit 0。dispatch.py matrix 重新生成与 git diff --exit-code 均 exit 0，主表 120 组未变化。
- 生产模型宽度和滑动窗口未修改。MT-Bench 留出的第二轮容量没有添加任何测试输入。输入和调度脚本不再引用历史长输入工具。输入改用 ROOT/inputs-paper-v3，不删除旧 SHA 或旧数据。

### 1C 第 11 轮远端验证与派工

- 实验提交 3466201c6b0a5ed9eaee4e1a11bb4a16f7c2918e。git commit、push、ls-remote、A12 共享空闲 checkout /homes/ruoxi07/repo/sglang-fg-01a26ffa-paper 的 pull --ff-only origin loopspec-test 均 exit 0。A13 核实同一 HEAD。A12 离线 prompts.py、两机 dispatch.py audit、A12 paper-check 和 test_bench.py --official -v（8 项）均 exit 0。ROOT/logs 下 inputs-3466201c6、audit-3466201c6-{a12,a13}、official-3466201c6、paper-3466201c6 各有 .log 和 .exit。正式路径仍仅计划。
- ROOT/inputs-paper-v3 为独立七集目录。逐模型验证只有契约和 7 份数据。28/28 份 SHA256 与原冻结输入及 input-audit.csv 均相同，总计 36416 行。检查所有 22 个计划，10 个 align 的输入均为 MATH-500 和 HumanEval 各前 16 题，最长 423 token。七种方法抽取在上版运行过的 29 种实际服务组合，给定相同模型、端口、上下文、B 时 launch_server 命令逐参数一致，exit 0。
- 11:35:35、11:35:55 A12 PID 4065038、A13 PID 1472232 执行 dispatch.py stage1 --cycles 2160 --sha 3466201c6b0a5ed9eaee4e1a11bb4a16f7c2918e，ROOT/logs/native-3466201c6-{a12,a13}.log。A13 第一次启动检查时审计未完成，未启动进程，退出 1；审计完成后再启动 exit 0。新控制器配对成功后停掉旧只读 dry，dry A12 匹配 37/38 exit 0、A13 37/41 exit 1（启停错位），两机新监控继续每 10 秒成对观测。11:36 新版首批 6 个组清单检查 exit 0，另有旧版两个仅真实数据的分布检验收尾。
- 11:44，ROOT/stage1/3466201c6b0a5ed9eaee4e1a11bb4a16f7c2918e 下 4 个模型的 AR 和两种原生 Floodgates 七集 Greedy 各 8 请求，bench 均 exit 0。首差均在原门槛内。A12 GPU-5a664f81 与 GPU-25a02b46 在切换方法后被其他计算进程占用，两个 Ouro 的 LoopSpec 启动前检查退出 1，未启动服务。dispatch.py stage1 --sha 同提交 --retry 对应两个组 exit 0，日志 ROOT/logs/retry-3466201c6-{1.4B,2.6B}-1797219839.log。保持原主机、UUID 和已完成数据，等待原卡，不终止其他任务。
- 前版 394d5b2d7 的纯 GSM8K B1 检验独立留存。Huginn 全方法通过，1.4B 的 LoopSpec、Fixed、Cost 在 token7 的 p=0.0005，LCS p=0.906。位置 0 至 5 序列完全一致，索引 6 的 AR 128 次中 39 次出现 378，LCS 35 次，LoopSpec、Fixed、Cost 均为 0，后三者 38615 分别 38、43、43 次。原始 Greedy AR 两词均为 19.75。不能用 Greedy 同分豁免 Sampling 分布检验，仍需核查各服务当时的候选概率。四个主动取消的混合组子进程 4051093、4052113、4053974、4056403 对应 exit 1、1、1、-2。

## 1C 第 12 轮（本窗口解除上限，累计 12） 1.4B Sampling 分歧取证

1. 目的。定位 GSM8K 首条真实请求第 7 个输出位置的核采样支持集差异，保留 Sampling 分布检验与 Greedy 双门槛。
2. 步骤。单独派工 B1、T=1、top_p=0.7，先跑全深度 AR，再在同一 UUID 运行 LoopSpec、LCS、Fixed、Cost。逐步核对共同前缀的原始目标 logits、截断前后概率与实际输出，标清重算或直接读取。
3. 范围。实验 campaign.py、dispatch.py、bench.py、测试，SRT model_executor/model_runner.py 与 speculative 下 nucleus_audit.py、loopspec/sampling.py、lcs_info.py、lcs_worker.py 及 floodgates 的可选诊断开关。正常服务关闭取证，保留当前 3466201c6 的双机调度及数据。
4. 标准。仅一个额外诊断组，五方法同卡、同输入、同停止条件，能还原第 7 步目标分布及前缀。不得用于性能、验收、正式主表，标准计划仍 22 和 120 组。
5. 风险。分数读回和图内备份增加资源消耗，需按请求隔离并在图外落盘。首轮实际输出可能提前分歧。不能由 Greedy 同分直接推断 Sampling 通过。
6. 验证。离线 Ruff、compileall、test_dispatch.py、test_bench.py、matrix 无漂移；仅在旧任务退出且工作区干净时用 Git 同步空闲 checkout。A12/A13 通过 X5 运行 dispatch.py audit、nucleus --sha 本轮提交，走现有双机预检、物理锁和 /generate。按时间记录退出码、同卡证据与差异。不得引入额外定长输入或降速模式。

- 11:50 A12 3466201c6 的 Greedy B2 已完成 AR、官方 Fixed；原生 Fixed 捕获图时另一 PID 4092819 占用 11.19 GiB，OOM 退出 1。未处理其进程。dispatch.py stage1 --retry 该组 exit 0（ROOT/logs/retry-3466201c6-align-b2-1797220237），等待原卡 GPU-70859fd0，不移动配对。11:53 四模型 Greedy 冒烟均已完成，4/22 组通过。旧版 394d5b2d7 两端监控均 exit 0，旧版仅真实输入的 2.6B 分布检验也通过。
- 第 12 轮本地测试。ruff check --isolated --select F,E9 首次 exit 1，lcs_worker.py 原有未使用的 count（git show HEAD 复核同一 F841）。保留原代码，仅对该文件排除 F841 后 exit 0。compileall、diff --check、test_dispatch.py 13 项、test_bench.py 8 项（官方远端项跳过）、test_floodgates.py 7 项、dispatch.py matrix 与账本无差异均 exit 0。

- 11:54 取证提交 055fdb8f6373de2615d0b0143edeccbe6c0c7a2f 已推至 loopspec-test，旧版已退出、无组锁后，空闲 checkout /homes/ruoxi07/repo/sglang-fg-01a26ffa 通过 git pull --ff-only origin loopspec-test 同步，两机核对 HEAD 和 dispatch.py audit 均 exit 0。A12 PID 4105812、A13 PID 1524331 的 dispatch.py nucleus --cycles 2160 --sha 055fdb8f6373de2615d0b0143edeccbe6c0c7a2f 启动命令 exit 0，ROOT/logs/nucleus-055fdb8f6-{a12,a13}.log。两套计划竞争相同物理 UUID 锁，前者保持已运行组，诊断等待真正未认领的卡。
- 11:55 七集版 3466201c6 四个 Greedy 冒烟组 154 行逐集结果已校验同机同卡同输入与计时口径，远端 summary.csv 的 SHA256 06467d6229b7ca8f873a4e4afdd3e5cb56499ffd2b31d0fa56c57a68fe7222f9。方法汇总共 55 行。B=4、8、16 的原生 Fixed 计时 Greedy 对齐分别 30/9198、14/9180、26/10394 非零近并列，精确同分另有 18、30、9 个，均无越限。B4 官方 Fixed 对 AR 的 1-0-1.json 第 3 行位置 34、5-0-{0,2}.json 第 2 行位置 77，均 gap=0.25、ULP=0.125。报告按实保留，未签发主表验收。

- 12:00 取证组 055fdb8f6 已绑定 A12 GPU-39c78864-d732-8bfa-43f0-8180d77e086c。AR 与 LoopSpec 共同前缀为 [39122,28,1303,506,963,30]。索引 6 原始分数按 1644、378、38615 排列，AR 20.5、19.75、19.75；LoopSpec 20.5、19.625、19.75。AR 的 PyTorch 支持集重算为 1644 与 378，LoopSpec 的实际目标概率留 1644 与 38615。第二个词约有 0.3208 概率。采样差异有明确来源，仍算未通过。
- 3466201c6 的 B4 完整组还出现 Cost、LCS 各 2 个 2 ULP 首差，连同官方 Fixed 3 个首差共 7 个未决。B1 Fixed 同一 MATH-500 首差在三次重复中均为 2 ULP。B4 LCSH 相对 LCS 按 MATH-500、HumanEval 的中位吞吐为 1.134、1.166 倍，长度为 1.33、1.34 倍。
- 只读分析 621f004f1 的真实数据事件，排除已废弃前缀。B16 LCSH 两集解码周期事件间隔中位数为 45.4、44.6 ms，LCS 为 35.1、33.6。若每次最多保留前 7 个发射 token，则按现有观测截尾估算长度从 4.11、4.16 变为 3.96、4.07，此估算不能代替重新实测。

## 1A 第 7 轮、1B 第 5 轮、1C 第 13 轮、2 第 7 轮（仅脚本，本窗口不限轮）

1. 目的。减少 BF16 输出量化导致的核采样截断分歧，修正原生 Cost 与官方的图校准长度差异，缩短大批量 LCSH 最慢请求耗时。
2. 步骤。两款 Ouro 的全部 SGLang 方法和两种模式统一启用原生 enable-fp32-lm-head，CUDA torch.mm 的输入与权重仍为 BF16，输出保留 FP32，不用 invariant 或确定性模式。官方只读保持原算法。原生 Floodgates 仅按相同代表集实际最长提示长度作图校准。B≥8 的 LCSH 以 8 槽运行 DFlash2 卷积和选择器，按原策略取前 7 槽验证，最后 3 个阶段每请求合计 8 个计算位置，保留按原 q 拒绝的完整语义。小批量仍 8 槽。Sampling 对齐只依赖同一模型的两项冒烟和分布证据，正式门禁仍要求四模型全部 22 组无问题。
3. 范围。arg_groups/fields/spec.py、speculative_hook.py、speculative/floodgates 配置与图、lcs_worker、lcs_info、lcs_utils、layers/attention/lcs_v2、kernels/ops/attention/lcs_v2 和 kvcache/recurrent_tail，实验 bench.py、dispatch.py 和测试。仅量化输出选项及验证宽度作用于后续主表配置，绝不写入正式结果。
4. 标准。真实长度校准与只读参考一致，7 槽验证 q、token、停止和回滚与完整草拟前缀等价。两种模式、五个 B、两代表集保持原门槛，精确同分单列、非零 ≤1% 且 ≤1 ULP，Sampling p≥0.001，接受率差≤5 个百分点、接受长度相对差≤5%，原生 FG 中位整批快于同卡 HTTP AR，LCSH 相对 LCS 中位长度与整批吞吐均提高。
5. 风险。FP32 输出无法挽回中间层舍入且可能增加耗时，逐组留存原始分数。奇数宽度需掩码保护额外 lane。截尾可能降低长度并引入不同批量 GEMM 舍入。新版本与历史 SHA 不拼接。
6. 验证。ruff、compileall、git diff --check、test_hybrid.py、test_bench.py、test_dispatch.py、test_floodgates.py、矩阵生成无漂移。A12/A13 的空闲 checkout 只通过 Git 快进。两端 dispatch.py audit，复核 CPU 选择器与命令，双机监控独占锁，同卡先 AR 再双模式对齐。所有新验收仅七个真实集。

- 12:04 对齐原方案 3466201c6，七集双模式 8 组冒烟全部通过。B=4/8/16 对齐组有未决。B8 的 LCSH/LCS 整批中位吞吐比 0.987、1.069，对应接受长度比 1.331、1.313。B16 吞吐比 0.987、0.884，长度比 1.343、1.280。B8、16 的原生两种 Floodgates 相对官方算法长度差绝对值不超过 2.1%，接受率差不超过 1.9 个百分点。B8 LCSH 有 3 个 2 ULP 首差；B16 Cost 与 LCSH 各有 1 个。结果未通过全部验收。
- 新候选本地 ruff check --isolated --select F,E9（已排除原有 lcs_worker.py:F841）exit 1。原有 recurrent_tail.py:F841 一处，arg_groups 的 A 类型 CLI 帮助注解被判定 F722，原文件 35 处、当前 37 处。按文件排除这两类后 exit 0。compileall、git diff --check、test_dispatch.py 14 项、test_bench.py 9 项（另 1 项仅远端）、test_floodgates.py 7 项、test_hybrid.py CPU 前缀一致性、dispatch.py matrix 与旧账本无差异均 exit 0。

- 12:04:40 取证任务 055fdb8f6 五方法完成，单机单 UUID、单真实请求均含 7 步解码读数。A12 和 A13 控制器均 63/63 双机配对、exit 0。两种 Floodgates 同为 20.5、19.625、19.75，第二个保留词是 38615，概率 0.3208。LCS 同为 20.5、19.625、19.625，保留 378，概率 0.2942。原始取证路径 ROOT/stage1/055fdb8f6373de2615d0b0143edeccbe6c0c7a2f/nucleus__Ouro-1.4B-Thinking__GSM8K__1__sampling。七集 3466201c6 的独立 law 结果再次得到 p=0.0005（LoopSpec、两种 FG）与 0.906（LCS）。只读检查第一次错误地向 AR 行索取统计字段，KeyError，改为读取对照行后成功。
- 新候选 203016a323ad07434598248ac0bb8f16bdbdaca8 的 commit、push、ls-remote 和在 055fdb8f6 退出后快进空闲 checkout /homes/ruoxi07/repo/sglang-fg-01a26ffa 均 exit 0。两机 dispatch.py audit --sha 203016a323ad07434598248ac0bb8f16bdbdaca8 exit 0。A12 test_bench.py --official -v（10 项）、test_hybrid.py --checkpoint ~/models/Ouro-2.6B-Thinking-DFlash2（10 个卷积和 16 路条件选择器）、dispatch.py paper-check 串联 exit 0，详见 ROOT/logs/cpu-203016a32.log。NFS 的 203016a32 目录仅有计划，未开放正式运行。
- 12:05:22、12:05:25 运行 dispatch.py stage1 --cycles 2160 --sha 203016a323ad07434598248ac0bb8f16bdbdaca8，A12 PID 4133893、A13 PID 1566613，启动命令 exit 0。ROOT/logs/native-203016a32-{a12,a13}.log 与 ROOT/stage1/203016a323ad07434598248ac0bb8f16bdbdaca8。第一批已在 A12 领取 GPU-77884f42、GPU-39c78864 和 GPU-5a664f81。两机每 10 秒联合轮询，复用原有全局物理卡锁，原 3466201c6 的 B2 已在原卡开始原生 Fixed。
- 12:05 上版 3466201c6 已完成 12 组，其中 8 个完整冒烟组通过，未决 4 组，轻量方法表 105 行、逐集表 355 行（SHA256 68295227ef139920c0d3c42b1fa2ca4c1a57fb3a33bf60b830777c50030b9699）。12:06 新版 1.4B AR 第一个真实请求索引 6 的两个词为 38615=19.700882 与 378=19.699276，FP32 输出生效。其余服务及分布检验仍待实测。

- 12:08 在 A12 仅 CPU 运行 triton.compile(ASTSource, GPUTarget("cuda",80,32))，7 槽的合并图 Q_ROWS=1、7、8 及 _commit_verified_tail 各自生成 sm80 cubin，exit 0。此为编译检查，不代表 GPU 正确性。A13 在 CUDA_VISIBLE_DEVICES 置空的 CPU 环境用 ServerArgs.add_cli_args 解析全部 42 种实际模型、方法、B 的启动选项，exit 0（ROOT/logs/cli-203016a32.log）。两款 Ouro 原生服务均记录真实最长提示 calibration_length=147。未额外请求。
- 12:13 3466201c6 已完成 15/22 组，10 通过，5 未通过。两种 FG 的 Greedy 20 点全部实测齐全，包括原卡恢复的 B2。HTTP 整批加速 1.767–3.703 倍，中位吞吐比 1.766–3.579。对官方接受长度相对差 −2.017% 至 +2.573%，接受率差 −1.806 至 +3.909 个百分点。B1、4、8、16 的超限分差、时钟分解和 LCSH 问题见 RESULTS.md。Raven 和 Huginn 的分布检验最低 p 值分别为 0.029、0.234。汇总 130 行、完整组分集 379 行，后者 SHA256 9a3c587930cdf1ec1ef3a9e0ae389da9cc1288e296630bf7a3307384180ca0d4。
- 203016a32 已完成首个七集 Greedy 组 Ouro-1.4B，四模型 AR 与双 FG Greedy 首差均未越限。当前汇总 16 行，完整组分集 35 行，后者 SHA256 8e3980877aa75aaea2e5fc45402acf7061af28c8ddbd6626162e461927703b19。全部抽取检查同卡、时钟、请求摘要、输出头选项及校准长度，exit 0。

## 1C 第 14 轮（本窗口不限轮） 原生解码内核分解

1. 目的。原生验证 CUDA 事件与官方校准的耗时比在 3466201c6 的 20 个点为 0.923 至 1.241。需要区分各类内核以及窗口外的开销，避免仅由官方独立引擎绝对吞吐推断服务瓶颈。
2. 步骤。使用相同的 SGLang 服务配置，Ouro-2.6B-Thinking 的 MATH-500 首批 B=1、16，先运行 AR，再运行原生 Fixed，B16 兼查 LCS 和 LCSH。暖机和前检后，通过服务的 /start_profile、/generate、/stop_profile 采集 GPU 事件，保留原始 trace，汇总解码区间。只在原 checkout 全部退出后同步。
3. 范围。实验 campaign.py、bench.py、dispatch.py、独立内核汇总模块及测试。仅新增独立诊断模式，不变更生产算子与标准计划。
4. 标准。两组通过现有 UUID 锁、同卡证明与原始服务请求，能区分 GEMM、注意力及其余占用。只报内核时长及定义，不将 profiler 下的速度计入任何验收。原 22、120 组不变。
5. 风险。CUPTI 可能不可用，GPU trace 可能很大。按一次短请求限制，保留原始异常。按解码专属标记裁剪的时间不含最初和末尾少量工作，内核可能重叠，不把各内核时间之和当作墙钟耗时。
6. 验证。本地 ruff、compileall、test_bench.py、test_dispatch.py、git diff --check，验证没有标记时明确失败，汇总保留精度。新实验提交经 Git 同步，双机 dispatch.py audit 和 profile --sha，独立 SHA 仅在 ROOT/stage1 归档。203016a32 继续执行，不跨版本调取主表验收数据。

- 1C 第 14 轮本地 ruff format/check --isolated --select F,E9、compileall、git diff --check、test_dispatch.py 15 项、test_bench.py 10 项（远端 1 项跳过）、dispatch.py matrix 及账本无差异均 exit 0。203016a32 截至 12:17 四模型 Greedy 冒烟均通过，A12/A13 双监控继续在线，旧 3466201c6 受 1.4B 分布失败阻塞，无剩余可派任务。

- 12:17:32 核实 203016a32 已在两机同时接管后给 3466201c6 写入 pause，仅停止继续派发。原有 B2 和 2.6B law 自然完成，A12 与 A13 的进程分别 249/251 和 249/254 双端采样，均 exit 0。最后一组完结后的最终快照为 17/22，12 通过，5 未通过；Greedy B2 通过，LCSH 整批中位吞吐比 LCS 提高 19.8% 和 10.6%。2.6B 分布检验最小 p 为 0.058，包含 B1 原生官方 Sampling 及 Cost 的扩展参考。旧调度因 1.4B 分布失败未派五个 Sampling 对齐组。Git 保存 138 行方法表和 402 行逐集表（SHA256 23d3a4cbf8b719c256f77f03aa4570e7999030fd598879e5b766420c192411b6）。203016a32 独立的首四组 154 行 SHA256 7308b9ec7ebdb801fc25dcb77840dac320f63b95071244a2c1f010ff80a1bd79，逐组均通过；见 RESULTS.md。
- 第 14 轮诊断提交 659fec17fcf65c13d0cf06221dbe0a6e5756b29e，git commit、push、ls-remote exit 0。两端 3466201c6 均已退出，无组锁且 Git 工作树干净，再由 A12 在 /homes/ruoxi07/repo/sglang-fg-01a26ffa-paper 执行 pull --ff-only origin loopspec-test，exit 0。两机 HEAD 核对一致。两端 dispatch.py audit 通过，12:20:14、12:20:20 两端分别启动 dispatch.py profile --cycles 2160 --sha 659fec17fcf65c13d0cf06221dbe0a6e5756b29e，启动命令 exit 0。PID 4170818、1616708，日志 ROOT/logs/profile-659fec17f-{a12,a13}.log，未占用已锁定的验收 GPU。

- 12:28 北京时间，203016a32 完成并通过全部 8 组冒烟。1.4B 的相同前六个生成词后，AR、LoopSpec、LCS、Fixed 在 128 次采样中各有 38、47、40、43 次命中 38615。659fec17f 的 B1 诊断正常，AR、原生 Fixed 归一化内核分别占 12.4%、11.5%。只读核对官方 engine_batch.py、fused_gemm.py 和 SGLang models/ouro.py。官方批量内核将四个 sandwich norm 的乘权和分支相加保留在 FP32，逐支写回 BF16，循环末 norm 仍按 HF 舍入。SGLang 现有层内归一化先将标准化值转 BF16，随后还会物化乘权分支。

## 1A 第 8 轮、1C 第 15 轮、2 第 8 轮（仅脚本，本窗口不限轮，修改前）

1. 目的。减小官方批量引擎与共享 Ouro target 的舍入差及归一化开销，对先前官方 B2、B4 的首差做端到端复核。
2. 步骤。增加显式可选的高速 BF16 路径。分支归一化后在 FP32 完成加法再落 BF16，同时准备下一投影输入。保留循环末 HF norm，使用 BF16 相位、FP32 旋转与分步 SiLU 舍入，复用常规 Triton Paged Attention 和所有 target 投影。所有 Ouro AR 和加速方法统一开启，草拟用同一层接口，保留默认行为与非 Ouro 配置。
3. 范围。sglang/kernels/ops 中新增 Triton 算子，srt/models/ouro.py、speculative/floodgates/proposal.py、arg_groups/fields/model.py 与 kv_cache_hook.py，实验 bench.py 和相应测试。不改官方、训练文件、请求集、判断阈值、任何计时边界。
4. 标准。新参数仅支持兼容的 optimized BF16，保留四圈、深度隔离 KV 和 DFlash2 层末特征。核验 AR 与各算法同配置、同机同 UUID；精确同分单列，其他首差不超过 1% 和 1 ULP 且停止一致；采样分布、官方长度/接受率和 HTTP 速度门槛照旧。22 组同 SHA 全过前禁止启动主表。
5. 风险。标准快速注意力、GEMM 分块和 B1 官方独立内核仍可能导致数值分歧。新内核可能影响输出统计、小批量延迟或图捕获。保留旧版本原始数据并独立复测，遇到回退记录具体位置。
6. 验证。本地 ruff、compileall、test_bench.py、test_dispatch.py 和 diff 检查。经 Git 推送并在空闲工作树 pull 后进行无卡 Triton 解释器数值测试、sm80 编译、ServerArgs CLI、dispatch.py audit 和 paper-check。A12/A13 实时配对监控后按新提交独立跑 stage1，仅使用 7 个任务数据集。

- 第 15 轮本地 ruff --isolated --select F,E9、compileall、test_dispatch.py（15 项）、test_bench.py（10 项通过，远端官方项跳过）、dispatch.py matrix、git diff --exit-code -- matrix-status.csv、git diff --check 全部 exit 0。Triton 解释器测试会先探测 CPU 转 BF16 是否为截断，按该转换核对三类归一化、SiLU 与分列 Q/K，仅验证索引及运算顺序，CUDA 舍入另以服务结果检验。203016a32 新增 1.4B law 通过，Cost 同样命中 43 次。

- 659fec17f 的两组 profile 在 A12 的 5a664f81（B1）、77884f42（B16）正常完成。双端 PID 4170818 与 1616708 分别匹配 80/81 和 80/83 次，均 exit 0。使用原生 HTTP 短请求和 CUPTI，按 kernel_trace.py 的解码标记裁剪。B1 AR、Fixed 的 GEMM 占 71.7%、70.4%，归一化 12.4%、11.5%。B16 LCS、LCSH 片段内核合计 307.0 和 307.7 ms。_ouro_attention 在 B16 Fixed 被归入 other，51.3 ms，可能含中间分批 prefill。原始 trace 及索引保留在 ROOT/stage1/659fec17fcf65c13d0cf06221dbe0a6e5756b29e，数值见 RESULTS.md。
- 12:34 两机核实 profile 均已退出，watch 和组锁释放，远端共享树 /homes/ruoxi07/repo/sglang-fg-01a26ffa-paper 干净。提交 d587dccda4de5da84d49ac43c8f7b511a14befdf 经 commit、push、ls-remote、git pull --ff-only origin loopspec-test，退出码均 0。A13 复核 SHA 并解析全部 42 种 ServerArgs 组合 exit 0，A12 无卡 test_ouro_fused.py 的 sm80 编译及 TRITON_INTERPRET=1 计算均 exit 0，test_bench.py --official -v 全 11 项与 test_hybrid.py --checkpoint /homes/ruoxi07/models/Ouro-2.6B-Thinking-DFlash2 均 exit 0。dispatch.py paper-check --sha d587dccda… 在共享 /homes/ruoxi07/local/lcs/data_for_paper 的独立 SHA 子目录仅写入 120 组计划，exit 0。
- 双端 dispatch.py audit 均 exit 0，7 集 36416 输入，22 组 Stage 1、120 组正式计划。12:35:27 北京时间启动 dispatch.py stage1 --sha d587dccda… --cycles 2160，双端启动均 exit 0，A12 PID 12998、A13 PID 1676148，ROOT/logs/native-d587dccda-{a12,a13}.log。沿用跨版本物理 UUID 锁，最先在 A12 领卡执行四模型 Greedy AR。A13 有 9 MiB 且无计算进程的卡也跳过。
- 203016a32 截至 12:36，13/22 组完成，10 组通过，B=2/4/8 三组因首差超限未通过。8 组双模式冒烟和 1.4B、Raven 分布均通过。16 个 Greedy 方法配对点的 HTTP 整批加速 2.186 至 3.560 倍，接受率差 −1.723 至 +4.776 个百分点，长度相对偏差 −2.508% 至 +1.070%。LCSH 在 B2、4、8 两集的长度与吞吐中位数均高于 LCS。114 行方法汇总和 360 行逐数据集表，后者 SHA256 9b4af934103e4499df87662ce3e6f21101bd2217bae6ec94849f75b33f980ef0。同 SHA、UUID、请求摘要、输出头及周期口径检查无误。Stage 2 关闭。

## 用户授权封版 1B 第 6 轮、1C 第 16 轮、Stage 2 第 9 轮（修改前，本窗口不限轮）

- 12:44 北京时间按用户最新指令停止反复优化 BF16 首差。203016a32 和 d587dccda 写入 pause。A12 用 pidfd 逐一核对 UID、Git SHA、GPU UUID、组目录、父进程 dispatch.py 和 bench.py 启动记录后，对本任务的 33369、27264、29870 三组旧 align 和重复 1.4B Sampling 冒烟 34261 请求 SIGINT，使用服务自身清理路径。保留原始失败记录为主动取消。未向任何其他任务发信号。A13 先前 203016a32 的配对快照中共 267 个卡次为 9–11 MiB、0%、无计算进程，同 UUID 无进程时呈现固定底噪。A13 persistence 开启且 display disabled，12:44 实时核查 8 卡均有进程，均跳过。空闲状态仍按每次实时检查为准。
- 本地与 origin/loopspec-test 同步到 c96a8c440，较 d587dccda 仅有轻量结果和另一项训练脚本提交，python 目录完全相同。保留该训练工作，不改其他项目。
1. 目的。按用户授权只修 Pure DFlash2 的 optimized extend 选择条件并封版，快速核实后进入正式主表。
2. 步骤。对齐 forward_decode 的 hf_reference 保护。保留同一优化 BF16 路径，停止所有新算子及舍入调优。只在同一封版 SHA 执行四模型最小 Greedy 及 2.6B Pure DFlash2 Greedy、Sampling，记录正常提速或未提速及证据，再用审核摘要开启主表。旧 22 组不补跑，也不冒充本次封版实测。
3. 范围。推理代码限 triton_backend.py 的 forward_extend 一处。实验 campaign.py、dispatch.py、report.py、safety.py 和单测，记录及汇总文件。A12/A13 使用 <=32 MiB、利用率 0、无计算进程，同时复核低占用卡，仍按物理 UUID 与组绑定。
4. 标准。5 组独立同 SHA 快速冒烟完整，AR 与 Pure DFlash2 同卡，核对秒数、接受长度、毫秒/周期及停止位置。零星 2 ULP 与低比例近并列单列审计，LCSH 单点吞吐低于 LCS 保留实测，均不硬阻断。正常结束后签发门禁并部署 120 组，同物理 UUID。仅 MATH-500 和 HumanEval 多 batch，其他五集 B=1；禁止额外 2K 测试。
5. 风险。d587dccda 融合路径已将部分层标记置为 False，不能保证新增条件产生独立收益。避免误归因。低显存可能是进程切换，只在实时进程和利用率均空、二次检查及 UUID 锁均通过后用卡。保留非数值故障与审计缺失的拒绝逻辑。
6. 验证。本地 ruff、compileall、test_dispatch.py、test_bench.py、git diff --check 和单行运行时代码差异。commit/push、远端空闲 checkout pull、双机 audit、NFS paper-check。dispatch.py stage1 最小冒烟、report.py --check 与 --reviewed-digest，之后双端 dispatch.py main，按实际进度更新 NFS 和 Git 轻量账本。

- 本地 ruff format/check --isolated --select F,E9、compileall、git diff --check、test_dispatch.py 16 项、test_bench.py 10 项通过及远端官方项本地跳过、dispatch.py matrix 与原 120 组账本 diff 均 exit 0。测试覆盖 32/33 MiB、9/10 MiB、计算及图形进程、摘要篡改、2 ULP 审计和 660 方法点。git diff --numstat d587dccda -- python 仅 triton_backend.py 1 加 1 删。双端旧监控均已退出，UUID 锁已释放。复核两端 findmnt 为 s1-ib:/data_raid5/NFS/home nfs4。

### 封版部署及旧验收截止

- 封版实验提交 f4df24412d13df3fed18efb5ce4325cfb342a71f。本地 commit、push origin HEAD:refs/heads/loopspec-test、ls-remote、A12 共享空闲树 git pull --ff-only origin loopspec-test 均 exit 0。A13 复核同一 HEAD。两个旧版双机 watcher 均 exit 0，最终 A12/A13 上 203016a32 匹配 232/232、232/234 次，d587dccda 匹配 51/52、51/51 次。停止信号只发给已经经由 pidfd 核验的本任务 bench.py，4 个中止记录没有作为完整验收点。
- 203016a32 截止后完整 16 组，按旧门槛 12 组通过。四模型七集双模式冒烟全部通过，四模型独立 Sampling 128 次检验均通过，最小 p=0.029。Greedy 20 个 Fixed/Cost 配对点同卡 HTTP 整批加速 1.760 至 3.560 倍，相对官方长度差 −2.814% 到 +1.070%，接受率差 −1.723 至 +4.776 个百分点。B16 在完成 FG 之后取消未完的 LCS。134 行方法汇总及 388 行完整组逐数据集表，后者 SHA256 9e0947e72cf7365c49754c713e5175abef55339318daf1ad760a0fe381d43c26。d587dccda 的四组 Greedy 冒烟通过，154 行逐集表 SHA256 46038645bdff3d293da0b670f6f62e37bfb31d951df740825d8e36c2a7ba4826。
- 新提交 A12、A13 分别执行 dispatch.py audit --sha f4df24412… 均 exit 0。36416 行，5 组最小检查和 120 组正式计划。A12 test_bench.py --official -v 全部 11 项通过，dispatch.py paper-check --sha f4df24412… exit 0。12:48:29/32 北京时间两端启动 dispatch.py stage1 --cycles 2160 --sha f4df24412…，启动 exit 0，PID 39787/1716271，日志 ROOT/logs/release-f4df24412-{a12,a13}.log。12:48:53 实时核实 A13 GPU 1（GPU-2fdfd4e0-0061-0667-2ca0-5ea499ad4e02）显存 10 MiB、0%、persistence Enabled、display Disabled、compute-apps 无该卡、pmon 1 - -，已进入可派集合。五组由 A12 先取得原子组锁。

## Stage 2 第 10 轮（只做运行管理，封版工作树和实测 SHA 不动，修改前）

1. 目的。A13 的 9–11 MiB、0%、无进程快照真实存在，但出现其他应用在领取后的模型导入阶段接入同卡。防止竞争、避免仅因暂不可用永久丢失组。
2. 步骤。沿用 f4df24412 原有双端十秒配对、锁与 --retry。另从空闲的独立工作树运行监控，只有在新进程与本任务有冲突时，才经 PID 文件描述符向本任务的 bench.py 请求中断，交给既有清理路径。只重排可确认的空闲检查失败和本任务因竞争让卡的请求，保留失败记录、已完成的请求、主机和 UUID，不能放宽任何准入条件。
3. 范围。仅在实验目录加入独立 watch_claims.py 和回归测试。运行 checkout /homes/ruoxi07/repo/sglang-fg-01a26ffa-paper 固定 f4df24412，不 pull，不更改服务、内核、启动参数、请求、计时和主表脚本。监控从 /homes/ruoxi07/repo/sglang-fg-01a26ffa 经 Git 同步，使用同一封版账本。
4. 标准。任何未核实的 PID 均不触碰；未确认是显卡竞争的错误原样报告；重试必须由封版控制器重新通过双端实时检查和同 UUID 原子锁。不把正在运行的组或部分 AR 计作完成。
5. 风险。其他进程在探测后启动、PID 回收、NFS 可见性延迟、同用户其他项目、启动期间无服务子进程。核对命令、父进程、UID、启动记录、绑定、CUDA_VISIBLE_DEVICES 与进程组。只向核准的本次 bench.py 发送 SIGINT，保留原始证据。
6. 验证。离线模拟非本项目、进程消失、冲突和未决错误。本地 ruff、compileall、单测、Git 边界核查后从空闲副本部署。先查看候选判定，再监控 A12/A13 日志、每组状态、全量账本和 NFS 结果，不改 f4df24412。

### 实际放行与 Stage 2 首批

- 12:51:44 北京时间，快速冒烟 5/5、0 issues，双端匹配 19/19，均 exit 0。四个模型 AR 正常，Ouro-2.6B-Thinking Greedy、Sampling 各 4 个 Pure DFlash2 同卡配对点正常。两种模式分别为 A12 GPU-c078abcf 和 GPU-5a664f81，Greedy 无首差。Pure DFlash2 每周期 26.81–29.66 ms，同卡整批加速 1.728–2.716 倍。release-smoke-f4df24412.csv 共 19 行，SHA256 72aaabdce6d944b858d993a3cd107865dfe848a6c1e3200f5d7d8bed9e035741。短请求实测不能单独证明新加的一行相对 d587dccda 的因果影响，后者融合路径也能避开旧舍入。若干服务在退出时记录 NFS 临时目录清理告警，核实各 bench 的退出状态和全部响应后重建通过。
- report.py --check 和 report.py --reviewed-digest 3694c23a2350d6d0390e9a51256cc49899cc56bd3c58490aefe6d7a2f7823f8a 都 exit 0，复核原始记录后于 12:52:41 签发。reviewed.json 与正式目录 approval.json 的文件 SHA256 均为 1673736357e7e52c0466b7ca41af8453694e7be58d9c429fa908cca0c3eaf6b6。该值是文件哈希，与规范化审核摘要不同。
- 正式目录 /homes/ruoxi07/local/lcs/data_for_paper/f4df24412d13df3fed18efb5ce4325cfb342a71f。A12 12:52:41、A13 12:53:06 在 /homes/ruoxi07/repo/sglang-fg-01a26ffa-paper 运行 dispatch.py main --cycles 0 --sha f4df24412d13df3fed18efb5ce4325cfb342a71f，启动均 exit 0。父进程 47239/1730696，控制器 47241/1730698。controller-{a12,a13}.log 和 polls 均在正式目录，按明确主表指令持续到完成或暂停。12:53:40 首次对齐双端状态并派工。未配对的启动快照安全跳过。正式版只走 /generate 的 http-stream。同组方法不跨 host、UUID、输入或提交。1.4B DFlash2 仍为 pending DFlash2 training。
- 13:00:31 北京时间快照，9 个组已有 AR 样本，889 个 JSON、1844 请求行。A13 工作用卡在驱动低占用后有外部作业重新接入。主表保留原绑定及已落盘请求，碰撞后立即让卡，等原 UUID 再次空闲。曾短暂出现本任务服务与其他进程同卡，已退出本任务的冲突进程。监控上线时 B=8、16 Greedy 发生竞争，二者该次均未留下计时输出。B=8 Sampling 首段保留 16 个连续批次，最后一批写入在检测到竞争前约 1.4 秒，单凭采样无法排除边界重叠，后续汇总应注明。A13 手工让卡仅对本次核实过的 bench 1732120、1733245、1736734、1738726、1741534 发送 SIGINT，另有一次 preflight 自动阻止。中断时少数本任务 detokenizer 被托管给 PID 1，按本次 launch 进程组、UID、cwd、UUID、命令与 PID 文件描述符确认身份后清理了 1733576、1740206、1743223、1753591。未向任何他人 GPU 进程发信号。
- 运行监控独立提交 5d90116f6ea1b218afe1081619823e2f23399f76。ruff format/check、compileall、test_watch_claims.py 3 项、git diff --check、commit、push、从已停止的 /homes/ruoxi07/repo/sglang-fg-01a26ffa 执行 git pull --ff-only 均 exit 0，封版工作树不动。双端 watch_claims.py 只读检查 exit 0，确认识别本任务及冲突后启动 --execute，日志 guard-{a12,a13}.log，父 PID 58940、1751021。运行管理仅重新调用封版 dispatch.py main --retry，保留每次失败日志，重试原锁和 GPU；无关错误不自动重试。前几次手动核准的 main --retry 均 exit 0。
- report.py --main 更新 NFS 账本 exit 0，13:01 Git 同步快照 SHA256 da0a1ec196b34dd319bd50df3e0738dd20d4c0f5b9f756780932348208bd269c，16 组有绑定（A12 和 A13 各 8，含等待原 UUID 组），104 组排队，0/120 完整组。已核对 4 模型、7 集、双模式、660 个方法点，仅两集多 batch。

## Stage 2 第 11 轮（本窗口不限轮，仅独立运维，修改前）

1. 目的。A13 短暂空闲后本任务退出时，早期启动的 detokenizer 偶尔会被托管给 PID 1，单个约占用 1.2 GiB 主机内存，影响长时间运行。
2. 步骤。独立脚本只检查本用户已孤立的 sglang::detokenizer，必须同时具备本次正式组目录下的服务 stdout、同组任务启动和让卡证据、原启动进程组、会话、UID、环境 UUID、工作目录及父进程已消失。仅在 pidfd 打开后再次核对一致才向该子进程发 TERM。
3. 范围。仅实验目录的新运维文件和单测，不改任何已部署文件、实验实现、调度与计时。之前已按全部身份条件手工清理一例 1760365。
4. 标准。不处理任何 scheduler、GPU 进程、仍有父进程或证据不全的对象。保持运维和冻结测量 SHA 分开。
5. 风险。PID 复用、名称相似、任务重试覆盖 launch.json，任一证据缺失直接跳过。
6. 验证。本地临时文件及模拟 /proc 测试拒绝其他任务，ruff、compileall 和 diff。仅运维副本 Git 同步，A13 只读检查后运行，复查设备与两端控制器。

- 第 11 轮 compileall、模拟记录检查、git diff --check 通过，ruff check 退出 1，仅报告独立脚本第 5 行未使用的 pathlib.Path。尚未部署。
## Stage 2 第 12 轮（仅运维静态检查，本窗口不限轮）
1. 目的。去除 F401。
2. 步骤。只删除未用导入。
3. 范围。仅 reap_detokenizer.py 第 5 行。
4. 标准。无静态错误、行为不变。
5. 风险。确认 Path 不参与运算。
6. 验证。复跑 ruff、compileall、test_reap_detokenizer.py、Git 检查和上轮原定 A13 验证。

- Stage 2 运维第 12 轮 bd48739558f3022cf733eca161f564936de0df2b。本地 ruff、compileall、test_reap_detokenizer.py、git diff --check、commit、push、ls-remote 和独立运维目录 pull --ff-only origin loopspec-test 均 exit 0。已运行的 watch_claims.py 在运维同步前后的 blob 均为 51286c65d66fbd4531be07079a957fa73a9f401a，封版实验目录仍为 f4df24412。A13 只读检查 exit 0，记录本任务父进程已退出、服务进程组 1763927 的 CPU detokenizer 1765667，经二次核验后退出。13:05:37 北京时间从运维副本启动 reap_detokenizer.py --execute，启动 exit 0，父进程 1773768。正式目录下的 reap-a13.log 记录可复核的 PID 和时间戳。
- 13:13 正式方法快照。使用冻结版本的 report.files、reduce_rows、csv_file，仅选择 done.json 为真且全部请求到齐的分组方法。核对 approval、SHA、输入哈希、逐请求 host 与 UUID、HTTP 启动记录、token 数及 prefill。NFS 正式目录 completed-methods.csv 和 Git 的 completed-methods-f4df24412.csv 内容一致，SHA256 81ad0133639ff522c60aa58809c8d9b76febb559bb60e09bed499b8dbcc537d6。8 项各 500 题。MATH-500 B=4 Greedy 在 A12 GPU-0018860f 的 AR、LoopSpec、LCS 整批吞吐分别为 182.63、288.44、480.23 tok/s。Sampling 在 A12 GPU-70859fd0 分别为 179.40、247.52、396.03 tok/s。LCS 的活跃行吞吐分别为 517.65、429.61 tok/s，接受长度 3.118、3.084，加速 2.630、2.207 倍。B=2 双模式 AR 也已跑完。方法级快照不代替整组验收。

- 13:14 重新核对冻结工作树及 approval 环境后调用 report.aggregate(env, True)，退出 0，16 组已绑定、104 组待领取。A13 存在多轮启动后设备竞争，failed 为让卡到 --retry 之间可能出现的暂态，重试不改变 UUID。账本本轮 SHA256 da0a1ec196b34dd319bd50df3e0738dd20d4c0f5b9f756780932348208bd269c。

### Stage 2 首批完整配对，12 月 14 日 13:34 北京时间

- 本次只更新实测记录，沿用封版提交 `f4df24412d13df3fed18efb5ce4325cfb342a71f`，无代码、模型、实验参数或预算变化。两机使用的正式目录为 `/homes/ruoxi07/local/lcs/data_for_paper/f4df24412d13df3fed18efb5ce4325cfb342a71f`。A12 的 Ouro-2.6B-Thinking、MATH-500、B=4 在 Greedy（GPU-0018860f-1a7d-12a8-fd44-1cb92a511fa0）和 Sampling（GPU-70859fd0-1839-71a2-2ad4-76f495f0d055）各完成 7 个方法 × 500 题。两个 worker 均 exit 0，各组 result.json 的 issues 均为空。全程为 http-stream。每种模式单独按同一 UUID 的 AR 计算倍率。
- Greedy 的 AR、LCS、LCSH-DFlash2 整批吞吐依次为 182.63、480.23、547.64 tok/s，LCSH-DFlash2 相对 LCS 提升 14.04%。Sampling 分别为 179.40、396.03、408.26 tok/s，提升 3.09%，该组最快的 Floodgates Fixed 为 484.91 tok/s。详细耗时、活跃行口径及原始计数见 [完整组](main-summary-f4df24412.csv) 和 [方法快照](completed-methods-f4df24412.csv)。
- 冻结版本的 report.aggregate、report.reduce_rows 汇总后，经持久会话校验 CSV。用本地 python3、csv、hashlib 检查 120 组和 660 个方法点、每组单一 UUID 及 input_hash、时钟、正耗时、接受长度等式、同卡倍率和两表全部共有字段，exit 0。账本为 2 组 complete、16 组 running（含等原卡恢复）、102 组 queued。已跑满方法 26 项，含完成组内的 14 项。NFS 的 summary.csv、completed-methods.csv、matrix-status.csv 与本次 Git 快照对应的 SHA256 依次为 `11f0d68ba551f22b8feac57e659d7d444660552901e1068aa019fb2e431af641`、`9f7f29c08a6a22c5198cf8787c0ff3c7092d0608520c95d1e77ed80256903954`、`45913c654c270cf928747fc9dbc47b4d2cfd8eba5c9093c515ed8fb66bf7889e`。
- 13:36 两机控制器和让卡监控均在线，运行树仍为封版 SHA。A13 外部作业间歇重启发生短时争用，仅中止经身份核验的本任务 worker，等待原 UUID 空闲重试。先前写入的 36 个 AR 批次分属 MATH-500 B=8 Sampling 16 批、B=8 Greedy 4 批和 B=16 Greedy 16 批。B=8 Sampling 首段末批与竞争告警相隔约 1.4 秒，保留原始日志供后续计时核查，未计入上述两组。

## Stage 2 运维第 13 轮（13/10，沿用本窗口不限轮授权，12 月 14 日）

- 原交互句柄 93161、75113、76265 已由工具回收。14:04 核实已有 X5 ControlMaster 52580、以其 -W 转发的 A12 57582 和 A13 57584 均可复用。新交互会话 X5 12654 / 607002、A12 23078 / 187811、A13 53839 / 2003851，目标登录来源均为 X5。14:05 控制器进程 47241、1730698 和监控 58944、1751023 正常，A13 清理进程 1773772 正常。两机测量目录均为 f4df24412，已见 6 组完整结果。
1. 目的。用户要求持续推进和增量同步。冻结版本 safety.inventory 在有显存超过 4 MiB 的空闲候选时额外查询 pmon，A12 的 0–4 MiB 候选也需检查。仅补充外部运维巡检。
2. 步骤。按两机控制器节拍补充 pmon 监控，发现冲突仅通过现有 lease 阻止新的认领，不抢占他人或已有租约。沿用 watch_claims 与 reap_detokenizer 的身份核验。按冻结的 report 汇总已跑满方法，区分整组、full 和余批，按时同步。
3. 范围。仅本目录新增 paper_monitor.py、paper_progress.py 及相应测试，更新 RESULTS.md、matrix-status.csv、main-summary-f4df24412.csv、completed-methods-f4df24412.csv 和本文件。只同步独立运维树，不更新运行树或封版内核。
4. 标准。双机实时配对，每张卡有 pmon 证据，活跃、无效或证据不全时拒绝新分配。只汇总同机、同 UUID、同脚本 SHA 与同输入的 HTTP 结果。整组完成与方法进度分开，尾批按实际 B，禁止重复计数。
5. 风险。并发写入、跨卡、过期快照、重复统计及误释放租约。只释放自己成功创建的临时租约，不向 GPU 进程发送信号，不删除失败记录。检查对照 NFS 与 Git 摘要。
6. 验证。模拟 pmon、已有锁、跨机或缺批、尾批和计数。运行 ruff、compileall、单测、git diff --check。经 loopspec-test 同步独立运维副本，在 A12/A13 只读检查后启用，核实进程、双机现场和逐组日志，复算指标和校验哈希。

- 第 13 轮本地 compileall、git diff --check 通过。单测首次未设置 ROOT 导致依赖导入失败，补齐 ROOT、REPO 后原候选 8 项测试 exit 0。ruff check exit 1，报告 I001、C408、RUF015 共 15 处。未部署。
- 14:07:51 A12 出现外部 8 卡作业，已确认本任务全部让卡。两组 HumanEval B=4 Sampling、B=8 Greedy 的 fg-cost 在启动时出现 KeyboardInterrupt，均有同一 launch.yield.json 与 exit 1，对应 bench 191754、190724。核实无锁后 14:10 使用冻结版 dispatch.py main --sha f4df24412… --retry 对两组分别恢复，exit 0，日志在正式目录 rearm-main__*。14:12:33 共享目录没有未处理的 failed.json。A12 有此前让卡时留下的 CPU detokenizer 183173，launch.json 已被重试覆盖，身份检查未放行，没有向它发送信号。

## Stage 2 运维第 14 轮（14/10，本窗口不限轮）
1. 目的。清除第 13 轮静态检查问题。
2. 步骤。整理导入、字典写法与单测首项读取，逐处审查。
3. 范围。paper_monitor.py、paper_progress.py、test_paper_progress.py。
4. 标准。行为不变，静态检查和测试通过。
5. 风险。逐项核对清理后临时租约归属及汇总分母。
6. 验证。ruff check、compileall、8 项单测、git diff --check。独立运维副本同步后按第 13 轮计划做现场只读核对和部署。

- 第 14 轮 3b9558e61d779280f076063004a48f72de22ddcb，ruff、compileall、8 项单测、diff、commit、push、ls-remote、独立运维目录 pull --ff-only 均 exit 0。A12、A13 只读检查 exit 0。14:13 补充监控 A12 209466、A13 2038806，A12 另启现有 CPU 清理器 209485，A13 沿用 1773772。共享记录 pmon-a12.json、pmon-a13.json 正常。GPU 控制器和 watch_claims 沿用原启动环境。
- 只读汇总核对 6 个完整分组，63 个方法点，另 6 个 full 已跑完但尾批未齐。CPU 只读进程起初没有继承控制器的兼容库路径，导入时出现 CUDA 警告。已对照两机控制器核实 CUDA_HOME 和 LD_LIBRARY_PATH，后续汇总使用相同路径且无可见 GPU。首次正式发布因 NFS 对只写描述符的 LOCK_SH 报 EBADF，日志 progress-3b9558e61.log。14:14 通过 pidfd、UID、命令行、目录、stdout 和空 CUDA 掩码核验后仅停止本任务的 CPU 汇总进程 210541。现场用 a+ 打开同一锁文件后共享锁验证 exit 0。

## Stage 2 运维第 15 轮（15/10，本窗口不限轮）
1. 目的。修复 NFS 共享锁的读权限。
2. 步骤。只把 .summary.lock 打开模式由 a 调整为 a+。
3. 范围。仅 paper_progress.py。
4. 标准。原共享锁读写互斥有效，生成轻量汇总与哈希，方法点不重复计算。
5. 风险。避免重复汇总者及不一致的同组绑定，维持已有锁和原始文件。
6. 验证。复跑第 14 轮检查、独立运维树只读核验、后台发布及本地复算。

### Stage 2 巡检与结算，12 月 14 日 14:18:26 北京时间

- 已完成 6/120 组，16 组运行或等原卡，0 组中断待处理，98 组待领取。已完整测量 63/660 个方法点，含已结算组的 42 个。另有 6 个方法完成了整批部分，尚待尾批。
- 12 月 14 日 14:18:36 双机巡检。A12 已绑定 14 组，已完成 6 组，组锁 0 个，核实服务占卡 0 张，累计派发 16 次，竞争告警 9 次，自动恢复排队成功 8 次，CPU 清理器记录 0 次。A13 已绑定 8 组，已完成 0 组，组锁 2 个，核实服务占卡 0 张，累计派发 153 次，竞争告警 139 次，自动恢复排队成功 145 次，CPU 清理器记录 56 次。
- 新结算组逐组核验通过，统计按请求 B 的 whole_decode_tok_s 及本组同卡 AR。Ouro-2.6B HumanEval B=2 greedy（a12 · 0018860f）最快 LCSH-DFlash2 293.99 tok/s，3.15×。Ouro-2.6B HumanEval B=2 sampling（a12 · 70859fd0）最快 Cost 221.74 tok/s，2.42×。Ouro-2.6B MATH-500 B=2 greedy（a12 · 39c78864）最快 LCSH-DFlash2 303.94 tok/s，3.24×。Ouro-2.6B MATH-500 B=2 sampling（a12 · dd758a5b）最快 Fixed 272.92 tok/s，2.95×。
- 第 15 轮运维版本 122505387f86877e53fbab974d327c268c6ad896。ruff format --check、ruff check、compileall、8 个测试、git diff --check、commit、push、ls-remote、独立运维目录的 pull --ff-only、NFS 只读核验均 exit 0。A12 后台汇总进程 213666 每约 60 秒更新正式目录中的进度。若扫描期间账本推进，会放弃该次快照再取。已验证连续生成的 progress.json 可解包，临时失败不会计入已完成组。A12、A13 的监控、CPU 清理器及原调度均在线，A12 当前 8 卡均有外部进程，A13 空闲候选已由原卡任务持有组锁。
- 检查本次轻量包 SHA256、120 组与 660 点、已绑定 UUID 不漂移、http-stream、输入哈希、请求及尾批数量、计时和分母、接受长度与接受率、同卡倍率、已完成数据无回退和两份 CSV 共有字段。全部通过。沿用 f4df24412。NFS 快照对应文件 SHA256 为 matrix-status.csv `f7bfd8b50d01ec65c09aeb0a0ba03a4a20857cc429178266ba5206288206c114`，completed-methods.csv `e5230ff8b176101b932071347645def3a90efe4c0f32236d74c7e3bc61eb55a6`，summary.csv `541420cab8465b7f82eb1c472067ede11efe4630f8fa7f038ffb76ea483dc936`。

### Stage 2 巡检与结算，12 月 14 日 14:40:30 北京时间

- 已完成 6/120 组，15 组运行或等原卡，1 组中断待处理，98 组待领取。已完整测量 63/660 个方法点，含已结算组的 42 个。另有 6 个方法完成了整批部分，尚待尾批。
- 12 月 14 日 14:40:37 双机巡检。A12 已绑定 14 组，已完成 6 组，组锁 0 个，核实服务占卡 0 张，累计派发 16 次，竞争告警 9 次，自动恢复排队成功 8 次，CPU 清理器记录 0 次。A13 已绑定 8 组，已完成 0 组，组锁 0 个，核实服务占卡 0 张，累计派发 192 次，竞争告警 179 次，自动恢复排队成功 184 次，CPU 清理器记录 73 次。
- 14:37:57 前约 20 分钟，两机各查到 119 份配对采样。A12 没有合格空卡。A13 已退出的 35 次新启动均有让卡证据，期间没有新增完成批次。14:37 和 14:39 的 MATH-500 B=16 Greedy、B=8 Greedy 与 B=8 Sampling 暂态失败均在让卡后查到 rearm 退出 0。首批 6 组逐组 result.json 无 issues，42 份 exit.json 均为 0，未见 launch.yield.json。
- 计时复核。对比每次 launch、末批 JSON 落盘时刻、yield 和双机 polls。A12 的 GSM8K B=1 LoopSpec Greedy、Sampling 和 MATH-500 B=1 Pure DFlash2 Greedy、Sampling 在首次让卡前分别写入 413、328、322、152 批，末批距告警 0.07、1.41、1.12、0.90 秒。A13 的 HumanEval B=1 Greedy AR 写入 21 批，MATH-500 B=16 Greedy AR 先后写入 16 和 8 批，B=8 Greedy、Sampling AR 分别写入 4、16 批，末批距各自告警 2.26、0.64、2.82、2.24、1.41 秒。时间戳不能证明同一计时区间存在实际计算干扰。以上为未跑满的方法，尚未纳入当前 6 组的倍率。保留全部原始和告警日志。
- HumanEval B=2 Greedy AR 在 Python 退出清理临时目录时报 Directory not empty，已核对 bench 退出码 0 及 164 个请求记录和分组审计，未删除临时文件。
- 检查本次轻量包 SHA256、120 组与 660 点、已绑定 UUID 不漂移、http-stream、输入哈希、请求及尾批数量、计时和分母、接受长度与接受率、同卡倍率、已完成数据无回退和两份 CSV 共有字段。全部通过。沿用 f4df24412。NFS 快照对应文件 SHA256 为 matrix-status.csv `7e872618e22224c9364ed615403c261951fa8d8fe9ec1687fa4d343658b8108c`，completed-methods.csv `e5230ff8b176101b932071347645def3a90efe4c0f32236d74c7e3bc61eb55a6`，summary.csv `541420cab8465b7f82eb1c472067ede11efe4630f8fa7f038ffb76ea483dc936`。

- 14:40:52 复核此快照中的 B=8 Greedy。guard-a13.log 提示原 UUID 已恢复，rearm 返回 0，未留下未处理的 failed.json。

## Stage 2 运维第 16 轮（16/10，本窗口不限轮）

- 至 15:01 两机原控制器、watch_claims、reap_detokenizer、pmon 及 A12 的进度汇总均存活。近 20 分钟两机各有 119 个已配对轮次，A12 没有合格空卡，A13 新启动且已退出的 38 次尝试中 37 次有主动让卡记录，未写出新批次。当前 6 组完整、63 个方法点和 6 个待尾批方法。NFS 已可持续生成轻量包。
1. 目的。持续接收新完成的配对和方法进度，将其及时写回本地工作区并只发布至 loopspec-test。
2. 步骤。复用已确认的 X5 与 A12 ControlMaster，单次额外长通道只传三份 CSV 的压缩快照及双机状态。保留原交互终端。按数据落盘事件更新整组、方法、占卡和重试情况。无新增时合并相同进度的巡检。
3. 范围。仅新增 paper_follow.py 和 test_paper_follow.py，Git 发布范围固定为已有 RESULTS.md、matrix-status.csv、main-summary-f4df24412.csv、completed-methods-f4df24412.csv、record.md。不改变 CPU 汇总、在用 GPU 代码或调度。
4. 标准。保留单机单卡、正式 SHA、输入哈希、整批/尾批与各分母口径。拒绝未通过审计、已绑定设备改变、已发布值变动及不完整数据。仅在 loopspec-test 工作区干净、本地提交与唯一 fork 远端一致、仅有五个指定文件变动时发布。
5. 风险。并发提交、分支变化、包损坏、断连。异常时停止发布并保留现场，禁止强推、跨分支、重连回退和上传原始 JSON。运行树不变。
6. 验证。临时数据、模拟 Git 和本地快照测试，ruff、compileall、diff。独立运维副本拉取，单包只读核对后再连续接收。核对真实发布 SHA 和同卡计数，继续原会话双机巡检。

- 第 16 轮 compileall 通过，ruff 检出 4 处 ISC004。11 项测试中 9 通过，2 项测试环境问题。临时仓库传入 /var 的别名触发了路径保护，模拟 remote 返回值漏设 push URL。未部署，真实快照解包、复算与渲染测试已通过。
## Stage 2 运维第 17 轮（17/10，本窗口不限轮）
1. 目的。让临时 Git 测试正确覆盖真实路径和双 URL 检查。
2. 步骤。仅在测试中固定规范绝对路径并补齐模拟值，给报告段落显式分组。
3. 范围。paper_follow.py、test_paper_follow.py。
4. 标准。拒绝分支、远端、文件越界和脏改动的检查全部保留，隔离仓库可完整发布单次。
5. 风险。不放宽生产路径限制，临时测试只推送临时本地 bare 仓库。
6. 验证。复跑 11 项测试与静态检查，核对后仅独立运维树拉取，先只读再进入持续接收。

### Stage 2 双机快照，12 月 14 日 15:07:34 北京时间

- 已完成 6/120 组，16 组执行中或等待原卡，0 组处于中断状态，98 组待领取。共 63/660 个完整方法点，包含结算组的 42 个，另有 6 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 8 组，结算 0 组，累计派发 245 次，竞争告警 230 次，自动恢复 237 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `f7bfd8b50d01ec65c09aeb0a0ba03a4a20857cc429178266ba5206288206c114`，summary.csv `541420cab8465b7f82eb1c472067ede11efe4630f8fa7f038ffb76ea483dc936`，completed-methods.csv `e5230ff8b176101b932071347645def3a90efe4c0f32236d74c7e3bc61eb55a6`。

- 第 17 轮运维提交 21d725607d108a9a4a7e2a5c6a6425cf539f1948。ruff format --check、ruff check、compileall 和 11 项单测（含临时本地 bare 仓库端到端提交、脏改动、分支和远端拒绝测试）、diff、commit、push、ls-remote 均 exit 0。独立运维副本在 A12 pull --ff-only exit 0，paper_follow.py --send --once 经只读接收端 exit 0。运行树仍为 f4df24412。15:07 先检查 X5 与 A12 的 ControlMaster 52580、57582 和 X5 -W 子通道 57583，再经此连接保留额外轻量数据通道 25342，禁止独立认证回退。A12 发送进程 293736 和本地接收进程 61024 只传输 NFS 压缩汇总与双机统计，无原始 JSON。
- 15:07:34 的首个正式快照由该通道完成本地复算，发布 9e1ab185a1d67b3a39ec0ebaf945de602609d95a，已核对唯一推送目标 loopspec-test、远端提交以及三份 CSV 的 SHA256。新组或方法行到齐时立即处理，若只有重试事件则合并为每小时进度。应用或连接中断时需复核通道状态，NFS 控制器、监控和本地接收独立运行。

### Stage 2 双机快照，12 月 14 日 15:41:00 北京时间

- 已完成 6/120 组，14 组执行中或等待原卡，2 组处于中断状态，98 组待领取。共 63/660 个完整方法点，包含结算组的 42 个，另有 7 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 8 组，结算 0 组，累计派发 312 次，竞争告警 296 次，自动恢复 303 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `34e52b6339d594bc5faa16899858f6004e31ce7ff05867c250bdd591920b375a`，summary.csv `541420cab8465b7f82eb1c472067ede11efe4630f8fa7f038ffb76ea483dc936`，completed-methods.csv `39b3e50864f054acb89f85cb05821e04f3472fbd628d03b07cd7195b3d45a012`。

### Stage 2 双机快照，12 月 14 日 16:41:22 北京时间

- 已完成 6/120 组，15 组执行中或等待原卡，1 组处于中断状态，98 组待领取。共 63/660 个完整方法点，包含结算组的 42 个，另有 7 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 8 组，结算 0 组，累计派发 415 次，竞争告警 395 次，自动恢复 404 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `7e872618e22224c9364ed615403c261951fa8d8fe9ec1687fa4d343658b8108c`，summary.csv `541420cab8465b7f82eb1c472067ede11efe4630f8fa7f038ffb76ea483dc936`，completed-methods.csv `39b3e50864f054acb89f85cb05821e04f3472fbd628d03b07cd7195b3d45a012`。

### Stage 2 双机快照，12 月 14 日 16:44:23 北京时间

- 已完成 6/120 组，16 组执行中或等待原卡，0 组处于中断状态，98 组待领取。共 63/660 个完整方法点，包含结算组的 42 个，另有 8 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 8 组，结算 0 组，累计派发 420 次，竞争告警 398 次，自动恢复 407 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `f7bfd8b50d01ec65c09aeb0a0ba03a4a20857cc429178266ba5206288206c114`，summary.csv `541420cab8465b7f82eb1c472067ede11efe4630f8fa7f038ffb76ea483dc936`，completed-methods.csv `4afa7a5d13c35ab4f335955f85e9158159a13348ce807e12c3ffbe6603ea24ef`。

### Stage 2 双机快照，12 月 14 日 16:59:25 北京时间

- 已完成 6/120 组，17 组执行中或等待原卡，0 组处于中断状态，97 组待领取。共 63/660 个完整方法点，包含结算组的 42 个，另有 9 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 9 组，结算 0 组，累计派发 451 次，竞争告警 429 次，自动恢复 438 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `de106d021540bf0d7c39c890d8aa61f75250ed8026d98fa38fd03982486bf5f6`，summary.csv `541420cab8465b7f82eb1c472067ede11efe4630f8fa7f038ffb76ea483dc936`，completed-methods.csv `87504a17529bab3c0669534047d3a686da22360c93865095788167e3b5c1ff74`。

### Stage 2 双机快照，12 月 14 日 17:13:28 北京时间

- 已完成 6/120 组，17 组执行中或等待原卡，1 组处于中断状态，96 组待领取。共 63/660 个完整方法点，包含结算组的 42 个，另有 10 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 10 组，结算 0 组，累计派发 489 次，竞争告警 464 次，自动恢复 472 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `574ca72102ac606232462a890a54d2dd07dd31f48c56c6847c33a49b301f9a28`，summary.csv `541420cab8465b7f82eb1c472067ede11efe4630f8fa7f038ffb76ea483dc936`，completed-methods.csv `00c8a2509ad311a5893926df55815fa59a56b56f7722964c73aaadd662147b6c`。

### Stage 2 双机快照，12 月 14 日 17:20:29 北京时间

- 已完成 6/120 组，18 组执行中或等待原卡，0 组处于中断状态，96 组待领取。共 63/660 个完整方法点，包含结算组的 42 个，另有 11 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 10 组，结算 0 组，累计派发 499 次，竞争告警 472 次，自动恢复 481 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `6de06a798deb34a5ad1f7d5c005ce16449bd6e39a0b9fd6c0ee98d93947678f4`，summary.csv `541420cab8465b7f82eb1c472067ede11efe4630f8fa7f038ffb76ea483dc936`，completed-methods.csv `567129d98f4860ffc65107e74a6583ce03347415dc28e73298b2543925486f89`。

### Stage 2 双机快照，12 月 14 日 17:22:30 北京时间

- 已完成 6/120 组，18 组执行中或等待原卡，0 组处于中断状态，96 组待领取。共 63/660 个完整方法点，包含结算组的 42 个，另有 13 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 10 组，结算 0 组，累计派发 501 次，竞争告警 475 次，自动恢复 484 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `6de06a798deb34a5ad1f7d5c005ce16449bd6e39a0b9fd6c0ee98d93947678f4`，summary.csv `541420cab8465b7f82eb1c472067ede11efe4630f8fa7f038ffb76ea483dc936`，completed-methods.csv `342d01a17b9e1512afad6ac55a13a7170f314174bdb5fb10d19b0bbb921fab01`。

### Stage 2 双机快照，12 月 14 日 17:25:31 北京时间

- 已完成 6/120 组，18 组执行中或等待原卡，0 组处于中断状态，96 组待领取。共 63/660 个完整方法点，包含结算组的 42 个，另有 14 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 10 组，结算 0 组，累计派发 506 次，竞争告警 479 次，自动恢复 487 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `6de06a798deb34a5ad1f7d5c005ce16449bd6e39a0b9fd6c0ee98d93947678f4`，summary.csv `541420cab8465b7f82eb1c472067ede11efe4630f8fa7f038ffb76ea483dc936`，completed-methods.csv `7bfe472a199532376b19014c34ecf7f9d838a23a4caacdb3f1f1f2fbb3042e65`。

### Stage 2 双机快照，12 月 14 日 17:26:32 北京时间

- 已完成 6/120 组，16 组执行中或等待原卡，2 组处于中断状态，96 组待领取。共 64/660 个完整方法点，包含结算组的 42 个，另有 14 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 10 组，结算 0 组，累计派发 507 次，竞争告警 482 次，自动恢复 489 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `c72f2d3d8eea74fd1b2b5b97372342dedd06658c89c0746dfa6525c3643ce10d`，summary.csv `541420cab8465b7f82eb1c472067ede11efe4630f8fa7f038ffb76ea483dc936`，completed-methods.csv `9dadacf2bf60485cc0c50d7509f89a7402d53270529559628227f7fe6a3a0988`。

- 17:28:33 A13 同卡恢复。MATH-500 B=16、B=8 Greedy 在 full/fg-fixed 启动服务期间被让卡监控中断。对应 bench PID 3146543、3148262，日志 1797240271879989095.log、1797240305194677777.log 位于各组 full/fg-fixed 下。两者均为 exit 1 且末行 KeyboardInterrupt，已逐一核验 launch、exit、launch.yield 的同一 PID、主机、UUID、时间范围、外部进程记录及原锁释放。使用原 dispatch.py main --sha f4df24412… --retry，各自返回 0，保留已有记录。NFS 的 rearm-main__* 日志独立于 watch_claims 的自动 rearm 计数。17:29:10 复查两个主机的共享账本无挂起的 failed.json。
- 截至 02c413036，HumanEval B=1 Greedy AR 已在 A13 GPU-59f5ff86 跑满 164 题，整批 45.93 tok/s。A13 首次跑满一个方法。MATH-500 Greedy B=8、16 的 LCS 各已跑完 496 题，分别为 850.40、1410.09 tok/s，均余 4 题独立尾批。不将尾批待测行计入 64 个完整方法点。

### Stage 2 双机快照，12 月 14 日 17:30:33 北京时间

- 已完成 6/120 组，18 组执行中或等待原卡，0 组处于中断状态，96 组待领取。共 64/660 个完整方法点，包含结算组的 42 个，另有 15 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 10 组，结算 0 组，累计派发 514 次，竞争告警 487 次，自动恢复 493 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `6de06a798deb34a5ad1f7d5c005ce16449bd6e39a0b9fd6c0ee98d93947678f4`，summary.csv `541420cab8465b7f82eb1c472067ede11efe4630f8fa7f038ffb76ea483dc936`，completed-methods.csv `75a2865ca9aacdf868470d242b4bbb5ab55d7aa7ce6a52c8862dc0f17c577263`。

### Stage 2 双机快照，12 月 14 日 17:37:34 北京时间

- 已完成 6/120 组，16 组执行中或等待原卡，2 组处于中断状态，96 组待领取。共 64/660 个完整方法点，包含结算组的 42 个，另有 16 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 10 组，结算 0 组，累计派发 526 次，竞争告警 499 次，自动恢复 503 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `7dbcd70db0edc1117cd8c674056a4b7d7006acc4bb924fdd0f05d3d269862110`，summary.csv `541420cab8465b7f82eb1c472067ede11efe4630f8fa7f038ffb76ea483dc936`，completed-methods.csv `1d98b6bbe6b042fbf807e5c98e18b4305641f78408849fd0c8083c932743a7fe`。

### Stage 2 双机快照，12 月 14 日 17:41:45 北京时间

- 已完成 6/120 组，16 组执行中或等待原卡，2 组处于中断状态，96 组待领取。共 65/660 个完整方法点，包含结算组的 42 个，另有 16 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 10 组，结算 0 组，累计派发 534 次，竞争告警 506 次，自动恢复 508 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `c72f2d3d8eea74fd1b2b5b97372342dedd06658c89c0746dfa6525c3643ce10d`，summary.csv `541420cab8465b7f82eb1c472067ede11efe4630f8fa7f038ffb76ea483dc936`，completed-methods.csv `1268c151f1f8ac86b1f6cae1f787c6a94c44aff38c3a8ed8e39ec2e55582cda2`。

- 18:34 继续核验。额外恢复日志 rearm-main__*.log 共 21 份，均有冻结版环境校验。A12 早先 2 次，A13 MATH-500 Greedy B=8、16 各 8、11 次。A13 从 17:36 至 18:33 的 17 次补充恢复均由已核验的中断记录进入原调度 --retry，exit 0。主表仍以结果和行数为准。A13 HumanEval B=1 Greedy 的 LoopSpec 已完成，整方法共 65 项。

## Stage 2 运维第 18 轮（18/10，本窗口不限轮）
1. 目的。消除启动时因让卡获得 exit 1 造成的待恢复间隔。既有 watch_claims 已处理 -2 和预检占用，保持运行。
2. 步骤。仅补充处理原监控不接管的 exit 1 键盘中断。交叉核验 failed、binding、launch、exit、yield、具体服务器启动栈、原主机和 UUID，已结算、持锁、非中断或证据不完整时跳过。只调用原 dispatch.py main --retry。
3. 范围。新增 paper_rearm.py 及 test_paper_rearm.py。仅运维目录拉取，独立日志，不修改原调度、已运行的任何监控或计时方法。
4. 标准。两机控制器、监控及数据通道不中断。不发送进程信号，不重写原始请求，不改组绑定。普通错误不恢复。
5. 风险。竞争重复恢复、旧日志误匹配、异常掩盖。按精确文件名、PID、时间和返回码限制，重试由原组独占锁保护，非零退出保留并提示。
6. 验证。模拟缺失证据、普通异常、错误 PID、过期及异卡。ruff、compileall、单测、git diff。历史中断只读重放后在 A12/A13 检查实际进程、恢复日志和 NFS 发布状态。

- 第 18 轮运维 06f4cbd7b4a17bfa183ebfb88e19be5c215fa09f。ruff、compileall、12 项单测、git diff --check、commit、push 和远端核对均 exit 0，A12 的共享运维副本 pull --ff-only 成功。18:36:11 两机只读检查和历史回放 exit 0。A12 的 10 个已归档失败中仅 2 个满足条件，A13 的 600 个中仅 19 个满足条件，精确对应之前经人工核验的 21 次启动中断。其他类型的退出不接管。
- 18:36:20 开始，A12 的补充恢复器为 624508，A13 为 3372023，单例锁在正式目录，以 interrupt-a12.log 和 interrupt-a13.log 单独记账。常规恢复器 watch_claims 和测量树均未重启。RESULTS 的自动恢复列沿用常规 guard-a12.log 和 guard-a13.log，补充恢复单列于此。18:36:38 核查各进程在线，额外恢复数 0，后续继续核对。

### Stage 2 双机快照，12 月 14 日 18:42:33 北京时间

- 已完成 6/120 组，18 组执行中或等待原卡，0 组处于中断状态，96 组待领取。共 65/660 个完整方法点，包含结算组的 42 个，另有 16 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 10 组，结算 0 组，累计派发 627 次，竞争告警 595 次，自动恢复 584 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `6de06a798deb34a5ad1f7d5c005ce16449bd6e39a0b9fd6c0ee98d93947678f4`，summary.csv `541420cab8465b7f82eb1c472067ede11efe4630f8fa7f038ffb76ea483dc936`，completed-methods.csv `1268c151f1f8ac86b1f6cae1f787c6a94c44aff38c3a8ed8e39ec2e55582cda2`。

### Stage 2 双机快照，12 月 14 日 18:47:34 北京时间

- 已完成 6/120 组，18 组执行中或等待原卡，0 组处于中断状态，96 组待领取。共 66/660 个完整方法点，包含结算组的 42 个，另有 16 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 10 组，结算 0 组，累计派发 638 次，竞争告警 605 次，自动恢复 594 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `6de06a798deb34a5ad1f7d5c005ce16449bd6e39a0b9fd6c0ee98d93947678f4`，summary.csv `541420cab8465b7f82eb1c472067ede11efe4630f8fa7f038ffb76ea483dc936`，completed-methods.csv `e63e61836d64eef561bf81c21ec5a1a3f96cbfbd39438a3d5987e567bc9852bb`。

- 18:48:26 双机实查第 18 轮补充恢复生效。A13 MATH-500 Greedy B=16 三次、B=8 一次，均为符合要求的启动中断，四次 rearm 均返回 0，B=16 已在 GPU-9fea3133 再派发。A12 补充恢复 0 次。两机原监控与发布进程仍在线，运行 SHA f4df24412。快照 908907ae9 的 HumanEval B=1 Greedy 同卡 164 题 AR、LoopSpec、LCS 各为 45.93、110.45、136.08 tok/s，尚未结算整组。

### Stage 2 双机快照，12 月 14 日 19:36:54 北京时间

- 已完成 6/120 组，18 组执行中或等待原卡，0 组处于中断状态，96 组待领取。共 66/660 个完整方法点，包含结算组的 42 个，另有 17 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 10 组，结算 0 组，累计派发 690 次，竞争告警 652 次，自动恢复 621 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `6de06a798deb34a5ad1f7d5c005ce16449bd6e39a0b9fd6c0ee98d93947678f4`，summary.csv `541420cab8465b7f82eb1c472067ede11efe4630f8fa7f038ffb76ea483dc936`，completed-methods.csv `5d96fca8241290d02e6ed5f27ddf4a75d364bcb3680f3c8f4d31d27553c32d2f`。

### Stage 2 双机快照，12 月 14 日 20:13:21 北京时间

- 已完成 6/120 组，17 组执行中或等待原卡，1 组处于中断状态，96 组待领取。共 66/660 个完整方法点，包含结算组的 42 个，另有 18 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 10 组，结算 0 组，累计派发 763 次，竞争告警 722 次，自动恢复 664 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `574ca72102ac606232462a890a54d2dd07dd31f48c56c6847c33a49b301f9a28`，summary.csv `541420cab8465b7f82eb1c472067ede11efe4630f8fa7f038ffb76ea483dc936`，completed-methods.csv `d59dbb33cb720d33a3fe9195448bbc04fb298c0d3abd8940aaa8262712eaa1e9`。

### Stage 2 双机快照，12 月 14 日 20:39:37 北京时间

- 已完成 6/120 组，18 组执行中或等待原卡，0 组处于中断状态，96 组待领取。共 66/660 个完整方法点，包含结算组的 42 个，另有 19 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 10 组，结算 0 组，累计派发 800 次，竞争告警 757 次，自动恢复 675 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `6de06a798deb34a5ad1f7d5c005ce16449bd6e39a0b9fd6c0ee98d93947678f4`，summary.csv `541420cab8465b7f82eb1c472067ede11efe4630f8fa7f038ffb76ea483dc936`，completed-methods.csv `788d4172f144b84c5403e5294b1564cc479d587bd515c341a1020dd067da71a1`。

### Stage 2 原卡恢复与进程核验，12 月 14 日 20:48 北京时间

- 在 A13 的 Ouro-2.6B-Thinking Greedy 生成阶段，HumanEval B=1 的 fg-fixed 进程 3580216、3783971、3829856 和 MATH-500 B=8 的 fg-fixed 进程 3653748、3711138 因让卡中断。已逐项核对相同主机、UUID、启动和让卡记录、退出日志中的 KeyboardInterrupt 与未锁定状态，用冻结版 dispatch.py main --retry 将原组恢复到原卡队列，五次返回 0。重试日志在正式根目录 rearm-main__*.log，原始批记录保留。20:47:09 HumanEval 已写入 74/164 题，MATH-500 已完成整批 496 题，888.70 tok/s，余 4 题未结算。独立启动中断恢复器累计 A13 79 次成功，A12 0 次，均无非零返回。
- A13 的 MATH-500 B=8 Greedy full/fg-cost 在让卡后的两次启动残留了已被 PID 1 接管、仍占用 GPU-1264edf7-8c15-8b2e-b454-a4c38b2f1978 的本任务 scheduler。逐项核实 UID、工作目录、命令、GPU 掩码、PGID/SID、服务 stdout、冻结 SHA、绑定与 launch/exit/yield、父进程消失、无活跃锁，再经 pidfd 分别仅向 3851830（服务 3850649，批记录 1797252032433271240）和 3866384（服务 3865569，批记录 1797252252403175895）发单进程 TERM。20:44:03、20:47:36 返回 0，复查两进程已消失，原卡先后重新派发 3864530、3876452。没有向其他任务或进程组发信号。A12 仍全部有其他计算进程，继续等待原卡。
- 只做运行恢复与证据记录，沿用冻结版 f4df24412，不改变推理、门禁或正式样本。继续检查两机所有 GPU、子进程和分组日志。

## Stage 2 运维第 19 轮（19/10，本窗口不限轮）

1. 目的。20:44、20:47 两个脱离服务的 scheduler 仍在占卡。21:04:56 A13 MATH-500 B=8 Sampling 的 LCS 也有同类残留 3949133，在批进程退出约 64 秒后自行结束。缩短本任务主动让卡后仍在初始化的遗留占用。
2. 步骤。独立检查 bench 的 launch、yield 和 exit、冻结绑定、服务日志及 /proc，仅在服务和批进程都已退出、scheduler 被 PID 1 接管、无活动组锁、GPU 进程身份匹配时，经过两次复验以 pidfd 单发 TERM。无 KILL、进程组信号、GPU 管理操作或自动修改账本。
3. 范围。本实验目录新增 paper_release.py 与 test_paper_release.py，仅在独立运维副本部署。保留 watch_claims、reap_detokenizer、控制器、原卡续跑和推理版本 f4df24412。
4. 标准。完整归属证据的遗留子进程可被识别，缺证、其他 UID、不同 UUID、活动进程、已完成组及未让卡服务一律不处理。每个匹配事件在正式目录保留时间、PID、服务、退出记录和绑定。
5. 风险。防 PID 重用、过期 launch、跨机同 PID 与 NFS 状态竞态。校验 PGID、SID、父进程、UID、路径、命令、掩码和 GPU PID。留出退出宽限期，任一检查失败跳过。禁止操作其他作业或训练进程。
6. 验证。先在本地运行 ruff、compileall、unittest（合成进程树正反例、重复动作和二次核验）及 git diff --check，再由 loopspec-test push、运维副本 pull --ff-only，A12/A13 先运行只读模式，确认冻结树、原监控和 GPU 状态后部署。检查真实让卡日志及退出时间，不为验证占用任何 GPU。

- 运维 19/10 本地候选未提交或上线。ruff format --check exit 0，ruff check exit 1，限于 test_paper_release.py 的 15 项 C408。单独执行 python3 -m unittest test_paper_release test_paper_rearm test_paper_follow test_paper_progress test_watch_claims test_reap_detokenizer，15 项通过，exit 0。进入下一轮处理测试代码格式。

## Stage 2 运维第 20 轮（20/10，本窗口不限轮）

1. 目的。消除第 19 轮测试静态检查 C408。
2. 步骤。只将 15 处构造字典的调用替换为字典字面量，检查实际差异。
3. 范围。仅改 test_paper_release.py，保留第 19 轮新增的巡检脚本原样。
4. 标准。保持测试数据、断言和巡检行为，静态检查与全部 15 项测试通过。
5. 风险。检查字段遗漏，继续执行上一轮的所有身份和锁限制。
6. 验证。ruff format --check、ruff check、compileall、unittest、git diff --check，通过后按第 19 轮的双机只读、核实后部署和日志复核计划执行。

- 运维 20/10 已完成。提交 cb5d4f29f9d6931a48659e3d6f62582c9f8f64a3，ruff format --check、ruff check、compileall、上述 15 项单测、git diff --check、commit、push、ls-remote 和独立运维副本 git pull --ff-only 均 exit 0。在 A12/A13 的冻结运行树、空 CUDA 掩码下分别运行 python -m unittest test_paper_release 和 paper_release.py 只读模式，均 exit 0。确认原控制器和监控正常后启用 paper_release.py --execute，A12 840257、A13 3974221。日志与单实例锁保存在正式目录，推理代码无变化。
- 21:09:53 首次实际命中 A13 GPU-9fea3133 的 MATH-500 B=16 Greedy full/fg-cost。启动期间让卡，批进程 3969195 和服务 3971901 均已退出，批记录 1797253711964488316。退出 6.33 秒后仅向已核实的本任务残留 scheduler 3973924 发送一次 TERM。21:10:06 进程与 GPU PID 均已消失，21:10:10 原 UUID 重新派发 3977727。A12 没有匹配事件。后续以 release-a12.log 和 release-a13.log 追溯，不操作训练或未知进程。
- A13 已新增 MBPP B=1 Greedy 绑定 GPU-59f5ff86。HumanEval B=1 Greedy fg-fixed 在两次生成让卡（3898495、3916319）后分别于 20:56:51、21:01:14 经 dispatch.py main --retry 返回 0，已保存 138/164 题。21:09:44 除表内 watch_claims 恢复外，启动中断补充恢复器累计 94 次均返回 0。

### Stage 2 双机快照，12 月 14 日 21:09:43 北京时间

- 已完成 6/120 组，19 组执行中或等待原卡，0 组处于中断状态，95 组待领取。共 66/660 个完整方法点，包含结算组的 42 个，另有 19 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 11 组，结算 0 组，累计派发 860 次，竞争告警 812 次，自动恢复 704 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `f6e88d9d39826863b08aec5fb656d0ff1be3f116d80d80deee7314308abf6550`，summary.csv `541420cab8465b7f82eb1c472067ede11efe4630f8fa7f038ffb76ea483dc936`，completed-methods.csv `788d4172f144b84c5403e5294b1564cc479d587bd515c341a1020dd067da71a1`。

### Stage 2 双机快照，12 月 14 日 21:40:10 北京时间

- 已完成 6/120 组，19 组执行中或等待原卡，0 组处于中断状态，95 组待领取。共 66/660 个完整方法点，包含结算组的 42 个，另有 19 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 11 组，结算 0 组，累计派发 946 次，竞争告警 895 次，自动恢复 748 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `f6e88d9d39826863b08aec5fb656d0ff1be3f116d80d80deee7314308abf6550`，summary.csv `541420cab8465b7f82eb1c472067ede11efe4630f8fa7f038ffb76ea483dc936`，completed-methods.csv `788d4172f144b84c5403e5294b1564cc479d587bd515c341a1020dd067da71a1`。

### Stage 2 双机快照，12 月 14 日 21:50:13 北京时间

- 已完成 6/120 组，19 组执行中或等待原卡，0 组处于中断状态，95 组待领取。共 67/660 个完整方法点，包含结算组的 42 个，另有 19 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 11 组，结算 0 组，累计派发 965 次，竞争告警 913 次，自动恢复 756 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `f6e88d9d39826863b08aec5fb656d0ff1be3f116d80d80deee7314308abf6550`，summary.csv `541420cab8465b7f82eb1c472067ede11efe4630f8fa7f038ffb76ea483dc936`，completed-methods.csv `0e4af9fda9b4d5c107d0b9777b3f60b152f8399bde3a8567f4fcbc826f00f8d6`。

- 12 月 14 日 22:13:42 北京时间，A13 轮询 179725762 一次派发三张新空闲卡。Ouro-2.6B-Thinking 的 MBPP Sampling B=1 绑定 GPU-5c246b45，BBH Greedy、Sampling B=1 分别绑定 GPU-16632623、GPU-ed8ecaa8。约 19 秒后均有其他作业进入，三个 AR 启动进程 6334、6407、6409 均有让卡记录并退出 -2，未计为实测完成。22:18:32 复查无 failed.json，22 组已绑定未结算，当时 16 张卡均有其他计算进程。
- HumanEval B=1 Greedy fg-fixed 批进程 3977823 让卡后原组重试已于 21:13:45 返回 0，21:50 的 dda25c220 收录 164 题，整批吞吐 129.14 tok/s，同卡 2.81 倍。至 22:18:32 A13 另有 153 次启动中断恢复返回 0，17 个已核实的本任务启动残留通过单进程 TERM 释放，A12 两类均为 0。按原 UUID 等待续跑。

### Stage 2 双机快照，12 月 14 日 22:18:20 北京时间

- 已完成 6/120 组，22 组执行中或等待原卡，0 组处于中断状态，92 组待领取。共 67/660 个完整方法点，包含结算组的 42 个，另有 19 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 14 组，结算 0 组，累计派发 982 次，竞争告警 931 次，自动恢复 764 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `8a42a64438dcdee491a39e003e2fb46900bc28b8abe576e69a4baaf67ea19c31`，summary.csv `541420cab8465b7f82eb1c472067ede11efe4630f8fa7f038ffb76ea483dc936`，completed-methods.csv `0e4af9fda9b4d5c107d0b9777b3f60b152f8399bde3a8567f4fcbc826f00f8d6`。

### Stage 2 双机快照，12 月 14 日 22:50:37 北京时间

- 已完成 6/120 组，20 组执行中或等待原卡，2 组处于中断状态，92 组待领取。共 67/660 个完整方法点，包含结算组的 42 个，另有 19 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 14 组，结算 0 组，累计派发 1022 次，竞争告警 969 次，自动恢复 789 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `fd084fdf621075ac6026257f7647caeda583941d2cc6fd22be77b4b8d218fed5`，summary.csv `541420cab8465b7f82eb1c472067ede11efe4630f8fa7f038ffb76ea483dc936`，completed-methods.csv `0e4af9fda9b4d5c107d0b9777b3f60b152f8399bde3a8567f4fcbc826f00f8d6`。

- 12 月 14 日 22:46:23 A13 的 HumanEval B=1 Greedy fg-cost 生成中断 98538 在原卡恢复排队，dispatch.py main --retry 返回 0。23:21:51 同组后一次启动中断的恢复返回 1，已归档 failure-1797261711579698188.json，异常发生在 lease 清理阶段的 rmdir，报 ENOTEMPTY。两机均确认组锁目录 inode 811665947 为空、无 owner，批记录 1797261602989714351 已退出，批进程 245887、服务 247170 及其子进程组不存在，全部启动记录都有对应退出记录。
- 安全复核过程中遇到原卡另有任务，未修改任何锁。23:26:00 再查同一空目录已持续 248 秒，GPU 侧仅有本任务 pmon 的独立保护锁。仅对已核验的无主空分组目录执行 rmdir 返回 0，未释放设备保护锁。23:26:46 复查无空锁或未恢复的 failed.json。保留 14 题及原 GPU-59f5ff86 绑定。A13 启动中断补充恢复累计 195 次返回 0、上述 1 次返回 1，另有 32 次核验后释放本任务残留 scheduler。持续检查长时间无主的空锁与未结算组。

### Stage 2 双机快照，12 月 14 日 23:26:45 北京时间

- 已完成 6/120 组，22 组执行中或等待原卡，0 组处于中断状态，92 组待领取。共 67/660 个完整方法点，包含结算组的 42 个，另有 19 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 14 组，结算 0 组，累计派发 1112 次，竞争告警 1049 次，自动恢复 838 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `8a42a64438dcdee491a39e003e2fb46900bc28b8abe576e69a4baaf67ea19c31`，summary.csv `541420cab8465b7f82eb1c472067ede11efe4630f8fa7f038ffb76ea483dc936`，completed-methods.csv `0e4af9fda9b4d5c107d0b9777b3f60b152f8399bde3a8567f4fcbc826f00f8d6`。

- 23:27:11 复查原 GPU-59f5ff86 已再派发 283716，HumanEval B=1 Greedy 的 fg-cost 启动记录为 1797262031979121796，前 14 题保留。23:27:41 至 23:28:12 A13 另认领了 Ouro-2.6B-Thinking 的 MT-Bench Greedy、Sampling（GPU-5c246b45、GPU-ed8ecaa8），以及 Ouro-1.4B-Thinking 的 GSM8K Greedy（GPU-16632623）。三组均为 B=1，均按 AR 先行，尚未结算。Ouro-1.4B-Thinking 的 DFlash2 权重仍待训练，不在本轮方法数内。

### Stage 2 双机快照，12 月 14 日 23:30:06 北京时间

- 已完成 6/120 组，25 组执行中或等待原卡，0 组处于中断状态，89 组待领取。共 67/660 个完整方法点，包含结算组的 42 个，另有 19 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 17 组，结算 0 组，累计派发 1132 次，竞争告警 1070 次，自动恢复 853 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `2db11617952f1569a4345ac29964d3804f7b758f577c76165fc8168276d96123`，summary.csv `541420cab8465b7f82eb1c472067ede11efe4630f8fa7f038ffb76ea483dc936`，completed-methods.csv `0e4af9fda9b4d5c107d0b9777b3f60b152f8399bde3a8567f4fcbc826f00f8d6`。

## Stage 2 运维第 21 轮（21/10，本窗口不限轮）

- 23:35:11 两机轮询均发现 /homes/ruoxi07/models/Ouro-1.4B-Thinking-DFlash2。完整 1 epoch，13961 step、893469 行，最终离线验证 1232 样本。双机只读核对导出清单全部 7 个产物、81 个 BF16 张量及 tokenizer，均 exit 0。目标文件路径虽不同，训练目标 /homes/ruoxi07/models/Ouro-1.4B-Thinking 与主表 ROOT/assets/Ouro-1.4B-Thinking 对应的 9 个文件逐项 SHA256 相同，权重为 6730581fd366f6d1689728c61637520228385cdfc17c0b24f19aa840b00565fb。草稿权重 b0425e9305dcb921112d8fd8390f65a3f240c6baae26bc1ac456bc5a269b9ce2，清单 0586e851d1d3aca313f7cb45001337a9422e649f0d32ef460e02cde8481fa6ec。4 圈、24 个物理层，取最后一圈 [1,6,11,16,21]。离线验证不是本次服务测试。
1. 目的。对新训好的 1.4B Pure DFlash2 和 LCSH 恢复补测资格，保持原 120 组配对、660 个冻结方法点与推理提交原样。
2. 步骤。核验模型、完整导出和 target，再构造 30 个既有分组的独立补测账本。引用原 AR 与 LCS 就绪状态，不改动主表的 binding、job 和方法列表。补测正式启动前另核验短样本与受保护派工。
3. 范围。本实验目录 bench.py 的 DFlash2 权重准入、paper_ouro14.py 和 test_paper_ouro14.py，以及轻量补测状态和文档。封版目录不 pull，运维脚本单独通过 Git 同步。
4. 标准。双机校验通过，30 个原组共 60 个新增方法点，保持两模式和原批量。只允许相同 host、UUID、原输入与目标，完整 AR 及 LCS 之前不记补测成功。
5. 风险。拒绝变更或未训完的权重、缺少原始 AR 的比值和跨设备拼接。冻结账本内的 pending DFlash2 training 是封版时状态，新增资格单独标注，避免改写已有 660 个点及防重跑约束。
6. 验证。ruff、compileall、unittest 及 git diff --check，远端在 A12/A13 脱离 GPU 的进程检查清单、原组绑定、/generate 参数与输出状态。保留同卡控制器和现有监控。

- 21/10 提交 ed3095adda91939ba1e3d3fc8b775aa3610e6953，ruff、compileall、19 项本地测试、diff、push、NFS 运维副本 pull --ff-only exit 0。两机运行 python -m unittest test_paper_ouro14 后执行 paper_ouro14.py --write，A13 exit 0（29 组待绑定，1 组待 AR），A12 临时文件相同字节数快速覆盖反例失败，测试 exit 1，未执行写入。元数据缓存不可靠，尚不启用补测。真实权重全程只读。

## Stage 2 运维第 22 轮（22/10，本窗口不限轮）

1. 目的。防止同尺寸、时间戳相同的文件改写沿用旧摘要。
2. 步骤。移除元数据索引缓存，每次从文件流计算 SHA256 并核对前后文件标识与时间。
3. 范围。仅 paper_ouro14.py 校验逻辑，原有反例及准入标准不变。
4. 标准。两机等长替换反例必须被拒，正式文件通过，全量 30 组原始状态落盘。
5. 风险。多次读取权重仅在准备和启动时发生，计时区间不变。
6. 验证。重跑 21/10 的全部命令，检查 NFS 产物及原监控，双机均验证后再推进新增方法。

- 22/10 提交 2f86a40de42699bc9180e9543a2d5416cc801ab9。本地 ruff、compileall、19 项单测、diff、commit、push、ls-remote、A12 独立运维副本 pull --ff-only exit 0。23:44:41 开始两机重跑，test_paper_ouro14 四项均过，paper_ouro14.py --write 两机均 exit 0。验证 9 个 target 文件、7 个导出文件和两种方法五种批量的服务参数。正式目录下 ouro14-dflash2-b0425e9305dc 有双机 verified-*.json 和 base-eligibility.csv（SHA256 76543538d80ffb3c6273d00b05af15ffe78bf27a0b044445ce455513fd9d4d48），30 组中 29 组待绑定，GSM8K Greedy 已绑定 A13 GPU-16632623，待 AR。补测 0/60，不能将离线训练评估或服务命令验证计为实测。

### Stage 2 双机快照，12 月 14 日 23:51:21 北京时间

- 已完成 6/120 组，22 组执行中或等待原卡，3 组处于中断状态，89 组待领取。共 67/660 个完整方法点，包含结算组的 42 个，另有 19 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 17 组，结算 0 组，累计派发 1220 次，竞争告警 1156 次，自动恢复 929 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `af5869260965fd02b6a500234fbbd92c3f282b16a6f50d985b4b4de392725a38`，summary.csv `541420cab8465b7f82eb1c472067ede11efe4630f8fa7f038ffb76ea483dc936`，completed-methods.csv `0e4af9fda9b4d5c107d0b9777b3f60b152f8399bde3a8567f4fcbc826f00f8d6`。

### Stage 2 双机快照，12 月 15 日 00:51:47 北京时间

- 已完成 6/120 组，25 组执行中或等待原卡，0 组处于中断状态，89 组待领取。共 67/660 个完整方法点，包含结算组的 42 个，另有 19 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 17 组，结算 0 组，累计派发 1326 次，竞争告警 1257 次，自动恢复 1005 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `2db11617952f1569a4345ac29964d3804f7b758f577c76165fc8168276d96123`，summary.csv `541420cab8465b7f82eb1c472067ede11efe4630f8fa7f038ffb76ea483dc936`，completed-methods.csv `0e4af9fda9b4d5c107d0b9777b3f60b152f8399bde3a8567f4fcbc826f00f8d6`。

### Stage 2 双机快照，12 月 15 日 01:52:11 北京时间

- 已完成 6/120 组，25 组执行中或等待原卡，0 组处于中断状态，89 组待领取。共 67/660 个完整方法点，包含结算组的 42 个，另有 19 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 17 组，结算 0 组，累计派发 1415 次，竞争告警 1347 次，自动恢复 1074 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `2db11617952f1569a4345ac29964d3804f7b758f577c76165fc8168276d96123`，summary.csv `541420cab8465b7f82eb1c472067ede11efe4630f8fa7f038ffb76ea483dc936`，completed-methods.csv `0e4af9fda9b4d5c107d0b9777b3f60b152f8399bde3a8567f4fcbc826f00f8d6`。

### Stage 2 双机快照，12 月 15 日 02:52:26 北京时间

- 已完成 6/120 组，25 组执行中或等待原卡，0 组处于中断状态，89 组待领取。共 67/660 个完整方法点，包含结算组的 42 个，另有 19 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 17 组，结算 0 组，累计派发 1482 次，竞争告警 1413 次，自动恢复 1132 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `2db11617952f1569a4345ac29964d3804f7b758f577c76165fc8168276d96123`，summary.csv `541420cab8465b7f82eb1c472067ede11efe4630f8fa7f038ffb76ea483dc936`，completed-methods.csv `0e4af9fda9b4d5c107d0b9777b3f60b152f8399bde3a8567f4fcbc826f00f8d6`。

### Stage 2 双机快照，12 月 15 日 03:16:32 北京时间

- 已完成 6/120 组，25 组执行中或等待原卡，0 组处于中断状态，89 组待领取。共 68/660 个完整方法点，包含结算组的 42 个，另有 19 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 17 组，结算 0 组，累计派发 1492 次，竞争告警 1424 次，自动恢复 1132 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `2db11617952f1569a4345ac29964d3804f7b758f577c76165fc8168276d96123`，summary.csv `541420cab8465b7f82eb1c472067ede11efe4630f8fa7f038ffb76ea483dc936`，completed-methods.csv `452e19e89623e9b5fb1457a223f45f5b9f41ac54c204be3a6983554b24be0f21`。

### Stage 2 双机快照，12 月 15 日 04:16:56 北京时间

- 已完成 6/120 组，25 组执行中或等待原卡，0 组处于中断状态，89 组待领取。共 68/660 个完整方法点，包含结算组的 42 个，另有 19 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 17 组，结算 0 组，累计派发 1554 次，竞争告警 1487 次，自动恢复 1171 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `2db11617952f1569a4345ac29964d3804f7b758f577c76165fc8168276d96123`，summary.csv `541420cab8465b7f82eb1c472067ede11efe4630f8fa7f038ffb76ea483dc936`，completed-methods.csv `452e19e89623e9b5fb1457a223f45f5b9f41ac54c204be3a6983554b24be0f21`。

### Stage 2 双机快照，12 月 15 日 05:17:10 北京时间

- 已完成 6/120 组，25 组执行中或等待原卡，0 组处于中断状态，89 组待领取。共 68/660 个完整方法点，包含结算组的 42 个，另有 19 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 17 组，结算 0 组，累计派发 1611 次，竞争告警 1543 次，自动恢复 1199 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `2db11617952f1569a4345ac29964d3804f7b758f577c76165fc8168276d96123`，summary.csv `541420cab8465b7f82eb1c472067ede11efe4630f8fa7f038ffb76ea483dc936`，completed-methods.csv `452e19e89623e9b5fb1457a223f45f5b9f41ac54c204be3a6983554b24be0f21`。

### Stage 2 双机快照，12 月 15 日 05:37:25 北京时间

- 已完成 6/120 组，23 组执行中或等待原卡，2 组处于中断状态，89 组待领取。共 68/660 个完整方法点，包含结算组的 42 个，另有 20 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 17 组，结算 0 组，累计派发 1638 次，竞争告警 1568 次，自动恢复 1218 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `e07f1a05d8038a00c1fb5da70f721a4ea56ac50e2c20de7b6be5c1e054c8abf5`，summary.csv `541420cab8465b7f82eb1c472067ede11efe4630f8fa7f038ffb76ea483dc936`，completed-methods.csv `6b787dc4d5db6cd0d9ddaaad70c838147748a6aae350955dfce975ad282079b4`。

### Stage 2 双机快照，12 月 15 日 06:37:39 北京时间

- 已完成 6/120 组，25 组执行中或等待原卡，0 组处于中断状态，89 组待领取。共 68/660 个完整方法点，包含结算组的 42 个，另有 20 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 17 组，结算 0 组，累计派发 1751 次，竞争告警 1676 次，自动恢复 1327 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `2db11617952f1569a4345ac29964d3804f7b758f577c76165fc8168276d96123`，summary.csv `541420cab8465b7f82eb1c472067ede11efe4630f8fa7f038ffb76ea483dc936`，completed-methods.csv `6b787dc4d5db6cd0d9ddaaad70c838147748a6aae350955dfce975ad282079b4`。

- 12 月 15 日 07:35:06 北京时间，X5 通道和两机控制器仍在线，冻结版本 f4df24412。A12 仍有 8 张其他作业卡，原卡未解锁。A13 自启动起 watch_claims 恢复 1427 次，启动中断补充恢复 338 次成功，另 1 次为此前已查清的 NFS 空分组锁。reap_detokenizer 累计释放本任务已核实的 CPU 孤儿 440 个，paper_release 累计释放已核实的本任务孤立 scheduler 223 个，无巡检异常。以上都是恢复事件，不能当作完成的组或方法。
- A13 MBPP B=1 Sampling AR 在 GPU-5c246b45 完成 500 题，63,500 个 decode token，整批与活跃行均为 46.50 tok/s。MATH-500 B=16 Greedy 在 GPU-9fea3133 完成 fg-cost 的 496 题整批，吞吐 1456.31 / 1788.65 tok/s（整批 / 活跃行），接受长度 4.479，同卡整批 AR 618.95 tok/s，倍率 2.353，尚有 4 题尾批。BBH B=1 两种模式 AR 各已写 37、43 题，MBPP Sampling LoopSpec 已写 4 题，以上未完方法不提前结算。1.4B 首个 GSM8K 组仍待 AR。

### Stage 2 双机快照，12 月 15 日 07:34:34 北京时间

- 已完成 6/120 组，24 组执行中或等待原卡，1 组处于中断状态，89 组待领取。共 68/660 个完整方法点，包含结算组的 42 个，另有 20 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 17 组，结算 0 组，累计派发 1854 次，竞争告警 1775 次，自动恢复 1429 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `38cc72570735d57603ade02cc5ccee6e8c77c7edf0aa57c8640e1d30195a7aa2`，summary.csv `541420cab8465b7f82eb1c472067ede11efe4630f8fa7f038ffb76ea483dc936`，completed-methods.csv `6b787dc4d5db6cd0d9ddaaad70c838147748a6aae350955dfce975ad282079b4`。

### Stage 2 双机快照，12 月 15 日 07:37:45 北京时间

- 已完成 6/120 组，24 组执行中或等待原卡，1 组处于中断状态，89 组待领取。共 68/660 个完整方法点，包含结算组的 42 个，另有 20 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 17 组，结算 0 组，累计派发 1861 次，竞争告警 1784 次，自动恢复 1437 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `d4ecdbb1c1a3d4862a9fdf725a565c458cbd129215e3b5029f23dd33d139eb11`，summary.csv `541420cab8465b7f82eb1c472067ede11efe4630f8fa7f038ffb76ea483dc936`，completed-methods.csv `6b787dc4d5db6cd0d9ddaaad70c838147748a6aae350955dfce975ad282079b4`。

### Stage 2 双机快照，12 月 15 日 08:38:32 北京时间

- 已完成 6/120 组，25 组执行中或等待原卡，0 组处于中断状态，89 组待领取。共 68/660 个完整方法点，包含结算组的 42 个，另有 20 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 17 组，结算 0 组，累计派发 1972 次，竞争告警 1884 次，自动恢复 1540 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `2db11617952f1569a4345ac29964d3804f7b758f577c76165fc8168276d96123`，summary.csv `541420cab8465b7f82eb1c472067ede11efe4630f8fa7f038ffb76ea483dc936`，completed-methods.csv `6b787dc4d5db6cd0d9ddaaad70c838147748a6aae350955dfce975ad282079b4`。

## Stage 2 运维第 23 轮（23/10，本窗口不限轮）

- 12 月 15 日 09:17 复用 X5 ControlMaster 52580 经 -W 52583 和 A10 master 52582 建立本对话 PTY 68916，远端 shell 2234397。8 张 NVIDIA A100-SXM4-80GB，0–3 均为 0 MiB、0%、无 compute 且 pmon 空，4–7 均有训练进程，永久排除后四张卡。NFS s1-ib:/data_raid5/NFS/home nfs4 同挂载。首次分页器截断 export，补全环境后 identity 和四模型、适配器、七套冻结输入检查 exit 0，sglang.__file__ 为 /homes/ruoxi07/repo/sglang-fg-01a26ffa-paper/python/sglang/__init__.py，与正式 approval.json 完全一致。
1. 目的。按新指令将 A10 只加到 Stage 2，保持冻结 SHA、原门禁和 120 组、660 点及后续补测。
2. 步骤。A10 每次独立查 8 卡并验证同 tick 证据，限定现场确认的 0–3 号卡物理 UUID，A12/A13 保持双机配对。先部署让卡、pmon 和残留保护，再放行四卡。优先 1.4B、Huginn、Raven 短组。三机汇总沿用 NFS 快照及防回退校验。
3. 范围。实验目录 safety.py、dispatch.py、report.py、watch_claims.py、paper_monitor.py、paper_follow.py、paper_progress.py、paper_rearm.py、paper_release.py、reap_detokenizer.py、paper_ouro14.py 及相应测试和记录。运行时仅使用原冻结树 f4df24412，无 python/sglang 修改。
4. 标准。仅四个授权 UUID 可承接 A10 任务，保持组内同机同卡，新增组都来自未领取组。原 6 组、68 方法点、20 个待尾批方法和全部绑定不可变，已有 A12/A13 控制与保护继续工作。
5. 风险。跨主机竞领、旧版汇总拒绝 A10、过期设备快照、占用中途变化。复用共享排他锁并在启动前复查；仅本任务经身份校验的进程可让卡。禁止触碰另外四卡及其他作业。
6. 验证。单测、静态检查、diff、Git 同步，三机查核 frozen env 和保护进程，核对新 claim、日志、同 UUID 和三机汇总，持续对应主表与 1.4B 的同卡补测。

### Stage 2 主表快照，12 月 15 日 09:24:04 北京时间

- 已完成 6/120 组，29 组执行中或等待原卡，1 组处于中断状态，84 组待领取。共 68/660 个完整方法点，包含结算组的 42 个，另有 20 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 17 组，结算 0 组，累计派发 2047 次，竞争告警 1954 次，自动恢复 1615 次。A10 绑定 5 组，结算 0 组，累计派发 5 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `992770b9a5328bbca0478b48e2c3ecadd0a082b79d29385860d1ed3524723e96`，summary.csv `541420cab8465b7f82eb1c472067ede11efe4630f8fa7f038ffb76ea483dc936`，completed-methods.csv `6b787dc4d5db6cd0d9ddaaad70c838147748a6aae350955dfce975ad282079b4`。

- 23/10 提交 62d972b247c5378a5add92a270218c52141ee2f0，本地 38 项单测、ruff、compileall、Git 核验与 push、运维树 pull --ff-only、A10 三项单测及门禁一致性均 exit 0。A10 独立控制器 2245274，watch_claims 2246216，reap_detokenizer 2246233，paper_rearm 2246261，paper_release 2246274，pmon 2246283。09:22:22 同时领取四个 AIME25 B=1 组，0、3 号卡为 Ouro-1.4B Greedy 和 Sampling，1 号 Huginn Greedy，2 号 Raven Greedy。另四卡未入调度。A12/A13 原控制和保护进程持续运行。原双机快照进程遇到 A10 绑定拒绝，三机只读复测保留 6 组、68 点、88 行、42 结算行后，只换本任务 CPU 汇总进程 213666 和发送端 293736，旧接收端因切流退出 1。三机汇总 PID 2226609，新发布 05043feb8。A10 两个 Ouro 及 Huginn 均解码；Raven 首次启动因 PATH 无 ninja 退出，独立记录。

## Stage 2 运维第 24 轮（24/10，本窗口不限轮）

1. 目的。修复 A10 启动环境缺失 ninja 导致 Raven RoPE JIT 无法运行。
2. 步骤。沿用 A12/A13 现场核实的两个虚拟环境 bin 搜索顺序及按主机分开的 Triton 缓存，保持 CUDA_HOME、动态库和推理参数。
3. 范围。仅实验 safety.py 的 A10 子进程环境与 test_paper_a10.py，原控制器和显卡进程不换。
4. 标准。A10 子进程可执行原 ninja，在同一 UUID 恢复 Raven，不覆盖已生成数据。
5. 风险。防误用系统 Python、重复重试及串卡，仅通过 --retry 恢复已核验的失败，不安装软件。
6. 验证。ruff、compileall、全组运维单测、git diff、push/pull，A10 fast_env 下检查 ninja 位置和版本，核实重试凭证、服务日志和设备号。

- 24/10 未上线。ruff、compileall exit 0，39 项测试中 38 项通过，test_paper_follow 因新增 A10 绑定后样例仍为双机被 missing host 拒绝，unittest exit 1。实际三机快照已通过。Raven Sampling 同样缺少 ninja，保留两次记录。

## Stage 2 运维第 25 轮（25/10，本窗口不限轮）

1. 目的。让发布测试覆盖真实三机状态。
2. 步骤。由三个受支持的主机构造测试样例，补充有 A10 绑定却缺失 A10 采样的拒绝断言。
3. 范围。仅 test_paper_follow.py，带上第 24 轮的 A10 环境与测试。
4. 标准。39 项全过，覆盖缺 host、错卡、旧证据拒绝。
5. 风险。不得改变实际验证逻辑，不丢弃既有绑定。
6. 验证。复跑 24/10 命令，核验正式目录和 A10 原卡恢复。

### Stage 2 主表快照，12 月 15 日 09:27:05 北京时间

- 已完成 6/120 组，28 组执行中或等待原卡，3 组处于中断状态，83 组待领取。共 72/660 个完整方法点，包含结算组的 42 个，另有 20 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 17 组，结算 0 组，累计派发 2051 次，竞争告警 1959 次，自动恢复 1619 次。A10 绑定 6 组，结算 0 组，累计派发 6 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `dac1ec7a6bb62ab13af136292f57181ab138218aef4e0df7b55a5b1a0422cfea`，summary.csv `541420cab8465b7f82eb1c472067ede11efe4630f8fa7f038ffb76ea483dc936`，completed-methods.csv `c5d5c3418de53af0f53ddbe45f7457ef028b119bcc18d46124918345a2f550cf`。

### Stage 2 主表快照，12 月 15 日 09:28:15 北京时间

- 已完成 6/120 组，29 组执行中或等待原卡，2 组处于中断状态，83 组待领取。共 74/660 个完整方法点，包含结算组的 42 个，另有 20 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 17 组，结算 0 组，累计派发 2054 次，竞争告警 1962 次，自动恢复 1622 次。A10 绑定 6 组，结算 0 组，累计派发 6 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `b27812c3462b45d9fe3112a0efaa836559deecd464289b091164e6ca85e538f5`，summary.csv `541420cab8465b7f82eb1c472067ede11efe4630f8fa7f038ffb76ea483dc936`，completed-methods.csv `bc8148dc6a91e9c93600376680384b3e75aee39fcd1119a3c5f1397d527154ec`。

### Stage 2 主表快照，12 月 15 日 09:29:16 北京时间

- 已完成 6/120 组，31 组执行中或等待原卡，0 组处于中断状态，83 组待领取。共 76/660 个完整方法点，包含结算组的 42 个，另有 20 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 17 组，结算 0 组，累计派发 2057 次，竞争告警 1963 次，自动恢复 1624 次。A10 绑定 6 组，结算 0 组，累计派发 6 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `1d1b0e4263b0e15ebc32e7deb203b3ebf05cc180c5772512af4b730b87de0ed6`，summary.csv `541420cab8465b7f82eb1c472067ede11efe4630f8fa7f038ffb76ea483dc936`，completed-methods.csv `67cde13b05b3b039b7d94b698a9dc5e319eb825b60c1ff1545519d332b310d29`。

- 25/10 提交 9012ba7cba227f3165ac63533154ab6d3732497f，ruff、compileall、39 项测试、diff、commit、push、NFS 运维 pull --ff-only exit 0。A10 fast_env 命中项目原有 tp2-20261106/environment/venv/bin/ninja 1.13.2，按原卡 --retry 两个 Raven 失败均返回 0。2 号卡重试前已领取 Huginn Sampling，Raven 等原卡。写代码时发布器因工作树有改动安全退出，已复用 X5 连接恢复，118fbc78c 等已更新三机快照。09:28:04 A10 执行 paper_ouro14.py --write 验证通过，两个 1.4B AIME25 同卡 AR 和 LCS 就绪。

## Stage 2 运维第 26 轮（26/10，本窗口不限轮）

1. 目的。用户追加指令，A13 发现可用卡时立即自动派发未开始的主表任务，衔接同卡 1.4B 补测。
2. 步骤。增设双机约 2 秒同轮采样，针对 A13 在原 10 秒轮询间隙快速领取。每卡新领一个短组，若让卡则在相同 UUID 优先续完这个新组，避免一个反复释放的卡绑定全部排队分组。原双机控制器继续工作。1.4B 已完成原组按源 AR 同机同卡接续两方法，不变更原组。
3. 范围。仅实验目录 dispatch.py、watch_claims.py、paper_ouro14.py、保护脚本及相应测试。使用已有 bench.py 与 f4df24412 /generate，无源码重载和额外输入。
4. 标准。新鲜双机证据、显存不超过 32 MiB、利用率 0、无计算进程、pmon 明确空闲，且通过原 UUID 和分组双重锁才允许领取。A13 新组能实跑，无跨机迁移。补测单列汇总、复用原 AR。
5. 风险。旧监控和快速补派竞争、陈旧快照、重复让卡、新旧汇总端兼容性。保持主任务的原子锁，复核进程身份，遇到已占卡直接跳过。任何真实失败留档。
6. 验证。静态检查和单测覆盖未启动组、原卡续跑、拒绝过期样本及跨卡补测；运维树 git pull --ff-only，三机只读核对，后台启动后跟踪真实 UUID、PID、日志与汇总。

- 执行顺序补充。09:34 先验收 A13 快速通道，连同 paper_follow.py 的计数分开发布。1.4B 原始 AIME25 两组已于本轮期间完成，第二批候选单独计第 27 轮，以免补测逻辑延迟 A13 部署。

- 第 26 轮首批验收。提交 `61d6504a9`，本地 ruff format、ruff check F/E9、compileall、九组 unittest 共 41 项、git diff --check 均退出 0。共享运维树通过 git pull --ff-only 同步成功，冻结目录及 python/sglang 与 `f4df24412` 无差异。12 月 15 日 09:35 北京时间 A12 与 A13 快速进程分别为 2268459、2685638，A13 另有 2685567、2685602、2685617 分别核对让卡、启动期重试和孤立服务回收，旧三机控制器保持运行。
- A13 于 09:35:55、09:35:58、09:36 先后在 7、6、3 号卡领取了此前未绑定的 HumanEval B16 Huginn Greedy、Raven Greedy、Huginn Sampling。证据见正式目录 `quick/499249/`、`quick/GPU-*.json` 和各组 binding.json。7 号卡遇竞争后只通知了已核明的本组 bench 2686498，原 UUID 自动再领。认领只表示进入实验，完成以验收账本为准。A10 1.4B AIME25 两组各 5 个方法已结算。

### Stage 2 主表快照，12 月 15 日 09:36:18 北京时间

- 已完成 8/120 组，33 组执行中或等待原卡，1 组处于中断状态，78 组待领取。共 83/660 个完整方法点，包含结算组的 52 个，另有 24 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2086 次，竞争告警 1979 次，自动恢复 1641 次。A10 绑定 8 组，结算 2 组，累计派发 8 次，竞争告警 0 次，自动恢复 0 次。
- 新结算组按同卡整批吞吐比较。Ouro-1.4B-Thinking AIME25 B=1 greedy（a10 · 28724466）最快 FG Fixed 284.48 tok/s，3.37×。Ouro-1.4B-Thinking AIME25 B=1 sampling（a10 · 70c9272b）最快 FG Fixed 266.49 tok/s，3.21×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `fb710a1f14de9267e10fbcc49146964be6b28b1b05f09ca0d7e11d49f4411f5b`，summary.csv `70276dcbf0d375c440699f6edd0055d7c5fa6740aaada28fb601c28e2a5200bf`，completed-methods.csv `d2ab95b4998727b0b82fa8493dfff741107de7f86619a6595124a05dab45afc3`。

## Stage 2 运维第 27 轮（27/10，本窗口不限轮）

1. 目的。按用户指示，A10 上的 Ouro-1.4B 原始同卡 AR 结算后自动接续已核验的 DFlash2 和 LCSH 两项，不重启原组。
2. 步骤。既有调度子进程持有 UUID 租约后，优先找该卡具备已结算 AR 与 LCS 证据的 1.4B 组，复用输入与 MT-Bench 历史，同卡调用已验证的 bench.py 服务。将副本和输出写入正式目录的 ouro14-dflash2-b0425e9305dc 子目录，同步补测资格和明细。
3. 范围。仅运维 dispatch.py、paper_ouro14.py、watch_claims.py、paper_release.py、reap_detokenizer.py 及对应单测、轻量汇总文档。保留第 26 轮 A13 快速派发与所有三机原始控制器。
4. 标准。主表仍为 120 组、660 方法，原绑定和结果不变。新增 30 组 60 方法独立计数，输入、环境、设备和原始 AR 配对逐项校验。每次启动仍要求四项空闲条件。
5. 风险。跨卡或混用权重、重复挂载主表、尾批漏算、外部作业进入。仅认已核验清单及闭合组，使用独立组锁与相同全局 UUID 锁，启动保护进程且确认身份才派发。保留所有中断日志和非竞争故障，严禁向外部进程发送信号。
6. 验证。ruff、compileall、原有单测与新增补测约束测试。本地 commit、push 后仅运维树 git pull --ff-only，核对三机冻结 SHA、A13 让卡及续派日志、A10 1.4B 原组与补测设备及服务实测。

- 第 27 轮 `1a17d3ce4`。本地 ruff format、ruff check --isolated --select F,E9、compileall、九组 unittest（44 项）及 diff --check 均为 0。单测覆盖绑定不同 UUID 不启动、已结算不重复跑、复用 MT-Bench 二轮历史、原始结果摘要不变和保护缺失不启动。仅运维树 git pull --ff-only 成功，A10 补测保护进程 reap 2304807、release 2304827、guard 2304847 均通过命令行、账户及专用环境核验。
- 09:40 北京时间更新补测资格，30 组账本中 A10 两组 AIME25 已 base_ready，HumanEval B16 两组等待尾批。当前四张 A10 均有主表分组在执行，0/3 号卡分别在当前原组结束后优先接对应 AIME25 补测。补测路径为正式目录下 `ouro14-dflash2-b0425e9305dc/`，独立计数，不重写 660 点主表。

### Stage 2 主表快照，12 月 15 日 09:40:20 北京时间

- 已完成 8/120 组，32 组执行中或等待原卡，2 组处于中断状态，78 组待领取。共 85/660 个完整方法点，包含结算组的 52 个，另有 28 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2117 次，竞争告警 1991 次，自动恢复 1653 次。A10 绑定 8 组，结算 2 组，累计派发 8 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `84e1f98b5a9735d52077a86d0ef8cb67175aecebe8166b1f6ff3584cfa68a2de`，summary.csv `70276dcbf0d375c440699f6edd0055d7c5fa6740aaada28fb601c28e2a5200bf`，completed-methods.csv `6720cf6087799a735f7781baf40a2a587a72a915fe73f394e1d03956aa9d0a0b`。

### Stage 2 主表快照，12 月 15 日 09:42:20 北京时间

- 已完成 8/120 组，34 组执行中或等待原卡，0 组处于中断状态，78 组待领取。共 86/660 个完整方法点，包含结算组的 52 个，另有 28 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2126 次，竞争告警 1994 次，自动恢复 1656 次。A10 绑定 8 组，结算 2 组，累计派发 8 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `4d687fc45838a312367d7ca99a88a22cdd6ce6dbec8a38c7c913784d4bbcb8d5`，summary.csv `70276dcbf0d375c440699f6edd0055d7c5fa6740aaada28fb601c28e2a5200bf`，completed-methods.csv `c1de5570799bc8e2e72290b2990fdecace5599669229297870055c301c63646e`。

## Stage 2 运维第 28 轮（28/10，本窗口不限轮）

1. 目的。提高 A13 短空闲窗口内启动正式服务的机会，补齐让卡后 CPU 孤立进程追溯。09:42 抽查 3、6、7 卡，部分重试仅持续 4–21 秒，启动服务前重复 import 耗时约 13–24 秒；三次让卡后的旧 detokenizer 因 launch.json 已轮换，原回收器按设计拒绝操作。
2. 步骤。A13 快速控制器仍执行实际 import 核验。仅其派发的主表 bench 在启动前核对原控制器的环境证明、当前 Python 解析到的模块路径、版本、冻结工作树、设备与端口，避免重复加载整个包。另由 A13 专用只读核查与回收进程交叉验证原 release-quick 的历史释放证据、服务器日志、bench 退出与让卡记录。
3. 范围。仅 safety.py、reap_detokenizer.py、test_paper_a10.py、test_reap_detokenizer.py 及记录。保持所有旧进程与其他主机通路。
4. 标准。仅匹配原始 f4df24412 的路径与环境才能启动，保留全部 GPU 判空。实测启动前开销下降，快速派发后产生请求数据。回收严格限定已证明为本任务孤立的用户态 CPU detokenizer。
5. 风险。新旧服务进程、PID 复用、同账号训练和不匹配记录。仅匹配主机、身份、命令、环境、流向相同 server 日志、已退父进程组、启动和让卡时间一致且不在 GPU 的进程，pidfd 后复核，缺证据直接跳过。
6. 验证。ruff、compileall、九组 unittest、远端运维树 git pull --ff-only，核对 A13 完整导入证明与路径查询、只读核查待回收对象后再启用专用回收器，记录前后启动时长与 GPU 实测。

- 第 28 轮 ruff 及 compileall 退出 0。unittest 46 项有 1 项错误，退出 1。新增回收测试构造 server 日志前没有创建临时 ar 目录，FileNotFoundError。尚未提交和部署。

## Stage 2 运维第 29 轮（29/10，本窗口不限轮）

1. 目的。修复测试临时目录准备。
2. 步骤。先创建临时方法目录，再构造服务器日志。
3. 范围。仅 test_reap_detokenizer.py 一行，保留第 28 轮其他代码。
4. 标准。46 项测试通过，原证据条件完整。
5. 风险。避免变更判定与误操作，继续执行先只读、后核实的流程。
6. 验证。重新运行相同静态检查、测试与 Git 检查，成功后在 A13 验证探测和历史记录。

- 第 29 轮提交 `da7c335a9`。ruff、compileall、unittest 46 项、diff --check、本地 push 和运维树 git pull --ff-only 退出码均为 0。A13 快速控制器启动时完整导入并核对冻结环境，逐次派工在相同解释器及服务 cwd 对照解析路径、版本、SHA 与审批环境，09:45:58 回读 `/homes/ruoxi07/repo/sglang-fg-01a26ffa-paper/python/sglang/__init__.py` 一致，耗时 0.8523 秒。
- 实测 A13 的 Huginn HumanEval B16，按 bench 的 start 到 server-*.log 的时间戳，原记录为 13.30、14.17 秒等，09:46:08、09:46:19 两次分别为 1.51 和 1.26 秒。此为启动前耗时，未包括服务暖机及测量，不能等同于端到端加速。本批外部作业进入后让卡，尚未计为完成。旧保护、快速派发及 A10 四卡持续运行。
- A13 `--released-only` 只读核查通过后启用专用回收进程 2731093。四个旧 CPU detokenizer（2693706、2699594、2706792、2722351）均有同一 server 日志、原进程组、已核验的兄弟 scheduler 释放证据、独占任务缓存与完整的让卡退出记录，nvidia-smi 和 pmon 确认无 GPU 占用，pidfd 复核后已回收。未对其他 GPU 任务发信号。该进程日志 `reap-quick-a13.log` 独立，汇总表原 CPU 清理次数不含这四次。

### Stage 2 主表快照，12 月 15 日 09:46:21 北京时间

- 已完成 10/120 组，31 组执行中或等待原卡，2 组处于中断状态，77 组待领取。共 92/660 个完整方法点，包含结算组的 62 个，另有 26 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2148 次，竞争告警 2001 次，自动恢复 1662 次。A10 绑定 9 组，结算 4 组，累计派发 10 次，竞争告警 0 次，自动恢复 0 次。
- 新结算组按同卡整批吞吐比较。Huginn-3.5B AIME25 B=1 greedy（a10 · 148b5edb）最快 LCS 44.70 tok/s，3.40×。Huginn-3.5B AIME25 B=1 sampling（a10 · 7d4b6573）最快 LCS 39.77 tok/s，3.05×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `4c4de90645e36c89ef398185d903d5ebcaf45f4301b908745886e42d267706ee`，summary.csv `a9c0d4f74cc297c608f0fe44c51052297a7f566ac64f5dfebda785150285a640`，completed-methods.csv `560404cbd3ccc7abd36164dea2b6d857606e2d653ae5d4fb870034e64919a4a5`。

### Stage 2 主表快照，12 月 15 日 09:47:22 北京时间

- 已完成 10/120 组，33 组执行中或等待原卡，0 组处于中断状态，77 组待领取。共 94/660 个完整方法点，包含结算组的 62 个，另有 24 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2151 次，竞争告警 2001 次，自动恢复 1663 次。A10 绑定 9 组，结算 4 组，累计派发 10 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `a7bad04ed60ceecb9c51bffad2ae0c9ee519e17183ffc8882f3800d0b802ab96`，summary.csv `a9c0d4f74cc297c608f0fe44c51052297a7f566ac64f5dfebda785150285a640`，completed-methods.csv `536cb8a75cb5b6fab3241f532acd060cfb001c2ed043eb5f10a2fe0885161436`。

### Stage 2 主表快照，12 月 15 日 09:48:22 北京时间

- 已完成 10/120 组，31 组执行中或等待原卡，2 组处于中断状态，77 组待领取。共 95/660 个完整方法点，包含结算组的 62 个，另有 24 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2164 次，竞争告警 2006 次，自动恢复 1666 次。A10 绑定 9 组，结算 4 组，累计派发 10 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `890127326e4a631b0aa16881793fc3bf08b11b1f836d1134be5ce6daf7efde18`，summary.csv `a9c0d4f74cc297c608f0fe44c51052297a7f566ac64f5dfebda785150285a640`，completed-methods.csv `8b9c2ceaf069e83b6dbd47e5291fd223473803e59a35579a5b942675b74f817b`。

### Stage 2 主表快照，12 月 15 日 09:49:22 北京时间

- 已完成 10/120 组，33 组执行中或等待原卡，0 组处于中断状态，77 组待领取。共 97/660 个完整方法点，包含结算组的 62 个，另有 23 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2177 次，竞争告警 2008 次，自动恢复 1668 次。A10 绑定 9 组，结算 4 组，累计派发 10 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `a7bad04ed60ceecb9c51bffad2ae0c9ee519e17183ffc8882f3800d0b802ab96`，summary.csv `a9c0d4f74cc297c608f0fe44c51052297a7f566ac64f5dfebda785150285a640`，completed-methods.csv `c36c57b7dfa2bdbdbf708dd0697ca08ab16b792fb4effbaf240513fc5c19b87a`。

### Stage 2 主表快照，12 月 15 日 09:51:23 北京时间

- 已完成 12/120 组，31 组执行中或等待原卡，0 组处于中断状态，77 组待领取。共 100/660 个完整方法点，包含结算组的 72 个，另有 21 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2188 次，竞争告警 2012 次，自动恢复 1673 次。A10 绑定 9 组，结算 6 组，累计派发 12 次，竞争告警 0 次，自动恢复 0 次。
- 新结算组按同卡整批吞吐比较。Ouro-1.4B-Thinking HumanEval B=16 greedy（a10 · 28724466）最快 LCS 2344.20 tok/s，2.04×。Ouro-1.4B-Thinking HumanEval B=16 sampling（a10 · 70c9272b）最快 FG Cost 1822.81 tok/s，1.63×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `a02fdc156913fdfa9d6bd5f0109a7d76d01a40d5c76556a25027b95e421be99c`，summary.csv `93b03a891418c7d9907f79a82901332c56ac08d3349bedd8479eb043942e0cb9`，completed-methods.csv `2217c8227a41149e5230b59819b38911ee3f388b87cea49d3e4f2ae863bf2889`。

### Stage 2 主表快照，12 月 15 日 09:52:23 北京时间

- 已完成 12/120 组，31 组执行中或等待原卡，0 组处于中断状态，77 组待领取。共 100/660 个完整方法点，包含结算组的 72 个，另有 22 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2191 次，竞争告警 2013 次，自动恢复 1675 次。A10 绑定 9 组，结算 6 组，累计派发 12 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `a02fdc156913fdfa9d6bd5f0109a7d76d01a40d5c76556a25027b95e421be99c`，summary.csv `93b03a891418c7d9907f79a82901332c56ac08d3349bedd8479eb043942e0cb9`，completed-methods.csv `37031f0bb66b053bc87c9ef138bd262ee65a8c6fa2b17f3eaebae642a09a0ce5`。

### Stage 2 主表快照，12 月 15 日 09:53:23 北京时间

- 已完成 12/120 组，30 组执行中或等待原卡，1 组处于中断状态，77 组待领取。共 101/660 个完整方法点，包含结算组的 72 个，另有 22 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2194 次，竞争告警 2014 次，自动恢复 1676 次。A10 绑定 9 组，结算 6 组，累计派发 14 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `012d44cb3d98829b1aed420a0d8b55bd2fd15e5bc35621dd816cac9c6552667b`，summary.csv `93b03a891418c7d9907f79a82901332c56ac08d3349bedd8479eb043942e0cb9`，completed-methods.csv `a200d6796482520e4adbc8fdd95003383cabb8656a191bf1205a8c4c4baef455`。

## Stage 2 运维第 30 轮（30/10，本窗口不限轮）

1. 目的。消除 A13 高频让卡时，启动中的 SGLang 服务后代晚于 bench 结束、在新重试中丢失归属的窗口。发现两次 scheduler 自行报错退出，遗留 CPU detokenizer，无 release 发送记录。
2. 步骤。只为新 A13 quick 派工子进程注册 Linux child subreaper，在本次组锁释放前回收已证明属于本次中断的直接子进程。原保护进程不动。对已存在的两例 CPU 进程另行检查原 server、bench、退出、竞争记录、日志文件描述符、专属 UUID 缓存与启动时间。
3. 范围。仅 dispatch.py、paper_release.py、reap_detokenizer.py 及其测试和实验记录。无 SGLang 运行时改动。
4. 标准。首次判空和组锁不变，后续竞争能回收本次迟到的启动进程，不再因旧启动占用阻碍同卡派发，未核明的一律跳过。
5. 风险。PID 复用、非本次任务、新旧记录冲突。新派工只允许本进程已接管并有完整中断及服务归属的子进程，pidfd 双检。遗留 CPU 情形只处理核验到原组唯一启动记录、孤立进程和对应 scheduler 异常且无活跃 GPU 进程的 detokenizer，绝不对其他用户任务或进程组发信号。
6. 验证。伪造不同 PID、UUID、启动时间、服务和无竞争情形单测。静态检查和完整原测试集，git push / 运维树 pull，核实 A13 新旧任务状态、PID 证据、退出记录及同卡重试。

### Stage 2 主表快照，12 月 15 日 09:55:24 北京时间

- 已完成 12/120 组，31 组执行中或等待原卡，0 组处于中断状态，77 组待领取。共 102/660 个完整方法点，包含结算组的 72 个，另有 23 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2199 次，竞争告警 2015 次，自动恢复 1678 次。A10 绑定 9 组，结算 6 组，累计派发 16 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `a02fdc156913fdfa9d6bd5f0109a7d76d01a40d5c76556a25027b95e421be99c`，summary.csv `93b03a891418c7d9907f79a82901332c56ac08d3349bedd8479eb043942e0cb9`，completed-methods.csv `538f24fa513d63c34da30a47e170d3b054b0bee9c37bf2cbe0fd07d42ba80070`。

- 第 30 轮提交 `ab8c4558f`。ruff、compileall、unittest 47 项、diff 检查、Git push 和运维树 git pull --ff-only 均为 0。A13 两个实际派工 PID 2777182、2777840 确认 subreaper True。只读检查 --failed-start-only 退出 0，未匹配。查明两个旧 CPU detokenizer 的会话各有一个同服务器日志、同 UUID、同解释器的 multiprocessing.resource_tracker，单幸存者条件按设计拒绝，未发信号。

## Stage 2 运维第 31 轮（31/10，本窗口不限轮）

1. 目的。处理 A13 已确定 scheduler 报错退出的两次旧启动，保留所有身份和归属约束。
2. 步骤。对确有一个额外同组资源跟踪器时，严格校验 Linux 进程组、UID、可执行文件、命令、目录、日志文件与 CUDA 可见设备。只向符合既有全部证据的 CPU detokenizer 发送信号，资源跟踪器自行退出。
3. 范围。reap_detokenizer.py 及 test_reap_detokenizer.py，更新原组与补测轻量汇总。
4. 标准。只读结果与现场交叉核验一致，任何未知同组成员、错卡、错误解释器、其他任务一律跳过。
5. 风险。PID 复用、训练及旧进程混淆。仅限 A13 专用开关，不发进程组信号，不操作 tracker。
6. 验证。静态检查、完整测试集、远端 git pull，先只读核对 nvidia-smi / pmon 与 PID，再复查进程退出、同卡主表和补测结果。

- 第 31 轮提交 `161a5eaa7`，ruff、compileall、unittest 47 项、diff --check、Git push、运维树 git pull --ff-only 退出码均为 0。09:57 A13 --failed-start-only 只读命中 2745551、2753575，确认同组剩余进程分别是 2745549、2753573 两个匹配的 Python resource_tracker。nvidia-smi、pmon 复核无 GPU 占用，二次检查后仅向两个本实验旧 detokenizer 发信号，退出码 0，资源跟踪器自动结束，四 PID 均已消失。09:58 复核 A13 无本账号孤立 SGLang 进程。
- A13 快速通道首次确认的三个新组分别为 3 号卡 Huginn HumanEval B=16 Sampling、6 号卡 Raven HumanEval B=16 Greedy、7 号卡 Huginn HumanEval B=16 Greedy。从双机证据中 A13 采样时间到 claim 日志相隔 2.063、1.905、2.581 秒，显存 11、11、10 MiB，均 0%、无 compute 或 pmon 活跃行。实际首批结果须等原卡有足够长的空闲窗口，短暂认领与让卡不算完成。
- 09:58 前 A10 0、3 号卡在 1.4B 原组结算后接续两个 AIME25 补测组，4 个方法点各 30 个 http-stream 样本。核对单个 cohort 的 host、UUID、input_hash、samples、prompt_tokens、提交、AR 与倍率和接受长度公式均一致。NFS `ouro14-dflash2-b0425e9305dc/summary.csv` SHA256 为 `cffefbac953617e7da78549cf718431461ca44602efceee6152dc32c9dc11f14`，已同步到 [补测明细](ouro14-dflash2-summary-f4df24412.csv)。HumanEval B16 原组也已闭合，补测两模式进行中。

### Stage 2 主表快照，12 月 15 日 09:59:25 北京时间

- 已完成 13/120 组，30 组执行中或等待原卡，0 组处于中断状态，77 组待领取。共 103/660 个完整方法点，包含结算组的 77 个，另有 24 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2224 次，竞争告警 2020 次，自动恢复 1683 次。A10 绑定 9 组，结算 7 组，累计派发 21 次，竞争告警 0 次，自动恢复 0 次。
- 新结算组按同卡整批吞吐比较。Raven-Llama-3.2 AIME25 B=1 greedy（a10 · 7d4b6573）最快 LCS 161.72 tok/s，4.40×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `ea64fd585756ba3d3e4daa15587a8b5aa42648a05ac4a3ab4cf1956331abb630`，summary.csv `83901de3c99bd456e50b94d090d3d304c27d35c833ad212fb32f4270818ed6b7`，completed-methods.csv `997103bcdbf0b2efe565cfb769023bd1c8871c0c412fa1ed8b522e56cf1ac4d5`。

### Stage 2 主表快照，12 月 15 日 10:01:26 北京时间

- 已完成 13/120 组，29 组执行中或等待原卡，1 组处于中断状态，77 组待领取。共 104/660 个完整方法点，包含结算组的 77 个，另有 24 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2229 次，竞争告警 2023 次，自动恢复 1685 次。A10 绑定 9 组，结算 7 组，累计派发 23 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `29ae324adc8a792ca290ca05824fd5b58f5be615d03931112017ec54caed0c8d`，summary.csv `83901de3c99bd456e50b94d090d3d304c27d35c833ad212fb32f4270818ed6b7`，completed-methods.csv `0afed42d82b8d1769d5264b91ec2fba0477e853b45e4ac6652476630f0a58fce`。

- 12 月 15 日 10:02 A10 两组 1.4B HumanEval B16 补测闭合。每组同卡整批 10×16、尾批 1×4，分别计算 AR 比值。Greedy 下 DFlash2 1.13×、LCSH 1.95×，Sampling 下 DFlash2 1.03×、LCSH 0.93×。已交叉核验输入、AR 和每项接受长度，保留低于 AR 的实测。补测 8/60 个方法点、含尾批共 12 行，NFS summary.csv 的 SHA256 为 `c20f1c9a8e1a17a7af5bb8422b7e545e4a464cb564c0724cc41a5115c02029dc`，资格账本 SHA256 为 `3a71a99cc53c58b39a0a452722edd25013c1be295b4875c246f89403b7d1fcf3`。此前 AIME25 的四行逐项保持不变。

### Stage 2 主表快照，12 月 15 日 10:03:27 北京时间

- 已完成 13/120 组，32 组执行中或等待原卡，0 组处于中断状态，75 组待领取。共 105/660 个完整方法点，包含结算组的 77 个，另有 24 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2232 次，竞争告警 2025 次，自动恢复 1687 次。A10 绑定 11 组，结算 7 组，累计派发 25 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `fcaf6a5f358f55d08786421f9951d407a5f1cc3d724bc667489635e530c06836`，summary.csv `83901de3c99bd456e50b94d090d3d304c27d35c833ad212fb32f4270818ed6b7`，completed-methods.csv `4b6ec3dc0d76d35a290d452db0bfa02cd6f2b8163364943717de4ff197147f36`。

### Stage 2 主表快照，12 月 15 日 10:04:27 北京时间

- 已完成 13/120 组，31 组执行中或等待原卡，1 组处于中断状态，75 组待领取。共 105/660 个完整方法点，包含结算组的 77 个，另有 26 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2240 次，竞争告警 2026 次，自动恢复 1688 次。A10 绑定 11 组，结算 7 组，累计派发 25 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `014f45f64e2ee48b661c3d6836e5288688a8cedb3569854e7557656e870057a9`，summary.csv `83901de3c99bd456e50b94d090d3d304c27d35c833ad212fb32f4270818ed6b7`，completed-methods.csv `6b0c8b674c01da20e75a75c55a995dc79bc310fdbede222c1249bf729b68da20`。

### Stage 2 主表快照，12 月 15 日 10:05:28 北京时间

- 已完成 13/120 组，32 组执行中或等待原卡，0 组处于中断状态，75 组待领取。共 106/660 个完整方法点，包含结算组的 77 个，另有 28 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2241 次，竞争告警 2027 次，自动恢复 1690 次。A10 绑定 11 组，结算 7 组，累计派发 25 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `fcaf6a5f358f55d08786421f9951d407a5f1cc3d724bc667489635e530c06836`，summary.csv `83901de3c99bd456e50b94d090d3d304c27d35c833ad212fb32f4270818ed6b7`，completed-methods.csv `c209d601931ada5db9920cd7e6693b85c11189b76731f17cbbff11ca60c29d30`。

### Stage 2 主表快照，12 月 15 日 10:06:28 北京时间

- 已完成 13/120 组，32 组执行中或等待原卡，0 组处于中断状态，75 组待领取。共 106/660 个完整方法点，包含结算组的 77 个，另有 29 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2250 次，竞争告警 2028 次，自动恢复 1691 次。A10 绑定 11 组，结算 7 组，累计派发 25 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `fcaf6a5f358f55d08786421f9951d407a5f1cc3d724bc667489635e530c06836`，summary.csv `83901de3c99bd456e50b94d090d3d304c27d35c833ad212fb32f4270818ed6b7`，completed-methods.csv `8854aba4583a012ab103c35f22730479370f66bdd6ae896cc53cc978cdf8792c`。

### Stage 2 主表快照，12 月 15 日 10:07:29 北京时间

- 已完成 13/120 组，32 组执行中或等待原卡，0 组处于中断状态，75 组待领取。共 108/660 个完整方法点，包含结算组的 77 个，另有 29 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2251 次，竞争告警 2030 次，自动恢复 1693 次。A10 绑定 11 组，结算 7 组，累计派发 25 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `fcaf6a5f358f55d08786421f9951d407a5f1cc3d724bc667489635e530c06836`，summary.csv `83901de3c99bd456e50b94d090d3d304c27d35c833ad212fb32f4270818ed6b7`，completed-methods.csv `429ddde29556e1c153fd4a05d7389406fc71e03c9fdba68fea9913d51712e038`。

### Stage 2 主表快照，12 月 15 日 10:08:39 北京时间

- 已完成 13/120 组，31 组执行中或等待原卡，1 组处于中断状态，75 组待领取。共 109/660 个完整方法点，包含结算组的 77 个，另有 28 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2264 次，竞争告警 2033 次，自动恢复 1696 次。A10 绑定 11 组，结算 7 组，累计派发 25 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `014f45f64e2ee48b661c3d6836e5288688a8cedb3569854e7557656e870057a9`，summary.csv `83901de3c99bd456e50b94d090d3d304c27d35c833ad212fb32f4270818ed6b7`，completed-methods.csv `82c95e6a3f05028deca01939bbe95ec0a9ca9fb211c3b726c5fc4f6e68cdb194`。

### Stage 2 主表快照，12 月 15 日 10:09:40 北京时间

- 已完成 13/120 组，32 组执行中或等待原卡，0 组处于中断状态，75 组待领取。共 109/660 个完整方法点，包含结算组的 77 个，另有 30 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2269 次，竞争告警 2033 次，自动恢复 1696 次。A10 绑定 11 组，结算 7 组，累计派发 25 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `fcaf6a5f358f55d08786421f9951d407a5f1cc3d724bc667489635e530c06836`，summary.csv `83901de3c99bd456e50b94d090d3d304c27d35c833ad212fb32f4270818ed6b7`，completed-methods.csv `388057606cd0d40814a11663facab9070826930e29bfc57ca6e43cc4e60bc0d1`。

### Stage 2 主表快照，12 月 15 日 10:10:40 北京时间

- 已完成 14/120 组，32 组执行中或等待原卡，0 组处于中断状态，74 组待领取。共 111/660 个完整方法点，包含结算组的 82 个，另有 30 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2279 次，竞争告警 2036 次，自动恢复 1699 次。A10 绑定 12 组，结算 8 组，累计派发 26 次，竞争告警 0 次，自动恢复 0 次。
- 新结算组按同卡整批吞吐比较。Raven-Llama-3.2 AIME25 B=1 sampling（a10 · 7d4b6573）最快 LCS 140.88 tok/s，3.88×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `c8541e6949a2128dd7828d2670caa2a3d69c3a4fcc96f923d46d5429d3d45e99`，summary.csv `81a7d25b87fec46ab4baaea91a3cb90e22de246519bc6615283c509d560b9181`，completed-methods.csv `97aa370519497d01372a05c7abe5a8ea7f3c66a1682d2c329141d6b15845598e`。

### Stage 2 主表快照，12 月 15 日 10:12:41 北京时间

- 已完成 14/120 组，32 组执行中或等待原卡，0 组处于中断状态，74 组待领取。共 112/660 个完整方法点，包含结算组的 82 个，另有 31 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2298 次，竞争告警 2040 次，自动恢复 1703 次。A10 绑定 12 组，结算 8 组，累计派发 26 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `c8541e6949a2128dd7828d2670caa2a3d69c3a4fcc96f923d46d5429d3d45e99`，summary.csv `81a7d25b87fec46ab4baaea91a3cb90e22de246519bc6615283c509d560b9181`，completed-methods.csv `8d3cfeefbc2928fbc0fe80bbbccbb1bf06c598b1c349b1615674439ac1756739`。

### Stage 2 主表快照，12 月 15 日 10:13:42 北京时间

- 已完成 14/120 组，31 组执行中或等待原卡，1 组处于中断状态，74 组待领取。共 113/660 个完整方法点，包含结算组的 82 个，另有 30 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2303 次，竞争告警 2043 次，自动恢复 1705 次。A10 绑定 12 组，结算 8 组，累计派发 26 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `6f07fd25d1eee78aea003a2fe66e67cea742fe6729944350da99dd5459b0f7cf`，summary.csv `81a7d25b87fec46ab4baaea91a3cb90e22de246519bc6615283c509d560b9181`，completed-methods.csv `86e523cbf964e1473995cc49baa15f3da86de5ab717401f2c040332d0cdcf184`。

### Stage 2 主表快照，12 月 15 日 10:14:42 北京时间

- 已完成 14/120 组，32 组执行中或等待原卡，0 组处于中断状态，74 组待领取。共 114/660 个完整方法点，包含结算组的 82 个，另有 30 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2309 次，竞争告警 2045 次，自动恢复 1708 次。A10 绑定 12 组，结算 8 组，累计派发 26 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `c8541e6949a2128dd7828d2670caa2a3d69c3a4fcc96f923d46d5429d3d45e99`，summary.csv `81a7d25b87fec46ab4baaea91a3cb90e22de246519bc6615283c509d560b9181`，completed-methods.csv `33b52e1297f7a8f2a96e0e200ea87f5f87169d3e3374979f66b470325507172e`。

### Stage 2 主表快照，12 月 15 日 10:15:43 北京时间

- 已完成 14/120 组，32 组执行中或等待原卡，0 组处于中断状态，74 组待领取。共 115/660 个完整方法点，包含结算组的 82 个，另有 30 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2316 次，竞争告警 2046 次，自动恢复 1709 次。A10 绑定 12 组，结算 8 组，累计派发 26 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `c8541e6949a2128dd7828d2670caa2a3d69c3a4fcc96f923d46d5429d3d45e99`，summary.csv `81a7d25b87fec46ab4baaea91a3cb90e22de246519bc6615283c509d560b9181`，completed-methods.csv `42eac3b3104f4e15fe0a865d907a3a04b5865e08dac2265896fcb38ad54b14d2`。

### Stage 2 主表快照，12 月 15 日 10:16:54 北京时间

- 已完成 15/120 组，31 组执行中或等待原卡，1 组处于中断状态，73 组待领取。共 118/660 个完整方法点，包含结算组的 87 个，另有 27 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2322 次，竞争告警 2048 次，自动恢复 1711 次。A10 绑定 13 组，结算 9 组，累计派发 27 次，竞争告警 0 次，自动恢复 0 次。
- 新结算组按同卡整批吞吐比较。Huginn-3.5B HumanEval B=8 greedy（a10 · 148b5edb）最快 LCS 204.86 tok/s，2.78×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `bea5eaae7ae1908cb6c92bfc63689d17df4fe763e7b2091ecd0177834f932904`，summary.csv `4130e3bd1935b9b47d6ba8fbc1c15c2f5e0a79792b4051d6561611dd5191785b`，completed-methods.csv `d3916465d02cfdaa9609fc773b5a108b7abab55f41f47c9d535d0c424c5b7081`。

### Stage 2 主表快照，12 月 15 日 10:17:54 北京时间

- 已完成 15/120 组，32 组执行中或等待原卡，0 组处于中断状态，73 组待领取。共 119/660 个完整方法点，包含结算组的 87 个，另有 27 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2327 次，竞争告警 2050 次，自动恢复 1712 次。A10 绑定 13 组，结算 9 组，累计派发 27 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `91e7545848773e0324f02aeaa48a6f70c4ee62fc4fb1ea5e68763de168048040`，summary.csv `4130e3bd1935b9b47d6ba8fbc1c15c2f5e0a79792b4051d6561611dd5191785b`，completed-methods.csv `96e8672f546026436516de1e41b3a06a68d5ab7621bd25743e527ace2c6c8a72`。

### Stage 2 主表快照，12 月 15 日 10:18:55 北京时间

- 已完成 15/120 组，32 组执行中或等待原卡，0 组处于中断状态，73 组待领取。共 120/660 个完整方法点，包含结算组的 87 个，另有 26 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2328 次，竞争告警 2050 次，自动恢复 1713 次。A10 绑定 13 组，结算 9 组，累计派发 27 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `91e7545848773e0324f02aeaa48a6f70c4ee62fc4fb1ea5e68763de168048040`，summary.csv `4130e3bd1935b9b47d6ba8fbc1c15c2f5e0a79792b4051d6561611dd5191785b`，completed-methods.csv `8489d648d7b526e96bbf86661ecdfba835be8b714862cba900f29971d1db9658`。

### Stage 2 主表快照，12 月 15 日 10:19:55 北京时间

- 已完成 15/120 组，31 组执行中或等待原卡，1 组处于中断状态，73 组待领取。共 121/660 个完整方法点，包含结算组的 87 个，另有 26 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2334 次，竞争告警 2052 次，自动恢复 1714 次。A10 绑定 13 组，结算 9 组，累计派发 27 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `0fcb240eb83992fbf470cef027955fa6f880843d2514511b9c81bc20e3104600`，summary.csv `4130e3bd1935b9b47d6ba8fbc1c15c2f5e0a79792b4051d6561611dd5191785b`，completed-methods.csv `e17ba1c3c6d69964f7f93a3c80f29d66e67296d09f335f85a10df96bf2e44c0a`。

### Stage 2 主表快照，12 月 15 日 10:20:55 北京时间

- 已完成 16/120 组，31 组执行中或等待原卡，0 组处于中断状态，73 组待领取。共 122/660 个完整方法点，包含结算组的 92 个，另有 25 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2335 次，竞争告警 2052 次，自动恢复 1715 次。A10 绑定 13 组，结算 10 组，累计派发 28 次，竞争告警 0 次，自动恢复 0 次。
- 新结算组按同卡整批吞吐比较。Ouro-1.4B-Thinking HumanEval B=8 greedy（a10 · 28724466）最快 LCS 1413.05 tok/s，2.21×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `2864c709ce1dc71c7095f7ab80d4f19792140d81713b4619bde5beac87ed78a0`，summary.csv `44916483f59e31a848df218d160b8aab3e2826af0c0a67d02fefc2a25b53a24d`，completed-methods.csv `1dd478b540ebce3bfc72f80a44d118ee3aa021c42fb67a042d3fc1af9a3a4dc8`。

### Stage 2 主表快照，12 月 15 日 10:22:56 北京时间

- 已完成 17/120 组，30 组执行中或等待原卡，0 组处于中断状态，73 组待领取。共 123/660 个完整方法点，包含结算组的 97 个，另有 24 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2345 次，竞争告警 2055 次，自动恢复 1718 次。A10 绑定 13 组，结算 11 组，累计派发 30 次，竞争告警 0 次，自动恢复 0 次。
- 新结算组按同卡整批吞吐比较。Ouro-1.4B-Thinking HumanEval B=8 sampling（a10 · 70c9272b）最快 FG Cost 1193.54 tok/s，1.92×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `5913716ee13f7eba4d67ac1f139431b35f527348136b412a20ff22a5b6ee74f3`，summary.csv `a92cd4d08e2cb252f3f3d3f9b9ff06d2c7fa4fcac14a5bb7d73b3357239a0865`，completed-methods.csv `75fd813ce40fa85e7deff82416eccec0c5c7557ee5cfea17a03835db2365acaf`。

### Stage 2 主表快照，12 月 15 日 10:23:56 北京时间

- 已完成 17/120 组，28 组执行中或等待原卡，2 组处于中断状态，73 组待领取。共 123/660 个完整方法点，包含结算组的 97 个，另有 25 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2353 次，竞争告警 2057 次，自动恢复 1718 次。A10 绑定 13 组，结算 11 组，累计派发 30 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `e3ff835e3f663c4899c966bdd9e1c7eb4ce64b292581083a14cb061147d62fab`，summary.csv `a92cd4d08e2cb252f3f3d3f9b9ff06d2c7fa4fcac14a5bb7d73b3357239a0865`，completed-methods.csv `bc90b7fe5e6c993ce0622324323a6423c8a5c1c3ec944e7f2fa4ac78dcd75217`。

### Stage 2 主表快照，12 月 15 日 10:25:57 北京时间

- 已完成 17/120 组，30 组执行中或等待原卡，0 组处于中断状态，73 组待领取。共 123/660 个完整方法点，包含结算组的 97 个，另有 26 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2359 次，竞争告警 2059 次，自动恢复 1723 次。A10 绑定 13 组，结算 11 组，累计派发 33 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `5913716ee13f7eba4d67ac1f139431b35f527348136b412a20ff22a5b6ee74f3`，summary.csv `a92cd4d08e2cb252f3f3d3f9b9ff06d2c7fa4fcac14a5bb7d73b3357239a0865`，completed-methods.csv `5cff46e93bb09677c47158faa4c614abd62faaa40262faccbf1261f8d30bc446`。

### Stage 2 主表快照，12 月 15 日 10:26:58 北京时间

- 已完成 17/120 组，29 组执行中或等待原卡，1 组处于中断状态，73 组待领取。共 124/660 个完整方法点，包含结算组的 97 个，另有 25 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2364 次，竞争告警 2061 次，自动恢复 1724 次。A10 绑定 13 组，结算 11 组，累计派发 34 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `6d73c8438eb110069282ceff57f8aa0c7cee8e98440b259921da053e2bc2d25f`，summary.csv `a92cd4d08e2cb252f3f3d3f9b9ff06d2c7fa4fcac14a5bb7d73b3357239a0865`，completed-methods.csv `b3a9e9988f51d1cc9b5d8c37661ceff31983221d781dd0e313671257641e672f`。

### Stage 2 主表快照，12 月 15 日 10:27:58 北京时间

- 已完成 17/120 组，31 组执行中或等待原卡，0 组处于中断状态，72 组待领取。共 125/660 个完整方法点，包含结算组的 97 个，另有 24 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2366 次，竞争告警 2062 次，自动恢复 1725 次。A10 绑定 14 组，结算 11 组，累计派发 35 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `26aad194f6f63d0452e53c96c56c36252dabe2d4fb2054c1ea9944be9dbb96b0`，summary.csv `a92cd4d08e2cb252f3f3d3f9b9ff06d2c7fa4fcac14a5bb7d73b3357239a0865`，completed-methods.csv `95d3ff341f791765431eab2a2ac55d40bfd4b37ff79d09e40c5e0a4c1a07e848`。

### Stage 2 主表快照，12 月 15 日 10:29:59 北京时间

- 已完成 17/120 组，29 组执行中或等待原卡，2 组处于中断状态，72 组待领取。共 126/660 个完整方法点，包含结算组的 97 个，另有 24 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2378 次，竞争告警 2066 次，自动恢复 1729 次。A10 绑定 14 组，结算 11 组，累计派发 37 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `2c503caa1d84954b15bb57eb34421eafb2b02dd8837c27dfae7845964a52bd60`，summary.csv `a92cd4d08e2cb252f3f3d3f9b9ff06d2c7fa4fcac14a5bb7d73b3357239a0865`，completed-methods.csv `a92f60dc3aed4b80c204ae432c9231360bb50dfc2939c02377408945e3b9f3fd`。

## Stage 2 运维第 32 轮（32/10，本窗口不限轮）

1. 目的。缩短 A13 竞争时进程仍在初始化的残留时间。10:29 快速派发被中断后，原 release-quick 兜底回收了 scheduler 2918019。核验本任务启动命令发现 Python 带 -B，原匹配仅识别 -c 直接接解释器的形式。
2. 步骤。按实际 Python spawn 的两种参数形式完整核验，要求数字 FD、管道参数及 multiprocessing-fork 结尾，不识别其他 Python 进程。
3. 范围。paper_release.py 和 test_paper_release.py。继续沿用现有 A13 快速派工内的子进程托管逻辑。
4. 标准。允许已验证父子关系和确切服务证据的两种 spawn 命令，其他命令、tracker 与训练进程不得匹配。现场若发生相同竞争，检查子进程退出记录。
5. 风险。保留同卡、所有者、同一会话、双日志、当前组租约、bench 让卡和 pidfd 复核，任何匹配失败都跳过，不向其他任务发送信号。
6. 验证。ruff、compileall、测试套件与远端只读检查，核对 A13 真实中断和 A10 新补测结果。

- 第 32 轮提交 `ad530073a`。ruff、compileall、unittest 47 项（含 -B 及错误启动参数的分支）、Git 检查和推送均为 0。运维树通过 git pull --ff-only 同步，冻结树仍为 `f4df24412`。10:31:25 核查 A13，之前已启动的派工进程仍按旧版执行，新启动的快速派工子进程使用本次提交。
- 10:31 A10 新结算 Ouro-1.4B HumanEval B8 同卡补测两个模式，20×8 整批与 1×4 尾批分列。Pure DFlash2 整批 Greedy 1.35×、Sampling 1.23×，LCSH 整批 Greedy 2.19×、Sampling 1.51×。复核原卡 AR、输入与全部已发布补测行无变更，补测 12/60，含尾批 20 行，NFS 补测 summary.csv SHA256 `460aab3b2236e98da3358acf37ad77c3bf76a32bb706ae86f5d8c591c07d4601`。

### Stage 2 主表快照，12 月 15 日 10:32:00 北京时间

- 已完成 17/120 组，32 组执行中或等待原卡，0 组处于中断状态，71 组待领取。共 127/660 个完整方法点，包含结算组的 97 个，另有 24 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2395 次，竞争告警 2068 次，自动恢复 1732 次。A10 绑定 15 组，结算 11 组，累计派发 38 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `1408040567e6f8704e6e1583982513177318fdacb577e5329240e47108a399bf`，summary.csv `a92cd4d08e2cb252f3f3d3f9b9ff06d2c7fa4fcac14a5bb7d73b3357239a0865`，completed-methods.csv `4f37bc6ddba154bffb8d408631087feb54cb3f069065c68731fef9d995756c8b`。

### Stage 2 主表快照，12 月 15 日 10:33:00 北京时间

- 已完成 17/120 组，30 组执行中或等待原卡，2 组处于中断状态，71 组待领取。共 127/660 个完整方法点，包含结算组的 97 个，另有 25 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2397 次，竞争告警 2070 次，自动恢复 1732 次。A10 绑定 15 组，结算 11 组，累计派发 38 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `2b50c7bc8eeb84ec477a63c7f358eb8ae8f8d8137cc400444c176a4f35104738`，summary.csv `a92cd4d08e2cb252f3f3d3f9b9ff06d2c7fa4fcac14a5bb7d73b3357239a0865`，completed-methods.csv `83ad4d9831dba1a5dc68623ca75e223d9bb2dd70757f93e454465aeac576917e`。

### Stage 2 主表快照，12 月 15 日 10:34:01 北京时间

- 已完成 17/120 组，32 组执行中或等待原卡，0 组处于中断状态，71 组待领取。共 127/660 个完整方法点，包含结算组的 97 个，另有 26 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2399 次，竞争告警 2070 次，自动恢复 1734 次。A10 绑定 15 组，结算 11 组，累计派发 38 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `1408040567e6f8704e6e1583982513177318fdacb577e5329240e47108a399bf`，summary.csv `a92cd4d08e2cb252f3f3d3f9b9ff06d2c7fa4fcac14a5bb7d73b3357239a0865`，completed-methods.csv `7351f62b28b183106c595718df3851210759625e9392d8382292b4f2340ca3a8`。

### Stage 2 主表快照，12 月 15 日 10:35:02 北京时间

- 已完成 18/120 组，31 组执行中或等待原卡，1 组处于中断状态，70 组待领取。共 128/660 个完整方法点，包含结算组的 102 个，另有 26 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2408 次，竞争告警 2071 次，自动恢复 1734 次。A10 绑定 16 组，结算 12 组，累计派发 39 次，竞争告警 0 次，自动恢复 0 次。
- 新结算组按同卡整批吞吐比较。Raven-Llama-3.2 HumanEval B=8 greedy（a10 · 7d4b6573）最快 LCS 1009.89 tok/s，3.70×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `656aec42daf26b7c96fa81e6a2a992bfaac401f59787f775ed80644d4ffe8737`，summary.csv `8c7dea4f0dc6abf8631d8fab5fad5824ef77e8e20f49128edd75a60dc7890764`，completed-methods.csv `e3eaf629eaef70fb76ff3434b33cc376a5d31a9f122ef491a43c1a5ac95d9187`。

### Stage 2 主表快照，12 月 15 日 10:37:13 北京时间

- 已完成 18/120 组，32 组执行中或等待原卡，0 组处于中断状态，70 组待领取。共 128/660 个完整方法点，包含结算组的 102 个，另有 29 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2414 次，竞争告警 2075 次，自动恢复 1739 次。A10 绑定 16 组，结算 12 组，累计派发 39 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `7fcdc8673b954d9be634b42ef709752458e527571c6fcdfb8f50b80c944b16f9`，summary.csv `8c7dea4f0dc6abf8631d8fab5fad5824ef77e8e20f49128edd75a60dc7890764`，completed-methods.csv `662a9ed367e10c149e4ac04de3525757f99fb5d4df54846196f613bd30c5d548`。

### Stage 2 主表快照，12 月 15 日 10:39:15 北京时间

- 已完成 18/120 组，32 组执行中或等待原卡，0 组处于中断状态，70 组待领取。共 128/660 个完整方法点，包含结算组的 102 个，另有 30 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2426 次，竞争告警 2077 次，自动恢复 1741 次。A10 绑定 16 组，结算 12 组，累计派发 39 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `7fcdc8673b954d9be634b42ef709752458e527571c6fcdfb8f50b80c944b16f9`，summary.csv `8c7dea4f0dc6abf8631d8fab5fad5824ef77e8e20f49128edd75a60dc7890764`，completed-methods.csv `a1300da8a5e60eac465e5c2c41ae717571407bbf863646ee8e03aaf07bbda908`。

### Stage 2 主表快照，12 月 15 日 10:40:15 北京时间

- 已完成 18/120 组，32 组执行中或等待原卡，0 组处于中断状态，70 组待领取。共 128/660 个完整方法点，包含结算组的 102 个，另有 31 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2433 次，竞争告警 2077 次，自动恢复 1741 次。A10 绑定 16 组，结算 12 组，累计派发 39 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `7fcdc8673b954d9be634b42ef709752458e527571c6fcdfb8f50b80c944b16f9`，summary.csv `8c7dea4f0dc6abf8631d8fab5fad5824ef77e8e20f49128edd75a60dc7890764`，completed-methods.csv `54b09c859c4b5718a5fa8509df05ffa6878141271bab436d107045b0dbb5095a`。

### Stage 2 主表快照，12 月 15 日 10:41:16 北京时间

- 已完成 18/120 组，32 组执行中或等待原卡，0 组处于中断状态，70 组待领取。共 128/660 个完整方法点，包含结算组的 102 个，另有 32 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2436 次，竞争告警 2079 次，自动恢复 1743 次。A10 绑定 16 组，结算 12 组，累计派发 39 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `7fcdc8673b954d9be634b42ef709752458e527571c6fcdfb8f50b80c944b16f9`，summary.csv `8c7dea4f0dc6abf8631d8fab5fad5824ef77e8e20f49128edd75a60dc7890764`，completed-methods.csv `356263314d9069b047c8dce90e1a69d1724fecd99878f71c3a5830774e8e21c7`。

### Stage 2 主表快照，12 月 15 日 10:42:16 北京时间

- 已完成 18/120 组，31 组执行中或等待原卡，1 组处于中断状态，70 组待领取。共 128/660 个完整方法点，包含结算组的 102 个，另有 34 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2438 次，竞争告警 2080 次，自动恢复 1743 次。A10 绑定 16 组，结算 12 组，累计派发 39 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `656aec42daf26b7c96fa81e6a2a992bfaac401f59787f775ed80644d4ffe8737`，summary.csv `8c7dea4f0dc6abf8631d8fab5fad5824ef77e8e20f49128edd75a60dc7890764`，completed-methods.csv `fd12c78ac1db299ab229765349f741fe1abdea5e4e06293d45a384bc8891dcd6`。

### Stage 2 主表快照，12 月 15 日 10:43:16 北京时间

- 已完成 18/120 组，31 组执行中或等待原卡，1 组处于中断状态，70 组待领取。共 129/660 个完整方法点，包含结算组的 102 个，另有 33 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2442 次，竞争告警 2082 次，自动恢复 1746 次。A10 绑定 16 组，结算 12 组，累计派发 39 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `44622c40893fe414542f2ae6dec16b35ca4f775204a6de4a97b7a452c14aae0f`，summary.csv `8c7dea4f0dc6abf8631d8fab5fad5824ef77e8e20f49128edd75a60dc7890764`，completed-methods.csv `4580151c6bb59f48059d0f8490542091bc743482dec762d4d57f39e2334836cd`。

### Stage 2 主表快照，12 月 15 日 10:44:17 北京时间

- 已完成 18/120 组，32 组执行中或等待原卡，0 组处于中断状态，70 组待领取。共 130/660 个完整方法点，包含结算组的 102 个，另有 33 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2446 次，竞争告警 2083 次，自动恢复 1748 次。A10 绑定 16 组，结算 12 组，累计派发 39 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `7fcdc8673b954d9be634b42ef709752458e527571c6fcdfb8f50b80c944b16f9`，summary.csv `8c7dea4f0dc6abf8631d8fab5fad5824ef77e8e20f49128edd75a60dc7890764`，completed-methods.csv `fd309d9b1269935ec5e5af64a11bba6c5b0829f8550eee4613c32cfe859669f2`。

### Stage 2 主表快照，12 月 15 日 10:45:17 北京时间

- 已完成 18/120 组，32 组执行中或等待原卡，0 组处于中断状态，70 组待领取。共 131/660 个完整方法点，包含结算组的 102 个，另有 33 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2447 次，竞争告警 2084 次，自动恢复 1749 次。A10 绑定 16 组，结算 12 组，累计派发 39 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `7fcdc8673b954d9be634b42ef709752458e527571c6fcdfb8f50b80c944b16f9`，summary.csv `8c7dea4f0dc6abf8631d8fab5fad5824ef77e8e20f49128edd75a60dc7890764`，completed-methods.csv `533cae123f5c4f3e36fb253ef3e96e438983219d4ce90c174d172df2f6b9b3e7`。

### Stage 2 主表快照，12 月 15 日 10:46:17 北京时间

- 已完成 18/120 组，32 组执行中或等待原卡，0 组处于中断状态，70 组待领取。共 131/660 个完整方法点，包含结算组的 102 个，另有 34 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2448 次，竞争告警 2085 次，自动恢复 1750 次。A10 绑定 16 组，结算 12 组，累计派发 39 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `7fcdc8673b954d9be634b42ef709752458e527571c6fcdfb8f50b80c944b16f9`，summary.csv `8c7dea4f0dc6abf8631d8fab5fad5824ef77e8e20f49128edd75a60dc7890764`，completed-methods.csv `1d4fd1adb7725a8d3f50c3f0eca06ad4ef6f0866eb0bde6bc34c572640d42e06`。

### Stage 2 主表快照，12 月 15 日 10:47:18 北京时间

- 已完成 18/120 组，31 组执行中或等待原卡，1 组处于中断状态，70 组待领取。共 133/660 个完整方法点，包含结算组的 102 个，另有 32 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2454 次，竞争告警 2086 次，自动恢复 1751 次。A10 绑定 16 组，结算 12 组，累计派发 39 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `b0f2447eb139ae6bf5078d905c02f39ade553857d22ab709d0451fc9b79f2a3a`，summary.csv `8c7dea4f0dc6abf8631d8fab5fad5824ef77e8e20f49128edd75a60dc7890764`，completed-methods.csv `14b7a92a03f84dd86167a821b08367c1a6a5bca9fd03eedadbf43837543ea20c`。

### Stage 2 主表快照，12 月 15 日 10:48:18 北京时间

- 已完成 18/120 组，32 组执行中或等待原卡，0 组处于中断状态，70 组待领取。共 133/660 个完整方法点，包含结算组的 102 个，另有 33 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2457 次，竞争告警 2088 次，自动恢复 1753 次。A10 绑定 16 组，结算 12 组，累计派发 39 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `7fcdc8673b954d9be634b42ef709752458e527571c6fcdfb8f50b80c944b16f9`，summary.csv `8c7dea4f0dc6abf8631d8fab5fad5824ef77e8e20f49128edd75a60dc7890764`，completed-methods.csv `cc93b0863faae8549d822b9ca0cf2039176a59aa8f280d4b1a02b38c4fcc94ba`。

### Stage 2 主表快照，12 月 15 日 10:49:18 北京时间

- 已完成 19/120 组，30 组执行中或等待原卡，1 组处于中断状态，70 组待领取。共 135/660 个完整方法点，包含结算组的 107 个，另有 31 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2466 次，竞争告警 2089 次，自动恢复 1754 次。A10 绑定 16 组，结算 13 组，累计派发 40 次，竞争告警 0 次，自动恢复 0 次。
- 新结算组按同卡整批吞吐比较。Ouro-1.4B-Thinking MATH-500 B=16 greedy（a10 · 28724466）最快 FG Cost 2614.01 tok/s，2.19×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `cc0d4632ab5265f29dc851a0a5145345feeac7fa880ad55ed2d137b62d059ffd`，summary.csv `c445570ac4d5425016d18c9b11f557d03e1a835b29253dc902bc2df75bab2c34`，completed-methods.csv `812222248bff921d02e570fa2f85ffa45cafa5727afe88af751d50f6c6f49b33`。

### Stage 2 主表快照，12 月 15 日 10:50:19 北京时间

- 已完成 19/120 组，31 组执行中或等待原卡，0 组处于中断状态，70 组待领取。共 136/660 个完整方法点，包含结算组的 107 个，另有 30 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2478 次，竞争告警 2092 次，自动恢复 1757 次。A10 绑定 16 组，结算 13 组，累计派发 40 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `c92fd979db28106d1c2eac5ae3c287c960f2cf421182836fdeece90f1ab31622`，summary.csv `c445570ac4d5425016d18c9b11f557d03e1a835b29253dc902bc2df75bab2c34`，completed-methods.csv `2e99ccc1293abdc06ae5cd4f201ed520b93f83766f33ceec21e6d554091ef4c7`。

### Stage 2 主表快照，12 月 15 日 10:52:19 北京时间

- 已完成 19/120 组，31 组执行中或等待原卡，0 组处于中断状态，70 组待领取。共 137/660 个完整方法点，包含结算组的 107 个，另有 29 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2492 次，竞争告警 2095 次，自动恢复 1760 次。A10 绑定 16 组，结算 13 组，累计派发 41 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `c92fd979db28106d1c2eac5ae3c287c960f2cf421182836fdeece90f1ab31622`，summary.csv `c445570ac4d5425016d18c9b11f557d03e1a835b29253dc902bc2df75bab2c34`，completed-methods.csv `ece00ac39b60258d5b3406e5ff7b329ab79e02406dfcd42fa5f1b4eb2663a7d8`。

### Stage 2 主表快照，12 月 15 日 10:53:20 北京时间

- 已完成 19/120 组，31 组执行中或等待原卡，0 组处于中断状态，70 组待领取。共 137/660 个完整方法点，包含结算组的 107 个，另有 30 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2497 次，竞争告警 2098 次，自动恢复 1763 次。A10 绑定 16 组，结算 13 组，累计派发 41 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `c92fd979db28106d1c2eac5ae3c287c960f2cf421182836fdeece90f1ab31622`，summary.csv `c445570ac4d5425016d18c9b11f557d03e1a835b29253dc902bc2df75bab2c34`，completed-methods.csv `2641f60e58ece6f19da971671684a808d86a916be9aa8d51e3d02cde2df60c99`。

### Stage 2 主表快照，12 月 15 日 10:54:20 北京时间

- 已完成 20/120 组，30 组执行中或等待原卡，0 组处于中断状态，70 组待领取。共 138/660 个完整方法点，包含结算组的 112 个，另有 29 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2504 次，竞争告警 2102 次，自动恢复 1766 次。A10 绑定 16 组，结算 14 组，累计派发 43 次，竞争告警 0 次，自动恢复 0 次。
- 新结算组按同卡整批吞吐比较。Ouro-1.4B-Thinking MATH-500 B=16 sampling（a10 · 70c9272b）最快 FG Cost 2217.42 tok/s，1.92×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `c6c5f8d0683c849f6388cb38352f2a1c3aab46a4308e2e0401f9990ecb452814`，summary.csv `8915665d0660e5d74e1f98e561b9ac4d98978827c15c6d880ffdb0e121ae7912`，completed-methods.csv `5da423c116a02f224c0020e2f781ace0f842bd789043c8e1fd7f0ae2dbc74a60`。

### Stage 2 主表快照，12 月 15 日 10:55:21 北京时间

- 已完成 20/120 组，30 组执行中或等待原卡，0 组处于中断状态，70 组待领取。共 139/660 个完整方法点，包含结算组的 112 个，另有 29 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2509 次，竞争告警 2104 次，自动恢复 1769 次。A10 绑定 16 组，结算 14 组，累计派发 44 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `c6c5f8d0683c849f6388cb38352f2a1c3aab46a4308e2e0401f9990ecb452814`，summary.csv `8915665d0660e5d74e1f98e561b9ac4d98978827c15c6d880ffdb0e121ae7912`，completed-methods.csv `b215df0a1015f15524ef7b3487a2f36c7aacf58489dfdce6362ee722cb48986a`。

## Stage 2 运维第 33 轮（33/10，本窗口不限轮）

1. 目的。恢复因零共同解码区间而暂停的 Git 轻量汇总。10:57:52 A10 只读核对 Raven MATH-500 B16 Greedy 的 B4 尾批，AR、LoopSpec 都为 [128,128,128,1] 个生成 token，末行首 token 终止。原始 decode_tokens=381，live_B_tokens=0、live_B_seconds=0.0，无定义的 live_B_tok_s 在 CSV 为空，原发布器 float('') 报错。三机主表与原始采集继续。
2. 步骤。仅对 live_B 计数与时长都为零的记录要求吞吐留空，报告用破折号标识；非零分母仍逐项复算，其他缺失拒绝。
3. 范围。paper_follow.py、test_paper_follow.py 和记录；不改原始 JSON、远端计算、发布过的结果与速度分母。
4. 标准。0/0 不写成 0 tok/s。有效整批和尾批分别保留，同卡倍率和 host、UUID、输入、样本数及既有行核对继续有效。
5. 风险。不能用零时长掩盖非零 token 或无依据的缺失字段。添加反例，已结算组不重跑。
6. 验证。静态检查、单测、重放真实进度快照，push 与运维树 pull 后恢复经 X5 的发布器并核对远端分支。

- 第 32 轮现场验收。10:55:09 只读核对，A13 记录了 15 次本任务子进程的中断归属核验与收尾，复核同一服务器下 2964570、2964571 及 2973491、2973492 均已退出。三机既有控制器均在运行，A13 快速通道三个新组仍因短暂空闲与让卡未结算。
- 第 33 轮提交 `69bbf8a38`，ruff、compileall、48 项 unittest、Git 检查及同步均为 0。重放包含 143 个完整方法点的真实快照退出 0。针对 Raven MATH-500 B16 尾批 AR、LoopSpec 的 0/0，保留空的 live_B_tok_s，继续使用逐项校验过的整批解码吞吐与原 AR 配对。原始 JSON 未修改。
### Stage 2 主表快照，12 月 15 日 10:58:22 北京时间

- 已完成 20/120 组，31 组执行中或等待原卡，0 组处于中断状态，69 组待领取。共 143/660 个完整方法点，包含结算组的 112 个，另有 25 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2525 次，竞争告警 2110 次，自动恢复 1775 次。A10 绑定 17 组，结算 14 组，累计派发 46 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `ff973c24a41e4abd43c85a2a80d1bb94f24040c51abd82c30e17a8810068fd0e`，summary.csv `8915665d0660e5d74e1f98e561b9ac4d98978827c15c6d880ffdb0e121ae7912`，completed-methods.csv `35b621579e53270dbfc048b292123f1b50af962bf20c45da1183d8392a498c78`。

### Stage 2 主表快照，12 月 15 日 10:59:22 北京时间

- 已完成 20/120 组，31 组执行中或等待原卡，0 组处于中断状态，69 组待领取。共 145/660 个完整方法点，包含结算组的 112 个，另有 24 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2525 次，竞争告警 2110 次，自动恢复 1775 次。A10 绑定 17 组，结算 14 组，累计派发 46 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `ff973c24a41e4abd43c85a2a80d1bb94f24040c51abd82c30e17a8810068fd0e`，summary.csv `8915665d0660e5d74e1f98e561b9ac4d98978827c15c6d880ffdb0e121ae7912`，completed-methods.csv `30b30290a39beaa0674aba410fa87a7e3788433c01148a3bc086ea6c6f183c15`。

### Stage 2 主表快照，12 月 15 日 11:00:23 北京时间

- 已完成 20/120 组，30 组执行中或等待原卡，1 组处于中断状态，69 组待领取。共 146/660 个完整方法点，包含结算组的 112 个，另有 23 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2531 次，竞争告警 2114 次，自动恢复 1777 次。A10 绑定 17 组，结算 14 组，累计派发 47 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `a1ebe107dff6ed1e2bd7ce41748dde7021e724a87f75455f271e4d47841f428e`，summary.csv `8915665d0660e5d74e1f98e561b9ac4d98978827c15c6d880ffdb0e121ae7912`，completed-methods.csv `0322033e2a86449e9c4d0e87e1e2ccdc2e9cee22fb16e244095420ce0335c2b7`。

### Stage 2 主表快照，12 月 15 日 11:01:23 北京时间

- 已完成 20/120 组，30 组执行中或等待原卡，1 组处于中断状态，69 组待领取。共 148/660 个完整方法点，包含结算组的 112 个，另有 22 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2535 次，竞争告警 2116 次，自动恢复 1780 次。A10 绑定 17 组，结算 14 组，累计派发 48 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `2bb8fcf654d298426916dcab34681d36fd478ee526fb8c480eee3f0009d139d7`，summary.csv `8915665d0660e5d74e1f98e561b9ac4d98978827c15c6d880ffdb0e121ae7912`，completed-methods.csv `e1ba2eb7a9db3d02917d5083e1ca7df00241ccd1ae5bd1653c382e18b3be15c0`。

- 12 月 15 日 11:02 A10 1.4B MATH-500 B16 两组补测完成。每组 31 个整批共 496 题，另有独立的 4 题尾批。LCSH 整批 Greedy 1.91×、Sampling 1.04×，后者低于同卡 Pure DFlash2 的 1.09×。A13 快速调度截至 11:02:59 共确认 119 次同卡认领，含重试，三个新组尚无正式输出。 补测按主机、UUID、输入哈希、样本数、提示长度、引擎提交复核原 AR 及每项加速比、接受长度和已发布的旧行。累计 16/60 个补测点，含独立尾批共 28 行，NFS 补测 summary.csv SHA256 `ad3b548e76e2fbc9089aef99f91812f61456541e258c828784d3c5054a3b36d9`，base-eligibility.csv SHA256 `b94a106267f006652c3ba84742cb42b634ad87995dde119722e8a0a2d9cebd01`。

### Stage 2 主表快照，12 月 15 日 11:03:24 北京时间

- 已完成 20/120 组，31 组执行中或等待原卡，1 组处于中断状态，68 组待领取。共 149/660 个完整方法点，包含结算组的 112 个，另有 22 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2563 次，竞争告警 2122 次，自动恢复 1787 次。A10 绑定 18 组，结算 14 组，累计派发 50 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `1cdcf71a4db6ca0112fd709e5ffe5dadce60389bc9dd94f6f11d561fc4354dbd`，summary.csv `8915665d0660e5d74e1f98e561b9ac4d98978827c15c6d880ffdb0e121ae7912`，completed-methods.csv `799c1d4da9b12b2f4f8a8aee3a60a3fbadfd0dd24e5236d3cca07877891f09b9`。

### Stage 2 主表快照，12 月 15 日 11:04:25 北京时间

- 已完成 21/120 组，32 组执行中或等待原卡，0 组处于中断状态，67 组待领取。共 150/660 个完整方法点，包含结算组的 117 个，另有 21 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2568 次，竞争告警 2123 次，自动恢复 1788 次。A10 绑定 19 组，结算 15 组，累计派发 50 次，竞争告警 0 次，自动恢复 0 次。
- 新结算组按同卡整批吞吐比较。Huginn-3.5B MATH-500 B=16 greedy（a10 · 148b5edb）最快 FG Cost 315.96 tok/s，1.76×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `ec7fb2ae84736775f29520eb01ff7d50b7c1f4227eb4d327ac10185874879c35`，summary.csv `e213a64f02d2b5e65b4a6ae684a7453583ce0e1aea87abc97e0e81451dde46c8`，completed-methods.csv `c662dc645042caebb649cef5af291a4951cd869b0734f97ccf85748d87718383`。

### Stage 2 主表快照，12 月 15 日 11:05:25 北京时间

- 已完成 22/120 组，32 组执行中或等待原卡，0 组处于中断状态，66 组待领取。共 153/660 个完整方法点，包含结算组的 122 个，另有 20 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2575 次，竞争告警 2125 次，自动恢复 1790 次。A10 绑定 20 组，结算 16 组，累计派发 51 次，竞争告警 0 次，自动恢复 0 次。
- 新结算组按同卡整批吞吐比较。Raven-Llama-3.2 MATH-500 B=16 greedy（a10 · 7d4b6573）最快 LCS 1304.84 tok/s，2.81×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `d53c12f9b781f1d61d78ad88a6b85315fd6c23e320631bed001168d2500fb4e5`，summary.csv `2899141d4a3a89f444de340525f26ca30f7b7e27b0163c203972bc40be88c1a7`，completed-methods.csv `f2a259b2cdacda99c67a9108cfbeba4036c046014dd50d845d1ba3757186a014`。

### Stage 2 主表快照，12 月 15 日 11:08:26 北京时间

- 已完成 23/120 组，31 组执行中或等待原卡，0 组处于中断状态，66 组待领取。共 155/660 个完整方法点，包含结算组的 127 个，另有 20 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2599 次，竞争告警 2132 次，自动恢复 1796 次。A10 绑定 20 组，结算 17 组，累计派发 52 次，竞争告警 0 次，自动恢复 0 次。
- 新结算组按同卡整批吞吐比较。Ouro-1.4B-Thinking HumanEval B=4 greedy（a10 · 28724466）最快 LCS 794.68 tok/s，2.32×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `3da3aaa841c29533f7b90f45e57d8f7de706238202a020e5059275b505414e02`，summary.csv `a8696f8f3edd444f3cf39c49446e0d975879e1ba4618ad70267e6726e9b8d448`，completed-methods.csv `2cfbdaad3d493b0eee9a030b92e1a7d52f13a20dc5af720b65e6f84c6a35cb83`。

### Stage 2 主表快照，12 月 15 日 11:09:26 北京时间

- 已完成 23/120 组，30 组执行中或等待原卡，1 组处于中断状态，66 组待领取。共 156/660 个完整方法点，包含结算组的 127 个，另有 20 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2602 次，竞争告警 2134 次，自动恢复 1798 次。A10 绑定 20 组，结算 17 组，累计派发 52 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `67972904168cc6d26805b74b690f74f8703b4eb682811ba4499f178171cfb11d`，summary.csv `a8696f8f3edd444f3cf39c49446e0d975879e1ba4618ad70267e6726e9b8d448`，completed-methods.csv `86c2803b95938963fed8fc5925dac73c7cf1ddd451ad5654a95cb22c5c74f14b`。

### Stage 2 主表快照，12 月 15 日 11:10:27 北京时间

- 已完成 23/120 组，30 组执行中或等待原卡，1 组处于中断状态，66 组待领取。共 157/660 个完整方法点，包含结算组的 127 个，另有 20 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2606 次，竞争告警 2136 次，自动恢复 1800 次。A10 绑定 20 组，结算 17 组，累计派发 53 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `13e3f258484b1054722a70c66e854d6fcb5d781660695076e5cd8ed03d97c501`，summary.csv `a8696f8f3edd444f3cf39c49446e0d975879e1ba4618ad70267e6726e9b8d448`，completed-methods.csv `8aa5f951abdd644ca08a3141aca300b1502719a8f8beba7aa0aa6b5e97073b29`。

### A13 快速派工首次写入可复核的主表批次，12 月 15 日 11:09 北京时间

- 3 号卡 `GPU-5c246b45-e69d-f105-7e30-c7a2d2b4f4c8` 自动续接此前快速通道新领的 `main__Huginn-3.5B__HumanEval__16__sampling`。证据为正式 NFS 目录中的 `quick/499251/898652003.json`，双机各 8 张卡同轮采样，A13 本卡显存 11 MiB、利用率 0%、无计算进程、pmon 明确空闲。该次从 A13 采样至 claim 用时 2.470 秒。子进程 3114508 持有 UUID 和原组锁，bench 3114568，SGLang 服务 3114705。
- 按原输入哈希 `f4b9a2f60f04983f994f10526140c5dbf6777393201694ab4d16f1ca71e48a57`、绑定、冻结提交、服务方法、http-stream 与有效行数交叉核验。11:08:16 至 11:08:50 已写入 full/ar/0-0-0.json 至 3-0-0.json，4 批共 64 条，均早于 11:08:56 的让卡通知。文件号 `1797304009468206402` 的 launch、yield、exit 记录显示本任务 bench 以 -2 退出，11:09:45 前原卡 rearm 返回 0。64 条保留续跑，未计为完整方法点或整组。
- A10 4–7 号卡在 11:10:37 复核时均为 0 MiB、0%、无计算进程且 pmon 空闲，仍维持此前用户指定的四个可用 UUID，仅在 A10 0–3 号卡上派工。
### Stage 2 主表快照，12 月 15 日 11:10:27 北京时间

- 已完成 23/120 组，30 组执行中或等待原卡，1 组处于中断状态，66 组待领取。共 157/660 个完整方法点，包含结算组的 127 个，另有 20 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2606 次，竞争告警 2136 次，自动恢复 1802 次。A10 绑定 20 组，结算 17 组，累计派发 53 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `13e3f258484b1054722a70c66e854d6fcb5d781660695076e5cd8ed03d97c501`，summary.csv `a8696f8f3edd444f3cf39c49446e0d975879e1ba4618ad70267e6726e9b8d448`，completed-methods.csv `8aa5f951abdd644ca08a3141aca300b1502719a8f8beba7aa0aa6b5e97073b29`。

### Stage 2 主表快照，12 月 15 日 11:11:27 北京时间

- 已完成 23/120 组，31 组执行中或等待原卡，0 组处于中断状态，66 组待领取。共 158/660 个完整方法点，包含结算组的 127 个，另有 20 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2608 次，竞争告警 2136 次，自动恢复 1802 次。A10 绑定 20 组，结算 17 组，累计派发 53 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `3da3aaa841c29533f7b90f45e57d8f7de706238202a020e5059275b505414e02`，summary.csv `a8696f8f3edd444f3cf39c49446e0d975879e1ba4618ad70267e6726e9b8d448`，completed-methods.csv `543c8c46d2228a09f88a1df969915ac859ca407894a5b6543643fb068a6b34c4`。

### Stage 2 主表快照，12 月 15 日 11:12:28 北京时间

- 已完成 23/120 组，32 组执行中或等待原卡，0 组处于中断状态，65 组待领取。共 160/660 个完整方法点，包含结算组的 127 个，另有 20 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2617 次，竞争告警 2137 次，自动恢复 1803 次。A10 绑定 21 组，结算 17 组，累计派发 54 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `a62727a812ce82aa51e446623cbb06804d0cddca3f3dcb7e1b123264312f74bc`，summary.csv `a8696f8f3edd444f3cf39c49446e0d975879e1ba4618ad70267e6726e9b8d448`，completed-methods.csv `178761ce8e0ffd7df85fc5e32819384f204ff8091b1731f60387991958a874f1`。

- 12 月 15 日 11:14 A10 GPU-28724466 新增 Ouro-1.4B-Thinking HumanEval B=4 Greedy 补测。原 AR 342.75 tok/s，Pure DFlash2 546.76 tok/s（1.60×，接受长度 2.71），LCSH 807.07 tok/s（2.35×，接受长度 3.61）。 补测按主机、UUID、输入哈希、样本数、提示长度、引擎提交复核原 AR 及每项加速比、接受长度和已发布的旧行。累计 18/60 个补测点，含独立尾批共 30 行，NFS 补测 summary.csv SHA256 `b12db635ad215210aa84dbead155ab41b055d531523e4504122edb923f940992`，base-eligibility.csv SHA256 `3afe4b38bd6916d0fe49f98507f57e078172077977ab5cdbe773d3a61eade801`。

### Stage 2 主表快照，12 月 15 日 11:14:28 北京时间

- 已完成 23/120 组，32 组执行中或等待原卡，0 组处于中断状态，65 组待领取。共 161/660 个完整方法点，包含结算组的 127 个，另有 20 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2628 次，竞争告警 2141 次，自动恢复 1806 次。A10 绑定 21 组，结算 17 组，累计派发 54 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `a62727a812ce82aa51e446623cbb06804d0cddca3f3dcb7e1b123264312f74bc`，summary.csv `a8696f8f3edd444f3cf39c49446e0d975879e1ba4618ad70267e6726e9b8d448`，completed-methods.csv `7c8cd3efa7c3e4605892227bbd3ae5c4459bd1d9d8d2db6f8359f7b8303ddac3`。

### Stage 2 主表快照，12 月 15 日 11:15:29 北京时间

- 已完成 24/120 组，31 组执行中或等待原卡，0 组处于中断状态，65 组待领取。共 162/660 个完整方法点，包含结算组的 132 个，另有 21 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2631 次，竞争告警 2141 次，自动恢复 1807 次。A10 绑定 21 组，结算 18 组，累计派发 55 次，竞争告警 0 次，自动恢复 0 次。
- 新结算组按同卡整批吞吐比较。Ouro-1.4B-Thinking HumanEval B=4 sampling（a10 · 70c9272b）最快 FG Cost 697.78 tok/s，2.09×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `38c2928386072f65f18fdb0036eb41a298773f08682de2caf3a31f921bd009d5`，summary.csv `9d6867fe856633b94e4cf3442807a9d8e192a9c683781902a47d7886eef996cf`，completed-methods.csv `55a7c90d6d3b0b96ed4c8ce09f8f48110543d7c348057b5f91bd446edbacad6e`。

### Stage 2 主表快照，12 月 15 日 11:16:29 北京时间

- 已完成 24/120 组，31 组执行中或等待原卡，0 组处于中断状态，65 组待领取。共 163/660 个完整方法点，包含结算组的 132 个，另有 21 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2638 次，竞争告警 2144 次，自动恢复 1809 次。A10 绑定 21 组，结算 18 组，累计派发 55 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `38c2928386072f65f18fdb0036eb41a298773f08682de2caf3a31f921bd009d5`，summary.csv `9d6867fe856633b94e4cf3442807a9d8e192a9c683781902a47d7886eef996cf`，completed-methods.csv `ddc34ec0d5e6121a58bbf0cb081818c3328b500486712e50ff343a9588dc2410`。

### Stage 2 主表快照，12 月 15 日 11:17:30 北京时间

- 已完成 24/120 组，31 组执行中或等待原卡，0 组处于中断状态，65 组待领取。共 164/660 个完整方法点，包含结算组的 132 个，另有 21 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2647 次，竞争告警 2146 次，自动恢复 1812 次。A10 绑定 21 组，结算 18 组，累计派发 56 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `38c2928386072f65f18fdb0036eb41a298773f08682de2caf3a31f921bd009d5`，summary.csv `9d6867fe856633b94e4cf3442807a9d8e192a9c683781902a47d7886eef996cf`，completed-methods.csv `892b27af7d2e7bf760232236f78d108f17292ed4f97f00856dd3a815bc4bd584`。

### Stage 2 主表快照，12 月 15 日 11:18:30 北京时间

- 已完成 24/120 组，31 组执行中或等待原卡，0 组处于中断状态，65 组待领取。共 164/660 个完整方法点，包含结算组的 132 个，另有 22 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2649 次，竞争告警 2149 次，自动恢复 1814 次。A10 绑定 21 组，结算 18 组，累计派发 56 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `38c2928386072f65f18fdb0036eb41a298773f08682de2caf3a31f921bd009d5`，summary.csv `9d6867fe856633b94e4cf3442807a9d8e192a9c683781902a47d7886eef996cf`，completed-methods.csv `6cc43eb2196bac2153699e2254167081670e6a9c7d8912ce49cef6fc560617a9`。

### Stage 2 主表快照，12 月 15 日 11:20:31 北京时间

- 已完成 24/120 组，32 组执行中或等待原卡，0 组处于中断状态，64 组待领取。共 165/660 个完整方法点，包含结算组的 132 个，另有 22 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2664 次，竞争告警 2151 次，自动恢复 1817 次。A10 绑定 22 组，结算 18 组，累计派发 57 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `87384fa64fe56f1ba322e894d55a0c82eda7704df575fdc24cf93130fdb08193`，summary.csv `9d6867fe856633b94e4cf3442807a9d8e192a9c683781902a47d7886eef996cf`，completed-methods.csv `0001654170b3608962ce66fb8567a15715f1979108d884bdc9cf34ad007d9f09`。

- 12 月 15 日 11:20 A10 GPU-70c9272b 新增 Ouro-1.4B-Thinking HumanEval B=4 Sampling 补测。原 AR 333.32 tok/s，Pure DFlash2 486.86 tok/s（1.46×，接受长度 2.49），LCSH 558.04 tok/s（1.67×，接受长度 3.46）。 补测按主机、UUID、输入哈希、样本数、提示长度、引擎提交复核原 AR 及每项加速比、接受长度和已发布的旧行。累计 20/60 个补测点，含独立尾批共 32 行，NFS 补测 summary.csv SHA256 `8fead9ce58512a27dc157cb4aaa09f88e2948440cc6a7717a0ad25a31ab5f063`，base-eligibility.csv SHA256 `7fe2fc9459544706babd3462ecb6491306e54e52af80a53c114678a208d0298a`。

### Stage 2 主表快照，12 月 15 日 11:21:31 北京时间

- 已完成 24/120 组，32 组执行中或等待原卡，0 组处于中断状态，64 组待领取。共 165/660 个完整方法点，包含结算组的 132 个，另有 23 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2677 次，竞争告警 2153 次，自动恢复 1819 次。A10 绑定 22 组，结算 18 组，累计派发 57 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `87384fa64fe56f1ba322e894d55a0c82eda7704df575fdc24cf93130fdb08193`，summary.csv `9d6867fe856633b94e4cf3442807a9d8e192a9c683781902a47d7886eef996cf`，completed-methods.csv `4baa9fb3c71175844ce58ce3230b147ef712ae1352600f8aeaf80bf195909ecd`。

### Stage 2 主表快照，12 月 15 日 11:22:32 北京时间

- 已完成 25/120 组，31 组执行中或等待原卡，1 组处于中断状态，63 组待领取。共 166/660 个完整方法点，包含结算组的 137 个，另有 23 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2684 次，竞争告警 2157 次，自动恢复 1822 次。A10 绑定 23 组，结算 19 组，累计派发 58 次，竞争告警 0 次，自动恢复 0 次。
- 新结算组按同卡整批吞吐比较。Raven-Llama-3.2 HumanEval B=4 greedy（a10 · 7d4b6573）最快 LCS 596.32 tok/s，4.11×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `6efb750ff726021fe8314f4fab62e0f90ba09191023591867ae8a740d5c8c572`，summary.csv `a759939cd9babf01bbbf3bf449b55b86cc9b633f41c9eafaa8c7be4d02291215`，completed-methods.csv `83f9f1a2a3f96f5c6c29c352b7b7572ee78bc2226ae957d4984f9d42a856c456`。

### Stage 2 主表快照，12 月 15 日 11:23:32 北京时间

- 已完成 25/120 组，30 组执行中或等待原卡，2 组处于中断状态，63 组待领取。共 166/660 个完整方法点，包含结算组的 137 个，另有 25 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2691 次，竞争告警 2161 次，自动恢复 1825 次。A10 绑定 23 组，结算 19 组，累计派发 58 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `e6d5f54de8fc0715a51a52c6cddbca32b6e9ed68c0115245de8252ee0c3034c6`，summary.csv `a759939cd9babf01bbbf3bf449b55b86cc9b633f41c9eafaa8c7be4d02291215`，completed-methods.csv `9c10bbaf3833c6e7e9b6e5578ecdb0768a4f027e9406aa0fc2f6a517e5c5e1ef`。

### Stage 2 主表快照，12 月 15 日 11:24:33 北京时间

- 已完成 25/120 组，31 组执行中或等待原卡，1 组处于中断状态，63 组待领取。共 167/660 个完整方法点，包含结算组的 137 个，另有 25 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2699 次，竞争告警 2162 次，自动恢复 1828 次。A10 绑定 23 组，结算 19 组，累计派发 58 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `3c3f67d4ff98a56cfc1aa1bde1a284679f976de11402bfbddaee85a7b2080dad`，summary.csv `a759939cd9babf01bbbf3bf449b55b86cc9b633f41c9eafaa8c7be4d02291215`，completed-methods.csv `4f07d9ed263cea4bbef45b45862fa457fc92503d7e58393798a49620efe6eec6`。

### Stage 2 主表快照，12 月 15 日 11:26:33 北京时间

- 已完成 25/120 组，31 组执行中或等待原卡，1 组处于中断状态，63 组待领取。共 167/660 个完整方法点，包含结算组的 137 个，另有 26 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2715 次，竞争告警 2168 次，自动恢复 1833 次。A10 绑定 23 组，结算 19 组，累计派发 58 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `322e1feb3cc7991891f16a66fcac9c8747ef597e25041a6fdef83c0e2c0b6691`，summary.csv `a759939cd9babf01bbbf3bf449b55b86cc9b633f41c9eafaa8c7be4d02291215`，completed-methods.csv `34f3fa5395d83677c5c652cbcd4df381a5f25571bfd1142c3c15aa8b263e0437`。

### Stage 2 主表快照，12 月 15 日 11:27:34 北京时间

- 已完成 25/120 组，31 组执行中或等待原卡，1 组处于中断状态，63 组待领取。共 167/660 个完整方法点，包含结算组的 137 个，另有 28 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2725 次，竞争告警 2170 次，自动恢复 1835 次。A10 绑定 23 组，结算 19 组，累计派发 58 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `3c3f67d4ff98a56cfc1aa1bde1a284679f976de11402bfbddaee85a7b2080dad`，summary.csv `a759939cd9babf01bbbf3bf449b55b86cc9b633f41c9eafaa8c7be4d02291215`，completed-methods.csv `4f4a1d5409d622cb14bbce5441871eac61a16cfd03e49077191bdd6d84865520`。

### Stage 2 主表快照，12 月 15 日 11:28:34 北京时间

- 已完成 25/120 组，32 组执行中或等待原卡，0 组处于中断状态，63 组待领取。共 168/660 个完整方法点，包含结算组的 137 个，另有 27 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2731 次，竞争告警 2172 次，自动恢复 1839 次。A10 绑定 23 组，结算 19 组，累计派发 58 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `974d034eaa48599a43760e7048052a5083c87dc93813ea659e3a7cf42c409c1c`，summary.csv `a759939cd9babf01bbbf3bf449b55b86cc9b633f41c9eafaa8c7be4d02291215`，completed-methods.csv `f63832c23252f223fab63a002cc6b8d1f1dc4524d24b058ac8707f164459ef06`。

### Stage 2 主表快照，12 月 15 日 11:29:35 北京时间

- 已完成 25/120 组，31 组执行中或等待原卡，1 组处于中断状态，63 组待领取。共 169/660 个完整方法点，包含结算组的 137 个，另有 27 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2741 次，竞争告警 2174 次，自动恢复 1840 次。A10 绑定 23 组，结算 19 组，累计派发 58 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `3c3f67d4ff98a56cfc1aa1bde1a284679f976de11402bfbddaee85a7b2080dad`，summary.csv `a759939cd9babf01bbbf3bf449b55b86cc9b633f41c9eafaa8c7be4d02291215`，completed-methods.csv `6d58fc9a51ff07beb4b7222f422f09ce18aa3b260be1d11420587c1d48d1289d`。

### Stage 2 主表快照，12 月 15 日 11:30:35 北京时间

- 已完成 26/120 组，31 组执行中或等待原卡，0 组处于中断状态，63 组待领取。共 170/660 个完整方法点，包含结算组的 142 个，另有 27 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2750 次，竞争告警 2177 次，自动恢复 1844 次。A10 绑定 23 组，结算 20 组，累计派发 58 次，竞争告警 0 次，自动恢复 0 次。
- 新结算组按同卡整批吞吐比较。Huginn-3.5B HumanEval B=4 greedy（a10 · 148b5edb）最快 LCS 131.46 tok/s，3.35×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `b371e4094a8509772575308aaab2303dbada226d6140b995c42f7a6700b452d9`，summary.csv `d9123571421077d07b85c485c1554ccd19f4a7f788a4d5f4e7282b68434f12f7`，completed-methods.csv `4dcc13b061622b286ebf136e1df3de16b640f1eff3c9ef99d6b0be450b549056`。

### Stage 2 主表快照，12 月 15 日 11:31:36 北京时间

- 已完成 26/120 组，32 组执行中或等待原卡，0 组处于中断状态，62 组待领取。共 171/660 个完整方法点，包含结算组的 142 个，另有 27 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2757 次，竞争告警 2180 次，自动恢复 1847 次。A10 绑定 24 组，结算 20 组，累计派发 59 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `a1dbaaf6f91b10dfde5eada9cf8a1b2059ff70dbafa3844ef27e86e9f49e9a1d`，summary.csv `d9123571421077d07b85c485c1554ccd19f4a7f788a4d5f4e7282b68434f12f7`，completed-methods.csv `396610b23d3584809bb935d1da8232828e6fb6f011a4fae1f716ae599f1ab2a0`。

### Stage 2 主表快照，12 月 15 日 11:32:36 北京时间

- 已完成 26/120 组，32 组执行中或等待原卡，0 组处于中断状态，62 组待领取。共 172/660 个完整方法点，包含结算组的 142 个，另有 27 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2763 次，竞争告警 2180 次，自动恢复 1847 次。A10 绑定 24 组，结算 20 组，累计派发 59 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `a1dbaaf6f91b10dfde5eada9cf8a1b2059ff70dbafa3844ef27e86e9f49e9a1d`，summary.csv `d9123571421077d07b85c485c1554ccd19f4a7f788a4d5f4e7282b68434f12f7`，completed-methods.csv `a1adb56b9dfbea895e8d6b2433854722e41ba0404a6af0016bfdb55830dfd9c2`。

### Stage 2 主表快照，12 月 15 日 11:34:37 北京时间

- 已完成 26/120 组，32 组执行中或等待原卡，0 组处于中断状态，62 组待领取。共 172/660 个完整方法点，包含结算组的 142 个，另有 28 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2781 次，竞争告警 2184 次，自动恢复 1851 次。A10 绑定 24 组，结算 20 组，累计派发 59 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `a1dbaaf6f91b10dfde5eada9cf8a1b2059ff70dbafa3844ef27e86e9f49e9a1d`，summary.csv `d9123571421077d07b85c485c1554ccd19f4a7f788a4d5f4e7282b68434f12f7`，completed-methods.csv `2ad4b3ad94acfa888f412b5b8ed8155605c282419d86fde5798194e9998293dd`。

### Stage 2 主表快照，12 月 15 日 11:35:37 北京时间

- 已完成 27/120 组，30 组执行中或等待原卡，1 组处于中断状态，62 组待领取。共 173/660 个完整方法点，包含结算组的 147 个，另有 27 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2790 次，竞争告警 2187 次，自动恢复 1854 次。A10 绑定 24 组，结算 21 组，累计派发 60 次，竞争告警 0 次，自动恢复 0 次。
- 新结算组按同卡整批吞吐比较。Ouro-1.4B-Thinking MATH-500 B=8 greedy（a10 · 28724466）最快 FG Cost 1645.70 tok/s，2.52×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `4855c5bea64c112ec022343dc9e2829549dccc46b35279c7408c60ad90c6094b`，summary.csv `0b4af5324376f7c7bcfe780b535987fb55bd1723ec61999a727e8d6ff0fe0454`，completed-methods.csv `ed7661555f44d5f57734d07a6ea6e06f52a2ba431ae39b215d05070314547282`。

### Stage 2 主表快照，12 月 15 日 11:36:38 北京时间

- 已完成 27/120 组，31 组执行中或等待原卡，0 组处于中断状态，62 组待领取。共 173/660 个完整方法点，包含结算组的 147 个，另有 28 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2791 次，竞争告警 2190 次，自动恢复 1857 次。A10 绑定 24 组，结算 21 组，累计派发 60 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `18e2bf895548901066322f1245ca6e354e648bd2dc59f7716f9055c0846c273a`，summary.csv `0b4af5324376f7c7bcfe780b535987fb55bd1723ec61999a727e8d6ff0fe0454`，completed-methods.csv `52cb909d1e99b1fb92a9f28614aad93a14bc591dcd59788bb32501b51a501e83`。

### Stage 2 主表快照，12 月 15 日 11:37:49 北京时间

- 已完成 27/120 组，29 组执行中或等待原卡，2 组处于中断状态，62 组待领取。共 174/660 个完整方法点，包含结算组的 147 个，另有 27 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2804 次，竞争告警 2193 次，自动恢复 1860 次。A10 绑定 24 组，结算 21 组，累计派发 61 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `71b9fadea0f899871d022fd4b6dbe714ef590af4759c5dcc9ecff03cbb164f40`，summary.csv `0b4af5324376f7c7bcfe780b535987fb55bd1723ec61999a727e8d6ff0fe0454`，completed-methods.csv `d294b9f0eb971fd677103e1efd77de406ec49d17cc5550e4696e85db3abfb269`。

### Stage 2 主表快照，12 月 15 日 11:38:49 北京时间

- 已完成 27/120 组，31 组执行中或等待原卡，0 组处于中断状态，62 组待领取。共 175/660 个完整方法点，包含结算组的 147 个，另有 27 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2815 次，竞争告警 2195 次，自动恢复 1862 次。A10 绑定 24 组，结算 21 组，累计派发 61 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `18e2bf895548901066322f1245ca6e354e648bd2dc59f7716f9055c0846c273a`，summary.csv `0b4af5324376f7c7bcfe780b535987fb55bd1723ec61999a727e8d6ff0fe0454`，completed-methods.csv `34eeea92ac4603c91ca59e93acad78005e2154a17c49560ecd005504a094e7ac`。

### Stage 2 主表快照，12 月 15 日 11:39:50 北京时间

- 已完成 27/120 组，31 组执行中或等待原卡，0 组处于中断状态，62 组待领取。共 176/660 个完整方法点，包含结算组的 147 个，另有 26 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2816 次，竞争告警 2196 次，自动恢复 1864 次。A10 绑定 24 组，结算 21 组，累计派发 61 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `18e2bf895548901066322f1245ca6e354e648bd2dc59f7716f9055c0846c273a`，summary.csv `0b4af5324376f7c7bcfe780b535987fb55bd1723ec61999a727e8d6ff0fe0454`，completed-methods.csv `1111681b98f68c2ee97d4ca6bfd57388927597784899f10a5f17c726ce383b61`。

### Stage 2 主表快照，12 月 15 日 11:41:50 北京时间

- 已完成 27/120 组，31 组执行中或等待原卡，0 组处于中断状态，62 组待领取。共 177/660 个完整方法点，包含结算组的 147 个，另有 25 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2834 次，竞争告警 2199 次，自动恢复 1866 次。A10 绑定 24 组，结算 21 组，累计派发 63 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `18e2bf895548901066322f1245ca6e354e648bd2dc59f7716f9055c0846c273a`，summary.csv `0b4af5324376f7c7bcfe780b535987fb55bd1723ec61999a727e8d6ff0fe0454`，completed-methods.csv `9c912fceba248b492c30da057b000956d05515f9a0dc6246b18c4da1d997638b`。

### Stage 2 主表快照，12 月 15 日 11:42:51 北京时间

- 已完成 27/120 组，30 组执行中或等待原卡，1 组处于中断状态，62 组待领取。共 177/660 个完整方法点，包含结算组的 147 个，另有 26 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2838 次，竞争告警 2201 次，自动恢复 1868 次。A10 绑定 24 组，结算 21 组，累计派发 64 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `e20b2e6ffdbef764d823b451bde119c69f576f43ffeb3bef54b056f71c6c2ab9`，summary.csv `0b4af5324376f7c7bcfe780b535987fb55bd1723ec61999a727e8d6ff0fe0454`，completed-methods.csv `c46dd40a45fa7f73ede24d5acc151842b51eaab6048c5a9b5002c930e0ff567b`。

- 12 月 15 日 11:43 A10 GPU-28724466 新增 Ouro-1.4B-Thinking MATH-500 B=8 Greedy 补测。原 AR 653.96 tok/s，Pure DFlash2 942.22 tok/s（1.44×，接受长度 2.92），LCSH 1442.01 tok/s（2.21×，接受长度 3.67）。末尾 4 条另列。 补测按主机、UUID、输入哈希、样本数、提示长度、引擎提交复核原 AR 及每项加速比、接受长度和已发布的旧行。累计 22/60 个补测点，含独立尾批共 36 行，NFS 补测 summary.csv SHA256 `19842bbd6a52ef046cf5a441825edba9a21497f2c68dfa3c657b66d21cbc0e06`，base-eligibility.csv SHA256 `c54748c39aa8030497528111abf5365c10a979fec6e8fd07d66140c34c397708`。

### Stage 2 主表快照，12 月 15 日 11:44:52 北京时间

- 已完成 28/120 组，31 组执行中或等待原卡，0 组处于中断状态，61 组待领取。共 178/660 个完整方法点，包含结算组的 152 个，另有 26 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2843 次，竞争告警 2204 次，自动恢复 1871 次。A10 绑定 25 组，结算 22 组，累计派发 65 次，竞争告警 0 次，自动恢复 0 次。
- 新结算组按同卡整批吞吐比较。Ouro-1.4B-Thinking MATH-500 B=8 sampling（a10 · 70c9272b）最快 FG Cost 1427.80 tok/s，2.25×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `1c91c0365c4d8212a4bf70535571d5f0f786faacc0a0ed156bcb1b6609896d66`，summary.csv `dbfbd847d3c1000d638d9398dc0476814d27742ee146fa5fbd7e144e4aad55b5`，completed-methods.csv `a43c45ff151aa54a25bbe54d597482011fe5132607d85192e17fd4d2782a3769`。

### Stage 2 主表快照，12 月 15 日 11:45:52 北京时间

- 已完成 28/120 组，31 组执行中或等待原卡，0 组处于中断状态，61 组待领取。共 179/660 个完整方法点，包含结算组的 152 个，另有 25 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2847 次，竞争告警 2205 次，自动恢复 1873 次。A10 绑定 25 组，结算 22 组，累计派发 65 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `1c91c0365c4d8212a4bf70535571d5f0f786faacc0a0ed156bcb1b6609896d66`，summary.csv `dbfbd847d3c1000d638d9398dc0476814d27742ee146fa5fbd7e144e4aad55b5`，completed-methods.csv `4d9b54abe5c30a1d9f03895f1df3b92e65267ab87a6bc8ff5de57539d0c06f9b`。

### Stage 2 主表快照，12 月 15 日 11:46:53 北京时间

- 已完成 28/120 组，30 组执行中或等待原卡，1 组处于中断状态，61 组待领取。共 180/660 个完整方法点，包含结算组的 152 个，另有 24 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2856 次，竞争告警 2208 次，自动恢复 1875 次。A10 绑定 25 组，结算 22 组，累计派发 66 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `68b4271f2eef4a591f5c0d1ca4aa1da059aa27660165c1b9a47554499faae986`，summary.csv `dbfbd847d3c1000d638d9398dc0476814d27742ee146fa5fbd7e144e4aad55b5`，completed-methods.csv `5974d975fa5c839f5150c8b713227bc98c60cbfc30230e0584dd3cc5f6ed462a`。

### Stage 2 主表快照，12 月 15 日 11:48:53 北京时间

- 已完成 28/120 组，31 组执行中或等待原卡，0 组处于中断状态，61 组待领取。共 182/660 个完整方法点，包含结算组的 152 个，另有 23 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2868 次，竞争告警 2211 次，自动恢复 1879 次。A10 绑定 25 组，结算 22 组，累计派发 66 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `1c91c0365c4d8212a4bf70535571d5f0f786faacc0a0ed156bcb1b6609896d66`，summary.csv `dbfbd847d3c1000d638d9398dc0476814d27742ee146fa5fbd7e144e4aad55b5`，completed-methods.csv `186b45fe167a5fcd58b68fb30ee74724b698a46c148287936f31f2a0f9bc80ba`。

### Stage 2 主表快照，12 月 15 日 11:50:54 北京时间

- 已完成 28/120 组，30 组执行中或等待原卡，1 组处于中断状态，61 组待领取。共 183/660 个完整方法点，包含结算组的 152 个，另有 22 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2891 次，竞争告警 2217 次，自动恢复 1884 次。A10 绑定 25 组，结算 22 组，累计派发 67 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `33b422dcec209bf86c56203142c618c1af14bbf1acd62365922783f27dc77d76`，summary.csv `dbfbd847d3c1000d638d9398dc0476814d27742ee146fa5fbd7e144e4aad55b5`，completed-methods.csv `5d547b3849ab068cc57a0c46b96ace3a6dae8fe9dbb7c79e86b44935f260bc13`。

### Stage 2 主表快照，12 月 15 日 11:52:05 北京时间

- 已完成 28/120 组，31 组执行中或等待原卡，0 组处于中断状态，61 组待领取。共 184/660 个完整方法点，包含结算组的 152 个，另有 22 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2900 次，竞争告警 2220 次，自动恢复 1888 次。A10 绑定 25 组，结算 22 组，累计派发 68 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `1c91c0365c4d8212a4bf70535571d5f0f786faacc0a0ed156bcb1b6609896d66`，summary.csv `dbfbd847d3c1000d638d9398dc0476814d27742ee146fa5fbd7e144e4aad55b5`，completed-methods.csv `6a82ddcd63aab63e8209d69ea21c21f00ba749c2c48318aae4a890e354b7ba3e`。

### Stage 2 主表快照，12 月 15 日 11:53:06 北京时间

- 已完成 28/120 组，31 组执行中或等待原卡，1 组处于中断状态，60 组待领取。共 184/660 个完整方法点，包含结算组的 152 个，另有 23 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2911 次，竞争告警 2223 次，自动恢复 1890 次。A10 绑定 26 组，结算 22 组，累计派发 69 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `583e5e74805f42a0a817bf45c196f0851c21d03677cb1ae4c8f7cbd3603173d3`，summary.csv `dbfbd847d3c1000d638d9398dc0476814d27742ee146fa5fbd7e144e4aad55b5`，completed-methods.csv `b4f81350a833a881cfd384736de2bb6aa93319777243ba1235201b649657fe22`。

### Stage 2 主表快照，12 月 15 日 11:54:06 北京时间

- 已完成 29/120 组，32 组执行中或等待原卡，0 组处于中断状态，59 组待领取。共 185/660 个完整方法点，包含结算组的 157 个，另有 22 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2924 次，竞争告警 2226 次，自动恢复 1894 次。A10 绑定 27 组，结算 23 组，累计派发 70 次，竞争告警 0 次，自动恢复 0 次。
- 新结算组按同卡整批吞吐比较。Raven-Llama-3.2 MATH-500 B=8 greedy（a10 · 7d4b6573）最快 LCS 913.56 tok/s，3.78×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `c3f16c6c729ba6a795802ad43b2ba6fdad5515f73b9ed98062f8db81de4d948f`，summary.csv `04596009d0a9a47e257315ac21a29b8f405f8102421c3ece26df69088c9b1f60`，completed-methods.csv `8b2fef2a8cd0be9c62bd54198e262c717e72b754860c523379c7097ce86a70d7`。

- 12 月 15 日 11:53 A10 GPU-70c9272b 新增 Ouro-1.4B-Thinking MATH-500 B=8 Sampling 补测。原 AR 635.37 tok/s，Pure DFlash2 830.47 tok/s（1.31×，接受长度 2.68），LCSH 991.37 tok/s（1.56×，接受长度 3.60）。另列的 4 条尾批 LCSH 整批 88.23 tok/s（0.26×），活跃行 579.59 tok/s，服务日志显示前两条在 03:52:43–44 UTC 完成，末两条在 03:52:48 完成，保留慢样本。主表和补测文件同一时间写入，发布器检测到其他汇总文件后按保护规则退出，三份主表 CSV 哈希逐份与 11:54:06 的记录一致，一并提交。 补测按主机、UUID、输入哈希、样本数、提示长度、引擎提交复核原 AR 及每项加速比、接受长度和已发布的旧行。累计 24/60 个补测点，含独立尾批共 40 行，NFS 补测 summary.csv SHA256 `0023b3e68fc407280505ba467039ba36a05dbd71ee0ac1c799fc150cf4e9798c`，base-eligibility.csv SHA256 `a67cbe9117618e02eb775749223611fda483f7e0dfcafce2ce1ef3006a0b30d6`。

### Stage 2 主表快照，12 月 15 日 11:55:06 北京时间

- 已完成 29/120 组，32 组执行中或等待原卡，0 组处于中断状态，59 组待领取。共 186/660 个完整方法点，包含结算组的 157 个，另有 22 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2934 次，竞争告警 2230 次，自动恢复 1898 次。A10 绑定 27 组，结算 23 组，累计派发 70 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `c3f16c6c729ba6a795802ad43b2ba6fdad5515f73b9ed98062f8db81de4d948f`，summary.csv `04596009d0a9a47e257315ac21a29b8f405f8102421c3ece26df69088c9b1f60`，completed-methods.csv `61a796bba56e42a94a85b2bb681765249a4d5007de39b41bdf27e6cf26cdda03`。

### Stage 2 主表快照，12 月 15 日 11:59:08 北京时间

- 已完成 29/120 组，32 组执行中或等待原卡，0 组处于中断状态，59 组待领取。共 188/660 个完整方法点，包含结算组的 157 个，另有 22 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2974 次，竞争告警 2240 次，自动恢复 1907 次。A10 绑定 27 组，结算 23 组，累计派发 70 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `c3f16c6c729ba6a795802ad43b2ba6fdad5515f73b9ed98062f8db81de4d948f`，summary.csv `04596009d0a9a47e257315ac21a29b8f405f8102421c3ece26df69088c9b1f60`，completed-methods.csv `15001125dcc275865a030e1654cc5cb20c4406e9fe2002de9a1384c23d642fce`。

### Stage 2 主表快照，12 月 15 日 12:00:09 北京时间

- 已完成 29/120 组，32 组执行中或等待原卡，0 组处于中断状态，59 组待领取。共 188/660 个完整方法点，包含结算组的 157 个，另有 23 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2983 次，竞争告警 2242 次，自动恢复 1910 次。A10 绑定 27 组，结算 23 组，累计派发 70 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `c3f16c6c729ba6a795802ad43b2ba6fdad5515f73b9ed98062f8db81de4d948f`，summary.csv `04596009d0a9a47e257315ac21a29b8f405f8102421c3ece26df69088c9b1f60`，completed-methods.csv `ef8f8c91e9022bcf007f0975bce8a3a3c778d06a7780b82252d75caeb6f1b1d2`。

### Stage 2 主表快照，12 月 15 日 12:02:20 北京时间

- 已完成 30/120 组，30 组执行中或等待原卡，1 组处于中断状态，59 组待领取。共 189/660 个完整方法点，包含结算组的 162 个，另有 23 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 2997 次，竞争告警 2248 次，自动恢复 1915 次。A10 绑定 27 组，结算 24 组，累计派发 71 次，竞争告警 0 次，自动恢复 0 次。
- 新结算组按同卡整批吞吐比较。Ouro-1.4B-Thinking MT-Bench B=1 greedy（a10 · 28724466）最快 FG Fixed 205.36 tok/s，2.32×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `bc1a708c40ed3c9c5db26ea59361f473ef34bfbc20eaa694ff73aba191a25b5a`，summary.csv `37aa01461d53af3fe387480a1f56763be366928865a652be37c98ada2e10a1df`，completed-methods.csv `492af805154428ce60621b8150f9624e3d60cae24b9a6c5de2d0d7b3e460f4e3`。

### Stage 2 主表快照，12 月 15 日 12:03:20 北京时间

- 已完成 30/120 组，28 组执行中或等待原卡，3 组处于中断状态，59 组待领取。共 190/660 个完整方法点，包含结算组的 162 个，另有 23 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3003 次，竞争告警 2251 次，自动恢复 1916 次。A10 绑定 27 组，结算 24 组，累计派发 71 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `9f2c8f61ebfab6ae4253f68bc43a9cfe708449ce3eda5fe6b0c2c99288cac843`，summary.csv `37aa01461d53af3fe387480a1f56763be366928865a652be37c98ada2e10a1df`，completed-methods.csv `9c889b214fb80cad46150e72f157629cf6aec0c7576b4fd70c2c8578e5c578cc`。

### Stage 2 主表快照，12 月 15 日 12:04:21 北京时间

- 已完成 30/120 组，31 组执行中或等待原卡，0 组处于中断状态，59 组待领取。共 191/660 个完整方法点，包含结算组的 162 个，另有 23 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3007 次，竞争告警 2252 次，自动恢复 1920 次。A10 绑定 27 组，结算 24 组，累计派发 71 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `5a943fd752315f306637f2073b39d77757204c818e235b1d5ef7661a27cda752`，summary.csv `37aa01461d53af3fe387480a1f56763be366928865a652be37c98ada2e10a1df`，completed-methods.csv `a62abdd587393dd91654e0a48940bb660a3b78c883236a15237c458adc317928`。

### Stage 2 主表快照，12 月 15 日 12:07:22 北京时间

- 已完成 30/120 组，31 组执行中或等待原卡，0 组处于中断状态，59 组待领取。共 192/660 个完整方法点，包含结算组的 162 个，另有 24 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3029 次，竞争告警 2258 次，自动恢复 1926 次。A10 绑定 27 组，结算 24 组，累计派发 72 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `5a943fd752315f306637f2073b39d77757204c818e235b1d5ef7661a27cda752`，summary.csv `37aa01461d53af3fe387480a1f56763be366928865a652be37c98ada2e10a1df`，completed-methods.csv `56590c40f48f78a351addfa3a6d29c5273a6ed509c0ac5408fdd6661de1d4ee7`。

### Stage 2 主表快照，12 月 15 日 12:08:23 北京时间

- 已完成 30/120 组，30 组执行中或等待原卡，1 组处于中断状态，59 组待领取。共 193/660 个完整方法点，包含结算组的 162 个，另有 24 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3035 次，竞争告警 2261 次，自动恢复 1928 次。A10 绑定 27 组，结算 24 组，累计派发 72 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `815004a83aa8e52550cdfa324cd850c5a94b41d52da6195dcb50252c14235927`，summary.csv `37aa01461d53af3fe387480a1f56763be366928865a652be37c98ada2e10a1df`，completed-methods.csv `42a6c6e5d7f01006f62d4eed403795df2e2389af8f168f7c58c0c2427d114365`。

### Stage 2 主表快照，12 月 15 日 12:10:24 北京时间

- 已完成 30/120 组，30 组执行中或等待原卡，2 组处于中断状态，58 组待领取。共 194/660 个完整方法点，包含结算组的 162 个，另有 24 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3052 次，竞争告警 2267 次，自动恢复 1933 次。A10 绑定 28 组，结算 24 组，累计派发 73 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `c8beb6e107440ef93d26181549a8ac8c661f6812ef29f50e8ca47cf092cdb49c`，summary.csv `37aa01461d53af3fe387480a1f56763be366928865a652be37c98ada2e10a1df`，completed-methods.csv `45cdf09d8e99e12a6c2896ad9894f8617c9e4f7adc03401e63c74811060b6316`。

## Stage 2 运维第 34 轮（34/10，本窗口不限轮）

1. 目的。用户 12 月 15 日 12:09 北京时间追加授权 A10 4–7 号卡，优先派发未启动主表组，继续原同卡配对和 Ouro-1.4B 补测。
2. 步骤。12:10 经 X5 长连接核对 A10 八张 A100-SXM4-80GB 的完整 UUID。4–7 号卡均为 0 MiB、0%、无 compute app、pmon 明确空闲，挂载 s1-ib:/data_raid5/NFS/home。给原四卡旁增加独立轮询与保护进程，共用正式 NFS 的 UUID 锁、组锁、原始结果和冻结门禁，先启动保护再派工。
3. 范围。仅本实验目录的 watch_claims.py、dispatch.py、paper_monitor.py、paper_release.py、paper_rearm.py、reap_detokenizer.py、paper_ouro14.py、paper_follow.py、相关单测与记录。safety、paper_progress 和 report 通过共用白名单生效。保留运行时 f4df24412，既有绑定、Stage 1 与 A12/A13、A10 原 0–3 号的工作进程不变。
4. 成功标准。按物理序号和 UUID 核准新增卡，四项全空才领卡，活跃组不重复，不跨 UUID 恢复，补测沿用原 AR。四卡可用时各有独立 claim、验证日志和实测输出，汇总可继续发布。
5. 风险。旧进程缓存四卡白名单、两套控制器竞争、pmon 过期、训练回流和汇总并发。隔离派工证据与保护范围，复核原任务 PID 及身份后只更新 CPU 侧统计进程，任何外来进程均不发信号。
6. 验证。运行 ruff、compileall、unittest 的调度与保护套件，检查四项否决、未知 UUID、分区、过期监控、同卡续跑和报告。git diff f4df24412 -- python/sglang 必须为空。只向 loopspec-test 推送，运维目录 pull --ff-only，复核 X5 三机现场、冻结路径、nvidia-smi 和 pmon、首份 AR 和保护日志，再核查 NFS 及 Git 汇总。

- 12:14 本地 `uvx --offline ruff format`、`ruff check --isolated --select F,E9`、`python3 -m compileall -q` 与 `python3 -m unittest test_paper_a10 test_dispatch test_paper_ouro14 test_paper_release test_paper_rearm test_paper_follow test_paper_progress test_watch_claims test_reap_detokenizer` 均退出 0，51 项通过。新测覆盖八 UUID 序号、两分区隔离、四种占用、缺 pmon 行、过期与缺失守护进程、两个派工记录的合并。运行时 diff 与 git diff --check 退出 0。

### Stage 2 主表快照，12 月 15 日 12:15:10 北京时间

- 已完成 31/120 组，31 组执行中或等待原卡，0 组处于中断状态，58 组待领取。共 198/660 个完整方法点，包含结算组的 167 个，另有 24 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3105 次，竞争告警 2277 次，自动恢复 1944 次。A10 绑定 28 组，结算 25 组，累计派发 78 次，竞争告警 0 次，自动恢复 0 次。
- 新结算组按同卡整批吞吐比较。Ouro-1.4B-Thinking MT-Bench B=1 sampling（a10 · 70c9272b）最快 FG Fixed 193.36 tok/s，2.22×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `bffc0c04066ec0902e508050aef41d4a6ff9a96e62b9f7926442a1e352a1a5ce`，summary.csv `996d7bbec8c645d81aad7a0806874d4be2be21bb23b7210017fceb59e51a973e`，completed-methods.csv `082d4d30230ed92df8cd71347042c805848e6336eb00fd283802d5a28d819eb6`。

### Stage 2 主表快照，12 月 15 日 12:17:11 北京时间

- 已完成 31/120 组，35 组执行中或等待原卡，0 组处于中断状态，54 组待领取。共 199/660 个完整方法点，包含结算组的 167 个，另有 24 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3114 次，竞争告警 2281 次，自动恢复 1949 次。A10 绑定 32 组，结算 25 组，累计派发 78 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `c0b138f11c43cf88811621f0f260bef0e39fe40e45dd9c1152298272a7aeebb0`，summary.csv `996d7bbec8c645d81aad7a0806874d4be2be21bb23b7210017fceb59e51a973e`，completed-methods.csv `2b7acf64213ac49daf22def61c9669f45fe5ad80efc3e40f4d1d151168c8931a`。

### 第 34 轮上线与新增四卡实际领组，12 月 15 日 12:17 北京时间

- `23ef5004e` 提交、push 和运维目录 `git pull --ff-only origin loopspec-test` 退出 0。四项判空及服务路径复核退出 0，`sglang.__file__` 对应 /homes/ruoxi07/repo/sglang-fg-01a26ffa-paper/python/sglang/__init__.py，运行时仍为 `f4df24412d13df3fed18efb5ce4325cfb342a71f`。经 uid、会话、命令行、空 CUDA 可见集、日志、cwd、睡眠状态、无子进程和无 GPU 进程核查，用 pidfd 仅更换 A12 上的 CPU 汇总进程 2226609 → 2637131。A10 原控制器 2245274 和 A12/A13 派工均保留。
- A10 额外控制器 2832739，主表 pmon 2831349、guard 2831371、interrupt 2831399、release 2831435、reap 2831455，补测保护 2831506、2831555、2831587。主表与补测分区使用 `LOOPSPEC_A10_EXTRA=1`，补测另加 `LOOPSPEC_ADDENDUM=1`。两套派工各自读取 8 张卡，共用 UUID 和组锁。先前主表进程集中重排已确认让卡的组，新增独立保护进程检查启动期中断。
- NFS `extra-a10/polls/499252/179730812-a10-paired.json` 记录 12:15:20 的 8 卡快照，4–7 均为 0 MiB、0%、无 compute app，pmon 各有明确空行。12:15:21 领取以下 4 个新组。12:17:03 逐组核对绑定、冻结环境、首批 full/ar/0-0-0.json 的 http-stream、方法、UUID、输出及停止行数和时间。首批数据不代表整组结算。

|A10 卡|UUID 前缀|模型|数据集|B|模式|采样到认领秒|首批输出 token|首批 decode token|
|---:|---|---|---|---:|---|---:|---:|---:|
|4|575dd5f1|Huginn-3.5B|HumanEval|8|Sampling|1.153|452|444|
|5|82009e07|Raven-Llama-3.2|HumanEval|16|Sampling|1.150|2048|2032|
|6|cb6f61c7|Huginn-3.5B|MT-Bench|1|Greedy|1.187|128|127|
|7|e6c98e24|Raven-Llama-3.2|HumanEval|8|Sampling|1.189|1024|1016|

- 12:17:11 汇总已纳入四卡绑定（`a6c0ce5fa`）。31/120 组已完成，35 组执行中或等待原卡，54 组待领，199/660 个完整方法点。继续按原卡和原组恢复、结算。

- 12 月 15 日 12:17 A10 GPU-28724466 新增 Ouro-1.4B-Thinking MT-Bench B=1 Greedy，原 AR 88.53 tok/s，Pure DFlash2 148.00 tok/s（1.67×，接受长度 2.46），LCSH 196.34 tok/s（2.22×，接受长度 2.77）。 补测按主机、UUID、输入哈希、样本数、提示长度、引擎提交复核原 AR 及每项加速比、接受长度和已发布的旧行。累计 26/60 个补测点，含独立尾批共 42 行，NFS 补测 summary.csv SHA256 `61c71fb237f0ef708bbec4d8fcf64b5756928508f0e79fba42b61a942f16bd3b`，base-eligibility.csv SHA256 `361fd8b2c4ce7ea838adeb97f9b826e2544c3c2ac33f9c2ffed25463611cf0fa`。

### Stage 2 主表快照，12 月 15 日 12:18:11 北京时间

- 已完成 31/120 组，35 组执行中或等待原卡，0 组处于中断状态，54 组待领取。共 200/660 个完整方法点，包含结算组的 167 个，另有 27 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3125 次，竞争告警 2284 次，自动恢复 1951 次。A10 绑定 32 组，结算 25 组，累计派发 79 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `c0b138f11c43cf88811621f0f260bef0e39fe40e45dd9c1152298272a7aeebb0`，summary.csv `996d7bbec8c645d81aad7a0806874d4be2be21bb23b7210017fceb59e51a973e`，completed-methods.csv `47068bd202b5bb952d19820967aca2d5a67cb12f552cb860d6e40a03669618c2`。

### Stage 2 主表快照，12 月 15 日 12:19:12 北京时间

- 已完成 31/120 组，35 组执行中或等待原卡，0 组处于中断状态，54 组待领取。共 201/660 个完整方法点，包含结算组的 167 个，另有 26 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3134 次，竞争告警 2285 次，自动恢复 1953 次。A10 绑定 32 组，结算 25 组，累计派发 79 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `c0b138f11c43cf88811621f0f260bef0e39fe40e45dd9c1152298272a7aeebb0`，summary.csv `996d7bbec8c645d81aad7a0806874d4be2be21bb23b7210017fceb59e51a973e`，completed-methods.csv `dc623053f6a1e7fca5f65ea8b7248916bbc846b4e027123a95c988878b523c84`。

### Stage 2 主表快照，12 月 15 日 12:20:12 北京时间

- 已完成 31/120 组，35 组执行中或等待原卡，0 组处于中断状态，54 组待领取。共 202/660 个完整方法点，包含结算组的 167 个，另有 28 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3144 次，竞争告警 2289 次，自动恢复 1956 次。A10 绑定 32 组，结算 25 组，累计派发 79 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `c0b138f11c43cf88811621f0f260bef0e39fe40e45dd9c1152298272a7aeebb0`，summary.csv `996d7bbec8c645d81aad7a0806874d4be2be21bb23b7210017fceb59e51a973e`，completed-methods.csv `12d291db2c47bddcf3b1011a93d33ef4c14c9fd9b15fb5359f4a7b5211de7c20`。

### Stage 2 主表快照，12 月 15 日 12:21:13 北京时间

- 已完成 31/120 组，35 组执行中或等待原卡，0 组处于中断状态，54 组待领取。共 203/660 个完整方法点，包含结算组的 167 个，另有 28 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3155 次，竞争告警 2290 次，自动恢复 1958 次。A10 绑定 32 组，结算 25 组，累计派发 79 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `c0b138f11c43cf88811621f0f260bef0e39fe40e45dd9c1152298272a7aeebb0`，summary.csv `996d7bbec8c645d81aad7a0806874d4be2be21bb23b7210017fceb59e51a973e`，completed-methods.csv `265bcc8cc84035e070bde76c38f56b2d37d758e92ed22f8dde68769411b82b9c`。

### Stage 2 主表快照，12 月 15 日 12:22:13 北京时间

- 已完成 32/120 组，36 组执行中或等待原卡，1 组处于中断状态，51 组待领取。共 205/660 个完整方法点，包含结算组的 172 个，另有 27 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3163 次，竞争告警 2293 次，自动恢复 1961 次。A10 绑定 35 组，结算 26 组，累计派发 82 次，竞争告警 0 次，自动恢复 0 次。
- 新结算组按同卡整批吞吐比较。Raven-Llama-3.2 MT-Bench B=1 greedy（a10 · 7d4b6573）最快 LCS 161.41 tok/s，4.39×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `7dad74ba9acc6dbfc532558c24b780e3b2df11128c7f7fbc63d68416a2c2c0c1`，summary.csv `eb32e82baf7151840b4ed5f33d4c509d9b42265f9eed6d4b70ce514b912925e4`，completed-methods.csv `fea67b0c9281d05d9f06a528972c62434c34d47577f6875103c2041a1c9c7f19`。

### Stage 2 主表快照，12 月 15 日 12:23:13 北京时间

- 已完成 33/120 组，33 组执行中或等待原卡，3 组处于中断状态，51 组待领取。共 206/660 个完整方法点，包含结算组的 177 个，另有 27 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3170 次，竞争告警 2296 次，自动恢复 1962 次。A10 绑定 35 组，结算 27 组，累计派发 83 次，竞争告警 0 次，自动恢复 0 次。
- 新结算组按同卡整批吞吐比较。Ouro-1.4B-Thinking HumanEval B=2 greedy（a10 · 28724466）最快 LCS 429.85 tok/s，2.41×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `839ad2d6dc20796c01d894f61bf28ea6de3a2a2857e981a4460cd0c497c89f68`，summary.csv `08df905cc92e8aa03111d380f52f7591cf06c8d9a2049c24802b4168bee84dbf`，completed-methods.csv `e58b5669f042af7fa5485d8b0291251df92a02de10690feaf207d18209974319`。

### A10 第 5 卡 Raven B=16 Sampling 显存异常，12 月 15 日 12:22 北京时间

- `main__Raven-Llama-3.2__HumanEval__16__sampling` 仍绑定 `GPU-82009e07-07c1-3a6c-5613-df2e45f63980`。full 的 AR 与 LoopSpec 各 10 批均已保存，LCS 暂无完整批次。NFS 的 `full/lcs/1797308387306692192.log` 退出 1，`server-1797308399317709190.log` 记录静态份额 0.88、KV 约 66.66 GiB、图私有池 5.90 GiB、仅剩 60.19 MiB。捕获时 lcs_utils.py 的 torch.sort 再申请 110 MiB 失败。无让卡通知。保留 failed.json 及日志，未重置或跳过该方法，未调整运行参数。同一张卡已自动接下 Raven MATH-500 B=16 Sampling。

- 12 月 15 日 12:23 A10 GPU-70c9272b 新增 Ouro-1.4B-Thinking MT-Bench B=1 Sampling 补测。同卡 AR 86.90 tok/s，Pure DFlash2 132.76 tok/s（1.53×，接受长度 2.27），LCSH 168.17 tok/s（1.94×，接受长度 2.89）。 补测按主机、UUID、输入哈希、样本数、提示长度、引擎提交复核原 AR 及每项加速比、接受长度和已发布的旧行。累计 28/60 个补测点，含独立尾批共 44 行，NFS 补测 summary.csv SHA256 `f1aaaf38a57c7ca3a9fc59ed9603a659f8280d496e1cee8c1ea011ae2cbb1c24`，base-eligibility.csv SHA256 `b9563a826738736cbb5a7abb46b08a791f04f40710e0e156216abae2fdcb4595`。

### Stage 2 主表快照，12 月 15 日 12:24:14 北京时间

- 已完成 33/120 组，35 组执行中或等待原卡，1 组处于中断状态，51 组待领取。共 207/660 个完整方法点，包含结算组的 177 个，另有 28 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3177 次，竞争告警 2297 次，自动恢复 1965 次。A10 绑定 35 组，结算 27 组，累计派发 83 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `e516037f7efc35db07ae5c95aa614f2e58583030d4e03f64619a4808702fafcd`，summary.csv `08df905cc92e8aa03111d380f52f7591cf06c8d9a2049c24802b4168bee84dbf`，completed-methods.csv `ec459d6d29f0f35dd92fac1634736278570bb37015a0011f577af3d9b184e5e9`。

### Stage 2 主表快照，12 月 15 日 12:25:15 北京时间

- 已完成 33/120 组，33 组执行中或等待原卡，3 组处于中断状态，51 组待领取。共 208/660 个完整方法点，包含结算组的 177 个，另有 28 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3182 次，竞争告警 2301 次，自动恢复 1967 次。A10 绑定 35 组，结算 27 组，累计派发 83 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `d80c6d07253989be09bdb256723d0896e9157b0a778131e0d9cf4df62fff18da`，summary.csv `08df905cc92e8aa03111d380f52f7591cf06c8d9a2049c24802b4168bee84dbf`，completed-methods.csv `bff104b2970e4e4801bc65f9468cf722445cc3adc9509b588d595d2bb7088c56`。

### Stage 2 主表快照，12 月 15 日 12:26:15 北京时间

- 已完成 33/120 组，34 组执行中或等待原卡，2 组处于中断状态，51 组待领取。共 208/660 个完整方法点，包含结算组的 177 个，另有 30 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3188 次，竞争告警 2303 次，自动恢复 1970 次。A10 绑定 35 组，结算 27 组，累计派发 84 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `832da11c03140ba609adb244c6572c745c13f70875fd52408a9c3e58ab092068`，summary.csv `08df905cc92e8aa03111d380f52f7591cf06c8d9a2049c24802b4168bee84dbf`，completed-methods.csv `41996d5d1851439fbc7718261973d570d599a68ace4eb32dfb4cb6275925dc46`。

### Stage 2 主表快照，12 月 15 日 12:28:16 北京时间

- 已完成 34/120 组，36 组执行中或等待原卡，1 组处于中断状态，49 组待领取。共 210/660 个完整方法点，包含结算组的 182 个，另有 30 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3194 次，竞争告警 2307 次，自动恢复 1975 次。A10 绑定 37 组，结算 28 组，累计派发 86 次，竞争告警 0 次，自动恢复 0 次。
- 新结算组按同卡整批吞吐比较。Huginn-3.5B MATH-500 B=8 greedy（a10 · 148b5edb）最快 LCS 213.51 tok/s，2.23×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `0caa48839809aa908b41a06465b018f0742cac7210a4046e857f0b98d8e00e5a`，summary.csv `0bbe65b912e6f0b59396d7a2bd2b3dc14b1cd3e5098c0bf92a6fe6076e688a2e`，completed-methods.csv `7702add47436288fb06c19c86482e13faef24acff6c710c8357ff0c625f99c9b`。

- 12 月 15 日 12:28 A10 GPU-28724466 新增 Ouro-1.4B-Thinking HumanEval B=2 Greedy 补测。同卡 AR 178.10 tok/s，Pure DFlash2 296.72 tok/s（1.67×，接受长度 2.71），LCSH 459.97 tok/s（2.58×，接受长度 3.62）。 补测按主机、UUID、输入哈希、样本数、提示长度、引擎提交复核原 AR 及每项加速比、接受长度和已发布的旧行。累计 30/60 个补测点，含独立尾批共 46 行，NFS 补测 summary.csv SHA256 `88673758a09f30aad6665aa45dae3443c111a7382086123a2a90993f8df1813d`，base-eligibility.csv SHA256 `b5754ab76c218f08f0aa84e9a3b6457c05435a2293cf8a4d043d7374e0b05e9e`。

### Stage 2 主表快照，12 月 15 日 12:29:17 北京时间

- 已完成 34/120 组，36 组执行中或等待原卡，1 组处于中断状态，49 组待领取。共 211/660 个完整方法点，包含结算组的 182 个，另有 30 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3200 次，竞争告警 2309 次，自动恢复 1977 次。A10 绑定 37 组，结算 28 组，累计派发 86 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `0caa48839809aa908b41a06465b018f0742cac7210a4046e857f0b98d8e00e5a`，summary.csv `0bbe65b912e6f0b59396d7a2bd2b3dc14b1cd3e5098c0bf92a6fe6076e688a2e`，completed-methods.csv `c291633296c139eb9db2a2c84eaa7d0a9ff3e3778e64c2973a01b3bcec8f319c`。

### Stage 2 主表快照，12 月 15 日 12:30:17 北京时间

- 已完成 34/120 组，34 组执行中或等待原卡，3 组处于中断状态，49 组待领取。共 211/660 个完整方法点，包含结算组的 182 个，另有 31 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3210 次，竞争告警 2313 次，自动恢复 1979 次。A10 绑定 37 组，结算 28 组，累计派发 86 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `3629190d22ea65cf56260eaf67f87ffb661b5bae9d04bbfe119ffb024b712612`，summary.csv `0bbe65b912e6f0b59396d7a2bd2b3dc14b1cd3e5098c0bf92a6fe6076e688a2e`，completed-methods.csv `51b1fa3312199c23c82114d70448c49aeff3f56c3d3f1011d6a9b282e545f661`。

### Stage 2 主表快照，12 月 15 日 12:31:18 北京时间

- 已完成 34/120 组，36 组执行中或等待原卡，1 组处于中断状态，49 组待领取。共 212/660 个完整方法点，包含结算组的 182 个，另有 31 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3217 次，竞争告警 2316 次，自动恢复 1984 次。A10 绑定 37 组，结算 28 组，累计派发 86 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `0caa48839809aa908b41a06465b018f0742cac7210a4046e857f0b98d8e00e5a`，summary.csv `0bbe65b912e6f0b59396d7a2bd2b3dc14b1cd3e5098c0bf92a6fe6076e688a2e`，completed-methods.csv `3a9226a346a7bb8c6a5cd17c5ad07d660a056c63268887d8aae21744b84b5971`。

### Stage 2 主表快照，12 月 15 日 12:32:18 北京时间

- 已完成 34/120 组，35 组执行中或等待原卡，3 组处于中断状态，48 组待领取。共 212/660 个完整方法点，包含结算组的 182 个，另有 33 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3231 次，竞争告警 2318 次，自动恢复 1985 次。A10 绑定 38 组，结算 28 组，累计派发 87 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `e65d9ba0acb561c37f722a190009347b10fb18a390c284d46021826e1df3f963`，summary.csv `0bbe65b912e6f0b59396d7a2bd2b3dc14b1cd3e5098c0bf92a6fe6076e688a2e`，completed-methods.csv `69f5265a859ae5794fbfdb73d39a37b62ba0452127cdab4fce0587aaf43c19d4`。

- 12:31:32 `main__Raven-Llama-3.2__MATH-500__16__sampling` 复现同样问题。A10 GPU-82009e07 同卡的 AR 和 LoopSpec 各 31 个完整批次已写入，0.88 的 LCS 在 `full/lcs/server-1797308978434707258.log` 记录同一 torch.sort 显存错误，申请 110 MiB、剩余 60.19 MiB，无完整 LCS 批次。保留 `full/lcs/1797308967293675748.log` 及其 exit=1 证据，不自动重试这两项 OOM。5 号卡已开始另一个未启动组 Raven HumanEval B=4 Sampling。

### Stage 2 主表快照，12 月 15 日 12:33:19 北京时间

- 已完成 34/120 组，34 组执行中或等待原卡，4 组处于中断状态，48 组待领取。共 215/660 个完整方法点，包含结算组的 182 个，另有 32 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3239 次，竞争告警 2322 次，自动恢复 1988 次。A10 绑定 38 组，结算 28 组，累计派发 87 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `a0fbbc0d2a635749fa363ea4361f807259c8b2ab885de55a17b25d35ae577c86`，summary.csv `0bbe65b912e6f0b59396d7a2bd2b3dc14b1cd3e5098c0bf92a6fe6076e688a2e`，completed-methods.csv `9ada5fe9f436b735cce10f02f922bfb03849bc3b43a8c387bfbdb0d5260f917f`。

### Stage 2 主表快照，12 月 15 日 12:34:19 北京时间

- 已完成 34/120 组，35 组执行中或等待原卡，3 组处于中断状态，48 组待领取。共 217/660 个完整方法点，包含结算组的 182 个，另有 31 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3244 次，竞争告警 2326 次，自动恢复 1993 次。A10 绑定 38 组，结算 28 组，累计派发 87 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `27ccdb43d84c41ae69d7f890d90e7f886d751296cad95f33cd1a02f0aa4bf25a`，summary.csv `0bbe65b912e6f0b59396d7a2bd2b3dc14b1cd3e5098c0bf92a6fe6076e688a2e`，completed-methods.csv `a65e4d25f40c18bc665210c76e06cae370419f38ef46d5ed50aa0a40afc7b22e`。

### Stage 2 主表快照，12 月 15 日 12:36:20 北京时间

- 已完成 34/120 组，36 组执行中或等待原卡，2 组处于中断状态，48 组待领取。共 220/660 个完整方法点，包含结算组的 182 个，另有 30 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3267 次，竞争告警 2329 次，自动恢复 1997 次。A10 绑定 38 组，结算 28 组，累计派发 87 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `68fcbf590e569c9edf8ba62f5918ff8db987acc56eeba187dddcf80ddf6b593c`，summary.csv `0bbe65b912e6f0b59396d7a2bd2b3dc14b1cd3e5098c0bf92a6fe6076e688a2e`，completed-methods.csv `5546a05e4bb78fb820478781e7469afb1a04f553dd8a5fca93aa8577431628c5`。

### Stage 2 主表快照，12 月 15 日 12:37:21 北京时间

- 已完成 35/120 组，33 组执行中或等待原卡，4 组处于中断状态，48 组待领取。共 222/660 个完整方法点，包含结算组的 187 个，另有 30 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3275 次，竞争告警 2334 次，自动恢复 2000 次。A10 绑定 38 组，结算 29 组，累计派发 88 次，竞争告警 0 次，自动恢复 0 次。
- 新结算组按同卡整批吞吐比较。Ouro-1.4B-Thinking HumanEval B=2 sampling（a10 · 70c9272b）最快 FG Fixed 392.47 tok/s，2.28×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `c4f61e88b085943b381cc144fc8e8b3f218f66fcc845620f09ec7c384caff011`，summary.csv `a166777ad2c104bf54f7f8bd312f65153a8f74c467a52868fa11f15868363add`，completed-methods.csv `062cf425d95b7ab221247b837467f3eaff153c68112a1ee36dd06702847ae98f`。

### Stage 2 主表快照，12 月 15 日 12:38:42 北京时间

- 已完成 35/120 组，35 组执行中或等待原卡，2 组处于中断状态，48 组待领取。共 223/660 个完整方法点，包含结算组的 187 个，另有 29 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3284 次，竞争告警 2338 次，自动恢复 2006 次。A10 绑定 38 组，结算 29 组，累计派发 88 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `5ad6d93be7486a605de469eadeccfd34772ff6d780c7cc2f7b9c41a26724d5d6`，summary.csv `a166777ad2c104bf54f7f8bd312f65153a8f74c467a52868fa11f15868363add`，completed-methods.csv `d2d023828964f877659825104ac00b944553eb470c62e3e1b1277039c8849673`。

### Stage 2 主表快照，12 月 15 日 12:39:43 北京时间

- 已完成 35/120 组，35 组执行中或等待原卡，2 组处于中断状态，48 组待领取。共 226/660 个完整方法点，包含结算组的 187 个，另有 30 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3294 次，竞争告警 2341 次，自动恢复 2009 次。A10 绑定 38 组，结算 29 组，累计派发 89 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `5ad6d93be7486a605de469eadeccfd34772ff6d780c7cc2f7b9c41a26724d5d6`，summary.csv `a166777ad2c104bf54f7f8bd312f65153a8f74c467a52868fa11f15868363add`，completed-methods.csv `4d335fdbb1f07161e3653e7cd88c5a0f5af18e7e5fc403f2c77274b3824d767e`。

### Stage 2 主表快照，12 月 15 日 12:40:43 北京时间

- 已完成 35/120 组，35 组执行中或等待原卡，2 组处于中断状态，48 组待领取。共 228/660 个完整方法点，包含结算组的 187 个，另有 29 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3300 次，竞争告警 2344 次，自动恢复 2012 次。A10 绑定 38 组，结算 29 组，累计派发 89 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `5ad6d93be7486a605de469eadeccfd34772ff6d780c7cc2f7b9c41a26724d5d6`，summary.csv `a166777ad2c104bf54f7f8bd312f65153a8f74c467a52868fa11f15868363add`，completed-methods.csv `5b8f47f10de965c14fdd1e63fe579f87293e01ab501c4f398f131ff92022542c`。

### Stage 2 主表快照，12 月 15 日 12:41:44 北京时间

- 已完成 36/120 组，35 组执行中或等待原卡，2 组处于中断状态，47 组待领取。共 231/660 个完整方法点，包含结算组的 192 个，另有 27 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3306 次，竞争告警 2344 次，自动恢复 2012 次。A10 绑定 39 组，结算 30 组，累计派发 90 次，竞争告警 0 次，自动恢复 0 次。
- 新结算组按同卡整批吞吐比较。Raven-Llama-3.2 HumanEval B=8 sampling（a10 · e6c98e24）最快 LCS 521.13 tok/s，1.96×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `6e4e78d647416127b75c8238245c1788489425f41a817f4f0cd58da5a5fbbe0f`，summary.csv `c3ff11c8f448bc3f2bad38b8de01266c7cda59a747ef1abdb69025a063a89383`，completed-methods.csv `1008c9562bcb5a3a10d4c5090b0a20db62d7fc072ab9a0bfbf2e4fbb1d11cc1f`。

- 12 月 15 日 12:42 A10 新增的 7 号卡已结算 Raven HumanEval B=8 Sampling 整组及尾批，自动接下 Huginn MATH-500 B=16 Sampling。另在 GPU-70c9272b 新增 Ouro-1.4B-Thinking HumanEval B=2 Sampling 补测。同卡 AR 172.26 tok/s，Pure DFlash2 263.71 tok/s（1.53×，接受长度 2.48），LCSH 322.86 tok/s（1.87×，接受长度 3.50）。 补测按主机、UUID、输入哈希、样本数、提示长度、引擎提交复核原 AR 及每项加速比、接受长度和已发布的旧行。累计 32/60 个补测点，含独立尾批共 48 行，NFS 补测 summary.csv SHA256 `ac671aca61b779106cf6bdcbbf17c0ecd10ebd546f79bb2a247e77881a9d9c28`，base-eligibility.csv SHA256 `1a3f2baed4ec2147a16e0fa65386d2e91e5bd17b8632a0635365bafae2897cc1`。

### Stage 2 主表快照，12 月 15 日 12:42:45 北京时间

- 已完成 36/120 组，36 组执行中或等待原卡，2 组处于中断状态，46 组待领取。共 233/660 个完整方法点，包含结算组的 192 个，另有 27 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3313 次，竞争告警 2346 次，自动恢复 2015 次。A10 绑定 40 组，结算 30 组，累计派发 91 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `044715f74106cb885cfb5cd0082dfbc33bd389c45ebd5504c5e9c5b4dec661a4`，summary.csv `c3ff11c8f448bc3f2bad38b8de01266c7cda59a747ef1abdb69025a063a89383`，completed-methods.csv `3732d99a705b7def6de572c2994c267f7ce854274584ce84caa9a911841b0c1d`。

### Stage 2 主表快照，12 月 15 日 12:43:45 北京时间

- 已完成 36/120 组，36 组执行中或等待原卡，2 组处于中断状态，46 组待领取。共 234/660 个完整方法点，包含结算组的 192 个，另有 26 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3320 次，竞争告警 2346 次，自动恢复 2015 次。A10 绑定 40 组，结算 30 组，累计派发 91 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `044715f74106cb885cfb5cd0082dfbc33bd389c45ebd5504c5e9c5b4dec661a4`，summary.csv `c3ff11c8f448bc3f2bad38b8de01266c7cda59a747ef1abdb69025a063a89383`，completed-methods.csv `777514bf111faedf782ef06f2076c6dfa8aa5d27a0d7f97a4c63aa6a38697244`。

### Stage 2 主表快照，12 月 15 日 12:44:46 北京时间

- 已完成 37/120 组，33 组执行中或等待原卡，5 组处于中断状态，45 组待领取。共 235/660 个完整方法点，包含结算组的 197 个，另有 26 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3333 次，竞争告警 2352 次，自动恢复 2018 次。A10 绑定 41 组，结算 31 组，累计派发 92 次，竞争告警 0 次，自动恢复 0 次。
- 新结算组按同卡整批吞吐比较。Raven-Llama-3.2 HumanEval B=2 greedy（a10 · 7d4b6573）最快 LCS 317.48 tok/s，4.30×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `9b4234ad7ee93d62901e6bb80b56ff8928baeb08e229310a8cd43b33b9e08d1a`，summary.csv `2a4737a80e7ea0dba468131f45df1f759205d6289bd81a4be4be9b1d6929d129`，completed-methods.csv `3511922f2848fe3ab818d1e98e8f7771244846b10c94f3632c253467d4d1d793`。

### Stage 2 主表快照，12 月 15 日 12:45:46 北京时间

- 已完成 37/120 组，36 组执行中或等待原卡，2 组处于中断状态，45 组待领取。共 237/660 个完整方法点，包含结算组的 197 个，另有 25 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3347 次，竞争告警 2356 次，自动恢复 2024 次。A10 绑定 41 组，结算 31 组，累计派发 92 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `b48e15e85c74e61a05de334237aa20aec4e85b4ac9abd481a0b2b8595e2440b5`，summary.csv `2a4737a80e7ea0dba468131f45df1f759205d6289bd81a4be4be9b1d6929d129`，completed-methods.csv `a54419f6a0e763fe0ace5322d0f2af7a3975c089619cc7736071ded4d27f74e6`。

### Stage 2 主表快照，12 月 15 日 12:46:47 北京时间

- 已完成 38/120 组，35 组执行中或等待原卡，2 组处于中断状态，45 组待领取。共 238/660 个完整方法点，包含结算组的 202 个，另有 25 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3356 次，竞争告警 2358 次，自动恢复 2027 次。A10 绑定 41 组，结算 32 组，累计派发 93 次，竞争告警 0 次，自动恢复 0 次。
- 新结算组按同卡整批吞吐比较。Ouro-1.4B-Thinking MATH-500 B=4 greedy（a10 · 28724466）最快 FG Fixed 935.08 tok/s，2.70×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `c971129212235ab4bd4a64835e7a3ff354692d38439102216ae8bd00a785f2ef`，summary.csv `4c3ba7034cb631584dd96b360c541a1b3b9dec1efae1574b7de1a83e9053e428`，completed-methods.csv `a9d5b9497191cb3a51f1775cc1de6e5320bbcaf968605cd3d2975af0b67ad604`。

### Stage 2 主表快照，12 月 15 日 12:47:47 北京时间

- 已完成 38/120 组，35 组执行中或等待原卡，2 组处于中断状态，45 组待领取。共 240/660 个完整方法点，包含结算组的 202 个，另有 26 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3364 次，竞争告警 2360 次，自动恢复 2029 次。A10 绑定 41 组，结算 32 组，累计派发 93 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `c971129212235ab4bd4a64835e7a3ff354692d38439102216ae8bd00a785f2ef`，summary.csv `4c3ba7034cb631584dd96b360c541a1b3b9dec1efae1574b7de1a83e9053e428`，completed-methods.csv `42a33a1e5389e0c820e97953d93ae19e7496aa1ccacabb171350dd2cd4d0c1db`。

### Stage 2 主表快照，12 月 15 日 12:48:48 北京时间

- 已完成 38/120 组，34 组执行中或等待原卡，3 组处于中断状态，45 组待领取。共 240/660 个完整方法点，包含结算组的 202 个，另有 27 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3374 次，竞争告警 2362 次，自动恢复 2030 次。A10 绑定 41 组，结算 32 组，累计派发 93 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `38f0573f5c94c5807ab8cb77cdbaf5632d9679be3d74ff684bd388e02d443ec0`，summary.csv `4c3ba7034cb631584dd96b360c541a1b3b9dec1efae1574b7de1a83e9053e428`，completed-methods.csv `425df055e99ca4efbbdb2256be495b749413a8c8a91ac894b160ac6cf4428682`。

### Stage 2 主表快照，12 月 15 日 12:49:48 北京时间

- 已完成 39/120 组，33 组执行中或等待原卡，4 组处于中断状态，44 组待领取。共 241/660 个完整方法点，包含结算组的 207 个，另有 26 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3378 次，竞争告警 2365 次，自动恢复 2032 次。A10 绑定 42 组，结算 33 组，累计派发 94 次，竞争告警 0 次，自动恢复 0 次。
- 新结算组按同卡整批吞吐比较。Huginn-3.5B HumanEval B=8 sampling（a10 · 575dd5f1）最快 LCS 157.61 tok/s，2.20×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `7900b2dbec01de1262dc83d036a50e5f26c8ce6b014d8ea241192d5870c294b5`，summary.csv `4b9feda93e4c2310c26aaa31dd12b05a54287973182bebc0a3214376e1fe9e41`，completed-methods.csv `0f5e8646409d5a1da14cada9ff0aba638a796a54c6a781aee8005b1f4f1a5a8b`。

### Stage 2 主表快照，12 月 15 日 12:50:49 北京时间

- 已完成 40/120 组，35 组执行中或等待原卡，2 组处于中断状态，43 组待领取。共 243/660 个完整方法点，包含结算组的 212 个，另有 26 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3387 次，竞争告警 2369 次，自动恢复 2037 次。A10 绑定 43 组，结算 34 组，累计派发 96 次，竞争告警 0 次，自动恢复 0 次。
- 新结算组按同卡整批吞吐比较。Raven-Llama-3.2 HumanEval B=4 sampling（a10 · 82009e07）最快 LCS 336.19 tok/s，2.38×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `ee80902a6247e61a64ca36e3d95d45f8a1b4cd06ce32edccd1c05ff4a413611e`，summary.csv `80da60ebc0d2179470b8110eb76ee1c171bc87f05ccb9eb3476f6815871c6fa1`，completed-methods.csv `baff6f347577c6eeefba0e937e8582d410719d209e1a0c07c62384ab4f8f0cee`。

### A13 新领组完成正式整批 AR，12 月 15 日 12:47 北京时间

- `main__Raven-Llama-3.2__HumanEval__16__greedy` 由快速通道在 6 号卡 `GPU-16632623-0b5c-85fd-e6c4-8b7be50f1906` 自动恢复。成功一轮的证据为 NFS `quick/499252/898654969.json`。A12/A13 各 8 卡，A13 本卡 11 MiB、0%、无 compute app 且 pmon 明确空闲。采样后 2.940 秒锁定，子进程 3606824，bench 3606949，服务端 3607088。
- `full/ar/1797309942539782218.exit.json` 退出 0，无让卡通知。`full/cases.json` SHA256 为 `23ac8f4a46c5ce49d95f5b7a486118a9c6d84ee73e3a4a722cb8e36ef79ee36a`，与 job 及方法进度 CSV 一致。12:46:55 至 12:47:34 共写 10 批，逐个核对 http-stream、UUID、停止行数、token 和计时。累计 160 条、20,467 个输出 token，整批 decode 521.36 tok/s、活跃行 518.48 tok/s。尚有 4 条尾批及加速方法，标记 full_complete_tail_pending，未列为已结算组。

### Stage 2 主表快照，12 月 15 日 12:52:50 北京时间

- 已完成 40/120 组，34 组执行中或等待原卡，3 组处于中断状态，43 组待领取。共 244/660 个完整方法点，包含结算组的 212 个，另有 26 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3405 次，竞争告警 2374 次，自动恢复 2042 次。A10 绑定 43 组，结算 34 组，累计派发 96 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `32db8981a5907df7916ca53465716dced921b4c86a375e4e868ab5d2d8ba445f`，summary.csv `80da60ebc0d2179470b8110eb76ee1c171bc87f05ccb9eb3476f6815871c6fa1`，completed-methods.csv `c97334a70affc1a1e98b861d275c1f599c3c60236962d23147990c68819cb1ae`。

### Stage 2 主表快照，12 月 15 日 12:54:01 北京时间

- 已完成 40/120 组，36 组执行中或等待原卡，2 组处于中断状态，42 组待领取。共 246/660 个完整方法点，包含结算组的 212 个，另有 26 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3419 次，竞争告警 2377 次，自动恢复 2045 次。A10 绑定 44 组，结算 34 组，累计派发 97 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `46e99f27043f753d872c108fe3cbe6c78d9a8a84ffee9f45e08a528733288a6b`，summary.csv `80da60ebc0d2179470b8110eb76ee1c171bc87f05ccb9eb3476f6815871c6fa1`，completed-methods.csv `feb738a986539a34426e113e75a0558e2ddb3c82bfa4c75999728d9e61d501ea`。

- 12 月 15 日 12:55 A10 GPU-28724466 新增 Ouro-1.4B-Thinking MATH-500 B=4 Greedy 补测。同卡 AR 346.07 tok/s，Pure DFlash2 585.50 tok/s（1.69×，接受长度 2.92），LCSH 836.24 tok/s（2.42×，接受长度 3.72）。 补测按主机、UUID、输入哈希、样本数、提示长度、引擎提交复核原 AR 及每项加速比、接受长度和已发布的旧行。累计 34/60 个补测点，含独立尾批共 50 行，NFS 补测 summary.csv SHA256 `139a7aeab9f603d1881b22821b496b6e2c79e0fda9c0ad48ced828b1abfe5914`，base-eligibility.csv SHA256 `42475150d94ec96fbd792df4f5b7a027878a9afe931b904999c3110e2d72ad33`。

### Stage 2 主表快照，12 月 15 日 12:56:13 北京时间

- 已完成 40/120 组，35 组执行中或等待原卡，3 组处于中断状态，42 组待领取。共 247/660 个完整方法点，包含结算组的 212 个，另有 27 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3431 次，竞争告警 2381 次，自动恢复 2050 次。A10 绑定 44 组，结算 34 组，累计派发 97 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `b637164501ddd820330c5868ef833b811131bc18fdeca2cd6e31509e5ce94590`，summary.csv `80da60ebc0d2179470b8110eb76ee1c171bc87f05ccb9eb3476f6815871c6fa1`，completed-methods.csv `9f747caf86567a28edd9b8dcbe8c8c537ed75c92d699ad0b6dc3cea7c281fc5b`。

### Stage 2 主表快照，12 月 15 日 12:57:13 北京时间

- 已完成 40/120 组，35 组执行中或等待原卡，3 组处于中断状态，42 组待领取。共 247/660 个完整方法点，包含结算组的 212 个，另有 28 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3434 次，竞争告警 2383 次，自动恢复 2051 次。A10 绑定 44 组，结算 34 组，累计派发 97 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `14137e54d410e89f22af1a7e7f7b42537f5a44233e1f7be780611f0b0afb138c`，summary.csv `80da60ebc0d2179470b8110eb76ee1c171bc87f05ccb9eb3476f6815871c6fa1`，completed-methods.csv `f6ec2d64dd2924fe9bc8a664cca7e3f8a1ec440f60e1a0a5d26c56dfd4ddfc89`。

### Stage 2 主表快照，12 月 15 日 12:58:24 北京时间

- 已完成 40/120 组，33 组执行中或等待原卡，5 组处于中断状态，42 组待领取。共 248/660 个完整方法点，包含结算组的 212 个，另有 28 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3448 次，竞争告警 2386 次，自动恢复 2052 次。A10 绑定 44 组，结算 34 组，累计派发 97 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `a643f9b38ec3fbd9e91268665722ae213ea22804f6542b5ed7862db5f27ab7e3`，summary.csv `80da60ebc0d2179470b8110eb76ee1c171bc87f05ccb9eb3476f6815871c6fa1`，completed-methods.csv `1fa7943385d25ce8ed394ce600d1cbc49ac9f1ca751d8603bce6433b4559f56b`。

### Stage 2 主表快照，12 月 15 日 12:59:25 北京时间

- 已完成 40/120 组，35 组执行中或等待原卡，3 组处于中断状态，42 组待领取。共 251/660 个完整方法点，包含结算组的 212 个，另有 28 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3453 次，竞争告警 2389 次，自动恢复 2057 次。A10 绑定 44 组，结算 34 组，累计派发 97 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `ce0bc3d83538745f9b6b65a6c4720383bd67fffe26cb3eca8a8a87f8ec05847e`，summary.csv `80da60ebc0d2179470b8110eb76ee1c171bc87f05ccb9eb3476f6815871c6fa1`，completed-methods.csv `f2e48c1b2285290d5c44bffe6bd4d83e25e8f89a243195dac2e12469f5d45cca`。

### Stage 2 主表快照，12 月 15 日 13:00:26 北京时间

- 已完成 40/120 组，35 组执行中或等待原卡，3 组处于中断状态，42 组待领取。共 253/660 个完整方法点，包含结算组的 212 个，另有 28 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3459 次，竞争告警 2391 次，自动恢复 2060 次。A10 绑定 44 组，结算 34 组，累计派发 97 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `14137e54d410e89f22af1a7e7f7b42537f5a44233e1f7be780611f0b0afb138c`，summary.csv `80da60ebc0d2179470b8110eb76ee1c171bc87f05ccb9eb3476f6815871c6fa1`，completed-methods.csv `f82fb1da0dc964df34f35107017dc843e52d0642d8060f8077a226f933be71e9`。

### Stage 2 主表快照，12 月 15 日 13:01:26 北京时间

- 已完成 40/120 组，35 组执行中或等待原卡，3 组处于中断状态，42 组待领取。共 253/660 个完整方法点，包含结算组的 212 个，另有 29 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3466 次，竞争告警 2393 次，自动恢复 2063 次。A10 绑定 44 组，结算 34 组，累计派发 97 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `ce0bc3d83538745f9b6b65a6c4720383bd67fffe26cb3eca8a8a87f8ec05847e`，summary.csv `80da60ebc0d2179470b8110eb76ee1c171bc87f05ccb9eb3476f6815871c6fa1`，completed-methods.csv `4c764ec41dbec1a2212a8bc5eef034450b96071b285f71063cdb1d705ab0322d`。

### Stage 2 主表快照，12 月 15 日 13:02:27 北京时间

- 已完成 40/120 组，35 组执行中或等待原卡，3 组处于中断状态，42 组待领取。共 254/660 个完整方法点，包含结算组的 212 个，另有 29 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3470 次，竞争告警 2394 次，自动恢复 2063 次。A10 绑定 44 组，结算 34 组，累计派发 97 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `b637164501ddd820330c5868ef833b811131bc18fdeca2cd6e31509e5ce94590`，summary.csv `80da60ebc0d2179470b8110eb76ee1c171bc87f05ccb9eb3476f6815871c6fa1`，completed-methods.csv `ed33826f74e37f1e6dc001a1f211a0885139c3a2c0f153e3fe3ee6306e8477a3`。

### Stage 2 主表快照，12 月 15 日 13:03:28 北京时间

- 已完成 40/120 组，36 组执行中或等待原卡，2 组处于中断状态，42 组待领取。共 256/660 个完整方法点，包含结算组的 212 个，另有 29 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3478 次，竞争告警 2395 次，自动恢复 2065 次。A10 绑定 44 组，结算 34 组，累计派发 98 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `46e99f27043f753d872c108fe3cbe6c78d9a8a84ffee9f45e08a528733288a6b`，summary.csv `80da60ebc0d2179470b8110eb76ee1c171bc87f05ccb9eb3476f6815871c6fa1`，completed-methods.csv `039edca811c94a9bfc0fe4a7a138e809c4818aa9f3b012dde8f83bd0c28f3308`。

### Stage 2 主表快照，12 月 15 日 13:04:28 北京时间

- 已完成 41/120 组，35 组执行中或等待原卡，2 组处于中断状态，42 组待领取。共 257/660 个完整方法点，包含结算组的 217 个，另有 30 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3482 次，竞争告警 2397 次，自动恢复 2067 次。A10 绑定 44 组，结算 35 组，累计派发 98 次，竞争告警 0 次，自动恢复 0 次。
- 新结算组按同卡整批吞吐比较。Ouro-1.4B-Thinking MATH-500 B=4 sampling（a10 · 70c9272b）最快 FG Fixed 841.87 tok/s，2.50×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `2eb8f99cc12f209907150934dcb72c335b37929b482eda8f4abc125a56b20f94`，summary.csv `624109a347f3fff1906d073b10022535bd2a97f8e3286301138014d3a7184325`，completed-methods.csv `85c9e084c83032660161d0a3da0469ed2b48ef515ac3494906d383dd103619d5`。

### Stage 2 主表快照，12 月 15 日 13:05:29 北京时间

- 已完成 41/120 组，35 组执行中或等待原卡，2 组处于中断状态，42 组待领取。共 258/660 个完整方法点，包含结算组的 217 个，另有 31 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3494 次，竞争告警 2397 次，自动恢复 2067 次。A10 绑定 44 组，结算 35 组，累计派发 98 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `2eb8f99cc12f209907150934dcb72c335b37929b482eda8f4abc125a56b20f94`，summary.csv `624109a347f3fff1906d073b10022535bd2a97f8e3286301138014d3a7184325`，completed-methods.csv `b9324f02b73b4dbe88b42a34b0ed432efef847894747b9ddd65121f4e22e7bf6`。

### Stage 2 主表快照，12 月 15 日 13:06:29 北京时间

- 已完成 42/120 组，34 组执行中或等待原卡，3 组处于中断状态，41 组待领取。共 259/660 个完整方法点，包含结算组的 222 个，另有 31 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3499 次，竞争告警 2400 次，自动恢复 2069 次。A10 绑定 45 组，结算 36 组，累计派发 99 次，竞争告警 0 次，自动恢复 0 次。
- 新结算组按同卡整批吞吐比较。Huginn-3.5B HumanEval B=2 greedy（a10 · 148b5edb）最快 LCS 80.53 tok/s，3.74×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `5f91619f7f98fb3011250ba80abd432e2316d077e9db51282ca3bf7e0cb5ac28`，summary.csv `ebe3624f1eb0a9293bcfbc404705ba93c517d9fde57d698fcdd6230522d96704`，completed-methods.csv `8fdd67bc7682ea1782935b3d6b09fe44bf7d16be7f64e698456d26b32d49e292`。

### Stage 2 主表快照，12 月 15 日 13:07:30 北京时间

- 已完成 42/120 组，34 组执行中或等待原卡，3 组处于中断状态，41 组待领取。共 260/660 个完整方法点，包含结算组的 222 个，另有 31 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3509 次，竞争告警 2402 次，自动恢复 2071 次。A10 绑定 45 组，结算 36 组，累计派发 100 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `bb445c6be655141b55da375f6f90b44d653e09947b6720765813ed2d348850a2`，summary.csv `ebe3624f1eb0a9293bcfbc404705ba93c517d9fde57d698fcdd6230522d96704`，completed-methods.csv `512210b121d2ab298a7d8a224e8908ebdf4854cee811dff8584cbe3d8ee702a6`。

### Stage 2 主表快照，12 月 15 日 13:08:30 北京时间

- 已完成 42/120 组，35 组执行中或等待原卡，2 组处于中断状态，41 组待领取。共 261/660 个完整方法点，包含结算组的 222 个，另有 31 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3514 次，竞争告警 2405 次，自动恢复 2075 次。A10 绑定 45 组，结算 36 组，累计派发 100 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `b19ac6331818871b5a6db42393f7ebeff511556bbdb5a7502f9def3734a57c98`，summary.csv `ebe3624f1eb0a9293bcfbc404705ba93c517d9fde57d698fcdd6230522d96704`，completed-methods.csv `a48776324e9233ee3c0bf8fe00685145ce58c93541d49a0a64f200fc1592de1f`。

### Stage 2 主表快照，12 月 15 日 13:09:31 北京时间

- 已完成 42/120 组，34 组执行中或等待原卡，3 组处于中断状态，41 组待领取。共 262/660 个完整方法点，包含结算组的 222 个，另有 32 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3525 次，竞争告警 2407 次，自动恢复 2076 次。A10 绑定 45 组，结算 36 组，累计派发 100 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `5f91619f7f98fb3011250ba80abd432e2316d077e9db51282ca3bf7e0cb5ac28`，summary.csv `ebe3624f1eb0a9293bcfbc404705ba93c517d9fde57d698fcdd6230522d96704`，completed-methods.csv `92f8f5d59876bb9b03330c28e68091c1cda9606afeefeb185c5318a3ba99217e`。

- 12 月 15 日 13:11 A10 GPU-70c9272b 新增 Ouro-1.4B-Thinking MATH-500 B=4 Sampling 补测。同卡 AR 336.11 tok/s，Pure DFlash2 528.43 tok/s（1.57×，接受长度 2.71），LCSH 585.40 tok/s（1.74×，接受长度 3.66）。 补测按主机、UUID、输入哈希、样本数、提示长度、引擎提交复核原 AR 及每项加速比、接受长度和已发布的旧行。累计 36/60 个补测点，含独立尾批共 52 行，NFS 补测 summary.csv SHA256 `83f51b57ac78935a3b90239a8a9d08a9c73d4df77d66c6096784559d59b5d457`，base-eligibility.csv SHA256 `6ddd4a723b0cd6a504032d76a2fae61e863355b436e105dfe21513ad7571f2ea`。

### Stage 2 主表快照，12 月 15 日 13:11:42 北京时间

- 已完成 43/120 组，35 组执行中或等待原卡，2 组处于中断状态，40 组待领取。共 263/660 个完整方法点，包含结算组的 227 个，另有 33 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3542 次，竞争告警 2411 次，自动恢复 2081 次。A10 绑定 46 组，结算 37 组，累计派发 102 次，竞争告警 0 次，自动恢复 0 次。
- 新结算组按同卡整批吞吐比较。Ouro-1.4B-Thinking HumanEval B=1 greedy（a10 · 28724466）最快 LCS 235.86 tok/s，2.67×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `fb29876f7c2042fa3ba114beff0104c33dcd745de77901aa5dfee497616e9980`，summary.csv `f10dafe333524cd275e001f6c24a7c711e885c3fbb9362484c9db2115343b67a`，completed-methods.csv `656a71c285f1354c69541f3a94700fb03898fa03b63f989b22e45914d7e8740f`。

### Stage 2 主表快照，12 月 15 日 13:12:43 北京时间

- 已完成 43/120 组，34 组执行中或等待原卡，3 组处于中断状态，40 组待领取。共 265/660 个完整方法点，包含结算组的 227 个，另有 33 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3555 次，竞争告警 2414 次，自动恢复 2083 次。A10 绑定 46 组，结算 37 组，累计派发 102 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `48c575ec747bb6af7862202819a29e6941f115fb3d43f11cc4d05ea451536e40`，summary.csv `f10dafe333524cd275e001f6c24a7c711e885c3fbb9362484c9db2115343b67a`，completed-methods.csv `f0df0a1dcadfff181b8cbd695d0b6912cc9034d823700568853ae6a9a8aff43c`。

### Stage 2 主表快照，12 月 15 日 13:16:56 北京时间

- 已完成 44/120 组，35 组执行中或等待原卡，2 组处于中断状态，39 组待领取。共 267/660 个完整方法点，包含结算组的 232 个，另有 34 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3590 次，竞争告警 2422 次，自动恢复 2091 次。A10 绑定 47 组，结算 38 组，累计派发 104 次，竞争告警 0 次，自动恢复 0 次。
- 新结算组按同卡整批吞吐比较。Raven-Llama-3.2 MATH-500 B=4 greedy（a10 · 7d4b6573）最快 LCS 543.02 tok/s，4.25×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `9cce088020aa56087eff82ff0df32c3cb6bf2a217eb26798691cf65c77cecb5d`，summary.csv `aa9ebeb2b80bccaf788d129b88c263546b436c13a7198c2f86a23be83223ad87`，completed-methods.csv `0acf01601f0e7bedc3202989804f3ae534508dbb4af16f5fe2e3b10dbbccc305`。

### Stage 2 主表快照，12 月 15 日 13:17:56 北京时间

- 已完成 44/120 组，34 组执行中或等待原卡，3 组处于中断状态，39 组待领取。共 268/660 个完整方法点，包含结算组的 232 个，另有 33 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3594 次，竞争告警 2424 次，自动恢复 2094 次。A10 绑定 47 组，结算 38 组，累计派发 104 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `04a4a8b073006eaf65978fab8ac791f5b549cbe46eb35dff1d1fb77b44478e08`，summary.csv `aa9ebeb2b80bccaf788d129b88c263546b436c13a7198c2f86a23be83223ad87`，completed-methods.csv `3697d747bfb91a371863a7e5edfd698b186528a9a3e7e0090d322f4189a4ffb2`。

- 12 月 15 日 13:18 A10 GPU-28724466 新增 Ouro-1.4B-Thinking HumanEval B=1 Greedy 补测。同卡 AR 88.28 tok/s，Pure DFlash2 163.09 tok/s（1.85×，接受长度 2.71），LCSH 260.09 tok/s（2.95×，接受长度 3.64）。 补测按主机、UUID、输入哈希、样本数、提示长度、引擎提交复核原 AR 及每项加速比、接受长度和已发布的旧行。累计 38/60 个补测点，含独立尾批共 54 行，NFS 补测 summary.csv SHA256 `a5df4c9b1fc72d360143a51741933c6075912791fde0029bb29ad19ab2e32cdd`，base-eligibility.csv SHA256 `8bffa864570321b7bf0a997cef963bcde408a7501f9297aaa84513d375eaf51c`。

### Stage 2 主表快照，12 月 15 日 13:18:57 北京时间

- 已完成 44/120 组，35 组执行中或等待原卡，3 组处于中断状态，38 组待领取。共 269/660 个完整方法点，包含结算组的 232 个，另有 32 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3603 次，竞争告警 2425 次，自动恢复 2095 次。A10 绑定 48 组，结算 38 组，累计派发 105 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `cc7f44107b588e76c881941ab8935312a6a15a7e8bea8983e86a137d1b50d316`，summary.csv `aa9ebeb2b80bccaf788d129b88c263546b436c13a7198c2f86a23be83223ad87`，completed-methods.csv `499ae3986c1b7447e2e2b26e4c09788798c1404499839b7731327b1296215c05`。

### A13 原卡续接，12 月 15 日 13:19 北京时间

- 3 号卡 GPU-5c246b45 的 Huginn HumanEval B=16 Sampling 保留上午 0–3 号 AR 批次，13:15:57 至 13:16:46 补入 4–8 号。逐一核对 full/cases.json 的 SHA256 `f4b9a2f60f04983f994f10526140c5dbf6777393201694ab4d16f1ca71e48a57`、主机、UUID、冻结版本、http-stream、停止行数和 token 总数。共 9 批、144 条、12,586 个输出 token。两次保存的最后一批分别早于让卡通知 6.202 秒和 6.601 秒，已归档 `1797304009468206402.exit.json` 与 `1797311674584252577.exit.json`，后者 bench PID 3745139。原组已重新排队。尚未产生完整 AR 方法点。

### Stage 2 主表快照，12 月 15 日 13:19:57 北京时间

- 已完成 45/120 组，35 组执行中或等待原卡，3 组处于中断状态，37 组待领取。共 270/660 个完整方法点，包含结算组的 237 个，另有 32 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3607 次，竞争告警 2427 次，自动恢复 2097 次。A10 绑定 49 组，结算 39 组，累计派发 106 次，竞争告警 0 次，自动恢复 0 次。
- 新结算组按同卡整批吞吐比较。Huginn-3.5B HumanEval B=4 sampling（a10 · 575dd5f1）最快 LCS 100.20 tok/s，2.64×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `01569844277421cc4fe03c1c2125648512030bbf1a678928f5bbd5b143d0925c`，summary.csv `d0d85244bdfa44ced8d91a004ef255266484dc4e84866ffbd958c18f249176af`，completed-methods.csv `851d55328273dd46b7f3d6dba04f0eb6ba6e816d0f57c118c348f0b67fad161b`。

### Stage 2 主表快照，12 月 15 日 13:20:58 北京时间

- 已完成 45/120 组，36 组执行中或等待原卡，2 组处于中断状态，37 组待领取。共 272/660 个完整方法点，包含结算组的 237 个，另有 32 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3615 次，竞争告警 2430 次，自动恢复 2099 次。A10 绑定 49 组，结算 39 组，累计派发 106 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `19d9b84afa6a6c21e8330d3e3e0754773aa1596cf947b40aeaf866b8dcd1db6a`，summary.csv `d0d85244bdfa44ced8d91a004ef255266484dc4e84866ffbd958c18f249176af`，completed-methods.csv `8a3340c7212d4de8d9a5d076aabfc91365f09aa6b5a33df5d5585a737e758c49`。

### Stage 2 主表快照，12 月 15 日 13:22:59 北京时间

- 已完成 45/120 组，36 组执行中或等待原卡，2 组处于中断状态，37 组待领取。共 274/660 个完整方法点，包含结算组的 237 个，另有 30 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3623 次，竞争告警 2432 次，自动恢复 2103 次。A10 绑定 49 组，结算 39 组，累计派发 106 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `19d9b84afa6a6c21e8330d3e3e0754773aa1596cf947b40aeaf866b8dcd1db6a`，summary.csv `d0d85244bdfa44ced8d91a004ef255266484dc4e84866ffbd958c18f249176af`，completed-methods.csv `c18e70d18a2fd7c33b5a993549697f590f237d727f64e878ce29bd8ef410a231`。

### Stage 2 主表快照，12 月 15 日 13:23:59 北京时间

- 已完成 45/120 组，36 组执行中或等待原卡，2 组处于中断状态，37 组待领取。共 276/660 个完整方法点，包含结算组的 237 个，另有 29 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3625 次，竞争告警 2434 次，自动恢复 2105 次。A10 绑定 49 组，结算 39 组，累计派发 106 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `19d9b84afa6a6c21e8330d3e3e0754773aa1596cf947b40aeaf866b8dcd1db6a`，summary.csv `d0d85244bdfa44ced8d91a004ef255266484dc4e84866ffbd958c18f249176af`，completed-methods.csv `28d76198ab1a2086e90612b34f08a7f8fc7b888c15e8ef83c571534767a0569d`。

### Stage 2 主表快照，12 月 15 日 13:25:00 北京时间

- 已完成 46/120 组，35 组执行中或等待原卡，2 组处于中断状态，37 组待领取。共 277/660 个完整方法点，包含结算组的 242 个，另有 29 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3635 次，竞争告警 2436 次，自动恢复 2107 次。A10 绑定 49 组，结算 40 组，累计派发 107 次，竞争告警 0 次，自动恢复 0 次。
- 新结算组按同卡整批吞吐比较。Huginn-3.5B MT-Bench B=1 greedy（a10 · cb6f61c7）最快 LCS 39.40 tok/s，2.97×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `e586edbc981bb903bba79d3d875123c855df8e7718c26d79745c46b12360c644`，summary.csv `a1a2daa4ffe3a1d2f3318482a580f92e8d3e5530c9d226ca119963344e5c9a20`，completed-methods.csv `09df405a63f7251c20f1eb8c6d38cd740ad2619f242747b0daa0f63c5b0cd78f`。

### Stage 2 主表快照，12 月 15 日 13:26:11 北京时间

- 已完成 46/120 组，35 组执行中或等待原卡，3 组处于中断状态，36 组待领取。共 279/660 个完整方法点，包含结算组的 242 个，另有 28 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3651 次，竞争告警 2441 次，自动恢复 2111 次。A10 绑定 50 组，结算 40 组，累计派发 107 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `2a35e9b590b6286ccdac3fdfc15acbb36d9739ac22a73d8d25947d25e925e5c2`，summary.csv `a1a2daa4ffe3a1d2f3318482a580f92e8d3e5530c9d226ca119963344e5c9a20`，completed-methods.csv `1887ee58e968c99426699939b69b8221646d1dbb9a8c6e9f9efa05e887af2493`。

### Stage 2 主表快照，12 月 15 日 13:27:12 北京时间

- 已完成 47/120 组，36 组执行中或等待原卡，2 组处于中断状态，35 组待领取。共 282/660 个完整方法点，包含结算组的 247 个，另有 27 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3663 次，竞争告警 2443 次，自动恢复 2114 次。A10 绑定 51 组，结算 41 组，累计派发 108 次，竞争告警 0 次，自动恢复 0 次。
- 新结算组按同卡整批吞吐比较。Raven-Llama-3.2 MATH-500 B=8 sampling（a10 · 82009e07）最快 LCS 569.31 tok/s，2.33×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `7a02f311e978b387052f6c79a7badf5f54f1c8fa7fbe497b6b0099fb254f72c1`，summary.csv `2074e018dff68d99d489cb4c89cfad430c01e02abb6981e95760526a4e9a8374`，completed-methods.csv `6256a251266a2d02585d014735ef017060654f84f2ca160b98b927598a1b9c50`。

### Stage 2 主表快照，12 月 15 日 13:28:12 北京时间

- 已完成 47/120 组，35 组执行中或等待原卡，3 组处于中断状态，35 组待领取。共 284/660 个完整方法点，包含结算组的 247 个，另有 26 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3671 次，竞争告警 2446 次，自动恢复 2116 次。A10 绑定 51 组，结算 41 组，累计派发 108 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `4a0e9d01bdc68b3f9b35afde6195ac62ec17ae48e2f21a1cf466fd46f0c3848c`，summary.csv `2074e018dff68d99d489cb4c89cfad430c01e02abb6981e95760526a4e9a8374`，completed-methods.csv `8bd600d3f3999400cd34b9dcc920df8bb68fd1642501c3e786d83c0bffc098a1`。

### Stage 2 主表快照，12 月 15 日 13:30:24 北京时间

- 已完成 48/120 组，34 组执行中或等待原卡，3 组处于中断状态，35 组待领取。共 285/660 个完整方法点，包含结算组的 252 个，另有 26 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3698 次，竞争告警 2453 次，自动恢复 2124 次。A10 绑定 51 组，结算 42 组，累计派发 109 次，竞争告警 0 次，自动恢复 0 次。
- 新结算组按同卡整批吞吐比较。Ouro-1.4B-Thinking HumanEval B=1 sampling（a10 · 70c9272b）最快 FG Cost 216.01 tok/s，2.49×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `437a89de6be2d3fa4dae3f220eeeb9c052cc17ea89274a326b37d47c6b4854fd`，summary.csv `54a1d55d36b61a3d401bf135ebae481c9a404c7b4777d7ee772cd43b8017ccf5`，completed-methods.csv `0a1e7e3d01d5a5517a0f2401e387f02bc5dbaa39fb2c10eed9426e1f6684a023`。

### Stage 2 主表快照，12 月 15 日 13:31:25 北京时间

- 已完成 48/120 组，34 组执行中或等待原卡，3 组处于中断状态，35 组待领取。共 285/660 个完整方法点，包含结算组的 252 个，另有 27 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3708 次，竞争告警 2456 次，自动恢复 2125 次。A10 绑定 51 组，结算 42 组，累计派发 109 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `ac9920963330dafb3333cf8a21ed099cd6117c3b8b253fb498cc83570e4e8876`，summary.csv `54a1d55d36b61a3d401bf135ebae481c9a404c7b4777d7ee772cd43b8017ccf5`，completed-methods.csv `a4ebdbf2d6b5a3c2217b08ad5f0b04c658f8f408ec40a222d0fd62850df9a5cb`。

### Stage 2 主表快照，12 月 15 日 13:32:25 北京时间

- 已完成 49/120 组，34 组执行中或等待原卡，3 组处于中断状态，34 组待领取。共 288/660 个完整方法点，包含结算组的 257 个，另有 26 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3719 次，竞争告警 2458 次，自动恢复 2129 次。A10 绑定 52 组，结算 43 组，累计派发 110 次，竞争告警 0 次，自动恢复 0 次。
- 新结算组按同卡整批吞吐比较。Huginn-3.5B MATH-500 B=16 sampling（a10 · e6c98e24）最快 FG Cost 283.91 tok/s，1.60×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `dc42ce4683b2048f9ba8cd57d0e1a1328e37cbc345cd0723a2c628d64b07d8ba`，summary.csv `f336d563db8acbe2a34144a1770c2978be5e54d75b20b7a1ebc8e4d57ce2c840`，completed-methods.csv `f40bd77e6addcede49ef7b01785cf1ab0600531e3845d4c83f2d41d91d2833ee`。

### Stage 2 主表快照，12 月 15 日 13:36:28 北京时间

- 已完成 49/120 组，34 组执行中或等待原卡，3 组处于中断状态，34 组待领取。共 290/660 个完整方法点，包含结算组的 257 个，另有 26 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3751 次，竞争告警 2467 次，自动恢复 2137 次。A10 绑定 52 组，结算 43 组，累计派发 111 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `dc42ce4683b2048f9ba8cd57d0e1a1328e37cbc345cd0723a2c628d64b07d8ba`，summary.csv `f336d563db8acbe2a34144a1770c2978be5e54d75b20b7a1ebc8e4d57ce2c840`，completed-methods.csv `7d9f1acc4688c83c29e259ac90e3b0579ea42a48e4ffc9a11ab88c3e3381ee0b`。

### Stage 2 主表快照，12 月 15 日 13:37:28 北京时间

- 已完成 49/120 组，35 组执行中或等待原卡，2 组处于中断状态，34 组待领取。共 291/660 个完整方法点，包含结算组的 257 个，另有 26 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3755 次，竞争告警 2470 次，自动恢复 2141 次。A10 绑定 52 组，结算 43 组，累计派发 111 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `235e5d0f93dbeae6781a24e74ed62b2f4945882042e6c6b52280f6b78c03fe2a`，summary.csv `f336d563db8acbe2a34144a1770c2978be5e54d75b20b7a1ebc8e4d57ce2c840`，completed-methods.csv `c4a090989e0a5f0e5fdb1c639a2c5a14d0b417cc40dde041920d4941da04c6df`。

- 12 月 15 日 13:38 A10 GPU-70c9272b 新增 Ouro-1.4B-Thinking HumanEval B=1 Sampling 补测。同卡 AR 86.61 tok/s，Pure DFlash2 144.66 tok/s（1.67×，接受长度 2.46），LCSH 202.33 tok/s（2.34×，接受长度 3.45）。HumanEval 5 个 batch 的双模式主表与 20 个补测点均已齐备。 补测按主机、UUID、输入哈希、样本数、提示长度、引擎提交复核原 AR 及每项加速比、接受长度和已发布的旧行。累计 40/60 个补测点，含独立尾批共 56 行，NFS 补测 summary.csv SHA256 `5267e8161bb1cbcd4ac34ba94b17fa7b540957249b44e3af3747b63b23042aae`，base-eligibility.csv SHA256 `0ca856c2996444af2a04020432888c95e5e20103aa194858d0f31a04312ec8d2`。

### Stage 2 主表快照，12 月 15 日 13:40:41 北京时间

- 已完成 49/120 组，36 组执行中或等待原卡，2 组处于中断状态，33 组待领取。共 293/660 个完整方法点，包含结算组的 257 个，另有 26 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3776 次，竞争告警 2476 次，自动恢复 2148 次。A10 绑定 53 组，结算 43 组，累计派发 112 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `48ff13f86f0136c2f1274f49b3e734469955ef527ac05867ab1c366bbc22e217`，summary.csv `f336d563db8acbe2a34144a1770c2978be5e54d75b20b7a1ebc8e4d57ce2c840`，completed-methods.csv `00382247553c05b4cc2a3efe4ee90dd0e24e6ba496f8cb51fae72581bb4deb4b`。

### Stage 2 主表快照，12 月 15 日 13:41:41 北京时间

- 已完成 49/120 组，36 组执行中或等待原卡，2 组处于中断状态，33 组待领取。共 294/660 个完整方法点，包含结算组的 257 个，另有 26 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3780 次，竞争告警 2478 次，自动恢复 2150 次。A10 绑定 53 组，结算 43 组，累计派发 112 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `48ff13f86f0136c2f1274f49b3e734469955ef527ac05867ab1c366bbc22e217`，summary.csv `f336d563db8acbe2a34144a1770c2978be5e54d75b20b7a1ebc8e4d57ce2c840`，completed-methods.csv `9641392f6fbe5b5e97c13bf4b8e3cca3feb8805946ba938b5577021f56522625`。

### Stage 2 主表快照，12 月 15 日 13:42:42 北京时间

- 已完成 49/120 组，36 组执行中或等待原卡，2 组处于中断状态，33 组待领取。共 294/660 个完整方法点，包含结算组的 257 个，另有 27 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3784 次，竞争告警 2479 次，自动恢复 2151 次。A10 绑定 53 组，结算 43 组，累计派发 112 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `48ff13f86f0136c2f1274f49b3e734469955ef527ac05867ab1c366bbc22e217`，summary.csv `f336d563db8acbe2a34144a1770c2978be5e54d75b20b7a1ebc8e4d57ce2c840`，completed-methods.csv `3a4ab8b60203634b6606f34ec784efd4fee235b7357c8743573d8e8177bcc145`。

### Stage 2 主表快照，12 月 15 日 13:43:43 北京时间

- 已完成 49/120 组，36 组执行中或等待原卡，2 组处于中断状态，33 组待领取。共 295/660 个完整方法点，包含结算组的 257 个，另有 27 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3791 次，竞争告警 2481 次，自动恢复 2153 次。A10 绑定 53 组，结算 43 组，累计派发 112 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `48ff13f86f0136c2f1274f49b3e734469955ef527ac05867ab1c366bbc22e217`，summary.csv `f336d563db8acbe2a34144a1770c2978be5e54d75b20b7a1ebc8e4d57ce2c840`，completed-methods.csv `69a42c1ae80d7c802ada84eb1eaaaf9901b673cd4302b231a375b2188a9cb325`。

### Stage 2 主表快照，12 月 15 日 13:45:44 北京时间

- 已完成 50/120 组，35 组执行中或等待原卡，2 组处于中断状态，33 组待领取。共 297/660 个完整方法点，包含结算组的 262 个，另有 27 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3805 次，竞争告警 2488 次，自动恢复 2160 次。A10 绑定 53 组，结算 44 组，累计派发 113 次，竞争告警 0 次，自动恢复 0 次。
- 新结算组按同卡整批吞吐比较。Ouro-1.4B-Thinking MATH-500 B=2 greedy（a10 · 28724466）最快 FG Fixed 523.58 tok/s，2.93×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `4ca293fb19d06fcd080ba87b6a2ca01d3c196c7380697d8526ba48b9b7b325ed`，summary.csv `9b69278b75cdeb44cf6cca4c9c07136196399986d7218ecec31b6c2d6b3cf443`，completed-methods.csv `500c9b851d52c268b77e6991c4fedbab70e810e40cbc8ac590a9674a4da06cd6`。

### Stage 2 主表快照，12 月 15 日 13:46:45 北京时间

- 已完成 51/120 组，35 组执行中或等待原卡，2 组处于中断状态，32 组待领取。共 300/660 个完整方法点，包含结算组的 267 个，另有 27 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3815 次，竞争告警 2493 次，自动恢复 2162 次。A10 绑定 54 组，结算 45 组，累计派发 114 次，竞争告警 0 次，自动恢复 0 次。
- 新结算组按同卡整批吞吐比较。Raven-Llama-3.2 HumanEval B=1 greedy（a10 · 7d4b6573）最快 LCS 167.76 tok/s，4.57×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `4b13b7fd926050309ee89fae8708099f6f3af55d51f6b34e3c71eec551a8e4bb`，summary.csv `e616c53071a411ffa103c8043004e8ef17d346cd7efd0a1c2a1a9373d4715aed`，completed-methods.csv `5b71408ab5c1820c97d818773453ed86d2e4a5ff605ef53f500843f97ece9f3f`。

### Stage 2 主表快照，12 月 15 日 13:50:47 北京时间

- 已完成 51/120 组，34 组执行中或等待原卡，3 组处于中断状态，32 组待领取。共 300/660 个完整方法点，包含结算组的 267 个，另有 28 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3843 次，竞争告警 2503 次，自动恢复 2174 次。A10 绑定 54 组，结算 45 组，累计派发 115 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `9cdb7b2a59da94cb2832607604ad6796ab8383a905bd0de497039cf124bc10d2`，summary.csv `e616c53071a411ffa103c8043004e8ef17d346cd7efd0a1c2a1a9373d4715aed`，completed-methods.csv `b6d3f153bca31668de4a5667801232ab5ed0408026ee1f9455d345f8facc57c1`。

### Stage 2 主表快照，12 月 15 日 13:52:48 北京时间

- 已完成 51/120 组，34 组执行中或等待原卡，3 组处于中断状态，32 组待领取。共 302/660 个完整方法点，包含结算组的 267 个，另有 28 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3856 次，竞争告警 2509 次，自动恢复 2179 次。A10 绑定 54 组，结算 45 组，累计派发 115 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `83ff5cacf03f4b107f41960e7ffd5cdff216408c01be4910ce19ce1be24ae8aa`，summary.csv `e616c53071a411ffa103c8043004e8ef17d346cd7efd0a1c2a1a9373d4715aed`，completed-methods.csv `229bddf2c77483e5a7478c02c0a4bdf9319bf696bf8014a75a24943c59d90af0`。

### Stage 2 主表快照，12 月 15 日 13:53:49 北京时间

- 已完成 51/120 组，35 组执行中或等待原卡，2 组处于中断状态，32 组待领取。共 304/660 个完整方法点，包含结算组的 267 个，另有 28 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3866 次，竞争告警 2509 次，自动恢复 2181 次。A10 绑定 54 组，结算 45 组，累计派发 115 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `4b13b7fd926050309ee89fae8708099f6f3af55d51f6b34e3c71eec551a8e4bb`，summary.csv `e616c53071a411ffa103c8043004e8ef17d346cd7efd0a1c2a1a9373d4715aed`，completed-methods.csv `7f78d40999830f156671e745dcbecca4e44fae35f61a2a3c31d00636d9687be0`。

### Stage 2 主表快照，12 月 15 日 13:54:50 北京时间

- 已完成 51/120 组，35 组执行中或等待原卡，2 组处于中断状态，32 组待领取。共 305/660 个完整方法点，包含结算组的 267 个，另有 28 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3873 次，竞争告警 2513 次，自动恢复 2184 次。A10 绑定 54 组，结算 45 组，累计派发 115 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `4b13b7fd926050309ee89fae8708099f6f3af55d51f6b34e3c71eec551a8e4bb`，summary.csv `e616c53071a411ffa103c8043004e8ef17d346cd7efd0a1c2a1a9373d4715aed`，completed-methods.csv `01e05bd32826bc2f25a856c298d9414727c8688044f0631fe4812e382d36991e`。

- 12 月 15 日 13:55 A10 GPU-28724466 新增 Ouro-1.4B-Thinking MATH-500 B=2 Greedy 补测。同卡 AR 178.40 tok/s，Pure DFlash2 325.81 tok/s（1.83×，接受长度 2.92），LCSH 465.38 tok/s（2.61×，接受长度 3.70）。 补测按主机、UUID、输入哈希、样本数、提示长度、引擎提交复核原 AR 及每项加速比、接受长度和已发布的旧行。累计 42/60 个补测点，含独立尾批共 58 行，NFS 补测 summary.csv SHA256 `5a4c6742547f817d2edf697e3cf61e8fafccac08925421895e7b93955eec70a0`，base-eligibility.csv SHA256 `96876c83e5dc58001ee4b6beb3a041e5b91816f9a213df08a1a69fe64a75d6cf`。

### Stage 2 主表快照，12 月 15 日 13:58:52 北京时间

- 已完成 52/120 组，36 组执行中或等待原卡，2 组处于中断状态，30 组待领取。共 307/660 个完整方法点，包含结算组的 272 个，另有 28 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3903 次，竞争告警 2524 次，自动恢复 2195 次。A10 绑定 56 组，结算 46 组，累计派发 117 次，竞争告警 0 次，自动恢复 0 次。
- 新结算组按同卡整批吞吐比较。Raven-Llama-3.2 MT-Bench B=1 sampling（a10 · 82009e07）最快 LCS 133.76 tok/s，3.67×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `e2183f3ac25aaab507398f8dc84523839ecc326d03d3cb39adc3defa12d22bf5`，summary.csv `0e49a0da39aa4ae3d586a9f85803aaa4f7e959f077b3837f1456dd3995b761e2`，completed-methods.csv `b7d05b373582f2b653a5593b138adbeca3c71cefb76d8567f7d731fa135322b5`。

### Stage 2 主表快照，12 月 15 日 13:59:53 北京时间

- 已完成 52/120 组，35 组执行中或等待原卡，3 组处于中断状态，30 组待领取。共 307/660 个完整方法点，包含结算组的 272 个，另有 29 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3905 次，竞争告警 2526 次，自动恢复 2197 次。A10 绑定 56 组，结算 46 组，累计派发 117 次，竞争告警 0 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `9d6ab54131bbd0dd6eb43834d54cf45f202c343357ef6381dd2bac0f274171f7`，summary.csv `0e49a0da39aa4ae3d586a9f85803aaa4f7e959f077b3837f1456dd3995b761e2`，completed-methods.csv `0f057b213f6f32350fe884aa8847f50dc29cfb148879d81367c0961c1bf496ec`。

### Stage 2 主表快照，12 月 15 日 14:00:53 北京时间

- 已完成 52/120 组，35 组执行中或等待原卡，4 组处于中断状态，29 组待领取。共 308/660 个完整方法点，包含结算组的 272 个，另有 29 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3910 次，竞争告警 2528 次，自动恢复 2200 次。A10 绑定 57 组，结算 46 组，累计派发 118 次，竞争告警 2 次，自动恢复 0 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `ccf027fcf1fa5c0e12fea7e2e8caf7f372b74cbde4251aa36b8fcfe7a79117a3`，summary.csv `0e49a0da39aa4ae3d586a9f85803aaa4f7e959f077b3837f1456dd3995b761e2`，completed-methods.csv `5674ec5f3de513fb371a53094455f560a1efd28e932c6c7531663382c0e5f185`。

### Stage 2 主表快照，12 月 15 日 14:03:55 北京时间

- 已完成 52/120 组，37 组执行中或等待原卡，2 组处于中断状态，29 组待领取。共 309/660 个完整方法点，包含结算组的 272 个，另有 29 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3933 次，竞争告警 2534 次，自动恢复 2206 次。A10 绑定 57 组，结算 46 组，累计派发 120 次，竞争告警 3 次，自动恢复 2 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `a06d45cf6e8ca393153f171bf1dffecdf215d7a896938303ebf2076c306d9880`，summary.csv `0e49a0da39aa4ae3d586a9f85803aaa4f7e959f077b3837f1456dd3995b761e2`，completed-methods.csv `72d07bfb88294ac76fd700ab02b621ca0f27c43aeec86b44de842f863955dd5e`。

### Stage 2 主表快照，12 月 15 日 14:04:56 北京时间

- 已完成 52/120 组，36 组执行中或等待原卡，3 组处于中断状态，29 组待领取。共 310/660 个完整方法点，包含结算组的 272 个，另有 29 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3943 次，竞争告警 2537 次，自动恢复 2209 次。A10 绑定 57 组，结算 46 组，累计派发 120 次，竞争告警 4 次，自动恢复 2 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `18eecc0539ddc61adef219da28e99b6eb322d524a760194b405a7a4d3c8e73e3`，summary.csv `0e49a0da39aa4ae3d586a9f85803aaa4f7e959f077b3837f1456dd3995b761e2`，completed-methods.csv `ebd8dcb42f53c8678a2fa442f1da1917b41943a4751c9e1549d6eaf394dd6427`。

### Stage 2 主表快照，12 月 15 日 14:05:56 北京时间

- 已完成 52/120 组，37 组执行中或等待原卡，2 组处于中断状态，29 组待领取。共 311/660 个完整方法点，包含结算组的 272 个，另有 29 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3943 次，竞争告警 2538 次，自动恢复 2211 次。A10 绑定 57 组，结算 46 组，累计派发 120 次，竞争告警 4 次，自动恢复 3 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `a06d45cf6e8ca393153f171bf1dffecdf215d7a896938303ebf2076c306d9880`，summary.csv `0e49a0da39aa4ae3d586a9f85803aaa4f7e959f077b3837f1456dd3995b761e2`，completed-methods.csv `123330a36993e90ba33dcee158618a742c4cdf35462cc1de71e4cc24aeae651e`。

### Stage 2 主表快照，12 月 15 日 14:06:57 北京时间

- 已完成 52/120 组，37 组执行中或等待原卡，2 组处于中断状态，29 组待领取。共 313/660 个完整方法点，包含结算组的 272 个，另有 29 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3943 次，竞争告警 2538 次，自动恢复 2211 次。A10 绑定 57 组，结算 46 组，累计派发 120 次，竞争告警 4 次，自动恢复 3 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `a06d45cf6e8ca393153f171bf1dffecdf215d7a896938303ebf2076c306d9880`，summary.csv `0e49a0da39aa4ae3d586a9f85803aaa4f7e959f077b3837f1456dd3995b761e2`，completed-methods.csv `a14e46e0197f6c50219f0b006d1a419a7ef999cd8023fcfd4c30e9ee4da642a3`。

### Stage 2 主表快照，12 月 15 日 14:07:58 北京时间

- 已完成 52/120 组，37 组执行中或等待原卡，2 组处于中断状态，29 组待领取。共 314/660 个完整方法点，包含结算组的 272 个，另有 29 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3943 次，竞争告警 2538 次，自动恢复 2212 次。A10 绑定 57 组，结算 46 组，累计派发 120 次，竞争告警 4 次，自动恢复 3 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `a06d45cf6e8ca393153f171bf1dffecdf215d7a896938303ebf2076c306d9880`，summary.csv `0e49a0da39aa4ae3d586a9f85803aaa4f7e959f077b3837f1456dd3995b761e2`，completed-methods.csv `4477f81007fe3d47298883bbb57f27bc887f767e576be5f6af4800144b6dc2a7`。

### Stage 2 主表快照，12 月 15 日 14:08:59 北京时间

- 已完成 52/120 组，37 组执行中或等待原卡，2 组处于中断状态，29 组待领取。共 315/660 个完整方法点，包含结算组的 272 个，另有 29 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3943 次，竞争告警 2538 次，自动恢复 2212 次。A10 绑定 57 组，结算 46 组，累计派发 120 次，竞争告警 4 次，自动恢复 3 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `a06d45cf6e8ca393153f171bf1dffecdf215d7a896938303ebf2076c306d9880`，summary.csv `0e49a0da39aa4ae3d586a9f85803aaa4f7e959f077b3837f1456dd3995b761e2`，completed-methods.csv `5c7fa1f54acfa1a904d9c6cb18579ccfb4917a5469408f50d1791e42bfe0af5a`。

### Stage 2 主表快照，12 月 15 日 14:09:59 北京时间

- 已完成 52/120 组，37 组执行中或等待原卡，2 组处于中断状态，29 组待领取。共 316/660 个完整方法点，包含结算组的 272 个，另有 29 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3943 次，竞争告警 2538 次，自动恢复 2212 次。A10 绑定 57 组，结算 46 组，累计派发 120 次，竞争告警 4 次，自动恢复 3 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `a06d45cf6e8ca393153f171bf1dffecdf215d7a896938303ebf2076c306d9880`，summary.csv `0e49a0da39aa4ae3d586a9f85803aaa4f7e959f077b3837f1456dd3995b761e2`，completed-methods.csv `b92f886c97864685c04f2267a955cd9d1720289fd485e8cabc83532412e8e710`。

### Stage 2 主表快照，12 月 15 日 14:11:00 北京时间

- 已完成 52/120 组，37 组执行中或等待原卡，2 组处于中断状态，29 组待领取。共 316/660 个完整方法点，包含结算组的 272 个，另有 30 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3943 次，竞争告警 2538 次，自动恢复 2212 次。A10 绑定 57 组，结算 46 组，累计派发 120 次，竞争告警 4 次，自动恢复 3 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `a06d45cf6e8ca393153f171bf1dffecdf215d7a896938303ebf2076c306d9880`，summary.csv `0e49a0da39aa4ae3d586a9f85803aaa4f7e959f077b3837f1456dd3995b761e2`，completed-methods.csv `bc3aa9bcea28d907fc0bdcc31e297f5472c51b1295f9a4b539b6b6925927cd80`。

### Stage 2 主表快照，12 月 15 日 14:12:01 北京时间

- 已完成 53/120 组，36 组执行中或等待原卡，2 组处于中断状态，29 组待领取。共 319/660 个完整方法点，包含结算组的 277 个，另有 29 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3943 次，竞争告警 2538 次，自动恢复 2212 次。A10 绑定 57 组，结算 47 组，累计派发 122 次，竞争告警 5 次，自动恢复 4 次。
- 新结算组按同卡整批吞吐比较。Ouro-1.4B-Thinking MATH-500 B=2 sampling（a10 · 70c9272b）最快 FG Cost 478.56 tok/s，2.76×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `d2e2e95fcd110e201a13223881996c0911b3c3286dbead7780ab56605db5c10b`，summary.csv `6a41bf77229ea13db8d9c4dd4c341e6c7dc0e98c44234886cd6e3961613b5f9c`，completed-methods.csv `02e0f70891c1de52edf349422aa5c2772ac242168c26da036e0269b0c69cc1bd`。

### Stage 2 主表快照，12 月 15 日 14:13:01 北京时间

- 已完成 53/120 组，36 组执行中或等待原卡，2 组处于中断状态，29 组待领取。共 320/660 个完整方法点，包含结算组的 277 个，另有 28 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3943 次，竞争告警 2538 次，自动恢复 2212 次。A10 绑定 57 组，结算 47 组，累计派发 123 次，竞争告警 7 次，自动恢复 5 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `d2e2e95fcd110e201a13223881996c0911b3c3286dbead7780ab56605db5c10b`，summary.csv `6a41bf77229ea13db8d9c4dd4c341e6c7dc0e98c44234886cd6e3961613b5f9c`，completed-methods.csv `bf6cfcfe1f03a046532c9b300753a4dbd1b09a93cc3af0ff36e09fe7fbe32d01`。

### Stage 2 主表快照，12 月 15 日 14:14:02 北京时间

- 已完成 53/120 组，37 组执行中或等待原卡，2 组处于中断状态，28 组待领取。共 321/660 个完整方法点，包含结算组的 277 个，另有 28 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3943 次，竞争告警 2538 次，自动恢复 2212 次。A10 绑定 58 组，结算 47 组，累计派发 125 次，竞争告警 8 次，自动恢复 7 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `f73fb1d2bd60a3a79b634cef6b5cbdc06219ef03ff01c48f62534c9f97f2bca8`，summary.csv `6a41bf77229ea13db8d9c4dd4c341e6c7dc0e98c44234886cd6e3961613b5f9c`，completed-methods.csv `b5faac1b4c19a09f9f18b2a2ab5aef1b98e0a7d39c321244e160394b1b65525e`。

## Stage 2 运维第 35 轮（35/10，本窗口不限轮）

1. 目的。A10 原四卡遇到竞争，补齐与 A13 相同的 CPU detokenizer 严格归属核验。A10 2 号卡 Raven MATH-500 B=2 Greedy 受让卡影响，调度器 3317858 已确认退出，CPU 进程 3317859 的进程标题覆盖 CUDA_VISIBLE_DEVICES，日志和本任务 UUID 缓存路径可核验。常规回收保守跳过此进程。
2. 步骤。保持主表守护和调度在线，扩展 --released-only 的历史凭证检查到 A10 两个授权分区，逐卡匹配 release-a10.log 或 release-extra-a10.log。先只读列出匹配，再部署额外 CPU 守护，不改在跑 worker。
3. 范围。仅本实验的 reap_detokenizer.py、test_reap_detokenizer.py 与轻量报告文件，冻结引擎不动。
4. 成功标准。A10 两个分区能且只能认出本卡有完整服务释放证据的孤立 CPU detokenizer，无启动失败豁免、不会误认其他主机或补测任务。A13 语义不变。
5. 风险。PID 复用、CUDA 环境被覆盖、不同分区日志重名、让卡与下次启动交错。要求 owner、ppid、exe、cmdline、cwd、sid/pgid、fd 1/2、出生时间、独有 cache 路径、原绑定、退出码、让卡通知、对应 scheduler 的释放凭证全部一致，拒绝 CUDA 冲突或任一 GPU compute PID，仅通过 pidfd 二次核验。
6. 验证。运行 ruff、compileall 和原调度测试，加入 A10 正反例及跨分区拒绝测试。只向 loopspec-test 提交并同步，确认远端 --released-only 只读命中、nvidia-smi、pmon、现有各进程与新日志。保持原始文件。
- 运行证据。14:01:23 在既有 --retry 机制下核实 1797314310025398926.log、launch、yield 和 exit 后原卡重排返回 0。A10 GPU-70c9272b 的 Ouro-1.4B-Thinking MATH-500 B=2 Sampling full/fg-fixed 本次已写 0–10 号批次，末批 1797314398.149780，早于让卡通知 1797314398.721397 约 0.572 秒。1797314390.634 的快照仅有本服务，1797314401.026 的快照只有外部 PID。无法排除最后几批与外部任务启动短暂重叠，保留所有数据与此注释。复核时该组已完成。14:14 补测侧旧 CPU reap-add 2304807 在延迟导入白名单时退出。确认无该进程、无同分区同职责实例后归档 pid 并从已部署的 23ef5004e 恢复为 3324061，guards_live 检查退出 0。

- 14:16 `uvx --offline ruff format`、`uvx --offline ruff check --isolated --select F,E9`、compileall、与 34 轮相同的 9 组 unittest 及 git diff --check 均返回 0，52 个测试通过。A10 额外核对 8 卡 pmon 的完整性和 PID，缺行、图形进程占用、本机错误分区、错误 cache、CUDA 冲突、缺实际释放记录均不触发回收。

### Stage 2 主表快照，12 月 15 日 14:17:04 北京时间

- 已完成 54/120 组，37 组执行中或等待原卡，2 组处于中断状态，27 组待领取。共 325/660 个完整方法点，包含结算组的 282 个，另有 26 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3943 次，竞争告警 2538 次，自动恢复 2212 次。A10 绑定 59 组，结算 48 组，累计派发 129 次，竞争告警 10 次，自动恢复 9 次。
- 新结算组按同卡整批吞吐比较。Huginn-3.5B HumanEval B=1 greedy（a10 · cb6f61c7）最快 LCS 50.36 tok/s，3.80×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `c2376aa52d88cb89771b6ac144efba8a1e1e9e4cc377539f78096406750e61c9`，summary.csv `031289a5179dde9dc64e3ffd6e8e657a2b4a9c511c23a6399c559a85107cfb49`，completed-methods.csv `9f0d869c52c2d98e9ae1b853bb2526997df0512823d3ea06d04c6ba9613b3def`。

### Stage 2 主表快照，12 月 15 日 14:18:05 北京时间

- 已完成 54/120 组，37 组执行中或等待原卡，2 组处于中断状态，27 组待领取。共 326/660 个完整方法点，包含结算组的 282 个，另有 26 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3943 次，竞争告警 2538 次，自动恢复 2212 次。A10 绑定 59 组，结算 48 组，累计派发 129 次，竞争告警 10 次，自动恢复 9 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `c2376aa52d88cb89771b6ac144efba8a1e1e9e4cc377539f78096406750e61c9`，summary.csv `031289a5179dde9dc64e3ffd6e8e657a2b4a9c511c23a6399c559a85107cfb49`，completed-methods.csv `c2311a4200d9c2b8aa1d3dc40fd04a7a36482d2d4ec894fcdf6b995b2e21e971`。

- 第 35 轮 `e36c4e453` 本地提交、push 和经 A12 对共享运维仓库的 `git pull --ff-only origin loopspec-test` 均返回 0，冻结运行时未变。14:17:41 在 A10 用两套分区分别运行 `reap_detokenizer.py --released-only`，只读命中本项目 3317859，4–7 分区为空，命令退出 0。核对 /proc 的 PGID=SID=3315748、原日志 server-1797315153607165057.log、bench 3314667 和 `release-a10.log` 中同服务的 3317858 已释放证明。该进程无 GPU 计算或 pmon 占用。启用 --released-only --execute 的两个保护进程 3341073、3341093，14:17:58 仅回收 3317859，14:18:36 三项 CPU 保护均在线，A10 无本实验孤立调度器或 detokenizer。A10 1 号卡目前由外部作业使用，维持空闲否决。主表 54/120 组、326/660 点，3 号卡的 B=2 Sampling 补测已完成 Pure DFlash2 250 批，LCSH 继续执行。

### Stage 2 主表快照，12 月 15 日 14:19:05 北京时间

- 已完成 54/120 组，37 组执行中或等待原卡，2 组处于中断状态，27 组待领取。共 327/660 个完整方法点，包含结算组的 282 个，另有 26 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3943 次，竞争告警 2538 次，自动恢复 2212 次。A10 绑定 59 组，结算 48 组，累计派发 129 次，竞争告警 10 次，自动恢复 9 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `c2376aa52d88cb89771b6ac144efba8a1e1e9e4cc377539f78096406750e61c9`，summary.csv `031289a5179dde9dc64e3ffd6e8e657a2b4a9c511c23a6399c559a85107cfb49`，completed-methods.csv `d2bbdd50243d692ba0e2ef0d9d253e64ad33239b3f756363dc8876e9d3caecfb`。

### Stage 2 主表快照，12 月 15 日 14:21:06 北京时间

- 已完成 55/120 组，37 组执行中或等待原卡，2 组处于中断状态，26 组待领取。共 328/660 个完整方法点，包含结算组的 287 个，另有 25 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3943 次，竞争告警 2538 次，自动恢复 2212 次。A10 绑定 60 组，结算 49 组，累计派发 130 次，竞争告警 10 次，自动恢复 9 次。
- 新结算组按同卡整批吞吐比较。Huginn-3.5B MATH-500 B=8 sampling（a10 · 575dd5f1）最快 FG Cost 179.79 tok/s，1.92×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `8670b0233a073c5583ff4cb4fbed154fc5328705529504f3df7ca32b7441dd54`，summary.csv `af9cb6794864826f760363dc19d06c06fd6d1c9cb61442f5abb6e882ac3a8a80`，completed-methods.csv `537e86eeb6d604e66f9ef2c9a97a6241ef163942b7c73c58599ba06d41f69e0d`。

### Stage 2 主表快照，12 月 15 日 14:23:08 北京时间

- 已完成 55/120 组，36 组执行中或等待原卡，3 组处于中断状态，26 组待领取。共 329/660 个完整方法点，包含结算组的 287 个，另有 25 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3943 次，竞争告警 2538 次，自动恢复 2212 次。A10 绑定 60 组，结算 49 组，累计派发 133 次，竞争告警 12 次，自动恢复 11 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `5288bdd78f86dcdeae37caa77efad0e1dcc83a6a356d13ccdfb3bc19a580eb6f`，summary.csv `af9cb6794864826f760363dc19d06c06fd6d1c9cb61442f5abb6e882ac3a8a80`，completed-methods.csv `ecde92b667c9b63bda5b28daf9661f1cf9a03a72f82605d07f9f2b6f9e8b5f0d`。

- 12 月 15 日 14:23 A10 GPU-70c9272b 新增 Ouro-1.4B-Thinking MATH-500 B=2 Sampling 补测。同卡 AR 173.30 tok/s，Pure DFlash2 292.97 tok/s（1.69×，接受长度 2.70），LCSH 336.58 tok/s（1.94×，接受长度 3.66）。原组 FG Fixed 的竞争计时边界见第 35 轮。 补测按主机、UUID、输入哈希、样本数、提示长度、引擎提交复核原 AR 及每项加速比、接受长度和已发布的旧行。累计 44/60 个补测点，含独立尾批共 60 行，NFS 补测 summary.csv SHA256 `a40a72f8a70097e84a46f1e7cb56b92f108d4015a7a80ce67e09fcfd2ab9259b`，base-eligibility.csv SHA256 `b6f0b5f92604d9409a6f731fd98e9cf01efe164c92603aff78e090d9f3c8cd46`。

### Stage 2 主表快照，12 月 15 日 14:24:08 北京时间

- 已完成 56/120 组，38 组执行中或等待原卡，2 组处于中断状态，24 组待领取。共 330/660 个完整方法点，包含结算组的 292 个，另有 25 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3943 次，竞争告警 2538 次，自动恢复 2212 次。A10 绑定 62 组，结算 50 组，累计派发 135 次，竞争告警 13 次，自动恢复 11 次。
- 新结算组按同卡整批吞吐比较。Raven-Llama-3.2 HumanEval B=2 sampling（a10 · 82009e07）最快 LCS 199.04 tok/s，2.77×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `fb2f365893db82a5603de5921d2fe7345edce33c39f54e3298887336067b6b4c`，summary.csv `dfe58192948dd1f830764ed2fb59971b10cd72e0a14099ab06c2c2daad401a0f`，completed-methods.csv `0689ee98ed13368675f21718395c70323b5933e0b635c809c21feda99a49f542`。

### Stage 2 主表快照，12 月 15 日 14:30:12 北京时间

- 已完成 56/120 组，38 组执行中或等待原卡，2 组处于中断状态，24 组待领取。共 331/660 个完整方法点，包含结算组的 292 个，另有 25 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3943 次，竞争告警 2538 次，自动恢复 2212 次。A10 绑定 62 组，结算 50 组，累计派发 140 次，竞争告警 18 次，自动恢复 16 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `fb2f365893db82a5603de5921d2fe7345edce33c39f54e3298887336067b6b4c`，summary.csv `dfe58192948dd1f830764ed2fb59971b10cd72e0a14099ab06c2c2daad401a0f`，completed-methods.csv `d61571f08fe3c02b2984942d64730682c632a3a01f8bcac26089450bad623a1c`。

### Stage 2 主表快照，12 月 15 日 14:33:14 北京时间

- 已完成 56/120 组，38 组执行中或等待原卡，2 组处于中断状态，24 组待领取。共 332/660 个完整方法点，包含结算组的 292 个，另有 25 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3943 次，竞争告警 2538 次，自动恢复 2212 次。A10 绑定 62 组，结算 50 组，累计派发 140 次，竞争告警 19 次，自动恢复 16 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `fb2f365893db82a5603de5921d2fe7345edce33c39f54e3298887336067b6b4c`，summary.csv `dfe58192948dd1f830764ed2fb59971b10cd72e0a14099ab06c2c2daad401a0f`，completed-methods.csv `8739d53b7e82da55fa9582b01f1ae2503e2c99e1849f5e55a950a712fff4e006`。

### Stage 2 主表快照，12 月 15 日 14:34:14 北京时间

- 已完成 56/120 组，38 组执行中或等待原卡，2 组处于中断状态，24 组待领取。共 333/660 个完整方法点，包含结算组的 292 个，另有 25 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3943 次，竞争告警 2538 次，自动恢复 2212 次。A10 绑定 62 组，结算 50 组，累计派发 140 次，竞争告警 19 次，自动恢复 16 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `fb2f365893db82a5603de5921d2fe7345edce33c39f54e3298887336067b6b4c`，summary.csv `dfe58192948dd1f830764ed2fb59971b10cd72e0a14099ab06c2c2daad401a0f`，completed-methods.csv `086aaf81173be916afed8ba041bc7a4a1750300ffc1ebbaeda7c4f3ab2c98cf2`。

### Stage 2 主表快照，12 月 15 日 14:35:15 北京时间

- 已完成 56/120 组，38 组执行中或等待原卡，2 组处于中断状态，24 组待领取。共 334/660 个完整方法点，包含结算组的 292 个，另有 25 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3943 次，竞争告警 2538 次，自动恢复 2212 次。A10 绑定 62 组，结算 50 组，累计派发 141 次，竞争告警 21 次，自动恢复 18 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `fb2f365893db82a5603de5921d2fe7345edce33c39f54e3298887336067b6b4c`，summary.csv `dfe58192948dd1f830764ed2fb59971b10cd72e0a14099ab06c2c2daad401a0f`，completed-methods.csv `6d97446d1883723bfeaa909e7e88494631b14fed4c67ad5a51cfae5f136f56b5`。

### Stage 2 主表快照，12 月 15 日 14:37:17 北京时间

- 已完成 56/120 组，38 组执行中或等待原卡，2 组处于中断状态，24 组待领取。共 335/660 个完整方法点，包含结算组的 292 个，另有 25 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3943 次，竞争告警 2538 次，自动恢复 2212 次。A10 绑定 62 组，结算 50 组，累计派发 142 次，竞争告警 21 次，自动恢复 18 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `fb2f365893db82a5603de5921d2fe7345edce33c39f54e3298887336067b6b4c`，summary.csv `dfe58192948dd1f830764ed2fb59971b10cd72e0a14099ab06c2c2daad401a0f`，completed-methods.csv `c7ab8477a58e7faf05301d9fd6588ba54bb6ab8d57d25738be6ad10215ba1fce`。

### Stage 2 主表快照，12 月 15 日 14:40:18 北京时间

- 已完成 56/120 组，38 组执行中或等待原卡，2 组处于中断状态，24 组待领取。共 336/660 个完整方法点，包含结算组的 292 个，另有 25 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3943 次，竞争告警 2538 次，自动恢复 2212 次。A10 绑定 62 组，结算 50 组，累计派发 144 次，竞争告警 21 次，自动恢复 18 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `fb2f365893db82a5603de5921d2fe7345edce33c39f54e3298887336067b6b4c`，summary.csv `dfe58192948dd1f830764ed2fb59971b10cd72e0a14099ab06c2c2daad401a0f`，completed-methods.csv `5b2c27a5e066260f3b9f48b3020f033ee6d52fa9db1b5867b33f14515a2aae36`。

### Stage 2 主表快照，12 月 15 日 14:43:20 北京时间

- 已完成 57/120 组，37 组执行中或等待原卡，2 组处于中断状态，24 组待领取。共 337/660 个完整方法点，包含结算组的 297 个，另有 25 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3943 次，竞争告警 2538 次，自动恢复 2212 次。A10 绑定 62 组，结算 51 组，累计派发 145 次，竞争告警 21 次，自动恢复 18 次。
- 新结算组按同卡整批吞吐比较。Ouro-1.4B-Thinking MATH-500 B=1 greedy（a10 · 28724466）最快 FG Fixed 296.33 tok/s，3.34×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `daa2b8f2db731e8f6531664859b15295c2c6c0a9cee05766d9a64c367de8b8b5`，summary.csv `bea8e3a1ececea14c412a24bba388c8f4412aba43d2120a623a5a032701fd655`，completed-methods.csv `8a108d0c6ac1722d04567529d359332fb3da1cbf71d76f54e25fad9de553990d`。

### Stage 2 主表快照，12 月 15 日 14:45:22 北京时间

- 已完成 57/120 组，37 组执行中或等待原卡，2 组处于中断状态，24 组待领取。共 340/660 个完整方法点，包含结算组的 297 个，另有 25 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3943 次，竞争告警 2538 次，自动恢复 2212 次。A10 绑定 62 组，结算 51 组，累计派发 145 次，竞争告警 21 次，自动恢复 18 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `daa2b8f2db731e8f6531664859b15295c2c6c0a9cee05766d9a64c367de8b8b5`，summary.csv `bea8e3a1ececea14c412a24bba388c8f4412aba43d2120a623a5a032701fd655`，completed-methods.csv `bc8a542054465a74fe6ec60dc09b13b67f9bb3713baf1c100683044204353aa2`。

### Stage 2 主表快照，12 月 15 日 14:48:24 北京时间

- 已完成 58/120 组，37 组执行中或等待原卡，2 组处于中断状态，23 组待领取。共 342/660 个完整方法点，包含结算组的 302 个，另有 25 个方法等待尾批。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3943 次，竞争告警 2538 次，自动恢复 2212 次。A10 绑定 63 组，结算 52 组，累计派发 146 次，竞争告警 21 次，自动恢复 18 次。
- 新结算组按同卡整批吞吐比较。Huginn-3.5B MT-Bench B=1 sampling（a10 · e6c98e24）最快 LCS 32.99 tok/s，2.48×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `7afd3256275716e97fa3ff88ffa487522d48c70a96eebb38d1708fb13a28d145`，summary.csv `5d2d564f5056b58a8335cbb7314725bd2871d9e8a852e5833a4c4ded234d43d0`，completed-methods.csv `afeb00fe9d36648d61da9dfe4f79d78f6b240d57c5a61a40bc0ad8fb4b24915a`。

### Stage 2 运维 36/10，2026-12-15 14:50 北京时间，Ouro-1.4B 初版正式并表（本窗口不限轮次）

1. 目的。七方法覆盖全部 30 个 Ouro-1.4B-Thinking 主表组，120 组总计 720 点，取消该模型待训练占位。保留 Stage 1 与 f4df24412 冻结运行时。
2. 步骤。将既有五方法原组与同卡两方法 v1 结果按原始绑定及源文件摘要连接。只读校验 22 组 44 点及新进展，8 个 B=1 组按原卡接续缺项。按七项结算并重算最快方法、倍率。
3. 范围。仅本实验目录 campaign.py、paper_ouro14.py、dispatch.py、watch_claims.py 等运维保护、report.py、paper_progress.py、paper_follow.py、相关单测、轻量 CSV、RESULTS.md 和本记录。NFS 原始结果和独立 v1 凭证保留。
4. 成功标准。120 组 720 点，1.4B 30 组七方法，老的已完成测量逐值一致、无重跑，完整组含 full 与所需 tail，拒绝异卡、异输入、异提交或错误权重。v1 为 1 epoch，13,961 steps，SHA256 b0425e9305dcb921112d8fd8390f65a3f240c6baae26bc1ac456bc5a269b9ce2。
5. 风险。五方法旧进程写回、汇总时结果跨时刻、重复派工及误用续训权重。保持原始文件和同 UUID 租约，单独核验 v1，保护进程和双机配对轮询继续有效。用户明确维持 0.88，A10 5 号卡 Raven B=16 Sampling 的 HumanEval、MATH-500 两个 LCS OOM 保留，不重试、不改配置。
6. 验证。离线 ruff、python3 -m unittest、git diff --exit-code f4df24412 -- python/sglang。经 X5 在冻结环境只读核对 NFS 绑定、输入、结果与已发布行，再切换 CPU 汇总和同卡接续，复核三机四项判空、已发布 CSV 的 SHA256、同卡 whole_decode_tok_s/AR、计时与接受计数。仅推送 loopspec-test。

- 36/10 本地候选检查。uvx --offline ruff format、ruff check --isolated --select F,E9、python3 -m compileall 和 python3 -m unittest test_paper_a10 test_dispatch test_paper_ouro14 test_paper_release test_paper_rearm test_paper_follow test_paper_progress test_watch_claims test_reap_detokenizer 均退出 0，54 项通过。以归档五方法快照 + v1 实测为测试输入，复核七列、点数、原机原卡续跑、缺尾批、关联摘要和权重漂移拒绝。git diff --check 与冻结运行时比较退出 0。下一步远端只读验证与上线。

- 36/10 上线验收。代码提交 `0e5b41e4656ab1ce332a195c43f8c7c314b22db9` 经 loopspec-test 推送并在三机共享的运维仓库 git pull --ff-only，退出 0。冻结工作树仍为 `f4df24412d13df3fed18efb5ce4325cfb342a71f`。A12 使用原 venv 在 CUDA_VISIBLE_DEVICES 为空时运行 paper_progress.py 只读模式、校验 approval.json 及所有关联结果，退出 0。原 22 个组、44 条 full 与 16 条 tail 的 v1 每个字段均与归档 CSV 相同，逐组核验原五项 result.json SHA256、同卡 AR、LCS 及服务证据。按 jobs(True) 顺序取 22 组的原五项及 v1 两个 result.json 的 (NFS 绝对路径, 文件 SHA256) 列表，Python repr 的 SHA256 为 `38c6c49b7cbe199b7cc15449c09c6062165049f3348a8e410d850fc73db05bbb`。不回填或重写旧 JSON。
- 14:56 仅轮换本任务无 GPU、无子进程的 A12 CPU 汇总，进程 2885209 持有发布锁。三机 NFS 均为 s1-ib:/data_raid5/NFS/home。四个接续进程 A10 0–3 / 4–7、A12、A13 分别为 3491673、3491725、2885667、444487，逐机现场核对原判空、v1 guard、reap、release 及 pmon 均通过。只消费活动控制器的近期配对证据及原 UUID 租约，不改原调度器、无权抢占外部任务。原五方法已完成时只测两项，任一方法有 done.json 则只读校验。
- 14:57 首次七项快照 59/120 组、393/720 点，464 行已结算结果、529 行方法进度。NFS 对所有已结算行复算同卡倍率及输入一致性，退出 0。Ouro-1.4B-Thinking 已结算 23/30 组，FG Fixed、FG Cost、LCSH、LCS 分别在 9、9、3、2 组最快。新增 MATH-500 B=1 Greedy 复用 A10 GPU-28724466 前五项，AR 88.75、Pure DFlash2 182.16、LCSH 264.68 tok/s，最快 FG Fixed 296.33 tok/s，3.34×。余 7 组按七方法继续。历史 660 点快照作为并表前记录保留。

### Stage 2 主表快照，12 月 15 日 14:57:16 北京时间

- 已完成 59/120 组，38 组执行中或等待原卡，2 组处于中断状态，21 组待领取。共 393/720 个完整方法点，包含结算组的 353 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 23/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 46/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3943 次，竞争告警 2538 次，自动恢复 2212 次。A10 绑定 65 组，结算 53 组，累计派发 149 次，竞争告警 21 次，自动恢复 18 次。
- 新结算组按同卡整批吞吐比较。Huginn-3.5B MATH-500 B=4 greedy（a10 · 148b5edb）最快 LCS 128.31 tok/s，2.59×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `25eefc1670252c85ba186d634c8d3a3240ded6b16157e89aa934c8a8e896107e`，summary.csv `a6c744c0e2379b8374cbd8eb4c71db3c493e25e40cfea0211695a2e9c22e814c`，completed-methods.csv `8f96b95f358b3499cae229c7aff89541b072626d5c3e4d91745aa30ccabd7d14`。

### Stage 2 主表快照，12 月 15 日 14:58:19 北京时间

- 已完成 59/120 组，38 组执行中或等待原卡，2 组处于中断状态，21 组待领取。共 395/720 个完整方法点，包含结算组的 353 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 23/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 46/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3943 次，竞争告警 2538 次，自动恢复 2212 次。A10 绑定 65 组，结算 53 组，累计派发 149 次，竞争告警 21 次，自动恢复 18 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `25eefc1670252c85ba186d634c8d3a3240ded6b16157e89aa934c8a8e896107e`，summary.csv `a6c744c0e2379b8374cbd8eb4c71db3c493e25e40cfea0211695a2e9c22e814c`，completed-methods.csv `8e0d7d1ca4b43ee3f1f32bc5ce176c8bdeb7849b22a51542e623bccc28ac37d3`。

### Stage 2 主表快照，12 月 15 日 14:59:13 北京时间

- 已完成 60/120 组，38 组执行中或等待原卡，2 组处于中断状态，20 组待领取。共 396/720 个完整方法点，包含结算组的 358 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 23/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 46/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3943 次，竞争告警 2538 次，自动恢复 2212 次。A10 绑定 66 组，结算 54 组，累计派发 150 次，竞争告警 21 次，自动恢复 18 次。
- 新结算组按同卡整批吞吐比较。Raven-Llama-3.2 MATH-500 B=4 sampling（a10 · 82009e07）最快 LCS 357.44 tok/s，2.84×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `65808772b9feb53aabccac5b3b5fe01fd0364ff9ff229aa88313df4e6888544b`，summary.csv `58e29b3abec6fb071e24401cb3a2717b9cea175a20b49871b627a2d1b19b8e5b`，completed-methods.csv `583188500ef46bef0160e5b2b7ca9aa1af42eb4912254b107ab09d7e692659ce`。

### Stage 2 运维 37/10，2026-12-15 15:01 北京时间，双机旧汇总器兼容

1. 目的。保护 A13 GSM8K Greedy 等原绑定组的自动接续。A12 在冻结树操纵只读测试，禁用两处写入口后调用旧 report._aggregate，复现 report.py 第 568 行 Hardware provenance missing，探针退出 0。旧双机执行器会在原组 result.json 正确完成后因汇总拒绝 A10 而另写 failed.json。目前没有双标记组。
2. 步骤。只在 CPU 发布者中处理这一种冻结栈，锁定且核对原始组。所有原始批次重新只读归约匹配、计数与设备一致时，将该条汇总错误作为有摘要的历史失败记录保留。拒绝漏批、真实运行错误和活动租约。不执行任何 GPU 重试。
3. 范围。paper_progress.py、report.py 和 test_paper_progress.py，运维记录及汇总快照。无调度器、GPU 服务、Stage 1 或冻结源码修改。
4. 标准。仅 A12/A13 原版汇总器对 A10 的识别错误可以恢复，五项源结果不变，后两项仍走同卡调度。0.88 OOM 点、其他失败和未知目录保持原样。
5. 风险。结果先于失败标记落盘、跨机并发、误把算法失败当作汇总异常。通过限定精确调用链、原组锁、设备与 SHA、full/tail 重新归约、复读标记和失败归档防止误判。
6. 验证。离线单测覆盖原始结果不变、锁占用、错设备、错误类型、原始计量漂移，ruff、compileall、Git 冻结 diff。通过 X5 检查三机原保护与 CPU 汇总，核对七项账本和两处 OOM，无真实失败则仅报告模拟覆盖。

- 37/10 本地 55 项单测及 ruff、compileall、git diff --check、冻结运行时 diff 均退出 0。旧报表异常为只读复现，接续逻辑仅在隔离临时目录模拟成功，覆盖假栈、错卡、OOM、活跃组锁和重新归约差异。实际双标记组当前为 0。

### Stage 2 主表快照，12 月 15 日 15:03:01 北京时间

- 已完成 60/120 组，38 组执行中或等待原卡，2 组处于中断状态，20 组待领取。共 398/720 个完整方法点，包含结算组的 358 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 23/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 46/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3943 次，竞争告警 2538 次，自动恢复 2212 次。A10 绑定 66 组，结算 54 组，累计派发 150 次，竞争告警 21 次，自动恢复 18 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `65808772b9feb53aabccac5b3b5fe01fd0364ff9ff229aa88313df4e6888544b`，summary.csv `58e29b3abec6fb071e24401cb3a2717b9cea175a20b49871b627a2d1b19b8e5b`，completed-methods.csv `ccc42a3cb2d05c8a666d1e31754f58cd2b3f7c570cf13f6b47ad98333342894b`。

- 37/10 部署完成。提交 `57d9822a5f5f763b2b3a11cccbddd0ca29812643` 的 commit、push、ls-remote、共享运维树 pull --ff-only、与 f4df24412 的 python/sglang 比较均退出 0。A12 原 venv 上执行 python -m unittest test_paper_progress test_paper_ouro14，13 项通过，退出 0。15:02 在原 CPU 汇总休眠且无子进程、无 GPU 后，仅轮换该进程至 2894185。15:03 新版首次发布 60 组、398/720 点，三机四个原卡接续进程及其保护进程全部通过复检。原两项 OOM 均保留，无未知 GPU 或进程操作。下一步持续同卡派工及核对七项结算。

### Stage 2 主表快照，12 月 15 日 15:05:05 北京时间

- 已完成 61/120 组，37 组执行中或等待原卡，2 组处于中断状态，20 组待领取。共 399/720 个完整方法点，包含结算组的 363 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 23/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 46/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3943 次，竞争告警 2538 次，自动恢复 2212 次。A10 绑定 66 组，结算 55 组，累计派发 151 次，竞争告警 21 次，自动恢复 18 次。
- 新结算组按同卡整批吞吐比较。Huginn-3.5B HumanEval B=2 sampling（a10 · 575dd5f1）最快 LCS 62.84 tok/s，2.87×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `8c372e88121f9526eb693ce6f42631d928e2dfb0bb516fe4c55242825a00eaef`，summary.csv `d091cb74d3fe64eed0ba4d2cb2fc455e0e3854eb1f1b6bef79ccc5ee3af6d166`，completed-methods.csv `7b55ab25c5c74d54b478692587c2e2fd5fbb25d1190ac58e89b41a91851fbc17`。

### Stage 2 主表快照，12 月 15 日 15:10:13 北京时间

- 已完成 61/120 组，38 组执行中或等待原卡，2 组处于中断状态，19 组待领取。共 402/720 个完整方法点，包含结算组的 363 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 23/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 46/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3943 次，竞争告警 2538 次，自动恢复 2212 次。A10 绑定 67 组，结算 55 组，累计派发 152 次，竞争告警 21 次，自动恢复 18 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `3b768fb80562451fa81867ea4ba0abe63b5261f4683575a8c849a1f67122aef7`，summary.csv `d091cb74d3fe64eed0ba4d2cb2fc455e0e3854eb1f1b6bef79ccc5ee3af6d166`，completed-methods.csv `3d3f86380f7f0dba0061d91c816b4357c10e40de16d92afcf662b9b203ca6739`。

### Stage 2 主表快照，12 月 15 日 15:11:15 北京时间

- 已完成 61/120 组，38 组执行中或等待原卡，2 组处于中断状态，19 组待领取。共 403/720 个完整方法点，包含结算组的 363 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 23/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 46/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3943 次，竞争告警 2538 次，自动恢复 2212 次。A10 绑定 67 组，结算 55 组，累计派发 152 次，竞争告警 21 次，自动恢复 18 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `3b768fb80562451fa81867ea4ba0abe63b5261f4683575a8c849a1f67122aef7`，summary.csv `d091cb74d3fe64eed0ba4d2cb2fc455e0e3854eb1f1b6bef79ccc5ee3af6d166`，completed-methods.csv `f2b7d60f8fbc42e58157c33d6c2a750f7d3c2665e16adaad34e81ec14e08bab4`。

### Stage 2 主表快照，12 月 15 日 15:14:23 北京时间

- 已完成 61/120 组，38 组执行中或等待原卡，2 组处于中断状态，19 组待领取。共 404/720 个完整方法点，包含结算组的 363 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 23/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 46/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3943 次，竞争告警 2538 次，自动恢复 2212 次。A10 绑定 67 组，结算 55 组，累计派发 152 次，竞争告警 21 次，自动恢复 18 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `3b768fb80562451fa81867ea4ba0abe63b5261f4683575a8c849a1f67122aef7`，summary.csv `d091cb74d3fe64eed0ba4d2cb2fc455e0e3854eb1f1b6bef79ccc5ee3af6d166`，completed-methods.csv `69c574660040fd2a310a709d5d6fc358a60c66fff7b3af0128edaf883edd57a2`。

### Stage 2 主表快照，12 月 15 日 15:15:25 北京时间

- 已完成 61/120 组，38 组执行中或等待原卡，2 组处于中断状态，19 组待领取。共 405/720 个完整方法点，包含结算组的 363 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 23/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 46/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3943 次，竞争告警 2538 次，自动恢复 2212 次。A10 绑定 67 组，结算 55 组，累计派发 152 次，竞争告警 21 次，自动恢复 18 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `3b768fb80562451fa81867ea4ba0abe63b5261f4683575a8c849a1f67122aef7`，summary.csv `d091cb74d3fe64eed0ba4d2cb2fc455e0e3854eb1f1b6bef79ccc5ee3af6d166`，completed-methods.csv `fefede843871bd32840b74ddda5d10faa4d0ddb1d49536560900a90a85c7a207`。

### Stage 2 主表快照，12 月 15 日 15:19:34 北京时间

- 已完成 61/120 组，38 组执行中或等待原卡，2 组处于中断状态，19 组待领取。共 407/720 个完整方法点，包含结算组的 363 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 23/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 47/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3943 次，竞争告警 2538 次，自动恢复 2212 次。A10 绑定 67 组，结算 55 组，累计派发 153 次，竞争告警 21 次，自动恢复 18 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `3b768fb80562451fa81867ea4ba0abe63b5261f4683575a8c849a1f67122aef7`，summary.csv `d091cb74d3fe64eed0ba4d2cb2fc455e0e3854eb1f1b6bef79ccc5ee3af6d166`，completed-methods.csv `26a9795893014f16bcf23763e03ab41a1b7bce39dec6840110227ed87a12d9c8`。

### Stage 2 主表快照，12 月 15 日 15:20:37 北京时间

- 已完成 61/120 组，38 组执行中或等待原卡，2 组处于中断状态，19 组待领取。共 408/720 个完整方法点，包含结算组的 363 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 23/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 47/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3943 次，竞争告警 2538 次，自动恢复 2212 次。A10 绑定 67 组，结算 55 组，累计派发 153 次，竞争告警 21 次，自动恢复 18 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `3b768fb80562451fa81867ea4ba0abe63b5261f4683575a8c849a1f67122aef7`，summary.csv `d091cb74d3fe64eed0ba4d2cb2fc455e0e3854eb1f1b6bef79ccc5ee3af6d166`，completed-methods.csv `580bf51aaa7818ccde74eb2046f9c443450ba0c57822699d89d0bd103029b17b`。

### Stage 2 主表快照，12 月 15 日 15:21:39 北京时间

- 已完成 61/120 组，38 组执行中或等待原卡，2 组处于中断状态，19 组待领取。共 409/720 个完整方法点，包含结算组的 363 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 23/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 47/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3943 次，竞争告警 2538 次，自动恢复 2212 次。A10 绑定 67 组，结算 55 组，累计派发 153 次，竞争告警 21 次，自动恢复 18 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `3b768fb80562451fa81867ea4ba0abe63b5261f4683575a8c849a1f67122aef7`，summary.csv `d091cb74d3fe64eed0ba4d2cb2fc455e0e3854eb1f1b6bef79ccc5ee3af6d166`，completed-methods.csv `a5c09d5329c8d2c6e17a1cf7648969f503c4031ac2c83c2c4bce0d60a331e238`。

### Stage 2 主表快照，12 月 15 日 15:24:47 北京时间

- 已完成 61/120 组，38 组执行中或等待原卡，2 组处于中断状态，19 组待领取。共 410/720 个完整方法点，包含结算组的 363 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 23/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 47/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3943 次，竞争告警 2538 次，自动恢复 2212 次。A10 绑定 67 组，结算 55 组，累计派发 153 次，竞争告警 21 次，自动恢复 18 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `3b768fb80562451fa81867ea4ba0abe63b5261f4683575a8c849a1f67122aef7`，summary.csv `d091cb74d3fe64eed0ba4d2cb2fc455e0e3854eb1f1b6bef79ccc5ee3af6d166`，completed-methods.csv `bc33b15b66b832e67f36894436c9f8c2fdd32aa4b6d58aacbf40d5fdb1a34626`。

### Stage 2 主表快照，12 月 15 日 15:25:39 北京时间

- 已完成 62/120 组，37 组执行中或等待原卡，2 组处于中断状态，19 组待领取。共 412/720 个完整方法点，包含结算组的 368 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 23/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 47/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3943 次，竞争告警 2538 次，自动恢复 2212 次。A10 绑定 67 组，结算 56 组，累计派发 154 次，竞争告警 21 次，自动恢复 18 次。
- 新结算组按同卡整批吞吐比较。Raven-Llama-3.2 MATH-500 B=1 greedy（a10 · 7d4b6573）最快 LCS 169.17 tok/s，4.59×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `881a24833dbef812effdeb207ae15d2df5742dd316f973008cbeeb0b5f5c1774`，summary.csv `21b377b8fe835173a7060ac0311cbad0e1a0c376d1f83bb982d5a0bbba47bdaf`，completed-methods.csv `24d741eae0df5d1a27301c44c62eef291a0b9d078467f86ab0b03fa86c789de0`。

### Stage 2 主表快照，12 月 15 日 15:26:41 北京时间

- 已完成 62/120 组，37 组执行中或等待原卡，2 组处于中断状态，19 组待领取。共 413/720 个完整方法点，包含结算组的 368 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 23/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 47/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3943 次，竞争告警 2538 次，自动恢复 2212 次。A10 绑定 67 组，结算 56 组，累计派发 154 次，竞争告警 21 次，自动恢复 18 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `881a24833dbef812effdeb207ae15d2df5742dd316f973008cbeeb0b5f5c1774`，summary.csv `21b377b8fe835173a7060ac0311cbad0e1a0c376d1f83bb982d5a0bbba47bdaf`，completed-methods.csv `00a74fd2a9ca85617f208ca7c2328f532f956978fe98e5da2d6b4d5a0696e476`。

### Stage 2 主表快照，12 月 15 日 15:27:44 北京时间

- 已完成 63/120 组，36 组执行中或等待原卡，2 组处于中断状态，19 组待领取。共 415/720 个完整方法点，包含结算组的 375 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 24/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 48/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3943 次，竞争告警 2538 次，自动恢复 2212 次。A10 绑定 67 组，结算 57 组，累计派发 155 次，竞争告警 21 次，自动恢复 18 次。
- 新结算组按同卡整批吞吐比较。Ouro-1.4B-Thinking MBPP B=1 sampling（a10 · 70c9272b）最快 FG Fixed 204.89 tok/s，2.34×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `e1d8eaaef60a20a58055e1a5befe97a6419aaf776b7ed7a09cfcdcc7934e27c3`，summary.csv `10f3dcde1b33adec6f78f1ad64a79f0936f7159a040bfea2ae5d629c9f07298c`，completed-methods.csv `b32752b68ba977842acfbc661fb05ea53f589931c2a650a9a4f4324296d4e4af`。

### Stage 2 主表快照，12 月 15 日 15:31:53 北京时间

- 已完成 63/120 组，36 组执行中或等待原卡，2 组处于中断状态，19 组待领取。共 416/720 个完整方法点，包含结算组的 375 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 24/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 48/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3943 次，竞争告警 2538 次，自动恢复 2212 次。A10 绑定 67 组，结算 57 组，累计派发 155 次，竞争告警 21 次，自动恢复 18 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `e1d8eaaef60a20a58055e1a5befe97a6419aaf776b7ed7a09cfcdcc7934e27c3`，summary.csv `10f3dcde1b33adec6f78f1ad64a79f0936f7159a040bfea2ae5d629c9f07298c`，completed-methods.csv `7fe31c4d301c8abc71ff252d1c222c67c4d6bd58347f083cb620f5b295b8c950`。

### Stage 2 主表快照，12 月 15 日 15:32:56 北京时间

- 已完成 64/120 组，36 组执行中或等待原卡，2 组处于中断状态，18 组待领取。共 418/720 个完整方法点，包含结算组的 380 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 24/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 48/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3943 次，竞争告警 2538 次，自动恢复 2212 次。A10 绑定 68 组，结算 58 组，累计派发 156 次，竞争告警 21 次，自动恢复 18 次。
- 新结算组按同卡整批吞吐比较。Raven-Llama-3.2 HumanEval B=1 sampling（a10 · 82009e07）最快 LCS 138.88 tok/s，3.81×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `677f879c68b793143a206f41ff2bd55d1f5ac6a76084d5084b10e00d361c359a`，summary.csv `6030b878d1793c519605b685d60d76e4910e7b7ab82747b9bee10928bdcf916e`，completed-methods.csv `da46de2e3c2aa13b364852bf3e481f66336dfe87e5a3c7d5421c931a601f317f`。

### Stage 2 主表快照，12 月 15 日 15:33:59 北京时间

- 已完成 64/120 组，36 组执行中或等待原卡，2 组处于中断状态，18 组待领取。共 419/720 个完整方法点，包含结算组的 380 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 24/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 48/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3943 次，竞争告警 2538 次，自动恢复 2212 次。A10 绑定 68 组，结算 58 组，累计派发 156 次，竞争告警 21 次，自动恢复 18 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `677f879c68b793143a206f41ff2bd55d1f5ac6a76084d5084b10e00d361c359a`，summary.csv `6030b878d1793c519605b685d60d76e4910e7b7ab82747b9bee10928bdcf916e`，completed-methods.csv `db7146e7ef148b752fca676b8280c673489d8fbc9e7b47596bb4d83731352244`。

### Stage 2 主表快照，12 月 15 日 15:38:07 北京时间

- 已完成 64/120 组，35 组执行中或等待原卡，3 组处于中断状态，18 组待领取。共 420/720 个完整方法点，包含结算组的 380 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 24/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 48/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3946 次，竞争告警 2539 次，自动恢复 2212 次。A10 绑定 68 组，结算 58 组，累计派发 156 次，竞争告警 21 次，自动恢复 18 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `9fc89a0f20c76be907bdca6753a6835d26640d1ea03e4cbd4639986f3ecf394b`，summary.csv `6030b878d1793c519605b685d60d76e4910e7b7ab82747b9bee10928bdcf916e`，completed-methods.csv `bf8fa14e7018437dec541ccd5999e50e482ef836c13fec20311a00d6cb6a3181`。

### Stage 2 主表快照，12 月 15 日 15:39:10 北京时间

- 已完成 64/120 组，36 组执行中或等待原卡，2 组处于中断状态，18 组待领取。共 421/720 个完整方法点，包含结算组的 380 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 24/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 48/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3946 次，竞争告警 2539 次，自动恢复 2213 次。A10 绑定 68 组，结算 58 组，累计派发 156 次，竞争告警 21 次，自动恢复 18 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `677f879c68b793143a206f41ff2bd55d1f5ac6a76084d5084b10e00d361c359a`，summary.csv `6030b878d1793c519605b685d60d76e4910e7b7ab82747b9bee10928bdcf916e`，completed-methods.csv `946a3e85cc2ec2630d2733839245e1ae63d3a06bd76ad69a915f272dfda41890`。

### Stage 2 主表快照，12 月 15 日 15:40:12 北京时间

- 已完成 64/120 组，36 组执行中或等待原卡，2 组处于中断状态，18 组待领取。共 423/720 个完整方法点，包含结算组的 380 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 24/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 48/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3946 次，竞争告警 2539 次，自动恢复 2213 次。A10 绑定 68 组，结算 58 组，累计派发 156 次，竞争告警 21 次，自动恢复 18 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `677f879c68b793143a206f41ff2bd55d1f5ac6a76084d5084b10e00d361c359a`，summary.csv `6030b878d1793c519605b685d60d76e4910e7b7ab82747b9bee10928bdcf916e`，completed-methods.csv `972be34d0533f5fa34afe25e5264d3bbfcbf6305e92ed04c132b135b390bede4`。

### Stage 2 主表快照，12 月 15 日 15:41:14 北京时间

- 已完成 64/120 组，36 组执行中或等待原卡，2 组处于中断状态，18 组待领取。共 424/720 个完整方法点，包含结算组的 380 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 24/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 48/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3946 次，竞争告警 2539 次，自动恢复 2213 次。A10 绑定 68 组，结算 58 组，累计派发 156 次，竞争告警 21 次，自动恢复 18 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `677f879c68b793143a206f41ff2bd55d1f5ac6a76084d5084b10e00d361c359a`，summary.csv `6030b878d1793c519605b685d60d76e4910e7b7ab82747b9bee10928bdcf916e`，completed-methods.csv `6b72abbc1c759ada1b089316ecb0d51fc036e2abd3e807ac047a9a3445869c8b`。

### Stage 2 主表快照，12 月 15 日 15:42:17 北京时间

- 已完成 64/120 组，36 组执行中或等待原卡，2 组处于中断状态，18 组待领取。共 425/720 个完整方法点，包含结算组的 380 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 24/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 48/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3947 次，竞争告警 2540 次，自动恢复 2213 次。A10 绑定 68 组，结算 58 组，累计派发 156 次，竞争告警 21 次，自动恢复 18 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `677f879c68b793143a206f41ff2bd55d1f5ac6a76084d5084b10e00d361c359a`，summary.csv `6030b878d1793c519605b685d60d76e4910e7b7ab82747b9bee10928bdcf916e`，completed-methods.csv `66c3881be293a0013fb697e4bfea69efc2d6affbbf8e4500394ef0ea5d7fdc2d`。

### Stage 2 主表快照，12 月 15 日 15:48:30 北京时间

- 已完成 64/120 组，36 组执行中或等待原卡，2 组处于中断状态，18 组待领取。共 426/720 个完整方法点，包含结算组的 380 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 24/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 49/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3958 次，竞争告警 2543 次，自动恢复 2217 次。A10 绑定 68 组，结算 58 组，累计派发 157 次，竞争告警 21 次，自动恢复 18 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `677f879c68b793143a206f41ff2bd55d1f5ac6a76084d5084b10e00d361c359a`，summary.csv `6030b878d1793c519605b685d60d76e4910e7b7ab82747b9bee10928bdcf916e`，completed-methods.csv `caa1859e22296a0857ecd9e716953fa235a0d760d6c2d98f133118ff842537b6`。

### Stage 2 主表快照，12 月 15 日 15:49:32 北京时间

- 已完成 65/120 组，35 组执行中或等待原卡，3 组处于中断状态，17 组待领取。共 428/720 个完整方法点，包含结算组的 385 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 24/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 49/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3962 次，竞争告警 2544 次，自动恢复 2217 次。A10 绑定 69 组，结算 59 组，累计派发 158 次，竞争告警 21 次，自动恢复 18 次。
- 新结算组按同卡整批吞吐比较。Raven-Llama-3.2 MATH-500 B=2 greedy（a10 · 7d4b6573）最快 LCS 286.85 tok/s，4.40×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `0b7284dfa00a098b659d32b41ddf6899ffd699a3f18b412de0ae2419b23ae0bb`，summary.csv `92fa398ec446a2f980c8c89b90909a0a986a15e5b659fef98a358a918794994a`，completed-methods.csv `e279dffe61fbddb6c519710ffb6c8769a08bac4e6e7461d39a934afae94ca103`。

### Stage 2 主表快照，12 月 15 日 15:50:34 北京时间

- 已完成 65/120 组，36 组执行中或等待原卡，2 组处于中断状态，17 组待领取。共 429/720 个完整方法点，包含结算组的 385 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 24/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 49/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3962 次，竞争告警 2544 次，自动恢复 2218 次。A10 绑定 69 组，结算 59 组，累计派发 158 次，竞争告警 21 次，自动恢复 18 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `fadc6526e4a30bcf0d8bd4553966db97b4ef48b8c92fd0f1f13e010e1a99adf2`，summary.csv `92fa398ec446a2f980c8c89b90909a0a986a15e5b659fef98a358a918794994a`，completed-methods.csv `633c3c20ff79d58141b7c8c6ffd2d0d79ba849753f33bc5aedf8b7a803fab6b2`。

### Stage 2 主表快照，12 月 15 日 15:51:36 北京时间

- 已完成 65/120 组，36 组执行中或等待原卡，2 组处于中断状态，17 组待领取。共 431/720 个完整方法点，包含结算组的 385 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 24/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 49/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3966 次，竞争告警 2545 次，自动恢复 2219 次。A10 绑定 69 组，结算 59 组，累计派发 158 次，竞争告警 21 次，自动恢复 18 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `fadc6526e4a30bcf0d8bd4553966db97b4ef48b8c92fd0f1f13e010e1a99adf2`，summary.csv `92fa398ec446a2f980c8c89b90909a0a986a15e5b659fef98a358a918794994a`，completed-methods.csv `ad8b360c00b5bc7b599d07a0399dff233bfa9f3205a3a23c232d4aa08a8ec7e7`。

### Stage 2 主表快照，12 月 15 日 15:54:43 北京时间

- 已完成 66/120 组，36 组执行中或等待原卡，2 组处于中断状态，16 组待领取。共 432/720 个完整方法点，包含结算组的 392 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 25/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 50/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3974 次，竞争告警 2546 次，自动恢复 2220 次。A10 绑定 70 组，结算 60 组，累计派发 159 次，竞争告警 21 次，自动恢复 18 次。
- 新结算组按同卡整批吞吐比较。Ouro-1.4B-Thinking MBPP B=1 greedy（a10 · 28724466）最快 LCSH 239.31 tok/s，2.68×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `bf6e782ac3ce4398cb3ea2ad1083ac46a9e20900a72367547463940b599863a2`，summary.csv `728978a398ba007d37d10e838866c546505753327a8245aa5a0539b251a88823`，completed-methods.csv `e6fa2f57746eebf419247b56d1df1c97459f913a77a37730044f8830b12ba8f3`。

### Stage 2 主表快照，12 月 15 日 15:55:45 北京时间

- 已完成 66/120 组，36 组执行中或等待原卡，2 组处于中断状态，16 组待领取。共 433/720 个完整方法点，包含结算组的 392 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 25/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 50/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3977 次，竞争告警 2547 次，自动恢复 2221 次。A10 绑定 70 组，结算 60 组，累计派发 159 次，竞争告警 21 次，自动恢复 18 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `bf6e782ac3ce4398cb3ea2ad1083ac46a9e20900a72367547463940b599863a2`，summary.csv `728978a398ba007d37d10e838866c546505753327a8245aa5a0539b251a88823`，completed-methods.csv `63755126b2577e73f46dd5bb7a89efce80c6700bfa38d1ce0263f4a56c392691`。

### Stage 2 主表快照，12 月 15 日 15:58:51 北京时间

- 已完成 66/120 组，36 组执行中或等待原卡，2 组处于中断状态，16 组待领取。共 434/720 个完整方法点，包含结算组的 392 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 25/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 50/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3979 次，竞争告警 2548 次，自动恢复 2222 次。A10 绑定 70 组，结算 60 组，累计派发 159 次，竞争告警 21 次，自动恢复 18 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `bf6e782ac3ce4398cb3ea2ad1083ac46a9e20900a72367547463940b599863a2`，summary.csv `728978a398ba007d37d10e838866c546505753327a8245aa5a0539b251a88823`，completed-methods.csv `0a384464653c1f12f71888d81ea0c8004b4fa295f28473272e76cd1abe99a51e`。

### Stage 2 主表快照，12 月 15 日 15:59:53 北京时间

- 已完成 67/120 组，36 组执行中或等待原卡，2 组处于中断状态，15 组待领取。共 436/720 个完整方法点，包含结算组的 397 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 25/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 50/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3979 次，竞争告警 2548 次，自动恢复 2222 次。A10 绑定 71 组，结算 61 组，累计派发 160 次，竞争告警 21 次，自动恢复 18 次。
- 新结算组按同卡整批吞吐比较。Huginn-3.5B HumanEval B=1 sampling（a10 · 575dd5f1）最快 LCS 42.03 tok/s，3.16×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `62cc8aa6c6e6d7b8aef02fa50ac6434fc20f13058ca7a21ae288ff7a205fe3e3`，summary.csv `cf20cfd8c64de2b09cb6334121f3f707ecffac6a0555a1469144d3a763fe5635`，completed-methods.csv `9f69f454f562475ad2c43cc22c7f41098a78bfd081192e1bba0123498dbcfbc0`。

### Stage 2 主表快照，12 月 15 日 16:05:04 北京时间

- 已完成 67/120 组，36 组执行中或等待原卡，2 组处于中断状态，15 组待领取。共 437/720 个完整方法点，包含结算组的 397 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 25/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 50/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3984 次，竞争告警 2549 次，自动恢复 2223 次。A10 绑定 71 组，结算 61 组，累计派发 160 次，竞争告警 21 次，自动恢复 18 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `62cc8aa6c6e6d7b8aef02fa50ac6434fc20f13058ca7a21ae288ff7a205fe3e3`，summary.csv `cf20cfd8c64de2b09cb6334121f3f707ecffac6a0555a1469144d3a763fe5635`，completed-methods.csv `d207fcc4c48197a144a7cf3cf7108560c12fbded9df9b38b944b3bdaddd73702`。

### Stage 2 主表快照，12 月 15 日 16:05:22 北京时间

- 已完成 68/120 组，36 组执行中或等待原卡，2 组处于中断状态，14 组待领取。共 438/720 个完整方法点，包含结算组的 402 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 25/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 50/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3986 次，竞争告警 2549 次，自动恢复 2223 次。A10 绑定 72 组，结算 62 组，累计派发 161 次，竞争告警 21 次，自动恢复 18 次。
- 新结算组按同卡整批吞吐比较。Huginn-3.5B MATH-500 B=4 sampling（a10 · e6c98e24）最快 LCS 106.36 tok/s，2.20×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `d2a4f2514febaea2098c7e1e455a418b190ccfa1b035e74d09607ac2489e544d`，summary.csv `4bbf239fe49ac8031ba05ef59c01e06e3197a2fe93e3089492b186338db05edb`，completed-methods.csv `86a9c34c632e2906951a2f372657a91770c5c06b0220bef3f774d0c36c90f139`。

### Stage 2 主表快照，12 月 15 日 16:07:27 北京时间

- 已完成 68/120 组，36 组执行中或等待原卡，2 组处于中断状态，14 组待领取。共 440/720 个完整方法点，包含结算组的 402 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 25/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 50/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 3989 次，竞争告警 2550 次，自动恢复 2224 次。A10 绑定 72 组，结算 62 组，累计派发 161 次，竞争告警 21 次，自动恢复 18 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `d2a4f2514febaea2098c7e1e455a418b190ccfa1b035e74d09607ac2489e544d`，summary.csv `4bbf239fe49ac8031ba05ef59c01e06e3197a2fe93e3089492b186338db05edb`，completed-methods.csv `cdf16e6371c7509114dffe1c584d2e77d0fd8cefe1aa10c50bd078fa34cbda82`。

### Stage 2 主表快照，12 月 15 日 16:11:35 北京时间

- 已完成 68/120 组，36 组执行中或等待原卡，2 组处于中断状态，14 组待领取。共 441/720 个完整方法点，包含结算组的 402 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 25/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 50/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4001 次，竞争告警 2553 次，自动恢复 2227 次。A10 绑定 72 组，结算 62 组，累计派发 161 次，竞争告警 21 次，自动恢复 18 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `d2a4f2514febaea2098c7e1e455a418b190ccfa1b035e74d09607ac2489e544d`，summary.csv `4bbf239fe49ac8031ba05ef59c01e06e3197a2fe93e3089492b186338db05edb`，completed-methods.csv `a97d30880a80eff41511b81aa034c958539b1ed8bc6f544427199f1758b67b34`。

### Stage 2 主表快照，12 月 15 日 16:14:42 北京时间

- 已完成 68/120 组，36 组执行中或等待原卡，2 组处于中断状态，14 组待领取。共 442/720 个完整方法点，包含结算组的 402 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 25/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 50/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4014 次，竞争告警 2554 次，自动恢复 2228 次。A10 绑定 72 组，结算 62 组，累计派发 161 次，竞争告警 21 次，自动恢复 18 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `d2a4f2514febaea2098c7e1e455a418b190ccfa1b035e74d09607ac2489e544d`，summary.csv `4bbf239fe49ac8031ba05ef59c01e06e3197a2fe93e3089492b186338db05edb`，completed-methods.csv `70b04b5845ab8d1452b6d4f561059efc2d20f0b6c4f17db26df73be0198b17fc`。

### Stage 2 主表快照，12 月 15 日 16:14:49 北京时间

- 已完成 69/120 组，35 组执行中或等待原卡，2 组处于中断状态，14 组待领取。共 442/720 个完整方法点，包含结算组的 407 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 25/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 50/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4015 次，竞争告警 2554 次，自动恢复 2228 次。A10 绑定 72 组，结算 63 组，累计派发 162 次，竞争告警 21 次，自动恢复 18 次。
- 新结算组按同卡整批吞吐比较。Huginn-3.5B MATH-500 B=2 greedy（a10 · cb6f61c7）最快 LCS 75.48 tok/s，2.99×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `3b20276c2e896c07b60865fec4ded1f6568f461cc69691fca584462e845de7c7`，summary.csv `cc2513f514217d386951f792d3213e7185368d53afa36af34396504f8ee91d97`，completed-methods.csv `70b04b5845ab8d1452b6d4f561059efc2d20f0b6c4f17db26df73be0198b17fc`。

### Stage 2 主表快照，12 月 15 日 16:15:51 北京时间

- 已完成 69/120 组，36 组执行中或等待原卡，2 组处于中断状态，13 组待领取。共 443/720 个完整方法点，包含结算组的 407 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 25/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 50/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4015 次，竞争告警 2555 次，自动恢复 2229 次。A10 绑定 73 组，结算 63 组，累计派发 162 次，竞争告警 21 次，自动恢复 18 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `68e3e00ea1b66fa430e7a281aa98b1ee0836ce70958670d596a3876e943cbcba`，summary.csv `cc2513f514217d386951f792d3213e7185368d53afa36af34396504f8ee91d97`，completed-methods.csv `67c521ea858dcfb4de617e79105fa5978926aa318cbce227140c54be5e7eaa77`。

### Stage 2 主表快照，12 月 15 日 16:20:00 北京时间

- 已完成 69/120 组，36 组执行中或等待原卡，2 组处于中断状态，13 组待领取。共 444/720 个完整方法点，包含结算组的 407 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 25/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 51/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4039 次，竞争告警 2560 次，自动恢复 2234 次。A10 绑定 73 组，结算 63 组，累计派发 163 次，竞争告警 21 次，自动恢复 18 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `68e3e00ea1b66fa430e7a281aa98b1ee0836ce70958670d596a3876e943cbcba`，summary.csv `cc2513f514217d386951f792d3213e7185368d53afa36af34396504f8ee91d97`，completed-methods.csv `d5b06bca0d0ff2af2addf0f7e8783615ffa20c4240def986ef636276f98da8bb`。

### Stage 2 主表快照，12 月 15 日 16:21:02 北京时间

- 已完成 69/120 组，36 组执行中或等待原卡，2 组处于中断状态，13 组待领取。共 445/720 个完整方法点，包含结算组的 407 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 25/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 51/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4040 次，竞争告警 2562 次，自动恢复 2236 次。A10 绑定 73 组，结算 63 组，累计派发 163 次，竞争告警 21 次，自动恢复 18 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `68e3e00ea1b66fa430e7a281aa98b1ee0836ce70958670d596a3876e943cbcba`，summary.csv `cc2513f514217d386951f792d3213e7185368d53afa36af34396504f8ee91d97`，completed-methods.csv `8cd714a50b5a7b9b64ff7f9a7e4368abdcecbfcbd31bf101138f9f5779e4efbe`。

### Stage 2 主表快照，12 月 15 日 16:26:13 北京时间

- 已完成 70/120 组，37 组执行中或等待原卡，2 组处于中断状态，11 组待领取。共 446/720 个完整方法点，包含结算组的 412 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 25/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 51/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4066 次，竞争告警 2570 次，自动恢复 2244 次。A10 绑定 75 组，结算 64 组，累计派发 165 次，竞争告警 23 次，自动恢复 20 次。
- 新结算组按同卡整批吞吐比较。Raven-Llama-3.2 MATH-500 B=2 sampling（a10 · 82009e07）最快 LCS 218.37 tok/s，3.27×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `7156a2d41f9bef452c2e42f000ed722002a2c4111893b26b2ecc840e2bea24a2`，summary.csv `3e23fe87521a90fd60c109a89ce6be74913e0e9ec1c07043514866da9472f90c`，completed-methods.csv `0646985807b64dcc1b33d3534ba6b189983b8e6ae45c4982d0e16d5729f429cf`。

### Stage 2 主表快照，12 月 15 日 16:27:27 北京时间

- 已完成 71/120 组，36 组执行中或等待原卡，3 组处于中断状态，10 组待领取。共 447/720 个完整方法点，包含结算组的 419 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 26/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 52/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4068 次，竞争告警 2571 次，自动恢复 2244 次。A10 绑定 76 组，结算 65 组，累计派发 166 次，竞争告警 24 次，自动恢复 21 次。
- 新结算组按同卡整批吞吐比较。Ouro-1.4B-Thinking MATH-500 B=1 sampling（a10 · 70c9272b）最快 FG Fixed 270.97 tok/s，3.11×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `52343591634d66bce325c3a526285c2a3400f32e936db8842da6d8455d3e5d52`，summary.csv `f06c346540d2c841a7f2709fcb56667f634b06b49dc5c7b5862d353392384e6d`，completed-methods.csv `296ca004990ac40a6df942e12390cd72dfcb7d68cab4691ec5a930d400f3a6a1`。

### Stage 2 主表快照，12 月 15 日 16:32:38 北京时间

- 已完成 71/120 组，37 组执行中或等待原卡，2 组处于中断状态，10 组待领取。共 448/720 个完整方法点，包含结算组的 419 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 26/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 52/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4080 次，竞争告警 2575 次，自动恢复 2249 次。A10 绑定 76 组，结算 65 组，累计派发 166 次，竞争告警 24 次，自动恢复 21 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `d847bd062c1df88bd2a0cf4e6a03927d759d5457bc1f37d516596ce9d0692468`，summary.csv `f06c346540d2c841a7f2709fcb56667f634b06b49dc5c7b5862d353392384e6d`，completed-methods.csv `f594b46548fe4a68e6da28e6f2061c7832bc801a17fbe395e176445acfc1018d`。

### Stage 2 主表快照，12 月 15 日 16:41:06 北京时间

- 已完成 71/120 组，37 组执行中或等待原卡，2 组处于中断状态，10 组待领取。共 451/720 个完整方法点，包含结算组的 419 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 26/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 52/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4081 次，竞争告警 2576 次，自动恢复 2250 次。A10 绑定 76 组，结算 65 组，累计派发 166 次，竞争告警 24 次，自动恢复 21 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `d847bd062c1df88bd2a0cf4e6a03927d759d5457bc1f37d516596ce9d0692468`，summary.csv `f06c346540d2c841a7f2709fcb56667f634b06b49dc5c7b5862d353392384e6d`，completed-methods.csv `758fe565e424bc3c0009af495109d8a08cf3c8fdfd2d19e10a291cde59fbc461`。

### Stage 2 主表快照，12 月 15 日 16:56:39 北京时间

- 已完成 71/120 组，37 组执行中或等待原卡，2 组处于中断状态，10 组待领取。共 452/720 个完整方法点，包含结算组的 419 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 26/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 52/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4085 次，竞争告警 2577 次，自动恢复 2251 次。A10 绑定 76 组，结算 65 组，累计派发 166 次，竞争告警 25 次，自动恢复 22 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `d847bd062c1df88bd2a0cf4e6a03927d759d5457bc1f37d516596ce9d0692468`，summary.csv `f06c346540d2c841a7f2709fcb56667f634b06b49dc5c7b5862d353392384e6d`，completed-methods.csv `0be66506d4f1cb0530419042173f39b3eb798fef3704cf715529e883be4569da`。

### Stage 2 主表快照，12 月 15 日 17:01:50 北京时间

- 已完成 71/120 组，37 组执行中或等待原卡，2 组处于中断状态，10 组待领取。共 453/720 个完整方法点，包含结算组的 419 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 26/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 52/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4085 次，竞争告警 2577 次，自动恢复 2251 次。A10 绑定 76 组，结算 65 组，累计派发 167 次，竞争告警 25 次，自动恢复 22 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `d847bd062c1df88bd2a0cf4e6a03927d759d5457bc1f37d516596ce9d0692468`，summary.csv `f06c346540d2c841a7f2709fcb56667f634b06b49dc5c7b5862d353392384e6d`，completed-methods.csv `a88ae30985a2fdfaf46ff172f1994cae8fb6ef6328e13976e63044d9c1452017`。

### Stage 2 主表快照，12 月 15 日 17:04:57 北京时间

- 已完成 71/120 组，37 组执行中或等待原卡，2 组处于中断状态，10 组待领取。共 454/720 个完整方法点，包含结算组的 419 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 26/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 52/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4085 次，竞争告警 2577 次，自动恢复 2251 次。A10 绑定 76 组，结算 65 组，累计派发 167 次，竞争告警 25 次，自动恢复 22 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `d847bd062c1df88bd2a0cf4e6a03927d759d5457bc1f37d516596ce9d0692468`，summary.csv `f06c346540d2c841a7f2709fcb56667f634b06b49dc5c7b5862d353392384e6d`，completed-methods.csv `ced1c4611cfcf6dcc01d00597983238598b3fc360dfff59384836721178f2454`。

### Stage 2 主表快照，12 月 15 日 17:09:07 北京时间

- 已完成 71/120 组，37 组执行中或等待原卡，2 组处于中断状态，10 组待领取。共 455/720 个完整方法点，包含结算组的 419 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 26/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 52/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4085 次，竞争告警 2577 次，自动恢复 2251 次。A10 绑定 76 组，结算 65 组，累计派发 169 次，竞争告警 27 次，自动恢复 24 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `d847bd062c1df88bd2a0cf4e6a03927d759d5457bc1f37d516596ce9d0692468`，summary.csv `f06c346540d2c841a7f2709fcb56667f634b06b49dc5c7b5862d353392384e6d`，completed-methods.csv `9d96b6a1f1a142c094634eac03dfad3d1dc97eadc334d593ece9e6210175a860`。

### Stage 2 主表快照，12 月 15 日 17:12:13 北京时间

- 已完成 72/120 组，37 组执行中或等待原卡，2 组处于中断状态，9 组待领取。共 456/720 个完整方法点，包含结算组的 424 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 26/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 52/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4085 次，竞争告警 2577 次，自动恢复 2251 次。A10 绑定 77 组，结算 66 组，累计派发 173 次，竞争告警 30 次，自动恢复 27 次。
- 新结算组按同卡整批吞吐比较。Raven-Llama-3.2 MBPP B=1 greedy（a10 · 7d4b6573）最快 LCS 163.63 tok/s，4.42×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `62e1792bd2b2f0644884b0c11aea52cbf7fd5073292a6598379e209dd21fa9d6`，summary.csv `977d24ac1a832b875dc6b1acffc489b724b5697ecb4b600c5bbd8d48eed28c24`，completed-methods.csv `baa26bad27e5777b04ee076a7e3d2930ee81880019cfb7f4a4e6646d9e761bbc`。

### Stage 2 主表快照，12 月 15 日 17:20:31 北京时间

- 已完成 72/120 组，37 组执行中或等待原卡，2 组处于中断状态，9 组待领取。共 457/720 个完整方法点，包含结算组的 424 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 26/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 52/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4085 次，竞争告警 2577 次，自动恢复 2251 次。A10 绑定 77 组，结算 66 组，累计派发 173 次，竞争告警 30 次，自动恢复 27 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `62e1792bd2b2f0644884b0c11aea52cbf7fd5073292a6598379e209dd21fa9d6`，summary.csv `977d24ac1a832b875dc6b1acffc489b724b5697ecb4b600c5bbd8d48eed28c24`，completed-methods.csv `d2aa4812634813fd227928ee2ae8f98508a83b052860c271179a9bcb141490d4`。

### Stage 2 主表快照，12 月 15 日 17:22:35 北京时间

- 已完成 72/120 组，37 组执行中或等待原卡，2 组处于中断状态，9 组待领取。共 458/720 个完整方法点，包含结算组的 424 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 26/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 52/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4085 次，竞争告警 2577 次，自动恢复 2251 次。A10 绑定 77 组，结算 66 组，累计派发 173 次，竞争告警 30 次，自动恢复 27 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `62e1792bd2b2f0644884b0c11aea52cbf7fd5073292a6598379e209dd21fa9d6`，summary.csv `977d24ac1a832b875dc6b1acffc489b724b5697ecb4b600c5bbd8d48eed28c24`，completed-methods.csv `5359d5dab6c6509f947d89befcfab979c6257a31e7f46dbedd50b0b9846c70cb`。

### Stage 2 主表快照，12 月 15 日 17:28:48 北京时间

- 已完成 72/120 组，37 组执行中或等待原卡，2 组处于中断状态，9 组待领取。共 459/720 个完整方法点，包含结算组的 424 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 26/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 52/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4085 次，竞争告警 2577 次，自动恢复 2251 次。A10 绑定 77 组，结算 66 组，累计派发 173 次，竞争告警 30 次，自动恢复 27 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `62e1792bd2b2f0644884b0c11aea52cbf7fd5073292a6598379e209dd21fa9d6`，summary.csv `977d24ac1a832b875dc6b1acffc489b724b5697ecb4b600c5bbd8d48eed28c24`，completed-methods.csv `a3bbc8cc2f93356ac587bc0ba7cb87e05a6da4d50c6a92adf708f0190d9d5c0c`。

### Stage 2 主表快照，12 月 15 日 17:32:56 北京时间

- 已完成 72/120 组，37 组执行中或等待原卡，2 组处于中断状态，9 组待领取。共 460/720 个完整方法点，包含结算组的 424 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 26/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 52/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4085 次，竞争告警 2577 次，自动恢复 2251 次。A10 绑定 77 组，结算 66 组，累计派发 173 次，竞争告警 30 次，自动恢复 27 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `62e1792bd2b2f0644884b0c11aea52cbf7fd5073292a6598379e209dd21fa9d6`，summary.csv `977d24ac1a832b875dc6b1acffc489b724b5697ecb4b600c5bbd8d48eed28c24`，completed-methods.csv `bb65ceed0b00b10eeffc5a6017fa3b718e1b702aecc051ab655c49a888823d6b`。

### Stage 2 主表快照，12 月 15 日 17:38:07 北京时间

- 已完成 72/120 组，37 组执行中或等待原卡，2 组处于中断状态，9 组待领取。共 461/720 个完整方法点，包含结算组的 424 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 26/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 52/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4085 次，竞争告警 2577 次，自动恢复 2251 次。A10 绑定 77 组，结算 66 组，累计派发 173 次，竞争告警 30 次，自动恢复 27 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `62e1792bd2b2f0644884b0c11aea52cbf7fd5073292a6598379e209dd21fa9d6`，summary.csv `977d24ac1a832b875dc6b1acffc489b724b5697ecb4b600c5bbd8d48eed28c24`，completed-methods.csv `73e83aff6ca1b2f35eda542882cf0209f8c40a23f048f1339df4b33ed1eb91d9`。

### Stage 2 主表快照，12 月 15 日 17:48:29 北京时间

- 已完成 72/120 组，37 组执行中或等待原卡，2 组处于中断状态，9 组待领取。共 462/720 个完整方法点，包含结算组的 424 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 26/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 52/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4085 次，竞争告警 2577 次，自动恢复 2251 次。A10 绑定 77 组，结算 66 组，累计派发 173 次，竞争告警 30 次，自动恢复 27 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `62e1792bd2b2f0644884b0c11aea52cbf7fd5073292a6598379e209dd21fa9d6`，summary.csv `977d24ac1a832b875dc6b1acffc489b724b5697ecb4b600c5bbd8d48eed28c24`，completed-methods.csv `46ac4272d456f6f776ed84155082eb445aa113aef381c79eddc807376ba99bc9`。

### Stage 2 主表快照，12 月 15 日 17:56:46 北京时间

- 已完成 72/120 组，37 组执行中或等待原卡，2 组处于中断状态，9 组待领取。共 463/720 个完整方法点，包含结算组的 424 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 26/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 52/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4087 次，竞争告警 2578 次，自动恢复 2252 次。A10 绑定 77 组，结算 66 组，累计派发 173 次，竞争告警 30 次，自动恢复 27 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `62e1792bd2b2f0644884b0c11aea52cbf7fd5073292a6598379e209dd21fa9d6`，summary.csv `977d24ac1a832b875dc6b1acffc489b724b5697ecb4b600c5bbd8d48eed28c24`，completed-methods.csv `4c6d3b1109e424c8959c976e6aabb77fdc3c27c136bf8d991221f2cfd05c17d1`。

### Stage 2 主表快照，12 月 15 日 17:58:51 北京时间

- 已完成 72/120 组，37 组执行中或等待原卡，2 组处于中断状态，9 组待领取。共 464/720 个完整方法点，包含结算组的 424 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 26/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 52/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4087 次，竞争告警 2578 次，自动恢复 2252 次。A10 绑定 77 组，结算 66 组，累计派发 173 次，竞争告警 30 次，自动恢复 27 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `62e1792bd2b2f0644884b0c11aea52cbf7fd5073292a6598379e209dd21fa9d6`，summary.csv `977d24ac1a832b875dc6b1acffc489b724b5697ecb4b600c5bbd8d48eed28c24`，completed-methods.csv `a4295a6ba59f4e8f91d54f4c733340afe93051dba990bec9d5515517490a4d6c`。

### Stage 2 主表快照，12 月 15 日 18:00:50 北京时间

- 已完成 73/120 组，36 组执行中或等待原卡，2 组处于中断状态，9 组待领取。共 465/720 个完整方法点，包含结算组的 429 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 26/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 52/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4087 次，竞争告警 2578 次，自动恢复 2252 次。A10 绑定 77 组，结算 67 组，累计派发 174 次，竞争告警 30 次，自动恢复 27 次。
- 新结算组按同卡整批吞吐比较。Huginn-3.5B MATH-500 B=1 greedy（a10 · 148b5edb）最快 LCS 45.03 tok/s，3.37×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `b584f4e77b09118e0d743505a425ad1328875955ca94ad5d44749af25d42d068`，summary.csv `a5b85c7c06d2f0f974c89f4892f2792c6949bfdef465fbc256c29fcbea3537a1`，completed-methods.csv `4982d75d3f44d712e236e43b22c38d6dcdc68a4c467b3db4210a195ddca777e0`。

### Stage 2 主表快照，12 月 15 日 18:09:06 北京时间

- 已完成 74/120 组，36 组执行中或等待原卡，3 组处于中断状态，7 组待领取。共 466/720 个完整方法点，包含结算组的 434 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 26/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 52/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4087 次，竞争告警 2578 次，自动恢复 2252 次。A10 绑定 79 组，结算 68 组，累计派发 176 次，竞争告警 32 次，自动恢复 28 次。
- 新结算组按同卡整批吞吐比较。Huginn-3.5B MATH-500 B=2 sampling（a10 · 575dd5f1）最快 LCS 64.18 tok/s，2.61×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `3505be9bb1a12a7df74b7bfe8f55f0895cd9e854e85e7987f801506464366d57`，summary.csv `879cd3b90d3a146cabd6d15ca6ed02a0d454c7e6b607158f66467fa7d627fc96`，completed-methods.csv `633aa42134edb25ee4e8df5394f3d52d977acbe8e6ed5db6fc90e5933f9073b1`。

### Stage 2 主表快照，12 月 15 日 18:20:30 北京时间

- 已完成 75/120 组，37 组执行中或等待原卡，2 组处于中断状态，6 组待领取。共 467/720 个完整方法点，包含结算组的 439 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 26/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 52/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4087 次，竞争告警 2578 次，自动恢复 2252 次。A10 绑定 80 组，结算 69 组，累计派发 178 次，竞争告警 32 次，自动恢复 29 次。
- 新结算组按同卡整批吞吐比较。Huginn-3.5B MBPP B=1 greedy（a10 · cb6f61c7）最快 LCS 43.75 tok/s，3.29×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `d975ceb50f8fa9335feccfb569500674f682175c2a7cf0b26657655a1fb534fa`，summary.csv `ab80d39bbe9606ac0dd883b22dce80f3dacf8a3911ac3eddd881d2ee8bcab7aa`，completed-methods.csv `8c9644d2bdff7c082677b7004c0120edfebb6eb8cb3d152acab924d5060384a6`。

### Stage 2 主表快照，12 月 15 日 18:23:37 北京时间

- 已完成 75/120 组，36 组执行中或等待原卡，3 组处于中断状态，6 组待领取。共 468/720 个完整方法点，包含结算组的 439 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 26/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 52/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4087 次，竞争告警 2578 次，自动恢复 2252 次。A10 绑定 80 组，结算 69 组，累计派发 179 次，竞争告警 34 次，自动恢复 30 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `f3a1335488ba68d750f9dc9fe98c12ebdc708f07a81f54f643356005a189013c`，summary.csv `ab80d39bbe9606ac0dd883b22dce80f3dacf8a3911ac3eddd881d2ee8bcab7aa`，completed-methods.csv `6ebe60daebc085977880a2aaa160159e8c514f164547e6f217384b62c029b24d`。

### Stage 2 主表快照，12 月 15 日 18:31:55 北京时间

- 已完成 75/120 组，37 组执行中或等待原卡，2 组处于中断状态，6 组待领取。共 469/720 个完整方法点，包含结算组的 439 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 26/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 52/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4087 次，竞争告警 2578 次，自动恢复 2252 次。A10 绑定 80 组，结算 69 组，累计派发 180 次，竞争告警 34 次，自动恢复 31 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `d975ceb50f8fa9335feccfb569500674f682175c2a7cf0b26657655a1fb534fa`，summary.csv `ab80d39bbe9606ac0dd883b22dce80f3dacf8a3911ac3eddd881d2ee8bcab7aa`，completed-methods.csv `ed8cc414f9a4629bd6c3848df548c17ee6214254e22486d1f2a3aa3a4ecf4b58`。

### Stage 2 主表快照，12 月 15 日 18:39:14 北京时间

- 已完成 75/120 组，37 组执行中或等待原卡，2 组处于中断状态，6 组待领取。共 470/720 个完整方法点，包含结算组的 439 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 26/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 52/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4091 次，竞争告警 2579 次，自动恢复 2253 次。A10 绑定 80 组，结算 69 组，累计派发 181 次，竞争告警 34 次，自动恢复 31 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `d975ceb50f8fa9335feccfb569500674f682175c2a7cf0b26657655a1fb534fa`，summary.csv `ab80d39bbe9606ac0dd883b22dce80f3dacf8a3911ac3eddd881d2ee8bcab7aa`，completed-methods.csv `93eda5045d0b644709088541465e260083c2e5bde99e67e9938454f1e6299ff5`。

### Stage 2 主表快照，12 月 15 日 18:53:56 北京时间

- 已完成 75/120 组，37 组执行中或等待原卡，2 组处于中断状态，6 组待领取。共 471/720 个完整方法点，包含结算组的 439 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 26/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 52/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4092 次，竞争告警 2579 次，自动恢复 2253 次。A10 绑定 80 组，结算 69 组，累计派发 182 次，竞争告警 35 次，自动恢复 32 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `d975ceb50f8fa9335feccfb569500674f682175c2a7cf0b26657655a1fb534fa`，summary.csv `ab80d39bbe9606ac0dd883b22dce80f3dacf8a3911ac3eddd881d2ee8bcab7aa`，completed-methods.csv `f28be55a9fda6d470ded5d463fe95420048c478204a0fae4f75267a6e8883ad6`。

### Stage 2 主表快照，12 月 15 日 18:59:07 北京时间

- 已完成 75/120 组，37 组执行中或等待原卡，2 组处于中断状态，6 组待领取。共 472/720 个完整方法点，包含结算组的 439 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 26/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 52/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4092 次，竞争告警 2580 次，自动恢复 2254 次。A10 绑定 80 组，结算 69 组，累计派发 182 次，竞争告警 35 次，自动恢复 32 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `d975ceb50f8fa9335feccfb569500674f682175c2a7cf0b26657655a1fb534fa`，summary.csv `ab80d39bbe9606ac0dd883b22dce80f3dacf8a3911ac3eddd881d2ee8bcab7aa`，completed-methods.csv `44b810e40f85aabb5964d8127047018a53ae0e2301d2294ffdb6580ec4240090`。

### Stage 2 主表快照，12 月 15 日 19:05:20 北京时间

- 已完成 75/120 组，37 组执行中或等待原卡，2 组处于中断状态，6 组待领取。共 473/720 个完整方法点，包含结算组的 439 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 26/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 52/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4096 次，竞争告警 2582 次，自动恢复 2256 次。A10 绑定 80 组，结算 69 组，累计派发 182 次，竞争告警 35 次，自动恢复 32 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `d975ceb50f8fa9335feccfb569500674f682175c2a7cf0b26657655a1fb534fa`，summary.csv `ab80d39bbe9606ac0dd883b22dce80f3dacf8a3911ac3eddd881d2ee8bcab7aa`，completed-methods.csv `a7e60802744011b006b4c9fc5735dace54d8da9e7c8fb876f298d3306231c53f`。

### Stage 2 主表快照，12 月 15 日 19:08:28 北京时间

- 已完成 75/120 组，37 组执行中或等待原卡，2 组处于中断状态，6 组待领取。共 474/720 个完整方法点，包含结算组的 439 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 26/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 52/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4102 次，竞争告警 2583 次，自动恢复 2257 次。A10 绑定 80 组，结算 69 组，累计派发 182 次，竞争告警 35 次，自动恢复 32 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `d975ceb50f8fa9335feccfb569500674f682175c2a7cf0b26657655a1fb534fa`，summary.csv `ab80d39bbe9606ac0dd883b22dce80f3dacf8a3911ac3eddd881d2ee8bcab7aa`，completed-methods.csv `5ccb2e28a4ba189a784783f45bba0fb615f021f5b4d5451b00eab1ac66670b22`。

### Stage 2 主表快照，12 月 15 日 19:12:37 北京时间

- 已完成 75/120 组，37 组执行中或等待原卡，2 组处于中断状态，6 组待领取。共 474/720 个完整方法点，包含结算组的 439 个，另有 26 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 26/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 52/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4119 次，竞争告警 2586 次，自动恢复 2260 次。A10 绑定 80 组，结算 69 组，累计派发 182 次，竞争告警 35 次，自动恢复 32 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `d975ceb50f8fa9335feccfb569500674f682175c2a7cf0b26657655a1fb534fa`，summary.csv `ab80d39bbe9606ac0dd883b22dce80f3dacf8a3911ac3eddd881d2ee8bcab7aa`，completed-methods.csv `e7531e8a9d2bfbe499214809e0908cd8cee6d7a8c4bc1f6e91b8104566e8e996`。

### Stage 2 主表快照，12 月 15 日 19:20:54 北京时间

- 已完成 75/120 组，37 组执行中或等待原卡，2 组处于中断状态，6 组待领取。共 474/720 个完整方法点，包含结算组的 439 个，另有 27 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 26/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 52/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4164 次，竞争告警 2593 次，自动恢复 2266 次。A10 绑定 80 组，结算 69 组，累计派发 182 次，竞争告警 35 次，自动恢复 32 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `d975ceb50f8fa9335feccfb569500674f682175c2a7cf0b26657655a1fb534fa`，summary.csv `ab80d39bbe9606ac0dd883b22dce80f3dacf8a3911ac3eddd881d2ee8bcab7aa`，completed-methods.csv `75802951410d4a7486a58d4132b7a0d9af9ad94ca3abbde4d4cecaf2ec2d38bd`。

### Stage 2 主表快照，12 月 15 日 19:21:58 北京时间

- 已完成 75/120 组，37 组执行中或等待原卡，2 组处于中断状态，6 组待领取。共 475/720 个完整方法点，包含结算组的 439 个，另有 27 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 26/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 52/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4166 次，竞争告警 2594 次，自动恢复 2268 次。A10 绑定 80 组，结算 69 组，累计派发 182 次，竞争告警 35 次，自动恢复 32 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `d975ceb50f8fa9335feccfb569500674f682175c2a7cf0b26657655a1fb534fa`，summary.csv `ab80d39bbe9606ac0dd883b22dce80f3dacf8a3911ac3eddd881d2ee8bcab7aa`，completed-methods.csv `272c18b356ffa6bade1c4949db6ac48efcbf506e85dd7cb845155d09d4c3a20a`。

### Stage 2 主表快照，12 月 15 日 19:23:12 北京时间

- 已完成 76/120 组，35 组执行中或等待原卡，4 组处于中断状态，5 组待领取。共 476/720 个完整方法点，包含结算组的 444 个，另有 27 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 26/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 52/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4178 次，竞争告警 2596 次，自动恢复 2268 次。A10 绑定 81 组，结算 70 组，累计派发 183 次，竞争告警 35 次，自动恢复 32 次。
- 新结算组按同卡整批吞吐比较。Huginn-3.5B MATH-500 B=1 sampling（a10 · e6c98e24）最快 LCS 40.27 tok/s，3.02×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `a983de576ad64573d5ea445adcdb3ef4dd623715fd5ce0e5895b1ed2cfd4399c`，summary.csv `b3f7704be85c8518567be25d4ef7f30fb37c27bd13ce62b907a0f40e86a54c57`，completed-methods.csv `0c80ccabc5f7b25f9b0cb3867908d18206ad9cff3f18636bf58bab69bb5295a5`。

### Stage 2 主表快照，12 月 15 日 19:31:29 北京时间

- 已完成 76/120 组，37 组执行中或等待原卡，2 组处于中断状态，5 组待领取。共 477/720 个完整方法点，包含结算组的 444 个，另有 28 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 26/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 52/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4201 次，竞争告警 2600 次，自动恢复 2275 次。A10 绑定 81 组，结算 70 组，累计派发 183 次，竞争告警 35 次，自动恢复 32 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `b7387231c3b800deabe203d7c6ffc2f4a02cf2b170038d2aa1af9d56fac02202`，summary.csv `b3f7704be85c8518567be25d4ef7f30fb37c27bd13ce62b907a0f40e86a54c57`，completed-methods.csv `15412fb2da8d1d0b52aa70bea2b30b71ab63aae2464f0f5bba606626a9c37548`。

### Stage 2 主表快照，12 月 15 日 19:34:36 北京时间

- 已完成 76/120 组，37 组执行中或等待原卡，2 组处于中断状态，5 组待领取。共 478/720 个完整方法点，包含结算组的 444 个，另有 28 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 26/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 52/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4210 次，竞争告警 2601 次，自动恢复 2275 次。A10 绑定 81 组，结算 70 组，累计派发 184 次，竞争告警 35 次，自动恢复 32 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `b7387231c3b800deabe203d7c6ffc2f4a02cf2b170038d2aa1af9d56fac02202`，summary.csv `b3f7704be85c8518567be25d4ef7f30fb37c27bd13ce62b907a0f40e86a54c57`，completed-methods.csv `5a7f70508963f7c08890483ce590ceb204fcf3586ec2cda28eecb6e4d1b225d8`。

### Stage 2 主表快照，12 月 15 日 19:41:52 北京时间

- 已完成 76/120 组，37 组执行中或等待原卡，2 组处于中断状态，5 组待领取。共 478/720 个完整方法点，包含结算组的 444 个，另有 29 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 26/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 52/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4225 次，竞争告警 2603 次，自动恢复 2276 次。A10 绑定 81 组，结算 70 组，累计派发 184 次，竞争告警 35 次，自动恢复 32 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `b7387231c3b800deabe203d7c6ffc2f4a02cf2b170038d2aa1af9d56fac02202`，summary.csv `b3f7704be85c8518567be25d4ef7f30fb37c27bd13ce62b907a0f40e86a54c57`，completed-methods.csv `ebd601102584d8f7abc2cadcdefc291e560aef16bc84bc3c5264a95485fdb962`。

### Stage 2 主表快照，12 月 15 日 19:51:11 北京时间

- 已完成 76/120 组，37 组执行中或等待原卡，2 组处于中断状态，5 组待领取。共 479/720 个完整方法点，包含结算组的 444 个，另有 30 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 26/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 52/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4248 次，竞争告警 2610 次，自动恢复 2282 次。A10 绑定 81 组，结算 70 组，累计派发 184 次，竞争告警 35 次，自动恢复 32 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `b7387231c3b800deabe203d7c6ffc2f4a02cf2b170038d2aa1af9d56fac02202`，summary.csv `b3f7704be85c8518567be25d4ef7f30fb37c27bd13ce62b907a0f40e86a54c57`，completed-methods.csv `6dcad95410f9c6dde9136c090e74648d421e8137f7c11414560a76b4173fba87`。

### Stage 2 主表快照，12 月 15 日 19:52:15 北京时间

- 已完成 76/120 组，37 组执行中或等待原卡，2 组处于中断状态，5 组待领取。共 481/720 个完整方法点，包含结算组的 444 个，另有 30 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 26/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 52/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4248 次，竞争告警 2610 次，自动恢复 2282 次。A10 绑定 81 组，结算 70 组，累计派发 184 次，竞争告警 35 次，自动恢复 32 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `b7387231c3b800deabe203d7c6ffc2f4a02cf2b170038d2aa1af9d56fac02202`，summary.csv `b3f7704be85c8518567be25d4ef7f30fb37c27bd13ce62b907a0f40e86a54c57`，completed-methods.csv `fef29f7fa796dd41e10378314d4b87342935df50da40b721f2a4431f469b96b3`。

### Stage 2 主表快照，12 月 15 日 20:01:35 北京时间

- 已完成 76/120 组，37 组执行中或等待原卡，2 组处于中断状态，5 组待领取。共 482/720 个完整方法点，包含结算组的 444 个，另有 30 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 26/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 52/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4248 次，竞争告警 2610 次，自动恢复 2282 次。A10 绑定 81 组，结算 70 组，累计派发 184 次，竞争告警 36 次，自动恢复 33 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `b7387231c3b800deabe203d7c6ffc2f4a02cf2b170038d2aa1af9d56fac02202`，summary.csv `b3f7704be85c8518567be25d4ef7f30fb37c27bd13ce62b907a0f40e86a54c57`，completed-methods.csv `cfc6462cd6275a3cc20ea49a8ebc1000e3a7f2d0bd39b741cafd21981c82c9dc`。

### Stage 2 主表快照，12 月 15 日 20:04:42 北京时间

- 已完成 76/120 组，37 组执行中或等待原卡，2 组处于中断状态，5 组待领取。共 483/720 个完整方法点，包含结算组的 444 个，另有 30 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 26/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 52/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4248 次，竞争告警 2610 次，自动恢复 2282 次。A10 绑定 81 组，结算 70 组，累计派发 184 次，竞争告警 37 次，自动恢复 34 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `b7387231c3b800deabe203d7c6ffc2f4a02cf2b170038d2aa1af9d56fac02202`，summary.csv `b3f7704be85c8518567be25d4ef7f30fb37c27bd13ce62b907a0f40e86a54c57`，completed-methods.csv `a605ecd58efff80019f14d0647641915883d635af623ea3383a5b85c483f9879`。

### Stage 2 主表快照，12 月 15 日 20:18:10 北京时间

- 已完成 76/120 组，37 组执行中或等待原卡，2 组处于中断状态，5 组待领取。共 484/720 个完整方法点，包含结算组的 444 个，另有 30 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 26/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 52/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4248 次，竞争告警 2610 次，自动恢复 2282 次。A10 绑定 81 组，结算 70 组，累计派发 184 次，竞争告警 38 次，自动恢复 34 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `b7387231c3b800deabe203d7c6ffc2f4a02cf2b170038d2aa1af9d56fac02202`，summary.csv `b3f7704be85c8518567be25d4ef7f30fb37c27bd13ce62b907a0f40e86a54c57`，completed-methods.csv `65b1d0f2bb8452481a861194f9cc9297e78e1fcf5a569110e83d68610d5bd1ac`。

### Stage 2 主表快照，12 月 15 日 20:22:35 北京时间

- 已完成 77/120 组，37 组执行中或等待原卡，2 组处于中断状态，4 组待领取。共 486/720 个完整方法点，包含结算组的 449 个，另有 30 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 26/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 52/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4248 次，竞争告警 2610 次，自动恢复 2282 次。A10 绑定 82 组，结算 71 组，累计派发 185 次，竞争告警 39 次，自动恢复 36 次。
- 新结算组按同卡整批吞吐比较。Raven-Llama-3.2 GSM8K B=1 greedy（a10 · 7d4b6573）最快 LCS 165.72 tok/s，4.49×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `246b0a46b7d70f6ff594ae9e5c3b8d3f88d32861654676c75c2049e3389aff14`，summary.csv `39684193069413480a06754be12d338bb8798e2afe0da150f707d8d0e4d72f45`，completed-methods.csv `65a86dbc986ee0ff3e129a5b51cc54b0bd0d9a51602748c6d1940ec290edab0a`。

### Stage 2 主表快照，12 月 15 日 20:47:27 北京时间

- 已完成 77/120 组，37 组执行中或等待原卡，2 组处于中断状态，4 组待领取。共 487/720 个完整方法点，包含结算组的 449 个，另有 30 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 26/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 52/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4248 次，竞争告警 2610 次，自动恢复 2282 次。A10 绑定 82 组，结算 71 组，累计派发 186 次，竞争告警 39 次，自动恢复 36 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `246b0a46b7d70f6ff594ae9e5c3b8d3f88d32861654676c75c2049e3389aff14`，summary.csv `39684193069413480a06754be12d338bb8798e2afe0da150f707d8d0e4d72f45`，completed-methods.csv `eebf7a41bd566e7e046946c38537fe47ea6077bcfbd7333eaa6a0d31a63d4451`。

### Stage 2 主表快照，12 月 15 日 20:57:49 北京时间

- 已完成 77/120 组，37 组执行中或等待原卡，2 组处于中断状态，4 组待领取。共 488/720 个完整方法点，包含结算组的 449 个，另有 30 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 26/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 52/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4248 次，竞争告警 2610 次，自动恢复 2282 次。A10 绑定 82 组，结算 71 组，累计派发 186 次，竞争告警 39 次，自动恢复 36 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `246b0a46b7d70f6ff594ae9e5c3b8d3f88d32861654676c75c2049e3389aff14`，summary.csv `39684193069413480a06754be12d338bb8798e2afe0da150f707d8d0e4d72f45`，completed-methods.csv `2ef91539f91161ad6753825ff2d1c5e29af66d9023499de111dc52adefd04c23`。

### Stage 2 主表快照，12 月 15 日 21:08:11 北京时间

- 已完成 77/120 组，37 组执行中或等待原卡，2 组处于中断状态，4 组待领取。共 489/720 个完整方法点，包含结算组的 449 个，另有 30 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 26/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 52/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4248 次，竞争告警 2610 次，自动恢复 2282 次。A10 绑定 82 组，结算 71 组，累计派发 186 次，竞争告警 39 次，自动恢复 36 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `246b0a46b7d70f6ff594ae9e5c3b8d3f88d32861654676c75c2049e3389aff14`，summary.csv `39684193069413480a06754be12d338bb8798e2afe0da150f707d8d0e4d72f45`，completed-methods.csv `735f3d9afed640366b270cd14210614dca02effa708154bc1f8113b5841ce61f`。

### Stage 2 主表快照，12 月 15 日 21:10:16 北京时间

- 已完成 77/120 组，37 组执行中或等待原卡，2 组处于中断状态，4 组待领取。共 490/720 个完整方法点，包含结算组的 449 个，另有 30 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 26/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 52/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4248 次，竞争告警 2610 次，自动恢复 2282 次。A10 绑定 82 组，结算 71 组，累计派发 186 次，竞争告警 39 次，自动恢复 36 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `246b0a46b7d70f6ff594ae9e5c3b8d3f88d32861654676c75c2049e3389aff14`，summary.csv `39684193069413480a06754be12d338bb8798e2afe0da150f707d8d0e4d72f45`，completed-methods.csv `8cb826210e287fa78668b5755298a957433cb7b8fa62be2e9a8e95c9e0a48f85`。

### Stage 2 主表快照，12 月 15 日 21:22:56 北京时间

- 已完成 78/120 组，36 组执行中或等待原卡，2 组处于中断状态，4 组待领取。共 491/720 个完整方法点，包含结算组的 454 个，另有 30 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 26/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 52/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4248 次，竞争告警 2610 次，自动恢复 2282 次。A10 绑定 82 组，结算 72 组，累计派发 187 次，竞争告警 39 次，自动恢复 36 次。
- 新结算组按同卡整批吞吐比较。Raven-Llama-3.2 MATH-500 B=1 sampling（a10 · 82009e07）最快 LCS 144.64 tok/s，3.96×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `22b115b56bb3c542b864e297ced217be8ebc0e155d562821e3c032f739310c2b`，summary.csv `0d0cbfae5a2400af82669d7aa8969ebb0ec21773bb7e9cdabf8a761f75ba37fc`，completed-methods.csv `6f012117889a64606e3cba5d8d69aef28b0e5595e6afe236b413c4d4609bb70e`。

### Stage 2 主表快照，12 月 15 日 21:54:01 北京时间

- 已完成 78/120 组，36 组执行中或等待原卡，2 组处于中断状态，4 组待领取。共 492/720 个完整方法点，包含结算组的 454 个，另有 30 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 26/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 52/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4248 次，竞争告警 2610 次，自动恢复 2282 次。A10 绑定 82 组，结算 72 组，累计派发 187 次，竞争告警 39 次，自动恢复 36 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `22b115b56bb3c542b864e297ced217be8ebc0e155d562821e3c032f739310c2b`，summary.csv `0d0cbfae5a2400af82669d7aa8969ebb0ec21773bb7e9cdabf8a761f75ba37fc`，completed-methods.csv `70444a5ca98a0108238edcf816f715d8c809ad7644c47811572a510609c190ad`。

### Stage 2 主表快照，12 月 15 日 22:07:31 北京时间

- 已完成 78/120 组，36 组执行中或等待原卡，2 组处于中断状态，4 组待领取。共 493/720 个完整方法点，包含结算组的 454 个，另有 30 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 26/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 52/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4248 次，竞争告警 2610 次，自动恢复 2282 次。A10 绑定 82 组，结算 72 组，累计派发 187 次，竞争告警 39 次，自动恢复 36 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `22b115b56bb3c542b864e297ced217be8ebc0e155d562821e3c032f739310c2b`，summary.csv `0d0cbfae5a2400af82669d7aa8969ebb0ec21773bb7e9cdabf8a761f75ba37fc`，completed-methods.csv `76bddaa2d948a781590f7de128ffdd6fee66a214882768f4128813244b68ad83`。

### Stage 2 主表快照，12 月 15 日 22:17:52 北京时间

- 已完成 78/120 组，36 组执行中或等待原卡，2 组处于中断状态，4 组待领取。共 494/720 个完整方法点，包含结算组的 454 个，另有 30 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 26/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 52/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4248 次，竞争告警 2610 次，自动恢复 2282 次。A10 绑定 82 组，结算 72 组，累计派发 188 次，竞争告警 39 次，自动恢复 36 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `22b115b56bb3c542b864e297ced217be8ebc0e155d562821e3c032f739310c2b`，summary.csv `0d0cbfae5a2400af82669d7aa8969ebb0ec21773bb7e9cdabf8a761f75ba37fc`，completed-methods.csv `ef82d2a625059d0f5d77355fd34b6e3624b04a375efd8a01a7a3ab31329494af`。

### Stage 2 主表快照，12 月 15 日 22:31:19 北京时间

- 已完成 78/120 组，36 组执行中或等待原卡，2 组处于中断状态，4 组待领取。共 495/720 个完整方法点，包含结算组的 454 个，另有 30 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 26/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 52/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4248 次，竞争告警 2610 次，自动恢复 2282 次。A10 绑定 82 组，结算 72 组，累计派发 188 次，竞争告警 39 次，自动恢复 36 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `22b115b56bb3c542b864e297ced217be8ebc0e155d562821e3c032f739310c2b`，summary.csv `0d0cbfae5a2400af82669d7aa8969ebb0ec21773bb7e9cdabf8a761f75ba37fc`，completed-methods.csv `2265c5b6e290a389ed760f6cd8d2d467cddb66620b548d760b3309ac750e1ded`。

### Stage 2 主表快照，12 月 15 日 22:34:26 北京时间

- 已完成 78/120 组，36 组执行中或等待原卡，2 组处于中断状态，4 组待领取。共 496/720 个完整方法点，包含结算组的 454 个，另有 30 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 26/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 52/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4248 次，竞争告警 2610 次，自动恢复 2282 次。A10 绑定 82 组，结算 72 组，累计派发 189 次，竞争告警 39 次，自动恢复 36 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `22b115b56bb3c542b864e297ced217be8ebc0e155d562821e3c032f739310c2b`，summary.csv `0d0cbfae5a2400af82669d7aa8969ebb0ec21773bb7e9cdabf8a761f75ba37fc`，completed-methods.csv `3180a3d6422fc4c5a49f0294687f526d0a93fa5ded34056c3f0b56713613e802`。

### Stage 2 主表快照，12 月 15 日 22:35:29 北京时间

- 已完成 78/120 组，36 组执行中或等待原卡，2 组处于中断状态，4 组待领取。共 497/720 个完整方法点，包含结算组的 454 个，另有 30 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 26/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 52/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4248 次，竞争告警 2610 次，自动恢复 2282 次。A10 绑定 82 组，结算 72 组，累计派发 189 次，竞争告警 39 次，自动恢复 36 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `22b115b56bb3c542b864e297ced217be8ebc0e155d562821e3c032f739310c2b`，summary.csv `0d0cbfae5a2400af82669d7aa8969ebb0ec21773bb7e9cdabf8a761f75ba37fc`，completed-methods.csv `22dcedc81e1844d3ba676985de7fef2a9af4c6caf6f9ef24306743ff1e2db170`。

### Stage 2 主表快照，12 月 15 日 22:46:56 北京时间

- 已完成 78/120 组，36 组执行中或等待原卡，2 组处于中断状态，4 组待领取。共 498/720 个完整方法点，包含结算组的 454 个，另有 30 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 26/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 52/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4271 次，竞争告警 2610 次，自动恢复 2282 次。A10 绑定 82 组，结算 72 组，累计派发 189 次，竞争告警 39 次，自动恢复 36 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `22b115b56bb3c542b864e297ced217be8ebc0e155d562821e3c032f739310c2b`，summary.csv `0d0cbfae5a2400af82669d7aa8969ebb0ec21773bb7e9cdabf8a761f75ba37fc`，completed-methods.csv `01f9bfcffd7c37deba08cea0ece94f427ccaf3746f103162dff9f334c331876c`。

### Stage 2 主表快照，12 月 15 日 22:49:00 北京时间

- 已完成 78/120 组，36 组执行中或等待原卡，2 组处于中断状态，4 组待领取。共 498/720 个完整方法点，包含结算组的 454 个，另有 32 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 26/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 52/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4279 次，竞争告警 2611 次，自动恢复 2282 次。A10 绑定 82 组，结算 72 组，累计派发 190 次，竞争告警 40 次，自动恢复 36 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `22b115b56bb3c542b864e297ced217be8ebc0e155d562821e3c032f739310c2b`，summary.csv `0d0cbfae5a2400af82669d7aa8969ebb0ec21773bb7e9cdabf8a761f75ba37fc`，completed-methods.csv `6067c0410631c79fa78745406baaf30f101e34579e4c77a9aff66c4696086ee0`。

### Stage 2 主表快照，12 月 15 日 22:50:02 北京时间

- 已完成 78/120 组，35 组执行中或等待原卡，3 组处于中断状态，4 组待领取。共 498/720 个完整方法点，包含结算组的 454 个，另有 33 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 26/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 52/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4284 次，竞争告警 2613 次，自动恢复 2282 次。A10 绑定 82 组，结算 72 组，累计派发 190 次，竞争告警 40 次，自动恢复 36 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `d80fe2f88bd3638a87f62714b1aafd76f88cd89e73762fe8df8dd40e409304c5`，summary.csv `0d0cbfae5a2400af82669d7aa8969ebb0ec21773bb7e9cdabf8a761f75ba37fc`，completed-methods.csv `8554c395340cd26e02cc3a09d5a96d487dd6331eb8d903fe3c1a26ecc5c069db`。

### Stage 2 主表快照，12 月 15 日 22:51:05 北京时间

- 已完成 79/120 组，36 组执行中或等待原卡，2 组处于中断状态，3 组待领取。共 499/720 个完整方法点，包含结算组的 459 个，另有 33 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 26/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 52/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4284 次，竞争告警 2613 次，自动恢复 2283 次。A10 绑定 83 组，结算 73 组，累计派发 191 次，竞争告警 40 次，自动恢复 36 次。
- 新结算组按同卡整批吞吐比较。Raven-Llama-3.2 MBPP B=1 sampling（a10 · 82009e07）最快 LCS 138.25 tok/s，3.76×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `1356e1bfcfde48c388c0f899a02f71a7e899d2bf12543505f982a38e1295f3ef`，summary.csv `7e16c75e1a0a9f1e0e31968b9b7934b6c4cdddaa03f969ab32e38e8d368d96a6`，completed-methods.csv `92fba1768ed4f018961a4397c3f476c5917927807091740c7990d48b0dff8ddb`。

### Stage 2 主表快照，12 月 15 日 23:05:35 北京时间

- 已完成 79/120 组，36 组执行中或等待原卡，2 组处于中断状态，3 组待领取。共 500/720 个完整方法点，包含结算组的 459 个，另有 33 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 26/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 53/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4284 次，竞争告警 2613 次，自动恢复 2283 次。A10 绑定 83 组，结算 73 组，累计派发 192 次，竞争告警 40 次，自动恢复 36 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `1356e1bfcfde48c388c0f899a02f71a7e899d2bf12543505f982a38e1295f3ef`，summary.csv `7e16c75e1a0a9f1e0e31968b9b7934b6c4cdddaa03f969ab32e38e8d368d96a6`，completed-methods.csv `be284e1c6411cad0db6f0905534915bf891afe15895288b0253b8f20bcb92c08`。

### Stage 2 主表快照，12 月 15 日 23:21:07 北京时间

- 已完成 80/120 组，36 组执行中或等待原卡，2 组处于中断状态，2 组待领取。共 501/720 个完整方法点，包含结算组的 466 个，另有 33 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 27/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 54/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4284 次，竞争告警 2613 次，自动恢复 2283 次。A10 绑定 84 组，结算 74 组，累计派发 194 次，竞争告警 40 次，自动恢复 36 次。
- 新结算组按同卡整批吞吐比较。Ouro-1.4B-Thinking GSM8K B=1 sampling（a10 · 70c9272b）最快 FG Fixed 320.39 tok/s，3.68×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `e5aab7e910af3c728af849827e0aff70c41a111d9dd411971b08f0d59c2a89af`，summary.csv `e2ef36c5d631868f4ab87536e1682488e43ba6a0788ec61d272c73e42f10e115`，completed-methods.csv `1421c2f229eb9333fc482aa36151ab4692b166602cfc57d8b25a465d77603f50`。

### Stage 2 原卡接续验收，2026-12-15 23:21 北京时间

- 三机沿用 `f4df24412d13df3fed18efb5ce4325cfb342a71f` 与首版权重，不复测已完成方法。Ouro-1.4B-Thinking 30 组现已全部绑定，A10 29 组、A13 1 组。原先 8 组缺项已新增 MATH-500、MBPP 的双模式与 GSM8K Sampling 共 5 个完整组。GSM8K Greedy 保持 A13 GPU-16632623，BBH Greedy / Sampling 分别保持 A10 GPU-28724466 和 GPU-70c9272b。CPU 审核脚本逐项复核 27 组、54 个 v1 方法点及 16 条尾批，原 22 组归档的 60 行逐字段相同，原始证据组合摘要仍为 `38c6c49b7cbe199b7cc15449c09c6062165049f3348a8e410d850fc73db05bbb`。验证退出 0。
- 执行记录。MBPP Sampling 两个调度进程遇到同一原卡，只有取得租约的进程启动测量，两种 v1 方法各一次服务启动、各 500 条。16:27 GSM8K Sampling 原卡被外部占用，自动让卡并按原 UUID 接续，现 1,319 条全部完成。19:49 对 A13 Huginn HumanEval B=16 Sampling 的 `1797335107890768536.log` 核对原机、原卡、启动与退出 PID、竞争标记和 KeyboardInterrupt 后执行 dispatch.py main --retry，退出 0，保持原始中断证据。A10 两例 Raven B=16 Sampling LCS OOM 未重试。
- 23:21 的主表同步提交 `822702ac00d7c634a34bddbba8ad02b83b0ddfc6`。NFS 三份 CSV 和 Git 的 SHA256 完全一致，主表 80/120 组、501/720 点。Ouro-1.4B 七方法的 27 个结算组中 FG Fixed、FG Cost、LCSH、LCS 分别最快 12、9、4、2 次。仅比较已结算组，不能外推到其余组。

### Stage 2 主表快照，12 月 15 日 23:24:18 北京时间

- 已完成 80/120 组，36 组执行中或等待原卡，2 组处于中断状态，2 组待领取。共 502/720 个完整方法点，包含结算组的 466 个，另有 33 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 27/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 54/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4284 次，竞争告警 2613 次，自动恢复 2283 次。A10 绑定 84 组，结算 74 组，累计派发 194 次，竞争告警 40 次，自动恢复 36 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `e5aab7e910af3c728af849827e0aff70c41a111d9dd411971b08f0d59c2a89af`，summary.csv `e2ef36c5d631868f4ab87536e1682488e43ba6a0788ec61d272c73e42f10e115`，completed-methods.csv `09b4682c05c4454578eb0f216afc92f0a9f94a14aa246b983411d29b23e39504`。

### Stage 2 主表快照，12 月 15 日 23:37:48 北京时间

- 已完成 80/120 组，36 组执行中或等待原卡，2 组处于中断状态，2 组待领取。共 503/720 个完整方法点，包含结算组的 466 个，另有 33 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 27/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 54/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4284 次，竞争告警 2613 次，自动恢复 2283 次。A10 绑定 84 组，结算 74 组，累计派发 194 次，竞争告警 40 次，自动恢复 36 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `e5aab7e910af3c728af849827e0aff70c41a111d9dd411971b08f0d59c2a89af`，summary.csv `e2ef36c5d631868f4ab87536e1682488e43ba6a0788ec61d272c73e42f10e115`，completed-methods.csv `221e70b953c7c2e9496d267f4c450b8b728c69dff4e1c92b640cc6d7ebc04b8d`。

### Stage 2 主表快照，12 月 15 日 23:46:06 北京时间

- 已完成 81/120 组，36 组执行中或等待原卡，2 组处于中断状态，1 组待领取。共 504/720 个完整方法点，包含结算组的 471 个，另有 33 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 27/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 54/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4284 次，竞争告警 2613 次，自动恢复 2283 次。A10 绑定 85 组，结算 75 组，累计派发 195 次，竞争告警 40 次，自动恢复 36 次。
- 新结算组按同卡整批吞吐比较。Huginn-3.5B MBPP B=1 sampling（a10 · 575dd5f1）最快 LCS 39.74 tok/s，2.98×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `4dc6534f91d43440834620d10cfc71975d28d8fbfdb7362694757bcda1631679`，summary.csv `1a8ad60aae37ecff8511365ee74648eb8c14316a2db6beb1f9a1ba8e5db4d7c7`，completed-methods.csv `cb90853e3c6fb36e66bf83df5c270f4d3dce61da6d3d5cc7bbb276b58f3fb5e5`。

### Stage 2 主表快照，12 月 16 日 00:06:50 北京时间

- 已完成 81/120 组，36 组执行中或等待原卡，2 组处于中断状态，1 组待领取。共 505/720 个完整方法点，包含结算组的 471 个，另有 33 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 27/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 54/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4284 次，竞争告警 2613 次，自动恢复 2283 次。A10 绑定 85 组，结算 75 组，累计派发 195 次，竞争告警 40 次，自动恢复 36 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `4dc6534f91d43440834620d10cfc71975d28d8fbfdb7362694757bcda1631679`，summary.csv `1a8ad60aae37ecff8511365ee74648eb8c14316a2db6beb1f9a1ba8e5db4d7c7`，completed-methods.csv `f78bb04f2337e791a79aa827de5e6bd6e55ec9074aea24988cad772aaa8dc692`。

### Stage 2 主表快照，12 月 16 日 00:08:55 北京时间

- 已完成 81/120 组，36 组执行中或等待原卡，2 组处于中断状态，1 组待领取。共 506/720 个完整方法点，包含结算组的 471 个，另有 33 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 27/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 54/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4284 次，竞争告警 2613 次，自动恢复 2283 次。A10 绑定 85 组，结算 75 组，累计派发 195 次，竞争告警 40 次，自动恢复 36 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `4dc6534f91d43440834620d10cfc71975d28d8fbfdb7362694757bcda1631679`，summary.csv `1a8ad60aae37ecff8511365ee74648eb8c14316a2db6beb1f9a1ba8e5db4d7c7`，completed-methods.csv `db94cf0c270f389ec47070815ba21f372cd10cd0fc2cfd370b46f54d0be1c8cb`。

### Stage 2 主表快照，12 月 16 日 00:28:42 北京时间

- 已完成 81/120 组，36 组执行中或等待原卡，2 组处于中断状态，1 组待领取。共 507/720 个完整方法点，包含结算组的 471 个，另有 33 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 27/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 54/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4284 次，竞争告警 2613 次，自动恢复 2283 次。A10 绑定 85 组，结算 75 组，累计派发 195 次，竞争告警 40 次，自动恢复 36 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `4dc6534f91d43440834620d10cfc71975d28d8fbfdb7362694757bcda1631679`，summary.csv `1a8ad60aae37ecff8511365ee74648eb8c14316a2db6beb1f9a1ba8e5db4d7c7`，completed-methods.csv `a20b55e4cac9741e5fe28136d93ca3bdcfc4e91a7c4f922f01e0cbb65d634474`。

### Stage 2 主表快照，12 月 16 日 00:40:07 北京时间

- 已完成 81/120 组，35 组执行中或等待原卡，3 组处于中断状态，1 组待领取。共 508/720 个完整方法点，包含结算组的 471 个，另有 33 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 27/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 54/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4284 次，竞争告警 2613 次，自动恢复 2283 次。A10 绑定 85 组，结算 75 组，累计派发 195 次，竞争告警 41 次，自动恢复 37 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `8f0660dbe6f00a5ff1f8cd96cefdc82013421d5652c60ce10227ac3fe153131e`，summary.csv `1a8ad60aae37ecff8511365ee74648eb8c14316a2db6beb1f9a1ba8e5db4d7c7`，completed-methods.csv `dd117434b8b8b2aa2f43c583b7dab789e417cba4306e413dea5f1ef22b842fc0`。

### Stage 2 主表快照，12 月 16 日 00:48:25 北京时间

- 已完成 81/120 组，36 组执行中或等待原卡，2 组处于中断状态，1 组待领取。共 509/720 个完整方法点，包含结算组的 471 个，另有 33 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 27/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 54/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4284 次，竞争告警 2613 次，自动恢复 2283 次。A10 绑定 85 组，结算 75 组，累计派发 195 次，竞争告警 42 次，自动恢复 38 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `4dc6534f91d43440834620d10cfc71975d28d8fbfdb7362694757bcda1631679`，summary.csv `1a8ad60aae37ecff8511365ee74648eb8c14316a2db6beb1f9a1ba8e5db4d7c7`，completed-methods.csv `d771645a6b09523b83b31c39c58b5de73e367c46e253ef0572b2400e48d3b6bf`。

### Stage 2 主表快照，12 月 16 日 01:02:55 北京时间

- 已完成 81/120 组，36 组执行中或等待原卡，2 组处于中断状态，1 组待领取。共 509/720 个完整方法点，包含结算组的 471 个，另有 34 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 27/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 54/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4309 次，竞争告警 2613 次，自动恢复 2283 次。A10 绑定 85 组，结算 75 组，累计派发 195 次，竞争告警 42 次，自动恢复 38 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `4dc6534f91d43440834620d10cfc71975d28d8fbfdb7362694757bcda1631679`，summary.csv `1a8ad60aae37ecff8511365ee74648eb8c14316a2db6beb1f9a1ba8e5db4d7c7`，completed-methods.csv `e11d16e4cbcbbc13f13d14e214403cca2e18ce0e677f31fddba11a67791881b1`。

### Stage 2 主表快照，12 月 16 日 01:06:02 北京时间

- 已完成 81/120 组，36 组执行中或等待原卡，2 组处于中断状态，1 组待领取。共 509/720 个完整方法点，包含结算组的 471 个，另有 36 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 27/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 54/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4319 次，竞争告警 2613 次，自动恢复 2283 次。A10 绑定 85 组，结算 75 组，累计派发 195 次，竞争告警 42 次，自动恢复 38 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `4dc6534f91d43440834620d10cfc71975d28d8fbfdb7362694757bcda1631679`，summary.csv `1a8ad60aae37ecff8511365ee74648eb8c14316a2db6beb1f9a1ba8e5db4d7c7`，completed-methods.csv `3f9c4b70bbc4a246f31a2e8714c60a2742cb94878d6e5592d5dc933156099e2e`。

### Stage 2 主表快照，12 月 16 日 01:07:04 北京时间

- 已完成 81/120 组，36 组执行中或等待原卡，2 组处于中断状态，1 组待领取。共 510/720 个完整方法点，包含结算组的 471 个，另有 36 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 27/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 54/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4324 次，竞争告警 2616 次，自动恢复 2285 次。A10 绑定 85 组，结算 75 组，累计派发 195 次，竞争告警 42 次，自动恢复 38 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `4dc6534f91d43440834620d10cfc71975d28d8fbfdb7362694757bcda1631679`，summary.csv `1a8ad60aae37ecff8511365ee74648eb8c14316a2db6beb1f9a1ba8e5db4d7c7`，completed-methods.csv `d7440142c2a7e705b01dfdaa31705539bcbcd6ada0b36bd3eb8e980c687558a5`。

### Stage 2 主表快照，12 月 16 日 01:13:17 北京时间

- 已完成 81/120 组，36 组执行中或等待原卡，2 组处于中断状态，1 组待领取。共 510/720 个完整方法点，包含结算组的 471 个，另有 37 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 27/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 54/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4327 次，竞争告警 2616 次，自动恢复 2285 次。A10 绑定 85 组，结算 75 组，累计派发 195 次，竞争告警 42 次，自动恢复 38 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `4dc6534f91d43440834620d10cfc71975d28d8fbfdb7362694757bcda1631679`，summary.csv `1a8ad60aae37ecff8511365ee74648eb8c14316a2db6beb1f9a1ba8e5db4d7c7`，completed-methods.csv `715abfd3f13db8e6f08931388f7b62e9cb553fbcee90305c26a2e85a0820e8ee`。

### Stage 2 主表快照，12 月 16 日 01:16:37 北京时间

- 已完成 81/120 组，36 组执行中或等待原卡，2 组处于中断状态，1 组待领取。共 511/720 个完整方法点，包含结算组的 471 个，另有 38 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 27/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 54/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4327 次，竞争告警 2616 次，自动恢复 2285 次。A10 绑定 85 组，结算 75 组，累计派发 195 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `4dc6534f91d43440834620d10cfc71975d28d8fbfdb7362694757bcda1631679`，summary.csv `1a8ad60aae37ecff8511365ee74648eb8c14316a2db6beb1f9a1ba8e5db4d7c7`，completed-methods.csv `bff46fceb78c0beb457bcaa76ec4e8ec303c5ac2858f1931f75412c8f72dd0f8`。

### Stage 2 主表快照，12 月 16 日 01:17:39 北京时间

- 已完成 81/120 组，36 组执行中或等待原卡，2 组处于中断状态，1 组待领取。共 512/720 个完整方法点，包含结算组的 471 个，另有 37 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 27/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 54/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4327 次，竞争告警 2616 次，自动恢复 2285 次。A10 绑定 85 组，结算 75 组，累计派发 195 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `4dc6534f91d43440834620d10cfc71975d28d8fbfdb7362694757bcda1631679`，summary.csv `1a8ad60aae37ecff8511365ee74648eb8c14316a2db6beb1f9a1ba8e5db4d7c7`，completed-methods.csv `fc984b2bd9411233c075acd3861f5ca4300383711290d448da54bf7a47b527ac`。

### Stage 2 主表快照，12 月 16 日 01:18:41 北京时间

- 已完成 81/120 组，36 组执行中或等待原卡，2 组处于中断状态，1 组待领取。共 513/720 个完整方法点，包含结算组的 471 个，另有 36 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 27/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 54/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4327 次，竞争告警 2616 次，自动恢复 2285 次。A10 绑定 85 组，结算 75 组，累计派发 195 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `4dc6534f91d43440834620d10cfc71975d28d8fbfdb7362694757bcda1631679`，summary.csv `1a8ad60aae37ecff8511365ee74648eb8c14316a2db6beb1f9a1ba8e5db4d7c7`，completed-methods.csv `8b4800dc8e978f5325af7c678ff79ad5265471c28c814a8d89c65c3a0a8ab9ec`。

### Stage 2 主表快照，12 月 16 日 01:20:46 北京时间

- 已完成 81/120 组，36 组执行中或等待原卡，2 组处于中断状态，1 组待领取。共 514/720 个完整方法点，包含结算组的 471 个，另有 35 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 27/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 54/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4327 次，竞争告警 2616 次，自动恢复 2285 次。A10 绑定 85 组，结算 75 组，累计派发 195 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `4dc6534f91d43440834620d10cfc71975d28d8fbfdb7362694757bcda1631679`，summary.csv `1a8ad60aae37ecff8511365ee74648eb8c14316a2db6beb1f9a1ba8e5db4d7c7`，completed-methods.csv `8b2f06c392a75f9491ca22bc9b39da057d8b62c89fa5c75fd64d41104d8277af`。

### Stage 2 主表快照，12 月 16 日 01:22:51 北京时间

- 已完成 81/120 组，36 组执行中或等待原卡，2 组处于中断状态，1 组待领取。共 515/720 个完整方法点，包含结算组的 471 个，另有 34 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 27/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 54/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4327 次，竞争告警 2616 次，自动恢复 2285 次。A10 绑定 85 组，结算 75 组，累计派发 195 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `4dc6534f91d43440834620d10cfc71975d28d8fbfdb7362694757bcda1631679`，summary.csv `1a8ad60aae37ecff8511365ee74648eb8c14316a2db6beb1f9a1ba8e5db4d7c7`，completed-methods.csv `a828c0cc12411da15d23c0bd2fe0258d1eb780bb9fad734ba04249d9177982a9`。

### Stage 2 主表快照，12 月 16 日 01:24:56 北京时间

- 已完成 81/120 组，36 组执行中或等待原卡，2 组处于中断状态，1 组待领取。共 517/720 个完整方法点，包含结算组的 471 个，另有 33 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 27/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 54/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4327 次，竞争告警 2616 次，自动恢复 2285 次。A10 绑定 85 组，结算 75 组，累计派发 195 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `4dc6534f91d43440834620d10cfc71975d28d8fbfdb7362694757bcda1631679`，summary.csv `1a8ad60aae37ecff8511365ee74648eb8c14316a2db6beb1f9a1ba8e5db4d7c7`，completed-methods.csv `4d3b068ceeb5d6004986b8505aacb0a33038243fd025cdc930a1df637d74a687`。

### Stage 2 主表快照，12 月 16 日 01:27:00 北京时间

- 已完成 81/120 组，36 组执行中或等待原卡，2 组处于中断状态，1 组待领取。共 518/720 个完整方法点，包含结算组的 471 个，另有 32 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 27/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 54/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 0 组，累计派发 4327 次，竞争告警 2616 次，自动恢复 2285 次。A10 绑定 85 组，结算 75 组，累计派发 195 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `4dc6534f91d43440834620d10cfc71975d28d8fbfdb7362694757bcda1631679`，summary.csv `1a8ad60aae37ecff8511365ee74648eb8c14316a2db6beb1f9a1ba8e5db4d7c7`，completed-methods.csv `2e483dba12476b01d4602e45275863615a7adc9f35a6ea3c3a7cfb482161502b`。

### Stage 2 主表快照，12 月 16 日 01:29:15 北京时间

- 已完成 82/120 组，35 组执行中或等待原卡，2 组处于中断状态，1 组待领取。共 519/720 个完整方法点，包含结算组的 478 个，另有 31 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 27/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 54/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 1 组，累计派发 4328 次，竞争告警 2616 次，自动恢复 2285 次。A10 绑定 85 组，结算 75 组，累计派发 195 次，竞争告警 43 次，自动恢复 39 次。
- 新结算组按同卡整批吞吐比较。Ouro-2.6B-Thinking MATH-500 B=16 greedy（a13 · 9fea3133）最快 LCSH 1484.85 tok/s，2.40×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `e7e4df35b178e54a4a340e89ca6b3b5419fbfa7f9c9cc1936a65d5cc7a2edc8b`，summary.csv `7d95818614188cfab9ae216869a1c99dca37a3f6d207107c997280f693a2dcbf`，completed-methods.csv `408013610fba9615d84b92e073a5ea09f839ea6df6bcf7b9bf369dad55c72e9c`。

### 2026-12-16 01:29 北京时间，首次实测检验旧汇总器兼容逻辑

- A13 GPU-9fea3133 的 Ouro-2.6B-Thinking MATH-500 B=16 Greedy 完成测量。01:28:08 冻结版双机入口在全局汇总 A10 记录时抛出 Hardware provenance missing，调用链为 dispatch.py:175、report.py:544、report.py:568。01:29:05 前新版 CPU 发布端已取得原组锁并逐批复算匹配。异常原文以同目录 `failure-legacy-report-95b5a40249c868c76cafbb6f1db6862f165ab895fc05c5445e7ece34b554d2e5.json` 归档。前后 `result.json` SHA256 均为 `f88c81b7414f801b9682b82c2996dab66a7ddee96ba7904275e55392bb9c1cbf`，没有重启推理。
- 01:29:15 完整结算并在 `638f79d7f295520b6d44fc25f5348c6d8853308f` 同步。31 个 B=16 整批和 B=4 尾批共 500 条，每方法各两行，7 方法共 14 行。现场仅两项已知 OOM 仍为 failed。

### Stage 2 主表快照，12 月 16 日 01:31:20 北京时间

- 已完成 82/120 组，35 组执行中或等待原卡，2 组处于中断状态，1 组待领取。共 520/720 个完整方法点，包含结算组的 478 个，另有 31 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 27/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 54/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 1 组，累计派发 4328 次，竞争告警 2616 次，自动恢复 2285 次。A10 绑定 85 组，结算 75 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `e7e4df35b178e54a4a340e89ca6b3b5419fbfa7f9c9cc1936a65d5cc7a2edc8b`，summary.csv `7d95818614188cfab9ae216869a1c99dca37a3f6d207107c997280f693a2dcbf`，completed-methods.csv `5241f1a33595e81ffe3de9f99635114ac7b48132d01e4e8ff2c4bc32885aa3fd`。

### Stage 2 主表快照，12 月 16 日 01:33:25 北京时间

- 已完成 82/120 组，35 组执行中或等待原卡，2 组处于中断状态，1 组待领取。共 521/720 个完整方法点，包含结算组的 478 个，另有 31 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 27/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 54/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 1 组，累计派发 4328 次，竞争告警 2616 次，自动恢复 2285 次。A10 绑定 85 组，结算 75 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `e7e4df35b178e54a4a340e89ca6b3b5419fbfa7f9c9cc1936a65d5cc7a2edc8b`，summary.csv `7d95818614188cfab9ae216869a1c99dca37a3f6d207107c997280f693a2dcbf`，completed-methods.csv `a74f8d01adf28dabf5f271b739cd99924bd941df86bcd89c705b24f18f3c35c0`。

### Stage 2 主表快照，12 月 16 日 01:34:27 北京时间

- 已完成 82/120 组，35 组执行中或等待原卡，2 组处于中断状态，1 组待领取。共 522/720 个完整方法点，包含结算组的 478 个，另有 31 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 27/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 54/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 1 组，累计派发 4328 次，竞争告警 2616 次，自动恢复 2285 次。A10 绑定 85 组，结算 75 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `e7e4df35b178e54a4a340e89ca6b3b5419fbfa7f9c9cc1936a65d5cc7a2edc8b`，summary.csv `7d95818614188cfab9ae216869a1c99dca37a3f6d207107c997280f693a2dcbf`，completed-methods.csv `b9996418dc3e74bb067c9d36055f6b5691d075ad855f497d541283b75f5bb9c7`。

### Stage 2 主表快照，12 月 16 日 01:35:29 北京时间

- 已完成 82/120 组，35 组执行中或等待原卡，2 组处于中断状态，1 组待领取。共 523/720 个完整方法点，包含结算组的 478 个，另有 31 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 27/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 54/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 1 组，累计派发 4328 次，竞争告警 2616 次，自动恢复 2285 次。A10 绑定 85 组，结算 75 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `e7e4df35b178e54a4a340e89ca6b3b5419fbfa7f9c9cc1936a65d5cc7a2edc8b`，summary.csv `7d95818614188cfab9ae216869a1c99dca37a3f6d207107c997280f693a2dcbf`，completed-methods.csv `a16eb17831f8f8954480f2324a963fef5d0d145779fe3a9b7fa500cfbd96867b`。

### Stage 2 主表快照，12 月 16 日 01:36:31 北京时间

- 已完成 82/120 组，35 组执行中或等待原卡，2 组处于中断状态，1 组待领取。共 524/720 个完整方法点，包含结算组的 478 个，另有 31 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 27/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 54/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 1 组，累计派发 4328 次，竞争告警 2616 次，自动恢复 2285 次。A10 绑定 85 组，结算 75 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `e7e4df35b178e54a4a340e89ca6b3b5419fbfa7f9c9cc1936a65d5cc7a2edc8b`，summary.csv `7d95818614188cfab9ae216869a1c99dca37a3f6d207107c997280f693a2dcbf`，completed-methods.csv `189447ae04f730be8cb139d24a1cb787abe2364412d3c00931490d2d26fc417e`。

### Stage 2 主表快照，12 月 16 日 01:37:34 北京时间

- 已完成 82/120 组，35 组执行中或等待原卡，2 组处于中断状态，1 组待领取。共 525/720 个完整方法点，包含结算组的 478 个，另有 31 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 27/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 54/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 1 组，累计派发 4328 次，竞争告警 2616 次，自动恢复 2285 次。A10 绑定 85 组，结算 75 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `e7e4df35b178e54a4a340e89ca6b3b5419fbfa7f9c9cc1936a65d5cc7a2edc8b`，summary.csv `7d95818614188cfab9ae216869a1c99dca37a3f6d207107c997280f693a2dcbf`，completed-methods.csv `5da7b47730a42d9e9fa70d81f10dad6786e17ae372dceea1202dd03e14f97e8c`。

### Stage 2 主表快照，12 月 16 日 01:39:38 北京时间

- 已完成 82/120 组，35 组执行中或等待原卡，2 组处于中断状态，1 组待领取。共 526/720 个完整方法点，包含结算组的 478 个，另有 31 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 27/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 54/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 1 组，累计派发 4328 次，竞争告警 2616 次，自动恢复 2285 次。A10 绑定 85 组，结算 75 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `e7e4df35b178e54a4a340e89ca6b3b5419fbfa7f9c9cc1936a65d5cc7a2edc8b`，summary.csv `7d95818614188cfab9ae216869a1c99dca37a3f6d207107c997280f693a2dcbf`，completed-methods.csv `96d43a37e1fcc18f03b97429d448a71dd1e6a86b161cbb78c3850bc5b0d4b154`。

### Stage 2 主表快照，12 月 16 日 01:41:43 北京时间

- 已完成 82/120 组，35 组执行中或等待原卡，2 组处于中断状态，1 组待领取。共 527/720 个完整方法点，包含结算组的 478 个，另有 31 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 27/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 54/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 1 组，累计派发 4328 次，竞争告警 2616 次，自动恢复 2285 次。A10 绑定 85 组，结算 75 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `e7e4df35b178e54a4a340e89ca6b3b5419fbfa7f9c9cc1936a65d5cc7a2edc8b`，summary.csv `7d95818614188cfab9ae216869a1c99dca37a3f6d207107c997280f693a2dcbf`，completed-methods.csv `dd869b890553c61ff7f6eda6263d8bf46f47916e5a0cf7db0568b3bd0b7b8164`。

### Stage 2 主表快照，12 月 16 日 01:43:57 北京时间

- 已完成 83/120 组，34 组执行中或等待原卡，2 组处于中断状态，1 组待领取。共 528/720 个完整方法点，包含结算组的 485 个，另有 31 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 27/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 54/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 2 组，累计派发 4333 次，竞争告警 2616 次，自动恢复 2285 次。A10 绑定 85 组，结算 75 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 新结算组按同卡整批吞吐比较。Ouro-2.6B-Thinking AIME25 B=1 greedy（a13 · 9fea3133）最快 LCSH 171.52 tok/s，3.70×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `c910c241156467832e1e55b72005040629df19f6e8125c59a8bf6089f2af135f`，summary.csv `e16cb72ee7dc6f424e620bfc91b464ee9190f81be4fbb98a8d8627c213cfe4a8`，completed-methods.csv `8351b50e44d8295383ae40e0e17d3638c6767b925281187ac6cbe74e7d1afb38`。

### Stage 2 主表快照，12 月 16 日 01:47:04 北京时间

- 已完成 83/120 组，34 组执行中或等待原卡，2 组处于中断状态，1 组待领取。共 528/720 个完整方法点，包含结算组的 485 个，另有 32 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 27/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 54/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 2 组，累计派发 4339 次，竞争告警 2616 次，自动恢复 2285 次。A10 绑定 85 组，结算 75 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `c910c241156467832e1e55b72005040629df19f6e8125c59a8bf6089f2af135f`，summary.csv `e16cb72ee7dc6f424e620bfc91b464ee9190f81be4fbb98a8d8627c213cfe4a8`，completed-methods.csv `a401902c31ce678ff95f86d43476dce7d1723d920f6edf1f422d1b01ede6c348`。

### Stage 2 主表快照，12 月 16 日 01:48:07 北京时间

- 已完成 83/120 组，34 组执行中或等待原卡，2 组处于中断状态，1 组待领取。共 529/720 个完整方法点，包含结算组的 485 个，另有 32 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 27/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 54/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 2 组，累计派发 4341 次，竞争告警 2616 次，自动恢复 2285 次。A10 绑定 85 组，结算 75 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `c910c241156467832e1e55b72005040629df19f6e8125c59a8bf6089f2af135f`，summary.csv `e16cb72ee7dc6f424e620bfc91b464ee9190f81be4fbb98a8d8627c213cfe4a8`，completed-methods.csv `63492148dd8e7294608d8d0b71eaeb35e9a074d7b115fc863accf795239dc4a3`。

### Stage 2 主表快照，12 月 16 日 01:54:21 北京时间

- 已完成 83/120 组，34 组执行中或等待原卡，2 组处于中断状态，1 组待领取。共 530/720 个完整方法点，包含结算组的 485 个，另有 33 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 27/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 54/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 2 组，累计派发 4345 次，竞争告警 2616 次，自动恢复 2285 次。A10 绑定 85 组，结算 75 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `c910c241156467832e1e55b72005040629df19f6e8125c59a8bf6089f2af135f`，summary.csv `e16cb72ee7dc6f424e620bfc91b464ee9190f81be4fbb98a8d8627c213cfe4a8`，completed-methods.csv `7b20578ea29021cd7b4436c3ebfb6bc9ef7dfd0a9d6dd999c9d01555b7f7f0dc`。

### Stage 2 主表快照，12 月 16 日 01:55:24 北京时间

- 已完成 83/120 组，34 组执行中或等待原卡，2 组处于中断状态，1 组待领取。共 531/720 个完整方法点，包含结算组的 485 个，另有 32 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 27/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 54/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 2 组，累计派发 4349 次，竞争告警 2616 次，自动恢复 2285 次。A10 绑定 85 组，结算 75 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `c910c241156467832e1e55b72005040629df19f6e8125c59a8bf6089f2af135f`，summary.csv `e16cb72ee7dc6f424e620bfc91b464ee9190f81be4fbb98a8d8627c213cfe4a8`，completed-methods.csv `a64cc696dc6bad0f818ca93c5a534f535f0b00e73a14e81235cc0d15e3c17d7a`。

### Stage 2 主表快照，12 月 16 日 01:56:26 北京时间

- 已完成 83/120 组，34 组执行中或等待原卡，2 组处于中断状态，1 组待领取。共 532/720 个完整方法点，包含结算组的 485 个，另有 31 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 27/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 54/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 2 组，累计派发 4352 次，竞争告警 2616 次，自动恢复 2285 次。A10 绑定 85 组，结算 75 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `c910c241156467832e1e55b72005040629df19f6e8125c59a8bf6089f2af135f`，summary.csv `e16cb72ee7dc6f424e620bfc91b464ee9190f81be4fbb98a8d8627c213cfe4a8`，completed-methods.csv `369e2b44fd12cdadde77efcf3d5a42b1db63fb48e536ae54fc19a98ea9afe1f1`。

### Stage 2 主表快照，12 月 16 日 01:58:30 北京时间

- 已完成 83/120 组，33 组执行中或等待原卡，3 组处于中断状态，1 组待领取。共 533/720 个完整方法点，包含结算组的 485 个，另有 30 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 27/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 54/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 2 组，累计派发 4358 次，竞争告警 2617 次，自动恢复 2285 次。A10 绑定 85 组，结算 75 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `34ede09e4d2d2d3781d7575b288cf1b4fc323eec6a90eddde400186a940aefa4`，summary.csv `e16cb72ee7dc6f424e620bfc91b464ee9190f81be4fbb98a8d8627c213cfe4a8`，completed-methods.csv `e0454aadf20c012a52004cccd0850f9315873b26e78fae5eae735b4d74c4b077`。

### Stage 2 主表快照，12 月 16 日 02:00:46 北京时间

- 已完成 83/120 组，34 组执行中或等待原卡，2 组处于中断状态，1 组待领取。共 534/720 个完整方法点，包含结算组的 485 个，另有 30 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 27/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 54/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 2 组，累计派发 4361 次，竞争告警 2619 次，自动恢复 2286 次。A10 绑定 85 组，结算 75 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `c910c241156467832e1e55b72005040629df19f6e8125c59a8bf6089f2af135f`，summary.csv `e16cb72ee7dc6f424e620bfc91b464ee9190f81be4fbb98a8d8627c213cfe4a8`，completed-methods.csv `51589566ae3deba7eca8a7c59042f6ad47edea135efe755cd0b3c6977f3365f1`。

### Stage 2 主表快照，12 月 16 日 02:08:19 北京时间

- 已完成 83/120 组，34 组执行中或等待原卡，2 组处于中断状态，1 组待领取。共 535/720 个完整方法点，包含结算组的 485 个，另有 30 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 27/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 54/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 2 组，累计派发 4382 次，竞争告警 2628 次，自动恢复 2291 次。A10 绑定 85 组，结算 75 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `c910c241156467832e1e55b72005040629df19f6e8125c59a8bf6089f2af135f`，summary.csv `e16cb72ee7dc6f424e620bfc91b464ee9190f81be4fbb98a8d8627c213cfe4a8`，completed-methods.csv `04450f56dc0e7d5f44595a37de15781871a5e7fa1db26c1c9a0caa72c15e4851`。

### Stage 2 主表快照，12 月 16 日 02:10:28 北京时间

- 已完成 83/120 组，34 组执行中或等待原卡，2 组处于中断状态，1 组待领取。共 536/720 个完整方法点，包含结算组的 485 个，另有 30 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 27/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 54/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 2 组，累计派发 4390 次，竞争告警 2632 次，自动恢复 2294 次。A10 绑定 85 组，结算 75 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `c910c241156467832e1e55b72005040629df19f6e8125c59a8bf6089f2af135f`，summary.csv `e16cb72ee7dc6f424e620bfc91b464ee9190f81be4fbb98a8d8627c213cfe4a8`，completed-methods.csv `d983c887f2de2b88c3c95af5270690fbb0cf8287656ae6ff089816c458e75be6`。

### Stage 2 主表快照，12 月 16 日 02:28:07 北京时间

- 已完成 83/120 组，34 组执行中或等待原卡，2 组处于中断状态，1 组待领取。共 537/720 个完整方法点，包含结算组的 485 个，另有 30 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 27/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 54/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 2 组，累计派发 4465 次，竞争告警 2658 次，自动恢复 2313 次。A10 绑定 85 组，结算 75 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `c910c241156467832e1e55b72005040629df19f6e8125c59a8bf6089f2af135f`，summary.csv `e16cb72ee7dc6f424e620bfc91b464ee9190f81be4fbb98a8d8627c213cfe4a8`，completed-methods.csv `da93d16becaa621990cffca8e840737bc1e6314cebc7aec734ae7e3059ff35cf`。

### Stage 2 主表快照，12 月 16 日 02:30:11 北京时间

- 已完成 83/120 组，34 组执行中或等待原卡，2 组处于中断状态，1 组待领取。共 538/720 个完整方法点，包含结算组的 485 个，另有 29 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 27/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 54/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 2 组，累计派发 4478 次，竞争告警 2658 次，自动恢复 2313 次。A10 绑定 85 组，结算 75 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `c910c241156467832e1e55b72005040629df19f6e8125c59a8bf6089f2af135f`，summary.csv `e16cb72ee7dc6f424e620bfc91b464ee9190f81be4fbb98a8d8627c213cfe4a8`，completed-methods.csv `529ee47d26d9112c31a27900ab4ce50b06326133d72b63458808724c208c3a37`。

### Stage 2 主表快照，12 月 16 日 02:31:13 北京时间

- 已完成 83/120 组，34 组执行中或等待原卡，2 组处于中断状态，1 组待领取。共 539/720 个完整方法点，包含结算组的 485 个，另有 28 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 27/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 54/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 2 组，累计派发 4487 次，竞争告警 2658 次，自动恢复 2313 次。A10 绑定 85 组，结算 75 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `c910c241156467832e1e55b72005040629df19f6e8125c59a8bf6089f2af135f`，summary.csv `e16cb72ee7dc6f424e620bfc91b464ee9190f81be4fbb98a8d8627c213cfe4a8`，completed-methods.csv `77de3bce695bff6618b0403c78cff25c5319a2892efaad75920d20eba6172b92`。

### Stage 2 主表快照，12 月 16 日 02:32:16 北京时间

- 已完成 83/120 组，34 组执行中或等待原卡，2 组处于中断状态，1 组待领取。共 540/720 个完整方法点，包含结算组的 485 个，另有 27 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 27/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 54/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 2 组，累计派发 4492 次，竞争告警 2658 次，自动恢复 2313 次。A10 绑定 85 组，结算 75 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `c910c241156467832e1e55b72005040629df19f6e8125c59a8bf6089f2af135f`，summary.csv `e16cb72ee7dc6f424e620bfc91b464ee9190f81be4fbb98a8d8627c213cfe4a8`，completed-methods.csv `a584443f9dd255d1a58b1cac1bf6d53053372eb94bb40be6984436c56799c66b`。

### Stage 2 主表快照，12 月 16 日 02:34:20 北京时间

- 已完成 83/120 组，34 组执行中或等待原卡，2 组处于中断状态，1 组待领取。共 541/720 个完整方法点，包含结算组的 485 个，另有 26 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 27/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 54/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 20 组，结算 2 组，累计派发 4496 次，竞争告警 2658 次，自动恢复 2313 次。A10 绑定 85 组，结算 75 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `c910c241156467832e1e55b72005040629df19f6e8125c59a8bf6089f2af135f`，summary.csv `e16cb72ee7dc6f424e620bfc91b464ee9190f81be4fbb98a8d8627c213cfe4a8`，completed-methods.csv `1d7bf2f162db813f16d373468b5bb982870e621273b19074b00c6c39118b872c`。

### Stage 2 主表快照，12 月 16 日 02:35:22 北京时间

- 已完成 84/120 组，34 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 542/720 个完整方法点，包含结算组的 490 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 27/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 54/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 3 组，累计派发 4504 次，竞争告警 2658 次，自动恢复 2313 次。A10 绑定 85 组，结算 75 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 新结算组按同卡整批吞吐比较。Huginn-3.5B HumanEval B=16 greedy（a13 · 9fea3133）最快 FG Cost 308.19 tok/s，2.24×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `5e073fa5942d64a236e9a54b246b84b3f5db7522a4bd936a1feb0e9e2afeb8d0`，summary.csv `26dd39ce6e848951ea404d2387c2e3f5abdfe1f403c6b5129199ff296f33a632`，completed-methods.csv `29fffc100525ffa5eb09e838ac5cb1b7c20373fd77f5832ce670fca1d93b90e1`。

### Stage 2 主表快照，12 月 16 日 02:36:24 北京时间

- 已完成 84/120 组，34 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 543/720 个完整方法点，包含结算组的 490 个，另有 24 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 27/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 54/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 3 组，累计派发 4510 次，竞争告警 2658 次，自动恢复 2313 次。A10 绑定 85 组，结算 75 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `5e073fa5942d64a236e9a54b246b84b3f5db7522a4bd936a1feb0e9e2afeb8d0`，summary.csv `26dd39ce6e848951ea404d2387c2e3f5abdfe1f403c6b5129199ff296f33a632`，completed-methods.csv `3f8105b6c67e9125ea3722feab3140ac894d0370c5cc8e5b59288cb6fa361d02`。

### Stage 2 主表快照，12 月 16 日 02:39:44 北京时间

- 已完成 86/120 组，32 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 545/720 个完整方法点，包含结算组的 500 个，另有 23 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 27/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 54/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 4 组，累计派发 4511 次，竞争告警 2658 次，自动恢复 2313 次。A10 绑定 85 组，结算 76 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 新结算组按同卡整批吞吐比较。Huginn-3.5B GSM8K B=1 greedy（a10 · 148b5edb）最快 LCS 42.10 tok/s，3.15×。Huginn-3.5B HumanEval B=16 sampling（a13 · 5c246b45）最快 FG Cost 235.83 tok/s，1.76×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `1143a489f83ed33c370991aba7d16431bc41e9e44c493f40c476bc891cb0fd1e`，summary.csv `9e6aef8c3c3fea7b9cff5db7ac7d1cff53788feea01e2e409d16a460fe7e1f35`，completed-methods.csv `6f90c069daf5f5c728f5a595c9176d1eadcb51d5a902040e0e50b5b09f7d27e9`。

### Stage 2 主表快照，12 月 16 日 02:42:52 北京时间

- 已完成 86/120 组，32 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 546/720 个完整方法点，包含结算组的 500 个，另有 23 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 27/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 54/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 4 组，累计派发 4511 次，竞争告警 2658 次，自动恢复 2313 次。A10 绑定 85 组，结算 76 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `1143a489f83ed33c370991aba7d16431bc41e9e44c493f40c476bc891cb0fd1e`，summary.csv `9e6aef8c3c3fea7b9cff5db7ac7d1cff53788feea01e2e409d16a460fe7e1f35`，completed-methods.csv `673888e5846469d189649f6f66a5165b8426305f5c15638676f63dd0b6713136`。

### Stage 2 主表快照，12 月 16 日 02:53:18 北京时间

- 已完成 86/120 组，32 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 547/720 个完整方法点，包含结算组的 500 个，另有 23 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 27/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 54/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 4 组，累计派发 4511 次，竞争告警 2658 次，自动恢复 2313 次。A10 绑定 85 组，结算 76 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `1143a489f83ed33c370991aba7d16431bc41e9e44c493f40c476bc891cb0fd1e`，summary.csv `9e6aef8c3c3fea7b9cff5db7ac7d1cff53788feea01e2e409d16a460fe7e1f35`，completed-methods.csv `c469634eadf65442fbbd29775ab93cf115c6999dba715cbfd2732ea715b20af9`。

### Stage 2 主表快照，12 月 16 日 02:55:23 北京时间

- 已完成 86/120 组，32 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 548/720 个完整方法点，包含结算组的 500 个，另有 23 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 27/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 54/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 4 组，累计派发 4511 次，竞争告警 2658 次，自动恢复 2313 次。A10 绑定 85 组，结算 76 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `1143a489f83ed33c370991aba7d16431bc41e9e44c493f40c476bc891cb0fd1e`，summary.csv `9e6aef8c3c3fea7b9cff5db7ac7d1cff53788feea01e2e409d16a460fe7e1f35`，completed-methods.csv `c7743ec556cbeb3a502bec8f4a267f55064ecacab959ff27e3b84b0758abfbae`。

### Stage 2 主表快照，12 月 16 日 03:00:34 北京时间

- 已完成 87/120 组，31 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 549/720 个完整方法点，包含结算组的 505 个，另有 23 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 27/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 54/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 4 组，累计派发 4511 次，竞争告警 2658 次，自动恢复 2313 次。A10 绑定 85 组，结算 77 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 新结算组按同卡整批吞吐比较。Raven-Llama-3.2 GSM8K B=1 sampling（a10 · 82009e07）最快 LCS 142.67 tok/s，3.90×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `5c5f2a76bd1668aa82415de9d7669c54f628cc70ac852bcbbaa7396a43b32b9f`，summary.csv `2cf798b4dacdd38821e8a9c4d7079bafb4840868579ea8c6f7e052df80801abe`，completed-methods.csv `0fb2bcce4da8c8e6d4aeb0e1a8f214693eda27b00883684ebd0a62db3448649b`。

### Stage 2 主表快照，12 月 16 日 03:04:47 北京时间

- 已完成 87/120 组，31 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 550/720 个完整方法点，包含结算组的 505 个，另有 23 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 27/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 55/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 4 组，累计派发 4511 次，竞争告警 2658 次，自动恢复 2313 次。A10 绑定 85 组，结算 77 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `5c5f2a76bd1668aa82415de9d7669c54f628cc70ac852bcbbaa7396a43b32b9f`，summary.csv `2cf798b4dacdd38821e8a9c4d7079bafb4840868579ea8c6f7e052df80801abe`，completed-methods.csv `ef6d043fe28901e5168ba762cce1e9088ea30f7b64415c040f909ecbbe437b03`。

### Stage 2 主表快照，12 月 16 日 03:07:03 北京时间

- 已完成 88/120 组，30 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 551/720 个完整方法点，包含结算组的 512 个，另有 23 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 27/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 55/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 5 组，累计派发 4512 次，竞争告警 2658 次，自动恢复 2313 次。A10 绑定 85 组，结算 77 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 新结算组按同卡整批吞吐比较。Ouro-2.6B-Thinking MBPP B=1 sampling（a13 · 5c246b45）最快 LCSH 124.55 tok/s，2.68×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `b721b60942eb2e358144799d3fa381d0c6cc4d5534caffb4aae6c0fa2d9daeac`，summary.csv `1f96be6ede4ebb45b119261666b23a5beefc7e428db719e2b4870a8207788eb8`，completed-methods.csv `d324eefe551edd891f50df06c0c36e9843812c19b32efee19883c57623e57b8c`。

### Stage 2 主表快照，12 月 16 日 03:19:55 北京时间

- 已完成 88/120 组，30 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 552/720 个完整方法点，包含结算组的 512 个，另有 23 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 27/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 55/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 5 组，累计派发 4513 次，竞争告警 2660 次，自动恢复 2315 次。A10 绑定 85 组，结算 77 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `b721b60942eb2e358144799d3fa381d0c6cc4d5534caffb4aae6c0fa2d9daeac`，summary.csv `1f96be6ede4ebb45b119261666b23a5beefc7e428db719e2b4870a8207788eb8`，completed-methods.csv `873c3e444b60a7ed12ad6640f55acca7369f517f93e648c3b759ca6a868f3e16`。

### Stage 2 主表快照，12 月 16 日 03:32:22 北京时间

- 已完成 88/120 组，30 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 553/720 个完整方法点，包含结算组的 512 个，另有 23 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 27/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 55/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 5 组，累计派发 4515 次，竞争告警 2661 次，自动恢复 2316 次。A10 绑定 85 组，结算 77 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `b721b60942eb2e358144799d3fa381d0c6cc4d5534caffb4aae6c0fa2d9daeac`，summary.csv `1f96be6ede4ebb45b119261666b23a5beefc7e428db719e2b4870a8207788eb8`，completed-methods.csv `cafceeebd4f5fdf9429b1b2a1c2e3bd773e573c23f1d1c5dc076cfe560e7abec`。

### Stage 2 主表快照，12 月 16 日 03:37:33 北京时间

- 已完成 88/120 组，30 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 554/720 个完整方法点，包含结算组的 512 个，另有 23 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 27/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 55/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 5 组，累计派发 4515 次，竞争告警 2661 次，自动恢复 2316 次。A10 绑定 85 组，结算 77 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `b721b60942eb2e358144799d3fa381d0c6cc4d5534caffb4aae6c0fa2d9daeac`，summary.csv `1f96be6ede4ebb45b119261666b23a5beefc7e428db719e2b4870a8207788eb8`，completed-methods.csv `2f5d4eeabefc58ff3710e8c0367f60356d232f2562885d4ac62c7875d9d67d73`。

### Stage 2 主表快照，12 月 16 日 03:41:42 北京时间

- 已完成 88/120 组，30 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 555/720 个完整方法点，包含结算组的 512 个，另有 23 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 27/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 55/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 5 组，累计派发 4515 次，竞争告警 2661 次，自动恢复 2316 次。A10 绑定 85 组，结算 77 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `b721b60942eb2e358144799d3fa381d0c6cc4d5534caffb4aae6c0fa2d9daeac`，summary.csv `1f96be6ede4ebb45b119261666b23a5beefc7e428db719e2b4870a8207788eb8`，completed-methods.csv `e08fc262fb4505043652e5ce628aa3a9366b14b72e6ae9bf1588bd04dcfde3da`。

### Stage 2 主表快照，12 月 16 日 03:51:03 北京时间

- 已完成 88/120 组，30 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 556/720 个完整方法点，包含结算组的 512 个，另有 23 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 27/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 55/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 5 组，累计派发 4516 次，竞争告警 2662 次，自动恢复 2316 次。A10 绑定 85 组，结算 77 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `b721b60942eb2e358144799d3fa381d0c6cc4d5534caffb4aae6c0fa2d9daeac`，summary.csv `1f96be6ede4ebb45b119261666b23a5beefc7e428db719e2b4870a8207788eb8`，completed-methods.csv `a750b0f0b23ce26e9f190bb827b7e505c7a08fe4efaeaebcd2a6dd5fdb0fbf41`。

### Stage 2 主表快照，12 月 16 日 03:57:16 北京时间

- 已完成 89/120 组，29 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 558/720 个完整方法点，包含结算组的 517 个，另有 23 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 27/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 55/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 5 组，累计派发 4516 次，竞争告警 2662 次，自动恢复 2316 次。A10 绑定 85 组，结算 78 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 新结算组按同卡整批吞吐比较。Huginn-3.5B GSM8K B=1 sampling（a10 · e6c98e24）最快 LCS 37.85 tok/s，2.84×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `f0ed7e0f7bad8a9b355d302b3c7c4520318ffbf52fb1007862812ceb978362e7`，summary.csv `bed3d0b6f9ad25f7e2ab8a0edcca17e7bc009758ed847656b924d458ff839608`，completed-methods.csv `41e8e4e7516f6335dd8a79c80f1645b1d873d3d933253d3fa60f613a44ff1666`。

### Stage 2 主表快照，12 月 16 日 04:01:36 北京时间

- 已完成 90/120 组，28 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 559/720 个完整方法点，包含结算组的 524 个，另有 23 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 27/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 55/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 6 组，累计派发 4516 次，竞争告警 2662 次，自动恢复 2316 次。A10 绑定 85 组，结算 78 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 新结算组按同卡整批吞吐比较。Ouro-2.6B-Thinking MT-Bench B=1 greedy（a13 · 5c246b45）最快 LCSH 128.41 tok/s，2.76×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `e1f18d35d9816e3ddb812824ae68f28977deeef322324b94d79d1fe4a4416f6a`，summary.csv `6cd18fc8d09444cecf7d72628bcda47e403f70c1370f8906e7a8a3dec85a28f7`，completed-methods.csv `321d0e84c6ad707b0551125f2321f020e75e7c3b4b42d5fcf33f2cbc1b71a2ec`。

### Stage 2 主表快照，12 月 16 日 04:16:06 北京时间

- 已完成 91/120 组，27 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 560/720 个完整方法点，包含结算组的 531 个，另有 23 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 28/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 56/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 6 组，累计派发 4516 次，竞争告警 2662 次，自动恢复 2316 次。A10 绑定 85 组，结算 79 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 新结算组按同卡整批吞吐比较。Ouro-1.4B-Thinking BBH B=1 greedy（a10 · 28724466）最快 FG Fixed 250.23 tok/s，2.82×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `6dfc4f3f403be3ddbdce7f7a2e0441b77dcfb17e95435cf4ab1024886e077101`，summary.csv `29a9b7077b6fdd9ff8599a65ca45475feba68dc9ce8d0444a838e42523030a08`，completed-methods.csv `a882a4abea256e16352af57077cdfcb6e19300bb6eca5fa8e2eda32f41b68c0f`。

### Stage 2 主表快照，12 月 16 日 04:30:45 北京时间

- 已完成 91/120 组，27 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 561/720 个完整方法点，包含结算组的 531 个，另有 23 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 28/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 56/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 6 组，累计派发 4516 次，竞争告警 2662 次，自动恢复 2316 次。A10 绑定 85 组，结算 79 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `6dfc4f3f403be3ddbdce7f7a2e0441b77dcfb17e95435cf4ab1024886e077101`，summary.csv `29a9b7077b6fdd9ff8599a65ca45475feba68dc9ce8d0444a838e42523030a08`，completed-methods.csv `02fbb98e4ece1c86a26d43917573501e032a461b3812a389c17bead3f3ead218`。

### Stage 2 主表快照，12 月 16 日 05:12:28 北京时间

- 已完成 91/120 组，27 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 562/720 个完整方法点，包含结算组的 531 个，另有 23 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 28/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 56/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 6 组，累计派发 4516 次，竞争告警 2662 次，自动恢复 2316 次。A10 绑定 85 组，结算 79 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `6dfc4f3f403be3ddbdce7f7a2e0441b77dcfb17e95435cf4ab1024886e077101`，summary.csv `29a9b7077b6fdd9ff8599a65ca45475feba68dc9ce8d0444a838e42523030a08`，completed-methods.csv `bf733ced64cb11a39e5e4c4df5b92d936975d17e011a484ee5bf03d5b1ade9a4`。

### Stage 2 主表快照，12 月 16 日 06:01:19 北京时间

- 已完成 91/120 组，27 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 563/720 个完整方法点，包含结算组的 531 个，另有 23 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 28/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 56/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 6 组，累计派发 4516 次，竞争告警 2662 次，自动恢复 2316 次。A10 绑定 85 组，结算 79 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `6dfc4f3f403be3ddbdce7f7a2e0441b77dcfb17e95435cf4ab1024886e077101`，summary.csv `29a9b7077b6fdd9ff8599a65ca45475feba68dc9ce8d0444a838e42523030a08`，completed-methods.csv `22f7139a6b95b996583f26304b5893e7e3b407e55ee65f1ce9a75c8e4dd4f7a9`。

### Stage 2 主表快照，12 月 16 日 06:02:26 北京时间

- 已完成 91/120 组，27 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 564/720 个完整方法点，包含结算组的 531 个，另有 23 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 28/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 56/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 6 组，累计派发 4516 次，竞争告警 2662 次，自动恢复 2316 次。A10 绑定 85 组，结算 79 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `6dfc4f3f403be3ddbdce7f7a2e0441b77dcfb17e95435cf4ab1024886e077101`，summary.csv `29a9b7077b6fdd9ff8599a65ca45475feba68dc9ce8d0444a838e42523030a08`，completed-methods.csv `4f8d9d08d077969a215ba020ee1955c1c0e737e38c616a36c49ba9622474ee93`。

### Stage 2 主表快照，12 月 16 日 06:22:15 北京时间

- 已完成 91/120 组，27 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 565/720 个完整方法点，包含结算组的 531 个，另有 23 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 28/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 56/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 6 组，累计派发 4516 次，竞争告警 2662 次，自动恢复 2316 次。A10 绑定 85 组，结算 79 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `6dfc4f3f403be3ddbdce7f7a2e0441b77dcfb17e95435cf4ab1024886e077101`，summary.csv `29a9b7077b6fdd9ff8599a65ca45475feba68dc9ce8d0444a838e42523030a08`，completed-methods.csv `3575348e4e7a85060e9d799dfa0b0e68f909dd59f4f30f7565ecbf15bc03fd32`。

### Stage 2 主表快照，12 月 16 日 06:28:29 北京时间

- 已完成 91/120 组，27 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 566/720 个完整方法点，包含结算组的 531 个，另有 22 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 28/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 56/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 6 组，累计派发 4523 次，竞争告警 2663 次，自动恢复 2317 次。A10 绑定 85 组，结算 79 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `6dfc4f3f403be3ddbdce7f7a2e0441b77dcfb17e95435cf4ab1024886e077101`，summary.csv `29a9b7077b6fdd9ff8599a65ca45475feba68dc9ce8d0444a838e42523030a08`，completed-methods.csv `8b6980f511bc524a350fa2227bc9d3ceb78990bddf7583b0ffdfd242bcfc8ecc`。

### Stage 2 主表快照，12 月 16 日 06:30:33 北京时间

- 已完成 91/120 组，27 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 567/720 个完整方法点，包含结算组的 531 个，另有 21 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 28/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 56/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 6 组，累计派发 4530 次，竞争告警 2663 次，自动恢复 2317 次。A10 绑定 85 组，结算 79 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `6dfc4f3f403be3ddbdce7f7a2e0441b77dcfb17e95435cf4ab1024886e077101`，summary.csv `29a9b7077b6fdd9ff8599a65ca45475feba68dc9ce8d0444a838e42523030a08`，completed-methods.csv `1c8fb637eae1366f49914751b459aeaf0cc4191272d75d8359e81225020af8b3`。

### Stage 2 主表快照，12 月 16 日 06:32:38 北京时间

- 已完成 91/120 组，27 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 568/720 个完整方法点，包含结算组的 531 个，另有 20 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 28/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 56/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 6 组，累计派发 4537 次，竞争告警 2663 次，自动恢复 2317 次。A10 绑定 85 组，结算 79 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `6dfc4f3f403be3ddbdce7f7a2e0441b77dcfb17e95435cf4ab1024886e077101`，summary.csv `29a9b7077b6fdd9ff8599a65ca45475feba68dc9ce8d0444a838e42523030a08`，completed-methods.csv `c7682d7cf18b896a2da2a5291c6f91af3dd84ddafaf3ebe3ada3cb5b71c9747f`。

### Stage 2 主表快照，12 月 16 日 06:35:45 北京时间

- 已完成 92/120 组，26 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 569/720 个完整方法点，包含结算组的 536 个，另有 19 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 28/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 56/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 7 组，累计派发 4538 次，竞争告警 2663 次，自动恢复 2317 次。A10 绑定 85 组，结算 79 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 新结算组按同卡整批吞吐比较。Raven-Llama-3.2 HumanEval B=16 greedy（a13 · 16632623）最快 LCS 1447.72 tok/s，2.78×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `4be282ee78b7e5d18e5d6218acab8998d2f32797ff5babfd9c8ab3dadf898d5e`，summary.csv `2cedbc91b21fa060b4e9ec973c4c6a5ac3b87413701ba06b7df76f71fa93ccf3`，completed-methods.csv `d27fd9c9121b316a3eb306da2f8b7ae3bf1fdd29ac9252951a6f0a1b14577288`。

### Stage 2 主表快照，12 月 16 日 06:58:50 北京时间

- 已完成 92/120 组，26 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 570/720 个完整方法点，包含结算组的 536 个，另有 19 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 28/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 56/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 7 组，累计派发 4542 次，竞争告警 2667 次，自动恢复 2321 次。A10 绑定 85 组，结算 79 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `4be282ee78b7e5d18e5d6218acab8998d2f32797ff5babfd9c8ab3dadf898d5e`，summary.csv `2cedbc91b21fa060b4e9ec973c4c6a5ac3b87413701ba06b7df76f71fa93ccf3`，completed-methods.csv `f77c89aa86415b7ff2d0a71770fc21a26917ae60e4d980749b4c942a325ab676`。

### Stage 2 主表快照，12 月 16 日 07:10:21 北京时间

- 已完成 92/120 组，26 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 571/720 个完整方法点，包含结算组的 536 个，另有 19 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 28/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 56/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 7 组，累计派发 4542 次，竞争告警 2667 次，自动恢复 2321 次。A10 绑定 85 组，结算 79 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `4be282ee78b7e5d18e5d6218acab8998d2f32797ff5babfd9c8ab3dadf898d5e`，summary.csv `2cedbc91b21fa060b4e9ec973c4c6a5ac3b87413701ba06b7df76f71fa93ccf3`，completed-methods.csv `a50e3477cb9e9def579611cfa087d7935dfaac9c6cabec0b8cc1e2aab1bff80c`。

### Stage 2 主表快照，12 月 16 日 08:10:39 北京时间

- 已完成 92/120 组，26 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 571/720 个完整方法点，包含结算组的 536 个，另有 19 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 28/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 56/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 7 组，累计派发 4542 次，竞争告警 2667 次，自动恢复 2321 次。A10 绑定 85 组，结算 79 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `4be282ee78b7e5d18e5d6218acab8998d2f32797ff5babfd9c8ab3dadf898d5e`，summary.csv `2cedbc91b21fa060b4e9ec973c4c6a5ac3b87413701ba06b7df76f71fa93ccf3`，completed-methods.csv `a50e3477cb9e9def579611cfa087d7935dfaac9c6cabec0b8cc1e2aab1bff80c`。

### Stage 2 主表快照，12 月 16 日 08:11:47 北京时间

- 已完成 92/120 组，26 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 572/720 个完整方法点，包含结算组的 536 个，另有 19 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 28/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 56/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 7 组，累计派发 4542 次，竞争告警 2667 次，自动恢复 2321 次。A10 绑定 85 组，结算 79 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `4be282ee78b7e5d18e5d6218acab8998d2f32797ff5babfd9c8ab3dadf898d5e`，summary.csv `2cedbc91b21fa060b4e9ec973c4c6a5ac3b87413701ba06b7df76f71fa93ccf3`，completed-methods.csv `fe7086475b5367f2198cd349f56b540f300d6aee517f4048cb0b0e6fca0713b8`。

### Stage 2 主表快照，12 月 16 日 08:20:10 北京时间

- 已完成 92/120 组，26 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 573/720 个完整方法点，包含结算组的 536 个，另有 19 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 28/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 56/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 7 组，累计派发 4542 次，竞争告警 2667 次，自动恢复 2321 次。A10 绑定 85 组，结算 79 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `4be282ee78b7e5d18e5d6218acab8998d2f32797ff5babfd9c8ab3dadf898d5e`，summary.csv `2cedbc91b21fa060b4e9ec973c4c6a5ac3b87413701ba06b7df76f71fa93ccf3`，completed-methods.csv `3103e2f484279ace7f25ee9595b2c73842133dee21c6a5069cada842d8aec827`。

### Stage 2 主表快照，12 月 16 日 08:57:38 北京时间

- 已完成 92/120 组，26 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 574/720 个完整方法点，包含结算组的 536 个，另有 19 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 28/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 56/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 7 组，累计派发 4542 次，竞争告警 2667 次，自动恢复 2321 次。A10 绑定 85 组，结算 79 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `4be282ee78b7e5d18e5d6218acab8998d2f32797ff5babfd9c8ab3dadf898d5e`，summary.csv `2cedbc91b21fa060b4e9ec973c4c6a5ac3b87413701ba06b7df76f71fa93ccf3`，completed-methods.csv `91e35d6e997472ef8e3e8d8d29565680eeee418708621ae9857d5e29fcb15d72`。

### Stage 2 主表快照，12 月 16 日 09:01:52 北京时间

- 已完成 92/120 组，26 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 575/720 个完整方法点，包含结算组的 536 个，另有 19 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 28/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 56/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 7 组，累计派发 4543 次，竞争告警 2667 次，自动恢复 2321 次。A10 绑定 85 组，结算 79 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `4be282ee78b7e5d18e5d6218acab8998d2f32797ff5babfd9c8ab3dadf898d5e`，summary.csv `2cedbc91b21fa060b4e9ec973c4c6a5ac3b87413701ba06b7df76f71fa93ccf3`，completed-methods.csv `2127b7195611cf4ccdd035269842596990084bf062f557ac5f6ad16b56c9640a`。

### Stage 2 主表快照，12 月 16 日 09:12:20 北京时间

- 已完成 92/120 组，26 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 576/720 个完整方法点，包含结算组的 536 个，另有 19 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 28/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 56/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 7 组，累计派发 4546 次，竞争告警 2667 次，自动恢复 2321 次。A10 绑定 85 组，结算 79 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `4be282ee78b7e5d18e5d6218acab8998d2f32797ff5babfd9c8ab3dadf898d5e`，summary.csv `2cedbc91b21fa060b4e9ec973c4c6a5ac3b87413701ba06b7df76f71fa93ccf3`，completed-methods.csv `a70f9691692cfc9e142fb3b343d4a59b24e822b5b93761e46908f454a2f78cc3`。

### Stage 2 主表快照，12 月 16 日 09:38:22 北京时间

- 已完成 92/120 组，26 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 577/720 个完整方法点，包含结算组的 536 个，另有 19 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 28/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 56/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 7 组，累计派发 4546 次，竞争告警 2667 次，自动恢复 2321 次。A10 绑定 85 组，结算 79 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `4be282ee78b7e5d18e5d6218acab8998d2f32797ff5babfd9c8ab3dadf898d5e`，summary.csv `2cedbc91b21fa060b4e9ec973c4c6a5ac3b87413701ba06b7df76f71fa93ccf3`，completed-methods.csv `b56ea9d6a7647ee9672b49b4da8af9f5ed04eee483f4d32280d6fb0aabe941c3`。

### Stage 2 主表快照，12 月 16 日 10:01:18 北京时间

- 已完成 92/120 组，26 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 578/720 个完整方法点，包含结算组的 536 个，另有 19 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 28/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 57/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 7 组，累计派发 4546 次，竞争告警 2667 次，自动恢复 2321 次。A10 绑定 85 组，结算 79 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `4be282ee78b7e5d18e5d6218acab8998d2f32797ff5babfd9c8ab3dadf898d5e`，summary.csv `2cedbc91b21fa060b4e9ec973c4c6a5ac3b87413701ba06b7df76f71fa93ccf3`，completed-methods.csv `c307d72a5098d84dca51695fa196969b5f88f6fa84ab79a286652848f7700418`。

### Stage 2 主表快照，12 月 16 日 11:01:35 北京时间

- 已完成 92/120 组，26 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 578/720 个完整方法点，包含结算组的 536 个，另有 19 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 28/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 57/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 7 组，累计派发 4546 次，竞争告警 2667 次，自动恢复 2321 次。A10 绑定 85 组，结算 79 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `4be282ee78b7e5d18e5d6218acab8998d2f32797ff5babfd9c8ab3dadf898d5e`，summary.csv `2cedbc91b21fa060b4e9ec973c4c6a5ac3b87413701ba06b7df76f71fa93ccf3`，completed-methods.csv `c307d72a5098d84dca51695fa196969b5f88f6fa84ab79a286652848f7700418`。

### Stage 2 主表快照，12 月 16 日 11:17:15 北京时间

- 已完成 92/120 组，26 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 579/720 个完整方法点，包含结算组的 536 个，另有 19 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 28/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 57/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 7 组，累计派发 4546 次，竞争告警 2668 次，自动恢复 2322 次。A10 绑定 85 组，结算 79 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `4be282ee78b7e5d18e5d6218acab8998d2f32797ff5babfd9c8ab3dadf898d5e`，summary.csv `2cedbc91b21fa060b4e9ec973c4c6a5ac3b87413701ba06b7df76f71fa93ccf3`，completed-methods.csv `21f31c66a8085c18deab5e73ebd10519e7fb2589b2bae6039f50d63f6702469c`。

### Stage 2 主表快照，12 月 16 日 11:24:45 北京时间

- 已完成 93/120 组，24 组执行中或等待原卡，3 组处于中断状态，0 组待领取。共 580/720 个完整方法点，包含结算组的 543 个，另有 19 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 58/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 7 组，累计派发 4549 次，竞争告警 2671 次，自动恢复 2322 次。A10 绑定 85 组，结算 80 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 新结算组按同卡整批吞吐比较。Ouro-1.4B-Thinking BBH B=1 sampling（a10 · 70c9272b）最快 FG Cost 231.63 tok/s，2.66×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `fdeea98e867dd956090688db5c4e603fa0f7c249e1a8766eae5cf75c2b9a9ad7`，summary.csv `e058abfee931d3c14cec4782d6b26f6a6927adcf7dd4371c44262d672a670b53`，completed-methods.csv `fca97b5c6060a35d34ef2007ac68e3bdd4178b059d5d71023db849501260bd3d`。

### Stage 2 运维 38/10，2026-12-16 11:27 北京时间，原卡恢复最后一组 Ouro-1.4B

1. 目的。29/30 组及 58/60 个 v1 方法点已实测。A13 GPU-16632623 的 GSM8K Greedy 原卡队列仍在等待 AR，该卡快速队列指向已经结算的 Raven HumanEval B=16 Greedy，普通队列会先恢复长时的 2.6B BBH。
2. 步骤。复用正在运行的 A13 双机快速调度器，仅在全表已有绑定、原快速组已完整结算且没有待续 v1 时，允许将已有 1.4B 同卡未完成原组排入快速队列，归档旧指向。若原卡仍在运行任务则等其自然完成或因外部竞争让卡。调度器仍须四项判空和加锁，绝不提前抢占。
3. 范围。本实验 dispatch.py 及 test_paper_a10.py 的 A13 快速队列测试。只调度已有绑定，原始组、配置、模型、Stage 1、GPU 进程和运行时保持不变。
4. 成功标准。A13 快速调度器不重启，旧指向可追溯，仅正确 UUID 在下一次可用时能接续 GSM8K Greedy。已完成、错误设备、未绑定、处于失败或有活动组锁的候选均不可加入。不能竞争未完成的快速队列。
5. 风险。普通执行器和快速执行器同时申请、误改设备、覆盖原队列、外部作业竞争。依靠既有原组原子锁、全局物理卡租约、守护和启动前实查。队列指向不是 GPU 分配凭证。
6. 验证。离线 ruff、compileall、python3 -m unittest，冻结 diff。经 X5 三机复查原环境，A13 模拟队列测试后执行仅排队的命令，核对前后组证据、原卡 UUID、原控制器和保护进程。保留两处 0.88 OOM。

- 38/10 本地验证通过。离线 ruff format、ruff check --isolated --select F,E9、compileall、原九模块 python3 -m unittest 共 56 项、git diff --check、git diff --exit-code f4df24412 -- python/sglang 均退出 0。用临时目录模拟 120 组绑定，验证旧指向未完成、错卡、无保护、故障、工作锁及重复排队不会产生重复启动。

- 38/10 上线。提交 `e7c80b793130b77c1b77f774576b8952be4f6654` 推送及三机共享运维树 git pull --ff-only、冻结运行时比较、三机原保护复检退出 0。A13 在原冻结树、空 CUDA 掩码下通过 test_paper_a10.A10.test_resume_bound_ouro14_only_after_complete_pin。11:29 执行 `dispatch.py main --quick --sha f4df24412d13df3fed18efb5ce4325cfb342a71f --queue-ouro14 main__Ouro-1.4B-Thinking__GSM8K__1__greedy` 退出 0。留用原快速控制器 2685638 和全部保护进程，归档旧指向 `quick/previous/9ad7be8879c06182f84c0200e901379cc00338ca0e9ce08c837852af5e84dc47.json`。GSM8K Greedy 原绑定、full/job.json、full/cases.json 的 SHA256 前后均为 e428fad4e3bc…、1d5082915bc6…、41c58b1f7b74…。A13 GPU-16632623 暂有外部作业，操作仅排队，无 GPU 占用。上一版 A13 BBH Greedy 的让卡已自动恢复，原来的 0.88 OOM 两点照旧保留。
- 11:24 完成 A10 上最后一组 Ouro-1.4B BBH Sampling，Pure DFlash2 151.58、LCSH 189.79、最快 FG Cost 231.63 tok/s，AR 87.04。现 29/30 组已结算，v1 58/60 点，原 22 组 44 个 full 和 16 个 tail 的所有归档值一致，联合摘要仍为 38c6c49b7cbe…，三机 CPU 进度、旧版冻结服务及原组证据均保留。

### Stage 2 主表快照，12 月 16 日 11:28:55 北京时间

- 已完成 93/120 组，25 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 580/720 个完整方法点，包含结算组的 543 个，另有 19 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 58/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 7 组，累计派发 4551 次，竞争告警 2673 次，自动恢复 2323 次。A10 绑定 85 组，结算 80 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `9aa57a2e155de76742473050f6c515b50d035d4cbade5fc5393bc20fe5f05895`，summary.csv `e058abfee931d3c14cec4782d6b26f6a6927adcf7dd4371c44262d672a670b53`，completed-methods.csv `fca97b5c6060a35d34ef2007ac68e3bdd4178b059d5d71023db849501260bd3d`。

### Stage 2 主表快照，12 月 16 日 11:46:42 北京时间

- 已完成 93/120 组，25 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 581/720 个完整方法点，包含结算组的 543 个，另有 19 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 58/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 7 组，累计派发 4568 次，竞争告警 2678 次，自动恢复 2327 次。A10 绑定 85 组，结算 80 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `9aa57a2e155de76742473050f6c515b50d035d4cbade5fc5393bc20fe5f05895`，summary.csv `e058abfee931d3c14cec4782d6b26f6a6927adcf7dd4371c44262d672a670b53`，completed-methods.csv `728230953da20c9e3c14013fb056e62f39971e5da67336fd89d0f67c52f3c238`。

### Stage 2 主表快照，12 月 16 日 12:12:10 北京时间

- 已完成 93/120 组，25 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 582/720 个完整方法点，包含结算组的 543 个，另有 19 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 58/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 7 组，累计派发 4665 次，竞争告警 2707 次，自动恢复 2354 次。A10 绑定 85 组，结算 80 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `9aa57a2e155de76742473050f6c515b50d035d4cbade5fc5393bc20fe5f05895`，summary.csv `e058abfee931d3c14cec4782d6b26f6a6927adcf7dd4371c44262d672a670b53`，completed-methods.csv `fa585c7957790010efc71f7f8563301f110a9e151752ce133777fa2acefd6ed6`。

### Stage 2 主表快照，12 月 16 日 12:13:30 北京时间

- 已完成 93/120 组，25 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 583/720 个完整方法点，包含结算组的 543 个，另有 19 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 58/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 7 组，累计派发 4672 次，竞争告警 2708 次，自动恢复 2355 次。A10 绑定 85 组，结算 80 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `9aa57a2e155de76742473050f6c515b50d035d4cbade5fc5393bc20fe5f05895`，summary.csv `e058abfee931d3c14cec4782d6b26f6a6927adcf7dd4371c44262d672a670b53`，completed-methods.csv `b9b0b1a72d8b4d4e7ea26b2dd18d1beaff8595d16ee918f6f9f75a1004cff76c`。

### Stage 2 主表快照，12 月 16 日 12:14:32 北京时间

- 已完成 94/120 组，24 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 583/720 个完整方法点，包含结算组的 548 个，另有 19 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 58/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 7 组，累计派发 4678 次，竞争告警 2709 次，自动恢复 2356 次。A10 绑定 85 组，结算 81 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 新结算组按同卡整批吞吐比较。Raven-Llama-3.2 BBH B=1 greedy（a10 · 7d4b6573）最快 LCS 158.66 tok/s，4.31×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `f576a5a653da961a2fde8bfaafc0126150303489f122c2da23c42160e74cec1d`，summary.csv `d083b00adc42e2bd94d9615bf7e58f82cae9e3a635205d8280c599184b55ea39`，completed-methods.csv `b9b0b1a72d8b4d4e7ea26b2dd18d1beaff8595d16ee918f6f9f75a1004cff76c`。

### Stage 2 主表快照，12 月 16 日 12:53:19 北京时间

- 已完成 94/120 组，24 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 584/720 个完整方法点，包含结算组的 548 个，另有 19 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 58/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 7 组，累计派发 4704 次，竞争告警 2715 次，自动恢复 2361 次。A10 绑定 85 组，结算 81 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `f576a5a653da961a2fde8bfaafc0126150303489f122c2da23c42160e74cec1d`，summary.csv `d083b00adc42e2bd94d9615bf7e58f82cae9e3a635205d8280c599184b55ea39`，completed-methods.csv `cf40d5b1053cd508f4c5f564721c9ed5a902d9600bda5e62db72649e4f1224a2`。

### Stage 2 主表快照，12 月 16 日 12:55:25 北京时间

- 已完成 94/120 组，24 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 585/720 个完整方法点，包含结算组的 548 个，另有 19 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 58/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 7 组，累计派发 4708 次，竞争告警 2716 次，自动恢复 2361 次。A10 绑定 85 组，结算 81 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `f576a5a653da961a2fde8bfaafc0126150303489f122c2da23c42160e74cec1d`，summary.csv `d083b00adc42e2bd94d9615bf7e58f82cae9e3a635205d8280c599184b55ea39`，completed-methods.csv `905c6fc86402a44f5af58c1f74af45c15ed21497f26f7889289c8c51edcd27c7`。

### Stage 2 主表快照，12 月 16 日 13:21:25 北京时间

- 已完成 94/120 组，24 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 586/720 个完整方法点，包含结算组的 548 个，另有 19 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 58/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 7 组，累计派发 4728 次，竞争告警 2720 次，自动恢复 2365 次。A10 绑定 85 组，结算 81 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `f576a5a653da961a2fde8bfaafc0126150303489f122c2da23c42160e74cec1d`，summary.csv `d083b00adc42e2bd94d9615bf7e58f82cae9e3a635205d8280c599184b55ea39`，completed-methods.csv `350fd125dcc1126259126f08303242b90c8baee8d8d9111fc75d5d32e398babb`。

### Stage 2 主表快照，12 月 16 日 14:21:26 北京时间

- 已完成 94/120 组，24 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 587/720 个完整方法点，包含结算组的 548 个，另有 19 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 58/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 7 组，累计派发 4741 次，竞争告警 2724 次，自动恢复 2369 次。A10 绑定 85 组，结算 81 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `f576a5a653da961a2fde8bfaafc0126150303489f122c2da23c42160e74cec1d`，summary.csv `d083b00adc42e2bd94d9615bf7e58f82cae9e3a635205d8280c599184b55ea39`，completed-methods.csv `1d806bed0f26389f0aaa42f1c1923568bd0c86aa2d7848b93e6d143b74ea7fab`。

### Stage 2 主表快照，12 月 16 日 15:21:48 北京时间

- 已完成 94/120 组，24 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 587/720 个完整方法点，包含结算组的 548 个，另有 19 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 58/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 7 组，累计派发 4745 次，竞争告警 2724 次，自动恢复 2369 次。A10 绑定 85 组，结算 81 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `f576a5a653da961a2fde8bfaafc0126150303489f122c2da23c42160e74cec1d`，summary.csv `d083b00adc42e2bd94d9615bf7e58f82cae9e3a635205d8280c599184b55ea39`，completed-methods.csv `1d806bed0f26389f0aaa42f1c1923568bd0c86aa2d7848b93e6d143b74ea7fab`。

### Stage 2 主表快照，12 月 16 日 15:22:54 北京时间

- 已完成 94/120 组，24 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 588/720 个完整方法点，包含结算组的 548 个，另有 19 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 58/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 7 组，累计派发 4745 次，竞争告警 2724 次，自动恢复 2369 次。A10 绑定 85 组，结算 81 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `f576a5a653da961a2fde8bfaafc0126150303489f122c2da23c42160e74cec1d`，summary.csv `d083b00adc42e2bd94d9615bf7e58f82cae9e3a635205d8280c599184b55ea39`，completed-methods.csv `83f94f807ad75aa7fca66da3f95d4aeb8aa24bc4c865f3f360d1ce6f34383091`。

### Stage 2 主表快照，12 月 16 日 15:23:57 北京时间

- 已完成 95/120 组，23 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 588/720 个完整方法点，包含结算组的 553 个，另有 19 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 58/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 7 组，累计派发 4745 次，竞争告警 2724 次，自动恢复 2369 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 新结算组按同卡整批吞吐比较。Huginn-3.5B BBH B=1 greedy（a10 · cb6f61c7）最快 LCS 38.43 tok/s，2.90×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `e38da2be5c8dfc67a883dc7f04aba253a54472ca81d901c8474847fb6421d804`，summary.csv `cd385fa3654f0765152cc7f2a8418db1b09cfed9e05b4dbc31e11054ed512ee8`，completed-methods.csv `83f94f807ad75aa7fca66da3f95d4aeb8aa24bc4c865f3f360d1ce6f34383091`。

### Stage 2 主表快照，12 月 16 日 15:28:11 北京时间

- 已完成 95/120 组，23 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 589/720 个完整方法点，包含结算组的 553 个，另有 19 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 58/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 7 组，累计派发 4745 次，竞争告警 2724 次，自动恢复 2369 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `e38da2be5c8dfc67a883dc7f04aba253a54472ca81d901c8474847fb6421d804`，summary.csv `cd385fa3654f0765152cc7f2a8418db1b09cfed9e05b4dbc31e11054ed512ee8`，completed-methods.csv `cfe8597bcce8a0d2a4e59163946eeb2563d45678536c24717b61aa4a42a0ce66`。

### Stage 2 主表快照，12 月 16 日 16:23:26 北京时间

- 已完成 95/120 组，23 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 590/720 个完整方法点，包含结算组的 553 个，另有 19 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 58/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 7 组，累计派发 4745 次，竞争告警 2724 次，自动恢复 2369 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `e38da2be5c8dfc67a883dc7f04aba253a54472ca81d901c8474847fb6421d804`，summary.csv `cd385fa3654f0765152cc7f2a8418db1b09cfed9e05b4dbc31e11054ed512ee8`，completed-methods.csv `ebfa48d20f872400c0d5b8104fa54a985add06b9e6a8f78fd25c7bb8d2ec954f`。

### Stage 2 主表快照，12 月 16 日 17:10:43 北京时间

- 已完成 95/120 组，23 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 590/720 个完整方法点，包含结算组的 553 个，另有 20 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 58/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 7 组，累计派发 4782 次，竞争告警 2756 次，自动恢复 2392 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `e38da2be5c8dfc67a883dc7f04aba253a54472ca81d901c8474847fb6421d804`，summary.csv `cd385fa3654f0765152cc7f2a8418db1b09cfed9e05b4dbc31e11054ed512ee8`，completed-methods.csv `f2e6cb7c886c7e91f84719d15ff85b2771e1e58c90a6702e4e30757c4c91d129`。

### Stage 2 主表快照，12 月 16 日 17:11:45 北京时间

- 已完成 95/120 组，22 组执行中或等待原卡，3 组处于中断状态，0 组待领取。共 590/720 个完整方法点，包含结算组的 553 个，另有 21 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 58/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 7 组，累计派发 4783 次，竞争告警 2758 次，自动恢复 2393 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `5ff79b9c25959e1de0b9b277d35a7c970559edacd6745239e098ef48800c534c`，summary.csv `cd385fa3654f0765152cc7f2a8418db1b09cfed9e05b4dbc31e11054ed512ee8`，completed-methods.csv `907b2964b1bf262d63f32afaff7e8c4dcae0331916922c4063f869e70ad7990b`。

### Stage 2 主表快照，12 月 16 日 17:22:10 北京时间

- 已完成 95/120 组，23 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 590/720 个完整方法点，包含结算组的 553 个，另有 22 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 58/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 7 组，累计派发 4801 次，竞争告警 2774 次，自动恢复 2407 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `e38da2be5c8dfc67a883dc7f04aba253a54472ca81d901c8474847fb6421d804`，summary.csv `cd385fa3654f0765152cc7f2a8418db1b09cfed9e05b4dbc31e11054ed512ee8`，completed-methods.csv `86fc7b1ac38b79a82f541ce9c596bfe17f60c6c7396408d7dd9300e1f5611af9`。

### Stage 2 主表快照，12 月 16 日 17:23:17 北京时间

- 已完成 95/120 组，22 组执行中或等待原卡，3 组处于中断状态，0 组待领取。共 591/720 个完整方法点，包含结算组的 553 个，另有 22 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 58/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 7 组，累计派发 4802 次，竞争告警 2775 次，自动恢复 2407 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `142750ee8283129f85b09300900682125502a1710d530e8b1223e41fbcb38318`，summary.csv `cd385fa3654f0765152cc7f2a8418db1b09cfed9e05b4dbc31e11054ed512ee8`，completed-methods.csv `9792be0ad47166fb4a7db716f5b491911c4dd6df2d04efdd7e858e314137a0de`。

### Stage 2 主表快照，12 月 16 日 17:35:00 北京时间

- 已完成 95/120 组，23 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 592/720 个完整方法点，包含结算组的 553 个，另有 22 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 58/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 7 组，累计派发 4845 次，竞争告警 2802 次，自动恢复 2429 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `e38da2be5c8dfc67a883dc7f04aba253a54472ca81d901c8474847fb6421d804`，summary.csv `cd385fa3654f0765152cc7f2a8418db1b09cfed9e05b4dbc31e11054ed512ee8`，completed-methods.csv `d23760dd0719417996b2b22957d3039494ebbeabe7f6beff4716f0b61a3943cb`。

### Stage 2 主表快照，12 月 16 日 17:38:08 北京时间

- 已完成 95/120 组，23 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 592/720 个完整方法点，包含结算组的 553 个，另有 23 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 58/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 7 组，累计派发 4859 次，竞争告警 2806 次，自动恢复 2431 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `e38da2be5c8dfc67a883dc7f04aba253a54472ca81d901c8474847fb6421d804`，summary.csv `cd385fa3654f0765152cc7f2a8418db1b09cfed9e05b4dbc31e11054ed512ee8`，completed-methods.csv `9edea5a47c21cc4b8b264667995c73fc1bea0661fb36d6ba7769b1d15f6b18ec`。

### Stage 2 主表快照，12 月 16 日 17:39:10 北京时间

- 已完成 95/120 组，23 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 592/720 个完整方法点，包含结算组的 553 个，另有 24 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 58/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 7 组，累计派发 4863 次，竞争告警 2807 次，自动恢复 2431 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `e38da2be5c8dfc67a883dc7f04aba253a54472ca81d901c8474847fb6421d804`，summary.csv `cd385fa3654f0765152cc7f2a8418db1b09cfed9e05b4dbc31e11054ed512ee8`，completed-methods.csv `258f74da1fc58e58f96a263240552b4197823ba0946fe0deab4b7c6c7034b49d`。

### Stage 2 主表快照，12 月 16 日 17:44:22 北京时间

- 已完成 95/120 组，22 组执行中或等待原卡，3 组处于中断状态，0 组待领取。共 592/720 个完整方法点，包含结算组的 553 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 58/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 7 组，累计派发 4892 次，竞争告警 2817 次，自动恢复 2434 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `c6f8a72ccfbf4be8ef72f462defe8d749b62a59163e0fe040edcc8f7ecc0cfc4`，summary.csv `cd385fa3654f0765152cc7f2a8418db1b09cfed9e05b4dbc31e11054ed512ee8`，completed-methods.csv `411f43cba2eb0c17fec6f16eafbec2f1aa95f72cf6a462f8d26cf685beef7de3`。

### Stage 2 主表快照，12 月 16 日 17:46:27 北京时间

- 已完成 95/120 组，22 组执行中或等待原卡，3 组处于中断状态，0 组待领取。共 593/720 个完整方法点，包含结算组的 553 个，另有 24 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 58/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 7 组，累计派发 4903 次，竞争告警 2820 次，自动恢复 2434 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `1b0d867745e2ccdcf6f5351b8c4538c39edfad74ad7295a37446cb66262470bb`，summary.csv `cd385fa3654f0765152cc7f2a8418db1b09cfed9e05b4dbc31e11054ed512ee8`，completed-methods.csv `5390c267ffbaf9a549808e39c301ef0931511926e3ecfd29470bebf7126a5e85`。

### Stage 2 主表快照，12 月 16 日 17:51:40 北京时间

- 已完成 95/120 组，23 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 593/720 个完整方法点，包含结算组的 553 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 58/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 7 组，累计派发 4932 次，竞争告警 2829 次，自动恢复 2439 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `e38da2be5c8dfc67a883dc7f04aba253a54472ca81d901c8474847fb6421d804`，summary.csv `cd385fa3654f0765152cc7f2a8418db1b09cfed9e05b4dbc31e11054ed512ee8`，completed-methods.csv `b0b9f7be8d7ecd0b0d0e9a405a91932bc562b71f3b20e360df367b0741f3684f`。

### Stage 2 主表快照，12 月 16 日 17:52:42 北京时间

- 已完成 95/120 组，23 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 594/720 个完整方法点，包含结算组的 553 个，另有 25 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 58/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 7 组，累计派发 4933 次，竞争告警 2829 次，自动恢复 2439 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `e38da2be5c8dfc67a883dc7f04aba253a54472ca81d901c8474847fb6421d804`，summary.csv `cd385fa3654f0765152cc7f2a8418db1b09cfed9e05b4dbc31e11054ed512ee8`，completed-methods.csv `61de9462367317d05cd3e216a94a0d7fb70955e8405cf722d69601682f87e559`。

### Stage 2 主表快照，12 月 16 日 17:53:45 北京时间

- 已完成 95/120 组，23 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 595/720 个完整方法点，包含结算组的 553 个，另有 24 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 58/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 7 组，累计派发 4933 次，竞争告警 2829 次，自动恢复 2439 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `e38da2be5c8dfc67a883dc7f04aba253a54472ca81d901c8474847fb6421d804`，summary.csv `cd385fa3654f0765152cc7f2a8418db1b09cfed9e05b4dbc31e11054ed512ee8`，completed-methods.csv `786373fae8e5314b9108386dd2f65c10a22e55b10ff8b40de0f9a6fc55374625`。

### Stage 2 主表快照，12 月 16 日 17:55:50 北京时间

- 已完成 95/120 组，23 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 596/720 个完整方法点，包含结算组的 553 个，另有 24 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 58/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 7 组，累计派发 4933 次，竞争告警 2829 次，自动恢复 2439 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `e38da2be5c8dfc67a883dc7f04aba253a54472ca81d901c8474847fb6421d804`，summary.csv `cd385fa3654f0765152cc7f2a8418db1b09cfed9e05b4dbc31e11054ed512ee8`，completed-methods.csv `21911233dc9a66cdb814d5130dcbdfe62ad3110dc06011d62467f37ab30d9477`。

### Stage 2 主表快照，12 月 16 日 17:56:52 北京时间

- 已完成 95/120 组，23 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 597/720 个完整方法点，包含结算组的 553 个，另有 23 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 58/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 7 组，累计派发 4933 次，竞争告警 2829 次，自动恢复 2439 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `e38da2be5c8dfc67a883dc7f04aba253a54472ca81d901c8474847fb6421d804`，summary.csv `cd385fa3654f0765152cc7f2a8418db1b09cfed9e05b4dbc31e11054ed512ee8`，completed-methods.csv `2f49d4aa4b20bbd1299114c4868f0951914be35fe783d3cba5e4cbbaa2489ff1`。

### Stage 2 主表快照，12 月 16 日 17:58:57 北京时间

- 已完成 95/120 组，23 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 598/720 个完整方法点，包含结算组的 553 个，另有 23 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 58/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 7 组，累计派发 4933 次，竞争告警 2829 次，自动恢复 2439 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `e38da2be5c8dfc67a883dc7f04aba253a54472ca81d901c8474847fb6421d804`，summary.csv `cd385fa3654f0765152cc7f2a8418db1b09cfed9e05b4dbc31e11054ed512ee8`，completed-methods.csv `a1a4ed16d6e4a3ed0f9cecf507364bef10e04fbaea8357efaa642835885ffbe9`。

### Stage 2 主表快照，12 月 16 日 18:00:00 北京时间

- 已完成 95/120 组，23 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 600/720 个完整方法点，包含结算组的 553 个，另有 23 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 58/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 7 组，累计派发 4936 次，竞争告警 2829 次，自动恢复 2439 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `e38da2be5c8dfc67a883dc7f04aba253a54472ca81d901c8474847fb6421d804`，summary.csv `cd385fa3654f0765152cc7f2a8418db1b09cfed9e05b4dbc31e11054ed512ee8`，completed-methods.csv `eaffc7eda86693b25cffc176e029be1ac5fd931a78ca71ea032009eb6e1057fb`。

### Stage 2 主表快照，12 月 16 日 18:02:17 北京时间

- 已完成 96/120 组，22 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 602/720 个完整方法点，包含结算组的 560 个，另有 22 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 58/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 8 组，累计派发 4939 次，竞争告警 2829 次，自动恢复 2439 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 新结算组按同卡整批吞吐比较。Ouro-2.6B-Thinking HumanEval B=1 greedy（a13 · 59f5ff86）最快 LCSH 161.66 tok/s，3.52×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `0195d8e2ded0640872af7d911bd4594c62ed6c01c9105d6d16ad5d5ca3a11ac7`，summary.csv `91187611a55e434edcbeaf359fff69b4e331ac68466589328ced81e5c557af30`，completed-methods.csv `33e0577fde543f70ef24e47d91d659223669b894113206a5fed9e02b80a141a7`。

### Stage 2 主表快照，12 月 16 日 18:03:30 北京时间

- 已完成 97/120 组，21 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 603/720 个完整方法点，包含结算组的 567 个，另有 21 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 58/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 9 组，累计派发 4940 次，竞争告警 2829 次，自动恢复 2439 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 新结算组按同卡整批吞吐比较。Ouro-2.6B-Thinking MATH-500 B=8 greedy（a13 · 1264edf7）最快 LCSH 932.77 tok/s，2.74×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `589c65c1be7f7eb313caf824fb06ffb712b6ceb3cd430e4b889da7d9ec379e72`，summary.csv `f144aab058c7fc4b5df846e6254eade48198769b8f464efd614d566a54368138`，completed-methods.csv `9ae935815e999115a8e37d3d2eab817af39b926708b029cc19c9d0ca950ad274`。

### Stage 2 主表快照，12 月 16 日 18:04:33 北京时间

- 已完成 97/120 组，21 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 603/720 个完整方法点，包含结算组的 567 个，另有 22 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 58/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 9 组，累计派发 4940 次，竞争告警 2829 次，自动恢复 2439 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `589c65c1be7f7eb313caf824fb06ffb712b6ceb3cd430e4b889da7d9ec379e72`，summary.csv `f144aab058c7fc4b5df846e6254eade48198769b8f464efd614d566a54368138`，completed-methods.csv `e4ec512dc891aee7acaf40ca9466821795121d1951977689805064f3b48500a5`。

### Stage 2 主表快照，12 月 16 日 18:05:35 北京时间

- 已完成 97/120 组，21 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 604/720 个完整方法点，包含结算组的 567 个，另有 21 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 58/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 9 组，累计派发 4940 次，竞争告警 2829 次，自动恢复 2439 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `589c65c1be7f7eb313caf824fb06ffb712b6ceb3cd430e4b889da7d9ec379e72`，summary.csv `f144aab058c7fc4b5df846e6254eade48198769b8f464efd614d566a54368138`，completed-methods.csv `a7f7ca4eafcbabd78bacabd0253a7e94327f2a6f6581a632335b744fb34c863d`。

### Stage 2 主表快照，12 月 16 日 18:06:38 北京时间

- 已完成 97/120 组，21 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 605/720 个完整方法点，包含结算组的 567 个，另有 20 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 58/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 9 组，累计派发 4940 次，竞争告警 2829 次，自动恢复 2439 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `589c65c1be7f7eb313caf824fb06ffb712b6ceb3cd430e4b889da7d9ec379e72`，summary.csv `f144aab058c7fc4b5df846e6254eade48198769b8f464efd614d566a54368138`，completed-methods.csv `d6d020fab19a5fe5e0640d21955526fd5a41784041f2ffbc36eba9d9a5e984da`。

### Stage 2 主表快照，12 月 16 日 18:07:40 北京时间

- 已完成 97/120 组，21 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 605/720 个完整方法点，包含结算组的 567 个，另有 22 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 58/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 9 组，累计派发 4940 次，竞争告警 2829 次，自动恢复 2439 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `589c65c1be7f7eb313caf824fb06ffb712b6ceb3cd430e4b889da7d9ec379e72`，summary.csv `f144aab058c7fc4b5df846e6254eade48198769b8f464efd614d566a54368138`，completed-methods.csv `42f65f1a8bae0a496de76574c6d8714049a6981be9af2d185002eac3074c8b34`。

### Stage 2 主表快照，12 月 16 日 18:08:43 北京时间

- 已完成 97/120 组，21 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 606/720 个完整方法点，包含结算组的 567 个，另有 22 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 58/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 9 组，累计派发 4940 次，竞争告警 2829 次，自动恢复 2439 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `589c65c1be7f7eb313caf824fb06ffb712b6ceb3cd430e4b889da7d9ec379e72`，summary.csv `f144aab058c7fc4b5df846e6254eade48198769b8f464efd614d566a54368138`，completed-methods.csv `edf4cbbf317267b9f8c512de50ec605b68f7fea06553476f814e5cfb70ef0ef6`。

### Stage 2 主表快照，12 月 16 日 18:10:49 北京时间

- 已完成 97/120 组，21 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 608/720 个完整方法点，包含结算组的 567 个，另有 22 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 58/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 9 组，累计派发 4941 次，竞争告警 2829 次，自动恢复 2439 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `589c65c1be7f7eb313caf824fb06ffb712b6ceb3cd430e4b889da7d9ec379e72`，summary.csv `f144aab058c7fc4b5df846e6254eade48198769b8f464efd614d566a54368138`，completed-methods.csv `a6d2f72fd757b46dce4d2e1534a2fc46d61e7f8209e13bfc8e80988062a3ea29`。

### Stage 2 主表快照，12 月 16 日 18:11:51 北京时间

- 已完成 97/120 组，21 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 608/720 个完整方法点，包含结算组的 567 个，另有 23 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 58/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 9 组，累计派发 4945 次，竞争告警 2829 次，自动恢复 2439 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `589c65c1be7f7eb313caf824fb06ffb712b6ceb3cd430e4b889da7d9ec379e72`，summary.csv `f144aab058c7fc4b5df846e6254eade48198769b8f464efd614d566a54368138`，completed-methods.csv `346faadd48bc86f71cb7441ad605bacec868783f14fb9d03fd3365b097a15899`。

### Stage 2 主表快照，12 月 16 日 18:12:54 北京时间

- 已完成 97/120 组，21 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 609/720 个完整方法点，包含结算组的 567 个，另有 23 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 58/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 9 组，累计派发 4945 次，竞争告警 2829 次，自动恢复 2439 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `589c65c1be7f7eb313caf824fb06ffb712b6ceb3cd430e4b889da7d9ec379e72`，summary.csv `f144aab058c7fc4b5df846e6254eade48198769b8f464efd614d566a54368138`，completed-methods.csv `0937b6b27af16fb31f7c38cca58ba1ad0171f55bccb6d7bd22034240e92985f3`。

### Stage 2 主表快照，12 月 16 日 18:13:56 北京时间

- 已完成 97/120 组，21 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 611/720 个完整方法点，包含结算组的 567 个，另有 21 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 58/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 9 组，累计派发 4945 次，竞争告警 2829 次，自动恢复 2439 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `589c65c1be7f7eb313caf824fb06ffb712b6ceb3cd430e4b889da7d9ec379e72`，summary.csv `f144aab058c7fc4b5df846e6254eade48198769b8f464efd614d566a54368138`，completed-methods.csv `2757dbbed28d426de4979e60a4d5d35fa19d1b17b60abf7d2b7e89ef33eff92c`。

### Stage 2 主表快照，12 月 16 日 18:14:59 北京时间

- 已完成 97/120 组，21 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 613/720 个完整方法点，包含结算组的 567 个，另有 19 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 58/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 9 组，累计派发 4945 次，竞争告警 2829 次，自动恢复 2439 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `589c65c1be7f7eb313caf824fb06ffb712b6ceb3cd430e4b889da7d9ec379e72`，summary.csv `f144aab058c7fc4b5df846e6254eade48198769b8f464efd614d566a54368138`，completed-methods.csv `708e1d97ed161522f4d375997060f1fe9ae98ca0b3697f03bc0779005c45cc6e`。

### Stage 2 主表快照，12 月 16 日 18:17:15 北京时间

- 已完成 98/120 组，20 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 615/720 个完整方法点，包含结算组的 574 个，另有 17 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 58/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 10 组，累计派发 4946 次，竞争告警 2829 次，自动恢复 2439 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 新结算组按同卡整批吞吐比较。Ouro-2.6B-Thinking MATH-500 B=8 sampling（a13 · 2fdfd4e0）最快 FG Cost 838.90 tok/s，2.52×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `53258c70f59ca8b9ec437931f89f09d90779198ce4d43b883bd19c7a21a337c6`，summary.csv `1b7d844aeada87f5bdaf4ba67d984871d36c6f1c159d12277e0ff5a2b677a494`，completed-methods.csv `bcd44e2d2ac29bd2ef978a0634bcd8f09432f1a4f0d07eca05e956c88eceb3de`。

### Stage 2 主表快照，12 月 16 日 18:18:18 北京时间

- 已完成 98/120 组，20 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 615/720 个完整方法点，包含结算组的 574 个，另有 18 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 58/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 10 组，累计派发 4946 次，竞争告警 2829 次，自动恢复 2439 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `53258c70f59ca8b9ec437931f89f09d90779198ce4d43b883bd19c7a21a337c6`，summary.csv `1b7d844aeada87f5bdaf4ba67d984871d36c6f1c159d12277e0ff5a2b677a494`，completed-methods.csv `3f22ed97c0952c816abb2fb1d77b4d2e41fef8fb33ad9b6d48f064fa943ac5f7`。

### Stage 2 主表快照，12 月 16 日 18:19:20 北京时间

- 已完成 98/120 组，20 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 615/720 个完整方法点，包含结算组的 574 个，另有 19 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 58/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 10 组，累计派发 4946 次，竞争告警 2829 次，自动恢复 2439 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `53258c70f59ca8b9ec437931f89f09d90779198ce4d43b883bd19c7a21a337c6`，summary.csv `1b7d844aeada87f5bdaf4ba67d984871d36c6f1c159d12277e0ff5a2b677a494`，completed-methods.csv `40362e6abd5748cc0b88dafe032de5a42444b3b8aca46f61998aa8b7e0f0bb7e`。

### Stage 2 主表快照，12 月 16 日 18:20:23 北京时间

- 已完成 98/120 组，20 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 616/720 个完整方法点，包含结算组的 574 个，另有 18 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 58/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 10 组，累计派发 4946 次，竞争告警 2829 次，自动恢复 2439 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `53258c70f59ca8b9ec437931f89f09d90779198ce4d43b883bd19c7a21a337c6`，summary.csv `1b7d844aeada87f5bdaf4ba67d984871d36c6f1c159d12277e0ff5a2b677a494`，completed-methods.csv `ad4a6e653143300f946ccb89f0b52d71d32c912f57d8a94d0aeebbe45e56abf5`。

### Stage 2 主表快照，12 月 16 日 18:21:25 北京时间

- 已完成 98/120 组，20 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 617/720 个完整方法点，包含结算组的 574 个，另有 19 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 58/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 10 组，累计派发 4946 次，竞争告警 2830 次，自动恢复 2440 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `53258c70f59ca8b9ec437931f89f09d90779198ce4d43b883bd19c7a21a337c6`，summary.csv `1b7d844aeada87f5bdaf4ba67d984871d36c6f1c159d12277e0ff5a2b677a494`，completed-methods.csv `2211f0e2f761f223b6fd5c8357ce8738d66b6bb02d9b0091804594f855106e65`。

### Stage 2 主表快照，12 月 16 日 18:22:28 北京时间

- 已完成 98/120 组，20 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 618/720 个完整方法点，包含结算组的 574 个，另有 19 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 58/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 10 组，累计派发 4947 次，竞争告警 2830 次，自动恢复 2440 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `53258c70f59ca8b9ec437931f89f09d90779198ce4d43b883bd19c7a21a337c6`，summary.csv `1b7d844aeada87f5bdaf4ba67d984871d36c6f1c159d12277e0ff5a2b677a494`，completed-methods.csv `2b73fc6688a6cd613d70d5290907a0239f82e6f2224a4469705406fe409e3110`。

### Stage 2 主表快照，12 月 16 日 18:23:41 北京时间

- 已完成 99/120 组，18 组执行中或等待原卡，3 组处于中断状态，0 组待领取。共 619/720 个完整方法点，包含结算组的 581 个，另有 18 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 58/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 11 组，累计派发 4952 次，竞争告警 2831 次，自动恢复 2440 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 新结算组按同卡整批吞吐比较。Ouro-2.6B-Thinking HumanEval B=16 greedy（a13 · 59f5ff86）最快 LCSH 1436.80 tok/s，2.39×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `d2504f2a4710540fd83e9459ed180b8bd5256a6e61e7875db78f821accc8ad03`，summary.csv `8adab52fe7f7b0d690d340db636d1123d9925c490dc5c465711cf3cd63540f1f`，completed-methods.csv `031fd115e3a348218b7e6024b8f79fa8918561f6c77273c226290e9bd3598a5a`。

### Stage 2 主表快照，12 月 16 日 18:24:44 北京时间

- 已完成 99/120 组，19 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 619/720 个完整方法点，包含结算组的 581 个，另有 19 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 58/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 11 组，累计派发 4952 次，竞争告警 2831 次，自动恢复 2441 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `daf7fb105f44efd63d0b059e859865de1c1ec36704ce1e1980d3f6e3c6863a33`，summary.csv `8adab52fe7f7b0d690d340db636d1123d9925c490dc5c465711cf3cd63540f1f`，completed-methods.csv `a766a2498d78ca7a9f71d90bb4313b226d263f1f336fd70fabd45adf10443357`。

### Stage 2 主表快照，12 月 16 日 18:25:46 北京时间

- 已完成 99/120 组，19 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 620/720 个完整方法点，包含结算组的 581 个，另有 18 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 58/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 11 组，累计派发 4953 次，竞争告警 2832 次，自动恢复 2441 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `daf7fb105f44efd63d0b059e859865de1c1ec36704ce1e1980d3f6e3c6863a33`，summary.csv `8adab52fe7f7b0d690d340db636d1123d9925c490dc5c465711cf3cd63540f1f`，completed-methods.csv `21716ac9cb7060f799cecb8a7d82d7054830fe4600018efc7e5398edce52c2cf`。

### Stage 2 主表快照，12 月 16 日 18:40:22 北京时间

- 已完成 99/120 组，19 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 621/720 个完整方法点，包含结算组的 581 个，另有 18 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 59/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 11 组，累计派发 4974 次，竞争告警 2851 次，自动恢复 2461 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `daf7fb105f44efd63d0b059e859865de1c1ec36704ce1e1980d3f6e3c6863a33`，summary.csv `8adab52fe7f7b0d690d340db636d1123d9925c490dc5c465711cf3cd63540f1f`，completed-methods.csv `e850d91fafbe40e578a83b7b3959585aff81dc9fafcb28d8da3d6816012bf090`。

### Stage 2 主表快照，12 月 16 日 18:41:24 北京时间

- 已完成 99/120 组，19 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 622/720 个完整方法点，包含结算组的 581 个，另有 17 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 59/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 11 组，累计派发 4974 次，竞争告警 2852 次，自动恢复 2462 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `daf7fb105f44efd63d0b059e859865de1c1ec36704ce1e1980d3f6e3c6863a33`，summary.csv `8adab52fe7f7b0d690d340db636d1123d9925c490dc5c465711cf3cd63540f1f`，completed-methods.csv `d564f9314e90ed1672fc808e4fdc5f57c2b395dcff51209844a61bc0f06dea58`。

### Stage 2 主表快照，12 月 16 日 18:54:57 北京时间

- 已完成 99/120 组，19 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 623/720 个完整方法点，包含结算组的 581 个，另有 16 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 59/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 11 组，累计派发 4990 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `daf7fb105f44efd63d0b059e859865de1c1ec36704ce1e1980d3f6e3c6863a33`，summary.csv `8adab52fe7f7b0d690d340db636d1123d9925c490dc5c465711cf3cd63540f1f`，completed-methods.csv `048e9787eed5f64af5c061d3f89e73ce46abbb621d095afc92f5c8c65cbb6fca`。

### Stage 2 主表快照，12 月 16 日 18:57:02 北京时间

- 已完成 99/120 组，19 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 624/720 个完整方法点，包含结算组的 581 个，另有 15 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 59/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 11 组，累计派发 4990 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `daf7fb105f44efd63d0b059e859865de1c1ec36704ce1e1980d3f6e3c6863a33`，summary.csv `8adab52fe7f7b0d690d340db636d1123d9925c490dc5c465711cf3cd63540f1f`，completed-methods.csv `016fed5d80a17a6bc287254be330f9089646403eafa807bc3b9ad56fa1e0c9bb`。

### Stage 2 主表快照，12 月 16 日 19:00:09 北京时间

- 已完成 99/120 组，19 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 625/720 个完整方法点，包含结算组的 581 个，另有 14 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 59/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 11 组，累计派发 4990 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `daf7fb105f44efd63d0b059e859865de1c1ec36704ce1e1980d3f6e3c6863a33`，summary.csv `8adab52fe7f7b0d690d340db636d1123d9925c490dc5c465711cf3cd63540f1f`，completed-methods.csv `8872a18e2c91325f8c1e6f308cd14c2be7e1a34a44cc1c424a61ba2125ba7ab1`。

### Stage 2 主表快照，12 月 16 日 19:01:12 北京时间

- 已完成 99/120 组，19 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 626/720 个完整方法点，包含结算组的 581 个，另有 13 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 59/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 11 组，累计派发 4990 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `daf7fb105f44efd63d0b059e859865de1c1ec36704ce1e1980d3f6e3c6863a33`，summary.csv `8adab52fe7f7b0d690d340db636d1123d9925c490dc5c465711cf3cd63540f1f`，completed-methods.csv `69f7af5b5a5218f4a85efc287a1d94c27025f3ede2c292e6417c6b3e23a44935`。

### Stage 2 运维 39/10，2026-12-16 19:02 北京时间，续接已完成前五项的快速队列

1. 目的。GSM8K Greedy 在 A13 GPU-16632623 的五项源结果和 1,319 条 Pure DFlash2 已齐。18:39 Pure 退出 0，切换方法时原卡不再空闲。18:43 十秒接续与旧控制器同轮尝试，原卡锁只允许一方执行，18:47 同 UUID 开始恢复 2.6B BBH。快速派发把原五项 result.json 当作已结组，遗漏 v1 未完成的 LCSH。
2. 步骤。让原有快速指向在七项尚未完成时继续走 eligible 和 needs_v1，已有的 launch、supplement 及 done 检查负责接续。沿用 10 秒保障和 2 秒双机采样，只在旧 A13 快速 CPU 父进程无子任务时更新，不中断任何在测组。
3. 范围。仅本目录的 dispatch.py、test_paper_a10.py 和实验记录。封版运行时、正式绑定、审批、源数据、设备门槛与统计方法不变。沿用本窗口不限轮次的授权。
4. 验收。原卡在仅有第五或第六项落盘时仍可选择未完组。第七项完成后不再派发。已完成的 Pure 不再启动。错卡、两类在用锁、暂停、失败均不能通过补测资格。
5. 风险。快速与旧派发可能同时看到空卡，仍需新鲜的配对证据、原 UUID 互斥、pmon 和现场复检。当前 BBH 保持运行，不缩减方法或修改显存。Raven 两个 0.88 OOM 维持原标记。
6. 验证。离线 ruff、compileall、原九模块 unittest、git diff --check 与冻结 python/sglang 差异检查。仅通过 loopspec-test push、共享运维树 pull --ff-only。在 A13 使用冻结树和原 venv 验证真实指向和只读候选、监督进程、证据及实际补测。

- 39/10 本地验证。uvx --offline ruff format、ruff check --isolated --select F,E9、python3 -m compileall、九模块 python3 -m unittest 共 57 项、git diff --check 和冻结 python/sglang 比较均退出 0。临时目录验证前五项和第六项完成时只返回原卡原组。第七项已结算时跳过，双锁、暂停、失败和跨机错卡均拒绝。未消耗 GPU 卡时。

### Stage 2 主表快照，12 月 16 日 19:03:28 北京时间

- 已完成 100/120 组，18 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 627/720 个完整方法点，包含结算组的 588 个，另有 12 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 59/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 12 组，累计派发 4991 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 新结算组按同卡整批吞吐比较。Ouro-2.6B-Thinking MATH-500 B=16 sampling（a13 · 1264edf7）最快 FG Cost 1298.86 tok/s，2.13×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `8f66ce6f529ef5a6f3417dc4025435373c1a2d4620dd224f27792ff6b976a221`，summary.csv `50d61712656bf0212cc7e4d198e778226c1e88a2c11a8479a29767bccaed7471`，completed-methods.csv `406d88c42c54cb597e58951488e8662cc71aeed80b108f6af76f6c3df9353834`。

### Stage 2 主表快照，12 月 16 日 19:06:35 北京时间

- 已完成 100/120 组，18 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 628/720 个完整方法点，包含结算组的 588 个，另有 12 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 59/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 12 组，累计派发 4991 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `8f66ce6f529ef5a6f3417dc4025435373c1a2d4620dd224f27792ff6b976a221`，summary.csv `50d61712656bf0212cc7e4d198e778226c1e88a2c11a8479a29767bccaed7471`，completed-methods.csv `c52319dba2fac87c4642719d061f9e11021d0af076132118db090dfc67425687`。

### Stage 2 主表快照，12 月 16 日 19:08:40 北京时间

- 已完成 100/120 组，18 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 629/720 个完整方法点，包含结算组的 588 个，另有 12 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 59/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 12 组，累计派发 4991 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `8f66ce6f529ef5a6f3417dc4025435373c1a2d4620dd224f27792ff6b976a221`，summary.csv `50d61712656bf0212cc7e4d198e778226c1e88a2c11a8479a29767bccaed7471`，completed-methods.csv `18954b27b1f50eae03348047e92aedb427f2bf0adbe913022cdf6a42189ca7ab`。

### Stage 2 主表快照，12 月 16 日 19:10:45 北京时间

- 已完成 100/120 组，18 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 630/720 个完整方法点，包含结算组的 588 个，另有 12 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 59/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 12 组，累计派发 4991 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `8f66ce6f529ef5a6f3417dc4025435373c1a2d4620dd224f27792ff6b976a221`，summary.csv `50d61712656bf0212cc7e4d198e778226c1e88a2c11a8479a29767bccaed7471`，completed-methods.csv `9f141dd8de8a9ae2a394b7e1a63f15654891be6d6aeb362600ed71e70cfb1196`。

### Stage 2 主表快照，12 月 16 日 19:12:50 北京时间

- 已完成 100/120 组，18 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 631/720 个完整方法点，包含结算组的 588 个，另有 12 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 59/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 12 组，累计派发 4991 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `8f66ce6f529ef5a6f3417dc4025435373c1a2d4620dd224f27792ff6b976a221`，summary.csv `50d61712656bf0212cc7e4d198e778226c1e88a2c11a8479a29767bccaed7471`，completed-methods.csv `b5fc36d3c2282d7eb527907fb0de3ae70c0e3d446dde70e991b96915976b73ad`。

### Stage 2 主表快照，12 月 16 日 19:14:55 北京时间

- 已完成 100/120 组，18 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 632/720 个完整方法点，包含结算组的 588 个，另有 12 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 59/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 12 组，累计派发 4991 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `8f66ce6f529ef5a6f3417dc4025435373c1a2d4620dd224f27792ff6b976a221`，summary.csv `50d61712656bf0212cc7e4d198e778226c1e88a2c11a8479a29767bccaed7471`，completed-methods.csv `3b13045b77dfeb5de36afeae0ca5b18d3635a958f387afef6837d28e82ce7664`。

### Stage 2 主表快照，12 月 16 日 19:15:57 北京时间

- 已完成 100/120 组，18 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 633/720 个完整方法点，包含结算组的 588 个，另有 12 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 59/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 12 组，累计派发 4991 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `8f66ce6f529ef5a6f3417dc4025435373c1a2d4620dd224f27792ff6b976a221`，summary.csv `50d61712656bf0212cc7e4d198e778226c1e88a2c11a8479a29767bccaed7471`，completed-methods.csv `89996a5b15751d6347fb1055c51b80da7554c773b2bd6477a1eff99e20661aae`。

### Stage 2 主表快照，12 月 16 日 19:17:00 北京时间

- 已完成 100/120 组，18 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 634/720 个完整方法点，包含结算组的 588 个，另有 12 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 59/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 12 组，累计派发 4991 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `8f66ce6f529ef5a6f3417dc4025435373c1a2d4620dd224f27792ff6b976a221`，summary.csv `50d61712656bf0212cc7e4d198e778226c1e88a2c11a8479a29767bccaed7471`，completed-methods.csv `92558d0cea16411111ba5e84cfde4cbb105f48b891f92d4282cf024dd349e43b`。

### Stage 2 主表快照，12 月 16 日 19:19:15 北京时间

- 已完成 101/120 组，17 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 635/720 个完整方法点，包含结算组的 595 个，另有 12 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 59/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 13 组，累计派发 4991 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 新结算组按同卡整批吞吐比较。Ouro-2.6B-Thinking AIME25 B=1 sampling（a13 · 1264edf7）最快 FG Cost 152.21 tok/s，3.34×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `ef7b47148941389ae39dae0095aeac43fa652503b38188d6080a50242fe4cf2e`，summary.csv `4cbefe333f4f1d759d5e7839dfcc5e03055bf9582e776fad4665af37f6a3c55c`，completed-methods.csv `ddaac476f95e835ed3aef7aae5c986ecbc2d95441dcb3f82dcfaa06ddf915449`。

### Stage 2 主表快照，12 月 16 日 19:27:36 北京时间

- 已完成 101/120 组，17 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 636/720 个完整方法点，包含结算组的 595 个，另有 12 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 59/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 13 组，累计派发 4991 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `ef7b47148941389ae39dae0095aeac43fa652503b38188d6080a50242fe4cf2e`，summary.csv `4cbefe333f4f1d759d5e7839dfcc5e03055bf9582e776fad4665af37f6a3c55c`，completed-methods.csv `603be618c1de54e547380ad061a75f7e97c8c0a432a9619a44e6648ea556e473`。

### Stage 2 主表快照，12 月 16 日 19:38:01 北京时间

- 已完成 101/120 组，17 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 637/720 个完整方法点，包含结算组的 595 个，另有 12 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 59/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 13 组，累计派发 4991 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `ef7b47148941389ae39dae0095aeac43fa652503b38188d6080a50242fe4cf2e`，summary.csv `4cbefe333f4f1d759d5e7839dfcc5e03055bf9582e776fad4665af37f6a3c55c`，completed-methods.csv `3da458926f00a59083f9e7513e7d0304a05f2956d1010455a81f6c546a69cad3`。

### Stage 2 主表快照，12 月 16 日 19:49:29 北京时间

- 已完成 101/120 组，17 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 638/720 个完整方法点，包含结算组的 595 个，另有 12 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 59/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 13 组，累计派发 4991 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `ef7b47148941389ae39dae0095aeac43fa652503b38188d6080a50242fe4cf2e`，summary.csv `4cbefe333f4f1d759d5e7839dfcc5e03055bf9582e776fad4665af37f6a3c55c`，completed-methods.csv `4b4880ddabd53ce2f8ad3e4326cd1e923beff078204bf6be0543c9d641d273fe`。

### Stage 2 主表快照，12 月 16 日 20:00:56 北京时间

- 已完成 101/120 组，17 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 639/720 个完整方法点，包含结算组的 595 个，另有 12 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 59/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 13 组，累计派发 4991 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `ef7b47148941389ae39dae0095aeac43fa652503b38188d6080a50242fe4cf2e`，summary.csv `4cbefe333f4f1d759d5e7839dfcc5e03055bf9582e776fad4665af37f6a3c55c`，completed-methods.csv `641715528067eeec06d3dbf96a6c0aa84e12c28427def77e2d9eafb9f49e2e6f`。

### Stage 2 主表快照，12 月 16 日 20:14:32 北京时间

- 已完成 101/120 组，17 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 640/720 个完整方法点，包含结算组的 595 个，另有 12 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 59/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 13 组，累计派发 4991 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `ef7b47148941389ae39dae0095aeac43fa652503b38188d6080a50242fe4cf2e`，summary.csv `4cbefe333f4f1d759d5e7839dfcc5e03055bf9582e776fad4665af37f6a3c55c`，completed-methods.csv `4bf734688907859aa224fa1bb73cc6e1a3b786dfbd6edf136afaf294e0a2a459`。

### Stage 2 主表快照，12 月 16 日 20:15:35 北京时间

- 已完成 101/120 组，17 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 641/720 个完整方法点，包含结算组的 595 个，另有 12 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 59/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 13 组，累计派发 4991 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `ef7b47148941389ae39dae0095aeac43fa652503b38188d6080a50242fe4cf2e`，summary.csv `4cbefe333f4f1d759d5e7839dfcc5e03055bf9582e776fad4665af37f6a3c55c`，completed-methods.csv `de1b0f6d45bc401c1be605a11a058ea0ead67c8f9dfbe997efd75607db121d72`。

### Stage 2 主表快照，12 月 16 日 20:22:53 北京时间

- 已完成 101/120 组，17 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 641/720 个完整方法点，包含结算组的 595 个，另有 13 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 59/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 13 组，累计派发 4992 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `ef7b47148941389ae39dae0095aeac43fa652503b38188d6080a50242fe4cf2e`，summary.csv `4cbefe333f4f1d759d5e7839dfcc5e03055bf9582e776fad4665af37f6a3c55c`，completed-methods.csv `f5d8ffe54d6507800864e123373a50b316e9753479e260de09a2663a8e131f10`。

### Stage 2 主表快照，12 月 16 日 20:25:09 北京时间

- 已完成 102/120 组，16 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 642/720 个完整方法点，包含结算组的 602 个，另有 14 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 59/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 14 组，累计派发 4992 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 新结算组按同卡整批吞吐比较。Ouro-2.6B-Thinking MBPP B=1 greedy（a13 · 59f5ff86）最快 LCSH 156.57 tok/s，3.33×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `076c6850754390d0cf0a73ab439f2f20f198cef6f0391ddddce19775e14326d4`，summary.csv `d5a68a4b73602c33f53e688043834f6e016d33ae5a8fa9788bd7b8b61e811ccb`，completed-methods.csv `dbb3e0c4ac42b21cfb50b51176aebcd7669a3495f11cb7d0494da52bb953ad5c`。

### Stage 2 主表快照，12 月 16 日 20:29:19 北京时间

- 已完成 102/120 组，16 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 642/720 个完整方法点，包含结算组的 602 个，另有 15 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 59/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 14 组，累计派发 4992 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `076c6850754390d0cf0a73ab439f2f20f198cef6f0391ddddce19775e14326d4`，summary.csv `d5a68a4b73602c33f53e688043834f6e016d33ae5a8fa9788bd7b8b61e811ccb`，completed-methods.csv `f14ab0890674f2bfb6f3072ac9577a44d398711081cef6f616a42a849d732618`。

### Stage 2 主表快照，12 月 16 日 20:32:27 北京时间

- 已完成 102/120 组，16 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 642/720 个完整方法点，包含结算组的 602 个，另有 16 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 59/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 14 组，累计派发 4992 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `076c6850754390d0cf0a73ab439f2f20f198cef6f0391ddddce19775e14326d4`，summary.csv `d5a68a4b73602c33f53e688043834f6e016d33ae5a8fa9788bd7b8b61e811ccb`，completed-methods.csv `0975c32d4dbd803907ff25515c4eb578f4ced9fc3331246850690f494e8e3c4d`。

### Stage 2 主表快照，12 月 16 日 20:35:34 北京时间

- 已完成 102/120 组，16 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 642/720 个完整方法点，包含结算组的 602 个，另有 17 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 59/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 14 组，累计派发 4992 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `076c6850754390d0cf0a73ab439f2f20f198cef6f0391ddddce19775e14326d4`，summary.csv `d5a68a4b73602c33f53e688043834f6e016d33ae5a8fa9788bd7b8b61e811ccb`，completed-methods.csv `b3f2e3715105c7992270841df12c446b7df105327f37d4a76279e98fbcb554b5`。

### Stage 2 主表快照，12 月 16 日 20:36:36 北京时间

- 已完成 102/120 组，16 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 643/720 个完整方法点，包含结算组的 602 个，另有 16 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 59/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 14 组，累计派发 4992 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `076c6850754390d0cf0a73ab439f2f20f198cef6f0391ddddce19775e14326d4`，summary.csv `d5a68a4b73602c33f53e688043834f6e016d33ae5a8fa9788bd7b8b61e811ccb`，completed-methods.csv `0404d73e9f8766eee31c00dd5766ace4cfbb22f770f81387d6b4ba46aebeaa8a`。

### Stage 2 主表快照，12 月 16 日 20:37:39 北京时间

- 已完成 102/120 组，16 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 644/720 个完整方法点，包含结算组的 602 个，另有 15 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 59/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 14 组，累计派发 4992 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `076c6850754390d0cf0a73ab439f2f20f198cef6f0391ddddce19775e14326d4`，summary.csv `d5a68a4b73602c33f53e688043834f6e016d33ae5a8fa9788bd7b8b61e811ccb`，completed-methods.csv `fd1795646c290f5174bdc227e3ac6fea43cb9950ddd39f00a988fcaa4d8f6420`。

### Stage 2 主表快照，12 月 16 日 20:39:44 北京时间

- 已完成 102/120 组，16 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 645/720 个完整方法点，包含结算组的 602 个，另有 14 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 59/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 14 组，累计派发 4992 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `076c6850754390d0cf0a73ab439f2f20f198cef6f0391ddddce19775e14326d4`，summary.csv `d5a68a4b73602c33f53e688043834f6e016d33ae5a8fa9788bd7b8b61e811ccb`，completed-methods.csv `5b4a20ae8d69e94cfe05f1e06b1a0dc980f1d325c6f10707c04c66786890a16f`。

### Stage 2 主表快照，12 月 16 日 20:41:48 北京时间

- 已完成 102/120 组，16 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 646/720 个完整方法点，包含结算组的 602 个，另有 13 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 59/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 14 组，累计派发 4992 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `076c6850754390d0cf0a73ab439f2f20f198cef6f0391ddddce19775e14326d4`，summary.csv `d5a68a4b73602c33f53e688043834f6e016d33ae5a8fa9788bd7b8b61e811ccb`，completed-methods.csv `0641df8fb9e2ade6c9de875c1d890aef3bc4a8b578bde94625ba35772d3ca60a`。

### Stage 2 主表快照，12 月 16 日 20:43:53 北京时间

- 已完成 102/120 组，16 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 647/720 个完整方法点，包含结算组的 602 个，另有 12 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 59/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 14 组，累计派发 4992 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `076c6850754390d0cf0a73ab439f2f20f198cef6f0391ddddce19775e14326d4`，summary.csv `d5a68a4b73602c33f53e688043834f6e016d33ae5a8fa9788bd7b8b61e811ccb`，completed-methods.csv `89cbf43a21beb318c6cf39790ea537614697a745b9046fd3a90ecae6f6d682cf`。

### Stage 2 主表快照，12 月 16 日 20:45:58 北京时间

- 已完成 102/120 组，16 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 648/720 个完整方法点，包含结算组的 602 个，另有 11 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 59/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 14 组，累计派发 4992 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `076c6850754390d0cf0a73ab439f2f20f198cef6f0391ddddce19775e14326d4`，summary.csv `d5a68a4b73602c33f53e688043834f6e016d33ae5a8fa9788bd7b8b61e811ccb`，completed-methods.csv `90e91ee0fce973dee13b9fbb1ad4d53a9c880399e86e6b806fb697428fdaea4c`。

### Stage 2 主表快照，12 月 16 日 20:48:14 北京时间

- 已完成 103/120 组，15 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 649/720 个完整方法点，包含结算组的 609 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 59/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 15 组，累计派发 4992 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 新结算组按同卡整批吞吐比较。Ouro-2.6B-Thinking HumanEval B=16 sampling（a13 · 2fdfd4e0）最快 FG Cost 1063.39 tok/s，1.79×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `ee82075dfdc4ac83149131135fb27ccaf19d9a826044929d921aed59014bebef`，summary.csv `acb7cbaf03fdd93eb3fd6ce2ec59284fb1089dc0cee98242d1113ed49f2b06b9`，completed-methods.csv `843a98ad22de62f0912440bbbb1fe677d1d52863c1ab50b70aa91c8ebba5c0b5`。

### Stage 2 主表快照，12 月 16 日 20:57:37 北京时间

- 已完成 104/120 组，14 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 650/720 个完整方法点，包含结算组的 614 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 59/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 16 组，累计派发 4995 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 新结算组按同卡整批吞吐比较。Raven-Llama-3.2 BBH B=1 sampling（a13 · 9fea3133）最快 LCS 134.00 tok/s，3.66×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `a6e4cf54dba4b1189d1abab53a53de8547f8a2d83c5db9ffb11dacb03ba135c3`，summary.csv `8b6492dea599d3b5d96e20b11088c789c6d6eba7cb2ef08b526d1b735c07254e`，completed-methods.csv `e0a55f5a110d3cee26fb2d6cca75a6387672bf6c572eb2b132ca786fbfae43e5`。

- 39/10 上线。提交 `3cc9c6529ba2011cb976892e5f965f0c8bd77454` 的本地 commit、仅向 loopspec-test 推送、ls-remote、共享运维树 git pull --ff-only 和 python/sglang 冻结比较均退出 0。19:03 与 20:59 在 A13 原 venv 执行 test_paper_a10.A10 的 test_quick_pin_survives_v1_handoff、test_a13_one_unstarted_group_per_card、test_resume_bound_ouro14_only_after_complete_pin，均为 3/3，退出 0。两次只读核对真实快速指向均仅返回 1.4B GSM8K Greedy，未完成项仅 LCSH。源 result.json SHA256 为 `a52085fdd468ba2923d90644a811f11060099c50b57f079fbb34afab1c595336`，两段 inputs 的 cases.json 摘要同为 `41c58b1f7b74c73143c31d85951d181d51e915d94c2f5ff69466edcf3c68a320`。此前一次 Pure DFlash2 进程正常退出，1,319 条、201.53 tok/s、接受长度 3.22。
- 20:58 确认试验自己的 Raven BBH Sampling 已完成且子任务退出 0，核验进程所属用户、完整命令、启动时间、工作目录、日志、空 CUDA 掩码、计算进程及 pmon。仅在无子进程且休眠时用 pidfd 轮换 A13 快速派工 CPU 进程 2685638 至 1709773，原 pid 存于 `quick/previous/2685638.pid`。13.51 秒后 A12/A13 双机时间戳均更新，原控制器和守护进程继续，退出 0。6 号卡仍由 2.6B BBH Greedy 持有原锁，未抢占。A13 先前 17:08、17:20、17:40 的 2.6B HumanEval B=1 Greedy 三次让卡均在核对本任务 KeyboardInterrupt 与同批让卡凭据后恢复原卡，18:02 结算。Raven 两组 OOM 原样保留。

### Stage 2 主表快照，12 月 16 日 21:06:58 北京时间

- 已完成 104/120 组，14 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 651/720 个完整方法点，包含结算组的 614 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 59/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 16 组，累计派发 4996 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `a6e4cf54dba4b1189d1abab53a53de8547f8a2d83c5db9ffb11dacb03ba135c3`，summary.csv `8b6492dea599d3b5d96e20b11088c789c6d6eba7cb2ef08b526d1b735c07254e`，completed-methods.csv `22c52e35111dd2ae1c6991b2a442c9f4d8a3f9e02e5b3c867b98d28f6d15e68a`。

### Stage 2 主表快照，12 月 16 日 21:13:14 北京时间

- 已完成 104/120 组，14 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 652/720 个完整方法点，包含结算组的 614 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 59/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 16 组，累计派发 4996 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `a6e4cf54dba4b1189d1abab53a53de8547f8a2d83c5db9ffb11dacb03ba135c3`，summary.csv `8b6492dea599d3b5d96e20b11088c789c6d6eba7cb2ef08b526d1b735c07254e`，completed-methods.csv `f4e02787930a5f568f9cd8ad2da06c530117d1980754ba9b21e136a18886479e`。

### Stage 2 主表快照，12 月 16 日 21:17:23 北京时间

- 已完成 104/120 组，14 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 653/720 个完整方法点，包含结算组的 614 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 59/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 16 组，累计派发 4996 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `a6e4cf54dba4b1189d1abab53a53de8547f8a2d83c5db9ffb11dacb03ba135c3`，summary.csv `8b6492dea599d3b5d96e20b11088c789c6d6eba7cb2ef08b526d1b735c07254e`，completed-methods.csv `c315b11c20014089993c88a9195fdb979bf7e1302f2cac30cbd02ecc0327aa66`。

### Stage 2 主表快照，12 月 16 日 21:22:36 北京时间

- 已完成 104/120 组，14 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 654/720 个完整方法点，包含结算组的 614 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 59/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 16 组，累计派发 4996 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `a6e4cf54dba4b1189d1abab53a53de8547f8a2d83c5db9ffb11dacb03ba135c3`，summary.csv `8b6492dea599d3b5d96e20b11088c789c6d6eba7cb2ef08b526d1b735c07254e`，completed-methods.csv `d8d886ed2dae155e8a1e0e231a78200faa01ed5dad08800f0cc5aa58a7f28244`。

### Stage 2 主表快照，12 月 16 日 21:23:43 北京时间

- 已完成 104/120 组，14 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 655/720 个完整方法点，包含结算组的 614 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 59/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 16 组，累计派发 4996 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `a6e4cf54dba4b1189d1abab53a53de8547f8a2d83c5db9ffb11dacb03ba135c3`，summary.csv `8b6492dea599d3b5d96e20b11088c789c6d6eba7cb2ef08b526d1b735c07254e`，completed-methods.csv `7d0d8b77af5e78818b2457bffb2f6cc958ef8d6963f0c3689b721067ea448db0`。

### Stage 2 主表快照，12 月 16 日 21:27:53 北京时间

- 已完成 104/120 组，14 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 656/720 个完整方法点，包含结算组的 614 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 59/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 16 组，累计派发 4996 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `a6e4cf54dba4b1189d1abab53a53de8547f8a2d83c5db9ffb11dacb03ba135c3`，summary.csv `8b6492dea599d3b5d96e20b11088c789c6d6eba7cb2ef08b526d1b735c07254e`，completed-methods.csv `8a71817e2863804b13580571a1b74395279421bf7787b11e3fa188a1da6ef402`。

### Stage 2 主表快照，12 月 16 日 21:33:06 北京时间

- 已完成 104/120 组，14 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 657/720 个完整方法点，包含结算组的 614 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 59/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 16 组，累计派发 4996 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `a6e4cf54dba4b1189d1abab53a53de8547f8a2d83c5db9ffb11dacb03ba135c3`，summary.csv `8b6492dea599d3b5d96e20b11088c789c6d6eba7cb2ef08b526d1b735c07254e`，completed-methods.csv `9ef2a1d8b11f0c1a27ec8b18e8b4deaeeadaaf802c1b849c372234449c233649`。

### Stage 2 主表快照，12 月 16 日 21:38:29 北京时间

- 已完成 105/120 组，13 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 658/720 个完整方法点，包含结算组的 621 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 59/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 17 组，累计派发 4996 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 新结算组按同卡整批吞吐比较。Ouro-2.6B-Thinking HumanEval B=1 sampling（a13 · 9fea3133）最快 LCSH 131.08 tok/s，2.84×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `9b1adebd5c4357bfc99a80e80236555d16f1048569f9c5fb59dc567eb2b5c61b`，summary.csv `5d681bc74ba0d7a168888a7b50f9aa71d18708fabca57be021e262f74f3b67f0`，completed-methods.csv `d7ddbb8221deb0bbacef8f174800e94027d43be95bfa3a4da42f7672ac53d8b8`。

### Stage 2 运维 40/10，2026-12-16 22:15 北京时间，减少 X5 汇总重复传输

1. 目的。21:58 后 X5 回传变慢，A10、A13 的交互会话以 255 中断。X5 607002、A12 187811 原会话继续返回数据，但回显落后约 4–7 分钟。A12 22:07 的 NFS 记录仍为 105 组、658 点，双机快照和 A10 最新巡检距当时均不足 2 秒。每次汇总的 info.time 均变化，旧发送端在三份 CSV 完全相同时仍每约 63 秒传输约 472 KB，慢链路上会继续积压。
2. 步骤。对每个新包继续检查 SHA256、版本、遥测与时间，按三份 CSV 内容比较。首次、任意文件内容变化、小时快照和最终快照都及时发送。只轮换本实验的额外汇总流，不触碰 X5、A12 交互主连接及三机控制器。
3. 范围。本目录 paper_follow.py 与 test_paper_follow.py 及记录。保持 NFS 每次落盘、接收端审计、七项矩阵、推送目标及全部推理实现。
4. 验收。仅时间变化不重发。相同点数下内容、绑定或尾批变化也发送。校验失败仍中止，首包和完整快照可直接用原接收器读取。
5. 风险。只比较计数会漏掉等量变更。切换期间以 NFS 为准，本地恢复时按现存结果和摘要复核，不启动 GPU 或复制新结果覆盖旧 JSON。沿用本窗口不限轮次授权。
6. 验证。临时目录模拟多时刻输入，离线 ruff、compileall、九模块 unittest、git diff --check、冻结差异检查。按 loopspec-test 同步运维树并核对真实 NFS 摘要、PID 与时间戳。远程核实仅在现有 X5 通道上执行。

- 40/10 本地验证。只结束已核验为本次汇总流的本地复用客户端 98510，X5、A12 的主连接和交互会话均保留。旧接收端在半包处以 JSONDecodeError 退出 1，未发布半包。离线 ruff format、ruff check --isolated --select F,E9、compileall、原九模块 unittest 共 58 项、git diff --check 与 python/sglang 冻结差异均退出 0。模拟 8 个包，丢弃两次仅时间变化的包，逐份 CSV 等点数变更、小时与最终包均通过原解包器，错误摘要拒收。

### Stage 2 主表快照，12 月 16 日 22:24:22 北京时间

- 已完成 105/120 组，13 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 658/720 个完整方法点，包含结算组的 621 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 59/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 17 组，累计派发 4996 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `9b1adebd5c4357bfc99a80e80236555d16f1048569f9c5fb59dc567eb2b5c61b`，summary.csv `5d681bc74ba0d7a168888a7b50f9aa71d18708fabca57be021e262f74f3b67f0`，completed-methods.csv `d7ddbb8221deb0bbacef8f174800e94027d43be95bfa3a4da42f7672ac53d8b8`。

- 40/10 上线。提交 `e59be87fdd796c0428077e44b0c65f65129d8eb2` 的 commit、loopspec-test push、ls-remote、共享运维树 pull --ff-only、A12 原 venv 的 test_paper_follow.TestFeed.test_send_uses_csv_contents_and_hourly_refresh 和冻结路径比较均退出 0。NFS 首包有效负载 472,568 字节，三份 CSV 未变化时 22:25 的下一次扫描没有重复传输。22:25 发布 `7bc7cf4eb`，105 组、658/720 点，NFS 三份摘要与 Git 一致。无证据表明网络延迟全部由汇总流引起。
- X5 原会话 12654（shell 607002）及 A12 23078（187811）恢复，22:22 在原 X5 ControlMaster 52580 上分别一次重连 A10 27941（847532）及 A13 67020（1901268）。主机、帐号、SSH_CONNECTION、共享 NFS、仓库和运行时核对通过。A12 汇总仍为 2894185，新发送端 1674083，经核验的 X5/A12 复用通道对应本地发布进程 47868。三机逐卡查显存、利用、计算进程、pmon，原 CPU 控制与保护进程在线。2.6B BBH Greedy 的 LCSH 在回传延迟前后从 2,003 条增至 3,630 条，原卡无重派，GSM8K 待其释放。

### Stage 2 主表快照，12 月 16 日 22:34:54 北京时间

- 已完成 105/120 组，13 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 659/720 个完整方法点，包含结算组的 621 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 59/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 17 组，累计派发 4996 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `9b1adebd5c4357bfc99a80e80236555d16f1048569f9c5fb59dc567eb2b5c61b`，summary.csv `5d681bc74ba0d7a168888a7b50f9aa71d18708fabca57be021e262f74f3b67f0`，completed-methods.csv `8aa14f6df1230082a6851d74eca74e4b9d847ebea586182ca3d9963c8903ff2f`。

### Stage 2 主表快照，12 月 16 日 23:12:29 北京时间

- 已完成 105/120 组，13 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 660/720 个完整方法点，包含结算组的 621 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 59/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 17 组，累计派发 4996 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `9b1adebd5c4357bfc99a80e80236555d16f1048569f9c5fb59dc567eb2b5c61b`，summary.csv `5d681bc74ba0d7a168888a7b50f9aa71d18708fabca57be021e262f74f3b67f0`，completed-methods.csv `3ce2ab7526a90a736b81cf9c4ec3fc70fe6d2e3ed62ba0445016c8bca91632b1`。

### Stage 2 主表快照，12 月 16 日 23:14:02 北京时间

- 已完成 106/120 组，12 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 660/720 个完整方法点，包含结算组的 628 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 29/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 59/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 18 组，累计派发 4997 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 新结算组按同卡整批吞吐比较。Ouro-2.6B-Thinking BBH B=1 greedy（a13 · 16632623）最快 LCSH 151.52 tok/s，3.25×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `d18ee8d622a3f367aa0118667fa3b79933ce66efa5324c4740a59cfb6dceae41`，summary.csv `544d27f87ae8acd80e6cf5095eabd82ea365c170f798317b1d2b9984068e1616`，completed-methods.csv `3ce2ab7526a90a736b81cf9c4ec3fc70fe6d2e3ed62ba0445016c8bca91632b1`。

### Stage 2 主表快照，12 月 16 日 23:31:45 北京时间

- 已完成 107/120 组，11 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 661/720 个完整方法点，包含结算组的 635 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 4998 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 82 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 新结算组按同卡整批吞吐比较。Ouro-1.4B-Thinking GSM8K B=1 greedy（a13 · 16632623）最快 FG Fixed 352.24 tok/s，3.97×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `9ec4b412c28fe5ed570a44333f5fe2378cc2c4f14ad2faad3293fe27a4c9fe65`，summary.csv `d544497d9fe83d31b03e08d962aa30ef271b5fe600c403f217d85168b7102add`，completed-methods.csv `21479ed66f11e72b1e7043fb8c5b966347b31c5108c0cd6818a433e75928ba75`。

### 2026-12-16 23:31:45 北京时间，Ouro-1.4B-Thinking v1 三十组完成

- 首次完整主表快照为 `752cbbb094f281246d6cc1df1810e5a6d32e065d`。原有 22 组的 44 个整批点和 16 条尾批结果与归档 CSV 逐字段相同。其余 8 组是 GSM8K、MATH-500、MBPP、BBH 的 B=1 两种模式，新增 16 个整批点。七方法共计 210 个完整点，另存 56 条尾批行。A10 完成 29 组，A13 完成 1 组。全表分母为 720，前一版 660 点的历史记录保留。
- 模型为 `ouro14-dflash2-b0425e9305dc`，第 1 个 epoch 共 13,961 步。权重 SHA256 为 `b0425e9305dcb921112d8fd8390f65a3f240c6baae26bc1ac456bc5a269b9ce2`。主表的 60 个 v1 整批点与附属的 16 条尾批均验证了 draft_sha256，主账本每组带有完整 v1 标识。后来训练的权重应使用独立版本目录，此处数据和原五项源结果均保留。
- 正式路径为 `/homes/ruoxi07/local/lcs/data_for_paper/f4df24412d13df3fed18efb5ce4325cfb342a71f/`。在 A12 用冻结 venv 只读检查 require_gate、paired、checked_rows，原 30 组的 AR/LCS 及服务证据全部满足，退出 0。按 jobs(True) 顺序，取每组的源和 v1 result.json 绝对路径及 SHA256 的二元组，再对列表的 Python repr 取 SHA256。原 22 组仍为 `38c6c49b7cbe199b7cc15449c09c6062165049f3348a8e410d850fc73db05bbb`，现 30 组为 `99b6c813d8663843f571a72deefcaf56f3e32f96b109762137140c068f7f9119`。v1 子目录 summary.csv 与 base-eligibility.csv 的 SHA256 分别为 `074b924e95d8c219ffbfdeb13e7d99bb249442ad9de67e01c6bbc873a82042c5` 和 `9f209d645487de959c247fa249c97c9187d06b003c1db494407df9855e27561a`。
- 第 39 轮实机接续验收。2.6B BBH Greedy 完成后，A13 GPU-16632623-0b5c-85fd-e6c4-8b7be50f1906 的快速双机轮询 898716989 和 898717304 均记录 11 MiB、利用率 0、无计算进程、pmon 为空。只对 LCSH 接续，三次尝试分别写入 600、0、719 条，退出码依次为 -2、-2、0，前两次均有守护让卡记录。Pure 只启动过一次。对前 600 个 LCSH JSON 按 0 至 599 的顺序连接各自的二进制 SHA256 摘要，再取 SHA256，恢复前后均为 `abd462c0fe088bc55b51cf3d39b1589066f6adfb25ecba52ac66011995bd3949`。逐条读取 7 × 1,319 个原始响应，均为同一 A13 UUID、http-stream、单行输出，七项均有完成标记。
- 计时边界。首段最后一次只见本服务的设备快照为 1797434400.5176032，第 600 条文件 mtime 为 1797434404.6808066，让卡通知为 1797434404.7948153，第二次尝试没有写入样本。无法排除首段末尾与外部任务启动有短暂重叠。按 sum(whole_decode_tokens) / sum(decode_s) 重算，完整的 AR、Pure DFlash2、LCSH 分别为 88.6327、201.5294、265.6123 tok/s。只读敏感性检查对三者同时略去文件序号 592–599，得到 88.6306、201.5342、265.5052 tok/s，未调整任何正式结果。
- 23:33 在本地与 A12 分别由 CSV 复算 30 组七列吞吐、最快方法和同卡倍率，并校验主机、UUID、冻结提交、输入哈希、接受长度、尾批和完整进度的对应关系，均退出 0。FG Fixed、FG Cost、LCSH、LCS 分别在 14、10、4、2 组最快。Pure DFlash2 和 LCSH 的组内同卡倍率按 30 组等权取几何平均，分别为 1.602×、2.131×。LCSH 在 22 组超过 LCS，在 29 组超过 AR。A10 HumanEval B=16 Sampling 的 LCSH 为 0.932×，保留实测。
- 四个仅供 v1 接续的 finish 进程在全部结果到齐后按完成条件退出，主控制、快速调度、让卡和汇总仍运行。当前总计 107/120 组、661/720 点。A12 八组仍需等原卡。A13 还有两组，A10 还有 Huginn BBH Sampling 和两组保持 0.88 的 Raven OOM。

- 23:37 归档。将 `loopspec-test` 的提交 `f07908787f0c3abc91197247d87184e8222fb461` 中三份主表 CSV、两份升格前的独立阶段 CSV、RESULTS.md 和 record.md 按 Git 原始内容存入正式 NFS 路径下的 `ouro14-dflash2-b0425e9305dc/merged-f07908787/`，用于与续训版逐组比较。A10、A12、A13 各自执行 sha256sum -c SHA256SUMS，7 项均通过，退出 0。清单 SHA256 为 `d05f4625f78d64f672422bcc1c7392026c78817c90caef321638d9f57e5dfb52`。NFS 根目录仍为动态主表。最终在 30 组实测状态下完成 9 个模块的 ruff format --check、ruff check、compileall、58 项单测、冻结差异及 git diff --check，均退出 0。

### Stage 2 主表快照，12 月 17 日 00:03:18 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 662/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 4998 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 新结算组按同卡整批吞吐比较。Huginn-3.5B BBH B=1 sampling（a10 · 575dd5f1）最快 LCS 33.40 tok/s，2.51×。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `100952b3d15ed9e97d0fdd8ee52f807f6e634a7b37428d4f7c935db4807eb639`。

### Stage 2 运维 41/10，2026-12-17 00:20 北京时间，Ouro-2.6B v2 LCSH 同卡追加

沿用用户本窗口不限预算的授权，接续 40/10。只使用经 X5 的 A13 与 A12。原交互会话失效已核实，复用 X5 和 A12 的主连接，新建经 X5 的 A13 主连接。交互终端 X5 93140、A13 6629、A12 70479。两机共享 s1-ib:/data_raid5/NFS/home 的 nfs4，冻结目录 /homes/ruoxi07/repo/sglang-fg-01a26ffa-paper，与 watch 环境及 sglang.__file__ 一致。初查 CPU 导入遗漏既有 CUDA 兼容库出现驱动警告，复用原控制器环境后两机 identity 均完全一致。00:17 两机 16 卡均有进程，A13 GPU 4 为原 BBH Sampling，未干预。主表 108/120、662/720，原 2.6B 的 30 个 binding 和 38 个分批输入均已存在，A13 14/16、A12 6/14 已结算。

1. 目的。独立追加 30 个 lcsh-dflash2 点，保留原 720 点及其全部原始记录，不新增 Pure DFlash2，不重置 Stage 1。
2. 步骤。只读校验模型、原卡、输入、AR 与 v1 结果。部署独立队列，A13 优先，A12 同步等原卡，原组先行。复用现有双机采样、UUID 租约、让卡及断点机制，分版本按组归档、汇总并更新 Git。
3. 范围。本实验目录 paper_ouro26.py、bench.py、paper_ouro14.py、dispatch.py、watch_claims.py、paper_follow.py、独立版本汇总与相应测试、CSV 和报告。python/sglang 仍为 f4df24412d13df3fed18efb5ce4325cfb342a71f，运维树与运行时分离。
4. 标准。仅在 A13、A12 绑定原卡追加。MATH-500 与 HumanEval 各五档，其余五集 B=1，双模式 30 组、38 行含 8 个独立尾批，逐行复用 host、UUID、input_hash、http-stream 及对应 AR 分母，记录两版 SHA256、整批吞吐、倍率、接受长度与原始计数。
5. 风险。防止串版、旧输入变化、抢用原组或外部 GPU、重复执行和汇总覆盖。仅四项判空并通过保护进程检查才派工，遇竞争只让出本任务进程。主表与 v2 分开存储和计数，错误停在原卡。
6. 验证。先在本地执行 ruff format/check、compileall、unittest、git diff --check 及 python/sglang 冻结比较。仅推送 loopspec-test，运维树 pull --ff-only，双机用原 venv 验收身份、权重、绑定、进程及实时调度。实测只取原卡服务结果，未跑点留空。

只读 SHA256。v2 为 /homes/ruoxi07/models/Ouro-2.6B-Thinking-DFlash2-onpolicy100k，model.safetensors 为 a93330778835c7962924a322a62b5f57e3a8fc0d513c5d31e4f027b9a2ca5a6c，export-manifest.json 为 1a5b0318a46c799cbe8bd7a555934928150195608242ca498d8d912892334245。清单字段 full_epochs=true，3 轮，4689 步，300000 样本，cosine。v1 为 82de99a05300009e2c8c4d2d75de1cc57d633c81d04b3c74028304b7db44d49e。两版 config.json 同为 defe0d97b7648b5c6440fa4e48816f2e391e86cfaeebfb6c2eadcc5759f35ba0，DFlash2DraftModel，层 1/12/23/34/45，block 8。训练与服务目标同为 /homes/ruoxi07/models/Ouro-2.6B-Thinking，48 层、4 圈，权重 c506a79247dc51fc0400d789365c3d43932f718abce9810f3606ace47d0a3080。

- 41/10 本地验证。更新范围还包含 paper_schema.py 的版本常量、paper_progress.py 的原始结果版本检查及独立 paper_v2_report.py。系统 python3 首次加载 test_bench 因缺 torch 退出 1。未改候选，改用 uv run --offline --no-project --with torch python -m unittest 运行 test_paper_ouro26、test_bench 和原九个运维模块，76 项中通过 75，限固定远端官方仓库的 1 项跳过，退出 0。含同卡错配、尾批、原组优先、版本隔离、重复运行、快照校验及临时仓库发布测试。本地 uvx --offline ruff format --check、ruff check --isolated --select F,E9、compileall、git diff --check 和冻结差异均退出 0。初始空 CSV 仅有表头，等 NFS 只读核验后发布真实绑定。

- 41/10 上线。运维提交 `3c3c9b716391c2e99dc573b1831bca4b34c09bbc` 只推送 loopspec-test，ls-remote 与 A12 共享运维树 /homes/ruoxi07/repo/sglang-fg-01a26ffa 的 pull --ff-only、双机冻结差异检查均退出 0。原 venv 在 A12 用 CHECK_REFERENCE=1、CUDA_VISIBLE_DEVICES 为空执行 python -m unittest test_bench test_paper_ouro26 test_paper_follow，24 项通过，退出 0。既有审批和进度采集不重启。
- 00:28 两机从冻结工作树执行运维树的 LOOPSPEC_OURO26=1 LOOPSPEC_ADDENDUM=1 paper_ouro26.py --start 均退出 0。确认 30 个原绑定，逐一验证输入哈希，20 个已结算组核对 AR、v1 及除端口和草稿路径外的服务命令，核验两版模型、目标、词表、模板、清单与配置。NFS 独立目录为 `/homes/ruoxi07/local/lcs/data_for_paper/f4df24412d13df3fed18efb5ce4325cfb342a71f/ouro26-dflash2-a93330778835/`。目录内有各机 verified、按组绑定及原始 JSON、status.csv、summary.csv、RESULTS.md、progress.json 和进程日志。每 20 秒扫描变更，Git 通过 X5 复用通道核验快照。未产生测量的组只进入状态表。
- A13 控制、让卡、回收、释放 PID 依次为 2207583、2207534、2207559、2207568。A12 同序为 1850532、1850464、1850481、1850501，独立汇总为 1850511。两端复用原有成对轮询、pmon 和跨版本 GPU 租约，保护范围各限本版本。00:28 至 00:30 在 A13 GPU 6 领取 BBH Greedy、GPU 7 领取 AIME25 Greedy，遇外部进程后各让卡一次，均已自动在原卡重领。现场核实 watch_claims.live 为真，CPU 启动与 GPU 实测分开记，未生成完整结果不计入完成数。原表仍为 108/120 组、662/720 方法点，未派发额外 Pure DFlash2。

### Stage 2 主表快照，12 月 17 日 00:30:24 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 662/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 4998 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `100952b3d15ed9e97d0fdd8ee52f807f6e634a7b37428d4f7c935db4807eb639`。
- Ouro-2.6B-Thinking v2 LCSH 完成 0/30 组，2 组持有任务锁，18 组等待原卡，10 组等待原组结算，0 组失败。已单列 0/8 个尾批。独立快照 SHA256 为 `9d517a2937307220726f0b240dc8f5a02bbb053f877ae4b5cd3c636d6136a58f`。

### Stage 2 主表快照，12 月 17 日 00:31:26 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 662/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 4998 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `100952b3d15ed9e97d0fdd8ee52f807f6e634a7b37428d4f7c935db4807eb639`。
- Ouro-2.6B-Thinking v2 LCSH 完成 0/30 组，1 组持有任务锁，19 组等待原卡，10 组等待原组结算，0 组失败。已单列 0/8 个尾批。独立快照 SHA256 为 `5302ed1cbdbf8efcc7e9a916c6b103b4ab24f896f0d0d53a29ad6b514666f258`。

### Stage 2 主表快照，12 月 17 日 00:32:29 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 662/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 4998 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `100952b3d15ed9e97d0fdd8ee52f807f6e634a7b37428d4f7c935db4807eb639`。
- Ouro-2.6B-Thinking v2 LCSH 完成 0/30 组，1 组持有任务锁，19 组等待原卡，10 组等待原组结算，0 组失败。已单列 0/8 个尾批。独立快照 SHA256 为 `3b5487be0a0bdd83ef57851da59900b99c9a882885d8a71f76e6bc325c40def5`。

### Stage 2 主表快照，12 月 17 日 00:32:29 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 662/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 4998 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `100952b3d15ed9e97d0fdd8ee52f807f6e634a7b37428d4f7c935db4807eb639`。
- Ouro-2.6B-Thinking v2 LCSH 完成 0/30 组，1 组持有任务锁，19 组等待原卡，10 组等待原组结算，0 组失败。已单列 0/8 个尾批。独立快照 SHA256 为 `5302ed1cbdbf8efcc7e9a916c6b103b4ab24f896f0d0d53a29ad6b514666f258`。

### Stage 2 主表快照，12 月 17 日 00:33:32 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 662/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 4998 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `100952b3d15ed9e97d0fdd8ee52f807f6e634a7b37428d4f7c935db4807eb639`。
- Ouro-2.6B-Thinking v2 LCSH 完成 0/30 组，0 组持有任务锁，20 组等待原卡，10 组等待原组结算，0 组失败。已单列 0/8 个尾批。独立快照 SHA256 为 `0a6a0fe6cf70999c7111703523d7d4e5e3e2928161fb99bf1fcf445b255f4e83`。

### Stage 2 主表快照，12 月 17 日 00:33:32 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 662/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 4998 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `100952b3d15ed9e97d0fdd8ee52f807f6e634a7b37428d4f7c935db4807eb639`。
- Ouro-2.6B-Thinking v2 LCSH 完成 0/30 组，1 组持有任务锁，19 组等待原卡，10 组等待原组结算，0 组失败。已单列 0/8 个尾批。独立快照 SHA256 为 `3b5487be0a0bdd83ef57851da59900b99c9a882885d8a71f76e6bc325c40def5`。

### Stage 2 主表快照，12 月 17 日 00:33:32 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 662/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 4998 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `100952b3d15ed9e97d0fdd8ee52f807f6e634a7b37428d4f7c935db4807eb639`。
- Ouro-2.6B-Thinking v2 LCSH 完成 0/30 组，0 组持有任务锁，20 组等待原卡，10 组等待原组结算，0 组失败。已单列 0/8 个尾批。独立快照 SHA256 为 `0a6a0fe6cf70999c7111703523d7d4e5e3e2928161fb99bf1fcf445b255f4e83`。

### Stage 2 运维 42/10，2026-12-17 00:34 北京时间，处理最后一题之后的让卡

- 41/10 现场发现。A13 GPU 7 在 00:32:15 完成 AIME25 B=1 Greedy 最后一题，00:32:19 外部任务进入。SIGINT 发生于 bench.server 的 proc.wait(timeout=90)，服务日志记载随后关闭，done.json 未落盘。30 份请求文件 sha256sum *-0-0.json | sha256sum 为 e6a3e7239446694673638d2f1d1c8c85a1258f04a278cc5d18a2d88fd7a0d22d。只读逐题校验与复算退出 0。常规断点逻辑会跳过已保存的请求，但为退出仍启动服务，会再次被抢占。BBH 已保存 7 题，仍属未完成。仅停止本轮确认的本机 publisher 复用客户端 51267，接收器按提前 EOF 退出 1，主连接、远端监控、原队列和数据均不受影响。
1. 目的。对所有请求均已完成、仅关闭时中断的 v2 分批，核验留存证据后直接收尾，避免空启动。
2. 步骤。仅在原主机、原版本锁内验证每份原始 HTTP 输出、请求序号、时间、版本、同卡绑定、退出及让卡凭据。保存独立收尾审计，原请求不改动。Git 将纯排队和持锁波动合并，NFS 仍每 20 秒检查并即时发布变化。
3. 范围。paper_ouro26.py、paper_follow.py、对应测试及实验记录，不动运行时及旧队列。
4. 标准。30 题有完整证据的 AIME25 复算一致且不重跑。7 题的 BBH 不能结算。新测量及状态异常立即触发 Git 推送。
5. 风险。禁止把不完整请求、跨卡数据、未证实的中断或无关进程误判成收尾。沿用现有准入、独立锁、权重与同卡 AR 复核。
6. 验证。ruff、compileall、unittest 覆盖真收尾、缺失与错配、异常退出和流量合并，git diff --check 及冻结比较。仅推送 loopspec-test，运维树快进，在 A13 重核时间、原始文件哈希、CSV 与 GPU 进程。

- 42/10 本地 ruff 与 compileall 退出 0。unittest 78 项中 76 通过，1 跳过，1 错误，退出 1。test_shutdown_after_all_requests 的临时 job 缺 input_sha256，在写收尾凭据前触发 KeyError。未推送此候选。

### Stage 2 运维 43/10，收尾测试输入契约

1. 目的。补齐 42/10 的临时 job 对应的输入哈希。
2. 步骤。对测试目录内的 cases.json 求摘要，按正式格式放入 job。
3. 范围。仅 test_paper_ouro26.py 的测试样本及本记录。
4. 标准。正向收尾凭据完整，缺题、错版、错卡和过早让卡仍拒绝。
5. 风险。不省略真实摘要，不变更验证器、原始数据或现网进程。
6. 验证。重跑 42/10 的完整本地测试，随后按原计划在 A13 核对实证。

- 43/10 本地 ruff format --check、ruff check --isolated --select F,E9、compileall、uv run --offline --no-project --with torch python -m unittest（原 11 模块，78 项中 77 通过，1 项限远端）、git diff --check 与冻结差异均退出 0。正式数据变化与失败立即发送，仅等待原卡和持有租约之间的频繁切换至多约五分钟一次同步 Git。原始 NFS 进度保持 20 秒扫描。

### Stage 2 主表快照，12 月 17 日 00:39:47 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 662/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 4998 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `100952b3d15ed9e97d0fdd8ee52f807f6e634a7b37428d4f7c935db4807eb639`。
- Ouro-2.6B-Thinking v2 LCSH 完成 1/30 组，1 组持有任务锁，18 组等待原卡，10 组等待原组结算，0 组失败。已单列 0/8 个尾批。独立快照 SHA256 为 `e3a7e4198ebf5e3b0f6ae45f88f8208784788ddf2bc4307db2c852fa32f6fe00`。

- 43/10 上线。提交 4d210d16d1bb9d752d2a904ef9c1bb255262b248 在 loopspec-test 推送和运维树快进退出 0。AIME25 Greedy 在 A13 原机经相同验收代码写出 shutdown-recovery.json，30 份原请求合并哈希与此前一致。cpu-only --recover 复核 settled True，退出 0。v2 已结算 1/30，v1、v2 和 AR 分别为 171.5211、183.8903、46.4102 tok/s，后两版 LCSH 接受长度分别 4.2146、4.5196。快照 bf0c91e45。

### Stage 2 运维 44/10，2026-12-17 00:41 北京时间，LCS 与 LCSH Sampling 修复

- 用户紧急授权仅解冻 python/sglang/srt/speculative/lcs_*。先执行用户要求的暂停，00:37 起短暂停 v2 队列，随后用版本目录内 15 个带 sampling-hold 的原子组锁替代，Greedy 已继续。原表未结算的五个待派 Sampling 组也以同名标记锁定。另一个在跑的 A13 BBH Sampling 组，核验 UID、绑定、CPU 派工父进程 argv/cwd、活动锁和直系子进程后，仅以 pidfd 暂停本任务父进程 1063718，已运行的 LoopSpec 1926833 自然运行，禁止向旧 LCS 衔接。两处 Raven OOM 的 failed.json 保持。保护、pmon、原卡 UUID 锁与实时监控保留。原 A10 socket 拒绝后经原 X5 主连接重建 A10 交互终端 59140，8 张 A100-SXM4-80GB，0–3 有计算进程，4–7 四项判空。A11 未访问。
1. 目的。在不动其他算法、Greedy 主路径及历史数据的条件下降低 Sampling 的周期耗时和图捕获峰值，目标为 Ouro-1.4B B16 对 Greedy 额外个位数毫秒，其他指定配置显著改善，A10 GPU 5 的 Raven B16 按 0.88 通过。
2. 步骤。FP32 拒绝采样按行选一次残差，分开目标与草稿分布。Phase 0 单行读出、LCSH 第二中间阶段只追加，按实际索引更新草稿概率，减少图常驻缓冲区。用 CUDA Events 分解开销，逐项审核通过后才开启正式重测。
3. 范围。python/sglang/srt/speculative/lcs_utils.py、lcs_info.py、必要的 lcs_worker.py 与 lcs_ 前缀模块。本实验目录仅增加或更新 Sampling 相关测试、调度、审计、轻量报告。运行时隔离到独立 Git checkout，不改 f4df24412 目录。
4. 标准。target p 对 PyTorch AR 的 atol=rtol=0，接受与残差统计通过，诊断使用主表真实输入、无附加 2K。重测必做 LCS 60 组与 2.6B v2 LCSH 15 组。2.6B v1 视情况后续补，1.4B LCSH 暂缓。不重跑既有基线或 Greedy。缺 AR 的组不得跨卡计算。
5. 风险。R32 post 需使用有效槽位，不读尚未写入的临时 KV。混合阶段可能跨请求覆盖概率，图捕获不能引入同步或固定随机序列。原始证据只读，新结果按新 SHA 与版本隔离，全程判空及竞争让卡。
6. 验证。ruff、compileall、本地与远端 unittest、test_top_p、混合长度及拒采统计、选择器、原有测试，实机 SGLANG_LCS_CYCLE_PROFILE=1 与 nucleus_audit，比较归档对照及新测数据。所有任务经 X5，仅用 loopspec-test。

- 44/10 本地 compileall、diff --check、uv 离线 torch unittest 89 项中 88 通过 1 远端项跳过、test_hybrid.py 通过，均退出 0。ruff check --isolated --select F,E9 在 lcs_worker.py 的旧 _prepare_cycle 中报告 F841，退出 1。未推送。
### Stage 2 运维 45/10，修复离线静态检查
1. 目的。清除 F841，完整执行 44/10 验收。2. 步骤。移除未读取的 len(planned) 赋值。3. 范围。只动 lcs_worker.py 中该行及记录。4. 标准。原静态检查、测试全部符合预期。5. 风险。保持其余逻辑、接口和参数不变。6. 验证。重新执行 44/10 的 ruff、compileall、单测和 diff 检查，提交、同步、远端 CPU 测试再做实机诊断。
- 45/10 本地 ruff、compileall、test_hybrid、89 项 unittest（88 通过，1 限远端）、git diff --check 均退出 0。相对 f4df24412 的运行时仅 lcs_info、lcs_utils、lcs_worker 和新增的 lcs_sampling。

- 45/10 提交 53ed4da04acb1b6524767757a81f519150ccdc68，推送、独立部署、A12 test_top_p.py（5 个规模 atol=rtol=0）、test_hybrid.py --checkpoint onpolicy100k、A10 4 号卡 test_lcs_sampling.py --cuda 均退出 0。A12 合并运行首次退出 1，官方 floodgates.engines 被移植版同名包遮蔽，分进程 CHECK_REFERENCE=1 原 78 项和 Sampling、Floodgates 11 项均退出 0。A10 5 的 Raven MATH B16 0.88 捕获成功并跑完 3 批，因短行结束，正式计时段未集齐 active_rows=16 的全阶段 Events，采集器退出 1，不算验收通过。诊断目录为正式数据根下该完整 SHA 的 diagnostics/。A10 6 号卡 1.4B B16 MATH Sampling 后两批 20.80/20.20 ms，仅诊断。A13 1 号同卡 Ouro-2.6B B16 HumanEval LCS 后两批旧 42.51/43.13，新 36.91/37.09 ms。A10 7 号 Huginn B16 MATH 有 171.1 ms 在 model（含 post 和 lm_head），draft_q 1.30、target_p 2.52、verify_commit 0.37 ms。统计显示仅在启动期预捕获 Greedy 的旧流程会在 Sampling 缩批时二次捕获，污染早期实测。

### Stage 2 运维 46/10，2026-12-17 00:55 北京时间，Sampling 预捕获及逐阶段核验
1. 目的。消除 Sampling 初次缩批及首请求中不应计入解码的懒捕获，同时避免为单模式服务常驻两份图。
2. 步骤。仅新 Sampling 服务在启动期选择对应的固定阶段图和混合图。显式保留默认 Greedy 分支和按需补图。诊断以独立暖身采集所有行的固定阶段计时，同时保留每批观察值和活跃行数，不用暖身替代实测。
3. 范围。lcs_worker.py、bench.py、sampling_trial.py 及相关测试和记录。
4. 标准。默认路径不变，逐位分布和拒绝采样通过。Raven B16 A10 5 以原参数跑两组，四模型实测。将用户指定的额外耗时目标与实际同卡旧 Sampling 比较分列。
5. 风险。混合阶段内存、调度提前终止和诊断偏差。只在新专用 Sampling 服务选择新预捕获模式。图尺寸不等于活跃行数，单报样本量，零次完整回放不视为通过。
6. 验证。沿用 44/10 的静态检查和离线测试，分进程验证官方参考，再用 X5 上的三机卡状态、租约与让卡保护约束实机诊断。
- 46/10 本地 uvx --offline ruff format、ruff check --isolated --select F,E9、compileall、git diff --check、uv 离线 torch 原套件及新单测共 89 项（88 通过，1 项限远端）、test_hybrid.py 均退出 0。

- 46/10 部署。38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e 推送和独立 checkout 的 git pull --ff-only 退出 0，保留上版诊断目录。A12 CPU 和 A10、A13 GPU 验收并行，尚未签发正式放行。

### Stage 2 运维 47/10，2026-12-17 00:58 北京时间，独立 Sampling 重测队列
1. 目的。将新版必测 60 个 LCS 与 15 个 Ouro-2.6B v2 LCSH 逐点绑定历史 AR，绝不重置 Stage 1 或回写历史组。
2. 步骤。逐项读取 NFS 原绑定、输入哈希、AR 与旧方法证据，重用原端口以外的服务参数与 MT-Bench 历史，单独签发验收凭证。三机各自按原卡派发，利用 NFS 原子设备租约、组锁、四项判空及服务组保护，保留逐批断点。先做 2.6B v2，1.4B 只做 LCS。
3. 范围。本实验 sampling_queue.py、test_sampling_queue.py、轻量 CSV 和报告，独立运维目录。运行时停留在独立的已验收提交。所有新数据归入 /homes/ruoxi07/local/lcs/data_for_paper/<运行时完整 SHA>/。
4. 标准。75 个方法点唯一，方法与权重、host、UUID、输入和计时无错配，原 AR 未完成之处不产生倍率。整批、尾批与未完成独立显示。新旧 SHA 及 v2 权重 SHA 独立列，未验收不能派发。
5. 风险。历史 OOM 的两组及其他中断的原批可能无完整分母，不能用其他卡、其他组或旧版估算。竞争时只清理自己创建的服务，原有监视器与训练作业不动。
6. 验证。ruff、compileall、unittest、只读 75 点绑定盘点、未签发拒跑、同卡动态派发及实测原始记录抽查、报告与 Git 轻量快照。

- 46/10 验收进展。A12 原 78 项、Sampling 和 FG 11 项、真实 DFlash2 test_hybrid、test_top_p 及 A10 4 号 test_lcs_sampling --cuda 各退出 0。A10 GPU-82009e07-07c1-3a6c-5613-df2e45f63980 的 Raven B16 两组 0.88 各完成 5 批和 31 处审计，MATH 捕获后余 3616 MiB，未复现 OOM。
- 47/10 本地 compileall 与 unittest 95 项退出 0（94 项通过，1 项限远端）。ruff 报 F401（未使用的 command 导入）退出 1，未发布。

### Stage 2 运维 48/10，2026-12-17 01:03 北京时间，正式调度核验
1. 目的。修复静态检查，先测能签出同卡分母的批次。
2. 步骤。使用 command 验证运维 checkout 的干净分支和运行时差异，优先派发有 AR 的整批，保留缺 AR 尾批的未配对状态。显式拒绝 A11。
3. 范围。sampling_queue.py 与记录，运行时仍为 38ef3afe0。
4. 标准。95 个独立批组覆盖 75 个方法点，签发前拒跑，正式同卡断点写入。
5. 风险。冻结旧版本、运维和运行时 Git 树路径不同，不能混用。缺分母不得生成倍率。
6. 验证。重复 47/10 离线和三机只读核验，最后核查服务进程及逐请求 JSON。
- 48/10 本地 ruff format、check --isolated --select F,E9、compileall、git diff --check 和 95 项 unittest（94 通过，1 官方项限远端）退出 0。A12 新运行时的 lcsv2-bf16/oracle.py、test_ouro_fused.py 离线 sm80 编译及 TRITON_INTERPRET=1 均退出 0。20 万样本五种拒绝分布最大绝对误差 0.001605，8 组指定前缀与拒绝位置通过。

### Stage 2 主表快照，12 月 17 日 01:05:51 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 662/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 4998 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `100952b3d15ed9e97d0fdd8ee52f807f6e634a7b37428d4f7c935db4807eb639`。
- Ouro-2.6B-Thinking v2 LCSH 完成 6/30 组，1 组持有任务锁，13 组等待原卡，10 组等待原组结算，0 组失败。已单列 2/8 个尾批。独立快照 SHA256 为 `850ed2c45f172417f300ba3e5cd31426a1a26d034451d17ce5ba87e519476269`。

- 48/10 推送 dfecf3e0aa5132f9574a5bb9b6c4972cfe8513aa，A12 运维目录 git pull --ff-only、与 38ef3afe0 的 python/sglang 差异核对退出 0。三机 sampling_queue.py --inspect 各退出 0，A12 追加 6 项测试退出 0，--check 未签发按预期退出 1。验收的 9 组实际 HTTP 诊断共 279 个位置，目标分布逐位一致，277 个位置的输出在留存的 top12 中且概率大于零，另 2 个不能仅凭 top12 判定。17:05:35 UTC 审核 14 件证据后 A12 --approve 退出 0，SHA 为 38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e，运行时目录 /homes/ruoxi07/repo/sglang-fg-01a26ffa-sampling-pre，运维目录 /homes/ruoxi07/repo/sglang-fg-01a26ffa-sampling。A10、A12、A13 --watch 为 1272627、1908123、2344519，A12 --report 为 1908126。01:06 首轮 A10 4/5/7、A13 1/2/3 已派，A10 0–3 均有外部进程，A10 6 无 Sampling 绑定，A12 八卡在用。旧主表 f4df24412 的 108/120、662/720 与所有历史 OOM 保留，旧 Sampling 组锁继续有效。原 2.6B v2 在旧 SHA 下仅推进 Greedy，状态中的等待项包括冻结的 Sampling。
- 真实输入诊断（各前 6 个整批，Raven B16 各前 5 个整批。每批 1000 × unaligned_decode_s / max(spec_verify_ct)，取中位数）。A13 1 号 HumanEval B16 Ouro-2.6B LCS 43.29 → 38.32 ms，LCSH 52.95 → 46.67 ms；A13 2 号 MATH B16 LCSH 51.68 → 42.40 ms。LCSH 是旧 v1 对新 v2，变化含权重。A13 3 号 HumanEval B16 Huginn 190.08 → 165.18 ms，A10 7 号 MATH B16 Huginn 186.32 → 173.28 ms、HumanEval B8 Raven 77.19 → 59.14 ms。A10 5 号 Raven B16 MATH 和 HumanEval 分别为 82.11 和 82.75 ms，捕获后余 3616 和 3618 MiB。1.4B MATH B16 的诊断卡 A10 6 号，20.32 ms，满行回放 18.90 ms，含模型 15.39 ms，图内模型外新增工作总计约 3.51 ms。原 Sampling 和 Greedy 绑定 A10 3、0，均为他人计算，未跨卡计算倍率或重跑 Greedy。历史 +25、+77、+45 ms 不能等同这些批次的同卡实测差。

### Stage 2 运维 49/10，2026-12-17 01:07 北京时间，轻量结果持续同步
1. 目的。跨多小时测评保留同卡、双版本和独立尾批的可复核进度。旧归档与新版重测在报告中分开。
2. 步骤。在 A12 通过现存 X5 主连接传输白名单 CSV，检查新旧版本、输入、主机和卡。仅在状态、结算或定时摘要变化时更新 Git。原正式快照继续用 paper_follow 的验收。
3. 范围。sampling_follow.py、test_sampling_follow.py、paper_follow.py 的发布白名单参数、RESULTS.md、record.md 及轻量 CSV。不更改运行时和在跑测评。
4. 标准。每个方法都能区分整批和尾批。75 点和 95 个批组无额外方法，缺配对的结果不计倍率。只有白名单文件能提交到 loopspec-test。
5. 风险。NFS 不同 CSV 读到相邻周期、允许外部任务抢卡、另一个工作区并发修改。不同步的快照等待下轮，已结算行不可丢失，不暂存他人改动，避免重复 SSH 认证。
6. 验证。ruff、compileall、原有与新增 unittest、真实 NFS 只读帧检查，再启动发布及核验 origin。
- 49/10 本地 ruff format、ruff check --isolated --select F,E9、compileall、git diff --check 和 98 项单测（97 通过，1 官方项仅限远端）均退出 0。首点 A13 2 号 AIME25 B1 Sampling 的 v2 LCSH 使用 30 个请求，整批 186.328 tok/s，原卡 AR 45.591 tok/s，4.087 倍，接受长度 4.739。旧 v1 为 137.155 tok/s 和 3.806。旧权重与运行时均变化。01:10 的 NFS 共有 5 条整批观测含 Raven B16 HumanEval 10 批，1 个方法点已齐全。

- 49/10 提交 b854846b6c0fc3422ec0f05a1c8045c010ae65cd，推送和远端快进退出 0。真实 --send --once 帧的 CLI 在本地退出 1。argparse 的 group 变量遮蔽了同名的组键函数。导入模块直接执行 receive 读取同一 NFS 版本退出 0，校验通过 95 行账本、6 行汇总。未启动自动发布。
### Stage 2 运维 50/10，2026-12-17 01:12 北京时间，隔离 CLI 参数
1. 目的。使只读验收与后台同步用相同的函数入口。
2. 步骤。参数解析放入 main，避免遮蔽分组键，新增命令行测试。
3. 范围。sampling_follow.py、test_sampling_follow.py、记录。
4. 标准。真实只读帧、首次落盘和后续增量均能通过相同检查。
5. 风险。CLI 的模块级变量、两个快照的竞态，不对历史数据放宽任何约束。
6. 验证。执行 49/10 的离线检查和远端真实帧端到端验证。

### Stage 2 主表快照，12 月 17 日 01:12:06 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 662/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 4998 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `100952b3d15ed9e97d0fdd8ee52f807f6e634a7b37428d4f7c935db4807eb639`。
- Ouro-2.6B-Thinking v2 LCSH 完成 6/30 组，0 组持有任务锁，14 组等待原卡，10 组等待原组结算，0 组失败。已单列 2/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 01:12:20 北京时间，重测已测完 1/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 0/60，Ouro-2.6B v2 LCSH 有 1/15。按整批和尾批分开计，7 个在跑，79 个待派，7 个已配对，0 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `fa1c57a5d232ae5ce0dc57b8c6b281efa157437d1b09fa8ee7a33c5302f9f8f0`。

- 50/10 本地 ruff、compileall、git diff --check 和 99 项测试（98 项通过，1 项限远端）均退出 0。现存 X5 与 A12 主连接核对通过，sampling_follow.py --send --once 至本地 --once 和 --initial --once 均退出 0。01:12:20 的正式版本账本 95 行，整批汇总 7 行，旧版 108/120 组和 662/720 方法未改动。截至 01:12:41，A10 5 日志已确认另一处 Raven B16 MATH-500 的 31 个整批全部落盘，1114.333 tok/s，同卡 2.420 倍，等待下一轮 CSV。

- 50/10 提交 eb6e807e1947260c3431753fb085f43039194b32 已推送，A12 通过 git pull --ff-only 同步，旧官方参考加调度 88 项、新采样和 FG 11 项均退出 0。读到独立 tail 缺 AR 的真实状态，客户端同卡验证退出 0，未生成倍率。A10 5 号两处旧 OOM 均完成整批。

### Stage 2 运维 51/10，2026-12-17 01:15 北京时间，A13 BBH 旧派工交接
1. 目的。在原 LoopSpec 自然结束以后释放暂停的本次 CPU 派工父进程的租约，原卡可按新 SHA 继续 LCSH 和 LCS。避免父进程恢复后派发旧 Sampling。
2. 步骤。只针对已由本任务暂停的 A13 1063718，核对开机 ID、UID、starttime、cwd、完整 argv、父子关系、原签名和设备锁。只在其子进程 1926833 已退出且 ready 条件满足时，通过 pidfd 向已暂停的 CPU 父进程发中断，并在确认待处理中断后恢复以退出。保留旧组阻派标记。无其他进程信号目标。
3. 范围。一次性交接运维脚本及测试、记录，不变更任何在跑服务、调度逻辑、实验数据或分母。
4. 标准。运行中的 LoopSpec 不受影响，未完成或身份不符时不发信号。全程不向任何 GPU 服务进程发信号。仅在旧作业退出和四项判空后，原卡可继续按新队列获得任务。
5. 风险。PID 复用、旧任务自然退出与外部作业交错。所有核验失败均不操作，旧组锁内保留 sampling-hold 防止旧控制器重新启动，旧锁 rmdir 将因非空被拒，设备租约由外层 finally 正常释放。
6. 验证。ruff、compileall、进程身份和状态单测、A13 只读核验后再启动一次性等待。核查输出与原 GPU 保护状态。
- 51/10 本地 ruff、compileall、git diff --check 及 101 项单测（100 通过，1 限远端）均退出 0。01:15:41，10/75 方法点完成测量，8 点可报完整同卡倍率，Raven B16 两组独立尾批已测，MATH-500 469.310 tok/s，HumanEval 510.635 tok/s，无原 AR 倍率。

- 51/10 aa30677fa0daa769fe765420d5a202c2dcd060df 推送与 git pull 退出 0，A13 两项核验单测及只读执行退出 0。A13 2394923 仅等待已暂停的本任务派工父进程的原子进程身份核验及其 LoopSpec 子进程自然结束，01:16:33 尚未发出中断。旧队列未恢复 Sampling。真实混合帧客户端对新出现的 Raven MATH-500 B16 尾批空的 live_B_tok_s 抛出 ValueError，退出 1。原始四行输出长为 128、128、128、1，最后一行首 token 停止，无全行共同解码区间，live_B_tokens=0、live_B_seconds=0.0、live_B_tok_s=null。
### Stage 2 运维 52/10，2026-12-17 01:17 北京时间，零活跃区间
1. 目的。严格区分零活跃时长与数值吞吐。2. 步骤。只有 live_B_tokens 与 live_B_seconds 均为零时才允许该吞吐为空，拒绝伪零和其他不一致数据。3. 范围。sampling_follow.py、test_sampling_follow.py 和记录。4. 标准。能读实测提前终止的独立尾批，不补值，不计算不存在的 AR 倍率。5. 风险。不能改变时钟或重算历史请求。6. 验证。51/10 原测试加零活跃时长测试，核对真实帧并检查首次增量推送。
- 52/10 本地 ruff、compileall、git diff --check、101 项 unittest（100 通过，1 限远端）及 A12 真实数据 --once 帧校验退出 0，读到 16 条已配对、2 个无分母尾批。

- 52/10 发布。b4ee09144facd1bb635ceb6d26b104674f4e97d8 在 loopspec-test 推送及运维 git pull --ff-only 退出 0。A12 CHECK_REFERENCE=1 调度和官方组 90 项、采样与 FG 11 项分进程全部通过，退出 0。最新 --send --once 客户端校验 95 批组退出 0，含 2 个无分母尾批。正式运行时仍为 38ef3afe0，git diff --exit-code 38ef3afe0 -- python/sglang 退出 0。自动发布使用 X5 与 A12 的存活 ControlMaster，限定本目录已有轻量表及记录，遇到本地已跟踪文件并发改动、分支变化或校验失败会停止发布。远端测评与本地 Git 传输相互独立。

### Stage 2 主表快照，12 月 17 日 01:18:21 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 662/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 4998 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `100952b3d15ed9e97d0fdd8ee52f807f6e634a7b37428d4f7c935db4807eb639`。
- Ouro-2.6B-Thinking v2 LCSH 完成 6/30 组，0 组持有任务锁，14 组等待原卡，10 组等待原组结算，0 组失败。已单列 2/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 01:18:41 北京时间，重测已测完 12/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 4/60，Ouro-2.6B v2 LCSH 有 6/15。按整批和尾批分开计，6 个在跑，65 个待派，20 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `16878d0358ce2472590728b5329e664369e8a93a4222d5513ebdcbe05568397f`。

### Stage 2 主表快照，12 月 17 日 01:18:21 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 662/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 4998 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `100952b3d15ed9e97d0fdd8ee52f807f6e634a7b37428d4f7c935db4807eb639`。
- Ouro-2.6B-Thinking v2 LCSH 完成 6/30 组，0 组持有任务锁，14 组等待原卡，10 组等待原组结算，0 组失败。已单列 2/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 01:19:01 北京时间，重测已测完 13/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 5/60，Ouro-2.6B v2 LCSH 有 6/15。按整批和尾批分开计，6 个在跑，63 个待派，22 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `6de101ff01c4c6a6a93098ad9dcf12f39c349cb684b04b6c58b2205312c526dd`。

### Stage 2 主表快照，12 月 17 日 01:20:26 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 662/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 4998 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `100952b3d15ed9e97d0fdd8ee52f807f6e634a7b37428d4f7c935db4807eb639`。
- Ouro-2.6B-Thinking v2 LCSH 完成 6/30 组，0 组持有任务锁，14 组等待原卡，10 组等待原组结算，0 组失败。已单列 2/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 01:20:41 北京时间，重测已测完 13/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 5/60，Ouro-2.6B v2 LCSH 有 6/15。按整批和尾批分开计，6 个在跑，62 个待派，23 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `4a542fc79dad29290371e6ee1bd8b01af03105b7bb461f05c069f356f7d7862b`。

### Stage 2 主表快照，12 月 17 日 01:21:29 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 662/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 4998 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `100952b3d15ed9e97d0fdd8ee52f807f6e634a7b37428d4f7c935db4807eb639`。
- Ouro-2.6B-Thinking v2 LCSH 完成 6/30 组，0 组持有任务锁，14 组等待原卡，10 组等待原组结算，0 组失败。已单列 2/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 01:21:42 北京时间，重测已测完 13/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 5/60，Ouro-2.6B v2 LCSH 有 6/15。按整批和尾批分开计，4 个在跑，62 个待派，25 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `a05a61c81b52ab6e2fcfbce393001a4c49c8025b6d2db71121a63b0136731f48`。

### Stage 2 主表快照，12 月 17 日 01:22:32 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 662/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 4998 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `100952b3d15ed9e97d0fdd8ee52f807f6e634a7b37428d4f7c935db4807eb639`。
- Ouro-2.6B-Thinking v2 LCSH 完成 6/30 组，0 组持有任务锁，14 组等待原卡，10 组等待原组结算，0 组失败。已单列 2/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 01:22:23 北京时间，重测已测完 14/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 6/60，Ouro-2.6B v2 LCSH 有 6/15。按整批和尾批分开计，6 个在跑，59 个待派，26 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `732ea43740894f119a818b436c522eb934051dffb76d24f90dd68f79b7a738ee`。

### Stage 2 主表快照，12 月 17 日 01:23:34 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 662/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 4998 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `100952b3d15ed9e97d0fdd8ee52f807f6e634a7b37428d4f7c935db4807eb639`。
- Ouro-2.6B-Thinking v2 LCSH 完成 6/30 组，1 组持有任务锁，13 组等待原卡，10 组等待原组结算，0 组失败。已单列 2/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 01:23:43 北京时间，重测已测完 15/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 7/60，Ouro-2.6B v2 LCSH 有 6/15。按整批和尾批分开计，5 个在跑，59 个待派，27 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `015027b7335317365dc2e949984e65446261dccdc0352cc9fa39b83c50aa1e8c`。

### Stage 2 主表快照，12 月 17 日 01:25:39 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 662/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 4998 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `100952b3d15ed9e97d0fdd8ee52f807f6e634a7b37428d4f7c935db4807eb639`。
- Ouro-2.6B-Thinking v2 LCSH 完成 6/30 组，1 组持有任务锁，13 组等待原卡，10 组等待原组结算，0 组失败。已单列 2/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 01:25:43 北京时间，重测已测完 16/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 8/60，Ouro-2.6B v2 LCSH 有 6/15。按整批和尾批分开计，7 个在跑，56 个待派，28 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `8c33ffbf768796d889dc4ccfe3dd61f353332b9f8eacf2c1afb342ff670fbb38`。

### Stage 2 主表快照，12 月 17 日 01:26:42 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 662/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 4998 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `100952b3d15ed9e97d0fdd8ee52f807f6e634a7b37428d4f7c935db4807eb639`。
- Ouro-2.6B-Thinking v2 LCSH 完成 6/30 组，0 组持有任务锁，14 组等待原卡，10 组等待原组结算，0 组失败。已单列 2/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 01:26:43 北京时间，重测已测完 17/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 9/60，Ouro-2.6B v2 LCSH 有 6/15。按整批和尾批分开计，6 个在跑，55 个待派，30 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `15c6518bd0f62d7e34e51a2d4437ead590e575f158b237c7a2f6545a9466e75f`。

### Stage 2 主表快照，12 月 17 日 01:27:44 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 662/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 4998 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `100952b3d15ed9e97d0fdd8ee52f807f6e634a7b37428d4f7c935db4807eb639`。
- Ouro-2.6B-Thinking v2 LCSH 完成 6/30 组，0 组持有任务锁，14 组等待原卡，10 组等待原组结算，0 组失败。已单列 2/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 01:27:44 北京时间，重测已测完 18/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 10/60，Ouro-2.6B v2 LCSH 有 6/15。按整批和尾批分开计，7 个在跑，53 个待派，31 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `356f714156497d24bc3cfd70cf11e288848147ab370e9792d57053e388ef7d0b`。

### 52/10 后续验收与正式进度，2026-12-17 01:28 北京时间
- 未再修改运行时。A10 6 号卡 torch.set_default_device("cuda") 后运行 test_lcs_sampling 的 test_distribution、test_edges、test_p，3 项均通过，退出 0。结果留存于新 SHA 的 diagnostics/cuda-law-a106-1797441678306959766/test.log。用 report.distribution 对 19 个已完成整批方法各取前 128 个相同输入抽查，读取同卡原 AR，1,999 次置换，最小 p=0.134，退出 0。描述性结果为 diagnostics/descriptive-prefix-128.json。
- A10 0–3 在 01:25 前后释放，GPU 3 自动启动原绑定的 1.4B，GPU 2 自动启动 Huginn。0、1 没有 Sampling 正式绑定，按四项判空及设备租约限定只做历史 Greedy 同卡的 Sampling 诊断。相同 MATH-500 B16 输入哈希、同卡前 6 批，Ouro-1.4B 的 17.92 → 20.30 ms，差 2.38 ms，逐批差值中位数 2.32 ms。Huginn 180.63 → 173.81 ms，差 −6.83 ms，逐批差值中位数 1.41 ms。两次 SGLANG_LCS_CYCLE_PROFILE=1 及 nucleus_audit 均完成，未重跑 Greedy。正式 1.4B HumanEval B16 10 个整批在 A10 3 号原卡从 1020.740 提升至 2033.109 tok/s，10 批周期中位数 27.492 → 21.542 ms。
- 自动同步进程 54081 的客户端 54090 通过 X5 与 A12 已有连接校验轻量快照，已成功多次提交至 loopspec-test。Raven 尾批新结果已保留。旧 Raven MATH-500 B8 尾批与 B16 尾批有相同卡和输入，但申请 B 不同，不挪作 B16 的 AR。旧 HumanEval 的另两批同哈希候选物理卡不同，MT-Bench 旧 AR 没有成功记录，故相关倍率和历史仍缺。

### Stage 2 主表快照，12 月 17 日 01:27:44 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 662/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 4998 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `100952b3d15ed9e97d0fdd8ee52f807f6e634a7b37428d4f7c935db4807eb639`。
- Ouro-2.6B-Thinking v2 LCSH 完成 6/30 组，1 组持有任务锁，13 组等待原卡，10 组等待原组结算，0 组失败。已单列 2/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 01:28:24 北京时间，重测已测完 18/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 10/60，Ouro-2.6B v2 LCSH 有 6/15。按整批和尾批分开计，7 个在跑，52 个待派，32 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `cc0a9a97fbfa8ba8ea9ee68da7fc59eeb9f2ec35b333bff3a1859edd896f72e7`。

### Stage 2 主表快照，12 月 17 日 01:28:47 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 662/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 4998 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `100952b3d15ed9e97d0fdd8ee52f807f6e634a7b37428d4f7c935db4807eb639`。
- Ouro-2.6B-Thinking v2 LCSH 完成 6/30 组，0 组持有任务锁，14 组等待原卡，10 组等待原组结算，0 组失败。已单列 2/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 01:28:44 北京时间，重测已测完 19/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 11/60，Ouro-2.6B v2 LCSH 有 6/15。按整批和尾批分开计，7 个在跑，51 个待派，33 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `628167a85bf15dc0bb6b1c9d22bbf49fde53f2c18572bf061f53a4f78ae83e8d`。

### Stage 2 主表快照，12 月 17 日 01:29:49 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 662/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 4998 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `100952b3d15ed9e97d0fdd8ee52f807f6e634a7b37428d4f7c935db4807eb639`。
- Ouro-2.6B-Thinking v2 LCSH 完成 6/30 组，0 组持有任务锁，14 组等待原卡，10 组等待原组结算，0 组失败。已单列 2/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 01:29:44 北京时间，重测已测完 20/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 12/60，Ouro-2.6B v2 LCSH 有 6/15。按整批和尾批分开计，6 个在跑，51 个待派，34 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `7644c7c9e2ea1e076b49a8188acb414b4888aa375cba09cee29f5bb53fae3f16`。

### Stage 2 主表快照，12 月 17 日 01:29:49 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 662/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 4998 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `100952b3d15ed9e97d0fdd8ee52f807f6e634a7b37428d4f7c935db4807eb639`。
- Ouro-2.6B-Thinking v2 LCSH 完成 6/30 组，1 组持有任务锁，13 组等待原卡，10 组等待原组结算，0 组失败。已单列 2/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 01:30:04 北京时间，重测已测完 23/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 15/60，Ouro-2.6B v2 LCSH 有 6/15。按整批和尾批分开计，6 个在跑，48 个待派，37 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `0e397899fa40dd7fe5e64d9f52a681bf0dbd25ef057a6dc01d45d9edbf126b34`。

### Stage 2 运维 53/10，2026-12-17 01:33 北京时间，竞争让卡与争用证据隔离
- 01:32 发现 A10 GPU 3 的 1.4B MATH-500 B16 服务与外部新进程同卡。保护线程于 01:30:14 写出 yield，但后台 worker 从异步 shell 继承 SIGINT 忽略（SigIgn=0x1001007），故未立即退出。01:32:11 本任务服务开始退出，01:32:20 确认 GPU 上仅余外部进程。未向该外部进程发信号。已设新 SHA/pause 并停止本地汇总 SSH 子通道，X5 与各实验会话保留。发现 A13 另有 3 条 yield。暂停期间检查全部本任务服务。
1. 目的。让竞争保护即使在 nohup、后台 shell、请求阻塞和服务启动期也有效。不发布竞争污染的数据。
2. 步骤。核对自有 worker 和服务的 UID、PID、PGID、父子、绑定、命令和租约后让旧保护的本任务服务退出，已有正常请求留存。新保护使用独立可验证的子进程身份，显式设置 SIGINT，拒绝带竞争标记的结算。将冲突原始请求原样隔离，修订已发布的受影响记录且其余保持不变。
3. 范围。当前实验 sampling_trial.py、sampling_queue.py、sampling_follow.py、相关测试与独立运维脚本。38ef3afe0 和 f4df24412 的运行时代码、AR 和其他方法结果不改。
4. 标准。外部进程零信号。主进程阻塞或继承忽略 SIGINT 时仍能停止自有服务，不能在出现竞争后继续发布。仅同卡恢复未完成或已明确失效的 LCS 和 LCSH。
5. 风险。PID 复用、短命外部进程、监控失败、NFS 延迟和跨进程残留。保留冲突证据和已发布原快照，仅允许审核明确的隔离范围，保持旧版暂停。
6. 验证。进程模拟、无 GPU 单测、ruff、compileall、后台真机中断演练、原始记录回查、同卡复测和快照一致性。
- 具体改动落在 bench.py 的可选 guard 绑定、sampling_guard.py、sampling_queue.py、sampling_trial.py、test_sampling_guard.py 和 sampling_quarantine.py。撤回两条旧汇总采用单次精确匹配并保留原行，sampling_follow.py 的不可变性校验不变。

### Stage 2 主表快照，12 月 17 日 01:44:30 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 663/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 5057 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `d847cb2e1ef7f1ff5a83d96729e8dac94ff4decd984ac72cc8e90d9ce65769ec`。
- Ouro-2.6B-Thinking v2 LCSH 完成 7/30 组，0 组持有任务锁，13 组等待原卡，10 组等待原组结算，0 组失败。已单列 3/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 01:44:47 北京时间，重测已测完 23/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 16/60，Ouro-2.6B v2 LCSH 有 5/15。按整批和尾批分开计，0 个在跑，54 个待派，37 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `102427a03f8aea4ad84b0c44f647dbe41f44919f7ea1420c4ad268d448641a3c`。

### 53/10 验收和数据修订，2026-12-17 01:45 北京时间
- 运维提交 `441e74237b4ee1da83696d6a98a7cc77b2945fe0` 已推送并经 X5 在共享运维仓库 git pull --ff-only，退出 0。运行时仍为 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`。本地 uvx --offline ruff format、ruff check --isolated --select F,E9、compileall、git diff --check 和 unittest 均退出 0，105 项中通过 104 项，1 项限远端。A12 用原 venv 和只读参考运行 94 项运维和 11 项算法测试，全部通过。日志在新 SHA 的 diagnostics/a12-ops53.log 与 a12-53cpu.log。
- A13 1 号卡满足四项判空后，在共享租约内执行 nohup setsid test_sampling_guard.py --cuda 1。单独的 CUDA 测试进程持有最小张量，注入模拟竞争读数。确认后台继承忽略 SIGINT，0.491 秒内停止测试子进程，独立对照存活，前一条已复检的请求保留，争用窗口内请求隔离，GPU 复查空闲。演练退出 0，见 diagnostics/a13-guard-1797442924.log。未向任何外部进程发信号。
- A12 暂停期间 sampling_quarantine.py 预检和 --apply、sampling_queue.py --check 和 --inspect 均退出 0。新 SHA 下 quarantine/round53/manifest.json 记录原位置和哈希，verified.json 确认移至隔离目录后校验一致。四条告警中 3 次运行曾产生结果，1 次未完成。两项中断的 Huginn B1（HumanEval 与 MT-Bench）保留原卡已成功请求，仅隔离失败标记。
- 原提交 923aadf81 的重测 CSV 哈希 0e397899fa40dd7fe5e64d9f52a681bf0dbd25ef057a6dc01d45d9edbf126b34。只撤回已发布的 A13 7 号卡 2.6B HumanEval B1 LCS 和 LCSH 两行，均为输入 5b9c4c45f1df9e103c20b0b07a95d7a0d5a036db7a852284efaf1471fe7b6a1c，原行及原因见 sampling-quarantine-38ef3afe0.csv。此前对应快照中的两条值不再用于结论。其余历次结果逐字段不变，重测表换入另两条正常结果。diagnostics/descriptive-prefix-128.json 原 19 项剔除上述两行后余 17 项，最小 p 仍为 0.134。旧版 BBH LoopSpec 是暂停前已在运行的服务自然完成，新增记录沿用其原始结果。
- 01:45:30 验证签发文件未变，将本轮暂停标志原样归档后恢复控制器。01:45:57 A10 的 3 个、A13 的 2 个新服务父进程均为 SigIgn=0x1001005，SigCgt 含 SIGINT。A10 4、5、7 号卡分别接续 Huginn HumanEval、Raven HumanEval、Huginn MT-Bench。A13 4、7 号卡接续 2.6B v2 LCSH BBH、HumanEval。A12 全部卡占用，A10 0、1、3、6 号卡仍为外部进程。旧 Sampling 仍暂停。

### Stage 2 主表快照，12 月 17 日 01:50:45 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 663/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 5066 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `d847cb2e1ef7f1ff5a83d96729e8dac94ff4decd984ac72cc8e90d9ce65769ec`。
- Ouro-2.6B-Thinking v2 LCSH 完成 7/30 组，1 组持有任务锁，12 组等待原卡，10 组等待原组结算，0 组失败。已单列 3/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 01:51:09 北京时间，重测已测完 27/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 19/60，Ouro-2.6B v2 LCSH 有 6/15。按整批和尾批分开计，5 个在跑，45 个待派，41 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `280cc11a88c054373265ae4dc7a16b0e734ba919450e8f5e9c0ece01b73b4e2b`。

### Stage 2 主表快照，12 月 17 日 01:53:53 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 663/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 5066 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `d847cb2e1ef7f1ff5a83d96729e8dac94ff4decd984ac72cc8e90d9ce65769ec`。
- Ouro-2.6B-Thinking v2 LCSH 完成 7/30 组，1 组持有任务锁，12 组等待原卡，10 组等待原组结算，0 组失败。已单列 3/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 01:54:10 北京时间，重测已测完 28/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 20/60，Ouro-2.6B v2 LCSH 有 6/15。按整批和尾批分开计，4 个在跑，45 个待派，42 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `f81101d943ddcee5fff224cd5c38b68f627ecc7fdafb39bd03c9bdeac4bd00ba`。

### Stage 2 主表快照，12 月 17 日 01:57:01 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 663/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 5066 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `d847cb2e1ef7f1ff5a83d96729e8dac94ff4decd984ac72cc8e90d9ce65769ec`。
- Ouro-2.6B-Thinking v2 LCSH 完成 7/30 组，1 组持有任务锁，12 组等待原卡，10 组等待原组结算，0 组失败。已单列 3/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 01:56:51 北京时间，重测已测完 29/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 21/60，Ouro-2.6B v2 LCSH 有 6/15。按整批和尾批分开计，4 个在跑，44 个待派，43 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `ebb36d9b5ecf6798b8b6358f1b6afa5b3c127d3d7e68027a1d5f14a2f9d839d3`。

### Stage 2 主表快照，12 月 17 日 02:05:21 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 663/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 5066 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `d847cb2e1ef7f1ff5a83d96729e8dac94ff4decd984ac72cc8e90d9ce65769ec`。
- Ouro-2.6B-Thinking v2 LCSH 完成 7/30 组，0 组持有任务锁，13 组等待原卡，10 组等待原组结算，0 组失败。已单列 3/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 02:05:14 北京时间，重测已测完 30/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 22/60，Ouro-2.6B v2 LCSH 有 6/15。按整批和尾批分开计，4 个在跑，43 个待派，44 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `e5566eed3a59777ba6de1a7eeda988eeb62c10beaa972b7d4b75ad38da11f51f`。

### Stage 2 主表快照，12 月 17 日 02:06:24 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 663/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 5066 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `d847cb2e1ef7f1ff5a83d96729e8dac94ff4decd984ac72cc8e90d9ce65769ec`。
- Ouro-2.6B-Thinking v2 LCSH 完成 7/30 组，1 组持有任务锁，12 组等待原卡，10 组等待原组结算，0 组失败。已单列 3/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 02:06:14 北京时间，重测已测完 31/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 23/60，Ouro-2.6B v2 LCSH 有 6/15。按整批和尾批分开计，5 个在跑，41 个待派，45 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `6f41fbd446f92d031e7e980e3ea4b9b38487ca3b8aaeed742cd2ba3d56b030cd`。

### Stage 2 主表快照，12 月 17 日 02:14:44 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 663/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 5066 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `d847cb2e1ef7f1ff5a83d96729e8dac94ff4decd984ac72cc8e90d9ce65769ec`。
- Ouro-2.6B-Thinking v2 LCSH 完成 7/30 组，0 组持有任务锁，13 组等待原卡，10 组等待原组结算，0 组失败。已单列 3/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 02:14:36 北京时间，重测已测完 32/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 24/60，Ouro-2.6B v2 LCSH 有 6/15。按整批和尾批分开计，4 个在跑，41 个待派，46 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `10105ce4b706246de4eeb1759760a340e8d02d650150ae210899acb6bcc028ce`。

### Stage 2 主表快照，12 月 17 日 02:16:49 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 663/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 5066 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `d847cb2e1ef7f1ff5a83d96729e8dac94ff4decd984ac72cc8e90d9ce65769ec`。
- Ouro-2.6B-Thinking v2 LCSH 完成 7/30 组，1 组持有任务锁，12 组等待原卡，10 组等待原组结算，0 组失败。已单列 3/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 02:16:37 北京时间，重测已测完 33/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 25/60，Ouro-2.6B v2 LCSH 有 6/15。按整批和尾批分开计，5 个在跑，39 个待派，47 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `47a4fb9864d12acfb03026759213414ed2c23b1d6fb889f4ca17e14482c27f1c`。

### Stage 2 主表快照，12 月 17 日 02:25:10 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 663/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 5066 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `d847cb2e1ef7f1ff5a83d96729e8dac94ff4decd984ac72cc8e90d9ce65769ec`。
- Ouro-2.6B-Thinking v2 LCSH 完成 7/30 组，1 组持有任务锁，12 组等待原卡，10 组等待原组结算，0 组失败。已单列 3/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 02:25:40 北京时间，重测已测完 34/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 26/60，Ouro-2.6B v2 LCSH 有 6/15。按整批和尾批分开计，4 个在跑，39 个待派，48 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `bd981f6223ef2f62c0ad68e0f078a223a21ca82161724a2aa5e7ec55ba17d84e`。

### Stage 2 运维 54/10，2026-12-17 02:36 北京时间，分版本核对 v2 覆盖进度
- 02:34 通过现有 X5 与三台目标机的会话检查所有 GPU、compute-apps、pmon、租约、控制器及进程。新运行时已测完 34/75，完整配对 32 点（LCS 26、2.6B v2 LCSH 6）。A10 4、5、7 号与 A13 4、7 号运行 5 个批次。A12 全部及 A10 3 号卡有外部占用。无未派发的可用原卡。旧版有 6 个主组和 15 个 v2 Sampling 暂停标记。
- A13 6 号卡持有的 2.6B v2 BBH Greedy 已写入 109/6511 个请求。02:34 原卡短暂空闲时已认领，检测到另一 UID 占用后本任务主动让卡。02:35 原卡仅见外部进程，既有请求保留。02:36 A12 旧表已完成 108/120 组，v2 旧表已完成 7/30，均为 Greedy。新旧表按版本独立写入 NFS。切换前只暂停本机 Git 快照接收端，不暂停远端任务。
1. 目的。让每次发布都能从两版独立账本看清 2.6B v2 LCSH 的真实覆盖数，避免旧表 7/30 被理解成包含重测。
2. 步骤。在已验证的两个快照中，按数据集、申请 B、模式和批次核验 host、UUID、输入哈希与草稿版本。只取 f4df24412 Greedy 和 38ef3afe0 Sampling。要求所有应有批次均配对，再按模式分列并加总。
3. 范围。实验目录 sampling_follow.py、test_sampling_follow.py、record.md 和自动生成的 RESULTS.md。只更新报表，不改动采样器、调度、已发布数据、原始 JSON 或原有 CSV 定义。
4. 标准。现场期望 7/15 Greedy 与 6/15 Sampling 共 13/30。重复、缺分母、缺尾批或输入及版本错配不计入完成数。不得混算吞吐或倍率。
5. 风险。新旧状态更新有时间差，旧表暂停的 Sampling 不能重复计数。保留每行 SHA 与原哈希校验，对版本或绑定漂移拒绝发布。
6. 验证。本地 ruff、compileall、unittest、git diff --check，通过 X5 已有通道验证真实快照。仅发布 loopspec-test，运维树快进后 A12 验证，核对 CPU 汇总进程、NFS 与 Git 及各 GPU 任务连续性。
- 54/10 本地 uvx --offline ruff format、ruff check --isolated --select F,E9、python3 -m compileall、git diff --check 与 uv 离线 unittest 均退出 0。106 项中 105 项通过，1 项官方参考限远端。02:37:47 A12 真实 NFS 快照经已确认存活的 X5 和 A12 主连接发送到新版接收逻辑，--once 验证退出 0。旧表 30 组的 15 个 Sampling 组与新表 19 条整批和尾批绑定一致，实际已配齐 7 个 Greedy、6 个 Sampling。
- 54/10 验收。报表提交 `ee2b8c8b94cc8c11f2e3fc23de5b25b68a105d9f` 已推送到 loopspec-test。A12 共享运维树 git pull --ff-only 与 git diff --exit-code 38ef3afe0 HEAD -- python/sglang 均退出 0。A12 运行包含官方参考的 95 项运维测试和 11 项算法测试，全部通过，退出 0，见 38ef3afe0 的 diagnostics/a12-ops54.log 与 diagnostics/a12-54cpu.log。sampling_queue.py --check 和 --inspect 均退出 0，确认 95 个批次及原始放行文件，未重新签发。A13 两个 Sampling 任务继续写入。A10 5 号原卡的 Raven GSM8K 1,319 条已完成，整批 151.102 tok/s，倍率 4.128×。02:39:40 自动接续同卡 MATH-500 B=8 的独立尾批。

### Stage 2 主表快照，12 月 17 日 02:39:47 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 663/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 5066 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `d847cb2e1ef7f1ff5a83d96729e8dac94ff4decd984ac72cc8e90d9ce65769ec`。
- Ouro-2.6B v2 LCSH 已配齐 13/30 组。Greedy 为 7/15（`f4df24412`），Sampling 为 6/15（`38ef3afe0`）。仅合计覆盖数，吞吐和倍率分版本报告。下方旧版 30 组账本中的 Sampling 已暂停。
- Ouro-2.6B-Thinking v2 LCSH 完成 7/30 组，1 组持有任务锁，12 组等待原卡，10 组等待原组结算，0 组失败。已单列 3/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 02:40:07 北京时间，重测已测完 35/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 27/60，Ouro-2.6B v2 LCSH 有 6/15。按整批和尾批分开计，4 个在跑，38 个待派，49 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `189cc9071dd35417e6d844378fb53cacd7ba07ea50cf1b7fbaf56d0da619a9d1`。

### Stage 2 主表快照，12 月 17 日 02:40:49 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 663/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 5066 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `d847cb2e1ef7f1ff5a83d96729e8dac94ff4decd984ac72cc8e90d9ce65769ec`。
- Ouro-2.6B v2 LCSH 已配齐 13/30 组。Greedy 为 7/15（`f4df24412`），Sampling 为 6/15（`38ef3afe0`）。仅合计覆盖数，吞吐和倍率分版本报告。下方旧版 30 组账本中的 Sampling 已暂停。
- Ouro-2.6B-Thinking v2 LCSH 完成 7/30 组，1 组持有任务锁，12 组等待原卡，10 组等待原组结算，0 组失败。已单列 3/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 02:41:28 北京时间，重测已测完 36/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 28/60，Ouro-2.6B v2 LCSH 有 6/15。按整批和尾批分开计，4 个在跑，37 个待派，50 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `6b4514f21945ed598a680e7d0026c366eebc39390d9649a00a27ac0cdf77c6a4`。

### 12 月 17 日 02:43 北京时间，54/10 后续现场核验
- `d86f47a6d` 已发布 36/75 个测完方法点。34 点同卡配对齐全，其中 LCS 28/60，2.6B v2 LCSH 6/15。旧版 v2 另有 7 组 Greedy。新汇总 SHA256 `6b4514f21945ed598a680e7d0026c366eebc39390d9649a00a27ac0cdf77c6a4`，旧版 v2 汇总 SHA256 `9e6f447065c707c36903ad7f02e829b5ca855b59a7c0d2c4c08b4595b5959af0`。NFS 与 Git 的两份结果汇总、原主表矩阵、主表汇总和已完成方法 CSV 哈希逐项一致。Git 发布进程在 X5 到 A12 的已有主连接上运行。
- A10 GPU-82009e07-07c1-3a6c-5613-df2e45f63980 的 Raven MATH-500 B=8 Sampling 同卡结算。496 题整批 797.064 tok/s、3.266×，独立 4 题尾批 496.059 tok/s、4.604×。尾批输出长度 128、128、128、1，末行触发 stop。02:41:22 服务关闭时请求已清零，随后 tempfile 清理报告目录非空。确认 worker 退出 0，原服务与调度子进程均已退出，compute-apps 和 pmon 为空，显存 0 MiB。执行只读 check_launch、requests、measure、archived 和 compare，整批及尾批逐项复算均等于已写 result.json，退出 0。未重跑。
- A13 GPU-16632623-0b5c-85fd-e6c4-8b7be50f1906 的 v2 BBH Greedy 02:40:41 从第 110 条接续。02:41:23 保护进程再次让卡，随后重新派发。至 02:42:53，原始文件从 0-0-0.json 至 151-0-0.json 连续。查该目录 *.launch.yield.json 与请求文件 mtime，第 7、39、77、109、152 条在各自告警前约 999、858、527、317、42 毫秒落盘。时间差不能证明实际重叠或排除重叠，保留原记录，不重新跑 Greedy。
- 02:43 三机再次核查全部 GPU 的显存、利用率、compute-apps 与 pmon。A10 2、5 号卡没有仍需执行的原卡任务。A10 3 号卡和 A12 全部 GPU 有外部作业，其余空闲卡未检测到可派发且未持有租约的绑定。旧版 6 个主表与 15 个 v2 Sampling 暂停标记保留。

### Stage 2 主表快照，12 月 17 日 03:00:38 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 663/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 5066 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `d847cb2e1ef7f1ff5a83d96729e8dac94ff4decd984ac72cc8e90d9ce65769ec`。
- Ouro-2.6B v2 LCSH 已配齐 13/30 组。Greedy 为 7/15（`f4df24412`），Sampling 为 6/15（`38ef3afe0`）。仅合计覆盖数，吞吐和倍率分版本报告。下方旧版 30 组账本中的 Sampling 已暂停。
- Ouro-2.6B-Thinking v2 LCSH 完成 7/30 组，1 组持有任务锁，12 组等待原卡，10 组等待原组结算，0 组失败。已单列 3/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 03:01:37 北京时间，重测已测完 36/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 28/60，Ouro-2.6B v2 LCSH 有 6/15。按整批和尾批分开计，4 个在跑，37 个待派，50 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `6b4514f21945ed598a680e7d0026c366eebc39390d9649a00a27ac0cdf77c6a4`。

### Stage 2 主表快照，12 月 17 日 03:21:28 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 663/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 5066 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `d847cb2e1ef7f1ff5a83d96729e8dac94ff4decd984ac72cc8e90d9ce65769ec`。
- Ouro-2.6B v2 LCSH 已配齐 13/30 组。Greedy 为 7/15（`f4df24412`），Sampling 为 6/15（`38ef3afe0`）。仅合计覆盖数，吞吐和倍率分版本报告。下方旧版 30 组账本中的 Sampling 已暂停。
- Ouro-2.6B-Thinking v2 LCSH 完成 7/30 组，1 组持有任务锁，12 组等待原卡，10 组等待原组结算，0 组失败。已单列 3/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 03:21:26 北京时间，重测已测完 36/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 28/60，Ouro-2.6B v2 LCSH 有 6/15。按整批和尾批分开计，4 个在跑，37 个待派，50 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `6b4514f21945ed598a680e7d0026c366eebc39390d9649a00a27ac0cdf77c6a4`。

### Stage 2 主表快照，12 月 17 日 03:22:31 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 663/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 5066 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `d847cb2e1ef7f1ff5a83d96729e8dac94ff4decd984ac72cc8e90d9ce65769ec`。
- Ouro-2.6B v2 LCSH 已配齐 13/30 组。Greedy 为 7/15（`f4df24412`），Sampling 为 6/15（`38ef3afe0`）。仅合计覆盖数，吞吐和倍率分版本报告。下方旧版 30 组账本中的 Sampling 已暂停。
- Ouro-2.6B-Thinking v2 LCSH 完成 7/30 组，1 组持有任务锁，12 组等待原卡，10 组等待原组结算，0 组失败。已单列 3/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 03:22:26 北京时间，重测已测完 37/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 29/60，Ouro-2.6B v2 LCSH 有 6/15。按整批和尾批分开计，3 个在跑，37 个待派，51 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `224e636d707e1e5e2a557f4f454d941739e19fc38b3178b3fda03ddb5dcf7681`。

### Stage 2 主表快照，12 月 17 日 03:23:33 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 663/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 5066 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `d847cb2e1ef7f1ff5a83d96729e8dac94ff4decd984ac72cc8e90d9ce65769ec`。
- Ouro-2.6B v2 LCSH 已配齐 13/30 组。Greedy 为 7/15（`f4df24412`），Sampling 为 6/15（`38ef3afe0`）。仅合计覆盖数，吞吐和倍率分版本报告。下方旧版 30 组账本中的 Sampling 已暂停。
- Ouro-2.6B-Thinking v2 LCSH 完成 7/30 组，1 组持有任务锁，12 组等待原卡，10 组等待原组结算，0 组失败。已单列 3/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 03:24:07 北京时间，重测已测完 38/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 30/60，Ouro-2.6B v2 LCSH 有 6/15。按整批和尾批分开计，4 个在跑，35 个待派，52 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `d4dae2007f52a085f35b0c1bb4a80292fba6923216d6ef3d8c1b5a9646b91549`。

### Stage 2 主表快照，12 月 17 日 03:25:39 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 663/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 5071 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `d847cb2e1ef7f1ff5a83d96729e8dac94ff4decd984ac72cc8e90d9ce65769ec`。
- Ouro-2.6B v2 LCSH 已配齐 13/30 组。Greedy 为 7/15（`f4df24412`），Sampling 为 6/15（`38ef3afe0`）。仅合计覆盖数，吞吐和倍率分版本报告。下方旧版 30 组账本中的 Sampling 已暂停。
- Ouro-2.6B-Thinking v2 LCSH 完成 7/30 组，1 组持有任务锁，12 组等待原卡，10 组等待原组结算，0 组失败。已单列 3/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 03:26:09 北京时间，重测已测完 39/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 31/60，Ouro-2.6B v2 LCSH 有 6/15。按整批和尾批分开计，3 个在跑，35 个待派，53 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `30ace6fc3688aef24eb4193810bc68c4ae5199aeb87e386c7dba31a8d73ca1cf`。

### Stage 2 主表快照，12 月 17 日 03:26:42 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 663/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 5073 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `d847cb2e1ef7f1ff5a83d96729e8dac94ff4decd984ac72cc8e90d9ce65769ec`。
- Ouro-2.6B v2 LCSH 已配齐 14/30 组。Greedy 为 7/15（`f4df24412`），Sampling 为 7/15（`38ef3afe0`）。仅合计覆盖数，吞吐和倍率分版本报告。下方旧版 30 组账本中的 Sampling 已暂停。
- Ouro-2.6B-Thinking v2 LCSH 完成 7/30 组，1 组持有任务锁，12 组等待原卡，10 组等待原组结算，0 组失败。已单列 3/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 03:26:29 北京时间，重测已测完 40/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 31/60，Ouro-2.6B v2 LCSH 有 7/15。按整批和尾批分开计，3 个在跑，34 个待派，54 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `efa7ccbae593bc241e4d8427dbdefa56bbd5f6286adc02f8601c239b4f34d59e`。

### 12 月 17 日 03:29 北京时间，54/10 后续巡检与让卡核验

- 03:26:42 的快照已推送至 `loopspec-test` 的 `32aee9697`。Sampling 从 36 增至 40/75，38 点已配齐同卡 AR 和所需尾批。另 2 点为 Raven B=16，仍缺原卡尾批 AR。Ouro-2.6B v2 LCSH 覆盖从 13 增至 14/30，含旧版 Greedy 7 组与新版 Sampling 7 组。原主表仍为 108/120 组、663/720 点。03:28 核对 NFS 与 Git 的主表矩阵、整组汇总、方法汇总、v2 旧版汇总、新 Sampling 汇总，五份 CSV 的 SHA256 均逐一一致。未改源码、调度或既有结果。
- A10 7 号卡 `GPU-e6c98e24-0316-204b-2aa5-a657d5b7a113` 完成 Huginn GSM8K B=1 的 1,319 条，整批 38.789 tok/s、2.906×。随后自动补完 Huginn MATH-500 B=16 与 Raven HumanEval B=8 两个独立 4 题尾批，分别为 146.736 tok/s、2.798× 和 564.244 tok/s、3.960×。两组的非尾批分别为 496 题 279.022 tok/s、1.573× 和 160 题 846.528 tok/s、3.181×。以上均为新版 LCS Sampling，各段用各自同卡 AR。
- A13 4 号卡 `GPU-ed8ecaa8-e2c4-e1a2-f2ab-31ea2406b5f5` 的 Ouro-2.6B v2 LCSH BBH Sampling 已完成 6,511 条，`whole_decode_tok_s` 为 169.058，同卡 3.656×，`accept_length` 为 4.256。该点没有旧版 LCSH 实测值。已在同卡接续纯 LCS，03:28:31 有 59 条连续有效记录。
- 上述两个尾批和 v2 BBH Sampling 均在请求清零后报告临时目录清理 `Errno 39`。核对服务已退出，逐段只读调用 `sampling_queue.requests`、`paper_progress.measure`、`archived`、`compare`，输入哈希、UUID、运行时、权重标识和配对倍率通过，复算结果与各自 `result.json` 完全一致，A10 和 A13 核验均退出 0。
- A13 7 号卡 `GPU-9fea3133-209f-8ce6-4d9b-b5a323f6318f` 的 Raven BBH LCS Sampling 在 03:25:47.696 触发让卡。服务在同秒收到停止信号，03:25:49 退出，保留 5,145 条。03:26:03 在原卡重新派发，03:27:33 第 5,146 条落盘，03:29 已有 5,255 条且序号连续。告警前约 855 毫秒落盘的第 5,145 条有潜在计时重叠，保留原记录。保护目录 `yield-1797443626065947869.rejected/` 中只有让卡事件，未发现失败标记。
- A13 6 号卡旧版 v2 BBH Greedy 03:28:47 已连续写入 2,115 条，累计 87 次让卡标记。复核发现 02:43 的记录漏列了第 151 条，距同一告警约 970 毫秒。其后第 180、212、237 条也在告警前不足 1 秒落盘，分别相差约 879、504、751 毫秒。未重跑 Greedy。
- 03:28:30 三机再次核对显存、利用率、compute-apps、pmon 及 NFS 租约。A10 4 号卡 Huginn BBH 写入 1,937 条。A10 3 号卡仍被外部占用，Ouro-1.4B LCS 有 12 个整批和 4 个尾批等待该卡。A12 8 张卡全被外部占用，其中 0、2、5、7 号卡分别绑定 2、8、2、4 个待派 Sampling 整批或尾批。三机监控、让卡保护与 A12 汇总进程均在，未发现其他空卡可接的原绑定任务。未执行 Ouro-1.4B LCSH 重测或跨卡替代。

### Stage 2 主表快照，12 月 17 日 03:30:52 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 663/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 5074 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `d847cb2e1ef7f1ff5a83d96729e8dac94ff4decd984ac72cc8e90d9ce65769ec`。
- Ouro-2.6B v2 LCSH 已配齐 14/30 组。Greedy 为 7/15（`f4df24412`），Sampling 为 7/15（`38ef3afe0`）。仅合计覆盖数，吞吐和倍率分版本报告。下方旧版 30 组账本中的 Sampling 已暂停。
- Ouro-2.6B-Thinking v2 LCSH 完成 7/30 组，1 组持有任务锁，12 组等待原卡，10 组等待原组结算，0 组失败。已单列 3/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 03:31:10 北京时间，重测已测完 40/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 31/60，Ouro-2.6B v2 LCSH 有 7/15。按整批和尾批分开计，3 个在跑，34 个待派，54 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `efa7ccbae593bc241e4d8427dbdefa56bbd5f6286adc02f8601c239b4f34d59e`。

### Stage 2 主表快照，12 月 17 日 03:46:30 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 663/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 5074 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `d847cb2e1ef7f1ff5a83d96729e8dac94ff4decd984ac72cc8e90d9ce65769ec`。
- Ouro-2.6B v2 LCSH 已配齐 14/30 组。Greedy 为 7/15（`f4df24412`），Sampling 为 7/15（`38ef3afe0`）。仅合计覆盖数，吞吐和倍率分版本报告。下方旧版 30 组账本中的 Sampling 已暂停。
- Ouro-2.6B-Thinking v2 LCSH 完成 7/30 组，1 组持有任务锁，12 组等待原卡，10 组等待原组结算，0 组失败。已单列 3/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 03:46:37 北京时间，重测已测完 40/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 31/60，Ouro-2.6B v2 LCSH 有 7/15。按整批和尾批分开计，3 个在跑，34 个待派，54 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `efa7ccbae593bc241e4d8427dbdefa56bbd5f6286adc02f8601c239b4f34d59e`。

### Stage 2 主表快照，12 月 17 日 03:51:42 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 663/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 5074 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `d847cb2e1ef7f1ff5a83d96729e8dac94ff4decd984ac72cc8e90d9ce65769ec`。
- Ouro-2.6B v2 LCSH 已配齐 14/30 组。Greedy 为 7/15（`f4df24412`），Sampling 为 7/15（`38ef3afe0`）。仅合计覆盖数，吞吐和倍率分版本报告。下方旧版 30 组账本中的 Sampling 已暂停。
- Ouro-2.6B-Thinking v2 LCSH 完成 7/30 组，1 组持有任务锁，12 组等待原卡，10 组等待原组结算，0 组失败。已单列 3/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 03:52:19 北京时间，重测已测完 41/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 32/60，Ouro-2.6B v2 LCSH 有 7/15。按整批和尾批分开计，2 个在跑，34 个待派，55 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `0f06913ca1b4e10f24b3f1e3d63704097b86e4b315ed47feab952a59baa9951c`。

### 12 月 17 日 03:54 北京时间，54/10 后续巡检与 Raven BBH 结算

- `91498192e` 已将 Sampling 重测更新至 41/75。39 点配齐原卡 AR 和必要尾批，其中 LCS 32/60，Ouro-2.6B v2 LCSH 7/15。Raven 的 LCS Sampling 已测 15/15，配齐 13/15，MATH-500 与 HumanEval 的 B=16 尾批仍缺原卡 AR，保留实测值且不报尾批倍率。Ouro-2.6B v2 仍为 14/30，原主表仍为 108/120 组、663/720 点。
- 03:51:34，A13 7 号卡 `GPU-9fea3133-209f-8ce6-4d9b-b5a323f6318f` 写完 Raven BBH B=1 LCS Sampling。6,511 条的输入 SHA256 为 `4c3c26621f1ed2fe77843c89876dec072f4a3f64df313e446e9f8ca81c0a803e`，与原卡 AR 一致。新 LCS 整批和活跃行均为 142.572 tok/s，同卡 AR 36.649 tok/s，倍率 3.890×。旧 LCS 为 134.002 tok/s，吞吐提升 6.40%，接受长度从 6.197 变为 6.143。805,832 个解码 token，131,179 个活跃行周期，接受 675,539 / 732,626 个草稿 token。完整计时见 [Sampling 汇总](sampling-summary-38ef3afe0.csv)。
- 03:51:35，服务报告剩余请求为 0，退出时清理临时目录遇到 `Errno 39`。03:51:44 已生成 `result.json`，worker 退出 0。03:52:19，A12 汇总器确认结算。A13 只读核对两次启动命令除端口外一致、原始序号连续，调用 `check_launch`、`requests`、`measure`、`compare` 逐条核验并复算，与结果 JSON 逐字段一致，退出 0。核对 `quarantine/round53/verified.json` 中的清单哈希，当前全部请求均晚于隔离时间，和已隔离的 810 条旧请求没有共用文件。未恢复旧争用数据。
- 第 5,145 条的 127 个解码 token 耗时 0.860941 秒。仅从总量中扣除该条做敏感性分析，吞吐从 142.572163 变为 142.571410 tok/s。该检查不替代正式结果，不对删减后的请求集计算同卡倍率。
- NFS 与 Git 的新版 Sampling 汇总 SHA256 都是 `0f06913ca1b4e10f24b3f1e3d63704097b86e4b315ed47feab952a59baa9951c`，旧版主表矩阵、整组汇总、方法汇总和 v2 Greedy 汇总也逐一一致。03:53 巡检 A10 3 号卡和 A12 全卡仍有外部作业。34 个待派整批或尾批中，16 个等 A10 3 号卡，16 个等 A12 0、2、5、7 号卡，余下两个 Huginn 尾批等 A10 4 号卡。A10 和 A13 的 7 号卡均无其他可接的原绑定任务。未改动代码或调度。

### Stage 2 主表快照，12 月 17 日 04:01:07 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 663/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 5074 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `d847cb2e1ef7f1ff5a83d96729e8dac94ff4decd984ac72cc8e90d9ce65769ec`。
- Ouro-2.6B v2 LCSH 已配齐 14/30 组。Greedy 为 7/15（`f4df24412`），Sampling 为 7/15（`38ef3afe0`）。仅合计覆盖数，吞吐和倍率分版本报告。下方旧版 30 组账本中的 Sampling 已暂停。
- Ouro-2.6B-Thinking v2 LCSH 完成 7/30 组，1 组持有任务锁，12 组等待原卡，10 组等待原组结算，0 组失败。已单列 3/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 04:01:22 北京时间，重测已测完 41/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 32/60，Ouro-2.6B v2 LCSH 有 7/15。按整批和尾批分开计，2 个在跑，34 个待派，55 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `0f06913ca1b4e10f24b3f1e3d63704097b86e4b315ed47feab952a59baa9951c`。

### Stage 2 主表快照，12 月 17 日 04:12:36 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 663/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 5074 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `d847cb2e1ef7f1ff5a83d96729e8dac94ff4decd984ac72cc8e90d9ce65769ec`。
- Ouro-2.6B v2 LCSH 已配齐 14/30 组。Greedy 为 7/15（`f4df24412`），Sampling 为 7/15（`38ef3afe0`）。仅合计覆盖数，吞吐和倍率分版本报告。下方旧版 30 组账本中的 Sampling 已暂停。
- Ouro-2.6B-Thinking v2 LCSH 完成 7/30 组，1 组持有任务锁，12 组等待原卡，10 组等待原组结算，0 组失败。已单列 3/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 04:12:26 北京时间，重测已测完 41/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 32/60，Ouro-2.6B v2 LCSH 有 7/15。按整批和尾批分开计，2 个在跑，34 个待派，55 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `0f06913ca1b4e10f24b3f1e3d63704097b86e4b315ed47feab952a59baa9951c`。

### Stage 2 主表快照，12 月 17 日 04:32:23 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 663/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 5074 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `d847cb2e1ef7f1ff5a83d96729e8dac94ff4decd984ac72cc8e90d9ce65769ec`。
- Ouro-2.6B v2 LCSH 已配齐 14/30 组。Greedy 为 7/15（`f4df24412`），Sampling 为 7/15（`38ef3afe0`）。仅合计覆盖数，吞吐和倍率分版本报告。下方旧版 30 组账本中的 Sampling 已暂停。
- Ouro-2.6B-Thinking v2 LCSH 完成 7/30 组，1 组持有任务锁，12 组等待原卡，10 组等待原组结算，0 组失败。已单列 3/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 04:32:33 北京时间，重测已测完 41/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 32/60，Ouro-2.6B v2 LCSH 有 7/15。按整批和尾批分开计，2 个在跑，34 个待派，55 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `0f06913ca1b4e10f24b3f1e3d63704097b86e4b315ed47feab952a59baa9951c`。

### Stage 2 主表快照，12 月 17 日 04:35:31 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 663/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 5074 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `d847cb2e1ef7f1ff5a83d96729e8dac94ff4decd984ac72cc8e90d9ce65769ec`。
- Ouro-2.6B v2 LCSH 已配齐 15/30 组。Greedy 为 8/15（`f4df24412`），Sampling 为 7/15（`38ef3afe0`）。仅合计覆盖数，吞吐和倍率分版本报告。下方旧版 30 组账本中的 Sampling 已暂停。
- Ouro-2.6B-Thinking v2 LCSH 完成 8/30 组，0 组持有任务锁，12 组等待原卡，10 组等待原组结算，0 组失败。已单列 3/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 04:35:34 北京时间，重测已测完 41/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 32/60，Ouro-2.6B v2 LCSH 有 7/15。按整批和尾批分开计，2 个在跑，34 个待派，55 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `0f06913ca1b4e10f24b3f1e3d63704097b86e4b315ed47feab952a59baa9951c`。

### 12 月 17 日 04:36 北京时间，54/10 后续巡检与 Ouro-2.6B v2 BBH Greedy 结算

- A13 6 号卡 `GPU-16632623-0b5c-85fd-e6c4-8b7be50f1906` 于 04:35:19 写完第 6,511 条。B=1、Greedy、`http-stream`，运行时 `f4df24412`。同卡 AR 46.609 tok/s，LCSH v1 为 151.521 tok/s，v2 为 166.605 tok/s，分别为 AR 的 3.251× 和 3.575×。v2 较 v1 提速 9.96%，接受长度从 3.693 增至 4.063，接受率从 39.75% 增至 45.23%。完整计时和两版权重 SHA256 见[逐组对照](ouro26-dflash2-a93330778835-summary-f4df24412.csv)。
- 在 A13 仅用 CPU 只读复核。运行时提交和输入哈希取自 `job.json`，逐条核对方法、UUID、草稿 SHA、计时和停止条件。原卡 AR、v1 与 v2 的输入 SHA256 均为 `0da09095909a9eae3a199f147ff658e4010703d1d6867fa76570c50803db4d5d`。原组结果 SHA256 为 `50a982898154ccfcd973b1d6bf152e43b5fe1288ecee3387bd89768adc5ebab3`。调用 `original`、`check_command`、`check_service`、`validate`、`measure`、`compare`，复算结果与版本目录内的 `result.json` 逐字段一致，退出 0。04:35:20 服务已清空请求，随后临时目录清理报告 `Errno 39`。服务和调度子进程均已退出，worker 退出 0，复查该卡 11 MiB、0%、无 compute app、pmon 无占用。
- 让卡事件仍为 87 次，本轮没有新增。离告警不足 1 秒的第 7、39、77、109、151、152、180、212、237 条共计 1,143 个解码 token 和 7.474696 秒。仅作敏感性分析，扣除这些请求后吞吐为 166.625772 tok/s，正式结果保留所有请求。未重跑 Greedy。
- A10 4 号卡 Huginn BBH Sampling 在第 3,323 至 3,422 条写入较快。抽查这 100 条原卡同输入，AR、旧 LCS、新 LCS 分别有 98、99、95 条命中停止 token，输出长度中位数均为 2。停止 token 和序号检查退出 0。仅核查已有请求。
- 04:35:34 A12 发布 v2 结算，`035a3d216` 已同步。v2 覆盖 15/30，含 A13 的 Greedy 8/8 和 Sampling 7/8。A13 剩余 MT-Bench Sampling 等原卡 AR。A12 的 7 组 Greedy 中 3 组等原卡，4 组等原组结算，另有 7 组 Sampling 待原卡。A10 3 号卡仍有外部进程，1.4B 仅排 LCS。新 Sampling 已测 41/75，配齐 39 点。原主表保持 108/120 组、663/720 点。NFS 与 Git 的 v2 汇总 SHA256 均为 `feddffc08ce0152ba5814def874cd9c3e41d6400b9cefae18c825bafe375d611`，v2 状态、主表矩阵、整组汇总、方法汇总、新版 Sampling 汇总也逐项一致。

### Stage 2 主表快照，12 月 17 日 04:55:18 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 663/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 5074 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `d847cb2e1ef7f1ff5a83d96729e8dac94ff4decd984ac72cc8e90d9ce65769ec`。
- Ouro-2.6B v2 LCSH 已配齐 15/30 组。Greedy 为 8/15（`f4df24412`），Sampling 为 7/15（`38ef3afe0`）。仅合计覆盖数，吞吐和倍率分版本报告。下方旧版 30 组账本中的 Sampling 已暂停。
- Ouro-2.6B-Thinking v2 LCSH 完成 8/30 组，0 组持有任务锁，12 组等待原卡，10 组等待原组结算，0 组失败。已单列 3/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 04:55:42 北京时间，重测已测完 41/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 32/60，Ouro-2.6B v2 LCSH 有 7/15。按整批和尾批分开计，2 个在跑，34 个待派，55 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `0f06913ca1b4e10f24b3f1e3d63704097b86e4b315ed47feab952a59baa9951c`。

### Stage 2 主表快照，12 月 17 日 05:15:07 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 663/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 5074 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `d847cb2e1ef7f1ff5a83d96729e8dac94ff4decd984ac72cc8e90d9ce65769ec`。
- Ouro-2.6B v2 LCSH 已配齐 15/30 组。Greedy 为 8/15（`f4df24412`），Sampling 为 7/15（`38ef3afe0`）。仅合计覆盖数，吞吐和倍率分版本报告。下方旧版 30 组账本中的 Sampling 已暂停。
- Ouro-2.6B-Thinking v2 LCSH 完成 8/30 组，0 组持有任务锁，12 组等待原卡，10 组等待原组结算，0 组失败。已单列 3/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 05:15:51 北京时间，重测已测完 41/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 32/60，Ouro-2.6B v2 LCSH 有 7/15。按整批和尾批分开计，2 个在跑，34 个待派，55 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `0f06913ca1b4e10f24b3f1e3d63704097b86e4b315ed47feab952a59baa9951c`。

### Stage 2 主表快照，12 月 17 日 05:35:57 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 663/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 5074 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `d847cb2e1ef7f1ff5a83d96729e8dac94ff4decd984ac72cc8e90d9ce65769ec`。
- Ouro-2.6B v2 LCSH 已配齐 15/30 组。Greedy 为 8/15（`f4df24412`），Sampling 为 7/15（`38ef3afe0`）。仅合计覆盖数，吞吐和倍率分版本报告。下方旧版 30 组账本中的 Sampling 已暂停。
- Ouro-2.6B-Thinking v2 LCSH 完成 8/30 组，0 组持有任务锁，12 组等待原卡，10 组等待原组结算，0 组失败。已单列 3/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 05:36:00 北京时间，重测已测完 41/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 32/60，Ouro-2.6B v2 LCSH 有 7/15。按整批和尾批分开计，2 个在跑，34 个待派，55 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `0f06913ca1b4e10f24b3f1e3d63704097b86e4b315ed47feab952a59baa9951c`。

### Stage 2 主表快照，12 月 17 日 05:38:03 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 663/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 5078 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `d847cb2e1ef7f1ff5a83d96729e8dac94ff4decd984ac72cc8e90d9ce65769ec`。
- Ouro-2.6B v2 LCSH 已配齐 15/30 组。Greedy 为 8/15（`f4df24412`），Sampling 为 7/15（`38ef3afe0`）。仅合计覆盖数，吞吐和倍率分版本报告。下方旧版 30 组账本中的 Sampling 已暂停。
- Ouro-2.6B-Thinking v2 LCSH 完成 8/30 组，0 组持有任务锁，12 组等待原卡，10 组等待原组结算，0 组失败。已单列 3/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 05:38:42 北京时间，重测已测完 42/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 33/60，Ouro-2.6B v2 LCSH 有 7/15。按整批和尾批分开计，1 个在跑，34 个待派，56 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `be665545e38049289d71794c4361ba357d55971ffa7bef5a8944617a23c0b334`。

### 12 月 17 日 05:39 北京时间，54/10 后续巡检与 Ouro-2.6B BBH Sampling 结算

- A13 4 号卡 `GPU-ed8ecaa8-e2c4-e1a2-f2ab-31ea2406b5f5` 的 LCS 已完成 6,511 条 BBH B=1 Sampling 请求。输入 SHA256 为 `0da09095909a9eae3a199f147ff658e4010703d1d6867fa76570c50803db4d5d`，与原卡 AR、已发布的 v2 LCSH 一致。LCS 未发生让卡，单次服务完成，`http-stream` 整批和活跃行吞吐均为 119.961 tok/s，原卡 AR 为 46.242 tok/s，倍率 2.594×。新 LCS 和 v2 LCSH 的提交均为 `38ef3afe0`。旧运行时未结算这两个方法，未补跑或补填旧值。
- LCS 预填充、解码、端到端分别为 835.433、6,893.057、7,762.150 秒。解码 826,897 个 token，活跃行周期与验证周期均为 296,888，接受长度 2.785，草稿接受 530,009 / 655,947。A13 仅用 CPU 执行 `check_launch`、`requests`、`measure`、`compare`，核对所有请求序号、输入、停止条件、版本和同卡分母。复算结果与 `result.json` 逐字段一致，退出 0。05:38:00 服务报告剩余请求为 0，随后退出清理临时目录出现 `Errno 39`，服务已退出，worker 退出 0，复查 GPU 无占用。
- 05:38:42 A12 汇总器更新至 42/75 点，40 点配齐原卡 AR 与必要尾批。NFS 与 Git 提交 `391886a55` 的新版 Sampling 汇总 SHA256 均为 `be665545e38049289d71794c4361ba357d55971ffa7bef5a8944617a23c0b334`。v2 LCSH 仍为 15/30，原主表为 108/120 组。A13 4 号卡剩余两项 MT-Bench 等待原卡 AR，未借用其他分母。A10 3 号卡以及 A12 全部卡仍有外部作业，未派发 1.4B LCSH。

### Stage 2 主表快照，12 月 17 日 05:52:40 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 663/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 5162 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `d847cb2e1ef7f1ff5a83d96729e8dac94ff4decd984ac72cc8e90d9ce65769ec`。
- Ouro-2.6B v2 LCSH 已配齐 15/30 组。Greedy 为 8/15（`f4df24412`），Sampling 为 7/15（`38ef3afe0`）。仅合计覆盖数，吞吐和倍率分版本报告。下方旧版 30 组账本中的 Sampling 已暂停。
- Ouro-2.6B-Thinking v2 LCSH 完成 8/30 组，0 组持有任务锁，12 组等待原卡，10 组等待原组结算，0 组失败。已单列 3/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 05:52:47 北京时间，重测已测完 43/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 34/60，Ouro-2.6B v2 LCSH 有 7/15。按整批和尾批分开计，0 个在跑，34 个待派，57 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `012f495915b2241aa5ccd41e138aebc3dfad864257c72d19da16d70adb3ce2ef`。

### Stage 2 主表快照，12 月 17 日 05:54:45 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 663/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 5174 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `d847cb2e1ef7f1ff5a83d96729e8dac94ff4decd984ac72cc8e90d9ce65769ec`。
- Ouro-2.6B v2 LCSH 已配齐 15/30 组。Greedy 为 8/15（`f4df24412`），Sampling 为 7/15（`38ef3afe0`）。仅合计覆盖数，吞吐和倍率分版本报告。下方旧版 30 组账本中的 Sampling 已暂停。
- Ouro-2.6B-Thinking v2 LCSH 完成 8/30 组，0 组持有任务锁，12 组等待原卡，10 组等待原组结算，0 组失败。已单列 3/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 05:54:48 北京时间，重测已测完 44/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 35/60，Ouro-2.6B v2 LCSH 有 7/15。按整批和尾批分开计，0 个在跑，33 个待派，58 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `5ef3ea32d126443a276a7ade4f7d97a411cea34a5222c0856fbb6efb4167a065`。

### Stage 2 主表快照，12 月 17 日 05:55:48 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 663/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 5186 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `d847cb2e1ef7f1ff5a83d96729e8dac94ff4decd984ac72cc8e90d9ce65769ec`。
- Ouro-2.6B v2 LCSH 已配齐 15/30 组。Greedy 为 8/15（`f4df24412`），Sampling 为 7/15（`38ef3afe0`）。仅合计覆盖数，吞吐和倍率分版本报告。下方旧版 30 组账本中的 Sampling 已暂停。
- Ouro-2.6B-Thinking v2 LCSH 完成 8/30 组，0 组持有任务锁，12 组等待原卡，10 组等待原组结算，0 组失败。已单列 3/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 05:56:48 北京时间，重测已测完 45/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 36/60，Ouro-2.6B v2 LCSH 有 7/15。按整批和尾批分开计，0 个在跑，32 个待派，59 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `d961e918700f25e01f8b587c60123dfe970f2b00d5cb3cdcf23efe9f40794d85`。

### 12 月 17 日 05:58 北京时间，54/10 后续巡检与 Huginn LCS Sampling 全部结算

- A10 4 号卡 `GPU-575dd5f1-b403-133c-30e6-0b044cde33d7` 完成 Huginn BBH B=1 的 6,511 条请求，整批与活跃行均为 34.169 tok/s，同卡 AR 13.293 tok/s，倍率 2.570×。旧 LCS 33.401 tok/s，本次提高 2.30%，接受长度从 3.333 变为 3.328。05:52:47 的快照 `ed593f351` 已同步。
- 05:52:31 控制器在原卡派发 HumanEval B=8 独立尾批，05:54:38 接续 MATH-500 B=8 独立尾批。两批各 4 题，分别于 05:54:48 和 05:56:48 计入 `3121618a3` 与 `24a99dc2a`。未重复执行整批。下表的每个倍率均用对应分段的同卡 AR。

|Huginn B=8|分段|题数|整批 tok/s|活跃行 tok/s|同卡倍率|接受长度|
|---|---|---:|---:|---:|---:|---:|
|HumanEval|整批|160|175.794|240.026|2.449×|4.339|
|HumanEval|尾批|4|139.224|187.078|4.678×|5.821|
|MATH-500|整批|496|191.255|236.339|2.040×|4.033|
|MATH-500|尾批|4|82.106|61.950|1.567×|3.869|

- 新结算的 BBH 和两个尾批均在服务清空请求后遇到临时目录清理 `Errno 39`，三个 worker 退出 0。只读核验上述五段的 `check_launch`、`requests`、`measure`、`compare`，服务均已退出，逐条核验与结果复算通过，退出 0。A10 4 号卡已释放。本轮两个 BBH 和两个尾批均无让卡标记。
- 用 `main-summary-f4df24412.csv` 与 `sampling-summary-38ef3afe0.csv` 逐段核对 Huginn 的 15 个整批和 4 个尾批。所有 AR、旧 LCS 与新 LCS 三方主机、UUID、输入哈希、样本数、提示 token 计数及 `http-stream` 计时一致，吞吐、接受率、接受长度和逐段倍率复算通过，退出 0。按 15 组整批同卡倍率等权计算，新版相对 AR 的几何平均倍率为 2.578×，相对旧 LCS 为 1.059×。14 组较旧 LCS 提高，AIME25 B=1 低 1.33%。未跨卡代用分母。
- 05:57 逐项比对 NFS 与 Git 的 7 份 CSV 哈希，主表矩阵、组汇总、方法汇总、v2 Greedy 状态及汇总、新版 Sampling 状态及汇总均一致。Sampling 已测 45/75 点，完整配对 43 点，0 个在跑，0 个失败。32 个可派分段中，A10 3 号卡等待 1.4B 的 12 个整批和 4 个尾批，A12 0、2、5、7 号卡分别等待 2、8、2、4 个分段。其余两项 MT-Bench 等原卡 AR，两项 Raven B=16 已测尾批缺原卡 AR。三机控制器继续轮询，1.4B LCSH 不在重测队列。

### Stage 2 主表快照，12 月 17 日 06:41:42 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 663/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 5455 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `d847cb2e1ef7f1ff5a83d96729e8dac94ff4decd984ac72cc8e90d9ce65769ec`。
- Ouro-2.6B v2 LCSH 已配齐 15/30 组。Greedy 为 8/15（`f4df24412`），Sampling 为 7/15（`38ef3afe0`）。仅合计覆盖数，吞吐和倍率分版本报告。下方旧版 30 组账本中的 Sampling 已暂停。
- Ouro-2.6B-Thinking v2 LCSH 完成 8/30 组，0 组持有任务锁，12 组等待原卡，10 组等待原组结算，0 组失败。已单列 3/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 06:41:39 北京时间，重测已测完 45/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 36/60，Ouro-2.6B v2 LCSH 有 7/15。按整批和尾批分开计，1 个在跑，31 个待派，59 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `d961e918700f25e01f8b587c60123dfe970f2b00d5cb3cdcf23efe9f40794d85`。

### Stage 2 主表快照，12 月 17 日 06:41:42 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 663/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 5461 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `d847cb2e1ef7f1ff5a83d96729e8dac94ff4decd984ac72cc8e90d9ce65769ec`。
- Ouro-2.6B v2 LCSH 已配齐 15/30 组。Greedy 为 8/15（`f4df24412`），Sampling 为 7/15（`38ef3afe0`）。仅合计覆盖数，吞吐和倍率分版本报告。下方旧版 30 组账本中的 Sampling 已暂停。
- Ouro-2.6B-Thinking v2 LCSH 完成 8/30 组，0 组持有任务锁，12 组等待原卡，10 组等待原组结算，0 组失败。已单列 3/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 06:42:40 北京时间，重测已测完 45/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 36/60，Ouro-2.6B v2 LCSH 有 7/15。按整批和尾批分开计，1 个在跑，30 个待派，60 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `f0bbdc360d8dc98957d924b870e412ce42c8d6ea9288282bb96abc74647302be`。

### Stage 2 主表快照，12 月 17 日 06:44:50 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 663/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 5475 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `d847cb2e1ef7f1ff5a83d96729e8dac94ff4decd984ac72cc8e90d9ce65769ec`。
- Ouro-2.6B v2 LCSH 已配齐 15/30 组。Greedy 为 8/15（`f4df24412`），Sampling 为 7/15（`38ef3afe0`）。仅合计覆盖数，吞吐和倍率分版本报告。下方旧版 30 组账本中的 Sampling 已暂停。
- Ouro-2.6B-Thinking v2 LCSH 完成 8/30 组，0 组持有任务锁，12 组等待原卡，10 组等待原组结算，0 组失败。已单列 3/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 06:45:01 北京时间，重测已测完 46/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 37/60，Ouro-2.6B v2 LCSH 有 7/15。按整批和尾批分开计，1 个在跑，29 个待派，61 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `471edd0db7276018f06b6de9d0f24e0a20c69a70b8bb1166b91032c0d0a0e20e`。

### Stage 2 主表快照，12 月 17 日 06:46:56 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 663/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 5487 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `d847cb2e1ef7f1ff5a83d96729e8dac94ff4decd984ac72cc8e90d9ce65769ec`。
- Ouro-2.6B v2 LCSH 已配齐 15/30 组。Greedy 为 8/15（`f4df24412`），Sampling 为 7/15（`38ef3afe0`）。仅合计覆盖数，吞吐和倍率分版本报告。下方旧版 30 组账本中的 Sampling 已暂停。
- Ouro-2.6B-Thinking v2 LCSH 完成 8/30 组，0 组持有任务锁，12 组等待原卡，10 组等待原组结算，0 组失败。已单列 3/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 06:47:01 北京时间，重测已测完 46/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 37/60，Ouro-2.6B v2 LCSH 有 7/15。按整批和尾批分开计，1 个在跑，28 个待派，62 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `4ed0c407f76f328fdd8d17dd81a56b4c73aa0373ef217fcb37bf6f57bcd6a545`。

### 12 月 17 日 06:47 北京时间，54/10 后续巡检与 A10 3 号原卡恢复

- 06:40:03 A10 3 号卡仍有 19,939 MiB 显存和外部计算进程。06:40:07 控制器自动派发，06:40:09 取得原卡 `GPU-70c9272b-3d2a-e46d-bf9b-411e3f17870c` 任务锁。06:40:11 的 `preflight.json` 显示 0 MiB、0%、compute-apps 为空、pmon 无占用。只启动 Ouro-1.4B-Thinking LCS Sampling，运行时为 `38ef3afe0`，无草稿权重。未重跑旧基线与 Greedy。
- MATH-500 B=16 的 31 个有效整批从 06:41:31 起写入新版本的 `lcs/main__Ouro-1.4B-Thinking__MATH-500__16__sampling/full/lcs/`。与 `quarantine/round53/` 下因争用撤回的 31 批逐文件核对，两套文件独立，旧记录未复用。输入 SHA256 为 `7a25264cef3247a98dc553dee552bb34f7320dbbcf510481dfcacb49a595f9a0`，与原卡 AR 一致。

|入库快照|数据集|B|批数 × B|整批 tok/s|活跃行 tok/s|同卡 AR tok/s|相对 AR|旧 LCS tok/s|接受长度|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|`923ba762b`|MATH-500|16|31 × 16|2059.808|2357.925|1156.784|1.781×|1466.284|2.797|
|`1dab91212`|HumanEval|4|41 × 4|710.725|786.470|333.317|2.132×|574.024|2.812|
|`a1d08bce6`|MATH-500|8|62 × 8|1277.385|1439.418|635.373|2.010×|1007.256|2.807|

- 对三段各执行一次只读核验，`sampling_queue.check_launch`、`requests`、`paper_progress.measure` 和 `compare` 均通过，退出码均为 0。134 个 HTTP 请求的输入、停止条件、版本、主机、UUID 和计时均符合原组，重新计算的结果与三个 `result.json` 完全相等。三次服务退出时均有临时目录清理警告 `Errno 39`，此前未完成请求均已归零，服务 PID 均已退出，控制器子任务全部返回 0。本次三段没有争用告警或重试。
- 06:47:01 快照的 7 份 CSV 与 NFS 逐份 SHA256 一致。两档 MATH-500 各有独立 4 条尾批待测，仅 HumanEval B=4 新增一个完整方法点。HumanEval B=2 已在同卡启动。A12 八卡均有外部计算进程，0、2、5、7 号分别等待 2、8、2、4 个 Sampling 分段。A13 4 号 MT-Bench 的两项仍缺原卡 AR。保持原卡绑定及让卡保护，本轮未改代码或配置。

### Stage 2 主表快照，12 月 17 日 06:49:01 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 663/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 5501 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `d847cb2e1ef7f1ff5a83d96729e8dac94ff4decd984ac72cc8e90d9ce65769ec`。
- Ouro-2.6B v2 LCSH 已配齐 15/30 组。Greedy 为 8/15（`f4df24412`），Sampling 为 7/15（`38ef3afe0`）。仅合计覆盖数，吞吐和倍率分版本报告。下方旧版 30 组账本中的 Sampling 已暂停。
- Ouro-2.6B-Thinking v2 LCSH 完成 8/30 组，0 组持有任务锁，12 组等待原卡，10 组等待原组结算，0 组失败。已单列 3/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 06:49:22 北京时间，重测已测完 47/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 38/60，Ouro-2.6B v2 LCSH 有 7/15。按整批和尾批分开计，0 个在跑，28 个待派，63 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `e6c6f92a2df26288436c3c3392f014fb7846c1bacd868b0ea864fb3c73108338`。

### Stage 2 主表快照，12 月 17 日 06:52:09 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 663/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 5521 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `d847cb2e1ef7f1ff5a83d96729e8dac94ff4decd984ac72cc8e90d9ce65769ec`。
- Ouro-2.6B v2 LCSH 已配齐 15/30 组。Greedy 为 8/15（`f4df24412`），Sampling 为 7/15（`38ef3afe0`）。仅合计覆盖数，吞吐和倍率分版本报告。下方旧版 30 组账本中的 Sampling 已暂停。
- Ouro-2.6B-Thinking v2 LCSH 完成 8/30 组，0 组持有任务锁，12 组等待原卡，10 组等待原组结算，0 组失败。已单列 3/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 06:52:42 北京时间，重测已测完 48/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 39/60，Ouro-2.6B v2 LCSH 有 7/15。按整批和尾批分开计，1 个在跑，26 个待派，64 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `947788e178e212d8f53ce3eaca331c25f3e066361bf9b5b4c1791d8ecf645728`。

### Stage 2 主表快照，12 月 17 日 06:55:17 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 663/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 5541 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `d847cb2e1ef7f1ff5a83d96729e8dac94ff4decd984ac72cc8e90d9ce65769ec`。
- Ouro-2.6B v2 LCSH 已配齐 15/30 组。Greedy 为 8/15（`f4df24412`），Sampling 为 7/15（`38ef3afe0`）。仅合计覆盖数，吞吐和倍率分版本报告。下方旧版 30 组账本中的 Sampling 已暂停。
- Ouro-2.6B-Thinking v2 LCSH 完成 8/30 组，0 组持有任务锁，12 组等待原卡，10 组等待原组结算，0 组失败。已单列 3/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 06:56:03 北京时间，重测已测完 49/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 40/60，Ouro-2.6B v2 LCSH 有 7/15。按整批和尾批分开计，1 个在跑，25 个待派，65 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `8b18ac5d89d7d7df30fbbe3f45688f2862743169676f1b60abfd7d53480ff5b5`。

### Stage 2 主表快照，12 月 17 日 06:59:27 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 663/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 5561 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `d847cb2e1ef7f1ff5a83d96729e8dac94ff4decd984ac72cc8e90d9ce65769ec`。
- Ouro-2.6B v2 LCSH 已配齐 15/30 组。Greedy 为 8/15（`f4df24412`），Sampling 为 7/15（`38ef3afe0`）。仅合计覆盖数，吞吐和倍率分版本报告。下方旧版 30 组账本中的 Sampling 已暂停。
- Ouro-2.6B-Thinking v2 LCSH 完成 8/30 组，0 组持有任务锁，12 组等待原卡，10 组等待原组结算，0 组失败。已单列 3/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 06:59:24 北京时间，重测已测完 50/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 41/60，Ouro-2.6B v2 LCSH 有 7/15。按整批和尾批分开计，1 个在跑，24 个待派，66 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `5af4f94d93000714dd04004f31e9e12da438d87759cab0713d5b1adce93cd81a`。

### Stage 2 主表快照，12 月 17 日 07:02:35 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 663/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 5586 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `d847cb2e1ef7f1ff5a83d96729e8dac94ff4decd984ac72cc8e90d9ce65769ec`。
- Ouro-2.6B v2 LCSH 已配齐 15/30 组。Greedy 为 8/15（`f4df24412`），Sampling 为 7/15（`38ef3afe0`）。仅合计覆盖数，吞吐和倍率分版本报告。下方旧版 30 组账本中的 Sampling 已暂停。
- Ouro-2.6B-Thinking v2 LCSH 完成 8/30 组，0 组持有任务锁，12 组等待原卡，10 组等待原组结算，0 组失败。已单列 3/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 07:03:25 北京时间，重测已测完 51/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 42/60，Ouro-2.6B v2 LCSH 有 7/15。按整批和尾批分开计，1 个在跑，23 个待派，67 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `d2b0044b209216b5a1c59b986596ad9e4e44c3d38d623f5e11e13119fb9ce1ce`。

### 12 月 17 日 07:03 北京时间，54/10 后续巡检与 A10 3 号卡连续派发核验

- 06:47 后同卡接续了以下五段 Ouro-1.4B-Thinking 纯 LCS Sampling。各段只启动一次，均满足显存、利用率、compute-apps、pmon 四项判空条件。MT-Bench 用原组 80 份对话历史逐一校验 SHA256，按两轮 160 个请求核算。

|入库快照|数据集|B|请求数|整批 tok/s|活跃行 tok/s|同卡 AR tok/s|相对 AR|旧 LCS tok/s|接受长度|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|`5e43452d6`|HumanEval|2|82|388.308|409.816|172.263|2.254×|320.632|2.783|
|`d4282f987`|MATH-500|4|125|713.158|782.948|336.113|2.122×|558.779|2.789|
|`b8f80fbb0`|MT-Bench|1|160|172.063|172.063|86.902|1.980×|154.408|2.262|
|`8a5e9f2fe`|HumanEval|1|164|215.945|215.945|86.612|2.493×|196.237|2.812|
|`014f20b01`|MATH-500|2|250|392.972|414.507|173.298|2.268×|316.001|2.804|

- 五次 `check_launch`、`requests`、`measure` 和 `compare` 复核均返回 0，输出逐项匹配正式 JSON。五次服务清空请求后均有 `Errno 39` 临时目录清理警告，服务 PID 均已退出，子任务均返回 0。无未处理争用标记，未因退出警告重跑。
- 比较 `b84b9e5e7` 和 `014f20b01` 的 Sampling 汇总，原 61 行逐字段一致。原卡恢复后新增 8 个整批分段、915 个 HTTP 请求，含 2,644 条单轮输入或对话轮次。`sampling_follow.check_pair` 对新增行逐条核验主机、UUID、输入、AR、旧 LCS、吞吐与接受统计，退出码 0。07:03:25 快照的 7 份 CSV 与 NFS 各自的 SHA256 一致。
- 1.4B LCS 已完成 11/15 个整批，7 组含所需尾批已配齐。MATH-500 B=1 已取得 A10 3 号卡任务锁，同卡剩余 GSM8K、MBPP、BBH 和四个独立尾批。A12 的 16 个分段仍待原卡，A13 4 号卡仍有两个方法等待原 AR。未修改运行时和调度，继续沿用原卡与版本隔离规则。

### Stage 2 主表快照，12 月 17 日 07:09:53 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 663/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 5626 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `d847cb2e1ef7f1ff5a83d96729e8dac94ff4decd984ac72cc8e90d9ce65769ec`。
- Ouro-2.6B v2 LCSH 已配齐 15/30 组。Greedy 为 8/15（`f4df24412`），Sampling 为 7/15（`38ef3afe0`）。仅合计覆盖数，吞吐和倍率分版本报告。下方旧版 30 组账本中的 Sampling 已暂停。
- Ouro-2.6B-Thinking v2 LCSH 完成 8/30 组，0 组持有任务锁，12 组等待原卡，10 组等待原组结算，0 组失败。已单列 3/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 07:10:07 北京时间，重测已测完 52/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 43/60，Ouro-2.6B v2 LCSH 有 7/15。按整批和尾批分开计，1 个在跑，22 个待派，68 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `4d15397902bae7c093479a34b7ceda68a739079da3e55bc9aa4acb50535ec1f0`。

### Stage 2 主表快照，12 月 17 日 07:16:08 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 663/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 5666 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `d847cb2e1ef7f1ff5a83d96729e8dac94ff4decd984ac72cc8e90d9ce65769ec`。
- Ouro-2.6B v2 LCSH 已配齐 15/30 组。Greedy 为 8/15（`f4df24412`），Sampling 为 7/15（`38ef3afe0`）。仅合计覆盖数，吞吐和倍率分版本报告。下方旧版 30 组账本中的 Sampling 已暂停。
- Ouro-2.6B-Thinking v2 LCSH 完成 8/30 组，0 组持有任务锁，12 组等待原卡，10 组等待原组结算，0 组失败。已单列 3/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 07:16:48 北京时间，重测已测完 53/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 44/60，Ouro-2.6B v2 LCSH 有 7/15。按整批和尾批分开计，0 个在跑，22 个待派，69 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `fa28493d9b41e9e5e18ad701d185f83a9feea95171007dd40241705b56c26ec6`。

### Stage 2 主表快照，12 月 17 日 07:32:48 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 663/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 5762 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `d847cb2e1ef7f1ff5a83d96729e8dac94ff4decd984ac72cc8e90d9ce65769ec`。
- Ouro-2.6B v2 LCSH 已配齐 15/30 组。Greedy 为 8/15（`f4df24412`），Sampling 为 7/15（`38ef3afe0`）。仅合计覆盖数，吞吐和倍率分版本报告。下方旧版 30 组账本中的 Sampling 已暂停。
- Ouro-2.6B-Thinking v2 LCSH 完成 8/30 组，0 组持有任务锁，12 组等待原卡，10 组等待原组结算，0 组失败。已单列 3/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 07:32:52 北京时间，重测已测完 54/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 45/60，Ouro-2.6B v2 LCSH 有 7/15。按整批和尾批分开计，0 个在跑，21 个待派，70 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `5f21a61a50b424b6cb4e3439cdaa996d36283e503837c131c2c3746b0427e14c`。

### Stage 2 主表快照，12 月 17 日 07:34:53 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 663/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 5779 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `d847cb2e1ef7f1ff5a83d96729e8dac94ff4decd984ac72cc8e90d9ce65769ec`。
- Ouro-2.6B v2 LCSH 已配齐 15/30 组。Greedy 为 8/15（`f4df24412`），Sampling 为 7/15（`38ef3afe0`）。仅合计覆盖数，吞吐和倍率分版本报告。下方旧版 30 组账本中的 Sampling 已暂停。
- Ouro-2.6B-Thinking v2 LCSH 完成 8/30 组，0 组持有任务锁，12 组等待原卡，10 组等待原组结算，0 组失败。已单列 3/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 07:35:33 北京时间，重测已测完 54/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 45/60，Ouro-2.6B v2 LCSH 有 7/15。按整批和尾批分开计，1 个在跑，20 个待派，70 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `5f21a61a50b424b6cb4e3439cdaa996d36283e503837c131c2c3746b0427e14c`。

### 12 月 17 日 07:37 北京时间，54/10 后续巡检与 A10 3 号卡三组 B=1 逐请求复核

三组均为 Ouro-1.4B-Thinking 纯 LCS Sampling。A10 原卡 `GPU-70c9272b-3d2a-e46d-bf9b-411e3f17870c` 的启动检查均满足显存 ≤32 MiB、利用率 0%、无计算进程且 pmon 无占用。新运行时 `38ef3afe0` 及归档 `f4df24412` 均使用 http-stream。B=1 下整批与活跃行吞吐相等。

|入库快照|数据集|请求数|AR tok/s|旧 LCS tok/s|新 LCS tok/s|同卡倍率|接受长度|接受率|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|`667d0a4e1`|MATH-500|500|87.141|196.235|215.552|2.474×|2.798|81.36%|
|`15def089f`|MBPP|500|87.478|185.772|204.040|2.332×|2.636|77.56%|
|`e0f783912`|GSM8K|1,319|87.056|193.242|213.087|2.448×|2.757|81.17%|

- 三份 `cases.json` 逐文件与原组 SHA256 一致。MATH-500 为 `91279f139498e5ab31ab281961104291e15ebb781f5681cc832c40f372aebf1c`，MBPP 为 `5287f0e80454f0dae9ecc4322865d79d3663a91827d0a0b6fe451ae8781efbc6`，GSM8K 为 `41c58b1f7b74c73143c31d85951d181d51e915d94c2f5ff69466edcf3c68a320`。
- 只读执行 `sampling_queue.check_launch`、`requests`、`paper_progress.measure`、`compare` 和 `sampling_follow.check_pair`，结果与正式 JSON、汇总 CSV 一致。另逐条检查原 AR、旧 LCS、新 LCS 各 2,319 个请求，6,957 个请求 ID 均唯一，主机、UUID、序号、提示长度、输出与停止条件均通过。三份输入分别合计 49,112、19,142、110,778 个提示 token。各方法都达到 128 个输出 token 上限，无请求被收回，逐组用整批 token 数除以解码秒数之和复算吞吐通过。两项远端核验和本地配对核验的退出码均为 0。未重跑对照。
- 三次服务均只启动一次，全部清空请求后出现临时目录清理警告 `Errno 39`。服务 PID 已退出，控制器子任务均返回 0，无新争用标记。相对 `51867ca67`，原 69 行 Sampling 结果不变。07:35:33 快照 `71e82fd2d` 的 7 份 CSV 均与 NFS 对应文件 SHA256 一致。
- 07:32:45 控制器接续 BBH B=1，07:32:48 四项判空通过，07:33:47 写入第一条。07:36:51 已写 228/6,511 条。原 21 个待派分段中 1 个已开跑、4 个独立尾批等待同卡、16 个等待 A12 的 0、2、5、7 号原卡。A12 八卡均有外部进程。A13 的 2.6B MT-Bench 两项缺原卡 AR，Raven 两个 B=16 尾批缺 AR，均不拼接倍率。1.4B LCSH 保持暂停。本次只核对实测与同步报告，未改动运行时或调度。

### Stage 2 主表快照，12 月 17 日 07:52:37 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 663/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 5883 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `d847cb2e1ef7f1ff5a83d96729e8dac94ff4decd984ac72cc8e90d9ce65769ec`。
- Ouro-2.6B v2 LCSH 已配齐 15/30 组。Greedy 为 8/15（`f4df24412`），Sampling 为 7/15（`38ef3afe0`）。仅合计覆盖数，吞吐和倍率分版本报告。下方旧版 30 组账本中的 Sampling 已暂停。
- Ouro-2.6B-Thinking v2 LCSH 完成 8/30 组，0 组持有任务锁，12 组等待原卡，10 组等待原组结算，0 组失败。已单列 3/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 07:52:57 北京时间，重测已测完 54/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 45/60，Ouro-2.6B v2 LCSH 有 7/15。按整批和尾批分开计，1 个在跑，20 个待派，70 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `5f21a61a50b424b6cb4e3439cdaa996d36283e503837c131c2c3746b0427e14c`。

### 12 月 17 日 07:54 北京时间，54/10 后续巡检与 95 个分段的 AR 分母核查

- 在 A12 只读调用 `sampling_queue.tasks`、`original`、`archived`、`paired`，逐项对照 NFS 的 `sampling-status.csv`、原分组的 `binding.json`、`job.json`、`cases.json`、AR 完成标记及已测 JSON。退出码 0，95/95 项均匹配原始主机、UUID、输入 SHA256 和方法对应的权重版本。89 个分段有有效 AR，含 70 个配对完成、1 个在跑和 18 个待派。其余 6 个分段共涉及 4 份独立输入，均未发现有效 AR 请求。
- A12 2 号 `GPU-70859fd0-1839-71a2-2ad4-76f495f0d055` 的 2.6B HumanEval B=8 有 20 个整批 AR，独立 4 条尾批没有 AR。依照现有 `state()`，两方法的尾批均为 `ready`，允许取得独立实测，缺 AR 期间只留数值不算尾批倍率。A13 4 号 `GPU-ed8ecaa8-e2c4-e1a2-f2ab-31ea2406b5f5` 的 2.6B MT-Bench 两项为 `await_ar`。A10 5 号 `GPU-82009e07-07c1-3a6c-5613-df2e45f63980` 两个 Raven B=16 尾批均为 `measured_without_ar`。未启动或重跑 AR，未改派到其他卡。
- 按现有归档，75 个方法点中 73 个具备整批 AR，69 个同时具备所有所需 AR。上限与实测分开记录。07:52:57 自动快照 `bb4c20dc9` 为实测 54/75、全配对 52/75。07:53:34 在 A10 按序号核至 BBH 前 1,561 条，新 LCS、原 AR 和旧 LCS 的请求及原卡信息均通过，输入 SHA256 为 `0da09095909a9eae3a199f147ff658e4010703d1d6867fa76570c50803db4d5d`。整组未完成，不计入实测点。
- NFS 实时输出继续由原控制器维护。另在新运行时的 `reports/<Git 提交>/` 保留从已推送的 `loopspec-test` 提交导出的轻量快照，`reports/current/` 指向最近发布的快照，`record.md` 指向该快照的记录。三机均已核对提交 `454591bae` 的报告、记录及 18 份引用 CSV，20 份文件 SHA256 全部吻合，原运行时与在途调度程序未变。

### Stage 2 主表快照，12 月 17 日 08:03:02 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 663/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 5943 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `d847cb2e1ef7f1ff5a83d96729e8dac94ff4decd984ac72cc8e90d9ce65769ec`。
- Ouro-2.6B v2 LCSH 已配齐 15/30 组。Greedy 为 8/15（`f4df24412`），Sampling 为 7/15（`38ef3afe0`）。仅合计覆盖数，吞吐和倍率分版本报告。下方旧版 30 组账本中的 Sampling 已暂停。
- Ouro-2.6B-Thinking v2 LCSH 完成 8/30 组，0 组持有任务锁，12 组等待原卡，10 组等待原组结算，0 组失败。已单列 3/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 08:03:00 北京时间，重测已测完 54/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 45/60，Ouro-2.6B v2 LCSH 有 7/15。按整批和尾批分开计，1 个在跑，20 个待派，70 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `5f21a61a50b424b6cb4e3439cdaa996d36283e503837c131c2c3746b0427e14c`。

### Stage 2 主表快照，12 月 17 日 08:12:25 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 663/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 6004 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `d847cb2e1ef7f1ff5a83d96729e8dac94ff4decd984ac72cc8e90d9ce65769ec`。
- Ouro-2.6B v2 LCSH 已配齐 15/30 组。Greedy 为 8/15（`f4df24412`），Sampling 为 7/15（`38ef3afe0`）。仅合计覆盖数，吞吐和倍率分版本报告。下方旧版 30 组账本中的 Sampling 已暂停。
- Ouro-2.6B-Thinking v2 LCSH 完成 8/30 组，0 组持有任务锁，12 组等待原卡，10 组等待原组结算，0 组失败。已单列 3/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 08:13:03 北京时间，重测已测完 54/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 45/60，Ouro-2.6B v2 LCSH 有 7/15。按整批和尾批分开计，1 个在跑，20 个待派，70 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `5f21a61a50b424b6cb4e3439cdaa996d36283e503837c131c2c3746b0427e14c`。

### Stage 2 主表快照，12 月 17 日 08:33:15 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 663/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 6124 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `d847cb2e1ef7f1ff5a83d96729e8dac94ff4decd984ac72cc8e90d9ce65769ec`。
- Ouro-2.6B v2 LCSH 已配齐 15/30 组。Greedy 为 8/15（`f4df24412`），Sampling 为 7/15（`38ef3afe0`）。仅合计覆盖数，吞吐和倍率分版本报告。下方旧版 30 组账本中的 Sampling 已暂停。
- Ouro-2.6B-Thinking v2 LCSH 完成 8/30 组，0 组持有任务锁，12 组等待原卡，10 组等待原组结算，0 组失败。已单列 3/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 08:33:09 北京时间，重测已测完 54/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 45/60，Ouro-2.6B v2 LCSH 有 7/15。按整批和尾批分开计，1 个在跑，20 个待派，70 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `5f21a61a50b424b6cb4e3439cdaa996d36283e503837c131c2c3746b0427e14c`。

### Stage 2 主表快照，12 月 17 日 08:53:03 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 663/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 6245 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `d847cb2e1ef7f1ff5a83d96729e8dac94ff4decd984ac72cc8e90d9ce65769ec`。
- Ouro-2.6B v2 LCSH 已配齐 15/30 组。Greedy 为 8/15（`f4df24412`），Sampling 为 7/15（`38ef3afe0`）。仅合计覆盖数，吞吐和倍率分版本报告。下方旧版 30 组账本中的 Sampling 已暂停。
- Ouro-2.6B-Thinking v2 LCSH 完成 8/30 组，0 组持有任务锁，12 组等待原卡，10 组等待原组结算，0 组失败。已单列 3/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 08:53:16 北京时间，重测已测完 54/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 45/60，Ouro-2.6B v2 LCSH 有 7/15。按整批和尾批分开计，1 个在跑，20 个待派，70 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `5f21a61a50b424b6cb4e3439cdaa996d36283e503837c131c2c3746b0427e14c`。

### Stage 2 主表快照，12 月 17 日 08:55:08 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 663/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 6261 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `d847cb2e1ef7f1ff5a83d96729e8dac94ff4decd984ac72cc8e90d9ce65769ec`。
- Ouro-2.6B v2 LCSH 已配齐 15/30 组。Greedy 为 8/15（`f4df24412`），Sampling 为 7/15（`38ef3afe0`）。仅合计覆盖数，吞吐和倍率分版本报告。下方旧版 30 组账本中的 Sampling 已暂停。
- Ouro-2.6B-Thinking v2 LCSH 完成 8/30 组，0 组持有任务锁，12 组等待原卡，10 组等待原组结算，0 组失败。已单列 3/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 08:55:56 北京时间，重测已测完 55/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 46/60，Ouro-2.6B v2 LCSH 有 7/15。按整批和尾批分开计，1 个在跑，19 个待派，71 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `706200e893cf9c5699dfc3e38714e4db51f0439f2782148e38334759e4a5c7e9`。

### Stage 2 主表快照，12 月 17 日 08:56:10 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 663/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 6265 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `d847cb2e1ef7f1ff5a83d96729e8dac94ff4decd984ac72cc8e90d9ce65769ec`。
- Ouro-2.6B v2 LCSH 已配齐 15/30 组。Greedy 为 8/15（`f4df24412`），Sampling 为 7/15（`38ef3afe0`）。仅合计覆盖数，吞吐和倍率分版本报告。下方旧版 30 组账本中的 Sampling 已暂停。
- Ouro-2.6B-Thinking v2 LCSH 完成 8/30 组，0 组持有任务锁，12 组等待原卡，10 组等待原组结算，0 组失败。已单列 3/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 08:56:37 北京时间，重测已测完 56/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 47/60，Ouro-2.6B v2 LCSH 有 7/15。按整批和尾批分开计，0 个在跑，19 个待派，72 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `8b535ee99d23cbf1c2279acdeb45916761e8ff42c835deb3f78ddd9720495dfe`。

### Stage 2 主表快照，12 月 17 日 08:58:16 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 663/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 6277 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `d847cb2e1ef7f1ff5a83d96729e8dac94ff4decd984ac72cc8e90d9ce65769ec`。
- Ouro-2.6B v2 LCSH 已配齐 15/30 组。Greedy 为 8/15（`f4df24412`），Sampling 为 7/15（`38ef3afe0`）。仅合计覆盖数，吞吐和倍率分版本报告。下方旧版 30 组账本中的 Sampling 已暂停。
- Ouro-2.6B-Thinking v2 LCSH 完成 8/30 组，0 组持有任务锁，12 组等待原卡，10 组等待原组结算，0 组失败。已单列 3/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 08:58:37 北京时间，重测已测完 57/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 48/60，Ouro-2.6B v2 LCSH 有 7/15。按整批和尾批分开计，0 个在跑，18 个待派，73 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `7b1519f10b6e65c9c79ee668a14c071747bd54c8a8d87e4895843d58a7c091fe`。

### Stage 2 主表快照，12 月 17 日 08:59:18 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 663/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 6283 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `d847cb2e1ef7f1ff5a83d96729e8dac94ff4decd984ac72cc8e90d9ce65769ec`。
- Ouro-2.6B v2 LCSH 已配齐 15/30 组。Greedy 为 8/15（`f4df24412`），Sampling 为 7/15（`38ef3afe0`）。仅合计覆盖数，吞吐和倍率分版本报告。下方旧版 30 组账本中的 Sampling 已暂停。
- Ouro-2.6B-Thinking v2 LCSH 完成 8/30 组，0 组持有任务锁，12 组等待原卡，10 组等待原组结算，0 组失败。已单列 3/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 08:59:37 北京时间，重测已测完 58/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 49/60，Ouro-2.6B v2 LCSH 有 7/15。按整批和尾批分开计，0 个在跑，17 个待派，74 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `7e3467d15a38b62ee1506b5b2b3e9aa967d031ae6ab830b7f9fb7df779a1278e`。

### Stage 2 主表快照，12 月 17 日 09:01:24 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 663/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 6295 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `d847cb2e1ef7f1ff5a83d96729e8dac94ff4decd984ac72cc8e90d9ce65769ec`。
- Ouro-2.6B v2 LCSH 已配齐 15/30 组。Greedy 为 8/15（`f4df24412`），Sampling 为 7/15（`38ef3afe0`）。仅合计覆盖数，吞吐和倍率分版本报告。下方旧版 30 组账本中的 Sampling 已暂停。
- Ouro-2.6B-Thinking v2 LCSH 完成 8/30 组，0 组持有任务锁，12 组等待原卡，10 组等待原组结算，0 组失败。已单列 3/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 09:01:38 北京时间，重测已测完 59/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 50/60，Ouro-2.6B v2 LCSH 有 7/15。按整批和尾批分开计，0 个在跑，16 个待派，75 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `9ed49c066bce051f26f6d47911ae0e8b380d84c3c9eb160f07ad987248b700e0`。

### 12 月 17 日 09:02 北京时间，54/10 后续巡检与 Ouro-1.4B-Thinking 纯 LCS Sampling 全部结算

A10 3 号卡 `GPU-70c9272b-3d2a-e46d-bf9b-411e3f17870c` 已完成 15 个整批及 4 个独立尾批。使用 `38ef3afe0` 的 LCS，原 AR 和旧 LCS 复用 `f4df24412`，均为同卡、同输入的 http-stream。以下列出本轮新增的 5 个分段，时间按北京时间的 `result.json` 写入时间记录。

|落盘|汇总提交|数据集|申请 B|分段及条数|AR tok/s|旧 LCS tok/s|新整批 tok/s|新活跃行 tok/s|同卡倍率|接受长度|接受率|
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
|08:55:08|`6459a908f`|BBH|1|整批 6,511|87.041|170.867|188.387|188.387|2.164×|2.450|74.48%|
|08:56:31|`6cd0485be`|HumanEval|16|尾批 4|333.135|549.491|659.122|737.128|1.979×|2.660|80.05%|
|08:57:53|`2b93fc558`|HumanEval|8|尾批 4|332.069|113.052|708.491|751.031|2.134×|2.731|80.70%|
|08:59:19|`80c7a730f`|MATH-500|16|尾批 4|338.140|580.747|735.383|776.043|2.175×|2.791|78.74%|
|09:00:44|`49ce46419`|MATH-500|8|尾批 4|339.328|576.719|732.106|773.288|2.158×|2.791|78.74%|

- BBH 共 822,368 个提示 token、826,854 个解码 token。对 6,511 条请求逐条核对输入、停止条件、UUID、SHA、原 AR 与旧 LCS。四个尾批各独立启动一次，启动前均为 0 MiB、0%、无计算进程、pmon 无占用。五个控制器子任务均返回 0，未重跑 AR、旧 LCS、Greedy 或 1.4B LCSH。
- 同一数据集的 B=8 和 16 均剩相同 4 道题。HumanEval 尾批输入 SHA256 为 `c923a886c095f7841ba10f0fc727b71d450d40fba6dd8dd316501bbdce68aff2`，MATH-500 为 `452d8fffec4d616dd67d5af6170c2ec5d2b63d42fad66921c81ae7e343519286`。逐组检查新旧 LCS、AR 的 48 个请求 ID 均唯一，各自使用原申请 B 对应的分母。旧 HumanEval B=8 尾批第 4 行最后两次 HTTP 输出相隔 3.679931 秒，旧整批耗时 4.493491 秒，满行共同活跃时间 0.76077 秒。保留该记录及原倍率，停顿原因未确定。四个尾批均不参加 15 组整批的等权几何平均。
- 在 A10 只读使用 `sampling_queue.check_launch`、`inputs`、`bench.validate`、`bench.http_metrics`、`report.reduce_rows` 和 `paired` 复算全部 19 段。按请求 ID 连接服务端 LCS 日志和 HTTP 事件，核对发送量、接受与验证 token、周期、停止条件和时钟。共 9,805 个整批请求、4 个尾批请求，11,840 个输出序列的请求 ID 均唯一，回收次数为 0。19 段均在未完成请求归零后出现退出清理警告 `Errno 39`。核验与尾批交叉核验退出码均为 0，无未处理争用标记。
- 本地 `sampling_follow.check_pair` 逐行验证同卡基线及倍率，15 个整批和 4 个尾批均匹配。整批相对 AR 的几何平均为 2.179879×，相对旧 LCS 为 1.237170×。相对 `0876e03b8`，原 72 行实测逐字段不变，另增上述 5 行。NFS 的末批结果在 A12 可见后，09:01:38 汇总为实测 59/75、全配对 57/75、无失败。7 份 CSV 与 Git 快照 `49ce46419` 的 SHA256 一致，`sampling_follow.py --send --once` 校验返回 0。
- A10 3 号卡任务锁已释放。A12 八卡仍有外部计算进程，0、2、5、7 号卡分别等待 2、8、2、4 个 Sampling 分段。A13 的两项 MT-Bench 仍等待原 AR。本轮只核查和同步记录，保留三机控制器及让卡保护。

### Stage 2 主表快照，12 月 17 日 09:59:50 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 663/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 6626 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `d847cb2e1ef7f1ff5a83d96729e8dac94ff4decd984ac72cc8e90d9ce65769ec`。
- Ouro-2.6B v2 LCSH 已配齐 15/30 组。Greedy 为 8/15（`f4df24412`），Sampling 为 7/15（`38ef3afe0`）。仅合计覆盖数，吞吐和倍率分版本报告。下方旧版 30 组账本中的 Sampling 已暂停。
- Ouro-2.6B-Thinking v2 LCSH 完成 8/30 组，0 组持有任务锁，12 组等待原卡，10 组等待原组结算，0 组失败。已单列 3/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 10:00:12 北京时间，重测已测完 59/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 50/60，Ouro-2.6B v2 LCSH 有 7/15。按整批和尾批分开计，0 个在跑，16 个待派，75 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `9ed49c066bce051f26f6d47911ae0e8b380d84c3c9eb160f07ad987248b700e0`。
- 54/10 后续只读巡检。北京时间 09:34:00 至 09:58:50，A12 和 A13 各有 150 份十秒快照。147 对通过同步检查，另 3 对分别相差 3.391、3.230、3.043 秒。逐份核查 A12 原始记录，1,200 个卡次均有计算进程，显存最低 51,709 MiB。三机的控制器与让卡保护在线。
- A13 4 号卡的旧控制器在 09:34:00 至 09:52:50 的轮询中记了 112 次派发，子进程均返回 0。旧版 BBH、MT-Bench 的 `sampling-hold` 均有效，两个原组目录没有新增或更新的测量文件。派发计数包括获取设备锁后未启动测量的尝试。MT-Bench 的原 AR 最近一次于 12 月 14 日 23:51:17 让卡退出，未留下请求结果或 `done.json`，新版 LCS 和 v2 LCSH 两项均保留 `await_ar`。
- 在 A12 只读复核新版 14 项验收文件、运行时路径、v2 权重 SHA256 `a93330778835c7962924a322a62b5f57e3a8fc0d513c5d31e4f027b9a2ca5a6c`、8 个输入分段与 16 个方法分段，退出码 0。0、2、5、7 号原卡分别待派 2、8、2、4 段，1、3、4、6 号原卡有待续的 Greedy 原组和 v2 任务。7 份进度及汇总 CSV 与 NFS 逐份一致。仅刷新巡检记录与报告，未改调度、权重或运行时。

### Stage 2 主表快照，12 月 17 日 11:01:19 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 663/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 6988 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `d847cb2e1ef7f1ff5a83d96729e8dac94ff4decd984ac72cc8e90d9ce65769ec`。
- Ouro-2.6B v2 LCSH 已配齐 15/30 组。Greedy 为 8/15（`f4df24412`），Sampling 为 7/15（`38ef3afe0`）。仅合计覆盖数，吞吐和倍率分版本报告。下方旧版 30 组账本中的 Sampling 已暂停。
- Ouro-2.6B-Thinking v2 LCSH 完成 8/30 组，0 组持有任务锁，12 组等待原卡，10 组等待原组结算，0 组失败。已单列 3/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 11:02:07 北京时间，重测已测完 59/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 50/60，Ouro-2.6B v2 LCSH 有 7/15。按整批和尾批分开计，0 个在跑，16 个待派，75 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `9ed49c066bce051f26f6d47911ae0e8b380d84c3c9eb160f07ad987248b700e0`。

### 12 月 17 日 10:56 北京时间，54/10 后续巡检与 A12 原卡续跑位置

在 A12 隐藏 GPU 后，只读调用 `campaign.split` 和 `bench.validate`，分别使用运维检出 `4d210d16d` 和原主表检出 `f4df24412` 复核，均返回 0。四个 Ouro-2.6B Greedy 原组的 4 份整批输入和 1 份独立尾批输入均与原始分组、输入 SHA256、主机和 UUID 一致。已完成 15 个整批方法点，对应 4,104 份批次 JSON，均与方法表相符。两个未完成方法另存 735 份。4,839 份文件共含 6,014 个唯一的 HTTP 请求 ID，输出 token、长度、停止条件及计数核验通过，回收次数为 0。

|A12 原卡及 UUID 前缀|Greedy 原组|整批已完成方法|下一个未完成方法及已存批数|同卡待测 v2 LCSH Greedy|
|---|---|---:|---|---|
|1 · `c078abcf`|MATH-500 B=1|5/7|Pure DFlash2 322/500|MATH-500 B=1|
|3 · `39c78864`|HumanEval B=4|5/7|Pure DFlash2 0/41|HumanEval B=4、MATH-500 B=2|
|4 · `25a02b46`|GSM8K B=1|1/7|LoopSpec 413/1,319|GSM8K B=1|
|6 · `0018860f`|HumanEval B=8|4/7|FG Cost 0/20|HumanEval B=8、MATH-500 B=4、HumanEval B=2|

- 1、4 号卡未结方法已存的批次从序号 0 连续至 321、412。原版 `campaign.py` 跳过已有 `done.json` 的方法，`bench.py` 跳过已有批次文件。6 号卡的 HumanEval B=8 独立尾批实际 B=4，尚无方法完成。表中进度仅供续跑核对，不补算速度。7 个 v2 Greedy 组中 4 个等待原组结算，3 个已具备原组数据，原控制器优先处理同卡未结原组。
- 在 `38ef3afe0` 下只读核验 14 个验收文件、v2 权重和 16 个待派 Sampling 分段，返回 0。按 `sampling_queue.priority`，0、2、5、7 号卡若判空，首选分别为 v2 LCSH 的 GSM8K B=1、HumanEval B=8、MATH-500 B=1、HumanEval B=4 整批。10:04 至 11:01:50 的 348 对 A12/A13 原始记录均通过同步检查，A12 八卡每次均有计算进程。最低显存占用为 51,709 MiB。未派发 1.4B LCSH，未重跑基线。

### Stage 2 运维 55/10，12 月 17 日 11:38 北京时间，严格空闲准入和原组核对

沿用本窗口不限轮次的授权，前一轮为 54/10，基线为 `92522fa31`。旧主表仍使用 `f4df24412`，Sampling 重测仍使用 `38ef3afe0`。

1. 目的。将新派工的显存上限收紧为 4 MiB，保留利用率 0%、无计算进程、pmon 空闲的判据。核对 A13 4 号卡的 MT-Bench 原 AR 是否有可续的结果。
2. 步骤。在现有共享设备租约上收紧检查，保持原组的锁和已存结果。核对 A12 的 16 个 Sampling 分段和原卡 Greedy、v2 队列。A13 保留旧 Sampling 暂停标记，未经额外授权不放宽判空。
3. 范围。仅本实验的 paper_monitor.py、空闲筛选和报告、相关单测与记录。只在原机交接经过核验的本任务 CPU 监控，绝不向 GPU 进程发信号。不改模型、运行时、官方实现和任何已测请求。
4. 标准。超过上限、有计算或图形进程、观察不完整的设备均被排除。不得释放其他任务的租约。已结任务不重复执行，无原卡 AR 不发布倍率，1.4B LCSH 暂停。
5. 风险。旧控制器常驻内存，光更新源码无法生效。交接前核实设备状态、原监控的 PID、启动时间、UID、命令、目录与心跳，避免身份漂移、并发替换或误伤。三机的现有让卡和汇总逻辑保持运行。
6. 验证。ruff、compileall、unittest、git diff --check，先本地提交推送，再经 X5 在独立运维检出 git pull --ff-only。核对原运行时、只读实机判空、UUID 租约、NFS 账本和汇总哈希。11:34 A10 0–3 有外部进程，4–7 无待派任务，A12 八卡全忙，A13 4 号为 9 MiB，A11 不在任务范围。

- 55/10 离线验证。新增 4 MiB 边界、缺失或异常 pmon、图形占用、UUID 漂移、旧收据重筛及监控交接拒绝测试。旧测试按新上限检查 4 MiB 可用及 10、32 MiB 不可用。uvx --offline ruff format、ruff check --isolated --select F,E9、python3 -m compileall、git diff --check、uv 离线 unittest 均退出 0。109 项中 108 项通过，1 项官方参考留待远端。未改 `python/sglang`。

### Stage 2 主表快照，12 月 17 日 11:58:40 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 663/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 7327 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `d847cb2e1ef7f1ff5a83d96729e8dac94ff4decd984ac72cc8e90d9ce65769ec`。
- Ouro-2.6B v2 LCSH 已配齐 15/30 组。Greedy 为 8/15（`f4df24412`），Sampling 为 7/15（`38ef3afe0`）。仅合计覆盖数，吞吐和倍率分版本报告。下方旧版 30 组账本中的 Sampling 已暂停。
- Ouro-2.6B-Thinking v2 LCSH 完成 8/30 组，0 组持有任务锁，12 组等待原卡，10 组等待原组结算，0 组失败。已单列 3/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 11:58:43 北京时间，重测已测完 59/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 50/60，Ouro-2.6B v2 LCSH 有 7/15。按整批和尾批分开计，0 个在跑，16 个待派，75 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `9ed49c066bce051f26f6d47911ae0e8b380d84c3c9eb160f07ad987248b700e0`。

### 55/10 远端验收和 MT-Bench 分母核查

- 运维提交 `082d09d3a8fff714cc033c09b44d4a2ba9f071ba` 已推送到 `loopspec-test`，通过 X5 在共享目录 `/homes/ruoxi07/repo/sglang-fg-01a26ffa-guard4` 执行 git pull --ff-only，返回 0。A12 以原 venv、CUDA_VISIBLE_DEVICES 为空、CHECK_REFERENCE=1 验证，98 项运维及参考单测、11 项 Sampling 和 Floodgates 测试全部通过。新运维检出的 python/sglang 树与 `38ef3afe0` 一致。原表、v2 Greedy 与重测继续分别使用原固定运行时，未重启 CUDA 服务。
- 11:44 至 11:45，A13、A12 原监控只读身份校验和交接均返回 0。只替换本任务的 CPU 准入监控及旧汇总发送进程。设备锁在显存不超过 4 MiB、利用率 0%、无计算进程且 pmon 明确空闲时才放行。新监控 PID 分别为 53737、2873210，日志在原主表目录的 `pmon-{a13,a12}-4MiB-082d09d3a8fff714cc033c09b44d4a2ba9f071ba.log`。旧控制器可能继续记录派工尝试，须看设备锁、实际服务请求和完成标记。A10 无待派原卡任务，保留原保护进程。汇总发送端 PID 2875311，X5 与 A12 复用既有 SSH 通道。
- 11:34:00 至 11:57:50 的 144 对 A12/A13 快照全部满足同步条件，A12 全部 1,152 个卡次均有外部计算进程。0、2、5、7 号卡的 16 个待派 Sampling 分段已复核运行时、14 项准入文件和 v2 权重，返回 0。A13 4 号卡 `GPU-ed8ecaa8-e2c4-e1a2-f2ab-31ea2406b5f5` 的 144 次读数均为 9 MiB、0%、无计算进程，未达到新显存条件。A10 4–7 号卡无相同绑定，不跨卡补测。
- A13 使用 `f4df24412` 只读复核 MT-Bench。初次把新版 identity(verified=...) 参数传给旧脚本，返回 1。改用该版本原有的 identity() 重新检查，返回 0。源文件 SHA256 为 `119565adbab82227089cefdb44c8d7e2cf04dc0a0ec233634c82e7d4e2a944f7`，Thinking 模板 SHA256 为 `e3578d45da91b4a0515c7654f13ee92380bf835b04c30135543de3dddb817cfc`，分组输入 SHA256 为 `d0e01740c044602c47ff4394314e969f5a218c3425d81789baf7943b418a3397`。复算 80 条首轮输入的 7,348 个 token，逐条一致，停止 ID 为 2。正式根目录下 10 个版本目录未发现可复用的该组 AR。6 次早前让卡的 PID、时间和退出码均已核验，原目录有 0 个请求和 0 份第二轮历史。保留旧 Sampling 暂停标记，两项新测继续等待原卡 AR。未启动 1.4B LCSH 或重跑任何已测点。

### Stage 2 主表快照，12 月 17 日 13:04:22 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 663/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 7519 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `d847cb2e1ef7f1ff5a83d96729e8dac94ff4decd984ac72cc8e90d9ce65769ec`。
- Ouro-2.6B v2 LCSH 已配齐 15/30 组。Greedy 为 8/15（`f4df24412`），Sampling 为 7/15（`38ef3afe0`）。仅合计覆盖数，吞吐和倍率分版本报告。下方旧版 30 组账本中的 Sampling 已暂停。
- Ouro-2.6B-Thinking v2 LCSH 完成 8/30 组，0 组持有任务锁，12 组等待原卡，10 组等待原组结算，0 组失败。已单列 3/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 13:04:23 北京时间，重测已测完 59/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 50/60，Ouro-2.6B v2 LCSH 有 7/15。按整批和尾批分开计，0 个在跑，16 个待派，75 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `9ed49c066bce051f26f6d47911ae0e8b380d84c3c9eb160f07ad987248b700e0`。

### 55/10 后续巡检，12 月 17 日 A13 静息读数与原卡准入

本次只读检查与报告同步沿用 55/10。复用 X5 至 A10、A12、A13 的长连接，未改行为配置、控制器或运行时。下文均为北京时间。

- **采样依据**。从原主表目录 `polls/{tick//360}/{tick}-a13.json` 按 10 秒时槽读取 03:00:00 至 12:33:50 的 3,444 份原始快照，tick 为 179744760 至 179748203。按序拼接文件字节的 SHA256 为 `0757cc1bad7523a7ec035bf9f5313209f8a285b8f6842400fa4f5c1724b5e1d3`。其中 3,435 份另有双机配对标记。历史读数只用于解释静息显存，不用作派工凭据。[A13 逐卡核查](a13-idle-audit-20261217.csv) 记录 GPU UUID、PCI、设备节点和计数。
- **静息口径**。按 UUID 查 compute apps，按当时卡号查 pmon。利用率为 0%、无计算进程且该卡 pmon 有记录并全部为空时计入 quiet，显存另列。1–7 号的 21,569 个静息卡次中，21,566 个落在各卡众数，依次为 10、9、11、9、9、11、10 MiB，无一达到 4 MiB 准入线。另 3 次为 7 号 03:25:50 的 72,538 MiB、3 号 04:01:50 的 23,856 MiB 和 1 号 09:53:10 的 6,768 MiB。上一时槽均有计算进程，下一时槽均回到原众数。
- **复现性**。选相邻两段各至少连续 3 个静息时槽、间隔内至少一次可见计算进程且显存用量达到 256 MiB 的样本，比较前段末 3 次与后段初 3 次的中位数。73/73 对在前后都等于各卡众数。10:17:30 至 12:30:40 七卡连续 800 个时槽均保持各自众数，12:30:50 七卡均有计算进程。A13 4 号对应 `/dev/nvidia6`，2,458/2,458 个静息卡次为 9 MiB，6/6 对回到 9 MiB。A12 独立复核时先后纠正检查命令的时槽偏移和跳过短静息段的口径，两次断言返回 1。改从 CSV 时间戳取边界并严格限定相邻时段后，原始哈希、逐卡统计和全部回落计数复核返回 0，未更改源数据或 CSV。
- **只读现场检查**。A13 的 A100-SXM4-80GB 使用 570.195.03，persistence 开启，nvidia-persistenced 和 nvidia-fabricmanager 活跃，display_active、MIG 和 accounting 关闭。驱动另列 reserved 767 MiB。通过 `nvidia-smi -q -x`、PCI 对应的 `/proc/driver/nvidia/gpus/*/information` 与设备 minor 互查，1–7 号对应的设备号为 3、0、1、6、7、4、5。12:36:59 至 12:37:08 对 8 个设备做 10 次普通权限 fuser 采样，未发现贯穿 10 次的同一 PID 和启动时间组合。可识别的 9 个短时进程均为 nvidia-smi，另有 3 次在辨识前退出。此时计算进程已进入，当前账号无法读这 9 个计算进程的 fd 目录，12:51 复查也不能从 fuser 匹配到驱动列出的计算 PID。这些检查不能追溯空闲时的全部句柄。证据支持稳定的逐卡静息读数，未发现持续占用的计算或图形进程能解释此前 9–11 MiB，无法据此断言具体物理分配来源或完全排除不可见句柄。未提权、发信号、重置 GPU 或改动服务。
- **账本**。A12 上以 `f4df24412` 的运行环境和原运维检出 `4d210d16d` 调用只读 `paper_ouro26.snapshot`，复算的 30 条状态和 11 条整批与尾批明细和旧版 v2 账本 CSV 逐字节一致，进度包与 progress.json 内容一致，返回 0。通过 X5 复用的通道执行 `sampling_follow.py --send --once` 与本地 `--once`，校验同卡、输入、历史实测、尾批和新旧版本，返回 0。7 份正式状态与汇总 CSV 的 SHA256 均与 NFS 一致。主表、v2 Greedy 及新版 Sampling 分别保留在 `/homes/ruoxi07/local/lcs/data_for_paper/` 下的原版本路径，不覆盖历史数据。
- **准入与调度**。12:34:00 至 13:03:50 两机的 180 对快照均有配对标记。A12 与 A13 各 1,440 个卡次都有计算进程。13:04 检查两份 `pmon-{a12,a13}-4MiB-082d09d3a8fff714cc033c09b44d4a2ba9f071ba.log`，自切换起分别有 354、477 条记录，均无报错。两机每条记录都拦截 8 卡，当前各 8 个 UUID 锁与对应监控 PID 匹配。仅当原卡显存 ≤4 MiB、利用率为 0%、无计算进程且 pmon 明确为空才放行。A10 0–3 号卡有外部进程，4–7 号卡空闲但没有相应待派绑定。三机派工、让卡保护和 A12 汇总进程在线。
- **未结任务**。无新增实测。A12 的 0、2、5、7 号卡依次等待 2、8、2、4 个新版 Sampling 分段。1、3、4、6 号卡尚有 4 个原 Greedy 组和 7 个 v2 Greedy 组。A13 的 MT-Bench 两个分段仍缺原卡 AR，未跨卡或重跑。未派发 Ouro-1.4B LCSH，未访问 A11 或改动正式分支。

### Stage 2 主表快照，12 月 17 日 14:03:52 北京时间

- 已完成 108/120 组，10 组执行中或等待原卡，2 组处于中断状态，0 组待领取。共 663/720 个完整方法点，包含结算组的 640 个，另有 10 个方法等待尾批。
- Ouro-1.4B-Thinking 七方法已结算 30/30 组，v1 的 Pure DFlash2 和 LCSH 共完成 60/60 点，均计入上述主表。
- A12 绑定 14 组，结算 6 组，累计派发 16 次，竞争告警 9 次，自动恢复 8 次。A13 绑定 21 组，结算 19 组，累计派发 7519 次，竞争告警 2866 次，自动恢复 2476 次。A10 绑定 85 组，结算 83 组，累计派发 198 次，竞争告警 43 次，自动恢复 39 次。
- 沿用 f4df24412，已核对输入哈希、同卡绑定、计时、尾批和已发布数据。NFS 文件 SHA256 为 matrix-status.csv `511ea60c039dd0db10087b654e71205cf903421790063c978e205430bf006102`，summary.csv `449cf3e791d02f6b52d3749df5a2fd63a8ba21cde2532ed9cffebbb601749641`，completed-methods.csv `d847cb2e1ef7f1ff5a83d96729e8dac94ff4decd984ac72cc8e90d9ce65769ec`。
- Ouro-2.6B v2 LCSH 已配齐 15/30 组。Greedy 为 8/15（`f4df24412`），Sampling 为 7/15（`38ef3afe0`）。仅合计覆盖数，吞吐和倍率分版本报告。下方旧版 30 组账本中的 Sampling 已暂停。
- Ouro-2.6B-Thinking v2 LCSH 完成 8/30 组，0 组持有任务锁，12 组等待原卡，10 组等待原组结算，0 组失败。已单列 3/8 个尾批。旧运行时仅续跑 Greedy。
- 12 月 17 日 14:04:42 北京时间，重测已测完 59/75 个方法点，其中同卡 AR 和尾批齐全的 LCS 有 50/60，Ouro-2.6B v2 LCSH 有 7/15。按整批和尾批分开计，0 个在跑，16 个待派，75 个已配对，2 个已测但缺 AR，2 个等待原 AR，0 个出错。 新运行时 `38ef3afe0aeaa28976d6f4eb96d6ff8058d8609e`，重测汇总 SHA256 `9ed49c066bce051f26f6d47911ae0e8b380d84c3c9eb160f07ad987248b700e0`。

### 55/10 后续巡检，12 月 17 日原卡断点和剩余请求

- 本轮复用 X5 和 A10、A12、A13 长连接，只读核对调度与实验数据，未改运行时或启动配置。以下时间均为北京时间。13:48 三机根据 NFS 当前账本及实际文件生成同一份[原卡续跑快照](resume-status-20261217.csv)，SHA256 为 `e09123f8db3abd47ff127416531d1b0524dd8e13eed78931e0492e8cecd8bbf2`。快照共 46 行，按方法和整批、尾批分别计数，覆盖 9 个 UUID。按一次批请求计一条，MT-Bench 两轮分计。只列原主表未结 Greedy、v2 Greedy、新版 Sampling 的未完成项，保留 `input_hash`、运行时 SHA 与对应的 DFlash2 权重 SHA。快照仅供查阅，实际调度以原子锁和实时账本为准。
- A12 在 `f4df24412` 下用原 `bench.validate` 只读核查 4 个未结 Greedy 组的 4,839 份请求 JSON，逐条验证序号、主机、UUID、方法、http-stream、长度、停止和计数，分段核验 cases.json 与 job.json 中的输入 SHA256，返回 0。已结算的分段有 4,104 份请求。1 号卡 MATH-500 B=1 Pure DFlash2 有连续 322/500 份，4 号卡 GSM8K B=1 LoopSpec 有连续 413/1,319 份，共 735 份可续用。其余未完成分段中 `not_started` 表示尚无写完的请求。4 组总共还缺 8,328 份，未重跑已有请求。
- A12 的 v2 Greedy 按 `paper_ouro26.snapshot`、`assigned`、`original` 及 `candidate` 核对，旧版 v2 状态 30 行、明细 11 行与原账本一致。首次独立检查未带 v2 运维环境标志，`assigned` 拒绝，返回 1。核实在线控制器和汇总进程均设 `LOOPSPEC_ADDENDUM=1`、`LOOPSPEC_OURO26=1`，按这两个原值在只读子进程复查返回 0。7 个 Greedy 组含 1 个尾批，共余 2,338 次批请求。3 组自身已满足 v1 配对条件，另 4 组等各自 v1，调度器仍优先处理同卡尚未结算的原组。6 个旧主表和 15 个旧 v2 Sampling 目录的 `sampling-hold` 均在。
- 用固定运行时 `38ef3afe0` 及调度检出 `ee2b8c8b9`，在三机分别执行只读 `sampling_queue.tasks`、`permitted`、`snapshot` 和本机绑定的 `original`。三机均返回 0，95 条状态及 77 条测量记录按原格式重建后与已发布文件逐字节一致。A10、A12、A13 各核对 54、8、14 份独立输入，76 份哈希全部匹配。主表、v2、重测的 7 份正式 CSV 逐一与本地对照，内容一致。正式数据沿用 `/homes/ruoxi07/local/lcs/data_for_paper/` 下各自的 SHA 目录。
- A12 的 0、2、5、7 号卡分别有 2、8、2、4 个 Sampling 分段可在原卡判空后接续，依次还需 2,638、456、1,000、582 次批请求，LCS 和 v2 LCSH 各 2,338 次。2 号卡 HumanEval B=8 两个尾批没有同卡尾批 AR，仍不计算尾批倍率。A13 4 号卡的 MT-Bench 整批缺原 AR，两个方法合计 320 次批请求继续等待。没有派发 1.4B LCSH、重跑基线或访问 A11。
- 13:04:00 至 14:03:50 的 360 个时槽中，三机各有 360 份原始采样。A12/A13 的 360 对采样均有双机配对记录，合计 5,760 个卡次均有计算进程。A10 0–3 号卡有计算进程，4–7 号卡共 1,440 个卡次满足显存 ≤4 MiB、利用率 0%、无计算进程且 pmon 明确为空，但没有同 UUID 的待派任务。只读复核 `polls` 及配对记录返回 0。14:04 检查 `pmon-{a12,a13}-4MiB-082d09d3a8fff714cc033c09b44d4a2ba9f071ba.log`，累计各有 605、836 条，均无报错，监控 PID 2873210、53737 各持有对应的 8 个拦截锁。A12 的 `watch_claims.py` 一度处于 D 状态，12 秒后已恢复，读计数持续上升，未干预进程。
- 三机控制器和汇总仍在运行。复用 X5 通道执行 `sampling_follow.py --send --once` 与本地 `--once` 校验，返回 0。无新完成项。原版与新版的历史实测 CSV 保持原值，未改运行时、准入上限或正式分支。

### Stage 2 第 56/10 轮，12 月 17 日重新配对与 1.4B v2

用户已解除本窗口轮次上限，明确授权 A11、换卡重建 AR、1.4B v2 两方法与 Raven B=16 补齐。原版本保留。开发起点 loopspec-test `6d78a0a29`。

1. 目的。摆脱 A12/A13 阻塞，利用 A10 与 A11 全部符合条件的原生 A100，重建可复核的独立配对。
2. 步骤。核实 A11 身份和进程，核验双版本导入与草稿 SHA256。复用原输入，原卡旧调度交接后，独立目录按组原子绑定物理 UUID。每组先取得该卡 AR 后执行目标方法。
3. 范围。仅实验目录 `bench.py` 的可选草稿入口、新增 `paper_repair*.py`、相应单测、轻量汇总与记录。沿用 safety.inventory、dispatch.lease、sampling_guard.protect、bench.server 和 report.reduce_rows，运行时不改。
4. 验收。2.6B Greedy 7 组、Sampling 9 组（A12 实际 7 组，加 MT-Bench、BBH），Raven Sampling 2 组、1.4B v2 双模式 30 组。整批及独立尾批均以本机本卡 AR 为分母，导出版本 SHA、输入哈希、吞吐、接受长度及原始计数。A10 4–7 无原有 1.4B AR。
5. 风险。防止旧队列竞争、空卡误判、重跑已结算请求、断点换卡、跨权重或跨时钟拼接。≤4 MiB、0%、无 compute apps、pmon 明确为空，外来竞争仅退出自己的服务，隔离可疑请求。新队列保留 0.88。
6. 验证。ruff、compileall、unittest、diff 检查，本地提交推送后只经 X5 在独立运维目录 pull。核对冻结版本、共享 NFS、模型与导出文件、进程/内存/端口。实机核对首个请求与同卡闭环，后台持续结算和发布。

- 现场。X5 长连接复用，A11 经同一跳板进入 ruoxi07 会话。核实指定进程 1348986 的 UID、PPID=1、2026-11-12 05:32:08 UTC、启动 tick 476309243、脚本 /dataset/ruoxi07/akv-work/pipeline/retriever.py 和 8 个设备的唯一计算占用后，用 pidfd 仅对该身份发送 TERM，返回 0，已退出。CPU 进程 2403037 仍在。北京时间 14:26:16 八卡均为 0 MiB、0%，两种进程检查均空。初次未加载既有 CUDA 兼容库的裸导入有驱动版本告警，按 A10 原始运行环境复核，不变更系统。

- 56/10 本地 ruff format 返回 0，ruff check 因 paper_repair.py 多余 OPS 导入返回 1。尚未提交或运行候选。
- 57/10 延续上面六项计划，移除未用导入，重验静态检查、CPU 单测与实机准入。A11 使用 A10 既有 compat 和 cu13 后 cuDriverGetVersion 返回 13000，两套冻结检出均为 loopspec-test。两个 onpolicy100k 权重实测 SHA256 与用户指定值相符。
- 57/10 本地 uvx --offline ruff format、ruff check --isolated --select F,E9、compileall、git diff --check、uv run --offline --no-project --with torch python -m unittest 均返回 0，103 项中 102 通过，1 项参考环境限定。待正式主机核验。

- 57/10 上线。提交 `0ae29295a8d13fea583fa16f07ad7cb0283e6409` 在共享运维检出 `/homes/ruoxi07/repo/sglang-fg-01a26ffa-repair` 经 git pull --ff-only 同步，返回 0。A12 首次远端测试因稀疏检出未包含 nucleus_audit.py 返回 1，用 Git 展开原文件后在 CPU 环境 CHECK_REFERENCE=1 运行 test_bench、test_paper_repair、test_sampling_guard 全部 20 项通过。A10/A11 的 certify 均返回 0，f4df24412 和 38ef3afe0 的 sglang.__file__ 分别位于 sglang-fg-01a26ffa-paper/python 与 sglang-fg-01a26ffa-sampling-pre/python，venv 同项目既有版本。A11 复用同一 X5 主连接，新会话 30097。A10 4–7 和 A11 0–7 四项判空后上线，A10 0–3、A12、A13 外部进程均未动。
- `paper_repair.py handoff` 返回 0，仅为旧队列添加防重复派工的控制标记（4 个原组和 7 个 v2 Greedy 的 locks/*/repair-hold，38ef3afe0 的 pause），未改旧结果。新任务目录为 `/homes/ruoxi07/local/lcs/data_for_paper/paired-20261217`，控制器日志 `pmon-a10-4MiB-1797489392.log`、`pmon-a11-4MiB-1797489405.log`。A11 首次启动触发 unclean ops checkout 拒绝，重新核对同一 SHA、分支、状态与 origin 干净后正常启动。控制器 A10 3867958、A11 341455，汇总 3867959。14:39 首轮 12 个 AR 均有 GPU 服务，Raven HumanEval B=16 整批 AR 于 A11 4 号卡完成，切换时准入短暂阻拦，复查放行后同卡跳过已完成 AR。

### 58/10 同卡结果汇总与发布

1. 目的。将新测结果与存档并列展示，跟踪 120 组、重测与 v2 的实际结算。
2. 步骤。读 NFS 配对凭据，复核原输入、计数、同卡分母与版本，分段发布，完整组再计入覆盖。
3. 范围。仅新增 paper_repair_follow.py、测试、独立摘要 CSV 和报告，复用 paper_follow.py 的分支防护。保持在线控制器运维版本固定。
4. 验收。48 个绑定状态、238 个预期方法分段，整批尾批独立。原 108 组起算，新增结算不重复计数，严格隔离旧版和补测。
5. 风险。阻止新旧卡合并、伪造空缺倍率、错读旧版 1.4B 权重和回退已完成点。
6. 验证。ruff、compileall、unittest、git diff --check，独立报表检出复核 NFS 首批及 Git 轻量文件哈希，稳定后持续发布。

- 58/10 本地 ruff F,E9、compileall、git diff --check 均通过，unittest 107 项返回 0（106 通过，1 项参考环境限定）。X5 复用 A12 已有通道读取 NFS 前 6 段，按同卡 AR、计数、输入哈希核验返回 0。补充异构字段测试 csv_text([{"a":1},{"a":2,"b":4}]) 返回 1，首行缺少后续独有字段时 DictWriter 拒绝。未部署该候选。
- 59/10 沿用上述六项计划，CSV 字段顺序遵循 report.csv_file 的全行并集，补异构列单测并复验现场数据，其他行为不变。

- 59/10 本地离线 ruff、compileall、git diff --check、unittest 108 项返回 0（107 通过，1 项参考环境限定），现场 CSV 6 段复核通过。A11-4 Raven HumanEval B=16 Sampling 整批 LCS 1178.76 tok/s，独立同卡 AR 499.84 tok/s，尾批仍待核。A10-6 MT-Bench Sampling 新 AR 已有同卡双轮记录。

- A10/A11 配对快照。12 月 17 日 14:47:52 北京时间，新增配对队列完成 0/48 组、6/238 个方法分段，12 组持锁、0 组等待原卡、36 组待领、0 组失败。主表累计结算 108/120 组。完整同卡 Sampling 配对 57/75，含 LCS 50/60、2.6B v2 LCSH 7/15。2.6B v2 LCSH 共 15/30，1.4B v2 Pure DFlash2 0/30、LCSH 0/30。
- 59/10 发布提交 `93276c4d78520b6ec9f3a8e8985822a16dbbc3f4`。A12 独立检出 sglang-fg-01a26ffa-repair-report 经 git pull --ff-only 返回 0，与 38ef3afe0 的 python/sglang 一致。CPU 的 CHECK_REFERENCE=1 首次 unittest 因稀疏检出未含 nucleus_audit.py 返回 1，Git 展开同 SHA 的 speculative 目录后 test_paper_repair_follow、test_paper_repair、test_bench、test_sampling_guard 25/25 通过。--send --once 与 --initial --once 返回 0。NFS 实时配对目录的 reports/current 存放经核验的 Git 报告快照，原始 JSON、paired-status.csv、paired-summary.csv 与实时 RESULTS.md 在该配对目录持续产出。

- A10/A11 配对快照。12 月 17 日 14:49:03 北京时间，新增配对队列完成 0/48 组、8/238 个方法分段，12 组持锁、0 组等待原卡、36 组待领、0 组失败。主表累计结算 108/120 组。完整同卡 Sampling 配对 57/75，含 LCS 50/60、2.6B v2 LCSH 7/15。2.6B v2 LCSH 共 15/30，1.4B v2 Pure DFlash2 0/30、LCSH 0/30。

- A10/A11 配对快照。12 月 17 日 14:50:33 北京时间，新增配对队列完成 0/48 组、10/238 个方法分段，12 组持锁、0 组等待原卡、36 组待领、0 组失败。主表累计结算 108/120 组。完整同卡 Sampling 配对 57/75，含 LCS 50/60、2.6B v2 LCSH 7/15。2.6B v2 LCSH 共 15/30，1.4B v2 Pure DFlash2 0/30、LCSH 0/30。

### 60/10 让 NFS 报告自动跟随已核验的 Git 快照

1. 目的。12 卡任务运行期间让 NFS 的 record.md、完整报告和已发布 CSV 同步，保留独立实时表及原始结果。
2. 步骤。独立 CPU 检出只取 origin 的 loopspec-test，按祖先关系和明确文件清单读取已提交报告，核对原始结果、上次快照与同卡倍率，再原子更新 reports/current。
3. 范围。paper_repair_archive.py、test_paper_repair_archive.py 和实验记录。保持控制器、两个运行时、旧存档和已有绑定不变。
4. 验收。25 个文件与同 SHA Git 内容相同，A10/A11/A12/A13 上 SHA256SUMS 一致。未结够分段不可放行，归档追上最后一组后退出。
5. 风险。Git 落后、网络错误、非预期文件、分支变化、同卡或原始数据不符时保留上一快照，拒绝回退。
6. 验证。离线 ruff、compileall、unittest、git diff --check，A12 隔离检出 CPU 复核实际结果并用四台主机 sha256sum 交叉验证。首份 374396063 快照的 SHA256SUMS 哈希为 1e022f0baf9d667f0ce2add31fcd7ebf7ce375e5413f97ce18ac07ff12348722。

- 60/10 ruff、compileall、git diff --check 返回 0。unittest 返回 1，111 项中 1 项 macOS 临时目录 /var 与 /private/var 的绝对路径比较失败，1 项限参考环境。编辑 record.md 时本地发布器按预期拒绝并发写，NFS 原始数据、控制器与实时汇总继续运行。
- 61/10 沿用六项计划，仅校正单测两端的临时目录真实路径解析，重新验证合成与实机核对。

- 61/10 本地离线 ruff、compileall、git diff --check 及 111 项 unittest 返回 0，110 通过，1 项限参考环境。现场已有 12 个方法分段通过输入、计数、同卡及历史记录交叉核验，12 个组持锁，失败为 0。

- 61/10 上线提交 `79626a3ca6bb76d3142658f4c6c4193055c37c5e`，A12 独立 CPU 检出 git pull --ff-only 与 git diff --quiet 38ef3afe0 -- python/sglang 返回 0。CHECK_REFERENCE=1 的 test_paper_repair_archive、test_paper_repair_follow、test_paper_repair、test_bench、test_sampling_guard 共 28 项全通过。单次快照及四机 sha256sum -c 返回 0，25 文件的 SHA256SUMS 在本地与四机均为 48be4cd5b488a098c1303cfb5a6c63834124ed7d1f927bfb8af6061746ffd440。A12 CPU 归档进程 3165241 每 180 秒核查，日志 report-mirror-1797490470.log。Git 轻量报表经 X5 复用通道每 45 秒检查数据变化，NFS 实测汇总每 15 秒更新。
- Raven-Llama-3.2 B=16 Sampling 在 A11-3 MATH-500 的 496 条整批 LCS 为 1073.61 tok/s，同卡 AR 为 459.59 tok/s。A11-4 HumanEval 的 160 条整批已收齐含 AR 的五个方法，进入尾批。均维持 0.88。仅补测目录计入新增结果，f4df24412 失败与 38ef3afe0 无尾批 AR 的记录仍如实保留。

- A10/A11 配对快照。12 月 17 日 14:55:06 北京时间，新增配对队列完成 0/48 组、13/238 个方法分段，12 组持锁、0 组等待原卡、36 组待领、0 组失败。主表累计结算 108/120 组。完整同卡 Sampling 配对 57/75，含 LCS 50/60、2.6B v2 LCSH 7/15。2.6B v2 LCSH 共 15/30，1.4B v2 Pure DFlash2 0/30、LCSH 0/30。

- A10/A11 配对快照。12 月 17 日 14:55:51 北京时间，新增配对队列完成 0/48 组、14/238 个方法分段，12 组持锁、0 组等待原卡、36 组待领、0 组失败。主表累计结算 108/120 组。完整同卡 Sampling 配对 57/75，含 LCS 50/60、2.6B v2 LCSH 7/15。2.6B v2 LCSH 共 15/30，1.4B v2 Pure DFlash2 0/30、LCSH 0/30。

- A10/A11 配对快照。12 月 17 日 14:56:36 北京时间，新增配对队列完成 1/48 组、15/238 个方法分段，12 组持锁、0 组等待原卡、35 组待领、0 组失败。主表累计结算 108/120 组。完整同卡 Sampling 配对 57/75，含 LCS 50/60、2.6B v2 LCSH 7/15。2.6B v2 LCSH 共 16/30，1.4B v2 Pure DFlash2 0/30、LCSH 0/30。

- A10/A11 配对快照。12 月 17 日 14:57:21 北京时间，新增配对队列完成 1/48 组、18/238 个方法分段，12 组持锁、0 组等待原卡、35 组待领、0 组失败。主表累计结算 108/120 组。完整同卡 Sampling 配对 59/75，含 LCS 52/60、2.6B v2 LCSH 7/15。2.6B v2 LCSH 共 16/30，1.4B v2 Pure DFlash2 0/30、LCSH 0/30。

- A10/A11 配对快照。12 月 17 日 14:59:36 北京时间，新增配对队列完成 1/48 组、20/238 个方法分段，11 组持锁、1 组等待原卡、35 组待领、0 组失败。主表累计结算 108/120 组。完整同卡 Sampling 配对 60/75，含 LCS 53/60、2.6B v2 LCSH 7/15。2.6B v2 LCSH 共 16/30，1.4B v2 Pure DFlash2 0/30、LCSH 0/30。

- A10/A11 配对快照。12 月 17 日 15:00:21 北京时间，新增配对队列完成 1/48 组、20/238 个方法分段，12 组持锁、0 组等待原卡、35 组待领、0 组失败。主表累计结算 108/120 组。完整同卡 Sampling 配对 60/75，含 LCS 53/60、2.6B v2 LCSH 7/15。2.6B v2 LCSH 共 16/30，1.4B v2 Pure DFlash2 0/30、LCSH 0/30。

- A10/A11 配对快照。12 月 17 日 15:01:06 北京时间，新增配对队列完成 1/48 组、21/238 个方法分段，12 组持锁、0 组等待原卡、35 组待领、0 组失败。主表累计结算 108/120 组。完整同卡 Sampling 配对 60/75，含 LCS 53/60、2.6B v2 LCSH 7/15。2.6B v2 LCSH 共 16/30，1.4B v2 Pure DFlash2 0/30、LCSH 0/30。

- A10/A11 配对快照。12 月 17 日 15:01:51 北京时间，新增配对队列完成 1/48 组、23/238 个方法分段，12 组持锁、0 组等待原卡、35 组待领、0 组失败。主表累计结算 108/120 组。完整同卡 Sampling 配对 60/75，含 LCS 53/60、2.6B v2 LCSH 7/15。2.6B v2 LCSH 共 16/30，1.4B v2 Pure DFlash2 0/30、LCSH 0/30。

- A10/A11 配对快照。12 月 17 日 15:02:36 北京时间，新增配对队列完成 1/48 组、25/238 个方法分段，12 组持锁、0 组等待原卡、35 组待领、0 组失败。主表累计结算 108/120 组。完整同卡 Sampling 配对 60/75，含 LCS 53/60、2.6B v2 LCSH 7/15。2.6B v2 LCSH 共 16/30，1.4B v2 Pure DFlash2 0/30、LCSH 0/30。

- A10/A11 配对快照。12 月 17 日 15:03:21 北京时间，新增配对队列完成 2/48 组、27/238 个方法分段，12 组持锁、0 组等待原卡、34 组待领、0 组失败。主表累计结算 108/120 组。完整同卡 Sampling 配对 61/75，含 LCS 53/60、2.6B v2 LCSH 8/15。2.6B v2 LCSH 共 17/30，1.4B v2 Pure DFlash2 0/30、LCSH 0/30。

- A10/A11 配对快照。12 月 17 日 15:04:06 北京时间，新增配对队列完成 2/48 组、28/238 个方法分段，12 组持锁、0 组等待原卡、34 组待领、0 组失败。主表累计结算 108/120 组。完整同卡 Sampling 配对 61/75，含 LCS 53/60、2.6B v2 LCSH 8/15。2.6B v2 LCSH 共 17/30，1.4B v2 Pure DFlash2 0/30、LCSH 0/30。

- A10/A11 配对快照。12 月 17 日 15:04:51 北京时间，新增配对队列完成 3/48 组、30/238 个方法分段，12 组持锁、0 组等待原卡、33 组待领、0 组失败。主表累计结算 109/120 组。完整同卡 Sampling 配对 62/75，含 LCS 54/60、2.6B v2 LCSH 8/15。2.6B v2 LCSH 共 17/30，1.4B v2 Pure DFlash2 0/30、LCSH 0/30。

- A10/A11 配对快照。12 月 17 日 15:06:21 北京时间，新增配对队列完成 3/48 组、32/238 个方法分段，10 组持锁、2 组等待原卡、33 组待领、0 组失败。主表累计结算 109/120 组。完整同卡 Sampling 配对 62/75，含 LCS 54/60、2.6B v2 LCSH 8/15。2.6B v2 LCSH 共 17/30，1.4B v2 Pure DFlash2 0/30、LCSH 0/30。

- A10/A11 配对快照。12 月 17 日 15:07:07 北京时间，新增配对队列完成 3/48 组、33/238 个方法分段，12 组持锁、0 组等待原卡、33 组待领、0 组失败。主表累计结算 109/120 组。完整同卡 Sampling 配对 62/75，含 LCS 54/60、2.6B v2 LCSH 8/15。2.6B v2 LCSH 共 17/30，1.4B v2 Pure DFlash2 0/30、LCSH 0/30。

- A10/A11 配对快照。12 月 17 日 15:07:52 北京时间，新增配对队列完成 3/48 组、34/238 个方法分段，11 组持锁、1 组等待原卡、33 组待领、0 组失败。主表累计结算 109/120 组。完整同卡 Sampling 配对 62/75，含 LCS 54/60、2.6B v2 LCSH 8/15。2.6B v2 LCSH 共 17/30，1.4B v2 Pure DFlash2 0/30、LCSH 0/30。

- A10/A11 配对快照。12 月 17 日 15:08:37 北京时间，新增配对队列完成 3/48 组、35/238 个方法分段，12 组持锁、0 组等待原卡、33 组待领、0 组失败。主表累计结算 109/120 组。完整同卡 Sampling 配对 63/75，含 LCS 55/60、2.6B v2 LCSH 8/15。2.6B v2 LCSH 共 17/30，1.4B v2 Pure DFlash2 0/30、LCSH 0/30。

- A10/A11 配对快照。12 月 17 日 15:09:22 北京时间，新增配对队列完成 3/48 组、36/238 个方法分段，12 组持锁、0 组等待原卡、33 组待领、0 组失败。主表累计结算 109/120 组。完整同卡 Sampling 配对 63/75，含 LCS 55/60、2.6B v2 LCSH 8/15。2.6B v2 LCSH 共 17/30，1.4B v2 Pure DFlash2 0/30、LCSH 0/30。

### 62/10 报表读取时的 NFS 可见性

1. 目的。15:09 Raven MATH-500 结算时，A10 实时汇总与 A12 推送同时观察到 incomplete settlement，实时汇总 15 秒后通过，单次失败使 Git 发送器退出。保持采集连续。
2. 步骤。发送端遇结算分段短暂不齐或文件暂不可见时有限次重读全部快照，记录原因，始终要求完整证据。持续失败仍报错，校验失败不降级。
3. 范围。只修改 paper_repair_follow.py、test_paper_repair_follow.py 和记录。GPU 控制器、原始结果及汇总口径不变。
4. 验收。模拟暂时缺失可恢复，持续不齐、绑定错误、哈希错误不得发布。Raven 两组各 10 段，单组仅一个 UUID。
5. 风险。避免长期吞错、重复提交或读取尚未完成的证据。四机已核验四个 done.json 与逐段 result.json 完全相同，合计哈希 e7a8faddb4bd554a66c89c501d186822472dfb15a14280bf0e81d0657aa67bed。
6. 验证。ruff、compileall、unittest、git diff --check，复用独立 CPU 报表检出测试并复核 Git 与 NFS。
- Raven MATH-500 B=16 Sampling 同卡尾批 B=4 的 AR 108.15 tok/s，LCS 496.31 tok/s。HumanEval 同卡尾批分别为 142.39 与 470.49 tok/s。保持两组历史失败和缺尾批 AR 的原始记录，新版按完整同卡分段计入覆盖。
- 62/10 本地 ruff、compileall、git diff --check、unittest 113 项返回 0（112 通过，1 项限参考环境）。实际 NFS 队列 4/48、38/238，12 组持锁，0 失败。整组覆盖 110/120，完整同卡 Sampling 63/75。
- 62/10 发布 `a1a48c4f8b285432d8848e19b6b760723ec7fc58`，A12 报告检出 git pull --ff-only、git diff --quiet 38ef3afe0 -- python/sglang 返回 0。CPU CHECK_REFERENCE=1 运行 test_paper_repair_archive、test_paper_repair_follow、test_paper_repair、test_bench、test_sampling_guard 共 30 项全部通过，--send --once 本地跨端复核返回 0。15:12 已有 40/238 分段。50 份当前 preflight 核验通过，49 份显存为 0 MiB，1 份为 1 MiB，均为 0% 且 compute-apps 和 pmon 明确空闲。

- A10/A11 配对快照。12 月 17 日 15:12:41 北京时间，新增配对队列完成 5/48 组、40/238 个方法分段，12 组持锁、0 组等待原卡、31 组待领、0 组失败。主表累计结算 110/120 组。完整同卡 Sampling 配对 64/75，含 LCS 55/60、2.6B v2 LCSH 9/15。2.6B v2 LCSH 共 18/30，1.4B v2 Pure DFlash2 0/30、LCSH 0/30。

- A10/A11 配对快照。12 月 17 日 15:13:26 北京时间，新增配对队列完成 5/48 组、41/238 个方法分段，11 组持锁、1 组等待原卡、31 组待领、0 组失败。主表累计结算 110/120 组。完整同卡 Sampling 配对 65/75，含 LCS 56/60、2.6B v2 LCSH 9/15。2.6B v2 LCSH 共 18/30，1.4B v2 Pure DFlash2 0/30、LCSH 0/30。

- A10/A11 配对快照。12 月 17 日 15:14:11 北京时间，新增配对队列完成 5/48 组、44/238 个方法分段，12 组持锁、0 组等待原卡、31 组待领、0 组失败。主表累计结算 110/120 组。完整同卡 Sampling 配对 65/75，含 LCS 56/60、2.6B v2 LCSH 9/15。2.6B v2 LCSH 共 18/30，1.4B v2 Pure DFlash2 0/30、LCSH 0/30。

- A10/A11 配对快照。12 月 17 日 15:15:41 北京时间，新增配对队列完成 5/48 组、45/238 个方法分段，12 组持锁、0 组等待原卡、31 组待领、0 组失败。主表累计结算 110/120 组。完整同卡 Sampling 配对 65/75，含 LCS 56/60、2.6B v2 LCSH 9/15。2.6B v2 LCSH 共 18/30，1.4B v2 Pure DFlash2 0/30、LCSH 0/30。

- A10/A11 配对快照。12 月 17 日 15:16:26 北京时间，新增配对队列完成 5/48 组、46/238 个方法分段，12 组持锁、0 组等待原卡、31 组待领、0 组失败。主表累计结算 110/120 组。完整同卡 Sampling 配对 65/75，含 LCS 56/60、2.6B v2 LCSH 9/15。2.6B v2 LCSH 共 18/30，1.4B v2 Pure DFlash2 0/30、LCSH 0/30。

- A10/A11 配对快照。12 月 17 日 15:17:11 北京时间，新增配对队列完成 5/48 组、47/238 个方法分段，12 组持锁、0 组等待原卡、31 组待领、0 组失败。主表累计结算 110/120 组。完整同卡 Sampling 配对 65/75，含 LCS 56/60、2.6B v2 LCSH 9/15。2.6B v2 LCSH 共 18/30，1.4B v2 Pure DFlash2 0/30、LCSH 0/30。

- A10/A11 配对快照。12 月 17 日 15:17:56 北京时间，新增配对队列完成 6/48 组、50/238 个方法分段，12 组持锁、0 组等待原卡、30 组待领、0 组失败。主表累计结算 111/120 组。完整同卡 Sampling 配对 66/75，含 LCS 56/60、2.6B v2 LCSH 10/15。2.6B v2 LCSH 共 19/30，1.4B v2 Pure DFlash2 0/30、LCSH 0/30。

- A10/A11 配对快照。12 月 17 日 15:20:12 北京时间，新增配对队列完成 6/48 组、52/238 个方法分段，12 组持锁、0 组等待原卡、30 组待领、0 组失败。主表累计结算 111/120 组。完整同卡 Sampling 配对 67/75，含 LCS 57/60、2.6B v2 LCSH 10/15。2.6B v2 LCSH 共 19/30，1.4B v2 Pure DFlash2 0/30、LCSH 0/30。

- A10/A11 配对快照。12 月 17 日 15:20:57 北京时间，新增配对队列完成 6/48 组、53/238 个方法分段，12 组持锁、0 组等待原卡、30 组待领、0 组失败。主表累计结算 111/120 组。完整同卡 Sampling 配对 67/75，含 LCS 57/60、2.6B v2 LCSH 10/15。2.6B v2 LCSH 共 19/30，1.4B v2 Pure DFlash2 0/30、LCSH 0/30。

- A10/A11 配对快照。12 月 17 日 15:22:27 北京时间，新增配对队列完成 7/48 组、54/238 个方法分段，12 组持锁、0 组等待原卡、29 组待领、0 组失败。主表累计结算 111/120 组。完整同卡 Sampling 配对 67/75，含 LCS 57/60、2.6B v2 LCSH 10/15。2.6B v2 LCSH 共 20/30，1.4B v2 Pure DFlash2 0/30、LCSH 0/30。

- A10/A11 配对快照。12 月 17 日 15:23:12 北京时间，新增配对队列完成 7/48 组、56/238 个方法分段，12 组持锁、0 组等待原卡、29 组待领、0 组失败。主表累计结算 111/120 组。完整同卡 Sampling 配对 67/75，含 LCS 57/60、2.6B v2 LCSH 10/15。2.6B v2 LCSH 共 20/30，1.4B v2 Pure DFlash2 0/30、LCSH 0/30。

- A10/A11 配对快照。12 月 17 日 15:23:57 北京时间，新增配对队列完成 8/48 组、58/238 个方法分段，12 组持锁、0 组等待原卡、28 组待领、0 组失败。主表累计结算 111/120 组。完整同卡 Sampling 配对 68/75，含 LCS 57/60、2.6B v2 LCSH 11/15。2.6B v2 LCSH 共 21/30，1.4B v2 Pure DFlash2 0/30、LCSH 0/30。

- A10/A11 配对快照。12 月 17 日 15:24:42 北京时间，新增配对队列完成 8/48 组、60/238 个方法分段，12 组持锁、0 组等待原卡、28 组待领、0 组失败。主表累计结算 111/120 组。完整同卡 Sampling 配对 68/75，含 LCS 57/60、2.6B v2 LCSH 11/15。2.6B v2 LCSH 共 21/30，1.4B v2 Pure DFlash2 0/30、LCSH 0/30。

- A10/A11 配对快照。12 月 17 日 15:25:27 北京时间，新增配对队列完成 9/48 组、61/238 个方法分段，12 组持锁、0 组等待原卡、27 组待领、0 组失败。主表累计结算 112/120 组。完整同卡 Sampling 配对 68/75，含 LCS 57/60、2.6B v2 LCSH 11/15。2.6B v2 LCSH 共 22/30，1.4B v2 Pure DFlash2 0/30、LCSH 0/30。

- A10/A11 配对快照。12 月 17 日 15:26:12 北京时间，新增配对队列完成 11/48 组、65/238 个方法分段，11 组持锁、1 组等待原卡、25 组待领、0 组失败。主表累计结算 113/120 组。完整同卡 Sampling 配对 70/75，含 LCS 58/60、2.6B v2 LCSH 12/15。2.6B v2 LCSH 共 24/30，1.4B v2 Pure DFlash2 0/30、LCSH 0/30。

- A10/A11 配对快照。12 月 17 日 15:26:58 北京时间，新增配对队列完成 11/48 组、66/238 个方法分段，12 组持锁、0 组等待原卡、25 组待领、0 组失败。主表累计结算 113/120 组。完整同卡 Sampling 配对 70/75，含 LCS 58/60、2.6B v2 LCSH 12/15。2.6B v2 LCSH 共 24/30，1.4B v2 Pure DFlash2 0/30、LCSH 0/30。

- A10/A11 配对快照。12 月 17 日 15:28:28 北京时间，新增配对队列完成 11/48 组、67/238 个方法分段，12 组持锁、0 组等待原卡、25 组待领、0 组失败。主表累计结算 113/120 组。完整同卡 Sampling 配对 70/75，含 LCS 58/60、2.6B v2 LCSH 12/15。2.6B v2 LCSH 共 24/30，1.4B v2 Pure DFlash2 0/30、LCSH 0/30。

- A10/A11 配对快照。12 月 17 日 15:29:13 北京时间，新增配对队列完成 11/48 组、68/238 个方法分段，12 组持锁、0 组等待原卡、25 组待领、0 组失败。主表累计结算 113/120 组。完整同卡 Sampling 配对 70/75，含 LCS 58/60、2.6B v2 LCSH 12/15。2.6B v2 LCSH 共 24/30，1.4B v2 Pure DFlash2 0/30、LCSH 0/30。

- A10/A11 配对快照。12 月 17 日 15:30:43 北京时间，新增配对队列完成 11/48 组、69/238 个方法分段，12 组持锁、0 组等待原卡、25 组待领、0 组失败。主表累计结算 113/120 组。完整同卡 Sampling 配对 70/75，含 LCS 58/60、2.6B v2 LCSH 12/15。2.6B v2 LCSH 共 24/30，1.4B v2 Pure DFlash2 0/30、LCSH 0/30。

- A10/A11 配对快照。12 月 17 日 15:31:28 北京时间，新增配对队列完成 11/48 组、70/238 个方法分段，12 组持锁、0 组等待原卡、25 组待领、0 组失败。主表累计结算 113/120 组。完整同卡 Sampling 配对 70/75，含 LCS 58/60、2.6B v2 LCSH 12/15。2.6B v2 LCSH 共 24/30，1.4B v2 Pure DFlash2 0/30、LCSH 0/30。

- A10/A11 配对快照。12 月 17 日 15:32:58 北京时间，新增配对队列完成 11/48 组、71/238 个方法分段，12 组持锁、0 组等待原卡、25 组待领、0 组失败。主表累计结算 113/120 组。完整同卡 Sampling 配对 70/75，含 LCS 58/60、2.6B v2 LCSH 12/15。2.6B v2 LCSH 共 24/30，1.4B v2 Pure DFlash2 0/30、LCSH 0/30。

- A10/A11 配对快照。12 月 17 日 15:33:44 北京时间，新增配对队列完成 11/48 组、72/238 个方法分段，12 组持锁、0 组等待原卡、25 组待领、0 组失败。主表累计结算 113/120 组。完整同卡 Sampling 配对 70/75，含 LCS 58/60、2.6B v2 LCSH 12/15。2.6B v2 LCSH 共 24/30，1.4B v2 Pure DFlash2 0/30、LCSH 0/30。

- A10/A11 配对快照。12 月 17 日 15:35:14 北京时间，新增配对队列完成 11/48 组、73/238 个方法分段，12 组持锁、0 组等待原卡、25 组待领、0 组失败。主表累计结算 113/120 组。完整同卡 Sampling 配对 70/75，含 LCS 58/60、2.6B v2 LCSH 12/15。2.6B v2 LCSH 共 24/30，1.4B v2 Pure DFlash2 0/30、LCSH 0/30。

- A10/A11 配对快照。12 月 17 日 15:35:59 北京时间，新增配对队列完成 11/48 组、74/238 个方法分段，12 组持锁、0 组等待原卡、25 组待领、0 组失败。主表累计结算 113/120 组。完整同卡 Sampling 配对 70/75，含 LCS 58/60、2.6B v2 LCSH 12/15。2.6B v2 LCSH 共 24/30，1.4B v2 Pure DFlash2 0/30、LCSH 0/30。

- A10/A11 配对快照。12 月 17 日 15:36:44 北京时间，新增配对队列完成 11/48 组、75/238 个方法分段，12 组持锁、0 组等待原卡、25 组待领、0 组失败。主表累计结算 113/120 组。完整同卡 Sampling 配对 70/75，含 LCS 58/60、2.6B v2 LCSH 12/15。2.6B v2 LCSH 共 24/30，1.4B v2 Pure DFlash2 0/30、LCSH 0/30。

- A10/A11 配对快照。12 月 17 日 15:37:29 北京时间，新增配对队列完成 11/48 组、76/238 个方法分段，12 组持锁、0 组等待原卡、25 组待领、0 组失败。主表累计结算 113/120 组。完整同卡 Sampling 配对 70/75，含 LCS 58/60、2.6B v2 LCSH 12/15。2.6B v2 LCSH 共 24/30，1.4B v2 Pure DFlash2 0/30、LCSH 0/30。

- A10/A11 配对快照。12 月 17 日 15:38:59 北京时间，新增配对队列完成 11/48 组、77/238 个方法分段，12 组持锁、0 组等待原卡、25 组待领、0 组失败。主表累计结算 113/120 组。完整同卡 Sampling 配对 70/75，含 LCS 58/60、2.6B v2 LCSH 12/15。2.6B v2 LCSH 共 24/30，1.4B v2 Pure DFlash2 0/30、LCSH 0/30。

- A10/A11 配对快照。12 月 17 日 15:39:45 北京时间，新增配对队列完成 11/48 组、78/238 个方法分段，11 组持锁、1 组等待原卡、25 组待领、0 组失败。主表累计结算 113/120 组。完整同卡 Sampling 配对 70/75，含 LCS 58/60、2.6B v2 LCSH 12/15。2.6B v2 LCSH 共 24/30，1.4B v2 Pure DFlash2 0/30、LCSH 0/30。

- A10/A11 配对快照。12 月 17 日 15:40:30 北京时间，新增配对队列完成 11/48 组、79/238 个方法分段，12 组持锁、0 组等待原卡、25 组待领、0 组失败。主表累计结算 113/120 组。完整同卡 Sampling 配对 70/75，含 LCS 58/60、2.6B v2 LCSH 12/15。2.6B v2 LCSH 共 24/30，1.4B v2 Pure DFlash2 0/30、LCSH 0/30。

- A10/A11 配对快照。12 月 17 日 15:42:00 北京时间，新增配对队列完成 11/48 组、81/238 个方法分段，12 组持锁、0 组等待原卡、25 组待领、0 组失败。主表累计结算 113/120 组。完整同卡 Sampling 配对 70/75，含 LCS 58/60、2.6B v2 LCSH 12/15。2.6B v2 LCSH 共 24/30，1.4B v2 Pure DFlash2 0/30、LCSH 0/30。

- A10/A11 配对快照。12 月 17 日 15:42:45 北京时间，新增配对队列完成 11/48 组、84/238 个方法分段，12 组持锁、0 组等待原卡、25 组待领、0 组失败。主表累计结算 113/120 组。完整同卡 Sampling 配对 70/75，含 LCS 58/60、2.6B v2 LCSH 12/15。2.6B v2 LCSH 共 24/30，1.4B v2 Pure DFlash2 0/30、LCSH 0/30。

- A10/A11 配对快照。12 月 17 日 15:43:30 北京时间，新增配对队列完成 11/48 组、86/238 个方法分段，12 组持锁、0 组等待原卡、25 组待领、0 组失败。主表累计结算 113/120 组。完整同卡 Sampling 配对 70/75，含 LCS 58/60、2.6B v2 LCSH 12/15。2.6B v2 LCSH 共 24/30，1.4B v2 Pure DFlash2 0/30、LCSH 0/30。

- A10/A11 配对快照。12 月 17 日 15:45:00 北京时间，新增配对队列完成 11/48 组、88/238 个方法分段，12 组持锁、0 组等待原卡、25 组待领、0 组失败。主表累计结算 113/120 组。完整同卡 Sampling 配对 70/75，含 LCS 58/60、2.6B v2 LCSH 12/15。2.6B v2 LCSH 共 24/30，1.4B v2 Pure DFlash2 0/30、LCSH 0/30。

- A10/A11 配对快照。12 月 17 日 15:45:46 北京时间，新增配对队列完成 11/48 组、90/238 个方法分段，12 组持锁、0 组等待原卡、25 组待领、0 组失败。主表累计结算 113/120 组。完整同卡 Sampling 配对 70/75，含 LCS 58/60、2.6B v2 LCSH 12/15。2.6B v2 LCSH 共 24/30，1.4B v2 Pure DFlash2 1/30、LCSH 0/30。

- A10/A11 配对快照。12 月 17 日 15:46:31 北京时间，新增配对队列完成 11/48 组、92/238 个方法分段，12 组持锁、0 组等待原卡、25 组待领、0 组失败。主表累计结算 113/120 组。完整同卡 Sampling 配对 71/75，含 LCS 59/60、2.6B v2 LCSH 12/15。2.6B v2 LCSH 共 24/30，1.4B v2 Pure DFlash2 1/30、LCSH 0/30。

- A10/A11 配对快照。12 月 17 日 15:48:01 北京时间，新增配对队列完成 11/48 组、94/238 个方法分段，12 组持锁、0 组等待原卡、25 组待领、0 组失败。主表累计结算 113/120 组。完整同卡 Sampling 配对 71/75，含 LCS 59/60、2.6B v2 LCSH 12/15。2.6B v2 LCSH 共 24/30，1.4B v2 Pure DFlash2 1/30、LCSH 0/30。

- A10/A11 配对快照。12 月 17 日 15:50:16 北京时间，新增配对队列完成 11/48 组、95/238 个方法分段，12 组持锁、0 组等待原卡、25 组待领、0 组失败。主表累计结算 113/120 组。完整同卡 Sampling 配对 71/75，含 LCS 59/60、2.6B v2 LCSH 12/15。2.6B v2 LCSH 共 24/30，1.4B v2 Pure DFlash2 1/30、LCSH 0/30。

- A10/A11 配对快照。12 月 17 日 15:51:02 北京时间，新增配对队列完成 12/48 组、97/238 个方法分段，11 组持锁、0 组等待原卡、25 组待领、0 组失败。主表累计结算 113/120 组。完整同卡 Sampling 配对 71/75，含 LCS 59/60、2.6B v2 LCSH 12/15。2.6B v2 LCSH 共 24/30，1.4B v2 Pure DFlash2 1/30、LCSH 1/30。

- A10/A11 配对快照。12 月 17 日 15:51:47 北京时间，新增配对队列完成 12/48 组、98/238 个方法分段，12 组持锁、0 组等待原卡、24 组待领、0 组失败。主表累计结算 113/120 组。完整同卡 Sampling 配对 71/75，含 LCS 59/60、2.6B v2 LCSH 12/15。2.6B v2 LCSH 共 24/30，1.4B v2 Pure DFlash2 1/30、LCSH 1/30。

- A10/A11 配对快照。12 月 17 日 15:52:32 北京时间，新增配对队列完成 12/48 组、99/238 个方法分段，12 组持锁、0 组等待原卡、24 组待领、0 组失败。主表累计结算 113/120 组。完整同卡 Sampling 配对 71/75，含 LCS 59/60、2.6B v2 LCSH 12/15。2.6B v2 LCSH 共 24/30，1.4B v2 Pure DFlash2 1/30、LCSH 1/30。

- A10/A11 配对快照。12 月 17 日 15:53:17 北京时间，新增配对队列完成 13/48 组、100/238 个方法分段，11 组持锁、0 组等待原卡、24 组待领、0 组失败。主表累计结算 114/120 组。完整同卡 Sampling 配对 72/75，含 LCS 59/60、2.6B v2 LCSH 13/15。2.6B v2 LCSH 共 25/30，1.4B v2 Pure DFlash2 1/30、LCSH 1/30。

- A10/A11 配对快照。12 月 17 日 15:54:02 北京时间，新增配对队列完成 13/48 组、101/238 个方法分段，12 组持锁、0 组等待原卡、23 组待领、0 组失败。主表累计结算 114/120 组。完整同卡 Sampling 配对 72/75，含 LCS 59/60、2.6B v2 LCSH 13/15。2.6B v2 LCSH 共 25/30，1.4B v2 Pure DFlash2 1/30、LCSH 1/30。

- A10/A11 配对快照。12 月 17 日 15:55:32 北京时间，新增配对队列完成 14/48 组、102/238 个方法分段，12 组持锁、0 组等待原卡、22 组待领、0 组失败。主表累计结算 115/120 组。完整同卡 Sampling 配对 72/75，含 LCS 59/60、2.6B v2 LCSH 13/15。2.6B v2 LCSH 共 26/30，1.4B v2 Pure DFlash2 1/30、LCSH 1/30。

- A10/A11 配对快照。12 月 17 日 15:56:18 北京时间，新增配对队列完成 14/48 组、103/238 个方法分段，12 组持锁、0 组等待原卡、22 组待领、0 组失败。主表累计结算 115/120 组。完整同卡 Sampling 配对 72/75，含 LCS 59/60、2.6B v2 LCSH 13/15。2.6B v2 LCSH 共 26/30，1.4B v2 Pure DFlash2 1/30、LCSH 1/30。

- A10/A11 配对快照。12 月 17 日 16:00:03 北京时间，新增配对队列完成 14/48 组、105/238 个方法分段，12 组持锁、0 组等待原卡、22 组待领、0 组失败。主表累计结算 115/120 组。完整同卡 Sampling 配对 72/75，含 LCS 59/60、2.6B v2 LCSH 13/15。2.6B v2 LCSH 共 26/30，1.4B v2 Pure DFlash2 1/30、LCSH 1/30。

- A10/A11 配对快照。12 月 17 日 16:01:34 北京时间，新增配对队列完成 14/48 组、106/238 个方法分段，12 组持锁、0 组等待原卡、22 组待领、0 组失败。主表累计结算 115/120 组。完整同卡 Sampling 配对 72/75，含 LCS 59/60、2.6B v2 LCSH 13/15。2.6B v2 LCSH 共 26/30，1.4B v2 Pure DFlash2 1/30、LCSH 1/30。

- A10/A11 配对快照。12 月 17 日 16:05:19 北京时间，新增配对队列完成 14/48 组、108/238 个方法分段，12 组持锁、0 组等待原卡、22 组待领、0 组失败。主表累计结算 115/120 组。完整同卡 Sampling 配对 72/75，含 LCS 59/60、2.6B v2 LCSH 13/15。2.6B v2 LCSH 共 26/30，1.4B v2 Pure DFlash2 1/30、LCSH 1/30。

- A10/A11 配对快照。12 月 17 日 16:07:35 北京时间，新增配对队列完成 14/48 组、109/238 个方法分段，12 组持锁、0 组等待原卡、22 组待领、0 组失败。主表累计结算 115/120 组。完整同卡 Sampling 配对 72/75，含 LCS 59/60、2.6B v2 LCSH 13/15。2.6B v2 LCSH 共 26/30，1.4B v2 Pure DFlash2 1/30、LCSH 1/30。

- A10/A11 配对快照。12 月 17 日 16:08:20 北京时间，新增配对队列完成 15/48 组、110/238 个方法分段，12 组持锁、0 组等待原卡、21 组待领、0 组失败。主表累计结算 116/120 组。完整同卡 Sampling 配对 73/75，含 LCS 59/60、2.6B v2 LCSH 14/15。2.6B v2 LCSH 共 27/30，1.4B v2 Pure DFlash2 1/30、LCSH 1/30。

- A10/A11 配对快照。12 月 17 日 16:09:50 北京时间，新增配对队列完成 15/48 组、111/238 个方法分段，12 组持锁、0 组等待原卡、21 组待领、0 组失败。主表累计结算 116/120 组。完整同卡 Sampling 配对 73/75，含 LCS 59/60、2.6B v2 LCSH 14/15。2.6B v2 LCSH 共 27/30，1.4B v2 Pure DFlash2 1/30、LCSH 1/30。

- A10/A11 配对快照。12 月 17 日 16:11:21 北京时间，新增配对队列完成 15/48 组、113/238 个方法分段，12 组持锁、0 组等待原卡、21 组待领、0 组失败。主表累计结算 116/120 组。完整同卡 Sampling 配对 73/75，含 LCS 59/60、2.6B v2 LCSH 14/15。2.6B v2 LCSH 共 27/30，1.4B v2 Pure DFlash2 2/30、LCSH 1/30。

- A10/A11 配对快照。12 月 17 日 16:12:06 北京时间，新增配对队列完成 15/48 组、114/238 个方法分段，12 组持锁、0 组等待原卡、21 组待领、0 组失败。主表累计结算 116/120 组。完整同卡 Sampling 配对 73/75，含 LCS 59/60、2.6B v2 LCSH 14/15。2.6B v2 LCSH 共 27/30，1.4B v2 Pure DFlash2 3/30、LCSH 1/30。

- A10/A11 配对快照。12 月 17 日 16:12:51 北京时间，新增配对队列完成 16/48 组、116/238 个方法分段，12 组持锁、0 组等待原卡、20 组待领、0 组失败。主表累计结算 117/120 组。完整同卡 Sampling 配对 73/75，含 LCS 59/60、2.6B v2 LCSH 14/15。2.6B v2 LCSH 共 28/30，1.4B v2 Pure DFlash2 4/30、LCSH 1/30。

- A10/A11 配对快照。12 月 17 日 16:13:36 北京时间，新增配对队列完成 16/48 组、117/238 个方法分段，12 组持锁、0 组等待原卡、20 组待领、0 组失败。主表累计结算 117/120 组。完整同卡 Sampling 配对 73/75，含 LCS 59/60、2.6B v2 LCSH 14/15。2.6B v2 LCSH 共 28/30，1.4B v2 Pure DFlash2 5/30、LCSH 1/30。

- A10/A11 配对快照。12 月 17 日 16:15:52 北京时间，新增配对队列完成 16/48 组、118/238 个方法分段，12 组持锁、0 组等待原卡、20 组待领、0 组失败。主表累计结算 117/120 组。完整同卡 Sampling 配对 73/75，含 LCS 59/60、2.6B v2 LCSH 14/15。2.6B v2 LCSH 共 28/30，1.4B v2 Pure DFlash2 5/30、LCSH 1/30。

- A10/A11 配对快照。12 月 17 日 16:16:37 北京时间，新增配对队列完成 16/48 组、120/238 个方法分段，12 组持锁、0 组等待原卡、20 组待领、0 组失败。主表累计结算 117/120 组。完整同卡 Sampling 配对 73/75，含 LCS 59/60、2.6B v2 LCSH 14/15。2.6B v2 LCSH 共 28/30，1.4B v2 Pure DFlash2 6/30、LCSH 1/30。

- A10/A11 配对快照。12 月 17 日 16:17:22 北京时间，新增配对队列完成 17/48 组、121/238 个方法分段，12 组持锁、0 组等待原卡、19 组待领、0 组失败。主表累计结算 117/120 组。完整同卡 Sampling 配对 73/75，含 LCS 59/60、2.6B v2 LCSH 14/15。2.6B v2 LCSH 共 28/30，1.4B v2 Pure DFlash2 6/30、LCSH 2/30。

- A10/A11 配对快照。12 月 17 日 16:18:52 北京时间，新增配对队列完成 18/48 组、122/238 个方法分段，12 组持锁、0 组等待原卡、18 组待领、0 组失败。主表累计结算 117/120 组。完整同卡 Sampling 配对 73/75，含 LCS 59/60、2.6B v2 LCSH 14/15。2.6B v2 LCSH 共 28/30，1.4B v2 Pure DFlash2 6/30、LCSH 3/30。

- A10/A11 配对快照。12 月 17 日 16:20:23 北京时间，新增配对队列完成 18/48 组、123/238 个方法分段，12 组持锁、0 组等待原卡、18 组待领、0 组失败。主表累计结算 117/120 组。完整同卡 Sampling 配对 73/75，含 LCS 59/60、2.6B v2 LCSH 14/15。2.6B v2 LCSH 共 28/30，1.4B v2 Pure DFlash2 7/30、LCSH 3/30。

- A10/A11 配对快照。12 月 17 日 16:21:08 北京时间，新增配对队列完成 18/48 组、124/238 个方法分段，12 组持锁、0 组等待原卡、18 组待领、0 组失败。主表累计结算 117/120 组。完整同卡 Sampling 配对 73/75，含 LCS 59/60、2.6B v2 LCSH 14/15。2.6B v2 LCSH 共 28/30，1.4B v2 Pure DFlash2 7/30、LCSH 3/30。

- A10/A11 配对快照。12 月 17 日 16:21:53 北京时间，新增配对队列完成 19/48 组、125/238 个方法分段，11 组持锁、0 组等待原卡、18 组待领、0 组失败。主表累计结算 117/120 组。完整同卡 Sampling 配对 73/75，含 LCS 59/60、2.6B v2 LCSH 14/15。2.6B v2 LCSH 共 28/30，1.4B v2 Pure DFlash2 7/30、LCSH 4/30。

- A10/A11 配对快照。12 月 17 日 16:22:38 北京时间，新增配对队列完成 19/48 组、126/238 个方法分段，12 组持锁、0 组等待原卡、17 组待领、0 组失败。主表累计结算 117/120 组。完整同卡 Sampling 配对 73/75，含 LCS 59/60、2.6B v2 LCSH 14/15。2.6B v2 LCSH 共 28/30，1.4B v2 Pure DFlash2 7/30、LCSH 4/30。

- A10/A11 配对快照。12 月 17 日 16:24:09 北京时间，新增配对队列完成 21/48 组、129/238 个方法分段，11 组持锁、1 组等待原卡、15 组待领、0 组失败。主表累计结算 117/120 组。完整同卡 Sampling 配对 73/75，含 LCS 59/60、2.6B v2 LCSH 14/15。2.6B v2 LCSH 共 28/30，1.4B v2 Pure DFlash2 7/30、LCSH 6/30。

- A10/A11 配对快照。12 月 17 日 16:24:54 北京时间，新增配对队列完成 21/48 组、129/238 个方法分段，16 组持锁、0 组等待原卡、11 组待领、0 组失败。主表累计结算 117/120 组。完整同卡 Sampling 配对 73/75，含 LCS 59/60、2.6B v2 LCSH 14/15。2.6B v2 LCSH 共 28/30，1.4B v2 Pure DFlash2 7/30、LCSH 6/30。

- A10/A11 配对快照。12 月 17 日 16:25:39 北京时间，新增配对队列完成 21/48 组、131/238 个方法分段，16 组持锁、0 组等待原卡、11 组待领、0 组失败。主表累计结算 117/120 组。完整同卡 Sampling 配对 73/75，含 LCS 59/60、2.6B v2 LCSH 14/15。2.6B v2 LCSH 共 28/30，1.4B v2 Pure DFlash2 8/30、LCSH 7/30。

- A10/A11 配对快照。12 月 17 日 16:26:24 北京时间，新增配对队列完成 22/48 组、133/238 个方法分段，16 组持锁、0 组等待原卡、10 组待领、0 组失败。主表累计结算 117/120 组。完整同卡 Sampling 配对 73/75，含 LCS 59/60、2.6B v2 LCSH 14/15。2.6B v2 LCSH 共 28/30，1.4B v2 Pure DFlash2 9/30、LCSH 7/30。

- A10/A11 配对快照。12 月 17 日 16:27:09 北京时间，新增配对队列完成 22/48 组、134/238 个方法分段，16 组持锁、0 组等待原卡、10 组待领、0 组失败。主表累计结算 117/120 组。完整同卡 Sampling 配对 73/75，含 LCS 59/60、2.6B v2 LCSH 14/15。2.6B v2 LCSH 共 28/30，1.4B v2 Pure DFlash2 10/30、LCSH 7/30。

- A10/A11 配对快照。12 月 17 日 16:27:55 北京时间，新增配对队列完成 22/48 组、135/238 个方法分段，16 组持锁、0 组等待原卡、8 组待领、2 组失败。主表累计结算 117/120 组。完整同卡 Sampling 配对 73/75，含 LCS 59/60、2.6B v2 LCSH 14/15。2.6B v2 LCSH 共 28/30，1.4B v2 Pure DFlash2 10/30、LCSH 7/30。

- A10/A11 配对快照。12 月 17 日 16:28:40 北京时间，新增配对队列完成 23/48 组、137/238 个方法分段，15 组持锁、0 组等待原卡、8 组待领、2 组失败。主表累计结算 117/120 组。完整同卡 Sampling 配对 73/75，含 LCS 59/60、2.6B v2 LCSH 14/15。2.6B v2 LCSH 共 28/30，1.4B v2 Pure DFlash2 10/30、LCSH 8/30。

- A10/A11 配对快照。12 月 17 日 16:29:25 北京时间，新增配对队列完成 24/48 组、141/238 个方法分段，16 组持锁、0 组等待原卡、6 组待领、2 组失败。主表累计结算 117/120 组。完整同卡 Sampling 配对 73/75，含 LCS 59/60、2.6B v2 LCSH 14/15。2.6B v2 LCSH 共 28/30，1.4B v2 Pure DFlash2 12/30、LCSH 9/30。

### 63/10 避免本机 HTTP 端口误配

- A10 0–3 于 16:24 用户外部作业自行释放，均以 0 MiB、0%、无 compute apps、pmon 明确空闲进入队列。4/5/6 卡各有一次查询超时，保护进程让卡并原卡续跑，6 号卡隔离 8 条待确认请求。双机已达到 16 组并行。
- A10 0 号卡 Ouro-1.4B MATH-500 B=8 Greedy 和 1 号卡 HumanEval B=2 Sampling 同时选中 56913，前者日志存在 EADDRINUSE，但仍打印 ready。ss 证实两个客户端连接到 260425。两组尚无 result.json。核对 UID、父进程、进程组、SID、脚本路径、绑定 UUID、端口及参数后仅通过 pidfd 向本次两个自有测评 worker 260566 和 259824 发送 SIGINT，退出 -2，释放各自锁。两者保留失败标记，4 和 10 条不合格数据不参与统计。初查 155 个 launch，只有这一对同机重号。
1. 目的。消除新组同时申请相同端口导致的服务误配。已启动组继续原有配置。
2. 步骤。新 worker 用 GPU 序号分配不相交的本机端口，避开系统临时端口，确认监听 PID、端口、模型、并发上限与进程存活后才允许请求。独立检出先验环境，保留旧版控制器与凭据，为新 worker 保存按 SHA 区分的凭据及真实运维版本。
3. 范围。仅修改实验 bench.py、paper_repair.py、test_paper_repair.py。冻结 python/sglang、两版本和计时协议不动，不重置任何合格结果。
4. 验收。端口不重叠，错误 PID、参数或失败进程均被拒绝。保留隔离目录，在原组原卡从 AR 干净重测两组，查验其余分组不存在冲突。
5. 风险。绝不对占用端口的进程发信号。不能从旧绑定推断新脚本 SHA，不能将失败数据带入续测。保留原控制器凭据，部署前验证两个独立 worker 凭据。
6. 验证。ruff、compileall、unittest、git diff --check，实机 A10/A11 certify、监听证据检查、组目录及新旧原始记录对照。

- 63/10 本地 ruff、compileall、git diff --check 返回 0，unittest 116 项返回 0（115 通过，1 项环境限定）。两次无效 AR 原始文件已分别移至本组 quarantine-56913/ar 并保留 SHA256SUMS，未发布任何无效分段。实时 26/48、154/238，两个异常组留置待验证。

- 63/10 上线提交 `10979c1069b99a1e171567905d7625a2425da106`。独立报表检出 git pull --ff-only 后 CHECK_REFERENCE=1 的 test_paper_repair_archive、test_paper_repair_follow、test_paper_repair、test_bench、test_sampling_guard 全 33 项通过。A10、A11 独立 certify 均返回 0，两个冻结运行时的 SHA、导入位置与 venv 完全一致。按提交区分的 verified-<host>-10979c1069b99a1e171567905d7625a2425da106.json 均已落盘。随后运维目录 git pull --ff-only 到同提交，git diff --quiet 38ef3afe0 -- python/sglang 返回 0。常驻控制器与原已启动的 worker 保留原进程。新 worker 记录实际 ops_sha，重用已有物理绑定。
- 16:33 两个冲突组的原始文件已验 SHA256SUMS，通过归档原失败凭据解除留置，恢复到 A10-0 与 A10-1 原绑定队列。16:34 全部 48 个分组均已有绑定。179 份当前启动与服务回执的模型、并发数和端口核验通过，未再发现重号重叠，已见两份新版本独立 PID 监听回执，其中 A10-5 的 18005 端口已返回 HTTP 200。未干预任何外部进程。

- A10/A11 配对快照。12 月 17 日 16:35:24 北京时间，新增配对队列完成 31/48 组、173/238 个方法分段，15 组持锁、2 组等待原卡、0 组待领、0 组失败。主表累计结算 117/120 组。完整同卡 Sampling 配对 73/75，含 LCS 59/60、2.6B v2 LCSH 14/15。2.6B v2 LCSH 共 28/30，1.4B v2 Pure DFlash2 20/30、LCSH 16/30。

- A10/A11 配对快照。12 月 17 日 16:36:10 北京时间，新增配对队列完成 33/48 组、180/238 个方法分段，13 组持锁、2 组等待原卡、0 组待领、0 组失败。主表累计结算 117/120 组。完整同卡 Sampling 配对 73/75，含 LCS 59/60、2.6B v2 LCSH 14/15。2.6B v2 LCSH 共 28/30，1.4B v2 Pure DFlash2 20/30、LCSH 18/30。

- A10/A11 配对快照。12 月 17 日 16:37:15 北京时间，新增配对队列完成 35/48 组、185/238 个方法分段，11 组持锁、2 组等待原卡、0 组待领、0 组失败。主表累计结算 117/120 组。完整同卡 Sampling 配对 73/75，含 LCS 59/60、2.6B v2 LCSH 14/15。2.6B v2 LCSH 共 28/30，1.4B v2 Pure DFlash2 21/30、LCSH 20/30。

- A10/A11 配对快照。12 月 17 日 16:38:01 北京时间，新增配对队列完成 35/48 组、188/238 个方法分段，11 组持锁、2 组等待原卡、0 组待领、0 组失败。主表累计结算 117/120 组。完整同卡 Sampling 配对 73/75，含 LCS 59/60、2.6B v2 LCSH 14/15。2.6B v2 LCSH 共 28/30，1.4B v2 Pure DFlash2 22/30、LCSH 20/30。

- A10/A11 配对快照。12 月 17 日 16:39:06 北京时间，新增配对队列完成 36/48 组、192/238 个方法分段，10 组持锁、2 组等待原卡、0 组待领、0 组失败。主表累计结算 117/120 组。完整同卡 Sampling 配对 73/75，含 LCS 59/60、2.6B v2 LCSH 14/15。2.6B v2 LCSH 共 28/30，1.4B v2 Pure DFlash2 22/30、LCSH 21/30。

- A10/A11 配对快照。12 月 17 日 16:39:52 北京时间，新增配对队列完成 37/48 组、194/238 个方法分段，9 组持锁、2 组等待原卡、0 组待领、0 组失败。主表累计结算 117/120 组。完整同卡 Sampling 配对 73/75，含 LCS 59/60、2.6B v2 LCSH 14/15。2.6B v2 LCSH 共 28/30，1.4B v2 Pure DFlash2 23/30、LCSH 22/30。

- A10/A11 配对快照。12 月 17 日 16:40:37 北京时间，新增配对队列完成 37/48 组、197/238 个方法分段，9 组持锁、2 组等待原卡、0 组待领、0 组失败。主表累计结算 117/120 组。完整同卡 Sampling 配对 73/75，含 LCS 59/60、2.6B v2 LCSH 14/15。2.6B v2 LCSH 共 28/30，1.4B v2 Pure DFlash2 24/30、LCSH 22/30。

- A10/A11 配对快照。12 月 17 日 16:41:43 北京时间，新增配对队列完成 38/48 组、199/238 个方法分段，8 组持锁、2 组等待原卡、0 组待领、0 组失败。主表累计结算 117/120 组。完整同卡 Sampling 配对 73/75，含 LCS 59/60、2.6B v2 LCSH 14/15。2.6B v2 LCSH 共 28/30，1.4B v2 Pure DFlash2 25/30、LCSH 23/30。

- A10/A11 配对快照。12 月 17 日 16:42:28 北京时间，新增配对队列完成 38/48 组、201/238 个方法分段，8 组持锁、2 组等待原卡、0 组待领、0 组失败。主表累计结算 117/120 组。完整同卡 Sampling 配对 74/75，含 LCS 60/60、2.6B v2 LCSH 14/15。2.6B v2 LCSH 共 28/30，1.4B v2 Pure DFlash2 25/30、LCSH 23/30。

- A10/A11 配对快照。12 月 17 日 16:43:34 北京时间，新增配对队列完成 40/48 组、203/238 个方法分段，7 组持锁、1 组等待原卡、0 组待领、0 组失败。主表累计结算 117/120 组。完整同卡 Sampling 配对 74/75，含 LCS 60/60、2.6B v2 LCSH 14/15。2.6B v2 LCSH 共 28/30，1.4B v2 Pure DFlash2 25/30、LCSH 25/30。

- A10/A11 配对快照。12 月 17 日 16:44:19 北京时间，新增配对队列完成 40/48 组、205/238 个方法分段，7 组持锁、1 组等待原卡、0 组待领、0 组失败。主表累计结算 117/120 组。完整同卡 Sampling 配对 74/75，含 LCS 60/60、2.6B v2 LCSH 14/15。2.6B v2 LCSH 共 28/30，1.4B v2 Pure DFlash2 25/30、LCSH 25/30。

- A10/A11 配对快照。12 月 17 日 16:45:04 北京时间，新增配对队列完成 40/48 组、206/238 个方法分段，7 组持锁、1 组等待原卡、0 组待领、0 组失败。主表累计结算 117/120 组。完整同卡 Sampling 配对 74/75，含 LCS 60/60、2.6B v2 LCSH 14/15。2.6B v2 LCSH 共 28/30，1.4B v2 Pure DFlash2 26/30、LCSH 25/30。

- A10/A11 配对快照。12 月 17 日 16:45:50 北京时间，新增配对队列完成 41/48 组、208/238 个方法分段，6 组持锁、1 组等待原卡、0 组待领、0 组失败。主表累计结算 117/120 组。完整同卡 Sampling 配对 74/75，含 LCS 60/60、2.6B v2 LCSH 14/15。2.6B v2 LCSH 共 28/30，1.4B v2 Pure DFlash2 26/30、LCSH 26/30。

### 64/10 主表与重测数据的逐组展示

1. 目的。提供能直接查看的主表整批吞吐、独立补测表与 38ef3afe0 Sampling 配对表。新版 LCS 60/60 已收齐。
2. 步骤。原 108 个完整组和新补齐的 12 个缺口按完整组展示。补测原已结组时单列新卡 AR。Sampling 新队列优先，旧重测只取已匹配原卡 AR 的完整方法，整批和尾批不混算。
3. 范围。仅 paper_repair_follow.py、paper_repair_tables.py 与单测，更新 RESULTS.md 和 record.md。保留全部旧版 CSV 和 120 组覆盖表，运行脚本与服务不变。
4. 验收。每行的 host、UUID、请求哈希、轮次及样本数一致，倍率可由该行 AR 复算。缺 AR、错版本、未结算、跨卡不能混入展示。
5. 风险。区分 v1、v2 与两个运行时。独立对照不额外计入 120 个分组，明确旧卡和新卡的不同分母，避免把未测试的方法当成零。
6. 验证。ruff、compileall、单测覆盖已结算与错误配对，使用正式结果检查行数、比例与展示内容并比对 Git/NFS SHA256SUMS。

- 64/10 ruff F,E9、compileall、git diff --check、118 项 unittest 返回 0（117 通过，1 项环境限定）。正式数据复核返回 0。额外运行 3 个报表文件的全规则 ruff --isolated 返回 1，涉及 3 处导入顺序和 4 处既有 dict/set 写法。
- 65/10 延续六项计划，只校正这三个文件内的导入、字典与集合字面量和测试辅助函数写法，重验 CSV 列顺序及哈希。两个冲突组的新 AR 已在原卡 0 号端口 18000、1 号端口 18009 启动，监听验证通过，MATH-500 B=8 Greedy 与 HumanEval B=2 Sampling 均已结组，隔离文件校验通过。

- 65/10 三个报表文件 ruff --isolated、项目实验脚本 F,E9、compileall、git diff --check 均返回 0。118 项 unittest 返回 0（117 通过，1 项参考环境限定）。既有快照重渲染的三份 CSV 逐字节相同，正式快照可复算主表 117/120 和 Sampling 74/75。216 份有效服务回执的端口、模型、并发与绑定一致，其中新版 36 份额外核对了监听 PID 和分卡端口，两个隔离目录通过 sha256sum -c。
- 65/10 发布提交 `e285769969929f3a21a6b9d95d1dedaf32020dca`。独立 CPU 检出 git pull --ff-only、git diff --quiet 38ef3afe0 -- python/sglang 返回 0，A12 CHECK_REFERENCE=1 下 test_paper_repair_archive、test_paper_repair_follow、test_paper_repair、test_bench、test_sampling_guard 全部 35 项通过。16:49 现场 NFS --send --once 本地复核返回 0，42/48 组、213/238 分段、0 失败。两次冲突重试都已收齐，未拼接或覆盖原始记录。

- A10/A11 配对快照。12 月 17 日 16:50:02 北京时间，新增配对队列完成 42/48 组、213/238 个方法分段，6 组持锁、0 组等待原卡、0 组待领、0 组失败。主表累计结算 117/120 组。完整同卡 Sampling 配对 74/75，含 LCS 60/60、2.6B v2 LCSH 14/15。2.6B v2 LCSH 共 28/30，1.4B v2 Pure DFlash2 27/30、LCSH 27/30。

- A10/A11 配对快照。12 月 17 日 16:50:48 北京时间，新增配对队列完成 42/48 组、214/238 个方法分段，6 组持锁、0 组等待原卡、0 组待领、0 组失败。主表累计结算 117/120 组。完整同卡 Sampling 配对 74/75，含 LCS 60/60、2.6B v2 LCSH 14/15。2.6B v2 LCSH 共 28/30，1.4B v2 Pure DFlash2 27/30、LCSH 27/30。

- A10/A11 配对快照。12 月 17 日 16:51:33 北京时间，新增配对队列完成 42/48 组、215/238 个方法分段，6 组持锁、0 组等待原卡、0 组待领、0 组失败。主表累计结算 117/120 组。完整同卡 Sampling 配对 74/75，含 LCS 60/60、2.6B v2 LCSH 14/15。2.6B v2 LCSH 共 28/30，1.4B v2 Pure DFlash2 28/30、LCSH 27/30。

- A10/A11 配对快照。12 月 17 日 16:53:24 北京时间，新增配对队列完成 43/48 组、216/238 个方法分段，5 组持锁、0 组等待原卡、0 组待领、0 组失败。主表累计结算 117/120 组。完整同卡 Sampling 配对 74/75，含 LCS 60/60、2.6B v2 LCSH 14/15。2.6B v2 LCSH 共 28/30，1.4B v2 Pure DFlash2 28/30、LCSH 28/30。

- A10/A11 配对快照。12 月 17 日 16:54:10 北京时间，新增配对队列完成 43/48 组、217/238 个方法分段，5 组持锁、0 组等待原卡、0 组待领、0 组失败。主表累计结算 117/120 组。完整同卡 Sampling 配对 74/75，含 LCS 60/60、2.6B v2 LCSH 14/15。2.6B v2 LCSH 共 28/30，1.4B v2 Pure DFlash2 28/30、LCSH 28/30。

- A10/A11 配对快照。12 月 17 日 17:01:43 北京时间，新增配对队列完成 43/48 组、218/238 个方法分段，5 组持锁、0 组等待原卡、0 组待领、0 组失败。主表累计结算 117/120 组。完整同卡 Sampling 配对 74/75，含 LCS 60/60、2.6B v2 LCSH 14/15。2.6B v2 LCSH 共 28/30，1.4B v2 Pure DFlash2 28/30、LCSH 28/30。

- A10/A11 配对快照。12 月 17 日 17:13:02 北京时间，新增配对队列完成 43/48 组、219/238 个方法分段，5 组持锁、0 组等待原卡、0 组待领、0 组失败。主表累计结算 117/120 组。完整同卡 Sampling 配对 74/75，含 LCS 60/60、2.6B v2 LCSH 14/15。2.6B v2 LCSH 共 28/30，1.4B v2 Pure DFlash2 28/30、LCSH 28/30。

- A10/A11 配对快照。12 月 17 日 17:22:05 北京时间，新增配对队列完成 43/48 组、220/238 个方法分段，5 组持锁、0 组等待原卡、0 组待领、0 组失败。主表累计结算 117/120 组。完整同卡 Sampling 配对 74/75，含 LCS 60/60、2.6B v2 LCSH 14/15。2.6B v2 LCSH 共 28/30，1.4B v2 Pure DFlash2 28/30、LCSH 28/30。

- A10/A11 配对快照。12 月 17 日 17:24:21 北京时间，新增配对队列完成 43/48 组、221/238 个方法分段，5 组持锁、0 组等待原卡、0 组待领、0 组失败。主表累计结算 117/120 组。完整同卡 Sampling 配对 74/75，含 LCS 60/60、2.6B v2 LCSH 14/15。2.6B v2 LCSH 共 28/30，1.4B v2 Pure DFlash2 28/30、LCSH 28/30。

- A10/A11 配对快照。12 月 17 日 17:27:22 北京时间，新增配对队列完成 43/48 组、222/238 个方法分段，5 组持锁、0 组等待原卡、0 组待领、0 组失败。主表累计结算 117/120 组。完整同卡 Sampling 配对 74/75，含 LCS 60/60、2.6B v2 LCSH 14/15。2.6B v2 LCSH 共 28/30，1.4B v2 Pure DFlash2 28/30、LCSH 28/30。

- A10/A11 配对快照。12 月 17 日 17:42:28 北京时间，新增配对队列完成 43/48 组、223/238 个方法分段，5 组持锁、0 组等待原卡、0 组待领、0 组失败。主表累计结算 117/120 组。完整同卡 Sampling 配对 74/75，含 LCS 60/60、2.6B v2 LCSH 14/15。2.6B v2 LCSH 共 28/30，1.4B v2 Pure DFlash2 28/30、LCSH 28/30。

- A10/A11 配对快照。12 月 17 日 17:53:47 北京时间，新增配对队列完成 43/48 组、224/238 个方法分段，5 组持锁、0 组等待原卡、0 组待领、0 组失败。主表累计结算 117/120 组。完整同卡 Sampling 配对 74/75，含 LCS 60/60、2.6B v2 LCSH 14/15。2.6B v2 LCSH 共 28/30，1.4B v2 Pure DFlash2 28/30、LCSH 28/30。

- A10/A11 配对快照。12 月 17 日 18:03:36 北京时间，新增配对队列完成 43/48 组、225/238 个方法分段，5 组持锁、0 组等待原卡、0 组待领、0 组失败。主表累计结算 117/120 组。完整同卡 Sampling 配对 74/75，含 LCS 60/60、2.6B v2 LCSH 14/15。2.6B v2 LCSH 共 28/30，1.4B v2 Pure DFlash2 28/30、LCSH 28/30。

- A10/A11 配对快照。12 月 17 日 18:11:54 北京时间，新增配对队列完成 44/48 组、226/238 个方法分段，4 组持锁、0 组等待原卡、0 组待领、0 组失败。主表累计结算 118/120 组。完整同卡 Sampling 配对 75/75，含 LCS 60/60、2.6B v2 LCSH 15/15。2.6B v2 LCSH 共 29/30，1.4B v2 Pure DFlash2 28/30、LCSH 28/30。

- A10/A11 配对快照。12 月 17 日 18:21:43 北京时间，新增配对队列完成 45/48 组、227/238 个方法分段，3 组持锁、0 组等待原卡、0 组待领、0 组失败。主表累计结算 119/120 组。完整同卡 Sampling 配对 75/75，含 LCS 60/60、2.6B v2 LCSH 15/15。2.6B v2 LCSH 共 30/30，1.4B v2 Pure DFlash2 28/30、LCSH 28/30。

- A10/A11 配对快照。12 月 17 日 18:30:47 北京时间，新增配对队列完成 45/48 组、228/238 个方法分段，3 组持锁、0 组等待原卡、0 组待领、0 组失败。主表累计结算 119/120 组。完整同卡 Sampling 配对 75/75，含 LCS 60/60、2.6B v2 LCSH 15/15。2.6B v2 LCSH 共 30/30，1.4B v2 Pure DFlash2 29/30、LCSH 28/30。

- A10/A11 配对快照。12 月 17 日 18:39:50 北京时间，新增配对队列完成 45/48 组、229/238 个方法分段，3 组持锁、0 组等待原卡、0 组待领、0 组失败。主表累计结算 119/120 组。完整同卡 Sampling 配对 75/75，含 LCS 60/60、2.6B v2 LCSH 15/15。2.6B v2 LCSH 共 30/30，1.4B v2 Pure DFlash2 30/30、LCSH 28/30。

- A10/A11 配对快照。12 月 17 日 19:37:15 北京时间，新增配对队列完成 46/48 组、230/238 个方法分段，2 组持锁、0 组等待原卡、0 组待领、0 组失败。主表累计结算 119/120 组。完整同卡 Sampling 配对 75/75，含 LCS 60/60、2.6B v2 LCSH 15/15。2.6B v2 LCSH 共 30/30，1.4B v2 Pure DFlash2 30/30、LCSH 29/30。

- A10/A11 配对快照。12 月 17 日 19:41:47 北京时间，新增配对队列完成 47/48 组、231/238 个方法分段，1 组持锁、0 组等待原卡、0 组待领、0 组失败。主表累计结算 119/120 组。完整同卡 Sampling 配对 75/75，含 LCS 60/60、2.6B v2 LCSH 15/15。2.6B v2 LCSH 共 30/30，1.4B v2 Pure DFlash2 30/30、LCSH 30/30。

- A10/A11 配对快照。12 月 17 日 19:54:37 北京时间，新增配对队列完成 47/48 组、232/238 个方法分段，1 组持锁、0 组等待原卡、0 组待领、0 组失败。主表累计结算 119/120 组。完整同卡 Sampling 配对 75/75，含 LCS 60/60、2.6B v2 LCSH 15/15。2.6B v2 LCSH 共 30/30，1.4B v2 Pure DFlash2 30/30、LCSH 30/30。

- A10/A11 配对快照。12 月 17 日 22:48:16 北京时间，新增配对队列完成 47/48 组、233/238 个方法分段，1 组持锁、0 组等待原卡、0 组待领、0 组失败。主表累计结算 119/120 组。完整同卡 Sampling 配对 75/75，含 LCS 60/60、2.6B v2 LCSH 15/15。2.6B v2 LCSH 共 30/30，1.4B v2 Pure DFlash2 30/30、LCSH 30/30。

- A10/A11 配对快照。12 月 18 日 00:57:26 北京时间，新增配对队列完成 47/48 组、234/238 个方法分段，1 组持锁、0 组等待原卡、0 组待领、0 组失败。主表累计结算 119/120 组。完整同卡 Sampling 配对 75/75，含 LCS 60/60、2.6B v2 LCSH 15/15。2.6B v2 LCSH 共 30/30，1.4B v2 Pure DFlash2 30/30、LCSH 30/30。

- A10/A11 配对快照。12 月 18 日 02:55:18 北京时间，新增配对队列完成 47/48 组、235/238 个方法分段，1 组持锁、0 组等待原卡、0 组待领、0 组失败。主表累计结算 119/120 组。完整同卡 Sampling 配对 75/75，含 LCS 60/60、2.6B v2 LCSH 15/15。2.6B v2 LCSH 共 30/30，1.4B v2 Pure DFlash2 30/30、LCSH 30/30。

- A10/A11 配对快照。12 月 18 日 04:54:41 北京时间，新增配对队列完成 47/48 组、236/238 个方法分段，1 组持锁、0 组等待原卡、0 组待领、0 组失败。主表累计结算 119/120 组。完整同卡 Sampling 配对 75/75，含 LCS 60/60、2.6B v2 LCSH 15/15。2.6B v2 LCSH 共 30/30，1.4B v2 Pure DFlash2 30/30、LCSH 30/30。

- A10/A11 配对快照。12 月 18 日 07:46:56 北京时间，新增配对队列完成 47/48 组、237/238 个方法分段，1 组持锁、0 组等待原卡、0 组待领、0 组失败。主表累计结算 119/120 组。完整同卡 Sampling 配对 75/75，含 LCS 60/60、2.6B v2 LCSH 15/15。2.6B v2 LCSH 共 30/30，1.4B v2 Pure DFlash2 30/30、LCSH 30/30。

### 66/10 最终逐方法 CSV 导出

1. 目的。整合不同目录的已核实测量，保留主表、新版 Sampling 和两款 Ouro v2 三种视图，不让使用者手工拼接同卡分母。
2. 步骤。以 120 组覆盖矩阵选取原组或完整补测组，分别解析主要方法、新版 Sampling、v2 方法。逐组核对 AR 来源、UUID、版本、输入、样本、整批与尾批计算。
3. 范围。新增 paper_repair_export.py 和单测，归档清单仅兼容 3 个额外指定 CSV。完成后同步报告与 CSV。实验端、活动控制器和历史文件不变。
4. 验收。主表完整 120 组，方法按不同版本标签区分。新版 Sampling 75 个整批方法点、20 个尾批。v2 90 个整批方法点、24 个尾批。整批/尾批不得混合或缺同卡分母。
5. 风险。拒绝缺覆盖或旧版的无 AR 测量。历史原表缺失的字段保留原样，不倒填尚无逐行凭据的哈希。三个视图存在行重叠，不可相加。
6. 验证。先以现有实测只读演算并测试不完整拒绝发布，ruff、compileall、unittest、git diff --check。全部分段完成后重跑复核、校验 CSV 和 NFS 哈希。

- 66/10 编译、diff、F/E9 与 121 项 unittest 返回 0，120 通过、1 项参考环境限定。只读演算主表 717 个整批方法点和 193 个尾批，缺口为尚在运行的整组七方法，发布保护有效。额外 ruff --isolated 报 1 个列名列表和 5 个循环内闭包静态问题。
- 67/10 继续上述六项计划，显式绑定每行分组、分段与来源，采用列名列表，重复全部验证。

- 67/10 本地 ruff --isolated、F/E9、compileall、git diff --check、121 项 unittest 返回 0，120 通过、1 项需参考环境。主表按实际方法版本展开，正常 720 个方法槽外另有 4 组未结 Greedy 在同卡同时测了 v1 与 v2 LCSH。预计 724 个整批行，尾批 193 行。未到 48/48 时只演算不写正式文件。

- A10/A11 配对快照。12 月 18 日 09:23:36 北京时间，新增配对队列完成 48/48 组、238/238 个方法分段，0 组持锁、0 组等待原卡、0 组待领、0 组失败。主表累计结算 120/120 组。完整同卡 Sampling 配对 75/75，含 LCS 60/60、2.6B v2 LCSH 15/15。2.6B v2 LCSH 共 30/30，1.4B v2 Pure DFlash2 30/30、LCSH 30/30。

- 67/10 导出器提交 `28aa7ec795d567cabacd5b7d37386321e580035a`，最后一个实测快照 `1d420ab1a19f59bcb59f4064390740588f683302`。独立报表检出通过 git pull --ff-only 同步。完整快照上 ruff format --check、ruff check --isolated --select F,E9、compileall、git diff --check、unittest 121 项均返回 0（120 通过，1 项需参考环境）。A12 隐藏 GPU 后以 CHECK_REFERENCE=1 运行 38 项含参考环境测试和 paper_repair_follow.py --send --once，均返回 0。

### 2026-12-18 09:28 北京时间，最终结算与复核

- 新队列于 09:23:36 完成。A10、A11 结束派发，持锁、待领、运行中和失败均为零。09:26:37 四机复查 GPU、compute-apps、pmon，A10 和 A11 各 8 张卡均为 0 MiB、0%、无占用。A11 原 CPU 进程 2403037 仍在。A12、A13 外部作业未动。无新增 GPU 作业。
- 逐主机只读重放 paper_repair.evidence、report.reduce_rows 和 paired 的数据核验，不运行推理。逐分段对照原始 cases.json、输入哈希、轮次、运行时、物理卡、AR、完整文件集合和原始计数，所有重算字段与 result.json 一致，两机退出码 0。A10 为 30 组、127 段、19,988 份请求、31,925 个样本、4,054,475 个 decode token。A11 为 18 组、111 段、116,278 份请求、127,157 个样本、16,111,525 个 decode token。以上计数包含不同方法和对话轮次。
- 核验 238 份准入及服务记录。显存用量 0 MiB 共 234 次，1 MiB 共 4 次，每次均为 0% 利用率、compute-apps 为空、pmon 明确空闲，静态显存比例 0.88。有效服务无同机同端口时段重叠，44 份新版监听记录逐项匹配 PID 与卡号。此前 3 次查询超时让卡、隔离 8 份待确认请求，另有两次 AR 启动端口冲突，隔离的 4 和 10 份请求未参与统计。两份 quarantine-56913 的 SHA256SUMS 校验返回 0，原卡重试均已结算。
- A10、A11、A12、A13 均逐组核对 binding.json、done.json 及全部有效 result.json，48 份按路径排序的 done.json 连接后 SHA256 一致，为 `1e98d293aca41adef043aea9c871c4da07b0157643b5405ff1931446128af618`。paired-status.csv 和 paired-summary.csv 与仓库对应快照逐字节一致。09:26:17 镜像进程验证最后一份实测快照后退出。
- Raven MATH-500 与 HumanEval B=16 Sampling 分别在 A11 的 3、4 号卡重建整组，均有独立尾批 B=4 和本卡 AR。最后一组 Ouro-2.6B BBH B=1 Sampling 在 A11 0 号卡完成，7 个方法各 6,511 个样本。整批 AR 45.96 tok/s，LCS 120.32 tok/s，LCSH v2 169.80 tok/s，后者接受长度 4.256，同卡 3.694×。
- 最终执行 paper_repair_export.py --write 返回 0。三份 CSV 经独立重建逐字节一致，所有行均为 http-stream，已核对同卡分母、整批倍率和权重。主表 724 整批加 193 尾批，新版 Sampling 75 加 20，v2 90 加 24。保留 108 个归档主组，以新同卡数据补齐 12 个主组。历史 2.6B v1 有 52 行缺逐行权重哈希，沿用原字段。未覆盖 f4df24412 或 38ef3afe0 的原始结果。
- 原始补测目录 `/homes/ruoxi07/local/lcs/data_for_paper/paired-20261217/`。报告入口 `reports/current/RESULTS.md`，同目录 SHA256SUMS 包含 2 份 Markdown 及 26 份 CSV。导出 SHA256 如下。

|文件|SHA256|
|---|---|
|paper-main-20261217.csv|78845f09cced2f4c49d89e65beaf33e837fbb2db37d6b683e501234965ac8c7c|
|paper-sampling-20261217.csv|c9904c40de950549d75030fdf6475d8a929f905b4fea0549f30407d2fdf803e1|
|paper-v2-20261217.csv|7434418fab5376be6f29b60b6997324d53d06f81c08a53fb6fb63bd97b3b28cd|

## 2026-12-18 双 Ouro Greedy LCSH v2 拒绝分支修复与重测

独立任务，用户明确给出新的 10 轮预算。起点 loopspec-test 9fb58adc0d27d2ebb6bd41c542ef4af8e1012cd3。旧任务 67/10 保留。旧归档和正式分支保持原样。既有未跟踪的其他研究目录不参与提交。

### 修改前计划

1. 目的。旧 Greedy reuse_head 从被拒残尾开始填充，并吸收任意根候选。即使浅层链没有命中最终修正根，selector_tail 仍按虚高的 head_width 锁定这些槽。消除污染，提升接受长度和同卡吞吐。
2. 步骤。先做纯张量回归测试，然后仅选择一条同时命中位置、修正 token 的有效链。未命中只传修正根，清空浅层特征有效位。按同一套输入比较允许浅层特征和禁用浅层特征两种策略。
3. 范围。python/sglang/srt/speculative/{lcs_info,lcs_utils}.py 中 Ouro Greedy LCSH，当前实验目录 test_hybrid.py、消融与重测脚本及其测试。复用 bench.py 的服务、paper_repair 的校验、safety 与 sampling_guard。纯 LCS、Sampling、R32、其他方法的运行时行为不变。
4. 验收。无错误分支 token、特征或 KV 进入新头部。常规 BF16 优化模式对照同卡完整深度 AR 的逐 token 和停止位置，单列首差。两个模型均要求实测接受长度显著优于同口径 Pure v2 及自身 Sampling，满足正确性与接受长度后按吞吐选统一方案。全量 30 组与 8 个独立 B=4 尾批均绑定实际 AR，单列原版对照。
5. 风险。同根异链拼接、旧特征泄漏、模型对非训练分布输入敏感、同卡争用、近并列和版本混用。只对自己的服务让卡，4 MiB、0%、compute apps 空、pmon 明确空闲，再核实进程与端口归属。
6. 验证。ruff、compileall、test_hybrid.py 与 unittest，git diff --check，提交推送仅 loopspec-test，远端独立检出 pull，核对 sglang.__file__、权重、模板及 total_ut_steps=4。GSM8K 和 MATH-500 B=1 Greedy 实题预热后按同卡 AR、Pure DFlash2 v2、修复两方案测量。保留原始 token、计时、停止、批次及接受计数。验收通过后按同输入同卡复用可证实的 AR 或同卡新测，正式数据归档至 /homes/ruoxi07/local/lcs/data_for_paper/<新提交>/，尾批单独结算。

### 1/10 严格根复用和上下文消融

- 旧 5 个 PTY 句柄均已失效。经核实存活的 X5 主连接 cm-loopspec-21d5-X5 新建 PTY 88829（ruoxi，shell 3530722），通过该主连接 -W 转发至 ruoxi07 的 A10 19355、A11 15277、A12 72525、A13 14462，目标 socket ~/.ssh/ls-01a26ffa-gr-A{10..13}，四机来源均为 X5。13:51:05 四机共用 s1-ib:/data_raid5/NFS/home，A10/A11 各 8 卡空闲，A12 八卡在用，A13 0 有应用、其余 9–11 MiB 超限。只读复核后优先使用 A10。
- 假设与修改范围沿用上面六项。先落回归测试，再改实现。

- 1/10 本地 uv run --offline --no-project --with torch python -m unittest -v test_hybrid 2/2 与 python test_hybrid.py 均退出 0。运行时 ruff F/E9、compileall、git diff --check 退出 0，test_hybrid.py 的完整 ruff --isolated 退出 1（导入顺序、测试循环闭包）。GPU 未运行。A10 在 NFS 通过 git clone 建立专用检出 /homes/ruoxi07/repo/sglang-fg-01a26ffa-gr，origin 已复核，起点 9fb58adc0。沿用 /homes/ruoxi07/experiments/loopspec/2026-12-04-ouro-dflash2-b8-full/venv/bin/python 和 compat，sglang.__file__ 位于专用检出 python/sglang/__init__.py。paper_repair_plan.check_exports() 核验两份 v2 与目标模型退出 0。

### 2/10 测试静态检查与同卡消融

- 六项计划沿用。显式绑定测试变量，整理导入。新增 greedy_trial.py，bench.py 仅允许本次显式 ablation 用 2.6B Pure v2 作对照。两模型各取 GSM8K、MATH-500 首 32 个 B=1 原输入，128 token 上限，预热后一次逐题计数，分别用 AR 原始 top8、独立回放、无审计 AR 对照、Pure v2、开/关浅层上下文。与同输入旧版及 Sampling 只比较接受长度。优先复用原版同卡的 A10 5/6 和 A11 1/7。先验证，后正式派工。

- 2/10 离线验证。ruff --isolated 检查 test_hybrid.py 与 greedy_trial.py 通过，bench.py 及两个运行时文件 F/E9、compileall、git diff --check 均返回 0。test_hybrid.py 独立 CPU oracle 与 2 个新增回归用例通过。unittest test_bench test_paper_repair test_sampling_guard test_hybrid 共 25 项，24 通过、1 项需远端参考环境。greedy_trial.work() 生成 30 个目标组。

- 2/10 提交 `655eeb16ebe35f4761d6efc8454be06d8dd78f62`，Git push/pull 后四机共享新检出。A11 CHECK_REFERENCE=1 下 25 项和 CPU oracle 全通过。13:58:11 以 greedy_trial.py <model> <dataset> <index> 启动四组，日志位于 $ROOT/greedy-655eeb16ebe35f4761d6efc8454be06d8dd78f62/，消融原始 JSON 进入 $PAPER/655eeb16ebe35f4761d6efc8454be06d8dd78f62/ablation。$ROOT=/homes/ruoxi07/experiments/loopspec/2026-12-13-floodgates-lcsh-matrix，$PAPER=/homes/ruoxi07/local/lcs/data_for_paper。GPU 结果待回填。

### 3/10 新提交独立归档和准入脚本

1. 目的。为 2/10 消融通过后的 30 组正式任务提前准备同卡执行器，保持试验和正式数据隔离。
2. 步骤。复核消融与版本，显式选择统一方案，预先认证四机，按负载及可复用 AR 路由，组和设备双锁，逐批核验后归档。
3. 范围。greedy_paper.py、test_greedy_paper.py 与轻量导出。复用已验证的 Greedy HTTP 服务和 Guard，不修改运行中检出，不启动未获放行的正式任务。
4. 验收。每模型 15 组、19 段，整尾批同机同卡，全组接受计数、输入校验、AR 来源与新 SHA 均可追溯。原卡 AR 只在 NFS 原始请求和所属完整组可核验时复用。
5. 风险。NFS 并发、残留租约、临时外部占用、跨卡比值或错误导入。异常留痕，缺证拒绝上报。
6. 验证。模拟缺失分母与重复绑定，ruff/compileall/unittest，远端检查环境、独立凭据和受保护的启动、重入、原始结果复核。

- 2/10 实机反馈。A10 5、6 的两组 AR 各 32 个原题，回放差异均为 0。服务切换时准入保护拒绝，复查时两卡均已空闲，未向其他进程发信号。A10 0–3 已有外部作业。
- 3/10 范围增加 greedy_trial.py 的切换复检以及按原卡、同输入、同基线实现和逐题复核的 --controls 续用，专用于消融，原始 SHA 如实保留。利用同一轮的控制器准备逻辑，最多短暂等待后重新全量判空，不降低任何条件。

- 3/10 运行时及 hybrid 测试均退出 0。新脚本 ruff --isolated 退出 1（max 替代 sorted、收窄异常），31 项本地单测有 1 项报错、1 项需参考环境。macOS 临时目录 /var 是符号链接，模拟的 NFS 路径不满足脚本真实路径约束，未触发预期的拒绝空闲分支。
### 4/10
- 沿用 3/10 六项计划。以真实解析路径构造单测的临时 NFS 根，保留生产路径校验，收窄巡检异常类型，使用 max 定位最后一份结算。重复静态与 CPU 验证，若通过再切换专用检出。

- 4/10 本地 ruff --isolated 三份新脚本及 test_hybrid.py、服务与运行时 F/E9、compileall、git diff --check、原始 CPU oracle 和 31 项 unittest 均退出 0，30 通过、1 项需参考环境。

- 候选与正式运行 SHA 均为 `01ff94f446d5f662a377be691387ce3404c4b409`。远端 CHECK_REFERENCE=1 31/31 和原始 CPU oracle 退出 0。已复核 2/10 结束的 4 组同卡 AR 请求，原 SHA `655eeb16ebe35f4761d6efc8454be06d8dd78f62`。两次提交间 python/sglang 完全相同，未复用其他卡的 AR。GPU log 分别保存在 $ROOT/greedy-<SHA>/。短测切换服务时的过渡占用由四项重检处理。个别服务退出后的 tempfile 清理报告 NFS 临时目录非空，发生在请求完成后，不删其他目录。
- 14:09 四组完成。每组前 32 题，B=1，limit=128，温度 0、top_k=1、BF16 optimized、mem_fraction_static=0.88，使用原任务 inputs-paper-v3 的 token IDs 与停止条件。完整数据见 greedy-01ff94f44/ablation.csv。选择 context，保留精确命中链的浅层特征。A10 5、6 号卡上 1.4B 的 GSM8K/MATH-500 接受长度为 5.312/4.764，A11 1、7 号卡上 2.6B 为 5.462/5.061，均高于旧版 Greedy、同卡 Pure v2、同题 Sampling 参考和关闭浅层特征的方案。按各数据集内逐题配对重抽样 10000 次（NumPy default_rng 3407，各数据集使用相同题号重采样序列），两数据集等权平均接受长度差值相对 Pure v2 的 95% 百分位区间为 1.4B [0.229, 0.481]，2.6B [0.483, 0.705]。仅作消融参考。
- 逐 token 与停止位置核查。AR 独立回放 0 首差。测时 AR 自带原始 top8 供首差分类，倍率分母为同请求的无跟踪控制测量。保留特征的 4 组共 39 个首差 / 14031 可比位置，最大 0.944 BF16 ULP，停止位置一致。关闭组和 Pure 的审计同样无超标。常规高速模式不保证逐序列完全相同。
- 14:10 A11 执行 greedy_paper.py release $R context 返回 0，放行凭据 SHA256 e1d8b88fa87870326ea140ee726276b00968671e29b8c8e5a2ac6b8bbf1aaba9。$R=01ff94f446d5f662a377be691387ce3404c4b409。$PAPER/$R 为独立正式归档。四机控制器 A10 4150287、A11 376577、A12 1087197、A13 1012942。首批 A10 4–7 及 A11 0–7 共 12 张卡取得绑定。A10 0–3、A12 全部和 A13 全部因已有占用或超过门槛跳过。2.6B BBH 改到 A11 0，必须同卡新测完整 AR。

### 5/10 分段核验与正式报表

1. 目的。提供可复算的新 Greedy 视图，保留各次 AR 来源及旧版结果。正式服务和调度始终固定在 01ff94f44。
2. 步骤。按原输入和对应的 AR 逐个核查 NFS 完成标记，复算每组计数和倍率，整尾批分开，关联旧版同题、Sampling 与 1.4B Pure v2 的接受长度，按各自配对的 AR 展示倍率。
3. 范围。新增 greedy_report.py 及其 CPU 测试、greedy-01ff94f44/ 内轻量 CSV、RESULTS.md 和 record.md。通过原任务独立报表检出同步，只读运行时与旧版目录。
4. 验收。30 个整批、8 个尾批均有唯一分段、AR 分母与完整 SHA，拒绝漏测、重复及混用设备。保留旧版 CSV。历史数据不同输入或不同设备时，显式标出，禁用直接跨卡加速比。
5. 风险。日志异步落盘、MT-Bench 第二轮历史不同、未跟踪的正式首差、异机 NFS 缓存。仅用已结算数据；未采集的 logits 不推定为近并列。
6. 验证。独立 CPU 测试、ruff、compileall、git diff --check。按版本归档，复核 NFS 原始结果、Git 快照、CSV 摘要和清单。

- 5/10 离线测试包括漏组、重复、设备及 MT-Bench 历史不符、输入与权重漂移。ruff、compileall、原 selector oracle 和 35 项 unittest 退出 0，34 通过、1 项需参考环境。14:14 首两组 1.4B MATH-500 B=2、4 原卡配对完成。14:15 已建专用 CPU 报表检出 /homes/ruoxi07/repo/sglang-fg-01a26ffa-gr-report，后续报告更新均不在活动服务检出 pull。

- 5/10 报表提交 `d9803cdc8fb45af070c93cd859b7d75e11083ead`。A12 独立检出 git pull --ff-only，CHECK_REFERENCE=1 的 50/50 项测试与首批 4,000 个请求的 greedy_report.py --audit 返回 0。NFS 初始报告 29 个文件清单与本地一致。14:26 所有 30 组完成首次绑定，A10/A11 各 15 组，18 组匹配原 AR，12 组重测 AR。14:32 已结算 26 组的 33 段共 19,988 条请求通过独立复核（verify-yvjFAnAT.log），首差 3,150 / 1,090,577，停止变化 0。核对旧版时发现 2.6B MT-Bench 的二轮历史不同，保留各轮次的结果，不计同历史长度差值。

### 6/10 单个让卡分组重新派发

1. 目的。14:27:31 A11 3 的 1.4B HumanEval B=16 在 tail AR 服务启动时检测到其他计算进程，Guard 结束自己的服务，未出现可纳入的尾批请求。14:46 仍有外部进程，A10 4–7 可用。尽早解除该组等待。
2. 步骤。核对让卡证据、源设备与目的设备的准入信息，在独占组锁下把未结算的整组目录原样移入同一新 SHA 下独立的中断记录目录，释放组锁后让现有 greedy_paper.py worker 和 watch 按标准准入整组重领。在新卡重做整批与尾批两对测量，不拼接 A11 结果。
3. 范围。只处理 $PAPER/$R 下 main__Ouro-1.4B-Thinking__HumanEval__16__greedy 的未结绑定。不改代码、启动参数或其他分组，不在旧归档写入。不对外部进程执行操作。
4. 验收。原目录所有文件校验和保持一致。正式行只有新的一对整批与一对尾批。两对使用同一新 UUID 和各自相同输入的 AR 分母。
5. 风险。原卡抢先恢复、在途写入或并发领取。若原组已收尾、仍在运行或没有明确让卡证据就停止迁移。原始文件后续只读，以中断目录为基准解析原路径。
6. 验证。四项判空、控制器和设备锁，独占目录锁与 sha256sum -c，对照原始 JSON、预检、服务与释放日志，greedy_report.py --audit 及最终全表 --final。

- 6/10 运维结果。A10 4–7 闲置。14:47 在独占锁下验证源绑定与让卡标记 SHA、源卡仍有外部应用且组无人执行。以同一文件系统的目录重命名保留 $B/interrupted-a11-3-1797575251/，其中 $B=$PAPER/$R。44 个文件的 SHA256SUMS 摘要 110f347e4adf5afb0825a6cbdeb6a0406d7ed1f08fb1632ff924808413a1e28e，迁移前后和结组后 sha256sum --quiet -c 均返回 0。原版 greedy_paper.py worker 在 A10 4 号卡 GPU-575dd5f1-b403-133c-30e6-0b044cde33d7 绑定新组，160 题整批和 4 题尾批都同卡从 AR 开始测，接受长度 4.658 / 4.748，加速 2.563× / 3.303×，停止变化 0。未发布被中断的数据。14:53 已结算 28 组 36 段通过 --audit（verify-HkMM8tdO.log，21,316 请求，退出 0）。
- 15:06 1.4B BBH 完成后 29 组 37 段共 34,338 请求通过 --audit（verify-yinySCUq.log，退出 0）。其中 1.4B BBH 第 4039 号输入（从 0 开始），首差位置 39，AR 在 128 达长度上限，LCSH 在 126 输出 EOS=2，其他停止均相同。保留这一例，不能推断未跟踪的正式 logits。

### 7/10 停止差异独立回放

1. 目的。排查正式样本中出现的停止变化是否源于错误 EOS 或首差后的序列分岔，不对非确定性边界调参。
2. 步骤。只选审计中的 BBH B=1 停止差异。在相同 GPU 和运行时下独立复现 AR 和 LCSH，检查回放 AR 在首差处的 top8。将 LCSH 到首差为止的前缀交给完整深度 AR 对照后缀和停止。对实际 EOS 另做最后一步的单独校验。
3. 范围。greedy_stop_audit.py 与 CPU 测试，单次运行使用已受保护的 bench.server，不修改 AR、LCSH、接收门槛、基准计时或正式结果。报表追加 29 组进展和 AR 计数明细。
4. 验收。回放环境、输入、UUID 与正式源逐一对应，缺失证据不作结论。单列是否复现、后缀是否相同、EOS 是否由 AR 支持。独立回放不能冒充原请求 logits。
5. 风险。BF16、不同 prefill 和解码分块可能使强制前缀后续不同。仅对实际复现范围解释，保留所有不一致。
6. 验证。ruff、compileall、unittest，Git 同步到独立报表检出，仍从固定 01ff94f44 的运行时启动。四项判空与租约、保护、top8 请求和 token 对照。数据写 $B/diagnostics，禁止进入正式计时。

- 7/10 ruff --isolated --fix 退出 1，诊断脚本有两处 dict 构造应使用字面量（C408）。其余测试和实机未运行。
### 8/10
- 沿用 7/10 六项计划。将两处构造改为等价值字典字面量，重复静态、单测和同卡回放验证。

- 8/10 本地 ruff --isolated、compileall 与 37 项单测返回 0，36 通过、1 项需远端参考环境。29 组报告以 $B/verify-yinySCUq.log 的完整性摘要校验两份 CSV，另从每个 ar_source 导出 AR 原始计时和计数。37 对正式行逐行复算 AR、LCSH 的吞吐和接受长度以及同卡倍率均一致。1.4B 全 15 组接受长度均高于原 Greedy 与 Pure v2，在与 Sampling 具有相同历史的 14 组也全部提升。

- 8/10 提交 `be30e0e1b3d3087e3dfc4ce42f69c4ec158183c1`。A12 报告检出 pull --ff-only 后 CHECK_REFERENCE=1 的 52/52 项、37 段 greedy_report.py 退出 0。报告清单 32 个文件，SHA256 2995f186ea92d45411b5dc0e65164f70430068e48d2bc71503c256fe5183da71。运行时检出依然为 $R。
- 15:10–15:13 A11 5 在四项判空后执行 $REPO-report/$D/greedy_stop_audit.py Ouro-1.4B-Thinking 4039，日志 stop-audit-6zaX39Fq.log。结果在 $B/diagnostics/main__Ouro-1.4B-Thinking__BBH__1__greedy/4039/1797577859423310190/audit.json，完成标记和所有核对为真，后台运行未另录 shell 退出码。AR 和 LCSH 各自逐 token 复现原始序列。独立回放 AR 在索引 39 的 token 22297 和 378 的 logit 为 22.8191337585、22.818359375，差值约 0.006195 BF16 ULP。强制使用 LCSH 前 40 个 token 后，完整深度 AR 后 86 个 token 与 LCSH 一致并在 126 停止。强制前 125 个 token 后，AR 最后一项也选择 EOS=2。回放证据支持首差后路径分岔，实际停止差异仍计 1。部分服务退出时 NFS 临时目录报非空，请求及守护提交已完成。

- 16:08 四机核对阶段快照 32 个文件的 SHA256SUMS，均返回 0。16:38 发现原 X5 与四机 PTY 全部以 255 退出，旧 master socket 均已失效。经 X5 别名和原专用 socket 重建唯一保活 master（PID 19740，X5 PTY 47230，shell 3618287）。复用该 X5 的 -W 连接，A10 PTY 33287、A11 99326、A12 1831、A13 50035；SSH_CONNECTION 入口均核验为 X5。16:39 原控制器 PID、A11 0 号卡 worker 376785 与 GPU 进程 379922 不变，AR 请求 0–3092 连续，无重新派发。

### 双 Ouro Greedy 修复正式结算（8/10，沿用已验收候选）

- 12 月 18 日北京时间 19:21 末组 2.6B BBH 在 A11 0（GPU-7ec706d4-ff8b-5a41-ae89-0ea2488746de）完成 6,511 题 AR，46.6006 tok/s。同卡再次通过 0 MiB、0%、空 compute apps 和空 pmon 的预检后测 LCSH，20:48 完成 6,511 题，接受长度 4.6912，193.7625 tok/s，倍率 4.1579×。worker 退出 0，四机控制器结束、组锁及控制器锁清空，未向其他作业发信号。
- 完成 30 组 38 段，A10 16 组、A11 14 组。18 组 21 段核对后使用既有 f4df24412 AR，12 组 17 段使用同卡新测 01ff94f44 AR。全部 LCSH 运行时为 `01ff94f446d5f662a377be691387ce3404c4b409`。Ouro-1.4B 草稿 SHA256 `b2be9bfeee9e8d2744b73b6797038f5fc5a56eb73e668af2c8f1752dbeaef021`，Ouro-2.6B 草稿 SHA256 `a93330778835c7962924a322a62b5f57e3a8fc0d513c5d31e4f027b9a2ca5a6c`。四圈 target、BF16 optimized、mem_fraction_static=0.88、温度 0、top_k=1、原模板和原停止条件，所有正式分段使用 HTTP 流。
- A11 执行 greedy_paper.py export $R、A12 执行 greedy_report.py --final --audit 均退出 0，核查 47,360 条请求。日志 $B/verify-qXJ8CbwJ.log。另以只读方式重新逐 token 比较所有正式 AR 与 LCSH 输出，38 份差异列表均与独立复算一致，退出 0。23,680 对中有 8,091 个首差 / 2,529,374 可比位置，1 处停止变化，见 8/10 诊断。正式输出不作逐 token 完全一致声明。
- 三份正式 CSV 从 37 行增至 38 行，所有原行逐字段不变。完整表按 group、cohort、host、uuid、输入及历史哈希逐行校验 AR 配对并复算 token、吞吐和倍率。greedy-lcsh-01ff94f44.csv SHA256 `5e4cd57c13041ce7bde1ca43b5f5604acd8af4bcbec774f240aaa0ac41860bb7`，ar-pairs.csv `7a50ab36908c89304bcd6f2e37611a382970b3aa1d491f89a34ec05f5c39ad19`，comparison.csv `da143d5d249cfbea9d439d0333843d4be1d67e0e7ea56cafa9ecafc2ce59c402`。NFS 报告使用 $B/reports/<报告提交>/SHA256SUMS 与 current 链接，控制器导出的 CSV 在 $B 根目录。
- 各模型 15 个整批等权，独立尾批不参与。1.4B 平均接受长度 3.954 → 4.697，同卡相对 AR 几何平均倍率 2.741× → 3.333×。2.6B 为 4.452 → 4.984，3.401× → 3.882×。严格限于新旧同设备同历史，1.4B 的 11/11 组及 2.6B 的 7/7 组吞吐都提升。2.6B MT-Bench 旧版以及两模型 MT-Bench Sampling 的第二轮历史不同，逐组差值留空。2.6B Pure v2 只有消融数据。完成本次重测，停止修改。

## 2026-12-18 Ouro-2.6B-Thinking Pure DFlash2 v2 主表双模式补测

- 新任务 pure26-onpolicy100k，起点 loopspec-test e6e422b5495e87d2e47e6c6087950acfa9ff1b2b，python/sglang 与 01ff94f446d5f662a377be691387ce3404c4b409 相同。上一任务双 Ouro Greedy LCSH 已结算。本次单独计轮，不晋升正式分支。
- 上次连接的五个 PTY 与 master 均已失效。北京时间 23:08 从本机 X5 别名重建保活 master，~/.ssh/cm-loopspec-21d5-X5，PID 25985，X5 PTY 64578，ruoxi，shell 3886337。复用同一 X5 经 -W 跳转到 ruoxi07，A10 PTY 37980、A11 71860、A12 81556、A13 6174，目标 socket ~/.ssh/ls-01a26ffa-pure-A{10..13}，四机均核实登录来源为 X5。A10 0–7 和 A11 0、4–7 通过 4 MiB、0%、compute apps 空和 pmon 明确空闲的初检。A11 1–3 和 A12 全卡有其他任务，A13 有进程或 9–11 MiB 超限。各机均见 s1-ib:/data_raid5/NFS/home。
- 原始根 $PAPER=/homes/ruoxi07/local/lcs/data_for_paper，实验 $ROOT=/homes/ruoxi07/experiments/loopspec/2026-12-13-floodgates-lcsh-matrix。$PY=/homes/ruoxi07/experiments/loopspec/2026-12-04-ouro-dflash2-b8-full/venv/bin/python。四机首次只读检出 /homes/ruoxi07/repo/sglang-fg-01a26ffa-gr-report 均为 e6e422b54。A10 paper_ouro26.verify_export(targets=True) 返回 0，/homes/ruoxi07/models/Ouro-2.6B-Thinking-DFlash2-onpolicy100k 核实 global_step=4689，SHA256 a93330778835c7962924a322a62b5f57e3a8fc0d513c5d31e4f027b9a2ca5a6c，目标、模板文件及 manifest 匹配。

### 修改前计划与 1/10

1. 目的。补齐两种解码模式的 Pure DFlash2 v2。原实现 DFlash2DraftModel 复用 DFLASH worker，e6e422b54 的命令解析没有 DFLASH2 名称，bench 仅开放过 2.6B Pure v2 的 Greedy 消融。
2. 步骤。通过原生 SGLang 插件仅为该实验增加受限的 DFLASH2 参数别名。逐请求复核旧 AR，优先使用刚结算的 Greedy 和 paired-20261217 的 Sampling 分母。双模式短组通过后按 UUID 顺序接续。原卡持续被占用则在 A10 > A11 > A12 > A13 的新空卡同卡重测整组 AR 与 Pure，不合并跨设备数据。
3. 范围。只在本实验目录更新 bench.py 和公用配对辅助、新建 pure_cli、pure_paper.py、证据核验与汇总脚本及其测试。保留 python/sglang、旧版任务、历史归档与正式分支。只用实际带 --speculative-algorithm DFLASH2 的 sglang.launch_server 和 /generate 流式服务，另记解析后的 DFLASH 及 DFlash2DraftModel。
4. 验收。2.6B Greedy 与 Sampling 各 15 个整批与 4 个单独 B=4 尾批。四圈 target，自带模板，BF16 optimized，显存比例 0.88。Greedy 0 / top_k=1，Sampling 1.0 / top_p=0.7。每段 SHA、UUID、输入和 MT 二轮历史、停止、计数与时间可追溯。比较旧 Pure v1、Greedy 01ff94f44 或 Sampling 38ef3afe0 LCSH v2 以及 Floodgates fixed/cost，仅各自同卡 AR 计算倍率。
5. 风险。插件作用域、旧 v1 或 LCSH 误入、混合分母、二轮输入偏移、GPU 临时竞争。检查启动命令、实际服务信息、完整权重哈希、四项判空、锁和服务独占，遇外部作业只让出自己的服务。重试保留痕迹。
6. 验证。ruff、compileall、unittest 与 git diff --check。只向 loopspec-test 推送并在新检出 pull，校验解释器与包路径。先检查真实短组，再运行 38 段。复算请求 ID、token、耗时、接受长度及倍率，逐 token 审计 Greedy 首差与停止，检查 Sampling 请求完整性。结果写 $PAPER/<新提交>/，Git 仅收轻量汇总及报告。

- 1/10 A10 通过 Git 从只读起点建立独立检出 /homes/ruoxi07/repo/sglang-fg-01a26ffa-pure，origin 已核对，起点 e6e422b54。新增按旧卡优先、原 GPU 外部占用连续 120 秒后才考虑新卡的派工。已绑定且仍运行的分组占用原卡时，同卡排队不抢跑。预先采用原卡 AIME25 Greedy B=1、HumanEval Sampling B=4 两组作为首批，核验通过后计入正式表，不额外重跑。
- 1/10 本地 git diff --check、ruff format/check、compileall 和 unittest test_pure_paper test_greedy_paper test_greedy_report test_paper_repair test_sampling_guard test_bench test_hybrid 均返回 0。39 项中 38 通过、1 项需远端参考环境。

- 1/10 提交 dcc59dc1c748b0dc6bd72de73d23d3dbbd5a1f08 经 loopspec-test 推送和 git pull --ff-only，四机核对实验检出、包路径和冻结 runtime。A10 远端同组单测 39/39 通过，CHECK_REFERENCE=1。纯基线插件独立安装在 $ROOT/pure-cli/dcc59dc1c748b0dc6bd72de73d23d3dbbd5a1f08，命令仅在 Pure v2 进程生效。release 核实目标与草稿后建立新根 $B=$PAPER/dcc59dc1c748b0dc6bd72de73d23d3dbbd5a1f08。pure_paper.py pilot 两组均完成，A10-7 AIME25 Greedy 30 条，143.863 tok/s、3.117×、接受长度 4.456，首差 6/3446、停止差 0。A11-4 HumanEval B4 Sampling 164 条，429.306 tok/s、2.420×、接受长度 4.009。两组均通过服务、设备和请求核验。
- 12 月 18 日北京时间 23:19–23:23，四机 watch 分别为 A10 1784118、A11 2047032、A12 1918852、A13 2606174。pure_paper.py start 写入两组摘要指纹，A10/A11 各 8 卡已在跑，A11-0 的 BBH Greedy 复用指定 UUID。A12/A13 现场受外部占用或显存超限，未发服务。门槛保持 4 MiB。

### 2/10 实测汇总与独立复核计划

1. 目的。按模式交付 38 段独立 Pure v2、同卡 AR 和四套历史参照，保留真实差异。
2. 步骤。按 release、binding、原始 cases 与设备重建配对。逐请求检查事件与指标，独立重放 Greedy 首差、停止及 Sampling 请求完整性。核实旧分母与二轮上下文。
3. 范围。仅新增 pure_report.py、test_pure_report.py。CPU 审计使用单独的 /homes/ruoxi07/repo/sglang-fg-01a26ffa-gr-report 检出，冻结正在运行的 dcc59dc1c 检出。
4. 验收。30 组、38 行 Pure、38 行同卡 AR、152 行历史对照。完整双模式、全请求全局唯一，正式导出必须先通过复核。只在同卡且相同请求和对话历史条件下给出直接吞吐比。
5. 风险。历史 v1 有未存 SHA 的行，保留空值且只核验真实启动路径。旧 MT-Bench 没有历史摘要时从原文件恢复，历史不同时不算差值。独立写出，不覆盖已有证据。
6. 验证。ruff、compileall、unittest、git diff --check。分段审计后使用 pure_report.py --audit --final 验收全集，校对 NFS 及 Git 文件 SHA256。

- 23:26 四机监控新鲜。HumanEval B1 Sampling 在 A10-1 遇到竞争后保护服务只退出自有进程，未核实请求留在 .rejected，判空后原 UUID 续跑。2/10 首次 git diff --check 检出本记录末尾空行，续记后复查。

- 2/10 本地 git diff --check 复查、ruff check、compileall、unittest test_pure_report 及前述七套测试返回 0。44 项中通过 43 项、仅远端参考 1 项跳过。ruff 自动修复字典表达式后 format --check 返回 1，仅一处换行。未提交中间态，不影响实机测量。

### 3/10 格式复查及验证

1. 目的。消除 2/10 的格式差异，完成原汇总验收。
2. 步骤。重新格式化字典，复查后提交。单独拉取 CPU 验证检出。
3. 范围。仅 pure_report.py 格式，沿用 2/10 的脚本、测试与验收范围。
4. 标准。格式、静态、单测全部满足，最终双模式 38 段通过原始请求核验。
5. 风险。自动格式化可能引入差异，提交前核对变更，保持所有门槛。
6. 验证。ruff format --check、ruff check、compileall、unittest、git diff --check 和远端 pure_report.py --audit，再运行 --audit --final。
- 3/10 本地全部静态检查、编译和 44 项单测返回 0，43 通过、远端参考一项跳过。

- 3/10 提交 dbc0a63b82ed2d9051c439a505923a7ee946fea6 已推送并由 A12 的报告检出 git pull --ff-only，命令返回 0，远端 44/44 项测试均通过。北京时间 23:28，pure_report.py --audit 首轮核验 14 个分段、5,400 个请求，退出 0，日志 $B/audit-R8MZAvu7.log。已结 Greedy 的 584/201962 个位置为首差，1846 对全部停止一致。

### 4/10 单组反复让卡处置计划

1. 目的。A10-1 上 HumanEval B1 Sampling 的新配对 AR 遇到四次外部客户端，避免反复占用临时释放的卡。
2. 步骤。继续保护在跑测量。若再让卡，等 worker 自行退出，确认还未结组、无活动服务且确有新增竞争记录后取得组锁。将未结的原始记录在同一文件系统整体改名，保留 SHA256SUMS。选 A10 另一张符合准入且可获得 GPU 锁的空卡，由原 worker 从 AR 开始重测两方法。
3. 范围。仅运维 dcc59dc1c 的 HumanEval B1 Sampling 组，使用现有 lease、scan、binding、exclusive 和自动派发。保持代码、所有历史数据和其他组不变。
4. 标准。整组在同一 UUID，164 对完整请求。任何已结算组或仍在运行的组均不迁移。
5. 风险。竞争间隙、未完全退出或目录并发写。核实旧服务退出、新卡判空、组锁和 GPU 锁，保留未结证据，绝不向任何外部 PID 发信号。
6. 验证。只读复查卡和端口，核对新旧绑定和摘要，重新运行 pure_report.py --audit。若无新增竞争则保持原卡。

- 4/10 北京时间 23:33。A10-1 第五次外部客户端占用后，自有服务受保护退出。确认源组未结算、源进程与服务会话均已退出、端口空闲，在两张卡和分组的独占锁下将整组原样移至 $B/interrupted-a10-1-1797607980/，117 份文件，含 79 条旧 AR，全部排除。SHA256SUMS 文件摘要 a50ac4295218ddda0f41f97212d732b7fe88dbe78c4073503f670b48c173e058，两次 sha256sum --quiet -c 返回 0。原卡仍可见外部作业。按现有 scan 和 binding 核查 A10-0 GPU-28724466-676c-013c-747a-ae88ed3f11ec，既有控制器已从 AR 派发新组，PID 1873898。没有修改推理和调度代码。
- 4/10 处置验证。23:46 独立审计 $B/audit-XPFtucwP.log 核验 33 段 18,988 条请求，退出 0。23:47 A10-0 新配对已完成，同卡 164 对，输入 5b9c4c45f1df9e103c20b0b07a95d7a0d5a036db7a852284efaf1471fe7b6a1c，AR 46.071、Pure 129.740 tok/s、2.816×、接受长度 3.950。23:57 除 BBH 外所有数据已收齐，$B/audit-CRBab71T.log 的 pure_report.py --audit 核验 36 段 21,316 条请求、144 项对照，退出 0。BBH Greedy 和 Sampling 各有 6511 条同卡原始 AR，均优先 A11 GPU 0，输入哈希 0da09095909a9eae3a199f147ff658e4010703d1d6867fa76570c50803db4d5d。

### 2026-12-19 正式结算，沿用 4/10

- 北京时间 01:15，A11-0 的 BBH Greedy 收齐 6511 对，139.321 tok/s，匹配 01ff94f44 的 46.601 tok/s，2.990×。01:18 第四次独立核验 $B/audit-CXaSr0t7.log 覆盖 37 段 34,338 条请求，退出 0。BBH Sampling 同卡接续，复用 paired-20261217 下的 38ef3afe0 AR，03:19 结算，126.478 对 45.962 tok/s，2.752×。
- 30 组全部完成，零失败。每模式 15 个整批加 MATH-500、HumanEval B=8/16 的 4 个 B=4 独立尾批。四机 watcher 正常退出，controllers、leases 及所用卡锁已释放。03:19 实时查询 A10 和 A11 compute apps / pmon 均空，A12 仍有 8 个计算进程，A13 有 1 个且其余卡 9–11 MiB 超限，均未干预。四台机器复核中断档案 SHA256SUMS 返回 0。
- 实际 sglang.__file__ 为 /homes/ruoxi07/repo/sglang-fg-01a26ffa-pure/python/sglang/__init__.py。SGLang 0.5.22、torch 2.14.1+cu130、triton 3.8.0、transformers 5.19.0。git diff --quiet 分别对照 e6e422b54、01ff94f44 的 python/sglang，均返回 0。38 份 Pure 启动均为 --speculative-algorithm DFLASH2，原生 DFLASH worker 与 DFlash2DraftModel，block_size=8，selector 进入 draft CUDA Graph。38 份 Pure 和 9 份本次 AR 的服务进程、监听端口与判空记录全部核对。47 次准入时 42 次 0 MiB、2 次 1 MiB、3 次 4 MiB，均满足四项判空。
- 正式数据共用 15 张 A100-SXM4-80GB。A10、A11 各 19 段，按主机和物理 UUID 严格配对。24 组 29 段复用 AR，其中 01ff94f44 共 11 段，paired-20261217 共 18 段（8 个 f4df24412、10 个 38ef3afe0）。6 组 9 段在新卡配对测量，均为 Sampling，涉及 MATH-500 B=8/16、HumanEval B=1/16、AIME25 B=1 和 MBPP B=1。原始归档未改动。
- 03:20，A12 以 CPU 报告检出 dbc0a63b82ed2d9051c439a505923a7ee946fea6 运行 "$PY" pure_report.py --audit --final，退出 0，日志 $B/audit-Uzd3uYoz.log。两种模式各 11,840 对，累计 47,360 条唯一请求。复核原始输入、模板历史、UUID、环境、设备、采样参数、结束状态、事件、时间与计数。Greedy 7,856 对逐 token 一致，首差 3,984 / 1,267,991 个可比位置，全部停止位置和原因一致。保留首差，不做未验证的成因推断。Sampling 通过请求完整性复核。
- 15 个整批等权，Greedy / Sampling 接受长度算术均值 4.4094 / 3.9917，同卡整批 AR 倍率几何均值 2.7251× / 2.4569×。比较 Pure v1、LCSH v2、FG Fixed 和 Cost-Aware 共 152 项，各自原始 AR 已复核。相同 GPU 与输入上 Pure v2 对 Pure v1 为 1.584×（4 组）/ 1.529×（6 组），对 LCSH v2 为 0.702×（15 组）/ 0.734×（9 组）。旧 Pure v1 的 26 个历史分段未记录逐行哈希，保留缺失。其余 12 段原 SHA256 为 82de99a05300009e2c8c4d2d75de1cc57d633c81d04b3c74028304b7db44d49e。38 段新 Pure 均为 a93330778835c7962924a322a62b5f57e3a8fc0d513c5d31e4f027b9a2ca5a6c。
- 正式根目录 /homes/ruoxi07/local/lcs/data_for_paper/dcc59dc1c748b0dc6bd72de73d23d3dbbd5a1f08/。下表列出 summary/ 文件，前三份通过同一长连接读取并在本地 pure-dcc59dc1c/ 校对字节摘要，逐请求首差只留 NFS。报告发布到本次归档 reports/<报告提交>/，由 reports/current 指向该快照。

|文件|数据行数|SHA256|
|---|---:|---|
|pure-dflash2-v2.csv|38|2a500fb0c8ee04646aad287892671b19dc7869f3d7f49e35d5bfc97927d03e83|
|ar-pairs.csv|38|22d795bea0ff9a51084312a76d6cef43455e2e6c4959d1bd9ac5043ab5b9c809|
|comparison.csv|152|dd8f7e00d6861cd2dc2cef8fa79bec5c539b73d6a776816d3ae970961004ab3c|
|greedy-first-differences.csv|3984|34c9f38d44afc16f2678ce5f8408721a12fa560860d78f22a7f4c81b82e9dc8c|
