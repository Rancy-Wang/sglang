# 三模型原生 LoopCache auto，Greedy 2048

2026-12-25，新任务独立预算 1/10。起点 `dadee94fb2241dbb4a9517c48ce514f7e48ee988`，已执行 `git pull --ff-only origin loopspec-test`，返回 0。并行窗口及本地已有无关改动均保留，按路径提交。仅开发和同步 loopspec-test，不改正式分支、权重、官方实现、Track A 或 Ouro 10/10 实验。两端只读官方版本 e8bb649c260dce7ece85958ce1288b131596c74e。

## 1/10 六项修改计划（实施前）

1. **目的**　补齐 Huginn-3.5B、Raven-Llama-3.2 与 Dory 1.0-4B 的 2K Greedy 论文主表。官方 LoopCache 支持 Ouro 和前两个 R32 模型，后两种 R32 在 tuned 下为 M1 dynamic 与 M2 cyclic，无 M3 shallow KV。Dory 是 SGLang 原生公平扩展，单独标识，不声称官方支持。保留 Ouro 036086449b 的 M1/M3 auto 行为。
2. **步骤**
   - 对照官方 config.py 和 batching/{model,dynamic,decoder}.py。RavenForCausalLM 的两模型使用 32 圈、位置键控初始化与持久 injected，稀疏 prelude 只算新 lane，adapter 拼接 hidden 和 injected，Huginn 在 post 前额外归一化。可信 pre 与投机 pre 按未发布槽位隔离，post 只允许完整深度提交，草稿读出不得污染已验证 KV。Huginn M1 为 draft_depth=4、width=9、always，M2 为 draft_depth=4、max_active=min(16,256//B)、cost、work_penalty=0.1、readout_interval=4、sparse_prelude、draft_full_layers=0、split_size=512。Raven M1 为 draft_depth=1、width=33、基于隐态变化选 16 行、patience=2，M2 为 draft_depth=4、max_active=min(8,256//B)、cost、work_penalty=0.1、readout_interval=8、sparse_prelude、draft_full_layers=0、split_size=2048、gqa_query_block=8。按 B=1/2/4/8/16 及 2048 输出实测标定 auto。
   - Dory 仅允许四圈 per_loop 和 post_kv_repeats=1，复用原生 prepare、advance 与 finish，保留 g_proj、wide_unit、nGPT alpha 和交替 MLP。共享前缀、tail、exact_trusted 和 pre/core/post 均保留逐层、逐行的 1024 滑窗或全注意力。以 depth=4、draft_depth=1、width=max_active=5 比较 M1 margin=0.125 与 always、M2 无浅层，可选 M3 消融。标定同样的 B 与长度。
   - 通过门禁的轨道可先占 13–14 卡扫表，保留 1–2 卡给另一轨道。仅经 X5 复用 A12 GPU 0–7、A13 GPU 1–7，禁用 A10、A11 和 A13 GPU 0。共享 UUID 锁、空闲复查和外部竞争退避。归档在 /homes/ruoxi07/local/lcs/data_for_paper/max2048/loopcache-auto-3models-<runtime_sha>/ 或按 raven-huginn、dory 分 SHA 隔离。
3. **范围**　python/sglang/srt/speculative/loopcache/ 的 config、method_config、worker、dynamic、pipeline、attention、routing 及必要的独立模块，kernels/ops/attention/loopcache_attention.py，srt/configs/dory.py，按需使用 recurrent_runner 和 models/{raven,dory} 现有接口，配套单测及本任务目录。不改 AR、LoopSpec、LCS/H、DFlash2 算法。
4. **成功标准**　Ouro 原有 LoopCache 回归全过。两种 R32 同卡对官方 M1/M2 速度至少 0.90×，核对发射长度和 step。三模型相对同卡 SGLang AR 短长输入参考零首差零停位差，高速口径保留误差审计。SPECVQ_REQUIRE_CUDA_GRAPH=1 时回放 100%，无 retraction。Raven/Dory B=16×2048、Huginn B=8×2048 和 B=4 尾批合规，42/42 单元可追溯。
5. **风险**　防 pre/post、depth、branch、拒绝分支及 pad 行污染或泄漏，Dory 超 1024 滑窗静默错误，Huginn 80GB 容量不足，另一个窗口并发提交。锁定实际运行 SHA、设备和输入，容量不足不降并发或截断。
6. **验证**　运行 ruff、compileall、LoopCache 原单测及新单测。只通过本地提交推送和 NFS 独立干净 Git 检出核对 HEAD、sglang.__file__、环境和冻结输入。GPU 对照短 prompt、1200–2048 长 prompt、图回放、吞吐、正确性、KV 隔离和满载。通过后在每一 UUID 上依次执行 AR 和 auto。只运行 AIME25、MT-Bench、HumanEval、MATH-500、MBPP、GSM8K，完全排除 BBH。两种多批集 B=1/2/4/8/16，B=8/16 独立 tail B=4，其余 B=1。采用 Track A prompt、chat template、stop ids、HTTP SSE、32 token 预热，Greedy T=0、k=1、p=1、正式 2048，MT-Bench 第二轮沿用同卡 AR 第一轮历史，Huginn 第二轮预算 min(2048,max(1,4096-prompt_len-16))，B=16 full AR 不可容纳则标 capacity，保留 tail。每模型 14 单元，导出同卡主表、状态、请求首差与停位、prefill/decode/E2E 耗时和 token、whole/live 吞吐、倍率、loopcache_method、m1/m2/m3_steps、gamma_per_tick、depth_equivalent_gamma（32 或 4 倍）、num_retractions。保留证据以合入论文表。

## 现场核验

20:56 +08，经 X5 核对 A12 0–7 显存 0 MiB、A13 1–7 为 9–13 MiB，全部 0% 且无 compute app，pmon 空。两机同一 NFS s1-ib:/data_raid5/NFS/home，Track A 清单 d10137c0ea0ea5743f51e4e85d2ecda45e2b0571 可读。正式派工前需重新核实。实验日志 /homes/ruoxi07/experiments/loopspec/2026-12-25-loopcache-auto-3models-2k/。

### 1/10 验证与裁决

- 基准驱动 c284ea36df，运行时 a3bac41235。两机分别核对干净的 sglang-01a26ffa-lc3-rref 和 sglang-01a26ffa-lc3-r1、git HEAD 与 sglang.__file__。共用 /homes/ruoxi07/experiments/loopspec/2026-12-04-ouro-dflash2-b8-full/venv/bin/python，CUDA 13 依赖及兼容库来自 tp2-20261106/environment。仅 A12、A13 合规卡，在官方加载前核对跟踪文件与版本。官方以位置索引 FP32 state_bank，SGLang 复用本机 AR 的 position 初始化（种子、位置及 token 键控，同一请求跨批一致）。二者随机流不同。官方基准验证速度和调度轨迹，逐词一致性以同卡 SGLang AR 为准。
- 本地 uvx --offline ruff check 及 python -m compileall -q（本任务目录、变更模块）退出 0。test_injected.py 三项 CPU，Ouro test_auto.py 六项 CPU，原 M1 轨道六项单测均通过，退出 0。A13:5 kernels.py r1-k 5 复跑含 GPU，Ouro 7/7，新 4/4，退出 0，含 D=256、16:4、乱序物理槽、前缀 1022/1350、全注意力和 1024 窗口的 SDPA 对照。额外执行旧 Ouro 目录 unittest discover，22 项中 20 成功、1 GPU 跳过、1 个交接工具 fixture 缺少 incidents 父目录而报 FileNotFoundError（退出 1）。在未改的 dadee94fb2 git archive 复现同一错误，仅为本地临时 fixture 建立父目录后两个交接用例均通过，未修改旧任务。
- baseline.py ref2048 INDEX MODEL B 2048 在 A12:0–3（Huginn 1/2/4/8）、4–7（Raven 1/2/4/8）、A13:1（Raven 16）共 9 次均退出 0。原生 gate.py r1-perf INDEX MODEL B speed 2048 1,2（部分逆序），另有 r1-more、r1-margin。Raven B=1 的 M1/M2 对官方为 201.27/124.76 和 91.41/47.38 tok/s，B=16 为 890.89/365.93 和 673.44/485.47。Huginn B=1 为 38.29/32.10 和 66.09/31.40。Dory B=1 M1/M2 为 72.44/48.23。A12:7 在第二个服务启动时侦测到外部 PID 3580807，守卫退出 1，本服务退出 -15，不使用中断点。改在 A12:5 先独立重跑 refB，不跨卡配对。其他既发任务保留原始证据。
- gate.py r1-strict INDEX MODEL 2 audit 64 ar,1,2,auto --strict。Huginn M1 短、长和双行均零差，M2 双行出现首差。Dory M1/M2 长输入第 48 个输出首差，M2 双行亦有首差。Raven 短题首个 token 128001 停止，吞吐为 null 的打印异常导致该驱动退出 1。严格门禁未通过，本轮不启动正式表。

## 2/10 六项计划

1. 目的　保留所有第一轮失败证据，修正严格参考形状、零解码统计、auto 标定及完整门禁。
2. 步骤　参考模式下限定 packed GEMM 的 M 为同卡 AR 请求数，统一静态分片，检查长输入与自然停止。对 M1 多 tick 输出逐位置记账，停止后不计入接受数。用同卡重配 Raven B8，Dory 增测 margin，按每模型实测选 M1/M2。补正式驱动和封板核验。
3. 范围　仅 loopcache 模块和本任务目录，不修改旧测试、其他算法或历史数据。
4. 标准　沿用 1/10 所有成功标准。首 token EOS 保留空速率。严格参考数值设置不得进入优化模式或正式表。
5. 风险　控制图内存、切换后未发布 KV、B=16 容量、额外训练任务竞争、跨卡错配。
6. 验证　ruff、compileall、CPU/CUDA 回归，独立 SHA 检出后逐模型运行 gate.py 的严格与普通 audit、满载 speed、同卡 M1/M2 表。双机 UUID 锁和核验通过后方可派发正式单元。

### 2/10 验证

- 6673c27d28，python/sglang tree 32e539173fd9186bab84faf017bc49e1cf51e1da。本地编译、ruff、三组离线测试退出 0，双机 sglang-01a26ffa-lc3-r2 运行包与 HEAD 一致。A13:5 kernels.py r2-k 5 退出 0（7+4）。A12:5 的 refB 和 r2-speed/raven-8 配对退出 0。在该 UUID 上 M1/M2 为 713.59/523.27 tok/s。A12:3/6 的 Huginn B8/B4 满载 auto 分别 214.31/152.44 tok/s。A13:1/7 的 Raven/Dory B16 auto 分别为 876.11/612.58 tok/s。输出 32768，回退 0，图内请求 tick 完整。
- A12:2 严格 Dory M1 在短、续写、1280、双行输入首差和停位差归零。A12:1 及 A13:6 的 Raven audit 驱动在首个输出即 EOS 时收到真实的 steps=emitted=0 日志。基础汇报已接受 null 吞吐，请求级 gamma 仍对 0 作除法，两个驱动均退出 1，保留 r2-strict 和 r2-fast 证据。r2-cal 是 6673c27d28 的并行复测。该失败不改变 R32 的 dispatch 或权重配置。

## 3/10 六项计划

1. 目的　补齐仅预填充请求的遥测并验证所有门禁，完成六集调度、封板和导出。
2. 步骤　对零步请求要求零发射、零接受、零验证，gamma 缺省，保留自然 EOS 与独立固定长度续写，分开统计真实停止和满载。重跑 Raven 严格与高速审计。对同一实际运行时比对官方调度轨迹与实测速率。
3. 范围　仅当前任务目录的统计、测试、门禁和正式驱动。运行时代码保持第二轮版本。
4. 标准　同 1/10。三模型严格模式零首差和停位差，高速另报，准入按原设备，图回放无缺失，实测对应同一物理卡。Huginn full B16 启动 AR 实测 KV 容量不足才记 capacity，tail 正常执行。
5. 风险　日志迟到、零分母、重启后错配、竞争数据误入和运行时漂移。仅发布 guard 复核的完整请求，检查实际运行时代码树，归档以完整 SHA 区分。
6. 验证　ruff、compileall、unittest，NFS 独立 checkout 核实 import 与运行时 tree。controller 启动前核验不可变门禁数据，定期导出点位、状态和真实审计。

### 3/10 验证

- 提交 0aae226628、91c4c4d9e0，均与第二轮相同运行时代码树。ruff、compileall 与 CPU 的 test_injected、Ouro test_auto、旧 M1 和 test_contract（含零步）退出 0。python -B replay.py ../LoopCache-official 在同一隐状态序列下对照 e8bb649c26 上游 DynamicDecoder.cycle 和 CyclicDecoder.tick 逐步轨迹，每模型每方法 512 tick，每次三行。所有字段、提交计数与输出一致。该 CPU 验证不替代真实模型对照。
- A13:3/6 的 gate.py r3-strict/r3-fast INDEX raven 2 audit 64（严格带 --strict）均退出 0。Raven 首个 token 即 EOS 的样本不计算 gamma。A12:0/2 的 r2-strict、A13:2/4 的 r2-fast 也完成。按 M1、M2、auto 各含 short、continued、long、paired，严格组 36 次共 2691 个输出 token 的首差与停位差均 0。高速组中 Huginn、Raven、Dory 分别 3、6、3 个请求首差，停位差均 0。
- 91c4c4d9e0 的额外诊断 margins.py r3-margins 复查 A13:6 时，已启动监听后再次调用动态端口选择器，访问错误的空闲端口，退出 1。另本地新增 test_paired_reduction 模拟 SSE 未提供 scheduler 的 prefill 时刻，Track A 校验拒收，退出 1。原始服务门禁数据不受影响。本轮未启动正式任务。

## 4/10 六项计划

1. 目的　补齐常规模式首差分数证据，验证端到端配对导出并上线。
2. 步骤　由该服务 preflight.json 读取真实端口。模拟请求补完整 scheduler 时间戳，测试拒绝 UUID 错配。独立目录复测首差，同 runtime tree 复核严格与高速数据，核验速度、容量与所有封板条件。
3. 范围　仅当前目录 margins.py、test_contract.py、certify3.py 和 campaign3.py。继续冻结第二轮运行时。
4. 标准　沿用第一轮标准。差异逐项记录同卡 AR 共同前缀的 top8 及 BF16 ULP 间距，测速独立。封板必须通过完整性检查。
5. 风险　防诊断请求污染测速、服务错连及共享分支运行时漂移。仅访问受控服务，不改变历史 JSON。
6. 验证　ruff、compileall、CPU 轨迹与单测，两机同 SHA，A13:2/4/6 复查，A12 完成 Huginn B1 速度核验。控制器按冻结清单独占 UUID 并核对每个方法和 tail，定期导出。

### 4/10 验证与正式启动

- 固定实验 SHA `5a2d5395436db342ae17e18a168513fe2c9125c4`，与 6673c27d28 的 `python/sglang` 树完全相同。双机 git pull 后核实 `/homes/ruoxi07/repo/sglang-01a26ffa-lc3-r4/python/sglang/__init__.py` 和 HEAD、分支、工作树，退出 0。正式服务与已测模型实现保持一致。
- 本地 uvx --offline ruff check、compileall、test_injected.py、旧 Ouro test_auto.py、M1 单测、test_contract.py 共 20 项 CPU 通过，2 项 GPU 跳过并在同运行时 r2-k 实测通过。新配对测试涵盖零解码请求、错误 GPU UUID 拒绝、断点续跑、六集/尾批、Huginn 历史预算。CPU replay.py 复验退出 0。未改旧 Ouro 目录。
- A12:0 上 gate.py r2-cal 0 huginn 1 speed 2048 1,2 退出 0，完成全部九组 R32 同机同卡对照。A13:1/2/4/5/7 以相同运行时执行 gate.py r3-dory INDEX dory B speed 2048 1,2,margin，均退出 0。A13:2/4/6 执行 margins.py r4-margins INDEX MODEL 2 SOURCE，均退出 0。分数重放仅用于解释首差，不计入性能。12 项全部复现原 AR 赢家，6 项同分、3 项相差 1 BF16 ULP、3 项约 1.13106 ULP。参考模式 0 首差、0 停位差，高速模式 12/45 请求首差，0 停位差。相同用例跨方法重复，不能把 12/2691 解读为独立 token 错误率。
- [门禁表](GATES.md) 和四份 gate-*.csv 保留 UUID、路径、数据哈希和对比。Huginn/Raven 的 M1 与 M2 对官方整批吞吐比为 1.195–2.410×。实际模型的最大请求步数与官方整批步数存在区别，例如 Huginn B1 M2 为 8992 与 12672。官方与 SGLang 随机流和停止轮询粒度有别，不能声称实机轨迹完全相同。共同输入状态下逐步一致，逐词正确性由同卡 SGLang AR 验证。Dory 是原生扩展，无官方吞吐分母。正式采用 Huginn M2、Raven 和 Dory M1，均由 auto 选择，所有满载门禁 0 回退、请求 tick 全部回放。
- 21:34 +08，campaign3.py init 3models 初次因 A12 的 NFS 负缓存尚未看到 A13 最新诊断文件而返回 1。双机核对三个 done.json 的 SHA256 完全相同后原提交重试返回 0。Transformers 对 Dory tokenizer 打印 regex 兼容提示，保留 Track A 原 tokenizer 与 chat template、输入 IDs 和哈希，不改变预处理。清单 `35407b227b09ae8f8f755316640c5c435d0296de48f3a5fdf2a0fc9bf86e8186`，gates.json `7c0b4c7b7fe65408220ce171b7a28a3e819edd53a8b74ad7417ea6c92a9c34f2`。
- 21:35 +08，A12、A13 在以上 r4 检出执行 `campaign3.py control 3models`，PID 3758144、1585486，日志在实验目录 r4-control-a12.log 与 r4-control-a13.log。共享 Track A 的 UUID dispatch 锁和设备锁，守卫检出外部竞争立即退避。A12 的 0、6 首次队列锁竞争返回 75，自动重试正常。A12:7 外部任务释放后经准入重新加入。21:36 双机已绑定 15/42 个不同单元和 15 个不同 UUID，27 待派。A12 仅 0–7，A13 仅 1–7。无 BBH，无 Sampling。
- 归档根目录 `/homes/ruoxi07/local/lcs/data_for_paper/max2048/loopcache-auto-3models-5a2d5395436db342ae17e18a168513fe2c9125c4/`。正式汇总由 A12 按 42 个单元、54 个独立分段、108 个方法段滚动导出。Huginn B16 full 须经 AR 实测 KV 不足才计 capacity 和 blocked_ar，禁止补写吞吐。全量完成前所有进度均为快照。门禁成绩不填正式主表。

## 5/10 六项计划（仅本地收尾）

1. 目的　长时间服务运行期间监测结算，在所有正式结果完整后校验并同步，避免误发布空表或中间点。
2. 步骤　借鉴旧任务 finish.py 的只读 ControlMaster 通道和逐项封存验证。固定第四轮根目录，按 manifest、binding、point、seal、CSV 交叉检查。仅在 42/42 和 108 个方法段完整时提交结果。
3. 范围　新任务的 finish3.py、test_finish3.py 及记录。只在本地运行，不改动正在使用的 checkout、模型、调度器或旧任务。
4. 标准　只接受 54 对同一 GPU 与输入的结果，正常段零回退且回放完整。仅允许 Huginn B16 full 发生 AR 容量不足，不能填入伪造速度，须保留两种方法的 B4 tail。可读未完成快照，但未完成不发布。
5. 风险　长连接失效、NFS 发布期间并发更新、另一窗口在同一分支写入。没有存活的 X5 和 A12 master 时禁止新登录，归档或目标文件冲突时停止发布；不动他人文件。
6. 验证　本地 ruff、compileall、unittest，包括模拟完整封存、损坏哈希、配对错误及未完成拒绝。经现存 X5 和 A12 master 读取正式快照，持续跟进直至全部结算。

### 5/10 检查与接续

- 21:41 +08，15 个 UUID 均已有正式 AR 请求返回，progress.json 累计 119 批次，未见竞争退避，仍为 15 绑定、27 待派、0/42 整组。该数字是批次级快照，不作方法段统计。
- 本地 uvx --offline ruff check、compileall、test_finish3.py（3/3）、test_contract.py（5/5）、git diff --check 均为 0。只读 `finish3.py "$HOME/.ssh/ls-01a26ffa-lc3"` 对实际 NFS 快照与四份导出重新计算核对返回 0。该程序不启动 GPU，`--watch` 通过已存活的 X5、A12 master 每 300 秒读取状态，完成后复核清单哈希、设备绑定、输入、全部封存、回放和导出，限定 Git 路径与目标分支。若连接失效或检测到分支/文件冲突，保留服务端数据并停止本地发布。重启前先检查现有 watcher，勿重复。

## 6/10 用户收缩范围后的六项计划

1. 目的　2026-12-25 21:47 +08 用户要求撤销三模型自定义批量负载阈值与 Cyclic 实现。仅验证既有 LoopCache auto 的短输入 M1，禁止新算法、定制核、批量交叉点搜索、Dory M3 或 margin 消融。保留 1–5/10 证据，原先策略与成绩仅属历史，不混入新结果。旧 Ouro 10/10 任务不修改。
2. 步骤　先停旧控制器和旧本地发布进程，核实身份后结束旧任务服务，原始 AR 文件完整保留。以 036086449b 原文件恢复 attention kernel 和 Ouro 分支，移除独立 injected graph 与 attention 实现。非 Ouro 按长度小于 8192 选 M1，达到 8192 选 M2 的原版规则，服务对未接入的 M2/M3 明确拒绝。通过原 _dynamic_step 使用原生 RecurrentRunner.prepare、execute_core、finish，仅接线 fresh prelude、injected、原版 Raven top-16 readout、私有槽位和原生图。仅测试本次 auto；两种 R32 与同卡既有官方 M1 对照，不启动新 M2/M3。
3. 范围　仅 srt/speculative/loopcache/{config,method_config,worker,dynamic}.py 的必要接口与删除本任务自建 injected.py、injected_attention.py，恢复 kernels/ops/attention/loopcache_attention.py，保留 srt/configs/dory.py 的模型放行。适配本任务测试、门禁、报表、收尾脚本。不得改其他模型、原生执行器或算子，不改官方实现及任何历史 NFS 归档。
4. 标准　恢复文件与 036086449b 逐字节相同，Ouro 回归全过；3 个模型 6 集全 Greedy auto 仅 M1，M2/M3 tick 为零。参考短长及多行匹配同卡 AR，常规模式如实记录，零回退，原生 CUDA Graph 必须回放，报告同卡官方 M1 吞吐比和行为对照。保留 0.90× 目标，若有差距不得以改写算法追速。Huginn B16 仅在原生 AR 实测容量不足时记 capacity，tail 正常跑。
5. 风险　共享分支、旧控制器再派发、选中行错误、拒绝槽残留、不同提交混用、速度与官方存在差距。NFS 独立归档，以同 SHA、同 GPU 串行 AR + auto 重做。不改旧记录，不以旧版 timing 拼接当前倍率。
6. 验证　git diff 036086449b 对照、ruff、compileall、CPU 原版逐步状态对照和单测，干净 git push/pull 后 A12 0–7、A13 1–7 的受保护服务同卡短长审计（含 Dory 1280）、满载、图回放与归档核验。只允许前述 42 单元，无 BBH。若门禁失败保留日志，区分接口错误和未达速度目标。

- 已核实停止旧版发布程序、两机旧控制器及 15 个本任务服务。13:52 UTC 旧目录服务 exit.json 共 15 份，无旧控制器或 worker。保留未结算 AR 和全部历史文件，旧 5a2d539543 的 M2 相关数据禁止入新表。A12 0–7 为 0 MiB，A13 1–7 为 9–13 MiB。
- 本地核对 git diff 036086449b 的 loopcache_attention.py、attention.py、routing.py、pipeline.py 为空，method_config.py 仅增 Dory 与非 Ouro 长度分支 1/2。Ruff 全路径退出 1，恢复的 method_config.py 及原 036086449b 两者各有相同 4 条 C408 和 1 条 SIM102，保留封板原文。其余文件 Ruff 退出 0，compileall 退出 0。test_injected.py 4/4，旧 test_auto.py 6/6 加一个待 GPU 项，旧 M1 单测 6/6，test_contract.py 5/5，replay.py 对官方 M1 各 512 步一致，均退出 0。仅严格审计使用实验目录 reference_service.py 对齐投影行数，普通运行不用该启动器。

### 6/10 实机验证

- 运行时 5c155d8bf70493282451e8aee18f3f3e18fcc1f9，python/sglang 树 2f8b5b0e560775e3628fdf7c12fd29d136a64c80。推送、X5 跳转 Git 同步、双机核对干净 /homes/ruoxi07/repo/sglang-01a26ffa-lc3-r6 与 sglang.__file__ 均退出 0。日志在本任务远端目录 r6-*。A13:5 kernels.py r6-k 5，旧 Ouro test_auto 7/7 与新测试 4/4，exit.json 均为 0。
- gate.py r6-speed INDEX MODEL 1 speed 2048 auto，同卡同输入 ref2048 的 M1。A12:0 Huginn 31.5944 tok/s，对官方 32.10 约 0.984×，9202 对 8636 tick。A12:4 Raven 141.6707 对 124.7560 约 1.136×，3101 对 3040 tick。每请求 2047 个 decode token，均 100% graph。官方原生计时与服务 HTTP 整批计时分别报告。两者随机初值与停止轮询不同，不能由步数估计逐 token 等价性。
- A12:1/2/3 分别执行 Huginn/Raven/Dory 的 gate.py r6-strict INDEX MODEL 2 audit 64 ar,auto --strict。A13:2/6/4 对应 r6-fast 常规模式。高速首差 1/2/1，停位差均 0，另用原卡 margins.py r6-margins INDEX MODEL 2 r6-fast 复核。A12:5/6、A13:1/7 的 r6-load 为 2048 强制长度满载。实测结束时补记完整结果。只有 M1，未运行 M2/M3。
- 补写实验侧记录式 KV 测试时，ruff 报 B023（循环体内部函数捕获变量）。下一轮只修测试及落盘核验，不再动模型接线、调度、算法或 kernel。

## 7/10 实验工具六项计划

1. 目的　核验现有 M1 的预处理、核心及后处理槽位在拒绝时的所有权；仅接受新提交的门禁、M1 请求和完整同卡主表。
2. 步骤　独立每模型测试夹具，强制两次末圈纠错，标记两个请求中所有写槽和深度；只认 5c155d8bf7 的 gate 及相同 python/sglang 树，更新发布校验和历史标识。
3. 范围　仅本任务目录 test_pages、certify3、campaign3、baseline、finish3、test_finish3、记录与导出，绝不改变运行时。
4. 标准　三模型 KV 测试、参考长短输入、负载、官方速度、首差复核通过。零跨 SHA、跨卡、跨方法串行统计。所有有效步均为 M1 graph 回放。
5. 风险　注入生命周期、负缓存、外部竞争、发布旧归档。保留原始证据，版本目录隔离，冲突或权限不匹配即停止该写入。
6. 验证　ruff、compileall、unittest、同卡服务日志与逐行原始 JSON 复验。A12 原生包环境 CPU 执行 test_pages.py，核验后才运行 campaign3.py init、control 3models，最后同步轻量快照。

- 7/10 本地 uvx --offline ruff check、compileall、test_injected.py、test_finish3.py、test_contract.py、git diff --check 均退出 0，三套本任务离线测试合计 12 项。test_pages 需要完整 SGLang 依赖，在 A12 的已核验环境运行。旧报告移至 historical-5a2d539543/，历史与最新口径分开。

### 6/10 尾项与 7/10 上线

- r6 的 6 对同卡服务审计完成。严格参考 15 条 897 个输出 token，首差和停位差均 0，包括三模型各一条 1280 token 输入。常规高速同为 15 条 897 token，4 处首差，0 停位差。三个 margins.py 原卡复核完成，Huginn 为同分，Raven 一处同分及一处 1 ULP，Dory 长题零起第 47 个位置为 1.13106 ULP。重放时 AR 胜者均相同。结果见 [GATES.md](GATES.md) 和 gate-*.csv，保留完整差异，不改精度。r6-load 四项输出 8192、16384、32768、32768，峰值分别 4、8、16、16，共 185426 请求 tick，全部图回放，0 回退。所有 r6 审计、吞吐和容量的服务 exit.json 均为 0，无外部争用。
- 旧 Ouro 的 22 个用例中，测试工具 test_handover.py 的原始临时目录缺少 incidents 父目录，见第 1 轮记录。仅在本地临时测试夹具补建该空目录，保留原断言，21 项 CPU 通过、1 项 GPU 由 r6-k 单独实机通过。未改封板目录。另一个旧 M1 轨道 6/6 通过。
- 7/10 驱动提交 `7571935bdebaff816f67691690046e0028a350e1`。双机 Git 拉取、工作树及包路径验证均退出 0，运行树和 6/10 完全一致。A12 的 sglang-01a26ffa-lc3-r7 中执行 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 的 test_pages.py -v 退出 0，真实 _dynamic_step 调用记录式执行器，三种模型的双行错根替换、全部深度、pre/post 映射及 pad 零槽断言通过。数值与模型行为由同卡服务审计覆盖。
- 22:02 +08，A12 的 `campaign3.py init 3models` 退出 0，核验所有输入、逐项门禁和物理卡。Transformers 对 Dory tokenizer 发出正则兼容警告，沿用 Track A 原模板、冻结输入 ID 和校验哈希，未改模型文件。新归档 `/homes/ruoxi07/local/lcs/data_for_paper/max2048/loopcache-auto-3models-7571935bdebaff816f67691690046e0028a350e1/`，A12 和 A13 读到的 manifest.json SHA256 均为 `538b70322b46e9d3628ac3a7e080f44200b1998cf50fc9be71489e4f1076c73d`，gates.json 为 `362aca3baed3595ef7a0f6f90e21b25feab438ab8f52e45be1822eb4c067d5d1`。
- 双机均在 r7 检出运行 `campaign3.py control 3models`。A12 PID 3945065，A13 PID 1713368，分别记录于实验目录 r7-control-a12.log、r7-control-a13.log 和归档内 heartbeat-a12.json、heartbeat-a13.json。22:03 已认领 A12 0–7 和 A13 1–7 共 15 个唯一 UUID、27 单元待派。A12:7 的 Huginn MT-Bench 绑定期间出现外部计算进程，首次准入拒绝，后续服务启动遇竞争自动让卡，进程返回 75。核验旧会话、UID、服务日志 inode、cwd 与 pidfd 后只对该次遗留的私有 detokenizer 发 TERM，资源跟踪器自行退出，未向其他进程发信号。绑定保留，按判空机制原卡续跑。
- 22:05 +08，14 个运行中的 AR 服务 GPU 利用率 96–99%，A12:7 持续避让。已抽取当时全部 26 份完成原始批次逐一核验运行提交、输入及绑定，0 回退。整组 0/42，已结算方法段 0/108，首批 15 个绑定和 27 个排队见 matrix-status.csv。运行中的批次不折算成方法段。发布脚本 finish3.py 绑定 r7 及新清单，读取实际 NFS 快照、复算 4 份导出退出 0。最终发布依赖本机在线、复用的 X5/A12 连接存活和无冲突的 loopspec-test，断连不能据此判定服务端停止。

### 第 7 轮正式实测中期快照

- 2026-12-26 06:02:47 +08，运行提交不变。A12:7 重新满足判空后已在相同 UUID 续测并结算 Huginn MT-Bench，保留此前一次自动退避的原始记录。15 卡并行，21/42 整组、52/108 方法段，36 已绑定、6 待分配。原始服务日志、绑定和数据均保存在上述 NFS 归档。finish3.validate(complete=False) 逐项核对清单、同卡输入、请求、tick、哈希和导出，返回 0。四份中期轻量导出随本次提交同步。更新本机发布监听基准时服务端未停机。
- 已有 22 个实际配对段共 6296 个请求，4195 条首差，2238 条停位差，0 回退，所有已核实 LoopCache tick 均为 M1 CUDA Graph。另有 Huginn MATH-500 B=16 full 的 AR 可用 24114 个 KV 槽，首批上限所需 34640，标记 capacity，M1 标记 blocked_ar，均无吞吐和倍率；同卡 tail B=4 的 M1 为 67.4362 tok/s、2.1430×。
- Dory HumanEval B=1（164/164 有首差，42/164 有停位差）与 MT-Bench B=1（158/160、43/160）在长输出下存在广泛轨迹分叉。仅做输出审计，未跨卡计算速度。用 Track A d10137c0ea 及 Dory 增量 6dbf9f2b45 的原始记录对照，三份 AR 输出逐条相同。共 322 条首差中，216 条与至少一个既有方法在相同位置分叉且选择相同 token，246 条首次分叉时输入加共同前缀长度小于 1024。无法据此将全部首差归于滑窗或 BF16。严格参考短样本零差异仅代表门禁样本，高速结果不宣称逐 token 相同。所有首差位置、两种后续序列及停位记录继续留在各自的 audit.json 和 raw/。

### 第 7 轮 36/42 快照

- 2026-12-26 07:35 +08，finish3.validate(complete=False) 与四份导出逐字节核对通过。98/108 方法段，45 个实测配对段，10693 条配对请求，6728 条首差，3786 条停位差。16922059 个 M1 请求 tick 全部图回放。Huginn 两个 B=16 整批均记录 AR 容量不足，HumanEval 为 24115/34665，MATH-500 为 24114/34640，两个 4 条尾批均已同卡结算。其余 6 个单元仍由原 A12 进程运行。

## 8/10 首差独立审计六项计划

1. 目的　量化正式长输出在第一次分叉时的同卡 AR 分数差，核实短门禁的证据适用范围。
2. 步骤　仅对已结算的三模型 HumanEval B=1 与 Dory MT-Bench B=1，按正式输入、原 AR 第一轮历史和原 GPU 重放 AR 至首差，核对共同前缀、胜者与前八候选。分开统计精确同分、分数差及未复现情况。
3. 范围　本任务目录的 score_first.py、单测、审计 CSV 与记录。只复用现有 AR 审计选项，不改 LoopCache、kernel、调度、权重或 7/10 正式归档。
4. 标准　逐条对齐全部 449 条首差，确认输入、双侧输出及绑定，零回退。未复现或超出前八者明确单列，不填零。无新增吞吐或倍率。
5. 风险　AR 重放与原运行数值可能不同，分数差只代表相同上下文的重放值，不能等同于误差成因。每卡加共享锁与外部竞争退避，正式执行器不动。
6. 验证　本地 ruff、compileall 和 unittest，Git 同步后复核运行树。仅在 A13 的原卡 1/5/6/7 判空后运行 score_first.py r8-scores INDEX MODEL 1 DATASET。结果写入实验日志目录，复核服务退出、请求哈希、分数记录数与状态分布。

- 8/10 本地 uvx --offline ruff check、compileall、unittest discover -p test_scores.py（2/2）以及 git diff --check 返回 0。直接核对工作区 python/sglang 时有 4 份无关的多模态技能文档差异，未暂存、未修改。核对 7571935bde 到当前 HEAD 的 python/sglang 已提交树返回 0，无差异。

### 8/10 验证与第 7 轮正式进度

- 诊断提交 4c8d2c8942a01967c0ee78092ba0c685902b58e9。Git 推送和双机核验退出 0，路径 /homes/ruoxi07/repo/sglang-01a26ffa-lc3-r8，sglang.__file__ 与 python/sglang 树符合预期。A13:1/5/6/7 各自校验原卡和封存哈希，通过共享锁与空闲守卫后执行上述 score_first.py 命令。四服务 exit.json 均为 0，未出现竞争，完成后显存分别回到 10/13/11/12 MiB，利用率为 0%。不触及 0 号卡。
- 原始审计在 /homes/ruoxi07/experiments/loopspec/2026-12-25-loopcache-auto-3models-2k/r8-scores/。核对四组 449 条首差索引、前缀、重放胜者、输入哈希、设备和分数，均有两候选分数，0 回退。69 条同分，311 条非零且不超过 1 ULP，60 条在 (1, 2]，9 条超过 2 ULP。最大 6.759 ULP。详见 [GATES.md](GATES.md) 与 [first-diffs-audit.csv](first-diffs-audit.csv)，CSV SHA256 为 c33b2e42c7fe6962215fc458198969ccf826e2b169edad6f95727338d79485a5。仅审计所列四组，不把比例推断到其他数据集。
- 07:59:09 +08 再次执行 finish3.validate(complete=False) 返回 0，37/42，102/108 方法段。已有 11193 条实测配对，6983 条首差、3986 条停位差。剩余 5 个单元已在 A12 原卡上运行。封存运行时仍为 7571935bde。

### 同一运行时 41/42 进度

- 2026-12-26 10:03:03 +08，已生成 106/108 个方法段。核验快照与逐字节导出返回 0。仅剩 A12:1 的 Dory GSM8K B=1，AR 进度 1097/1319，随后同卡执行 auto。全部 42 个绑定均保持在原 GPU，A13 已无待测单元。
- 39 个正常整批与 12 个独立尾批共 14012 条配对请求，8980 条首差、5023 条停位差、0 回退。共计 23417701 个 M1 请求 tick，100% CUDA Graph。另有两个 Huginn B=16 整批受 AR 容量限制，均不计倍率。Dory 在 HumanEval B=16 整批为 0.9704×，MATH-500 B=16 整批约 1.005×，保留真实值。未调整策略。

### 正式主表封存复核

2026-12-26T19:49:41+08:00，固定运行提交 7571935bdebaff816f67691690046e0028a350e1。42/42 单元、54 对分段、108 个方法段完成核验。AR 容量不足 2 段，受阻 2 段均无速度。实测配对请求 15331，首差 10241，停位差 5945，回退 0。所有实测 LoopCache 请求 tick 均由 CUDA Graph 回放。

- main-summary.csv SHA256 8478e5141699cb2081ba78e56d4942b9b3d34353d9ff826c6f7fb1dab5a87b45
- matrix-status.csv SHA256 e25af0f7006ca4f89d3edb4a21191b075807a486d3774a9d9bc363ec181b458e
- paper-pairs.csv SHA256 71c9115bb2cb7cb9e437056764b77329dda46440dc95cb758aeb791a97e6390c
- RESULTS.md SHA256 9701ea9a087e6cbc7d0d667c6f0ec1ff43f74fea2a2f3437316754d11b9f3114

### 完整性与适用范围（8/10 结束，无后续运行时改动）

2026-12-26 19:49:41 +08 结算最后一组。正式运行提交为 `7571935bdebaff816f67691690046e0028a350e1`，与收缩范围后通过门禁的 `5c155d8bf7` 使用同一 `python/sglang` 树。第 8 轮只做独立诊断。后续共享分支的其他工作未进入正式归档。与 Ouro `036086449b` 的 loopcache_attention.py、attention.py、routing.py 和 pipeline.py 比较无差异；Ouro auto 逻辑保持原样。

- A12 的 r7 检出在只读核验中遍历全部 42 份绑定与 settled，复算 108 个方法段的封存哈希。逐批读取 19706 份原始 JSON，执行 TRACK.check、TRACK.compare、原始字节与冻结输入哈希核对、重算停位差与图回放计数，返回 0。有效配对覆盖 15 个物理 UUID。104 个有实测数据的服务均正常退出，无争用数据混入。两个控制器及最终 worker 已自然退出，A12:1 完成时 0 MiB、0%。
- 两侧各 15331 个请求，其中各 5463 个输出达到 2048 token；MT-Bench 各有 240 个二轮请求并使用 AR 第一轮历史。仅 Huginn 有 6 个二轮预算按 4096 上限缩短，两侧相同。最长输入 Huginn 2346、Raven 2421、Dory 2447，均小于 8192。无 BBH、无 Sampling。25273950 个有解码的请求 tick 全为 M1 图回放，零回退。Raven 中 363 个请求仅预填充即停止，无额外解码步数。
- 两机读取的四份轻量导出哈希相同。finish3.py 通过原 X5 长连接核验清单、门禁、设备、同卡 AR 分母、输入及分段，重建四份导出并逐字节比对退出 0。正式数据提交 5a456a2fdc47af7cdc065417d3f1fbe0a9a37cf5 已推送至 loopspec-test，本地四份文件 SHA256 与 A12、A13 完全一致。

|模型|有测速的整批 / 尾批|整批同卡倍率几何平均|配对请求|首差|停位差|M1 请求 tick|
|---|---:|---:|---:|---:|---:|---:|
|Huginn-3.5B|12 / 4|2.2887×|4673|1857|1509|9294170|
|Raven-Llama-3.2|14 / 4|3.5448×|5329|3148|1962|6237033|
|Dory 1.0-4B|14 / 4|1.6201×|5329|5236|2474|9742747|

整批倍率对每个有实测值的 full 单元先计算同卡整批解码吞吐比，再等权取几何平均。尾批独立计数，请求与首差统计包含尾批。Huginn 的两个 B=16 整批保留容量状态及原因，未以尾批代替。最后的 Dory GSM8K B=1 为 AR 32.9501、M1 64.8162 tok/s，1.9671×，有 1261 条首差、922 条停位差。Dory 的 HumanEval B=16 有轻微减速。

**高速模式的全表 Greedy 一致性未通过。** 10241 条请求有首差，其中 22 条从生成位置 0 起分叉，5945 条停止位置或原因不同。倍率仅描述各自实际输出的解码吞吐，不代表等输出加速。严格短验收、同卡官方 M1 比较与 [449 条分差复核](GATES.md) 的结论各有取样范围，不能代替正式全表审计。Dory 为原生扩展，不宣称官方支持。遵照用户收缩要求，未针对分差重调算法、调度或内核。
