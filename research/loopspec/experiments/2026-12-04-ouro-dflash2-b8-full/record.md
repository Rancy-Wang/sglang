# Ouro-2.6B-Thinking DFlash2 block8 全量训练

独立task-id：2026-12-04-ouro-dflash2-b8-full。用户明确授权新10轮预算，与旧2026-12-03-specforge-full-dflash-2k（13/13）分开。旧任务记录/导出不修改，旧specforge-2k心跳已PAUSED。当前只读调研阶段，尚未启动Round1候选验证或正式训练。

## 六项计划

1. **目的**：使用上游SpecForge DFlash2完整epoch配方，在A10+A12的16张A100上对Ouro Thinking完整R4 target训练独立5层block8 draft，并导出标准DFlash2DraftModel，完成同卡SGLang AR配对2K评测。
2. **步骤**：克隆并锁定干净SpecForge-dflash2；核对官方模型/selector/conv/loss/epoch/export与现有SGLang字段；审计完整perfectblend源、Thinking模板及所有已知heldout/val/demo/fixture排除；新增最小独立适配/训练入口；对齐5-tap/embedding/head；比较双机同置与每机4capture+4trainer的IB FSDP smoke；验证保存恢复与官方converter导出/SGLang短decode；全部门禁通过后按全源完整epoch训练、验证与监控；最终导出独立目录和B1/2/4/8/16配对评测，清理本任务进程和SHM，归档推送。
3. **范围**：本任务目录的配置、数据审计、target适配、训练/分离队列/监控/导出/评测入口及必要测试；必要最小SGLang Ouro/DFLASH兼容性修复（kv_cache_hook.py等，改前进一步限定）；上游新clone原则上只读，适配层在本任务内版本化，必要patch也必须本地Git记录。禁止修改旧SpecForge脏目录、旧实验记录/导出、底座权重、官方loopspec/和正式loopspec分支。
4. **成功标准**：官方DFlash2结构与loss/调度可逐项溯源；全量过滤集每个官方epoch覆盖，训练样本ID与去泄露账本可核验，不以10K抽样替代；R4、taps[1,12,23,34,45]、embedding/head严格数值门禁通过；双机NCCL实际走IB且无泄漏；恢复step/权重一致；官方sglang converter产物能加载并短decode；最终输出全部B格点指标、greedy逐请求token/停止位置、失败与同卡AR速度比，不隐藏分歧或声称未经证明收敛。
5. **风险**：上游API与SGLang导出键差异、selector训练损失或卷积布局不一致、循环tap norm位置、Thinking模板/样本重复泄漏、完整epoch成本、双机FSDP/NCCL死锁、SHM残留、NFS缓存竞争与checkpoint占盘、native BF16 greedy分歧。A10根盘只余4.1GB，所有缓存/tmp/log/checkpoint强制定向新TASK_ROOT；仅瞬态有界队列用本机/dev/shm并精确归属清理。
6. **验证计划**：本地AST/CPU结构与数据契约→Git diff审查/loopspec-test commit/push→远端固定候选SHA与导入路径→现场16GPU/内存/端口/磁盘检查→target数值检查→双机IB collective与拓扑短训吞吐→checkpoint恢复SHA/step→官方export与SGLang AR/DFlash2短测→全部通过后完整epoch训练。每轮记录命令、退出码、日志、结论；失败后改源码再验证计入下一轮，10/10未通过须停码申请预算。评测使用既有fixture SHA47df8be5bd52db10f68483980e22019a989fe32a9d260bc726e05ef790c0ec40，L2048/gen128/greedy/B1,2,4,8,16/native BF16/TP1/warmup后repeats2，同GPU同环境配对，不跨机拼接。

## 调研与资源

- 本地sglang起始HEAD=8a994693f，branch=loopspec-test；origin=git@github.com:Rancy-Wang/sglang.git。已有其他任务未跟踪证据保留。SGLang已存在DFlash2DraftModel/CandidateSelector，不能假定已完成Ouro训练端接线。
- 上游git ls-remote HEAD实测f13a31bf0f0209c0c06a7b8928b3d126ae879156。新本地clone：/Users/x.puppet/Desktop/Undergraduate/Project/LoopSpec/SpecForge-dflash2；新远端clone：/homes/ruoxi07/repo/SpecForge-dflash2。
- TASK_ROOT=/homes/ruoxi07/experiments/loopspec/2026-12-04-ouro-dflash2-b8-full。缓存TMPDIR、TORCHINDUCTOR_CACHE_DIR、TRITON_CACHE_DIR、HF_HOME、HF_DATASETS_CACHE和日志/checkpoint必须位于此根下；不设置到/tmp或旧任务。
- 2026-12-04T04:06:46Z A10+A12各8卡均0MiB/0%、无compute进程，RAM各约1.9TiB available；A10 /余4.1GB、/dataset125GB，A12 /338GB、/dataset256GB；共享/homes余3.6TB。A10 swap8GB已满，仅记录、不动他人进程。后续每次GPU启动需重新检查。
- IB接口ibp169s0f1：A10 10.0.1.170/24，A12 10.0.1.172/24；尚未完成本任务NCCL验证。端口列表已读取，独立端口开跑前再查。
- 专属ControlMaster /tmp/cm-loopspec-01a23b07-{x5,a10,a12}检查存活（pid57437/57497/59396），复用已有X5跳板，不触碰其他会话socket。首次资源命令exit2来自两个尚不存在的新目标目录ls，nvidia-smi/free/df/ip/ss均成功；不把整个命令exit2误认GPU失败。

## 配方选择与Round 1/10

- 干净上游两端均f13a31bf0f0209c0c06a7b8928b3d126ae879156，无Ouro训练原生adapter；模型/损失/导出采用其canonical APIs，不沿用旧SpecForge OnlineDFlashModel。
- 官方qwen3.6-27b-dflash2训练yaml为num_epochs60000/max_steps100000，实际step封顶，不是完整epoch配方。选同SHA较新的qwen3.8-27b-dflash2-4server-dp4.yaml作为完整epoch基准：num_epochs1、无max_steps、CE+selector coefficient1、exponential gamma7、lr5e-4、constant scheduler/warmup0.05、clip1、anchors512、batch2/accum4（拓扑smoke后确定全局batch）、SHARD_GRAD_OP、FlexAttention、seed42；max_length8192。模型几何按Ouro调整，5层/block8/conv2/group16/selector256/top16与两份上游preset及Inkling-DFlash2一致。上游online默认drop尾部完整optimizer window；本任务必须处理最后不足一批的样本并记录真实覆盖，不遗漏尾部。
- Ouro checkpoint物理48层且total_ut_steps4，完整192次layer调用；目标feature为最终recurrence物理tap[1,12,23,34,45]输出、loop-end norm之前。训练target将调用独立SGLang TP1 capture进程，用逐层hook（每层4次）与SGLang capture接口、SpecForge输入传输交叉核验，避免HF/serving不同attention舍入造成训练特征漂移。Embedding/head按原键读取、逐位比较，无target权重修改。
- 已验证基础SGLang venv具torch2.14.1+cu130、transformers5.19.0、triton3.8.0，canonical initialize_draft/objective可导入；缺liger-kernel，将使用本任务独立system-site-packages venv只补该依赖，不改变旧环境。A10→A12 IB ping0.272ms，尚非NCCL门禁。
- Round1范围：新任务env.sh、ouro-dflash2.json、prepare_data.py、common.py、capture_worker.py、capture.py、preflight.py及CPU契约。先建立完整数据去泄露/词元缓存（保守排除整个demo175K及旧确定性val hash规则，再以prompt分组隔离本次val）、目标capture/embedding/head数值门禁、canonical模型/导出契约与16卡IB collective。训练循环与拓扑吞吐将在下一候选接入这些已验证组件；这不是正式全训。未修改SGLang运行时，Ouro optimized兼容修复留到端到端服务门禁候选。

### Inkling DFlash2 参考核验（用户补充）

读取 /homes/ruoxi07/models/Inkling-2-Mini-DFlash2/config.json 与 README.md；这是 incoai/Inkling-2-Mini-DFlash2 的公开模型，没有 export-manifest.json，也未提供训练 YAML。确认可参考结构为5层/block8/conv2/group16/selector256/top16/sliding_window2048，与上游Qwen3.8 preset一致。Ouro保持hidden2048/intermediate5632/heads16/KV16/head_dim128/rope1e6/vocab49152/原定5 taps，不移植Inkling四tap、softcap30或mask200056。模型卡仅给H200+FA4的采样评测，不能替代本任务A100 BF16 greedy评测或证明训练lr/epoch。训练参数仍溯源SpecForge完整epoch配置。来源：https://huggingface.co/incoai/Inkling-2-Mini-DFlash2 。

### Round1验证与Round2/10计划

Round1候选cd5213a4b已diff审核、提交并推送loopspec-test，独立远端checkout同步同SHA。AST/JSON/bash -n/git diff --check通过。独立venv的system-site-packages不继承父venv，首次CPU运行torch导入失败(exit1)；仅在新venv追加sglang-base.pth指向已验证基础venv的site-packages，未改旧环境。复测CPU因parse_draft缺少必需target_config关键字失败(exit1)，证据TASK_ROOT/logs/r1-cpu.log。NCCL检查以同一候选在A10 PID600065、A12 PID1747545运行，尚未确认结果。GPU启动前两机16卡再次全部0MiB/0%、无compute任务，29647端口空闲。

Round2/10：目的为修复canonical parser接口；步骤先审查parse/initialize/objective/export签名，给两个parse调用显式target_config=None（JSON已经完整解析目标几何，initialize仍独立validate_target），再运行CPU结构和单句target/导出门禁。范围common.py/preflight.py两处参数。成功标准CPU转换无误、单句五tap/embedding/head逐位门禁及原生objective前后向/export通过；风险为后续GPU运行暴露新API或kernel差异；验证沿用上述Round1门禁、同环境同固定模型，任何再次修改继续计轮。不启动正式训练直至全部门禁完成。

网上补充核查：https://inco.ai/blog/dflash2/ 、https://github.com/z-lab/dflash 、https://github.com/z-lab/dflash/issues/174 。截至本次检查未找到Inkling专用训练YAML或公开原始lr/epoch/数据预算；#174仍Open请求训练代码。搜索中的社区recipe多数为推理部署，不用其替代训练证据。SpecForge提供Inkling DSpark配置，但DSpark不是DFlash2，不能挪用为本任务配方。

### Round2结果与Round3/10计划

Round2候选b8dfda56c CPU结构/sglang converter字段契约通过(exit0)，evidence/r2-cpu/cpu.json。target门禁在模型加载前失败(exit1)：transformers5.19 apply_chat_template默认返回BatchEncoding，旧式torch.tensor([ids])不接受；只读探针确认input_ids为合法整数列表，mask16对应<empty_output>。尚未发生target GPU计算。Round3目的修复模板返回契约；范围preflight.py单处显式return_dict=False，不改变模板/token IDs；步骤修改、AST、Git同步、target前后向/导出复测；成功标准与六项总计划一致；风险仍是后续GPU路径接口/核兼容，不降低逐位数值门禁。

NCCL Round1未通过：16rank均选择NET/IB mlx5_1，但卡在ncclCommInitRankConfig。A12监听10.0.1.172:46977，A10连接SYN-SENT且独立3s TCP探针exit124；A12→A10:29647正常。向用户询问集群端口约束，未改系统防火墙或sysctl。已精确TERM本任务torchrun父PID600065/1747545，确认16卡均回0MiB/无compute进程。环境阻塞与算法门禁分开。全量数据CPU构建PID604750继续，日志logs/full-data-build.log，输出datasets/ouro-full-8192；无GPU正式训练。

### Round3通过与Round4/10六项计划

候选0691c2564：首次target因新venv未解析基础venv的CUTLASS .pth而失败，基础环境import cutlass本身成功。只在新venv添加cutlass-base.pth指向现有nvidia_cutlass_dsl/dsl_packages；没有改训练行为/源码。复测evidence/r3-target-envfix/target.json通过(exit0)：R4五tap每层调用4次、hook/capture/SHM逐位一致、embedding/head逐位一致、capture不改logits；stock DFlash2 objective前后向finite，smoke loss11.654333；官方specforge export --converter sglang成功（尚未服务加载）。临时canonical与serving权重SHA见报告，不是已训练最终权重。全数据manifest完成：893469 train/1232 val，源1420909全部处理，demo及共享prompt排除464034、旧val2109、无user/assistant47584、监督不足12479、本次val共享prompt额外剔除2；三种prompt交集均0。

网络补查在A12自建45秒临时listener 29648/46978，A10对10.0.1.172及18.25.7.80的四个连接均3秒超时；未更改防火墙。NCCL尚不满足双机门禁。

Round4/10：
1. 目的：在已通过的canonical目标/损失上接入可审计全epoch训练及恢复闭环，解除Ouro optimized+DFLASH服务入口限制。
2. 步骤：使用上游FSDPTrainingBackend/DataParallelRunner及BF16Optimizer，不自定义数学loss；全局确定性shuffle并完整覆盖尾批，零监督dummy不计样本；本地capture异步单槽预取、同置/每机4+4两种映射；原子保存全模型与各rank optimizer/RNG/数据游标，恢复校验权重摘要；固定val及position ratios；正式模式强制门禁文件；增加必要DFLASH白名单后导出服务加载/greedy冒烟。
3. 范围：本任务新增train_epoch.py及必要CPU覆盖契约，python/sglang/srt/arg_groups/kv_cache_hook.py最小白名单；旧任务与上游SpecForge均不动。
4. 成功标准：CPU不同N/world/batch/accum无漏样本与重复计数；短训loss有限，恢复权重/step/游标一致，尾批正确；两种拓扑实测吞吐；SGLang能加载临时DFlash2；全部门禁（含双机IB）通过才允许正式一整epoch。
5. 风险：FSDP聚合/空尾批梯度、动态shape编译、capture进程与NCCL隔离、预取恢复丢/重复数据、SGLang旧接口或greedy BF16差异；保留所有失败，不降低门禁。
6. 验证：CPU合约、AST、diff审查/Git同步；现场资源检查后本机4+4与同置短训/保存恢复；网络解除后两机重复；临时导出同卡AR/DFlash2短decode；记录真实吞吐后决定正式batch，不先估计训练时长。

### Round4结果与Round5/10六项计划

Round4候选7f1c9190e：CPU全epoch/尾批/恢复游标契约与真实Ouro兼容hook的AR/LoopSpec/LCS/DFLASH白名单、BF16/Triton/LoopVQ负例通过。A10 split4+4短训step2/64samples通过，恢复权重tensor SHA9a7bedd6ad49e7ae666999c478c1fc5d09783fcb5c192e8d2eb4876dfd1e70df完全一致后继续到step8/256samples，16条smoke val loss10.6042585。排除恢复首步编译，5步平均13.5488samples/s。A10 colocated8短训step8/512samples通过，排除首步编译，7步平均18.3682samples/s；样本长度/步数有限，不能当作全epoch时间保证。两者均smoke=true/full_epoch=false。

A12 GPU0导出服务已运行DFlash2 block8 target/draft CUDA graphs；首次因PATH无ninja失败，补基础venv/bin后同候选通过。使用既有2048fixture首prompt、gen16、greedy、ignore_eos，临时随机草稿与同卡AR输出16/16 token及length停止位置一致，evidence/r4-serving-parity.json。服务父PID1762716/1765867已精确关闭；两机16卡0MiB/无compute进程且本任务SHM无残留。不是最终128token×5B评测。所有临时导出仍在TASK_ROOT下，正式模型目录未创建。双机NCCL仍被A10→A12 TCP不通阻塞；sudo -n只读防火墙状态也需密码，没有改系统设置。

Round5/10：目的补齐最终导出与新block8评测入口；步骤建立full_epoch/consumed_samples/末步全量val的严格导出门禁，调用官方converter并复制tokenizer/写manifest；以既有参考驱动的相同窗口统计新增独立DFlash2 wrapper，7候选槽校验与完整parity/provenance；持久化已验证的ninja PATH。范围新export_epoch.py、bench_dflash2_2k.py与env.sh，不修改已验证训练数学/旧目录。成功标准拒绝smoke/不完整epoch导出、block8命令与7槽计数CPU契约通过、临时B1短测驱动闭环；风险为报告口径/服务启动失败或真实KV容量不足，保留失败不能改矩阵掩盖。验证AST/CPU负例、Git diff/push/pull、同GPU原fixture短测；最终正式矩阵须等全训完成，当前不能填写正式速度或收敛结论。

Round5范围补充（验证前）：train_epoch.py仅增加启动时SGLang/SpecForge实际commit、训练脚本SHA与hostname的provenance记录，未改数学或调度；导出使用训练时commit，另列导出时commit，避免后续文档提交混淆训练版本。


### Round5结果与当前阻塞（2026-12-04 12:49 +08）

候选95b46097b9e3c9e35e45a11cd9759d0ab239587e已审核、提交、推送并同步独立远端checkout。AST、bash -n、git diff --check通过；导出CPU契约接受完整epoch并拒绝smoke、样本覆盖不足、step不符、非全量val和非有限loss等7个负例；block8命令与每轮7槽计数契约通过。正式启动门禁CPU测试确认two_node_ib=false时在GPU初始化前拒绝，不绕过双机验证。

A10 GPU0运行bench_dflash2_2k.py，原fixture L2048、B1、gen16、repeats1、methods ar dflash2，临时随机草稿路径evidence/r3-target-envfix/serving，完整驱动exit0。AR和DFlash2均status=ok，1/1请求的16个token与停止位置相同；15个verify cycles对应105候选槽，accepted_draft_tokens=0，符合未训练随机草稿性质。此短测仅验证服务/指标闭环，不代表训练质量或正式速度。命令参数及provenance见evidence/r5-driver-summary.json；远端日志logs/r5-driver-smoke.log，原始输出evidence/r5-driver-smoke/。

04:49:38Z/04:49:41Z现场资源检查：A10/A12各8卡全部0MiB、无compute进程，无本任务train_epoch/preflight/capture/评测服务进程，无/dev/shm/ouro-dflash2-01a23b07-*残留；证据evidence/a10-final-resource.txt和a12-final-resource.txt。/homes余3.6TB，A10根分区余4.1GB，任务缓存均在独立/homes根下；保留专属SSH长连接。

当前完成Round5/10，正式训练尚未启动，未生成最终导出与正式2K矩阵。evidence/pre-full-gates.json保留two_node_ib/resume_exact/topology_comparison=false：单机通过不冒充双机通过。待集群提供双向TCP端口可达性/策略信息后，先用现有候选重跑双机IB collective、拓扑及保存恢复；通过后才启动完整893469样本1 epoch。不把网络问题算作算法失败，不修改全局防火墙或绕过用户门禁。旧任务记录与导出保持原样。

## 方案A：Round6/10 六项计划（用户2026-12-04追加执行指令）

1. 目的：以A12八卡capture主动连接A10八卡trainer的IB TCP流式特征替代跨机NCCL；FSDP只在A10 NVLink内运行，完成同一完整epoch配方。接受用户现场网络事实，不再探测ufw矩阵，不改ufw、不做SSH转发。
2. 步骤：新增有长度上限、序号、SHA256、raw uint16 BF16 payload的二进制协议与主动客户端；A10每rank监听10.0.1.170，A12读取真实token微批并用既有完整R4 capture执行；最多一批异步预取，明确超时/关闭握手/子进程生命周期。扩展训练游标为epoch+global step，seed42+epoch，首epoch固定warmup步数，完整optimizer/RNG保存；正式门禁改为remote_capture逐位+16卡训练恢复实测。双机专属tmux与日志退出码、周期资源监控、训后导出/完整评测闭环。
3. 范围：新增remote_capture.py、协议CPU测试/remote gate、tmux运行与监控脚本；修改train_epoch.py、export_epoch.py及必要bench多epoch校验；更新本任务evidence/pre-full-gates.json和记录。上游SpecForge、旧任务、底座模型和正式loopspec分支不改。
4. 成功标准：完整893469训练样本/1232验证、global batch64、13961steps/epoch保持；协议无损无NFS特征；远程vs本地相同真实微批逐位相同；8–16步16卡训练loss有限、梯度更新、吞吐实测，checkpoint恢复tensor SHA相同；CPU证明尾批/多epoch恢复无遗漏重复计数。全部门禁通过才正式1epoch；epoch2+仅保留可续能力，不自行追加训练。
5. 风险：IB TCP吞吐/长序列内存与背压、断连/超时导致分布式退出、capture进程残留、prefetch游标偏移、epoch扩展改变warmup、验证消耗RNG影响恢复一致性。通过一槽预取/界限检查/超时/退出握手与异常finally清理、epoch固定warmup和验证后checkpoint处理。
6. 验证：本地AST/bash/diff、二进制随机比特/分片/坏长度/断流契约、有限调度与export多epoch负例；Git同步同SHA；两机现场GPU/内存/进程/端口/磁盘检查；先单rank远程逐位对比再16卡短训+恢复；以warm step真实samples/s与18.37单机基准比较并保留长度差异限制。正式在ouro-dflash2-train-a10/a12 tmux运行，日志和退出码位于新任务根，持续监控、最终val导出评测及释放核验。失败修源码进入下一轮，不重置计数。

### Round6结果与Round7/10计划

候选5dcf1de84：本地/远端CPU协议随机比特、畸形长度/shape/checksum/EOF、全epoch/多epoch游标和导出负例全部exit0；AST/bash/diff通过，已Git同步。两机16卡0MiB、所需29760–29767端口空闲、他人tmux保留。GPU远程逐位门禁尚未完成：A12客户端在listener未就绪时复用失败socket，出现ConnectionAbortedError errno103（logs/r6-remote-exact-a12.log与evidence/r6-remote-exact/a12/worker-rank0.log），不是特征数值失败。

Round7/10六项：目的修复有界启动连接重试；步骤每次重试建立独立socket、关闭失败socket，处理ConnectionRefused/Aborted/Timeout但总deadline不延长；范围remote_capture.py worker连接建立代码；成功标准服务慢启动可连接且之后断连仍fail-closed，原BF16逐位/16卡恢复门禁不变；风险为永久网络失败被误当暂态，使用有限deadline和不重连运行中请求避免隐藏；验证CPU契约、AST/diff、Git同步后以新独立证据路径重跑远程exact及短训恢复，不改网络策略、不启动跨机NCCL。


### Round7通过与正式发射（候选4e951b794b85ab57d3286eef386bed92eddb95e3）

- TCP重新建立socket后远程exact门禁exit0：A10本地与A12远程真实3样本/2微批（含padding）五tap BF16 SHA和逐元素完全一致；feature SHA详见evidence/r7-remote-exact.json。两机无SHM残留，worker正常close/ACK退出。
- 双机指定tmux（ouro-dflash2-train-a10/a12）短训r7-smoke，8step/512samples，双端exit0；step2–8稳态19.7833samples/s。与R4 colocated相同8步逐步loss完全相同，step8权重tensor SHA也完全相同：6f7b99972285bb600425bf119ec8858e63eede55682dc964258d83188bf2708c。同区间原18.3682samples/s，提升7.70%，仅限本短区间。
- r7-resume从step8完整模型/optimizer/RNG恢复，tensor SHA核对完全相同，继续到16step/1024samples，梯度与loss有限、权重发生更新；双端exit0，step10–16稳态17.4797samples/s。该smoke用--epochs2验证允许增加总epoch且warmup_reference_steps仍13961；未运行正式epoch2。所有smoke均非正式导出来源。
- 实际上游constant scheduler CPU状态保存恢复测试通过：首epoch698step warmup，epoch1末lr0.0005；恢复后继续到epoch3末仍0.0005。CPU调度覆盖epoch边界与最后不足64样本窗口；epoch边界未以全量GPU加训假冒测试。
- 正式门禁改为用户方案A，旧two_node_ib=false保留历史；跨机NCCL不再是要求。target_exact/remote_capture_exact/remote_capture_16gpu/resume_exact/sglang_decode全部实测通过；门禁绑定protocol与training script SHA，未弱化feature/恢复/导出检查。
- 2026-12-04 13:43:34+08现场两机16卡均0MiB，无compute任务、无本任务进程/SHM，29760–29767空闲；RAM各1.9TiB可用、A10根余4.1GB、共享homes余3.6TB。见r7-pre-full-a10/a12.txt。
- 正式配置保持893469train/1232val，global_batch64，1epoch=13961step，698step warmup后constant5e-4。独立输出checkpoints/full-epoch1-plan-a；A10命令run_plan_a.sh full full-epoch1-plan-a；A12命令run_plan_a.sh capture full-epoch1-plan-a。不要从smoke续训。训练脚本末epoch全量val并保存完整断点，A10 shell随后执行export_epoch.py和B1/2/4/8/16,L2048,gen128,repeats2配对评测；本地报告/Git归档由本任务监控续办。所有stdout/stderr/退出码与30秒资源快照在logs/full-epoch1-plan-a-*。
- 纯训练短测外推12.5–14.2小时，不含加载/验证/保存/评测且序列长度分布尚短；不能作固定完工承诺。无需更改配方以缩短耗时。当前预算7/10。

## Round8/10：W&B监控接入六项计划（用户追加）

1. 目的：在不改变方案A数学/数据/LR的前提下，将用户W&B账户接入正式训练与恢复曲线。本任务已经完成并提交Round7，不能并入已结束的Round6；使用剩余Round8，不重置计数。
2. 步骤：安全步边界停止刚启动的本任务正式训练并保留完整checkpoint；只在独立venv安装wandb；不输出密钥地调用Api.viewer验证鉴权（401/无效鉴权停止上线）；Rank0通过独立日志发送子进程异步上传本地权威账本，run id/url在运行/断点持久化，恢复同run并补录旧段已消费步骤；仅正式online、smoke默认disabled。网络错误只写经过脱敏的异常类型告警，不中断GPU。
3. 范围：env.sh新增NETRC与W&B配置/写入路径；新增wandb_tracking.py，train_epoch.py参数/Rank0指标/元数据与checkpoint接线，run_plan_a.sh正式参数；CPU契约与W&B鉴权/online smoke；记录run URL。不得读取输出.netrc内容，不硬编码entity、不改旧venv。
4. 成功标准：所有W&B写缓存位于任务/homes根；只有A10 rank0建run；全部train/val指标与step对应、本地账本不依赖网络；run id断点恢复相同；真实API鉴权与smoke建链通过，随后正式曲线可见并记录URL。计划内短暂停训从正式checkpoint续接，不重训/丢失已消费样本。
5. 风险：W&B同步阻塞、凭证泄漏、重复run/恢复step回退、验证与训练同step日志丢弃。使用独立受控发送进程、持久化JSONL、run id固定/去重游标、合并同step train+val发送、只记录异常类型和明确状态，未授权上传模型/数据内容；只上传数值指标和必要配置。
6. 验证：本地AST/CPU假SDK故障与step/val合并/恢复契约；独立venv安装路径核实、Api.viewer不打印secret；online单独smoke project/name/tag并测resume同id；GPU原checkpoint恢复短测/正式前门禁绑定新脚本SHA。正式稳定后提供run URL并建立本任务心跳；旧specforge-2k保持暂停。修改/测试失败按下一轮计数。

### Round8结果与Round9/10计划

Round8本地CPU合并同step train/val、恢复去重、模拟log异常保留pending、指标映射、AST/bash/既有remote契约均通过。仅任务venv安装wandb0.31.3和其缺失依赖cwevals0.0.1b3，旧基础venv未修改。正式段full-epoch1-plan-a按用户新增W&B要求在step21/1344samples安全保存，outcome stopped_by_signal=true/smoke=false；Capture exit0，旧full shell继续触发严格导出门禁而exit1（预期拒绝不完整epoch，无正式导出），不是数值训练失败。

鉴权检查的字典.get假设触发AttributeError；只读SDK检查确认Api.viewer返回User对象，default_entity有效，Settings(init_timeout=10,save_code=False,disable_git=True)有效。没有401/无效token证据；任何输出均未包含凭证内容。

Round9/10六项：目的适配W&B0.31 User返回并完善非致命指标上传；步骤auth以viewer对象和默认entity有效性校验，不访问api_keys；上传失败seek回本条event而非跳过，恢复config允许值更新；按用户每步详细指标要求启用online时collect_detailed_metrics=True（只增加观测计算，损失/anchors/LR不变）。范围wandb_tracking.py、train_epoch.py对应项及本任务检查；成功标准鉴权exit0、独立online smoke建链及同run恢复、每步train/selector/recall和val同step存在；风险为详细指标增加GPU耗时或SDK延迟，重新测短训吞吐且网络独立进程不阻塞GPU；验证CPU契约、实际SDK鉴权/online smoke、正式step21 checkpoint短步GPU恢复验证（smoke隔离不用于正式续训），之后从原正式step21恢复。当前不启动正式GPU直到鉴权和新接线验证通过。

### Round9验证发现与Round10/10六项计划

鉴权exit0且确认wandb来自独立venv；online SDK smoke的两次init同run id，train/val同step合并成功。检查命令硬编码wandb.ai URL解析曾IndexError，SDK实际返回forge.coreweave.com/wandb；通过Api.default_entity/project/id只读查询已解除该检查问题。深入负例发现SDK恢复后run.step未反映云端已提交step，重复step1哨兵loss999覆盖了原值，不能将去重标为通过。只影响独立monitor-smoke项目；正式W&B run尚未创建。r9 GPU恢复smoke仍在独立输出验证数值与新指标接线。

Round10/10：目的保证续训不覆盖W&B已提交历史；步骤以公共API run.lastHistoryStep取得云端高水位，合并SDK本地和checkpoint高水位；每次成功提交持久化wandb_last_uploaded_step，失败仍保留本地outbox且仅发送进程重试；范围wandb_tracking.py与其CPU契约，训练数学与协议不改；成功标准新online smoke重复旧步哨兵不能覆盖原train/loss且最新step/val仍可见，同run id/URL不变；风险为云端高水位读取失败，由发送子进程重试不阻塞GPU；验证CPU假SDK本地step0/云端step3负例、真实API读回1/2/3原值、既有GPU恢复smoke结果检查后更新门禁并恢复原正式step21。若该轮还需改源码，按预算停止并申请追加，不越权第11轮。


### Round10验收通过与正式W&B续训准备

76db8ea06（Round9 GPU训练接线为f94ce237e，Round10仅改上传去重）：CPU合约exit0；r10 SDK online两次init同id，旧step1哨兵999未覆盖train/loss2，steps1/2/3与同step val均在云端读回。首次立即查询未见最新提交导致辅助断言失败，稍后只读复查原断言全部通过，属于远端可见性延迟，未改测试阈值或源码。r9 GPU从正式step21恢复到24，模型SHA恢复完全一致，step22–24 loss8.63045/8.32771/8.49667、每步263项指标；quick16 val loss8.54868，双端exit0，云端成功补录1–21并读回1–24。证据r9-wandb-auth.json/r9-wandb-gpu.json/r10-wandb-sdk.json；SDK smoke始终在ouro-dflash2-monitor-smoke项目，与正式Run隔离。

正式续训使用原非smoke checkpoint：checkpoints/full-epoch1-plan-a/step-0000021，输出新目录checkpoints/full-epoch1-plan-a-wandb；保持1epoch/13961steps/893469样本与698warmup。禁止从r9 smoke权重续训。Rank0元数据记录wandb_run_id/url并在checkpoint recipe持久化；history_runs回放前21步已有指标，step22起每步完整263项指标。旧段前21步只对当时实际采集的指标补录，不虚构未采集的详细项。

NETRC=/homes/ruoxi07/.netrc只读凭证；HOME未改。所有W&B写路径在TASK_ROOT/wandb，WANDB_CONFIG_DIR使用该根/config而不写用户原配置目录，API base_url显式为https://api.wandb.ai。没有读取输出/提交.netrc内容或API key。正式project默认ouro-2.6b-thinking-dflash2，不硬编码entity；SDK返回的forge.coreweave.com/wandb URL原样保留。SDK网络由Rank0拥有的子进程处理，本地JSONL权威；异常仅类型告警；结束等待最多15秒，无法完成的指标保留本地outbox/SDK日志。

本任务已用10/10轮且本轮门禁通过；后续只按已验证代码执行训练/评测与写报告。若必须改源码解除新阻塞，须先向用户申请追加，不进入第11轮。


### 2026-12-04 14:07 +08 发射现场资源阻塞与自动续查

W&B正式续训attempt full-epoch1-plan-a-wandb在A10启动前被空闲卡门禁拒绝：8卡显存74794/74794/74794/76396/76396/76416/76534/76534MiB。现场PID790054/790063/790065/790051/790050/790055/790049/790053对应另一组SGLang服务，父launch_server PID788218等、端口31000–31007、context_length40960，父脚本run_aime25_8gpu.sh，cwd=/homes/ruoxi07/guest/liuenxu/sglang-loopcache；没有终止/干预该任务。A10没有启动本任务Trainer，因此尚未生成正式W&B Run URL。

A12当次tmux仅启动CPU连接等待者（尚未加载Capture/GPU）；已精确TERM本任务supervisor1846231，让8个客户端及监控退出。保留该attempt的失败/退出审计，不复用覆盖日志。下一次使用full-epoch1-plan-a-wandb-02（若冲突再选独立tag），从原正式step21 checkpoint续训，不从smoke重训或续训。

本任务专用heartbeat已创建：id ouro-dflash2-a，ACTIVE，每15分钟续查资源/训练/云端指标/后续导出评测；原specforge-2k保持PAUSED。用户已明确授权自动恢复，待A10/A12现场16卡0MiB及进程/内存/端口/磁盘检查通过即可按已验证脚本启动，不需追加代码轮次。已向用户询问该评测释放时间；10/10代码预算只限制后续源码修改，不阻止现有候选执行。尚无正式导出或完整2K矩阵，不能将smoke Run链接充当正式Run。


### 2026-12-04 14:26 +08 正式续训已稳定运行

用户确认A10已清理后，14:22–14:23现场复查两机16卡全部0MiB/0%、无compute进程、29760–29767空闲，RAM各1.9TiB available，A10根4.1GB、homes4.1TB可用；未触碰仍存在的他人aime25_8gpu等tmux。专属三条ControlMaster均存活，继续复用。两端仓库干净且HEAD=6429556f0c354d1af18c860ba1fde066fbdd8b08；门禁protocol/train脚本SHA一致，独立venv W&B重新鉴权exit0。证据formal-02-preflight-a10/a12.txt。

新正式run=checkpoints/full-epoch1-plan-a-wandb-02；A10 tmux ouro-dflash2-train-a10 shell PID853319执行run_plan_a.sh full full-epoch1-plan-a-wandb-02 --resume ROOT/checkpoints/full-epoch1-plan-a/step-0000021；A12 tmux ouro-dflash2-train-a12 shell PID1862746执行run_plan_a.sh capture full-epoch1-plan-a-wandb-02。模型/optimizer/RNG从原正式step21/1344样本恢复，权重tensor SHA c2f4afdc33481d4607f738c895782c5dec58e60db79b4419eae2d667c10c0604完全一致。没有重置步数/LR，也未采用smoke权重。

14:26快照：连续新增19步，已经step40/13961、consumed2560、loss7.95353746，每步263项指标，未产生exit文件。A10八Trainer卡9377–11449MiB，A12八Capture卡18859–19049MiB，8条10.0.1.172→10.0.1.170 TCP连接均ESTAB。W&B本地状态online，云端API已读回step33，上传状态到39，显示存在短暂延迟且不阻塞GPU；本地账本权威。snapshot/provenance见evidence/formal-02-started.json。

正式Run URL：https://forge.coreweave.com/wandb/529513043-tsinghua-university/ouro-2.6b-thinking-dflash2/runs/1c91c789 （id1c91c789，正式project ouro-2.6b-thinking-dflash2）。Run id/URL已写recipe与状态并将在checkpoint中持久化。heartbeat ouro-dflash2-a已更新为“运行中监控”，保留15分钟频率，禁止按旧阻塞记录重复发射；后续监控最新日志/显存/IB/磁盘、完成全量val后由现有shell自动导出并跑完整2K矩阵。当前未完成全epoch，不能宣称已收敛或已有最终评测结果。此次仅执行已验证候选和更新文档，代码预算仍10/10。


### 2026-12-04 18:01 +08 资源变化（只读巡检）

正式训练step3682/13961，235648样本，loss2.88774；step3500完整断点及128条快检已完成，val loss3.28960。W&B上传至3681，无告警/退出，八条IB连接正常。A10 GPU0–3新增用户ruitaol的SFT_TaH.py训练进程1214638–1214641（父1214399），额外约33–40GiB显存/卡；本任务各rank仍约12–13GiB。A10目前不再独占整机，后续吞吐/ETA可能受争用影响，不能把此区间用于独占性能结论。未终止/修改他人任务，也未重启本任务。A10根盘余4.0GB，homes约4.0TB；保持监控并通知用户协调资源。代码预算仍10/10，无源码改动。


### 2026-12-04 18:46 +08 争用解除快照

首轮快照A10 GPU0–3总显存60–78GB；随后只读复查外部四个compute进程已经消失，八卡仅剩本任务rank853653–853660，显存恢复12247–13249MiB，训练继续到step4424/283136samples。未发送任何停止信号；只能确认复查时争用解除，不推断他人任务退出原因。最新完整断点step4000，W&B无告警。继续原训练与监控，不重启、不改代码。


### 2026-12-04 19:01 +08 外部GPU占用再次出现

A10 GPU0–3出现新的/homes/ruitaol/loop/.venvs/tah2/bin/python compute PID1318602–1318605，额外显存约37–39GiB/卡。此前18:46释放仅为当次快照，不能视作持续独占。本任务继续至step4656/297984samples，最新完整checkpoint4500，快检loss3.20251；IB/W&B正常无退出。未操作他人进程，继续监控并通知资源变化。


### 2026-12-05 04:33 +08 完整epoch与正式导出完成

正式run full-epoch1-plan-a-wandb-02完成13961步/893469样本，epoch_cursor=1、full_epoch=true、smoke=false、stopped_by_signal=false，完整checkpoint step-0013961。末步全量1232条验证loss=3.0031070709228516、CE=2.3971574306488037、acc=0.47564980387687683；验证accepted_draft_tokens=2.8217720985412598仅为训练验证指标，不代替SGLang实测accept length。W&B状态finished，上传至13961，无告警。

官方converter已正式导出/models/Ouro-2.6B-Thinking-DFlash2；独立重算config/model/manifest SHA，文件均可读，完整证据evidence/epoch1-export-verified.json。A12 capture exit0、专属tmux正常结束、八卡0MiB；/dev/shm下13个dflash-target目录时间均为12月3日，早于本独立任务，未删除。A10现有full shell继续自动评测，driver PID2292454，不重复发射；GPU0用于基线/后续DFlash2，余七卡0MiB。AR B1/B2/B4含独立prefill诊断已完成，B8/B16和DFlash2尚待本次矩阵推进；无最终速度或parity结论。代码预算仍10/10，本次只读验收与记录。


### 2026-12-05 04:46 +08 首格正式DFlash2结果

AR五个B已全部完成。DFlash2 B1完成两次重复及prefill独立诊断：whole_decode均值66.18846 tok/s、范围66.11773–66.25918；配对AR均值37.04639，速度比1.78664；两次各1/1请求128个输出token一致。gamma=127/23=5.521739；服务计数accepted_draft_tokens=111、nominal_slots=23×7=161，accept_rate=68.94410%。counter记录完整verify接受的draft、不含bonus；输出在gen_len处截断，故accepted+cycles可大于实际127个decode输出，不能由gamma反推accept_rate。对应源码batch_result_processor.py完整accept-run计数、tokenizer_manager.py分母verify_ct×(draft_tokens-1)，未修改代码。

DFlash2 B2主测结果已落盘，但prefill诊断/最终合并尚未完成，暂不作为完成格。driver2292454与父shell仍运行，full.exit未生成，无已完成格失败；A10 GPU0为评测，余七卡与A12八卡均0MiB。根盘3.9GB、homes3.9TB。快照evidence/benchmark-progress-0446.json，继续现有自动流程。


### 2026-12-05 05:01 +08 矩阵完成、parity失败与资源清理

所有10个主测格及10个prefill诊断pass完成，A10 full.exit=0、A12 capture.exit=0；无OOM/KV容量失败。B1/2/4/8/16 DFlash2 whole_decode=66.1885/128.8252/134.3486/268.5355/436.4008 tok/s，对应配对速度比1.7866/1.7787/1.0635/1.3511/1.5583。严格parity匹配2/2、4/4、7/8、8/16、24/32，总45/62；B4/8/16不得作为无损验收通过。所有请求均128token和length停止。逐请求首次分歧与token值写入RESULTS及evidence/benchmark-final.json。AR两重复全部一致；DFlash2 B4自身重复request3在token69不同，不能在未取logits/KV证据前归因浮点或缓存。

已完成只读审计和交付：完整CSV含各指标min–max/verify计数、逐请求parity、全部验证点CSV、覆盖1–13961步的100步均值训练曲线PNG/CSV、manifest/权重SHA及provenance。只生成记录/分析产物，不改训练/推理/测试源码。双机16GPU全部0MiB，无compute进程、无本任务进程、无相关IB或服务连接，两个专属tmux已退出；旧12月3日SHM目录保留不删。证据evidence/final-resource-audit.json。专属SSH连接保留。

本任务预算10/10耗尽，严格正确性尚未达标。建议申请追加2轮：第11轮同prefix逐位logits/KV及动态batch/graph分歧诊断，第12轮按证据最小修复并重跑同口径矩阵；不得预先宣称根因或放宽native BF16/parity标准。用户批准前停止源码改动，也不自动新增epoch。
