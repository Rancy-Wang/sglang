# SpecForge 全量 DFlash 与 2K 对齐评测

## 身份与预算

- 当前窗口：codex://threads/01a23b07-3fb9-7072-a3c7-0ae6b87f95b9
- 参考窗口：codex://threads/01a23956-0886-7300-958a-c651c3f65fab
- 当前状态：Ouro迁移已核验；A10 Raven全量训练运行中；Huginn已在A12启动全量训练；Inkling第10轮全部训练前置门禁通过，待第三台整机或现有节点释放。最终全量训练/20格评测尚未完成。
- 本地基线：loopspec-test@c8f730219a7fc7b7b6c5516052548dc15734fa62。
- 官方 LoopSpec（只读）：41aa710ed7c9ce908cffa03597be5d1df19d7b56。
- 当前修改验证轮次：12/12（用户明确指定最后候选改为Ouro对齐10K预算；历史11轮完整保留）；只读分析、记录和网络恢复不计源码候选。
- 正式 loopspec 分支无晋升授权；不修改原始模型及官方参考库。
- 用户授权三模型全量训练、四模型权重交付、全部2K评测，以及任务范围内本地提交/push/pull。
- 本地已有七处未跟踪历史证据路径，保持原样，不纳入本任务提交。

## 修改前六项计划

1. **目的**：使用SpecForge完成Raven、Huginn、Inkling标准5层/block16 DFlash全量训练，迁移核验既有Ouro权重，统一交付四模型及同卡同框架2K配对数据。
2. **步骤**：现场选整台8×A100；审计环境/仓库/数据/底座；建立排除held-out的全量训练manifest；独立target adapter和配置；推理tap/embedding/head接线；单句特征与logits对齐、短步训练冒烟；Raven→Huginn→Inkling满卡训练；验证收敛、导出和hash；同卡AR/DFlash配对；汇总全部失败和greedy分歧；资源释放核验；仅loopspec-test同步。
3. **范围**：本任务目录新增数据审计、训练适配、配置、对齐/导出/评测脚本；按核实后的最小需要修改python/sglang/srt/models/raven.py、DFlashWorkerV2和DFlash模型接口。复用参考bench_sglang_4methods.py口径，在本任务驱动增加dflash，保留原方法默认行为。SpecForge原有dirty文件保持不变，新增实现用独立文件/worktree隔离，并记录真实SpecForge源码SHA与补丁。完整Inkling SGLang移植不作为默认路径，按用户授权使用经验证standalone引擎。
4. **成功标准**：三模型均全量数据覆盖，global_step≥10000且有多epoch/收敛证据、训练/验证loss和位置接受率；严格隔离demo尾512和全部reference fixtures；单句5-tap、embedding/head/logits与推理端对齐通过后才启动全量训练。四个标准HF/SGLang DFlashDraftModel目录含config/model.safetensors/export-manifest，Ouro三文件源/目标SHA256相同。四模型×B1/2/4/8/16均有真实测量或具体失败记录，不以未执行替代完成；greedy不等保留首分歧；速度仅同卡同框架配对。未通过门禁不宣称通过。
5. **风险**：R32跨深度tap编号和norm位置；Huginn tied embeddings/embed_scale与head_dim96核兼容；Inkling NVFP4/MXFP8解量化、MoE/sconv/SWA及52.9GB target显存，embed_norm/padded vocab/softcap；训练数据泄漏；全量离线特征磁盘膨胀；共享NFS与其他窗口并发更新；环境漂移与BF16数值差异。先实测吞吐、峰值显存及磁盘预测，再选在线或分离target/draft方式，不缩小数据/步数。
6. **验证计划**：每次GPU运行前nvidia-smi、进程、内存/swap、端口；A10>A11>A12>A13，经本窗口X5 socket。核实SpecForge及SGLang包路径/SHA、CUDA13 compat和原始模型config。单句feature误差、torch.equal、logits与argmax及无capture AR不变；短步forward/backward/optimizer和save/load；八卡torchrun冒烟与完整训练。评测使用原fixture输入IDs/hash，L2048、gen128、greedy/ignore_eos、seed0、TP1/BF16、context4096、mem0.90、radix off/page1/chunk8192/triton/pytorch/no-overlap/full decode graph、prefill graph off。预热后repeats2，whole/live/E2E/prefill/decode分别计时，accept_length=decode_tokens/verify_cycles、accept_rate=100*accepted/(15*nominal rounds)，排除bonus。记录两个repeat的tokens和首差异、min/max、原始计数；OOM/KV失败不改B/L。Inkling standalone独立framework列；训练和评测结束核验本任务GPU释放。

## 2026-12-03 准备证据

- 已读取AGENTS.md、四项项目技能及其方法/代码地图/任务模板/runbook。
- 阅读参考RESULTS、PROFILE_DIAGNOSIS、记录与评测驱动；历史矩阵不能当本任务新配对。参考记录存在strict分歧和Huginn容量失败，最终表应继续明确披露。
- read_thread工具对参考窗口返回空内容（默认host与两个显式host均如此），未声称已读取完整聊天历史；本地落盘结果仍可读取。
- 本地raven.py无set_dflash_layers_to_capture；DFlashWorkerV2已支持可选get_dflash_noise_embedding_scale，Raven尚无对应接口。不得将target embedding缩放自动等同于当前draft训练约定，需远端核实。
- 本地models搜索无Inkling2LoopForConditionalGeneration/inkling2_loop；参考bench_sglang_4methods.py接受任意methods字符串但build_command没有dflash分支，直接传dflash会误跑AR，必须先补驱动和校验。
- 历史three-models-6methods的训练JSON不能证明本任务全量训练，不复用其摘要冒充≥10000步。

## SSH 会话

- 首次X5尝试exec session6160退出255：Connection closed by UNKNOWN port65535，未创建socket。间隔超过30秒后唯一一次重试成功。
- 本窗口X5 socket `/tmp/cm-loopspec-01a23b07-x5`，本地master PID57437，交互session74250；hostname=x5、whoami=ruoxi、远端shell PID477460。2026-12-03 17:03+08核实提示符与ControlMaster存活。未触碰其他窗口socket。
- 本地X5 SSH配置经x5-via-bus-proxy.py；保持现有代理，不修改全局SSH配置。
- A10配置核实ruoxi07@a10.mit.edu；A11/A12/A13亦逐个ssh -G核实ruoxi07及对应主机。
- A10连接待确认：session50638，专属socket `/tmp/cm-loopspec-01a23b07-a10`。ProxyCommand选项在ProxyJump=none之前；ssh -G确认内层指向上述X5 socket，ControlMaster=no、BatchMode=yes、ProxyCommand=false。

## 待执行与限制

- 尚未读取远端SpecForge实际源码、模型config、训练数据或现场GPU状态；用户提供的远端快照是待核验线索。
- 固定训练参数：5层，block16，loss_type=dflash，gamma7.0，anchors512，lr6e-4，warmup0.04，max_grad_norm1.0，BF16；完整R32/R3，OuroR4。
- 全量数据拟使用perfectblend_train.jsonl（核实实际行数及hash后），按内容及token序列排除demo尾512、reference fixtures及验证集，保存全部排除规则、来源行号与计数；不能只从demo子集删除尾512就认为其父集安全。
- 不生成虚构RESULTS或速度CSV；每个阶段只有真实完成后更新状态。

## Round 1/10 — 开始

- 目的：先完成Raven/Huginn的逻辑层capture接线、独立SpecForge HF target adapter、对齐门禁和DFlash评测驱动；本轮先做前向门禁，不在未证明特征一致时开训。
- 具体范围：raven.py；本目录recurrent_target.py、verify_r32_features.py、bench_dflash_2k.py及记录。训练主循环/数据隔离脚本待读取全部接口后纳入同轮候选或下一轮，不能以未验证代码开训。
- tap约定：零基逻辑层输出（完整prelude→32次core→coda），在相应block输出之后、额外stage/final norm之前；Raven [1,50,99,148,197]、Huginn [1,33,65,97,129]。Huginn最后tap129为最后core层输出，未经过进入coda前ln_f。
- HF adapter显式注入与SGLang相同position/token/seed初始化，完整R32；逐样本去padding，避免原生HF忽略attention_mask造成pad污染；不用outputs.hidden_states猜测逐层tuple。
- 门禁要求报告逐tap exact/max_abs/relative_RMSE及完整同前缀logits/argmax，首先检查同端capture与独立hooks完全一致且开启capture不改target输出。跨框架若非逐值相同则保留差异并诊断，不自行宣称用户要求的数值一致通过。
- 当前A10八卡现场0MiB；在单卡门禁前再次检查。全量训练尚未启动。

### Round1结果与环境审计

- 候选b43c88cfef1f5179e4f4fed5e985eb14ff2ad28a；本地AST/CLI路由/diff、commit/push、A10 ff-only pull均exit0。
- A10会话50638已确认hostname=a10.mit.edu、ruoxi07、shell PID2895321、master57497；专属X5跳转。现场八卡均A100-SXM4-80GB且0MiB、无compute进程，可用RAM1.9TiB、swap已用7.9/8GiB，NFS剩余4.1TiB。最高优先级A10满足要求，无需检查低优先级机器。
- SpecForge main@40d8feffdc7ef77a38278802301981897bb6f250；origin为用户fork；两个modified脚本和两个untracked gpt-oss配置保持原样。只读源码快照通过已确认存活的本窗口ControlMaster下载到本地/tmp/loopspec-01a23b07-reference，不修改远端源码。
- Spec环境torch2.11.0+cu130、transformers5.8.1，specforge.__file__对应指定repo；CUDA13 compat/CUDA_HOME显式设置。原训练入口构建eval_loader但主循环未使用，后续必须补实际验证和逐位置统计。
- Ouro迁移已完成（2026-12-03T09:06:08Z），copytree保留全部文件、源目录不变；config/model/export-manifest均源目标hash一致，三个目标文件chmod0644且readable=true。详见ouro-migration.json。
- e38三模型fixture SHA256与用户指定值全部一致。Inkling fixture SHA256=2fa4c9126e0c3791e25fa0a79717a63ca4c75ca59e63bc2ed2782fceb4e57c95；meta确认demo held_out_tail[174488:175000]、四个prompt、reasoning_effort0.0。
- SpecForge原生Raven config具备hidden_size→n_embd attribute_map，但transformers5.8.1 AutoTokenizer触发远程旧RavenConfig初始化时max_position_embeddings尚未设定，抛AttributeError。Huginn/Inkling tokenizer可读；Inkling实际len=200058，合法unused特殊token可用，原始MTP不作为本任务draft。
- Native单句门禁父PID2909946，GPU0(UUID GPU-28724466-676c-013c-747a-ae88ed3f11ec)，命令verify_r32_features.py --stage native --model /homes/ruoxi07/models/Raven-Llama-3.2 --output <TASK_ROOT>/round1/raven；执行解释器为指定SGLang venv，PYTHONPATH指向同步repo/python及SpecForge，native-launch.log记录完整命令。
- 门禁exit1：AutoTokenizer初始化时上述config兼容错误，尚未运行target forward；GPU0结束0MiB。日志根：/homes/ruoxi07/experiments/loopspec/2026-12-03-specforge-full-dflash-2k/round1/raven/{native.log,native.exit,native-launch.log}。不能将本地AST或导入失败标为GPU对齐通过。

## Round 2/10 — 修改前计划与开始

1. 目的：修复已证实的HF5加载兼容错误，不改变模型数值或评测输入。
2. 步骤：按tokenizer_config声明显式PreTrainedTokenizerFast读取tokenizer；独立adapter使用现有SGLang RavenConfig映射原始JSON，再实例化原生HF模型类；仅在内存子类中将HF4 list格式tied keys映射为HF5字典；Huginn恢复checkpoint原FP32频率buffer。重跑单句native/HF两端并比较。
3. 范围：本目录recurrent_target.py、verify_r32_features.py、record.md；raven.py候选保持Round1不变。
4. 成功标准：模型/权重加载无missing或unexpected key，初始化固定R32/position seed0；capture开启不改变AR；输出误差账本按Round1标准，不能降低对齐门槛。
5. 风险：HF兼容类错误tie weights、Huginn频率BF16化、配置额外字段丢失。对原始配置/权重校验，显式恢复FP32频率；不修改原始模型目录。
6. 验证：AST/diff→commit/push/pull→同A10 GPU0、原解释器/compat、新round2目录；每个子进程前0MiB检查、后快照；失败保留Round1日志，不覆盖。

CPU只读诊断已确认Raven现有native config+原生HF模型meta构造成功；Huginn原类在HF5 tie_weights处报list无keys，故需兼容映射。该诊断未加载GPU模型。

### Round2结果

- 候选03e697fb7c14978d37335acd713ff02bf958595f，本地AST/diff、push/pull exit0。
- A10 GPU0父2916105，round2/raven/native.exit=0：完整200层5-tap抽取完成，15-token单句，开启capture与关闭capture的target末位logits逐值相同，显存归0MiB。
- round2/raven/hf.exit=1：原生Raven构造器未调用HF post_init，HF5 from_pretrained结束阶段缺all_tied_weights_keys；尚无HF特征输出或跨端比较结论。单独错误与成功日志均保留，GPU0归0MiB。

## Round 3/10 — 修改前计划与开始

1. 目的：补足原生HF Raven构造器的HF5生命周期元数据，取得独立对齐输出。
2. 步骤：兼容子类在原构造结束且缺all_tied_weights_keys时调用post_init；Huginn已有post_init不重复。核查完整加载账本后重跑HF/native比较。
3. 范围：recurrent_target.py及记录；不改SGLang数学路径和原始checkpoint。
4. 成功标准：Round1既定对齐门禁不变，权重完整加载，无随机缺失权重；capture不影响AR。
5. 风险：重复初始化覆盖权重；只在from_pretrained加载权重前的构造阶段补post_init，且检查missing/unexpected/mismatched keys。
6. 验证：AST/diff、commit/push/pull；GPU0空闲后HF单句，复用未变native候选的round2张量并明确来源SHA；随后Huginn独立native/HF，两端全部退出后核验0MiB。

### Round3结果

- 02aa01ba1f97f2cd048cc2e13768e925ad21f0d4，AST/diff、push/pull exit0；Raven HF exit0，比较exit2/passed=false。五tap relative_RMSE=0.01676/0.02523/0.02820/0.02128/0.04098；末位logits relative_RMSE0.539、max_abs9.546875；两端argmax578相同，embedding/head抽查逐值相同。没有以argmax相同宣称特征一致。
- Native参考来自03e697fb7的round2/native.pt，raven.py自Round1未变；HF来自Round3。独立误差账本round3/raven/report.json。
- Huginn native exit0，132层5tap及capture不改logits通过；HF exit1因native SGLang config未保留旧HF专用block_size字段。GPU0均已归0MiB，尚未训练。
- 数据只读审计：perfectblend_train行数1420909，SHA256=0aa633c56ccbe3262c33d4c864443bdf83eb405ecaf5b1bdd4eab573b9436771。demo尾512全部存在父集（ID和内容各512）。原数据禁止直接开训，必须内容级排除。

## Round 4/10 — 修改前六项计划与开始

1. **目的**：消除训练/部署target特征的实现差异，完成可复用的隔离target数据通道与严格数据准备；保留HF诊断，不把其误差当通过。
2. **步骤**：SpecForge父进程使用独立SGLang target子进程（指定评测venv及已同步源码）；通过Unix socket传输入ID、/dev/shm传原始BF16特征，无量化/归一化改变；每rank子进程与draft同一物理卡，隔离两套distributed全局状态。先单句与既有native.pt逐值比较，检查同端capture不改输出。训练数据准备完整遍历父集，按内容/ID排除heldout及fixture文本/IDs，固定hash划分验证集并保存审计。再准备标准5层配置与原SpecForge模型/loss/optimizer的完整训练驱动，验证统计及checkpoint恢复独立实现，烟测通过才允许full模式。
3. **范围**：新增native_target.py、target_worker.py、prepare_data.py、train_full_dflash.py及必要gate入口/配置文件；本目录内隔离，不改SpecForge dirty源码。raven.py保持已验证的capture代码。HF adapter只补缺失原始字段供诊断。
4. **成功标准**：训练adapter返回的五tap与服务native reference逐值相同，embedding/head语义相同；socket/共享内存重入和正常退出可靠；数据排除数与hash可追溯，任意full运行必须全量manifest、八rank、≥10000 optimizer steps且完成配置epoch数；5层/block16/gamma7/anchors512等固定参数。短训只能标smoke，不导出到最终models路径。
5. **风险**：两套distributed环境冲突、NFS IPC瓶颈、子进程遗留、BF16传输误转float、训练val泄漏、保存/恢复丢optimizer状态。使用隔离env和本机共享内存，完整退出码与child PID；两端记录源SHA、fixture和模型config哈希。不可直接套HF5不兼容loader。
6. **验证**：本地AST/CLI数据规则检查→commit/push/pull→GPU0 native bridge逐值比对与Huginn检查→小batch真实target+draft forward/backward/save/load→八卡smoke；每步只在前置门禁通过后推进。未完成的full训练或benchmark绝不标通过。

- Round4首个CPU-only控制进程导入SpecForge时，yunchang强制查询CUDA而失败；两个模型均未启动target。保留原日志。显式CUDA_VISIBLE_DEVICES=0后用同一候选重跑（环境纠正，无新源码候选）。Raven-visible门禁已passed=true：五tap、embedding、head样本、末位logits、BF16 IPC及连续第二次请求全部逐值一致。Huginn仍验证中。

### Round4完成

- f81a9bacba1a2dbf08af3abfedb04923d6e6a016，A10父2940862；raven-visible和huginn-visible均exit0/passed=true，五tap、embedding、head样本、末位logits、原始BF16 IPC与连续第二请求全部exact。父进程SpecForge2.11、target子进程SGLang2.14；每项实际target源码SHA在report.json。GPU0结束0MiB。
- 这是部署端原生SGLang实现与SpecForge隔离adapter的一致性，不是原生HF参考差异已修复。HF诊断原失败完整保留；后续训练使用通过的native adapter。尚未进行训练梯度/分布式/性能门禁。

## Round 5/10 — 修改前计划与开始

1. 目的：实现经严格隔离的全量数据准备、标准SpecForge训练循环和可恢复/可审计导出；完成未覆盖的生产DFlash逻辑层数量接线。
2. 步骤：完整父集扫描，内容/ID/fixture锚点排除，固定内容hash划分val，模型模板tokenization及assistant loss mask，输出mmap tokens/index和manifest；标准5层config；调用SpecForge DFlashDraftModel、OnlineDFlashModel、BF16Optimizer与FSDP，记录真实optimizer step、epoch、逐位置验证统计；单卡/八卡smoke后才full；先验证head_dim96。修正DFlash辅助配置对Raven的物理层数误判为完整逻辑层数，仅作用huginn_raven。
3. 范围：本任务prepare_data.py、train_full_dflash.py、training_components.py、configs/*.json、记录；model_runner_components/spec_aux_hidden_state.py的Raven层数解析。SpecForge仓库仍保持既有dirty内容不变。
4. 成功标准：原始1420909行全部核对与归类，不设训练样本上限；heldout512不能进入train或val，fixture锚点全排除；完整模式8rank、六epoch、optimizer steps≥10000，保存全部loss/val曲线，不以smoke当full；标准5层/block16/gamma7/anchors512/lr6e-4/warmup0.04/gradnorm1/BF16固定。full最终导出需完整进度与验证证据，未收敛仍不宣称完成。逻辑层范围使用pre+32*core+coda，不用改目标深度规避。
5. 风险：数据mask错位、重复内容跨split、FSDP权重与optimizer分片恢复不完整、native target常驻显存、长任务磁盘。manifest记录模板/hash及过滤原因，逐rank保存master/optimizer/RNG，保留最近两个optimizer checkpoints，最终目录仅完整训练后单独核验导出。
6. 验证：本地AST与静态配置/数据合约→commit/push/pull→CPU数据审计；真实单卡draft forward/backward和save/load、生产DFlash加载冒烟；八卡smoke；全量只在全部门禁通过后启动并监控。不同长度/短步smoke不进入最终2K评测表。

### Round5结果

- 本地候选尚未提交；首次AST检查在training_components.py:144发现未闭合括号，AST子命令exit1（后续git diff --check exit0不代表AST通过）。尚未运行CPU数据处理/GPU梯度门禁，也未同步这批新文件。按修改+验证规范计为Round5失败，不重置计数。

## Round 6/10 — 修改前计划与开始

1. 目的：修复Round5语法失败，完成全量训练驱动的可执行性与隔离数据审计。
2. 步骤：修复统计表达式；审查FSDP参数/optimizer shard、准确恢复游标/RNG与atomic checkpoint marker；核验配置及逻辑层范围；提交同步后全量CPU数据处理与单卡原生target+标准draft的梯度/验证/存储冒烟，随后八卡恢复测试及服务接线门禁。
3. 范围：Round5所列新增训练文件和spec_aux_hidden_state.py；不改SpecForge dirty文件、原始模型及正式分支。
4. 成功标准：Round5全部标准不变；未通过生产加载、单卡与八卡恢复、greedy parity门禁时full模式拒绝启动；冒烟目录不能作为最终模型交付。
5. 风险：Huginn head96 FlexAttention、全量数据模板、八卡内存及NFS保存吞吐；失败记录真实异常，不降低数据/目标深度/训练步数。
6. 验证：本地AST/config/diff与针对逻辑深度范围检查，Git同步；A10 GPU0前后0MiB，Raven/Huginn独立smoke；CPU全量数据manifest审计；实际退出码与日志写入本记录。余下预算4轮含本轮。

### Round6阶段证据（尚未宣布全部门禁通过）

- 候选1a0592b6d3bc918d14b7d74433f8c6f2231e5956；本地全部任务Python AST、三配置5层/block16/tap范围、抽取真实逻辑层解析分支的Raven200/Huginn132/Ouro48/普通模型12检查、git diff --check均exit0。commit/push/A10 ff-only pull完成。
- A10 2026-12-03T09:48:28Z现场八卡0MiB，无compute进程，可用RAM1.9TiB，swap7.9/8GiB已用，NFS4.1TiB空闲；端口快照已检查。全量CPU预处理父2965855、单卡smoke父2965856，完整命令在round6/{data,smoke}-launch.log。
- Raven/Huginn单卡smoke各3 optimizer steps、L128、anchors上限512、block16、5层，分别exit0；两者训练I/O gate含embedding、head样本、全vocab head projection以及5tap均exact。Huginn head_dim96真实FlexAttention前向/反向/validation通过，未改head配置。单卡parent torch峰值约8.87GB/51.50GB，不含独立target子进程；不能将其当完整服务总显存。
- 两者保存标准model.safetensors/config和rank-local optimizer/master/RNG；正常关闭自己的target进程，GPU0均0MiB。短训权重仅保留round6目录，绝不是最终DFlash交付。
- Raven全量数据：source1420909，train1338895、val1328、heldout512、fixture_text2、insufficient_assistant_tokens80172，exit0。最低监督token32正是原SpecForge scripts/train_dflash.py:338的2*block_size规则。所有源行均分类，无样本上限；manifest已下载evidence/data-raven-v1-manifest.json。
- Raven生产服务门禁父2974508，A10 GPU1，UUID GPU-148b5edb-ba34-b6a7-fbdd-17480baea43f：原fixture SHA不变，L2048/B1/gen16/repeat1，AR与DFLASH服务均status=ok，greedy parity1/1请求、16token无分歧；DFLASH15cycles/225slots精确15槽每轮。只验证服务/算法路径，不计最终gen128/repeats2表。服务退出后GPU1=0MiB。
- 八卡smoke父2981599，启动09:56:12Z八卡均0MiB、无GPU计算进程；Raven后Huginn、initial后resume，L3072、3steps、accumulation1、每步checkpoint，resume从step2继续到step3；全命令round6/eight-launch.log。正在执行，尚无八卡恢复一致性结论。
- target_worker新增确定性head_probe全vocab投影诊断，仅diagnostic请求触发；无训练目标数值变化。

### Round6后续结果与调度更新

- 三模型全量数据预处理均exit0，每份都核对1420909行并排除512heldout+2fixture文本命中。Inkling train1341438/val1330/监督不足77627；Huginn完整manifest待纳入本地证据。
- A10 Raven八卡initial L3072、512anchors、3steps、FSDP反向和checkpoint全部exit0。step3权重SHA256=4292c157e3f2b05a5ba2ef72d04e8f21acb38ff83d205de4e18b6b7fb07c6c87。此时并未证明resume。
- launcher在进程退出的瞬间观察GPU1残留4MiB，按空闲检查安全exit90；随后复查8卡0MiB再启动resume父2991581。resume rank0 target在TCPStore端口25592报EADDRINUSE，退出1，其余rank被torchrun关闭。另发现native_target.close对已断socket二次flush抛BrokenPipe，需修复。未产出恢复step3，不宣称恢复一致。
- A10后续GPU1/3被其他窗口进程2997516/2997885占用（非本任务parent/child），未终止或干扰；不能继续在A10整机8卡开训。
- 用户明确补充“A12也可以使用。加速一下训练速度”，授权多节点并行安排。A12专属session37567、shell467877，socket/tmp/cm-loopspec-01a23b07-a12，经本窗口X5 socket。ssh -G核对ProxyCommand在ProxyJump=none之前，内层ProxyCommand=false。
- A12 10:01:17Z：8×A100-SXM4-80GB均0MiB，无compute进程，RAM可用1.9TiB、swap426MiB已用、NFS4.1TiB空闲。现场确认/home(s)共享数据/模型/repo存在，SpecPython2.11.0+cu130、8CUDA设备、specforge.__file__对应指定仓库；SGLang干净loopspec-test@1a0592b6d3。后续选择两台整机并行，A10暂不可用，不跨机器拼接配对评测。

## Round 7/10 — 修改前六项计划与开始

1. 目的：修复八rank独立target的rendezvous冲突和异常清理，接通Inkling标准DFlash训练/推理门禁，并完善评测证据保存，以便在可用整机并行全训。
2. 步骤：每个target使用/dev/shm独有FileStore rendezvous（已有SGLang override接口），清理断socket容错，Linux父进程退出时仅清理其target child；复测八卡resume。Inkling独立worker复用已验证原引擎，在内存加载原始norm后的embedding/unembed/softcap及五tap，明确tap5/17/23/41为对应逻辑visit的层输入、48为final norm输出；新增标准5层DFlash独立推理adapter并与SpecForge输出核对。评测保存两repeat完整流事件/output IDs、均值与range及真实timing来源；六epoch全训门禁保持。
3. 范围：本任务native_target.py、target_worker.py、train_full_dflash.py、training_components.py、bench_dflash_2k.py、新Inkling worker/adapter/验证与导出辅助文件和记录；不修改原始Inkling引擎、模型、SpecForge dirty文件及正式分支。
4. 成功标准：8rank可重复启动/恢复，恢复最终权重逐位一致；三个模型训练I/O/特征/梯度/推理门禁齐全后才各自开全量8卡训练；数据和步数标准不变，最终模型只在完整训练及验证后导出；所有数值差异与OOM明确留证据。
5. 风险：共享NFS跨机代码变动、独立torch环境差异、Inkling softcap/padded vocab/tap约定、8卡资源被并发占用；按主机隔离日志和rendezvous，不触碰其他进程，记录代码SHA与同框架同卡配对。新的训练任务启动前复核现场。
6. 验证：AST/配置及review→Git同步一次→A12/A11可用性确认；八卡Raven恢复与Huginn8卡前后快照；Inkling单句/短梯度及标准草稿forward对照；最终full启动需JSON门禁证据和完整data manifest。当前第7/10轮，不重置此前失败。

- 加速调度：A11于10:04:16Z检查，8张卡全部被其他任务占用（包含其他用户进程），不符合整机要求，跳过并保持专属SSH会话；优先使用明确授权且已空闲的A12。A10/A11状态变化不触碰其他进程。
- Round7先验证启动隔离修复以尽快释放Raven全量训练前置阻塞；Inkling新适配器/评测补齐仍属总任务未完成工作，后续代码候选继续累计轮数，不把未实施项目计为通过。

- Round7候选69d852fec69e1b39601d05484a86c4a215e0a0b8已本地AST/diff通过并push/A12共享NFS ff-only pull；A12 Huginn八卡initial父496294（round7-a12），L3072、512anchors、3steps，正在GPU验证。A10用户再次告知可用，现场仍遇GPU6短任务，直接启动被0MiB guard拒绝exit90；现有父3014985以15秒间隔最多15分钟等整机0MiB后执行Ravenresume，日志round7-a10/raven-eight-resume-wait.log。没有终止其他进程。

## Round 8/10 — 修改前六项计划与开始（本地候选，待Round7远端验证结束再同步）

1. 目的：完成尚缺的Inkling标准DFlash训练与独立推理、完整评测记录和完整训练导出，保持Raven/Huginn已验证数学路径。
2. 步骤：新增只读复用原始Inkling引擎的worker，重新计算folded embed_norm并与旧I/O核对，传BF16五tap与合法unembed；将训练驱动按模型选worker及head softcap，不改原SpecForge loss。实现直接加载标准HF DFlash权重的standalone草稿、48层target的五tap捕获与KV/sconv提交/回滚；与SpecForge draft forward及原引擎AR做门禁。保存每次评测完整流事件、两repeat parity、均值/min-max、实际prefill或TTFT明确区分；完整训练导出强制检查epoch/global_step/validation与配置hash。
3. 范围：本任务新Inkling worker、standard_dflash_standalone.py、验证/benchmark/export文件；train_full_dflash.py、native_target.py必要接线；bench_dflash_2k.py补齐证据。正式分支、原始模型/引擎和SpecForge dirty仓库不变。
4. 成功标准：Inkling全48有效层、三pass不变；5层/block16的标准DFlash推理文件，mask200007<200058，embed_norm/unembed/softcap30一致；单句及short-gradient、8rank和推理门禁齐全后才full。每个模型完整源集和六epoch/≥10000步骤不变。最终报告不混框架、不伪造未测格。
5. 风险：两torch版本、tap输入/输出约定、非对称批长度/尾块截断、stream timing与真实GPU prefilling区别、共享目录正在运行；只在Round7进程完成后同步新候选，长期训练使用固定Git checkout以免后续pull污染其target代码；失败保留日志。
6. 验证：先代码审查/AST与CPU契约，再Git同步；Inkling五tap和I/O双调用一致、标准draft与SpecForge forward对比、KV/conv回滚及greedy parity；各节点整机空闲后8卡smoke，完整模式仅通过门禁后启动。Round7的未完成测试仍需分别收集，不把它们计为Round8通过。

### Round8范围补充（修改前，来自Round7真实GPU失败）

- A12 Huginn八卡resume exit0，step3模型SHA256与initial一致：7254edeb20ea7586af891abdbccc8eed0c9dde41f659b295b1c7a434dae5fd4b。生产DFLASH门禁失败于dflash_utils._table_qk_norm_rope_kernel：D96时HALF48，tl.arange要求2次幂。服务status=error，controller exit0仅表示失败账本写出/清理成功，不能标推理通过。
- 本轮新增明确范围：python/sglang/srt/speculative/dflash_utils.py及python/sglang/kernels/ops/speculative/dspark/fused_kv_write.py的相同D/HALF向量范围；按next_power_of_2分配Triton向量，所有读写掩码按真实D/2或D，RMS分母仍为真实D，不改模型head维度。测试D64/96/128、两种RoPE布局、跳过loc和commit-lens尾部，检查V不变与越界区域不被写；随后重跑Huginn服务/greedy gate。

### Round7完成及正式训练启动

- FileStore修复后A10 Raven八卡resume exit0、权重SHA256与Round6 initial逐位一致（4292c157...）；完整报告round7-a10/raven-resume-report.json。所有6项Raven前置门禁均从实际artifact校验后生成raven-full-gates.json，没有用controller exit0代替服务status。
- A12首轮只因PATH缺ninja失败，现有指定venv/bin中已包含ninja，显式加入PATH后同一候选重跑，无系统安装/驱动修改。Huginn八卡L3072/512anchors initial-env与resume均exit0，sha7254edeb...一致；head96训练FlexAttention成立，生产SGLang核失败另记上节。
- Raven full父3029797，2026-12-03T10:15:18Z于A10现场八卡0MiB、无compute进程、RAM可用1.9TiB、NFS4.0TiB空闲后启动torchrun8。mode=full、data-raven-v1完整集、epochs6、accumulation4、total_steps251046、validate/checkpoint every1000；日志TASK_ROOT/full-raven-a10.log，曲线full-raven-a10/metrics.jsonl，exit文件只在结束后写。10:20Z已实际运行到step90，loss有限，未宣称完成/收敛。
- 为防后续Inkling/推理修复的Git pull影响长训练，使用Git创建固定只读commit工作树/homes/ruoxi07/repo/sglang-dflash-01a23b07-r7@69d852fec69e1b39601d05484a86c4a215e0a0b8；源码仍来自本地loopspec-test push，无远端手改。训练PYTHONPATH和target repo参数均显式指向此工作树；最终SGLang评测仍使用用户指定sglang-lcsv2-bf16。
- A13专属session46154、shell256764经本窗口X5检查，10:26:02Z GPU0和7有其他用户进程且其他卡有非0占用，跳过整机使用，不终止任何进程。现有并行资源为A10和A12。
- Round8优先提交已完成的kernel修复、Inkling worker/训练接线/标准draft forward、导出与全repeat证据，以立即恢复Huginn生产门禁。完整Inkling speculative decode benchmark与独立数值门禁脚本仍待下一候选完成，不能把forward adapter当整套已验证推理交付。总预算不重置。

## Round 9/10 — 修改前六项计划与开始

1. 目的：补齐Inkling标准五层DFlash的独立数值门禁、完整推测生成与同框架配对评测，避免将forward组件误称完整推理。
2. 步骤：原引擎单句native参考与worker传输重复对齐；相同权重/输入对照SpecForge SDPA和独立草稿；block16目标验证只提交接受前缀的KV、sconv及五tap草稿context；逐token AR parity；保存2K双repeat原始tokens、cycle统计/时间与失败。
3. 范围：本任务新增verify_inkling_dflash.py、inkling_dflash_decode.py、bench_inkling_dflash_2k.py，以及必要的standard_dflash_standalone.py和记录修复；不改原引擎、底座、SpecForge原仓库和正式分支。
4. 成功标准：完整48层/三pass；五层block16标准模型，不使用MTP；独立特征与I/O一致、draft前向误差量化、拒绝分支不污染cache；短训/八卡恢复/实际greedy门禁全通过才full；最终训练和评测范围不变。
5. 风险：Torch2.8/2.11内核差异、sconv尾块提交、不同完成长度、显存与NFS；失败如实记录，固定Raven运行checkout不受本候选影响。
6. 验证：审查全路径后AST/契约检查→Git提交同步→A12空闲卡单句/草稿forward/短训/AR配对；整机空闲后8卡恢复；最终fixture不改模板、SHA严格核验，L2048/gen128/repeats2。第9轮不清零历史轮次，剩余第10轮。

- Round8 head_dim核GPU回归exit0，A12GPU0，D64/96/128、NeoX/交错RoPE、非法loc和未commit行、V与尾部storage不变均通过，证据round8-a12/head-dim-report.json。Huginn实际服务gate仍在执行，尚不宣称通过。

- Round8 Huginn服务最终在A12GPU7通过：AR与DFlash status=ok，gen16/repeat1 greedy 1/1请求全16token一致，15 verify/225 nominal slots，未训练smoke草稿接受0。这是开训门禁而非最终性能。路径round8-a12/service-gate-gpu7；exit0，GPU7恢复0MiB。前两次GPU0启动被501MiB/4MiB现场guard拒绝，日志分别service-gate和service-gate-retry，未绕过保护。随后A12GPU0出现其他任务67625MiB，整机full暂不可启动。
- Round9新增代码本地AST与diff检查通过。standalone AR修正旧引擎gen128计时实际多执行一个discarded decode的问题：明确prefill首token+127decode=128。历史LCS/LCSH/LoopCache/Floodgates仅在独立内存AST中为toks_gen及t0加入输出观察，不修改原文件和GPU数学；保留完整overrun原始tokens，按首次送达128token的时间和截断output做同口径窗口/parity，不将历史各算法accept率偷换成15槽DFlash口径。四个原函数均核实各有唯一t0/toks_gen hook。全部GPU验证尚待执行。

### Round9结果

- 候选2b44fbb6cb32a2e562bd27fac337a6257dbe56b9，本地AST及原函数唯一观察hook契约通过，Git push/pull完成。Inkling native/bridge exit0：5tap、I/O、softcap full-head projection、logits、重复传输逐位相同，capture不改变KV/conv与argmax。
- 第一次draft-spec命令误写不存在configs/inkling-dflash.json，exit1；修正CLI为实际configs/inkling.json后同一候选exit0。Huginn报告生成也有同类CLI路径笔误，修正后逐artifact检查完成huginn-full-gates.json。非源码变更，失败命令保留。
- Inkling独立draft与SpecForge在相同标准权重/输入下比较，两case relative_RMSE0.004365/0.004367，max_abs0.0390625/0.046875；通过预先0.005门限，但明确非bitwise。SpecTorch2.11，standaloneTorch2.8。
- Inkling单卡3step反向/save/validation exit0，target I/O gate全部exact，val loss4.83437；只是smoke。
- Inkling随机标准draft decode gate exit1：首分歧输出index1；验证前committed KV/sconv不变，以及n=0/1/2/16的提交全部exact通过。源代码审计根因：原eng._run_layer的M_PAD最大32，而GQA_GROUP3*Q16=48，prefix attention漏掉最后一组head的全部16行；原Q<=9路径不受此问题。
- 八卡initial第一次因其他GPU0任务12941MiB被guard拒绝exit90；bounded15秒轮询整机0MiB后父661463启动。L3072/anchors512训练forward通过，backward所有rankOOM：target52.6–53GiB、parent22GiB，再申请6.11GiB失败，剩余仅4.14–4.54GiB。日志round9-a12/inkling-eight-initial-wait.log，exit1；父子全部退出后八卡0MiB，未动他人任务。

## Round 10/10 — 最后候选修改前六项计划

1. 目的：修复Inkling block16原引擎tile覆盖缺陷与完整anchors512反向显存峰值，完成本轮仍缺的full启动前置验证。
2. 步骤：独立adapter在内存解析原_run_layer，仅将M_PAD选择改为max(16,next_power_of_2(3*Q))，保持Q1/3/8/9原值，Q16覆盖48行；训练增加明确cpu saved-tensor offload选项，用PyTorch原生save_on_cpu保留原SpecForge全部loss/梯度数学，暂存反向所需张量到本机RAM。验证原始/CPU offload loss及全部参数梯度逐值一致，随后8卡L3072/512anchors initial/resume、标准draft greedy/cache gate。
3. 范围：本任务standard_dflash_standalone.py、inkling_dflash_decode.py、train_full_dflash.py、新verify_saved_tensor_offload.py和record/evidence；不改原始Inkling引擎/底座/SpecForge源码；A10固定r7全训不受影响，Huginn固定r8全训数学不变。
4. 成功标准：Q16 prefix attention所有GQA行被覆盖，实际greedy与AR32token通过且拒绝状态隔离；offload与原始loss/grad相同，不减少anchors/data/L/depth；8卡worst-case反向+checkpoint恢复完全相同，全部门禁证据齐全再full。
5. 风险：PCIe传输吞吐、pin-memory与FSDP/checkpoint hooks交互、BF16不同Q导致数值分歧、长序列target内存；完整保留误差/OOM/退出码，不用环境修复掩盖源码新迭代。
6. 验证：本地AST/diff与tile覆盖契约→commit/push/pull→空闲单卡CPU-offload梯度对照/标准draft前向复核/AR与DFlash；全机空闲后8卡3step initial及step2恢复step3，检查模型SHA相同；最后候选失败则停止代码修改，说明需要新增预算，绝不开始第11轮。

### Round10阶段证据（八卡offload仍未运行）

- 候选2f729feec56fd2bd29752b675fecf528e4b667b5，本地AST/tile覆盖契约/diff通过，push/pull完成。CPU-offload对照exit0：原loss与offload均12.71015739440918，58个参数梯度全部逐位相等，参数/anchors/原SpecForge loss未减少或替换；evidence/inkling-offload-report.json。
- 修复Q16后，已训练3步标准5层draft的decode gate exit0：同引擎32token AR完全一致（1/1、无首分歧），验证前committed KV/sconv不变以及n=0/1/2/16的提交全部exact；29cycles，accept0.45977%仅smoke，不是最终2K指标。evidence/inkling-decode-gate.json。
- 同Torch2.11再测标准draft，relative_RMSE仍约0.004365/0.004368，说明前向BF16误差不能归因于跨Torch版本；两种实现均记录非bitwise，保持0.005原定门限。数学路径差异未据此隐瞒，后续完整2K逐请求parity仍须实测。
- A10 Raven全量在step1000完成1328条验证：loss5.01769358、teacher-forced token accuracy0.121149824，完整checkpoint-00001000落盘；11:03Z继续至step1224，无full完成/收敛声明。
- A12发现其他窗口持续评测父668607：/homes/ruoxi07/repo/LCS/benchmarks/bench_lcs.py，输出experiments/lcs/2026-12-03-ouro-lcs-vs-floodgates/a12-round-5-retry，GPU0不断在cell间加载/释放。已停止仅本任务等待shell682641（尚未开GPU训练），避免在其cell间隙抢整机；未动其他窗口进程。已异步询问用户资源协调，默认等待其自然结束。先在空闲GPU7运行Inkling L2048/B1,2/gen16/repeat1服务门禁父694991；不计最终数据。

- 用户回复其他A12任务“过一会会停掉，等停掉后你就可以使用了”。11:09:26Z父668607已退出、八卡0MiB、无compute进程、RAM可用1.9TiB；已启动本任务八卡offload测试父704560，round10-a12/inkling-eight-initial-active.log，仍未宣称通过。
- Inkling L2048 B1/B2、gen16/repeat1的AR/DFlash服务门禁已全部status=ok且parity分别1/1、2/2。GPU7各cell前后0MiB。完整gen128/repeats2尚未运行。
- Ouro正式2K评测启动前失败exit1，KeyError global_step：旧export-manifest字段为metadata.global_step=10000，新驱动只读顶层global_step。没有启动GPU、没有改动原manifest或模型；final-ouro-a12-gpu7.log保留。已按10轮上限停止代码修改，并异步请求追加第11–12轮用于兼容新旧manifest且保留训练>=10000门禁，等待用户明确授权。现有训练/既定GPU验证继续，不把等待或后续操作重算新预算。

### Round10八卡offload后续（同一源码候选）

- 最初CPU-offload八卡测试完成step1/checkpoint1后停止推进；四个target子进程消失，未取得明确异常堆栈。仅对本任务torchrun704572发送SIGTERM，未触碰其他任务；失败日志及step1 checkpoint保留。py-spy对本任务rank被系统拒绝ptrace，未提权。可能是独立target/draft进程缓存竞争，尚未把假设当确定根因。
- 同一2f729feec5候选、相同L3072/512anchors/5层/block16和CPU-offload，以PYTORCH_NO_CUDA_MEMORY_CACHING=1重跑，round10-a12/inkling-eight-nocache退出0：3步、validation、checkpoint全部完成，loss12.2552→6.5519→6.3151，smoke val4.64109。没有缩小张量或更改源码/模型数学。11:24:50Z复核八卡均0MiB，无本任务target/rank残留。
- 禁用CUDA缓存时PyTorch peak_allocated_GB返回0，不能作为显存占用；独立5秒采样nvidia-smi记录峰值73261MiB（采样值不是精确瞬时峰值）。原始telemetry及metrics收入evidence。后两步约58.1/52.8秒，包含保存checkpoint的区间；不是完整数据集平均step耗时，不据此宣称加速或完整训练ETA。
- 11:25Z同一环境从checkpoint2恢复到step3，父740189，日志round10-a12/inkling-eight-nocache-resume.log；尚待最终权重SHA比对。此验证完毕将优先在A12启动Huginn全量训练，与A10 Raven并行。
- A10 Raven11:24:50Z第1790步、loss有限；仍是第一epoch，不宣称完整训练或收敛。

- Inkling八卡resume退出0，最终模型SHA256=845aecf625e742f99519a50551c339a17c447ed47710097a3e652246b8fa4d36，与initial逐位相同；loss/梯度范数/验证统计亦相同。报告round10-a12/inkling-resume-report.json。GPU清理过程中短暂4MiB，等待到八卡0MiB后才启动下一训练。逐artifact哈希核实后生成inkling-full-gates.json，要求cpu saved-tensor-offload和PYTORCH_NO_CUDA_MEMORY_CACHING=1；只证明开训门禁，不代表全训/收敛/最终评测通过。
- A12 Huginn全量父750033于11:29Z启动，nohup并重定向stdin；现场八卡0MiB、无compute任务，RAM可用约1.9TiB、NFS约3.9TiB，检查端口。使用固定r8 checkout@5c42c2cf1e7feece4b327235f37ad7944721b456、完整data-huginn-v1、epochs6、accumulation4、validation/checkpoint每1000步；日志TASK_ROOT/full-huginn-a12.log，输出TASK_ROOT/full-huginn-a12。和A10 Raven并行，未改变收敛标准。
- 11:30Z再次查A11八卡均占用；A13 GPU0/7有占用且其他卡4–10MiB；X5仅2×RTX5090且已占用，不满足8×A100。Inkling无第三台完整空闲节点，未启动全量、未设置可抢占其他任务的后台启动器。

- 11:31:30Z Huginn full启动事件确认world_size8、train1339548、total_steps251166、epochs6，target五tap/embedding/head projection均exact；11:32:16Z已完成step3，loss15.3036、grad_norm53.5521有限。Raven11:32:22Z已完成step1991，loss4.51514。两项均未完成首epoch，不能交付最终权重。

## Round 11/12 — 用户追加授权与修改前六项计划

用户回复“允许追加。继续完成。”，授权此前请求的追加2轮，总预算12轮，历史10轮不重置。

1. 目的：修复Ouro旧导出manifest导致正式评测在GPU启动前KeyError，保留训练步数门槛。
2. 步骤：新增严格step读取函数，同时接受顶层global_step及旧metadata.global_step；同时存在而冲突、非法类型、缺失或小于10000均拒绝；把实际读取值/来源纳入provenance。
3. 范围：本任务bench_dflash_2k.py、纯函数manifest_steps.py、独立CPU格式契约测试test_manifest_steps.py、record/evidence。原始/交付模型manifest与训练程序不改。
4. 成功标准：两种有效10000步格式均可评测；未训练/冲突/非法记录不能绕过门槛；原Ouro三文件SHA不变；正式L2048/gen128/repeats2/B1,2,4,8,16的AR和DFlash实际运行，全部错误如实记录。
5. 风险：兼容逻辑误选字段或放行不完整权重；训练运行checkout必须保持固定，评测使用指定共享checkout，GPU资源现场检查不抢占其他任务。
6. 验证：CPU两格式及非法输入契约、AST、diff审查→本地commit/push loopspec-test→远端可访问后ff-only同步、Ourohash核验、空闲单卡同环境配对。GPU未执行不能记通过。

- 本轮首次远端write_stdin(session50638)工具自动审批拒绝：approval required by policy, but AskForApproval is set to Never。调用未执行，不据此判断训练失败或SSH已断。A12状态调用因前项异常尚未执行。本地操作可用，先完成可审查修改；不虚报远端实时进度。

- Round11本地测试：python3 test_manifest_steps.py与python3 -O test_manifest_steps.py均exit0（两测试方法、25个格式案例）；三文件AST及git diff --check通过。函数使用显式ValueError，不依赖assert，拒绝冲突步数/字符串/浮点/bool/负数/不足10000。
- 工具拒绝仅发生于向旧交互PTY写命令；空读原session正常。各专属ControlMaster -O check确认存活，经显式限定命令的复用通道exec_command允许读取，未新建认证连接。按技能允许的已确认ControlMaster额外通道继续，每主机顺序执行。
- 11:38Z Raven2091、Huginn49步仍运行，loss/梯度有限。A11/A13均无任何0MiB GPU，暂时不能启动Ouro单卡配对或Inkling整机训练。
- 远端共享SGLang干净loopspec-test@2f729feec5；Ouro交付config/model/manifest三hash与迁移记录完全一致，metadata.global_step实值10000。

### Round11已完成的验证与持续执行状态

- 候选856282bcc747fc6a06f8a0ef5330311f2dfea96e已push及远端ff-only pull；CPU契约在spec Python远端再次exit0，真实Ouro export-manifest读取结果(10000, [metadata.global_step])。SGLang环境import实际评测驱动、构建B1/2/4/8/16各AR/DFLASH共10组命令通过，显式保留optimized、TP1与block16；此为CPU接线检查，不代替GPU兼容性/性能结论。
- 在共享checkout更新前，经Git创建Inkling固定工作树/homes/ruoxi07/repo/sglang-dflash-01a23b07-r10@2f729feec56fd2bd29752b675fecf528e4b667b5，供后续full --repo与PYTHONPATH使用，匹配inkling-full-gates.json的SHA。只读原模型/SpecForge dirty仓库，无远端源码手改。
- 2026-12-03 19:41:32+08实测Raven2200、Huginn77步，均仍运行；NFS3.9TiB剩余。三模型全训/最终导出及20格评测尚未完成。A11/A13资源不满足0MiB要求，未为正式评测占用它们。
- 已创建本窗口heartbeat续查automationId=specforge-2k，ACTIVE，每30分钟继续检查资源、训练/checkpoint/验证、调度Inkling、导出和正式评测。只在实际完成最终交付、GPU释放和记录推送后关闭。若机器不可达/审批失败/预算耗尽需如实报告，禁止虚报后台已完成。当前11/12，剩余1轮代码候选，未擅用第12轮。
- 下一次GPU动作：优先空闲整机启动Inkling固定r10完整6epoch、accumulation4、cpu offload且PYTORCH_NO_CUDA_MEMORY_CACHING=1；A10/A12原训练持续，不占其GPU评测。单卡正式Ouro需原fixtureSHA、指定SGLang环境和共享checkout、--methods ar dflash --batches 1 2 4 8 16 --length 2048 --gen-len 128 --repeats 2，输出独立主机/GPU目录，现场前后0MiB。启动前再次核验资源/内存/进程/端口，不把其他持续评测的cell间隙当整机可用。

## 训练时长口径纠正（用户质疑Ouro约一小时训练）

用户追问“为什么全部训练要这么久？Ouro的训练当时花了一小时左右，24GPU就训练完了”。只读回溯迁移权重TRANSFER_PROVENANCE后找到原始配置与日志，不能再把本任务自选六epoch说成用户不可更改的硬要求或必要收敛时长。

- 对应Ouro权重的历史配置：/homes/ruitaol/loop/configs/experiments/specforge/ouro-2.6b-thinking-dflash-dp3.yaml。num_epochs=10但max_steps=10000先截停；batch_size=2、accumulation_steps=1、trainer nproc=3；managed_local明确GPU4做capture、GPU5/6/7做trainer，共4张GPU。SHARD_GRAD_OP、objective_chunk_blocks128、objective_checkpointing=true、Mooncake分离流水线。
- 历史consumer计数：/dataset/ruitaol/specforge/outputs/ouro-2.6b-thinking-dflash-dp3/control/refs.jsonl.consumed_count为count60000、bytes817562515520；与10000步×3rank×batch2一致。日志restart5显示base_prompts1290261，使用完整数据源并不表示已遍历全部有效样本。原run不是六epoch完整消费。
- 历史日志/dataset/ruitaol/specforge/logs/ouro-2.6b-thinking-dflash-dp3-restart5.log末尾W&B summary：optimizer_step_time_s0.53124、global_samples_per_second11.2944；W&B run20261102_081612，step10000 checkpoint约09:39，与约一小时量级相符。未把末步计时当全程均值。
- 当前global batch8×1×4=32，约133.9万有效样本×6≈803万样本处理次数，约25.1万optimizer steps；相对旧Ouro60000样本约134倍，更新次数约25倍。这是周级ETA的主要量级来源。当前Raven约32/2.32=13.8样本每秒，Huginn约32/7.64=4.2样本每秒；不能把完整时长差都归因为每步内核更慢。
- 当前实现还未采用历史异步capture/trainer流水线，每rank同步target后draft、microbatch1并累积4次；这些是优化候选，但未profile量化其独立损失，不冒称已经证明具体加速倍数。R32、Huginn更大hidden/head与Inkling解量化也不能作为不核对训练量的借口。
- 已明确承认：把参考Qwen示例num_epochs6固化为本任务必要门槛，且未先对照Ouro实际max_steps和消费量，是方案制定偏差。原始用户要求全量数据与收敛，不能未经澄清改成只消费60000或320000样本即称全量完成。
- 已异步请用户明确口径：保留全量覆盖、取消未经验证的固定六遍并优化吞吐（推荐），或对齐Ouro10000步预算、允许未遍历全量并依据验证追加。等待回答期间原Raven/Huginn继续保存进度，不改其学习率/优化器、不丢弃checkpoint；暂不新启动Inkling固定六epoch计划。heartbeat必须先读取本节，待用户口径明确再调整计划；尚未使用第12轮代码候选。

## Round 12/12 — 用户紧急口径调整：Ouro对齐10K与分离流水线

本节覆盖之前固定六epoch/251K及等待训练口径选择的计划。用户明确授权停止旧训练、保留产物、不沿用旧LR断点，新的独立输出干净初始化。训练源仍完整且排除heldout，但不要求遍历全量。

1. 目的：三模型严格10000步、400步warmup、余弦退至0、global batch6或8，消除原固定六epoch和Inkling共卡内存瓶颈。
2. 步骤：停止匹配本任务输出的旧torchrun，保留checkpoint；训练入口增加ouro-aligned budget、batch/SHARD_GRAD_OP、subset/full验证、消费计数和resume隔离。新增5producer+3trainer独立进程池，/dev/shm有界请求/响应、按确定性样本顺序消费、后台预取、超时与父进程退出清理；Inkling解除CPU offload及禁CUDA缓存。独立调度器保证Raven结束/释放后Inkling接棒，保存状态日志；导出/收敛报告改为明确10K预算和全量最终验证。更新同窗口heartbeat，不自动重开旧长训。
3. 范围：本任务train_full_dflash.py、export_full_dflash.py、新budget/producer_pool/launch/契约验证辅助脚本、必要training_components接线、记录；不改原始SpecForge脏文件、底座、正式分支或原Inkling引擎。
4. 成功标准：训练global_step10000、total_steps10000、global_batch6/8、consumed60000/80000、从零400步warmup余弦完整曲线；pool BF16特征/诊断逐位一致、训练按序可恢复且无丢重样本、SMOKE短程保存恢复一致；Inkling5/3训练不使用CPU-offload或no-cache。末步全量验证数量准确、标准HF导出manifest如实budget_profile=ouro-aligned-10k，不声称六epoch。
5. 风险：producer失败/队列死锁、进程生命周期、SHARD_GRAD_OP显存、batch2长序列、梯度checkpoint、跨rank验证padding、学习率末步与恢复偏移、分离队列随机顺序；有界窗口与显式sample/request identity，CPU契约及GPU门禁后才full。预计小时数需实测，不能保证预算结束一定收敛。
6. 验证：审查预算与采样/消费/验证契约、AST、原loss/梯度数学不变、Git diff；一次候选commit/push/pull后A10/A12空闲检查，Raven8rank、Huginn/Inkling5producer3trainer含L3072/batch2 smoke、checkpoint恢复SHA、原单句特征门禁。完成既定短测后开Raven/Huginn新10K，并由真实调度器接力Inkling；若候选需改源码，停止并申请第13轮，绝不重命名重计。

- 2026-12-03T11:56:58Z仅SIGTERM Raven torchrun3029960，11:57:02Z仅SIGTERM Huginn torchrun750371；均核对/proc argv --output精确匹配旧任务。停止审计full-raven-a10-user-stop.json/full-huginn-a12-user-stop.json。原产物保留。

- Round12候选本地9个Python文件AST通过，test_ouro_aligned.py四项预算/旧checkpoint拒绝/预取有界有序/不把预算完成视为收敛测试与历史manifest两项测试均exit0，diff-check通过。实际队列BF16与原SpecForge10000步LR CPU契约、GPU短测尚待同步后执行。
- 计划细化：同一候选包含launcher和node relay；A10训练Raven后优先Inkling，训练均完成后导出/评测；A12训练Huginn后导出/评测。controller只清理自己创建的进程组，保存前后GPU/内存/端口快照。消费仍是原SpecForge loss，无CPU offload，pool只预取一批，结果按请求ID和顺序对应。
- 验证稳定性判据作为报告而非伪造保证：固定256子集在6000/8000/10000 loss相对范围<=5%、accuracy范围<=3pp，全部loss/grad有限，最后全量验证与LR到0。预算结束仍允许导出诚实标注converged=false的10K预算权重用于评测，不自动加步数或把预算完成当充分收敛；最终报告必须披露实际判断。此为用户明确改成硬停10K后的交付语义，原验证数据与阈值证据保留。
- heartbeat specforge-2k已更新为最新10K/分离式计划与12/12预算，不再包含旧6epoch、CPU offload和禁CUDA缓存要求。

### Round12远端验证进展与预算阻塞

- 测试候选280da88d5e0d38474d6def6c266d5880078a4ff3已push及共享repo ff-only同步。旧训练停止后A10/A12八卡0MiB，原checkpoint保留。
- verify_pool_cpu.py实际BF16共享内存队列、乱序响应按请求顺序拼接及payload回收均执行通过；整个脚本exit1，失败于学习率峰值误差阈值1e-12。只读复核原SpecForge调度器：第400次更新使用0.0006，第401次使用0.0006000000160638094，衔接误差1.606e-11，10000次更新后LR为0；400/10000预算本身正确。未更改断言、未把脚本整体记为通过。日志round12-a10/pool-cpu.log、pool-cpu.exit。
- Raven新8rank、batch1、accum1、SHARD_GRAD_OP、L3072短测及step2恢复到step3均exit0，五tap/embedding/head单句检查exact；两个最终model.safetensors SHA256均e37986c0e30c5f59ecc54b33cc5d71929df28b81367ecd41932789f81590787b。路径round12-a10/raven-initial及raven-resume。12:18Z后八卡恢复0MiB。
- Huginn在A12运行5producer+3trainer、batch2、L3072短测，已完成step3和验证，尚需等待checkpoint/清理/恢复及SHA。Inkling同拓扑短测suite已在A10启动，父3221787，round12-a10/inkling-smoke.log。两者不构成正式10K开训，最终门禁未完成。
- 已向用户明确申请追加第13轮，用于修正学习率验证的浮点误差判定以及同候选冒烟确认的必要问题；等待授权期间只验证当前候选，不修改源码。正式10K训练未启动，不能称三模型均进入正式训练。12/12预算不重置。

## Round 13/13 — 用户追加一轮：调度器数值验证与正式开训

用户明确答复“追加1轮（第13轮）”。不重置历史轮次；本轮结束后再需源码修改必须重新授权。

1. 目的：修正CPU验证脚本对原SpecForge调度器浮点舍入的错误拒绝，保留严格10000/400步预算；完成新拓扑门禁后干净启动正式训练。
2. 步骤：核对stock调度器实际warmup/cosine实现，验证完整10000步曲线、warmup单调/余弦单调、峰值相对误差与末值0；将舍入偏差显式输出。完成当前Huginn/Inkling恢复SHA检查；若未发现其他错误则不修改训练数学及流水线。
3. 范围：verify_pool_cpu.py与record/evidence；若本轮冻结前GPU暴露必要问题，先补充具体根因/范围，否则不扩大修改。
4. 成功标准：队列BF16/乱序结果/回收测试仍exact；学习率10000步逐值符合原公式到合理浮点精度、warmup400/末值0、错误步数或曲线不能通过；三模型新拓扑L3072反向/恢复SHA一致。正式运行新目录、global6/8、无旧optimizer恢复。
5. 风险：放宽峰值检查掩盖错误曲线；以逐点解析曲线、阶段单调和精确末步消除，仅容纳已测1.606e-11调度器衔接偏差。保留Round12脚本exit1证据；不把不同候选的测试伪报为当前SHA新跑。
6. 验证：本地AST/CPU预算和manifest契约/diff；待Round12所有GPU进程退出再commit/push/远端同步；远端完整queue+LR验证及必要新候选GPU门禁；对未变训练代码保留文件hash与先前执行SHA，可明确复用其测试证据。全门禁核实后部署固定Git checkout的A10/A12 node relay并确认真实训练step日志。

### Round13验证完成与正式调度部署

- 最终候选4c19ddd28fa08f697ab5db64320e3eabc04458d9已commit/push并远端ff-only同步；固定训练checkout为/homes/ruoxi07/repo/sglang-dflash-01a23b07-r13。相对Round12仅record.md及verify_pool_cpu.py改变，训练/target/pool源码逐文件hash保留，未重复声称在Round13 SHA上新跑GPU测试。
- 六项本地CPU单测、AST及diff-check通过。远端round13/pool-cpu.log exit0：队列BF16 exact、乱序响应正确复原、payload回收；10000点曲线最大绝对误差1.60638094623064e-11，400步warmup、最终LR0，四种错误曲线均拒绝。容差为rel1e-7/abs1e-14，保留原调度器不改训练超参。
- 三模型Round12 initial/resume全部exit0，L3072、SHARD_GRAD_OP、无CPU offload且原生CUDA缓存；step3模型及loss/grad_norm/LR/validation精确一致。Raven SHA e37986c0e30c5f59ecc54b33cc5d71929df28b81367ecd41932789f81590787b；Huginn d37a8e0b068047ce2bef3cefe4b35d03e80ea72efd29667231f7a7f40aefe7bf；Inkling 82756525c7278e2cb17d7ad515d7bbd6eb48eff41072161f254d9d9d5d29507b。全部结束后A10/A12八卡0MiB。Inkling Trainer实测保留显存约63GiB，不能引用预估<25GiB；本次完整L3072/batch2反向未OOM。
- 全部历史六项artifact再次核验SHA，更新当前target_io及eight_gpu_backward_resume证据到新拓扑；新gates与resume报告为TASK_ROOT/round13/{raven,huginn,inkling}-{full-gates,resume-report}.json。明确区分旧生产推理gate与本次训练topology gate，最终128token评测尚未运行。
- 2026-12-03T12:26:09Z两个持久node relay启动：A10父3236711，A12父843929；日志TASK_ROOT/ouro-aligned-a10-relay.log、ouro-aligned-a12-relay.log；状态各自同名目录/state.json，训练日志train-raven.log/train-huginn.log。A10按Raven→Inkling，A12 Huginn；每次launcher现场核验整机空闲并记录before.json。此次为新目录干净初始化，无--resume旧学习率。12:26:38Z仍在加载阶段，暂未把launch事件冒称已完成optimizer step。
- heartbeat specforge-2k更新为13/13预算、固定checkout、新拓扑与新日志；不重复启动已存在relay，最终评测逐格审计。未授权第14轮。

- 12:27:06Z Raven、12:27:44Z Huginn均写入mode=full/start，分别训练源1338895/1339548、验证1328/1327；total_steps10000、warmup400、global8/6、accum1、SHARD_GRAD_OP均从正式日志核实。12:29:15Z实际optimizer step Raven218、Huginn46，loss/梯度有限；Raven最近100步均0.5605秒，Huginn含启动的前46步均1.9677秒且最近一步1.533秒，尚不据短窗口承诺完整ETA。正式启动快照（含GPU UUID/内存/端口检查）evidence/round13/formal-start-snapshot.json；Inkling正式训练尚未开始，由A10 relay等待Raven完成后接棒。

### Raven 10K预算完成及A10接力（2026-12-03 22:03+08）

- Raven14:01:55Z完成optimizer step10000，consumed_samples80000，LR0；14:02:47Z完成1328条全量验证，loss3.749813203037862、teacher-forced token accuracy0.20254433025005372（不是decode accept rate）。14:02:58Z完整checkpoint-00010000写入、training_schedule_complete；14:03:07Z launcher exit0，八卡恢复0MiB。训练入口start至最终checkpoint约95.9分钟。
- 最终checkpoint model.safetensors SHA256=6b4418b67faf3a809f7771d8d299f368855e0a786d168b7e1fa6286a400eb10d，metrics SHA256=fe3479969efbbeb9c24cd82df13e42b8dfec26aa55df81fc9690c1efdbee258b。checkpoint/全量验证/释放证据保存在evidence/raven-10k，原训练路径TASK_ROOT/ouro-aligned-raven-a10。标准HF最终目录导出由已部署node relay在Inkling训练后执行，当前不能声称已导出。
- 运行既定assess_convergence.py，无代码修改：converged=false，唯一未过项为最后6000/8000/10000固定子集loss相对范围7.237%>5%；accuracy范围2.239pp在3pp内。子集loss3.97798→3.75808→3.70205持续改善，但不能宣称预设平台判据已满足。按用户硬停10000预算保留此判断，不擅自追加训练或放宽阈值。
- A10 relay14:03:07.693Z自动启动Inkling新完整训练；其before.json再次核实八卡0MiB，5producer+3trainer/global6、完整数据源、无CPU-offload/no-cache；14:03首次复核仍在加载，实际step另核实。A12 Huginn14:02:55Z为3408/10000，loss/grad有限，继续原运行。
- 14:04:35Z Inkling已完成正式step18，consumed108，loss6.6790、grad_norm4.6752有限；最近三步0.816/0.721/0.621秒，仅启动短窗口，不当成稳定全程ETA。Raven→Inkling接力已实证，不需要另开整机或重复启动。

### Inkling 10K完成、两模型导出与Ouro评测阻塞（2026-12-04 01:03+08）

- Inkling16:29:05Z完成10000步、消费60000、LR0；16:33:01Z完成1330条全量验证，loss3.3056837149132465、teacher-forced accuracy0.24022590319825016；16:33:13Z最终checkpoint完成。全程训练loss/grad有限。既定平台判据converged=false，仅最后三次loss相对范围8.243%>5%；accuracy范围2.619pp通过。按硬预算停止，不加步数/不伪称充分收敛。
- A10 relay正常完成Raven/Inkling导出，标准目录均可读且三文件SHA再次核验。Raven config062b9aa6af6404d489f9837811d691c22ff5a7e13d9f91ce9d0ed01aae941e0c、model6b4418b67faf3a809f7771d8d299f368855e0a786d168b7e1fa6286a400eb10d、manifest8a655bd8fcfea40ec21981e9b27f2fadab70ac1d843a7556f2f945a0b82c270d；Inkling config5c766210d1c880fd3f0368a535526867e3b7501124a59920632c99e003682ac1、modelb84499d060abe04c0f07b3b265163910c9bfe7de3e231c99e1856cc105568cd9、manifestee32b08516e8ffe0922000499b1cea2b353e4b4c44cb6429fc24e07c12b149f3。导出路径/homes/ruoxi07/models/Raven-Llama-3.2-DFlash及Inkling-2-Mini-DFlash。
- 正式A10 GPU0评测已开始。Ouro AR五档成功，但DFLASH五档均在模型加载前被kv_cache_hook.py:handle_loopvq_compatibility拒绝：optimized profile的speculative_algorithm白名单遗漏DFLASH。完整错误ValueError: The optimized Ouro decode profile requires Triton with AR, LoopSpec or LCS-v2. 不是OOM；原失败cell完整保留final-a10-gpu0/ouro/dflash/L2048-B*/，不能将benchmark驱动exit0记作五档成功。
- 已只读检查hook及Ouro实现；初步修复范围为仅允许标准BF16/Triton DFLASH经过optimized profile检查，原LoopVQ限制保留，并必须做GPU差分/完整正式评测。当前13/13预算用尽，已异步请求用户追加第14轮；尚未获授权，未修改源码或改变profile绕过检查。Raven/Inkling既定评测、Huginn训练继续，不重复请求或擅用新轮次。
- 17:02:52Z Huginn9806/10000，loss/grad有限，仍未完成最后验证/导出。17:05Z Raven正式B1 DFLASH已完成两次汇总：whole_decode38.72799tok/s、accept_length2.645833、accept_rate11.38889%、parity_complete=true；其余挡位仍在运行，不能外推全矩阵。

### 三模型10K全部完成与评测进展（2026-12-04 01:33+08）

- Huginn17:14:07Z完成1327条全量验证，loss3.3963708808391546、teacher-forced accuracy0.21970087937782773；17:14:57Z完整step10000 checkpoint及完成事件，消费60000、LR0。平台判据converged=false：末三次loss相对范围8.081%>5%，accuracy范围2.747pp通过。原训练数据/数学/预算未更改。
- Huginn已导出/homes/ruoxi07/models/Huginn-3.5B-DFlash且可读、SHA重新核验：config61131787e4cfe2c7e2520cb5205f3ed3b91261680fcc92dbc69402a1547d5568；model9bab9bd1f471c3c751753a631ec8113dc56104f5fbff42349313900d7bdc9c59；manifest18ebdd58e4700be1ac91861d631916153511ad6c855fc161d0f2bbb02f26c017。至此四个指定DFlash目录齐备；不等于评测/收敛要求全部完成。Huginn A12 GPU0评测继续，AR B16已记录configured_kv_capacity_limit：24724<34880，未改B/L/genlen。
- Raven A10 GPU0五档AR/DFLASH均完成计时。DFLASH B1/2/4/8/16 whole_decode均值38.72799/66.33442/124.47175/154.64945/212.22717tok/s，对应同卡AR speedup1.15084/0.98614/0.95463/0.64828/0.50555。B8两次repeat均6/8请求匹配，第3和7号请求在0-based第7token首次分歧（AR353、DFLASH9）；其余四档全部repeat通过。低接受率和批量减速如实保留，不能宣称普遍加速或全档greedy无损。
- A10 node relay已结束，Inkling benchmark exit1是cwd不在Git仓库导致git rev-parse HEAD失败，尚未开始GPU测试；原日志ouro-aligned-a10-relay/benchmark-inkling.log保留。无需源码更改：从固定r13仓库cwd执行完全相同脚本/参数，使用新输出TASK_ROOT/final-a10-gpu0-inkling-cwd，日志同名.log，父3712757；启动前八卡0MiB、无compute进程、RAM约1.9TiB可用并检查端口。仅修正执行目录，不伪计新源码候选、不覆盖失败目录。
- Ouro参数白名单修复仍等待已提交的第14轮授权，不反复询问，也不改profile规避。现有Huginn和Inkling评测继续。

### 现有评测全部结束与报告归档（2026-12-04 02:10+08）

- 无新增源码候选，仍13/13。聚合60格原始result.json，生成RESULTS.md、MATRIX_DFLASH_2K.csv、GREEDY_DIVERGENCES.csv、REFERENCE_COMPARISON.csv、VALIDATION_TOKEN_POSITIONS.csv；使用临时报告生成器与bundled Artifact Tool写入/检查表值，按用户明确要求仅交付CSV和Markdown，不生成额外xlsx。此为已有结果分析，不更改运行行为或消耗/重置代码轮次。
- 60格中33格完成计时、25格启动/计时包装错误、2格KV容量拒绝。20个DFlash格点中14格有计时，5格greedy exact、9格strict mismatch；5格Ouro白名单启动失败，Huginn B16容量拒绝。56个逐请求首分歧完整列出，失败数值留空，不以0伪造。两次均值/min/max与原repeat逐项核对，15-slot计数、127×B/cycles、同GPU同框架AR比通过独立数据检查；Inkling首分歧由原output_ids重新计算并与已有parity汇总一致。
- Huginn B2/4两次均全部分歧，B8每次4/8匹配；B1通过。B16 AR容量24724、DFLASH22152，要求34880，均configured_kv_capacity_limit。Inkling DFlash五档均有分歧，匹配合计0/2、2/4、4/8、8/16、16/32；所有档位均慢于同引擎AR。尚无逐首分歧数值归因，不预断为BF16舍入。
- Inkling四种对照方法LCS_v2/LCSH/LoopCache/Floodgates五档全部NameError: torch is not defined。只读定位bench_inkling_dflash_2k.py:LegacyTrace.instrument：inspect.getsource会unwrap，而function.__globals__与getsourcefile仍取torch装饰wrapper，编译时namespace错误。下一候选建议用inspect.unwrap取得统一源函数/全局命名空间/文件，再用装饰函数CPU契约及每方法GPU冒烟验证，保留原引擎数学与原失败日志。该问题不同于已修正的运行cwd；不能通过远端monkeypatch绕过轮次纪律。原第14轮请求只针对Ouro，新候选需明确涵盖此额外计时包装修复；未获授权前不修改。
- 原始聚合JSON留在TASK_ROOT/round13/completed-evaluation-audit.json，SHA256=395a8582293fd5cc4bcaf67e456e3abd9e6f0835be4f2081c5d6635eef107291。evidence/round13/completed-evaluation-summary.json保留完整计时/计数/provenance/异常/已记录parity，仅省略原始token/events/cycles数组；完整原件不删。新增report-data-audit.json保存行数及检查结果。
- A10/A12于2026-12-03T18:10:27Z再次核验八卡均0MiB且无compute进程，RAM各约1.9TiB available。final-resource-check.json保留UUID/内存/swap与退出码。既定训练和评测均结束，专属SSH主连接保留。当前全部权重已交付，但Ouro与Inkling对照评测需源码修复，尚未完成任务验收；不把训练预算完成误称充分收敛。
