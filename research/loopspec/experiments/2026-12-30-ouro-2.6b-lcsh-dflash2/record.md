# Ouro-2.6B-Thinking LCSH-DFlash2 · 2026-12-30-ouro-2.6b-lcsh-dflash2

独立预算 1/10。2026-12-30 13:09 +08，CPU 准备中。基线 SGLang loopspec-test 8001d41d0239c5915b8d36b7dae5e82c4fa1be3f，SpecForge test 80b4ffba152e52a64443240e8a666548e28dffb5。无正式分支授权。使用用户最终指定的路径 B，从 Stage 1 step-0013961 开始。设计稿中的 Stage 2 起点与混合日程不适用。

## 1/10 改动前六项计划

1. 目的。冻结 Ouro R4、48 层、norm 前五个 tap [1,12,23,34,45]。用共享 fc/hidden_norm/context_kv 匹配真实 LCSH 条件尾部，保持现有 Pure、V1、V3 和 checkpoint 参数集合，验证是否减少无目标支持的提议。
2. 步骤。经 X5 在独立目录以 CPU 复核只读 TokenCache、prompt、实际采样来源和完整断点，建立不可写权重副本。先按样本与 epoch 抽 anchor、h/W，再取 R4 和同位 h−1 个浅层特征。按 22/2/25/51 和 W8/W7 60/40 起步，八槽前向后移到相对尾槽，复用 K16、rank256、γ7 和现有 selector。准备探针、GPU 等价、等成本 Pilot、双阶段训练、发布、同卡验收和等待命令。先测共享投影，不添加 shallow_fc 或 B1。
3. 范围。SpecForge test 的 algorithms/objectives/{inputs,lcsh,protocols/dflash2,execution}.py、modeling/draft/layers/attention/masks.py、必要的 batch 接口与 tests。SGLang 仅本目录的审计、采集、探针、训练、门禁、评测、接续脚本及记录。独立 /homes/ruoxi07/repo/{SpecForge-ouro-lcsh-test,sglang-20261230-ouro-lcsh}，任务根 /homes/ruoxi07/experiments/loopspec/2026-12-30-ouro-2.6b-lcsh-dflash2。禁止改 runtime、保护模型或 VarLoop 的固定检出和进程。
4. 标准。Gate 0 给出两个原始集合实际重复率和校验摘要，单列受污染与独立验证口径。Gate 1 全 h/W、saved/live/reset、首尾监督、严格 SWA2048、越界、隔离、ADT、Pure h1/W8 损失与梯度回归。探针用相同前缀与真实头，d0 对真实 tail ADT 差≤0.02 时优先 d0，否则 replay。Gate 2A/2B 通过后 C0–C3 各 256 步同 16384 条，比较 1e-4/3e-4，纯路径退化时停止扩训并审查 B1。3A 893469×1、13961 步，3B 100000×3、4689 步，GBS64、5% warmup、后段 cosine 到零、W&B online、只读种子和防覆盖真实重载。
5. 风险。原 1024 条可能已被旧训练看到，不能宣称无泄漏。饱和头部、掩码跨轮、h3 误读 P1、浅层污染、BF16 近并列、图回放、NFS 争用与跨机重复接管均须核查。VarLoop 绝对优先，当前不占用 GPU。仅在其已发布且单机配对期间允许另一整机空闲时跑先导，双机正式训练须完整 paired 成功且两机都通过实时准入。任何缺证、冲突或失败均不准跳过。
6. 验证。本地运行 ruff、git diff --check、python -B -m pytest 和 CPU 小模型前反向。按路径检查提交、push，专属 X5 转发到 A10/A11，仅独立干净检出同步并复测。CPU 审计低优先级、单进程，日志放任务根。后续在独立 tmux 验证 Stage 0A/B、真实 MixedCycleGraph 与 HybridTailGraph、恢复/热启动、16 桶、同卡八方法另加 Baseline W8，B1/2/4/8/16、固定输入 2048 与 HumanEval 164 上限 2048 分表。T1/p0.7 Sampling 检验分布、零支持、尾部贡献、零回缩和满宽图，Greedy 单列 ID 与停止边界。计时独立于详情，区分 TTFT、decode、e2e。未经实测不报收益。

## 1/10 准备结果与 2/10 修改前六项计划

- 13:09–13:12 +08。原会话句柄已失效，旧控制套接字拒绝连接。重新验证 X5 主机密钥并通过专用保活通道转发 A10、A11，X5 ruoxi 77684，A10 ruoxi07 1508，A11 ruoxi07 46273。A10 专用 tmux ol30-isolate-1 对上述两个新目录执行 git clone --single-branch --depth=1，rc=0，干净，SHA 同基线。未向原实验机器发出 GPU 查询或 GPU 任务。
- 1/10 首版 audit.py 未提交。uvx --offline ruff format rc=0，ruff check rc=1（4 项 C408、RUF059、SIM118）。运行时审计未开始，不把格式修正计作数据结果。
1. 目的。消除首版 lint，完成 1/10 同一策略的缓存/权重实测、Scheme A 和接续。保持原保护范围。
2. 步骤。用字典字面量和明确的 safetensors 键列表，核对逐行 mask、原始输出和用户键，推送单独审计提交先跑。并行实现 h/W、双轨注意力、相对尾部、真实捕获接口和分阶段门禁。
3. 范围。沿用 1/10 限定的 SpecForge objectives、masks、测试及 SGLang 本实验目录。训练和服务运行时代码不会写入其他历史目录。
4. 标准。保持 1/10 全部门槛，权重 SHA、canonical、rank 文件、两份缓存、prompt 交叠和可独立评估的子集均可复查，CPU 必须通过 Pure 梯度和逐槽 oracle。
5. 风险。safe_open 不是普通字典，不盲用自动修复。不能由 length 统计反推温度，不能让受污染样本决定 Pilot。所有 GPU 门禁仍以后续实测为准。
6. 验证。ruff、git diff --check 和 pytest，A10 低优先级 CPU 执行 audit.py，新检出仅同步两测试分支。沿用 1/10 Gate 2–5、主机隔离和所有失败停止条件。

## 2/10 实测与交叉审查

- SGLang f88dbfe0b73428ffd8edec4141c6e7e9f4696c0f，push 与新独立检出 pull --ff-only 均 rc=0。A10 专属 ol30-audit-r2，CUDA_VISIBLE_DEVICES 为空，nice 19、ionice idle，旧 Ouro venv python -B audit.py，rc=0。evidence/gate0.json SHA-256 8c877d0192430724c067378c9e466ac25b2970cba52a23a3fb668018d71a78da。仅审计通过，**独立性不通过**。
- legacy 893469/1232，共 542209982/1060606 token；on-policy 100000/1024，共 173614604/1815982 token。两份 manifest、所有声明文件哈希及索引通过，四 split mask=16 冲突均为 0。1024 条中 1008 条首用户经 NFKC 与空白归一化后命中旧训练，涉及 1322 个训练样本。991 条源行相同，978 条到 thinking 起点前 token 完全相同。仅 16 条未命中这轮检查，不能代表整体。保留全部 16 桶作有污染的描述性结果，禁用于选型。
- 对齐全部 101024 条与原始输出。缓存 manifest 未载温度、top_p 或生成上限。因长度停止的 train 19533 条和 val 217 条均为 3072 个新 token，与旧文档 4096 不一致。d4ccd48891 生成脚本可覆盖的默认值为 0.6/0.95/3072，未找到能证明实际温度、top_p 的启动记录，不能据此认定为 0.7/0.95 或默认值。
- step-0013961 正好 12 份文件，8 个 rank 与 model.pt ZIP CRC 通过，完整 SHA 表见 gate0.json。complete.json 56190876ad192dc3f9f4c95aa9fac1fdc6eb8cb15d324535150809900f04e8d9，model.pt 36a485c67e889312d5c0ae849b3531617708f9511836dc896cf26d1b17abc20c，权重张量 5d88b098db4c722e74ae593ee33777ee69191c77586fd49f4a220a28341b0451，canonical/model.safetensors b72d3db32ae44d9b1a1e97d341841e31c0ccfaf66f731cd39a32507734734a7e。仅将模型和描述文件复制至本任务 seed-checkpoints/step-0013961，目录 0500 文件 0400，未复制优化器或 RNG。实配 48 层 R4 与上述五 tap。
- SpecForge 未提交候选本地 python -B -m pytest（LCSH、canonical、ADT、flex、objectives、VarLoop、Dory、Raven）rc=0，61 passed / 14 subtests，31.52s。ruff check rc=1，SIM211。独立复核要求杜绝 host 重抽、缺浅层误用 off 路径，补有掩码空洞及多批次的差分用例。当前 GPU 测试 0 次。

## 3/10 修改前六项计划

1. 目的。解决检查提示和上述契约缺口，分离开发集与盲测集，保留原训练及验证输入，准备可审计的零干扰接力。
2. 步骤。按源行和全轮次用户连通分量对两份 train 排除污染。仅让 clean legacy 分组进入先导选型。严格比对加载键和权重。冻结预抽的锚点，C0 走 Pure，C1 显式 off，C2/C3 要求浅层值及精确可见性。探针同步实际图与分布记录，预排分阶段启动。
3. 范围。SpecForge 仅上述 lcsh.py、protocols/dflash2.py、masks.py、test_lcsh_dflash2.py。SGLang 仅本目录内的 CPU 复验、数据分组、探针、训练与门禁、评测、接力脚本和测试及本记录。执行环境仅两处新检出。
4. 标准。原损失和梯度差分通过，浅层错位/缺值明确失败，分组可复核。选型只用独立样本，真实 p 不在 K 上重归一。VarLoop 发布、配对和整机准入未满足前不得使用相应节点 GPU。所有阶段必须有真实证据才能进入下一阶段。
5. 风险。重复用户、转述、分布差异使得验证集规模与适用范围受限。不可把缺失的生成参数补猜为实测值。检查图捕获与采样状态、邻接位置、实际词表、层 tap 和 ABI，未跑的 GPU 项不写为通过。
6. 验证。先本地 ruff、diff --check、CPU pytest、真实小模型；按两仓精确文件列表推送测试分支，再在独立目录低优先级 CPU 复验、严格载入、演练等待与拒绝路径。GPU 留待 VarLoop 符合交接条件后，仍按 1/10 的顺序和指标执行。

### 3/10 CPU 进度

- SpecForge test 5188ce7764ae6d26e5ac4074e4e19b3d1428424c，git diff --check、ruff、push 各 rc=0。原 CPU 回归加两项，python -B -m pytest -p no:cacheprovider -q --tb=short tests/test_lcsh_dflash2.py tests/test_modeling/test_canonical_dflash2.py tests/test_algorithms/test_loss_execution.py::AcceptedDraftTokensTest tests/test_algorithms/test_flex_layouts.py tests/test_algorithms/test_objectives.py tests/test_varloop_dflash2.py tests/test_dory_target_binding.py tests/test_raven_target_binding.py，本地 rc=0，63 passed / 14 subtests，31.17s。
- A11 ol30-sf-r3 首次原样复验 rc=1，62 项通过。canonical HF restore 在 TemporaryDirectory 释放 NFS 路径时报 Errno 39，独立于 LCSH 数值。只改进程临时文件位置至 mktemp -d /tmp/ol30-ruoxi07.XXXXXXXX，复跑同组测试。无源码或行为参数改变。

- ol30-sf-localtmp-r3，A11 同一提交同组 pytest rc=0，63 passed / 14 subtests，0 skip，2 个 SWIG deprecation warnings，60.74s。NFS 临时目录问题已隔离。SGLang 6c76dfff90d787304e4886aa223860b38c255cdf，push、独立 pull、A10 ol30-holdout-r3 python -B -u holdout.py 各 rc=0。Gate 1 严格载入真实副本 81 键，canonical 全等，目标 embedding 与 lm_head 原值一致且不入 state_dict。warm-start.json SHA-256 96f8ea5f449a28cbcc4189caa17dbac24690e3301fb9aedea4b374f19558235d。
- 原始 1420909 行按所有非空用户轮次 NFKC、空白归一化、casefold、跨行连通分组，排除两份 train 和 onpolicy val 关联组后，legacy val 剩 1230/1232 条。固定分组哈希拆分 pilot 611、blind 619，onpolicy val 仍仅 16 条未命中。evidence/holdout.json SHA-256 15695dd6e83a055ca4e3767c8ca18d3470b2ef0e005a229fe1baf164e5b799a3。仅证明此键下的隔离，不证明无语义改写。

## 4/10 修改前六项计划

1. 目的。将已验证的加载与条件损失联接真实运行时，并以发布、配对与整机准入的证据约束交接，绝不提前占用 GPU。
2. 步骤。用隔离进程在真实图读出前保存已知头、浅层投影、尾部 readout，在最终验证前读取 p、q 并与裁剪后的接受量对齐；同前缀对比 real/off/d0/phase/replay。准备先导与正式日程、等价门禁、配对方法矩阵、等待器。计时禁用探针。
3. 范围。仅本目录的探针、服务驱动、离线、训练、评测、环境、等待脚本和 CPU 测试及记录。复用原实验只读接口，不编辑任何运行时文件，SpecForge 维持 5188ce77。
4. 标准。先导固定从 611 条内抽 128–256 个组，阶段 0 和 2A/B 用真实上下文，覆盖 h1–4、W7/8。两组拒收分母分开，禁止将 recall 当 overlap；首尾无越界，W7 仍跑 8 槽。两机间任何证据冲突、GPU 外部进程、改版或退出非零均不启动。
5. 风险。CUDA capture 中不能做主机同步，已知头不一定落在 top16，BF16 前缀实现差与拒绝条件需要单列。不得仅凭空闲或单个退出码抢卡。保留完整全量受污染报表，真实选型留待 GPU。
6. 验证。CPU 执行调度、attention、p/q、选择门禁与等待器状态机的正反测试，ruff、diff --check、新独立检出复测。只启动 CPU 等待器。VarLoop 交接后再在受控 tmux 实跑 Stage 0A/B 与 Gate 2A/B，其后按 1/10 顺序。

### 4/10 本地 CPU 验证

- 两套独立验证子集涉及 541 个先导组和 540 个盲测组。原生 legacy 缓存到 assistant 头部结束，服务探针追加 Thinking 后缀 [3,198]。先导从 541 组内固定抽 192 个，四种模式使用同批提示。观察器仅在单独诊断服务中加载，读取 MixedCycleGraph、HybridTailGraph 原始 h、原始和发布计数、q、p、相位特征、浅层与 selector。按 prompt 组而非 token 配对，p 不在 K 上归一。
- 实验判定预注册。以 d0 相对 real 的逐组平均 tail ADT 绝对差 ≤0.02 决定代理，保留 95% bootstrap。Gate 2 的 BF16 暂定相对 L2 上限分别为 tap 0.05、fc 0.02、KV 0.03、readout 和 logits 0.05、unary 0.02，记录 top-k 完全集合命中，边界差上限 0.125，条件 q L1 上限 0.05。门限是候选判据，未实测。每个 h/W 必有覆盖。等算力定义为相同 256 步 / 16384 样本，C3 额外 replay 的实际耗时另计。相同 LR 下相对 C0 的真实 V1/V3 sampling 净尾部收益配对 95% 下界须 >0，h1 开发集 ADT 下降不可超过 0.02；仅选 C1 或 Stage 0B 判定的代理。无胜者不自动扩训。3A 5% warmup 后恒定，3B 3e-4 cosine。W&B online 项目 ouro-2.6b-thinking-lcsh-dflash2。Stage 4 先报告 16 桶，再报 8 方法和另列 Baseline W8。采样前两 token 的配对置换检验作为异常筛查，不等于分布证明。
- 本地 uvx --offline ruff check *.py hooks/*.py、ruff format --check、bash -n env.sh、git diff --check、CUDA_VISIBLE_DEVICES='' python -B -m pytest -p no:cacheprovider -q --tb=short test_cpu.py 均 rc=0，14 passed in 4.16s。两种 world 全日程无重无漏。GPU 准入、图捕获/数值、Pilot 和速度均尚未执行。

- SGLang loopspec-test 12da64b5cadc7f1a9e413eca369ae9aef13fe3ca。push 与新目录 pull --ff-only rc=0，A11 ol30-cpu-r4 pytest 同组 rc=0，14 passed in 5.11s。A10 ol30-preflight-r4 python -B -u preflight.py ol30-sf-localtmp-r3 ol30-cpu-r4 rc=0，gate1.json 0a694d43739daf8036f1c7e703d53cb7b6a8183e69730617aac2f49f50eb9c90 **被下述附加实测否决，禁止用作接力凭据**。尚未排入 GPU。
- A10 ol30-real-r4，CUDA_VISIBLE_DEVICES 为空，python -B 读取真实模型，seed=1，12 个 token，anchor=3，synthetic BF16 taps。强制带零有效浅层的 h1/W8 与 Pure loss 精确比较 rc=1，8.180657386779785 对 8.166561126708984，差 0.014096260070800781。ol30-shape-r4 隔离实验 rc=0，在同一输入仅移除 3 行不可见浅层后两条路径均为 8.166561126708984。W7 与 W8 共用 8 槽读出，h1–4 全部 shape 检查通过。定位为全空浅层仍扩展 K/V 布局引发的 BF16 数值差，不归因到具体算子，原精确门槛不降。

## 5/10 修改前六项计划

1. 目的。对无有效浅层的批次恢复原生 K/V 形状，确保 h=1、W=8 严格 Pure 回归，保留已失败证据。
2. 步骤。全空浅层通过校验后省去额外 key。h1/W8 权重复用原始监督，包含非连续掩码。混合与 h>1 仍须屏蔽跨间隙标签。把八种条件下的真实权重差分纳入只读 CPU 准入，重新核查检出和证据。
3. 范围。SpecForge 仅 lcsh.py 与 test_lcsh_dflash2.py。SGLang 仅本实验的 contract.py、env.sh、admit.py、preflight.py、probe.py、train.py、测试和记录，维持零运行时修改和原 4/10 诊断。
4. 标准。保持之前全部测试，新的全空上下文与非连续 h1/W8 loss 和参数梯度逐位一致，真实模型实测 h1/W8 差为零，八组的 first、recall 分母与 W7/W8 读出均一致。旧 gate1.json 不得触发接力。
5. 风险。全空特判不能掩饰漏采或破坏可见性，不能把全空路径的等价外推到混合批次任意浮点 kernel；避免在混合训练主路径追加设备同步。
6. 验证。双仓限定 diff，ruff、pytest、bash -n，先推送 SpecForge 后在独立目录 CPU 复验，再通过带新提交哈希的 preflight.py 重跑真实张量与八组合检查。成功后两台专属 CPU 等待器仅检查交接文件；禁止提前查询或分配 GPU。

### 5/10 本地结果

- SpecForge d2757f855acfea2d77fb3ddbd550ac882a34eb71，test push、ls-remote、diff --check、ruff、同组 CPU pytest 各 rc=0，64 passed / 14 subtests，31.14s。lcsh_slots 的主机张量长度只承载是否使用三个浅层位置的调度信息，逐批断言与实际可见性一致。保留 C0 及 h1/W8 原始 mask 行为。
- SGLang 本地 bash -n env.sh、ruff check、ruff format --check、git diff --check、pytest test_cpu.py 各 rc=0，14 passed in 4.01s。新门禁凭据按运行代码完整 SHA 命名，必须额外验证真实模型全部 8 个组合。

### 5/10 双机 CPU 验收与接力登记

2026-12-30 13:46 +08。运行版本 SGLang loopspec-test 9b68dd0a99b2b957070439fa5dd86f846e5922bd，SpecForge test d2757f855acfea2d77fb3ddbd550ac882a34eb71。两测试分支 git push、git ls-remote 和指定新检出 git pull --ff-only 均 rc=0，两个新检出状态干净。后续纯归档提交不拉取到已登记检出。

- A11 ol30-sf-r5，SpecForge 与 3/10 相同 pytest 命令，rc=0，64 passed、14 subtests、2 SWIG warnings，53.73s。ol30-cpu-r5，python -B -m pytest -p no:cacheprovider -q --tb=short test_cpu.py rc=0，14 passed in 5.18s。两组均无 skip。
- A10 ol30-preflight-r5，在专用检出根目录加载本实验 env.sh，CUDA_VISIBLE_DEVICES 为空，nice -n 19 ionice -c 3 python -B -u preflight.py ol30-sf-r5 ol30-cpu-r5，rc=0。独立来源组 192 个，<think> 后缀 [3,198] 经原 tokenizer.json 解码确认。W&B 仅核实 netrc 凭据项存在，未登录或创建 run。81 键严格载入、canonical 逐张量及冻结绑定检查通过。evidence/gate1-9b68dd0a99b2b957070439fa5dd86f846e5922bd.json SHA-256 9ca13d438d1eeec6fc00fc0af1098cd57d18214f51fc7d274674d3de6321053a。
- 同 4/10 真实权重与合成输入的 CPU 前向。W7/W8 的 7 个候选读出对每个 h 逐位相同。下面数值仅作回归，不是验证集效果。h1/W8 与原 Pure 的 loss 和原始 ratios 全部逐位相同。真实服务 Gate 2 未执行。

| h | W7 loss | W8 loss |
|---|---:|---:|
|1|8.47505188|8.16656113|
|2|7.29648066|7.24751616|
|3|9.29983330|8.72217464|
|4|6.96216965|8.32270432|

- 13:46:39、13:46:41 +08，A10 ol30-a10-relay-r5、A11 ol30-a11-relay-r5 独立 tmux new-session rc=0、has-session rc=0。各自 cd 专属 SGLang 检出，export OL30_PIN=9b68dd0a99b2b957070439fa5dd86f846e5922bd，source 本目录 env.sh，python -B -u relay.py。日志位于 /homes/ruoxi07/experiments/loopspec/2026-12-30-ouro-2.6b-lcsh-dflash2/logs/ 对应会话名 .log，退出时存 .rc。现场仅 relay/waiting-a10.json、waiting-a11.json，均显示 CPU wait only，未发现 VarLoop Stage 2 发布或配对完成证据。未查询 GPU 或占用 GPU。未接触 VarLoop 固定检出、进程或会话。
- 每 30 秒核查一次交接文件，初始等待上限 30 天。允许 A11 在其链路退出 0、发布已验证且 A10 开始 paired 后独立整机过准入并做先导。A10 只能等完整配对成功。若 VarLoop 链路非零、过期、门禁缺失或先导无胜者均不放行。两台整机重新准入后才可正式训练。GPU 门禁、实际 h 分布、p/q、速度、三阶段训练、W&B 线上同步、导出和验收全部待实测。下一步在真实图上核查所有相位与代理偏差，若发现问题改动前先记 6/10 计划。

## 6/10 修改前六项计划

1. 目的。修复 `admit.py` 中静态 `SwapTotal - SwapFree > 4 GiB` 误判导致的 A11/A10 准入死锁（实测 A11 `MemAvailable=1.75 TiB`、A10 `1.94 TiB`、运行 105+ 天遗留 8 GiB 静态 swap 且 `vmstat si=0/so=0`、`/proc/vmstat pswpin/pswpout` 1s 增量为 0），改为区分历史静态 swap 与活跃 swap 抖动，同时不放宽内存、磁盘、GPU 与交接门禁。
2. 步骤。在 `admit.py` 抽离 `swap_counters()` 与 `check_host_memory()`；保留 `MemAvailable < 128 GiB` 必拒；当静态 `SwapUsed > 4 GiB` 时，若 `MemAvailable < 256 GiB` 仍必拒，若 `MemAvailable >= 256 GiB` 则采样 `/proc/vmstat` 1s 内 `pswpin+pswpout` 增量并在 `> 1024` 页时拒收，同时将 `swap_pages_1s` 写入准入 JSON；在 `test_cpu.py` 补全 5 组正反单测；本地 lint/单测后仅推送 `loopspec-test`，先停旧 `ol30-a{10,11}-relay-r5` 并归档旧 `relay/` 为 `relay-r5-swap-blocked/`，再在独立检出 `sglang-20261230-ouro-lcsh` pull，于 A11 CPU-only 重跑 `ol30-cpu-r6` 与 `ol30-preflight-r6` 签发新 `gate1-<SHA>.json`，最后重启 `ol30-a10-relay-r6` 与 `ol30-a11-relay-r6`。
3. 范围。仅 `sglang/research/loopspec/experiments/2026-12-30-ouro-2.6b-lcsh-dflash2/{admit.py,test_cpu.py,record.md}`；SpecForge 维持 `d2757f855a` 不变；不触碰任何 runtime、VarLoop 检出/进程或受保护模型。
4. 标准。本地 `ruff check`/`ruff format --check`/`git diff --check` 及 `check_host_memory` 正反单测全过；A11 `ol30-cpu-r6` 15 passed / 0 skip、`ol30-preflight-r6` `rc=0` 且产出新 `evidence/gate1-<SHA>.json`；重启后 `ol30-a10-relay-r6` 保持 `CPU wait only` 且不触碰 A10 GPU（VarLoop `paired` 正常继续），`ol30-a11-relay-r6` 写出 `relay/pilot-admit.json`（含 `swap_pages_1s <= 1024`）并在 A11 8 卡启动 `probe`。
5. 风险。不得因放宽静态 swap 掩盖真实内存压力（保留 128/256 GiB 阶梯阈值与 `/proc/vmstat` 活跃换页阻断）；须先停止 `r5` 等待器再拉取检出并归档旧 `relay/`，防止 `os.link` 写 `waiting-*.json` 冲突或新旧版本混跑；A11 `ol30-cpu-r6` / `ol30-preflight-r6` 必须保持 `CUDA_VISIBLE_DEVICES=''` 且不干扰 A10 VarLoop `paired`。
6. 验证。本地静态检查与 `admit.check_host_memory` 单测 → 精确路径 `git commit` + `git push origin HEAD:refs/heads/loopspec-test` → 停 `r5` 并归档 `relay/` → 独立检出 `git pull --ff-only` → A11 tmux 运行 `ol30-cpu-r6` 与 `ol30-preflight-r6`（复用不变的 `ol30-sf-r5`）→ 启动 `ol30-a{10,11}-relay-r6` 并实测核验 A11 `pilot-admit.json`、A11 8 卡 `probe` 进程启动与 A10 `paired` 零干扰。

### 6/10 CPU 验收与接力恢复结果

- 2027-01-02 01:02–01:05 +08。运行提交 `SGLang loopspec-test c1a5c80765e0765fd70f66d175a8c227b0fa4dfe`，`SpecForge test` 维持 `d2757f855acfea2d77fb3ddbd550ac882a34eb71`。受保护分支未变动（`sglang:loopspec=82a851f6fe12c6e17354054fd7b160594f203b66`、`SpecForge:main=40d8feffdc7ef77a38278802301981897bb6f250`）。
- 本地检查：`ruff check admit.py test_cpu.py`、`ruff format --check`、`git diff --check` 及 `admit.check_host_memory` 5 组正反断言均通过（本地无 `torch`，完整 `test_cpu.py` 于 A11 复验）。
- 已停止旧 `ol30-a{10,11}-relay-r5` 并将旧 `relay/` 归档至 `relay-r5-swap-blocked/`（保留原 `waiting-a{10,11}.json`）。独立检出 `/homes/ruoxi07/repo/sglang-20261230-ouro-lcsh` 已 `git pull --ff-only` 至 `c1a5c80765e0765fd70f66d175a8c227b0fa4dfe` 且双端 NFS 干净无改动。
- A11 `ol30-cpu-r6` 首跑 `15 passed in 4.75s` 但外层双引号转义导致 `.rc` 写入空行；改为独立单引号脚本重跑 `ol30-cpu-r6b`，`rc=0`、`15 passed in 4.52s`、无 skip（日志 SHA-256 `e04e14d3190df4ffc47b40c6e504b1ff29bfb66065f0d6699a604ba75492fb43`）。
- A11 `ol30-preflight-r6`（复用 `ol30-sf-r5` 与 `ol30-cpu-r6b`，`CUDA_VISIBLE_DEVICES=''`）`rc=0`，`passed=True`、`real_cpu_cases` 8 组全过且 `h=1, W=8` `loss == pure_loss == 8.166561126708984`；`evidence/gate1-c1a5c80765e0765fd70f66d175a8c227b0fa4dfe.json` SHA-256 `87d567e76264bceeb415c8f387d2ef0f12772e2eea7ff8529622ecd3adbd31ce`。
- 01:05 +08 启动 `ol30-a10-relay-r6` 与 `ol30-a11-relay-r6`（`OL30_PIN=c1a5c80765e0765fd70f66d175a8c227b0fa4dfe`）。A10 保持 `CPU wait only a10`、`waiting-a10.json` 落盘且零触碰 GPU 0 的 VarLoop `evaluate.py paired`（`r3-ar`）与其余无关会话。A11 立即通过 `free_node(True)`（`MemAvailable=1,874,971,440 KiB`、`SwapTotal=8,388,604`、`SwapFree=56`、`swap_pages_1s=0`、8/8 A100 UUID 登记于 `relay/pilot-admit.json`）并拉起 `probe-a11-{0..7}`。本归档提交不拉取到 `sglang-20261230-ouro-lcsh` 以保持 `HEAD == OL30_PIN`。

## 7/10 修改前六项计划

1. 目的。修复 `features.py` 在 `phase`/`replay` 浅层重放循环中直接调用 `self.net.layers[i](pos, hidden, fb, 0)` 未进入 SGLang `forward_context` 导致 A11 8 卡 `probe.py` 在 `ouro.py:139`（`get_token_to_kv_pool()`）统一报错 `AssertionError: no forward context active` 的问题（注：6/10 中 8 卡 SGLang CUDA 图采样 `probe-{0..7}/probe.json` 已全部成功完成）。
2. 步骤。在 `features.py` 抽离 `replay_layers(layers, attn_backend, pos, hidden, fb)`，以 `with forward_context(ForwardContext(attn_backend=self.bench.torch_runner.attn_backend)):` 包裹 `layers[2..45]` 调用；在 `test_cpu.py` 新增 `test_replay_layers_sets_and_clears_forward_context` CPU 单测；本地 lint/单测后仅推送 `loopspec-test`，停 `ol30-a10-relay-r6` 并归档旧 `relay/` 为 `relay-r6-fwdctx-blocked/`，在 `sglang-20261230-ouro-lcsh` `git pull --ff-only`，于 A11 CPU-only 重跑 `ol30-cpu-r7` 与 `ol30-preflight-r7` 签发新 `gate1-<SHA>.json`，最后重启 `ol30-a10-relay-r7` 与 `ol30-a11-relay-r7` 以统一版本重跑完整 `probe` + `collect()` + `pilot`。
3. 范围。仅 `sglang/research/loopspec/experiments/2026-12-30-ouro-2.6b-lcsh-dflash2/{features.py,test_cpu.py,record.md}`；SpecForge 维持 `d2757f855a`；不修改任何 SGLang runtime、VarLoop 检出/进程或受保护模型。
4. 标准。本地 `ruff check`/`ruff format --check`/`git diff --check` 及 `replay_layers` 单测全过；A11 `ol30-cpu-r7` 16 passed / 0 skip、`ol30-preflight-r7` `rc=0` 且产出新 `evidence/gate1-<SHA>.json`；重启后 `ol30-a10-relay-r7` 保持 `CPU wait only` 且不触碰 A10 GPU（VarLoop `paired` 正常继续），`ol30-a11-relay-r7` 通过 `pilot-admit.json` 并启动 8 卡 `probe`，且不再在 `features.py` 报 `no forward context active`。
5. 风险。不得绕过或放宽 Gate 2 数值门槛（`taps <= 0.05` 等）；`use_lcs_v2_linear` 保持默认 `False` 以免触发固定形状图线性路径；归档 `relay-r6-fwdctx-blocked/` 保留全部 6/10 现场证据并确保 7/10 所有 `probe.json`/`comparison.json`/`gate2.json` 归属同一 `source.sglang` SHA。
6. 验证。本地 lint + `replay_layers` 单测 → 精确路径 `git commit` + `git push origin HEAD:refs/heads/loopspec-test` → 停 `ol30-a10-relay-r6`、归档 `relay/` → 独立检出 `git pull --ff-only` → A11 tmux（干净单引号脚本）运行 `ol30-cpu-r7` 与 `ol30-preflight-r7`（复用 `ol30-sf-r5`）→ 启动 `ol30-a{10,11}-relay-r7` 并核验 A11 `pilot-admit.json` + 8 卡 `probe` 进程与 A10 `paired` 零干扰。

### 7/10 CPU 验收与接力恢复结果

- 2027-01-02 01:30–01:33 +08。运行提交 `SGLang loopspec-test 2310af4a9abd200ebe6b7ff19e05e30a85574997`，`SpecForge test` 维持 `d2757f855acfea2d77fb3ddbd550ac882a34eb71`。受保护分支未变动（`sglang:loopspec=82a851f6fe12c6e17354054fd7b160594f203b66`、`SpecForge:main=40d8feffdc7ef77a38278802301981897bb6f250`）。
- 6/10 失败根因归档：`ol30-a11-relay-r6` 于 `01:09:57 +08` 退出 `rc=1`（`a11-failed.json`），8/8 `probe-{0..7}/probe.json`（1.9M–6.7M）均已成功生成，随后 `features.py:175` 调用 `self.net.layers[i]` 未进入 `forward_context`，在 `ouro.py:139` 统一触发 `AssertionError: no forward context active`。原现场完整归档至 `relay-r6-fwdctx-blocked/`。
- 本地检查：`ruff check features.py test_cpu.py`、`ruff format --check`、`git diff --check`、`py_compile` 全过（本地无 `torch`，新增 `test_replay_layers_sets_and_clears_forward_context` 于 A11 复验）。
- 已停 `ol30-a10-relay-r6` 并归档 `relay/` → `relay-r6-fwdctx-blocked/`；独立检出 `sglang-20261230-ouro-lcsh` 已 `git pull --ff-only` 至 `2310af4a9abd200ebe6b7ff19e05e30a85574997` 且双端 NFS 干净。
- A11 `ol30-cpu-r7`：`rc=0`、`16 passed in 20.57s`、无 skip（日志 SHA-256 `669f3ffaa5c9b2f537839401048546f7f06f91627330989cb641507a6192bfb2`）。
- A11 `ol30-preflight-r7`（复用 `ol30-sf-r5` 与 `ol30-cpu-r7`，`CUDA_VISIBLE_DEVICES=''`）：`rc=0`，`passed=True`、8 组 `real_cpu_cases` 全过、`h=1, W=8` `loss == pure_loss == 8.166561126708984`；`evidence/gate1-2310af4a9abd200ebe6b7ff19e05e30a85574997.json` SHA-256 `81a5cb3b5553fc674ab85366974fdabde643c1070f8f19a7bb417c8078c49a64`。
- `01:32 +08` 启动 `ol30-a10-relay-r7` 与 `ol30-a11-relay-r7`（`OL30_PIN=2310af4a9abd200ebe6b7ff19e05e30a85574997`）：A10 保持 `CPU wait only a10` 且零干扰 GPU 0 的 VarLoop `paired`（`r3-ar` 已产 `distribution.json` / `B1-greedy.json` / `B2-greedy.json`）；A11 通过 `pilot-admit.json`（`MemAvailable=1,881,991,596 KiB`、`swap_pages_1s=0`、8/8 A100）并重新拉起 `probe-{0..7}`。本归档提交不拉取至远端以保持 `HEAD == OL30_PIN`。

### 7/10 GPU 实测与根因定位结果

- `ol30-a11-relay-r7` 于 `01:38:41 +08` 跑完 8/8 `probe-{0..7}` 真实 SGLang 捕获与比对（`2,562` 条事件，0 崩溃；greedy 4 分片与 `r6` 96/96 完全一致），Stage 0A sampling 实测 `zero_support_rejected = 90.4%–95.2%`（`zero_support_all = 43.2%–53.3%`），Stage 0B 实测 `d0_minus_real = -0.00044`（指向 `C2`）；随后在 `probe.py:192-199` 暂定 Gate 2 相对 L2 `0.05` 上限触发 `rc=1`（`12/2,562` 条 `h=2/3` 尾部离群：`readout max=0.16119` @ `g=1345988`，`logits max=0.08063`，`taps max=0.07915` @ `g=830516`；而 `fc_max=0.00375`、`kv_max=0.00483`、`unary_max=0.0`、`boundary_gap_max=0.0`、`q_l1_max=0.00090` 全过）。
- 只读 GPU 根因验证（`task-7212` 至 `task-7453`）证明 SGLang、SpecForge、`features.py`、`observer.py`、`probe.py` 均无实现 bug：
  1. `readout=0.16119`：同输入下 `HybridTailGraph` 与 `SpecForge` 仅差 `0.01187–0.01494`；根因是 Ouro `4 UT × 48` 共 192 层在原生 `cuBLAS` BF16 下对行数 `M` 的 GEMM 规约顺序敏感（同一 36-token 因果前缀比较 `L=55` vs `L=36`，`pos=31` depth-3 差异达 `0.47823`），而仅将线性层切换至 SGLang 既有行不变 `lcs_v2.matmul` 后 `L=55 vs 36` 与 `L=65 vs 36` 全部严格为 `0.000000`。
  2. `taps=0.050–0.079`：`g=830516` `L02` 使用服务端同一 KV 缓存时 `q/k/v/attn_in=0.000000`、`attn_out=0.000610`、`l2_out=0.003683`；差异源于 prefill/decode `M` 分桶导致的 `0.68%` 级 BF16 KV 漂移经 44 层放大。
  3. 端到端在全部 8 个离群 group（`830516, 1335262, 732790, 630862, 127618, 1163079, 1345988, 1035764`）上对服务端 prefill+decode 与 `Features` prefill+replay 同时启用既有 `lcs_v2.matmul` 复测：全部 27 条事件降至 `taps <= 0.03524`、`readout <= 0.02239`、`logits <= 0.01263`、`q_l1 <= 9.94e-8`（`g=1345988` `readout: 0.16119 → 0.01708`、`logits: 0.08063 → 0.01041`；`g=830516` `taps: 0.07915 → 0.02337`），且 `v1-greedy` 6 prompt `7.73s`、`v3-samp` 2 prompt `4.67s`、`L=2048` prefill `1.819s`。

## 8/10 修改前六项计划

1. 目的。在不放宽任何 Gate 2 数值门槛（保持 `taps <= 0.05`、`readout <= 0.05`、`logits <= 0.05` 等原样不变）、不修改任何 SGLang runtime 源码的前提下，仅在非计时的 Gate 2 张量等价探针（`details=True, tensors=True` 及 `probe.py` 的 `Capture`）中同步启用既有行不变 `lcs_v2.matmul`，消除 Ouro 192 层 BF16 `cuBLAS` `M`-分桶规约漂移对等价性验证的干扰，而训练与计时评测路径保持 100% 原生 `cuBLAS`。
2. 步骤。在 `serve.py` 抽离 `server_flags(...)` 并仅在 `details and tensors` 同时为真时注入 `SGLANG_LCS_DEBUG_INVARIANT_LINEAR=1`；在 `hooks/observer.py` 仅当 `raw_mode` 且 `SGLANG_LCS_DEBUG_INVARIANT_LINEAR=1` 时将 `lcs_utils._active` 置为返回 `True` 的具名函数 `_always_active`（覆盖服务端 prefill+decode）；在 `features.py` 为 `replay_layers`、`Features`、`_serve`、`Capture` 增加默认 `False` 的 `invariant_linear` 参数（启用时安装 `lcs_utils.install(model)`、`lcs_utils._active = _always_active` 并传 `use_lcs_v2_linear=True`，同时初始化 `self.replay = False`）；在 `probe.py:232` 传入 `invariant_linear=True`；在 `test_cpu.py` 补充 `use_lcs_v2_linear` 上下文切换与 `server_flags` 作用域单测；本地静态检查后提交推送 `loopspec-test`，停旧 `ol30-a10-relay-r7`、归档 `relay/` → `relay-r7-gate2-blocked/`、独立检出 pull 后在 A11 CPU-only 重跑 `ol30-cpu-r8` 与 `ol30-preflight-r8`，最后重启 `ol30-a{10,11}-relay-r8` 恢复 A11 8 卡 `probe` → `gate2.json` → 8-trial Pilot。
3. 范围。仅 `sglang/research/loopspec/experiments/2026-12-30-ouro-2.6b-lcsh-dflash2/{serve.py,hooks/observer.py,features.py,probe.py,test_cpu.py,record.md}`；不改 `python/sglang/`，不改 `SpecForge`（维持 `d2757f855a`），不改受保护分支、受保护模型、VarLoop 检出/进程或 A10 无关 tmux。
4. 标准。不修改 `probe.py:validate()` 任何门槛；本地 `ruff format --check`/`ruff check`/`py_compile`/`git diff --check` 及 `server_flags` 断言全过；A11 `ol30-cpu-r8` `17 passed / 0 skip`、`ol30-preflight-r8` `rc=0` 且 `evidence/gate1-<SHA>.json` 校验通过（`h=1, W=8` `loss == pure_loss == 8.166561126708984`）；重启后 `ol30-a10-relay-r8` 保持 `CPU wait only a10` 且零干扰 A10 VarLoop `paired`，`ol30-a11-relay-r8` 通过 `pilot-admit.json` 并在 8/8 A100 启动 `probe-{0..7}`。
5. 风险。须确保 `SGLANG_LCS_DEBUG_INVARIANT_LINEAR` 绝不泄漏至计时评测（`details=False` 或 `tensors=False`）或 `train.py`/`evaluate.py` 的 `Capture`（默认 `invariant_linear=False`）；须避免 `record.md` 归档提交拉取至远端检出导致 `HEAD != OL30_PIN`；须使用单引号独立脚本写 `.rc`，避免 Round 6 空 `.rc` 隐患。
6. 验证。本地 lint/语法/diff 检查 → 精确 6 文件 `git commit` + `push origin HEAD:refs/heads/loopspec-test` → 核对受保护分支零漂移 → 停 `ol30-a10-relay-r7`、归档 `relay-r7-gate2-blocked/`、独立检出 `git pull --ff-only` → A11 tmux 执行 `ol30-cpu-r8` 与 `ol30-preflight-r8`（复用 `ol30-sf-r5`）→ 启动 `ol30-a{10,11}-relay-r8` 并实测核验 A10 零干扰及 A11 `pilot-admit.json` 与 8/8 `probe` 启动。

### 8/10 CPU 验收与接力恢复结果

- 2027-01-02 02:38–02:41 +08。运行提交 `SGLang loopspec-test b78e90d908eeb6b03f8aa0ef2cd1a73834f16dda`，`SpecForge test` 维持 `d2757f855acfea2d77fb3ddbd550ac882a34eb71`。受保护远端分支未变动（`sglang:loopspec=82a851f6fe12c6e17354054fd7b160594f203b66`、`SpecForge:main=40d8feffdc7ef77a38278802301981897bb6f250`）。
- 本地检查：`ruff format --check`、`ruff check`、`py_compile`、`git diff --check` 及 `serve.server_flags` 作用域断言全过。
- 已停 `ol30-a10-relay-r7`（A10 `vl-a10-s2-chain-r18` 与 GPU 0 `100% / 62,448 MiB` 及 5 个无关会话均未受影响）；已将 A11 旧 `relay/` 完整归档至 `relay-r7-gate2-blocked/`；独立检出 `/homes/ruoxi07/repo/sglang-20261230-ouro-lcsh` 已 `git pull --ff-only` 至 `b78e90d908eeb6b03f8aa0ef2cd1a73834f16dda` 且干净（`dirty=0`）。
- A11 `ol30-cpu-r8`（独立单引号脚本写 `.rc`）：`rc=0`、`17 passed in 19.88s`、无 skip（日志 SHA-256 `014a1c72c4aa8a0bbe75d4546f20e6eeb8336fe5af69f9cc2481ff9aebb4df1c`）。
- A11 `ol30-preflight-r8`（复用 `ol30-sf-r5` 与 `ol30-cpu-r8`，`CUDA_VISIBLE_DEVICES=''`）：`rc=0`、`passed=True`、8 组 `real_cpu_cases` 全过、`h=1, W=8` `loss == pure_loss == 8.166561126708984`；`evidence/gate1-b78e90d908eeb6b03f8aa0ef2cd1a73834f16dda.json` SHA-256 `7301476d0969506cb22aafd347ec041a3293c19315c88dd333ba6348ba8bb1fb`。
- `02:40 +08` 启动 `ol30-a10-relay-r8` 与 `ol30-a11-relay-r8`（`OL30_PIN=b78e90d908eeb6b03f8aa0ef2cd1a73834f16dda`）。核验确认：A10 保持 `CPU wait only a10`、`waiting-a10.json` 已落盘且零触碰 VarLoop GPU 0；A11 写出 `relay/pilot-admit.json`（`MemAvailable=1,881,883,044 KiB`、`swap_pages_1s=0`、8/8 A100 UUID）并已拉起 8/8 `probe.py {0..7}` 进程（`probe-{0..7}` 目录已建立，等待 8 卡服务启动与 `gate2.json` 产出）。本纯文档归档提交不拉取至 `/homes/ruoxi07/repo/sglang-20261230-ouro-lcsh` 以保持 `HEAD == OL30_PIN`。

### 8/10 GPU 结果补记（2027-01-02 +08）

- A11 的 8 份 comparison.json 共 2,562 事件。原门禁拦截，留有 a11-failed.json，未进入 Pilot。按 h>1 的 1,794 个事件逐事件取五个 tap 的最大误差，在 A11 只读复算 taps p99=0.0366593、max=0.1143226、7 个超 0.05。readout p99=0.0241253、max=0.0380893，logits p99=0.0136491、max=0.0186278，两者均 0 超限。fc/kv/unary/boundary_gap/q_l1 最大值分别为 0.0038274、0.0048851、0、0、0.0009633。
- 同一口径复算 7/10 原生 cuBLAS 的 taps/readout/logits p99 为 0.0465696/0.0276626/0.0151264，max 为 0.0791497/0.1611938/0.0806288，超 0.05 数为 10/2/1。交接诊断中 g=143758 的同输入 SDPA 与 FP32 einsum 经 44 层即有 0.05238 差异，为 BF16 累积误差提供独立证据。保留行不变线性的完整实验目录供复核，不以历史数据代替下一轮准入。

### 9/10 六项计划（2027-01-02 12:27 +08 用户决定方案 1B + C3）

1. 目的。恢复生产原生 cuBLAS，保持服务与捕获一致，正式策略仅用按真实 phase KV 重放 L02..L45 的 C3。d0 只保留探针对照。
2. 步骤。去掉行不变调试注入和覆盖，保留 replay 上下文和初始状态。按有效事件统计三项长链误差。运行 C0/C1/C3 各两个 LR，按同 LR C0 做配对筛选，另存 C1 消融及 C3 对 C1 配对统计，正式入口复核结果。
3. 范围。仅本目录 serve.py、hooks/observer.py、features.py、probe.py、train.py、relay.py、test_cpu.py、record.md。SpecForge 固定 d2757f855a，不改 SGLang 运行时、模型、VarLoop 检出与其他任务。
4. 标准。taps（h>1 每事件取最大）、readout、logits 分别 p99≤0.05 且 max≤0.20，记录 n、p99、max 和超 0.05 数。fc≤0.02、kv≤0.03、unary≤0.02、boundary_gap≤0.125、q_l1≤0.05 保留单点限制。C3 必须 vs_C0 CI95 下界>0 且 h1≥同 LR C0−0.02，合格者按平均净尾贡献择优，无合格者写失败证据后停止。
5. 风险。避免空浅层补零稀释 p99、非有限数、旧 proxy 或 C1 误晋升、归档串用和文档提交改变运行 SHA。A10 仅替换指定 CPU 等待器，VarLoop paired 完成且双机空闲复验前不启正式训练。
6. 验证。本地 ruff format --check、ruff check、py_compile、git diff --check 和门禁用例，精确提交推送 loopspec-test 并只读核对保护分支。归档 relay-r8-inv-equiv，仅独立检出快进至运行 SHA。A11 ol30-cpu-r9 零 skip、ol30-preflight-r9 复用 ol30-sf-r5 并检查 h1/W8 与 pure_loss 相等。双机独立 tmux，核实 A10 CPU wait、A11 pilot-admit 与八卡真实进程。Gate 2、六组 Pilot、selection.json 按实测单独记账。

### 9/10 验证与启动记录（2027-01-02 +08）

- 运行提交 `sglang:loopspec-test fb81a6f4815f26258d7b67e18f46b38cbd2b161c`，`SpecForge:test d2757f855acfea2d77fb3ddbd550ac882a34eb71` 未改。仅提交本实验 7 个 Python 文件和本记录。原生 cuBLAS 探针保留 d0_minus_real 诊断，C2 不参与训练和选择。两档 C3 均不满足条件时写入失败 selection.json 并中止。
- 本地 `ruff format --check`、`ruff check`、`python3 -m py_compile`、`git diff --check`、`git diff --cached --check`、`git push origin HEAD:refs/heads/loopspec-test` 均 rc=0。只读 ls-remote 核验 sglang:loopspec 仍为 `82a851f6fe12c6e17354054fd7b160594f203b66`，SpecForge:main 仍为 `40d8feffdc7ef77a38278802301981897bb6f250`。
- 核对旧等待器的会话、PID、cwd 和命令后仅停止 `ol30-a10-relay-r8`，两个旧 PID 均已退出。A11 确认旧 probe 8 个退出码均 0、旧 collect 因 taps 原硬限失败。将整个 relay 原子改名至 `relay-r8-inv-equiv/`，未覆盖历史证据。仅 `/homes/ruoxi07/repo/sglang-20261230-ouro-lcsh` 执行 `git pull --ff-only origin loopspec-test`，rc=0，HEAD 与 OL30_PIN 一致且 dirty=0。
- A11 12:37，`ol30-cpu-r9` 执行 `python -B -m pytest -p no:cacheprovider -q --tb=short "$D/test_cpu.py"`，rc=0，28 passed in 19.32s，0 skip。日志 SHA-256 `2ec817ac4eb2ceefe780a5acf29ab0e3efe5ac30b1061947c7b4169b584765f5`。覆盖三项阈值边界、五项单点约束、六组配对、C1 分数更高、h1 恰达下界、零增益、无获胜者及伪造选择。
- A11 12:38，`ol30-preflight-r9` 执行 `python -B -u "$D/preflight.py" ol30-sf-r5 ol30-cpu-r9`，rc=0。核验历史 SpecForge 64 passed 日志和本轮 CPU 日志哈希。Gate 1 的 192 个组、8 个 BF16 CPU 实例全部通过，gpu_tests=0，h=1 W=8 的 loss 与 pure_loss 均为 8.166561126708984。证据 `evidence/gate1-fb81a6f4815f26258d7b67e18f46b38cbd2b161c.json` SHA-256 `dbe84f4b60dc54478ac98f280687362d7d9bcc197ac69fab21d8b4a39069eee8`。
- A10 12:38:57、A11 12:38:58 分别由独立 tmux `ol30-a10-relay-r9`、`ol30-a11-relay-r9` 执行 `python -B -u "$D/relay.py"`，两次 tmux 启动均 rc=0。A10 仅 CPU wait，VarLoop `vl-a10-s2-chain-r18` 在切换前后均存活，未在 A10 查询或启动 GPU 作业。A11 准入前 8 张 A100-SXM4-80GB 均为 0–4 MiB、0% 利用率、0 个计算进程、不可纠正 ECC 均为 0。/homes 剩余 4.5T，/dev/shm 剩余 850G。pilot-admit.json 记录 8 个独立 UUID、MemAvailable 1,881,725,336 KiB、swap_pages_1s=0。
- A11 12:40:39 实测八卡显存 72,052–72,320 MiB，瞬时利用率 68%–91%。12:40:52 再按 GPU UUID 和进程父链确认 8/8 属于本轮 probe 0..7，8/8 command.json 核对运行 SHA、张量采集、设备号及未注入行不变开关，8/8 服务已返回 POST /generate HTTP 200 并出现 CUDA Graph decode。此为启动验收，尚无 Gate 2 或 Pilot 通过结论。
- 下一步由现有接力先汇集 8 份 comparison.json，验证 Gate 2 后依次完成 C0/C1/C3 × 1e-4/3e-4 六组 256 步 Pilot。selection.json 达标、VarLoop paired 成功结束且双机资源重新准入后才允许 3A 和 3B。仅推送本启动记录，不拉取文档提交至运行检出。
