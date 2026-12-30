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
