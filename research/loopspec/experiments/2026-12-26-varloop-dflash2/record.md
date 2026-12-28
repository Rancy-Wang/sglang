# 2026-12-26-varloop-dflash2 · Mini / VarLoop 与单草稿多深度

## 身份与预算

独立任务，2026-12-26 +08。已用 **10/10**。代码预算耗尽。只在 Rancy-Wang/sglang 的 loopspec-test（起点 6e8463f52f203a3d0e881a73fe9cf1c3b45cd7ee，已核验 v0.5.22 baa9befa381511cd4d56f83980951e5a45fffc6d 为祖先）和 Rancy-Wang/SpecForge 的 test（起点 cc387c98feab6bc7a8b06d48213d519be604d528）开发。上游只读参考 5c7b970d928116796985ff1ef37cc28f38b93e22，Mini 支持 4817721258。LoopSpec 参考 41aa710ed7c9ce908cffa03597be5d1df19d7b56。无正式分支授权。

## 修改前六项计划

1. 在现有运行时提供通用服务能力，让同一个 block_size=8 的草稿在 R=3/4/5 读取同义的四路状态，训练与验证对齐原始目标。Mini DFlash2 仅作评测对照，第一阶段随机初始化。
2. 先比对配置、捕获编号、词表和 selector 变换，再移植循环、注意力、卷积、AttnRes、MoE、加载与解析器，适配 SpecForge 的表绑定、损失、导出与 preset。最后接去泄漏数据、生成、捕获、训练、发布及配对验收。
3. 范围为 sglang/python/sglang 内的 Inkling2 模型及配置、参数、HF 注册、解析、缓存、DFlash 接口与相应测试，SpecForge 的 checkpoint、config、draft、objective 及测试，本目录的实验入口与记录。不改其他任务、原始模型或用户已有改动，不升级运行时基线。
4. R=3/4/5 分别取 [5,23,41,48]、[5,29,53,60]、[5,35,65,72]，末项是 final norm 之后。有效 200058，存储 201024。CE 使用一次 cap=30，Markov 在纠正后 softcap。先完成 CPU 契约，GPU 释放后验收目标全深度 AR、缓存与回滚、同卡 greedy 100% 和 sampling，独立报告速度与容量。Stage 1 全量去泄漏 Open-PerfectBlend 一轮 R3，Stage 2 100000×3，R 60/20/20，4689 步，W&B 在线，双导出和种子必须校验重载。
5. 重点风险是 SM80 无法使用上游 FA4 和 NVFP4 重排，重复核心的 KV 所有权、SConv 快照、投机拒绝、TP 末片和隐藏的 padding，以及混合深度 capture 的显存。优先原生 Triton 接口、BF16 和隔离的量化加载。不得用近似算法掩饰不一致，若需公共内核或 API 的重大取舍先报告。
6. 各里程碑本地执行 python -B -m pytest、ruff check、git diff --check 和以真实模型配置为依据的 CPU 差分。只同步两个测试分支。Huginn 释放前不启动任何 GPU 进程，不访问活跃检出和 tmux。后续 A10、A11 经 X5，仅使用 /homes/ruoxi07/repo/sglang-20261226-varloop-d2 与 /homes/ruoxi07/repo/SpecForge-varloop-test。GPU 门禁依次复核显存、精确恢复、种子、W&B、摘要和重载。配对记录硬件 UUID、输入、停止、首分歧、吞吐与置信区间。

## 1/10 · 修改前调研

- git fetch --no-tags --filter=blob:none upstream refs/heads/main:refs/remotes/upstream/main 退出 0。部分克隆单独按对象补取报 bad revision，改用相同 upstream/main 的 git archive 成功，只读提取到本地临时目录。未 merge 或 rebase。
- X5 → A10 持久终端 49829 → 12024。只在 /homes/ruoxi07/models 下读取配置与官方补丁，不执行补丁。Mini、VarLoop、Mini DFlash2 配置 SHA-256 分别为 a7a349601f0984c4abf999c480ef775d8567d21f5f84b4e8a3e035b44f288dc2、32a0abdfa3deb7bf6da7f411570cb7828dca4db569205d6ec04e52ce97fd9c9f、d094e435eb939e01fca6297f637c5af35e3da4b552f8e1ab0a181cd278a1cefa。sglang_inkling_dflash2.py 为 14223ae2f3aa1d661da67cf0143ec33070d952a6e28a119e6cec64fcc0bebe50。
- 上游模型在进入对应 visit 前读取 partial，最后追加 final norm。KV 共享是 VarLoop 显式变量，卷积仍分 visit。原始补丁仅处理 TP1，须扩展到 TP 分片。第一候选先打通配置、解析和 DFlash 双端契约。

### 1/10 · SpecForge 验证未过
旧 /tmp CPU 环境缺 pytest，使用 uv venv /tmp/varloop-d2-01a28e82-venv，安装 torch 2.14.1、transformers 5.19.0 等 CPU 依赖，退出 0。python -B -m pytest -q tests/test_varloop_dflash2.py tests/test_dory_target_binding.py tests/test_raven_target_binding.py tests/test_modeling/test_canonical_dflash2.py 退出 2，registry 拒绝带默认值的结构字段，收集失败。ruff check 首检退出 1，新增测试 C408 与既有风格问题。git diff --check 退出 0。未发布失败候选。

## 2/10 · 修改前
保持原 schema 禁止结构默认值的规则和旧草稿格式，将有效词表与纠正顺序作为新 softcap 变换的显式结构。使用原有 CPU 用例检验预折叠、两种分片、梯度、导出和旧架构回归，保留旧仓库无关行。

### 2/10 · SpecForge CPU 里程碑
- test 80b4ffba152e52a64443240e8a666548e28dffb5，git push origin HEAD:refs/heads/test 退出 0。未同步到旧远端目录。新变换在 target_logit_transform 中显式保留 selector_softcap_mode、softcap、valid_vocab_size，导出迁入 dflash_config。全行预折叠后才切列，teacher 和 CE 使用截断词表的一次 cap，selector 在原始 top-k 加纠正之后做一次 cap。
- 同上四个 pytest 文件退出 0，30 passed, 2 subtests passed in 54.67s，包括两进程 Gloo 的 Shard(0)、Shard(1)、Replicate，微型 CPU 随机初始化、真实反向和 canonical 重载、SGLang 转换配置检查。meta state_dict 494983424，与原始 Mini 草稿 safetensors 文件头计数相符。原始目标文件头输入输出均 BF16 [201024,2304]，归一化向量 BF16 [2304]。未读取远端张量内容。
- ruff check --select E9,F,I（全部修改 Python）、ruff check（新增 Python）、git diff --check 均退出 0。存量文件的既有非阻断风格告警未大范围更改。未运行 GPU 或真实权重训练，官方 checkpoint 仅作结构对照。下一步移植运行时。

- 2/10 最终提交复跑同一组 30 passed + 2 subtests（30.32s，rc=0），记录 98740c94ef92cef36d66204925217c9eebc60655 已推送 loopspec-test，rc=0。

## 3/10 · 修改前
在 5c7b970 的配置和解析器基础上接入本分支 ServerArgs、ModelConfig、SWA/KV 与 DFLASH。只在目标处理 loop 参数，R3 原始锚点按有效深度解析，普通目标保留原校验。对比真实几何配置、分片截断词表和纠正顺序。检验固定 Mini、变深度和 share_cache 的异同，后续独立检查具体计算后端。

### 3/10 · 验证
python -B -m pytest -q --tb=short 退出 0，9 passed in 4.58s。使用 Transformers 真实配置类，隔离 CUDA 依赖，抽取实际 SGLang 张量函数执行，覆盖 R3/R4/R5、SWA 与 per-visit SConv、末分片少于 k、纠正后 cap。git diff --check 退出 0。ruff check --select E9,F,I 退出 1，arg_groups/fields/model.py 的 A[bool, "help"] 被识别为无效前向引用，包括新 share_cache 帮助文字和存量 31 项。不发布该状态。

## 4/10 · 修改前
将新增参数帮助改为显式 Arg，保留现有 CLI 和其他模型行为。按存量基准比对 lint，复跑 CPU；随后实现原生计算及加载路径。

### 4/10 · SGLang 配置、解析器、DFlash 接口
- 本目录 python -B -m pytest -q --tb=short 退出 0，9 passed in 4.67s。ruff check --select E9,F,I --per-file-ignores 'python/sglang/srt/arg_groups/fields/model.py:F722' 及 git diff --check 退出 0，单独比对该文件 F722 基线与当前均 31。未运行 GPU。
- 以原生 Inkling 配置缓存形状和 tool detector 为基类，移入上游 5c7b970 的文本和复合配置、工具选择策略、循环开关及 visit 布局。默认独立 KV，显式共享时仍按 visit 存卷积。先限制 4-tap 草稿深度，AR 保留 VarLoop 可变深度。官方 48 是最后归一化状态。启用分片词表裁剪和纠正后 cap。此提交只含运行时接口，尚需计算后端。

- 4/10 fc10f10344a90e563248c7de6c15b215e3b0ab3b 推送 loopspec-test，rc=0。

## 5/10 · 修改前
在 srt/models/inkling2.py 和 inkling_common、kernels/ops 的模型专有实现中移植文本主干。用原生 RadixAttention + Triton score_mod、native SConv/cache metadata、verify 窗口回写、AuxHiddenStatePacker、TP 分片和 logits processor。以官方分组信息核对前 20 层 NVFP4 E2M1 和后 4 层 MXFP8 E4M3 专家，显式区分 BF16 还原与 W4A16 常驻。两者沿用 BF16 激活，不能据此宣称等于原生低位激活内核。验证包含 CPU 数值、分片、访问顺序与状态隔离、loader 形状、语法和回归。禁止任何 GPU 调用。

### 5/10 · 文本主干 CPU 里程碑
- VARLOOP_HEADER_JSON=/tmp/varloop-runtime-geometries.json python -B -m pytest -q --tb=short，13 passed in 4.70s，rc=0。通过专属 X5 通道读取的临时快照仅含配置、tensor 名、shape、dtype。meta 对照 822 个语言张量与 TP1/2/4/8 参数映射、模拟层调用检查 prelude 重置和末态、MXFP8 的 144 列 TP8 分片与 E2M1 手工码表、sink 等价式。未读远端权重数值。测试桩替代 CUDA operator，不代表实际后端验证。
- 新增文件 ruff check --select E9,F,I、存量 kv_cache_configurator.py 的 E9,F 和 git diff --check 退出 0。全规则另报列表常量、测试中 dict、闭包及 AST exec 风格告警，存量缓存文件 I001 两项。下轮处理新文件风格。显存、动态 SConv、拒绝回滚、图重放、模型输出 parity 与真实服务均待检。
- 默认 BF16 解包，json_model_override_args 的 inkling2_expert_storage=w4a16 保持 NVFP4 权重打包，MXFP8 均加载成 BF16。Triton score_mod 将动态 sink 平移到静态零 sink。共享 KV 使用 24 层 attention 和每 visit 卷积池。仅接文本／外部 input_embeds；未接 vision tower、PP、DP attention 或原生 W4A4。

- 5/10 c5b8a6ddabcdab65d0578075dc837a877ec79c1a 已推送 loopspec-test，rc=0。

## 6/10 · 修改前
本轮建立本目录独立 CPU 数据、轨迹、训练调度与测试。复用已版本化的泄漏索引、缓存格式和 W&B 日志协议，原生模板 effort=0.9，Stage 1 为 R3 随机初始化，Stage 2 各域内按 60/20/20 生成，验证 1024 条按整数余数分配。风险含 end_message 过早截停、embedding 归一化、额外 BOS、用户组泄漏、错深度和最后一步尾批。用实际模板及构造数据验证掩码、分组、计数、参数和断点边界，运行 ruff、pytest、cpu-contract、git diff --check。后续单列服务、捕获和部署门禁。禁止 GPU。

### 6/10 · 验证
- VARLOOP_HEADER_JSON 与 VARLOOP_TEMPLATE 指向本地的真实元数据和模板快照，python -B -m pytest -q --tb=short 返回 17 passed in 5.07s，rc=0。模板渲染用真实 Jinja 和模拟分词。bash -n env.sh、data.py/rollout.py --help、train_anneal.py --cpu-contract 退出 0。未读取实际训练集，未运行 GPU。
- ruff check --select E9,F,I,B 与全规则退出 1，发现未用局部变量、zip 未指明 strict、预取闭包延迟绑定、环境变量默认值类型和测试列表求和。git diff --check 退出 2，record.md 末尾多余空行。未发布。

## 7/10 · 修改前
收敛以上 lint 和 diff，保留协议与全量测试，确认轮次和参数。用原生模板的 token 标记划分 assistant，轨迹采用 T=0.7、top_p=0.9、最多 2048 新 token。严格拒绝截断、重复尾部、只含 thinking 的结果与泄漏。未明确的参数取本实验设置，后续 GPU 层需要实测。

### 7/10 · 数据及训练 CPU 里程碑
- 本目录与新增模型 ruff check、脚本 ruff check --select E9,F,I,B、git diff --check、bash -n env.sh、python -B train_anneal.py --cpu-contract 均退出 0。带两份元数据快照的 pytest -q --tb=short 返回 17 passed in 5.24s，rc=0。包含两个 GBS=64 方案无重漏、1563×3、残批、语义锚点、分层计数、组交集、轨迹过滤、缓存摘要和消息级 assistant mask。
- 运行代码只引用同一新检出内既有 CPU cache、prepare_data 和 wandb_tracking 助手。Stage 1 实际计数以完整构建结果为准。Stage 2 在每个域内按 3:1:1 分片，验证为 614/205/205，训练来自 Stage 1 训练用户的重生成，验证排除 Stage 1 两个 split，双方用户组及七集交叉过滤。训练随机初始化只绑定目标 embed 和 head，Stage 2 仅加载 Stage 1 草稿权重。
- 本提交为数据及训练控制部分，capture、server、门禁与验收将在下一轮接入。未运行远端训练流程。

- 7/10 10fe6af4263426f2b5380a72210154bf457bcf23 已推送 loopspec-test，rc=0。

## 8/10 · 修改前
连接真正的服务、双机捕获、启动/恢复、证据与配对脚本。捕获独立进程使用 SGLang one_batch，单样本无前缀，阶段二分配 R5 容量逐样本运行真实深度。分离用 A10 4×TP2 对 A11 8 rank，同驻用每卡 TP1 W4A16 和 16 rank。用端口与显存准入、内容校验、捕获有无钩子对照、跨节点实传、2→8 及 warm、导出重载、W&B 历史和同卡配对拒绝错误。风险为 A100 内核、服务接口和峰值均不可在本地验证。本轮检验仅离线 CPU，提供可复查的命令，远端不得自动启动。

### 8/10 · 验证
- 带模板和 header 快照的 python -B -m pytest -q --tb=short 退出 0，23 passed in 5.51s。CPU 回环连接校验正确与损坏的 BF16 数据，检查启动参数、种子选择、导出游标、同卡与统计合约。bash -n、各 CLI --help、train_anneal.py --cpu-contract、git diff --check 退出 0。修改模型局部 score_mod 的 sink 地址，使掩码和地址在标量、GQA 和 prefill 下同形；尚未编译 GPU kernel。
- 另以独立临时 D2_ROOT 在各既有实验目录运行 python -B -m pytest --noconftest -p no:cacheprovider -q --tb=short test*.py，Ouro 3、Dory 6、Raven/Huginn 25，均 rc=0。只覆盖原有 CPU 契约。
- ruff check 退出 1，safe_open.keys 被规则误识别为 dict、断点比较使用 rank 闭包和冗余 noqa。--select E9,F,I,B 退出 1，B023。未发布。

## 9/10 · 修改前
处理闭包、safe_open 遍历和 import 分组，复核两仓导出接口、跨机门禁、身份绑定和实际命令。核验现有用例、样例传输和训练计划。整理运行手册，列明 CPU 检查与真实 GPU 未验项。保留最终预算给不可预见的问题，未释放时不部署 GPU 作业。

### 9/10 · 本地 CPU 与集群脚本里程碑
- 在实验目录使用 VARLOOP_SF_ROOT、VARLOOP_HEADER_JSON、VARLOOP_TEMPLATE，python -B -m pytest -q --tb=short 退出 0，24 passed in 16.11s。新增的端到端 CPU 用例从微型真实权重生成 draft，开启 loss checkpoint 反向，save_draft 后调用 python -m specforge.cli export --converter sglang --target-model，读回产物并在 CPU 单独执行本分支 dflash_utils.py 的原始解析代码。核验末态、grouped conv 配方、softcap 顺序、SWA 与 selector。未启动 SGLang 服务。
- SpecForge:test 固定 80b4ffba152e52a64443240e8a666548e28dffb5，四文件 CPU 回归复跑 30 passed, 2 subtests passed in 31.41s，rc=0。全部 SpecForge 修改的 Python 文件 ruff check --select E9,F,I、git diff --check cc387c98 HEAD 退出 0。原有四模型的实验回归结果见 8/10。
- 本目录 ruff check .、ruff format --check .、ruff check --select E9,F,I,B、bash -n env.sh、data/rollout/capture/probe/pipeline/evaluate 的 --help、train_anneal.py --cpu-contract 均 rc=0。SGLang 的 19 个运行时文件按原分支 E9,F 与 fields/model.py 的存量 F722 例外检查 rc=0，git diff --check 和基线祖先检查 rc=0。另从仓库根对整个实验目录跑 ruff check 返回 1，rollout、train_anneal 及两个 CPU 测试各一处 I001，本地模块分组判断随工作目录改变。从仓库根对新增运行时文件全规则检查返回 1，configs/inkling2.py 的 C408 两项、RUF012 一项。不能声称仓库全规则零告警。
- 通过本对话保活通道在 A10 仅用 Git 新建 /homes/ruoxi07/repo/SpecForge-varloop-test，git clone --single-branch --no-tags --filter=blob:none -b test，rc=0，HEAD 和 clean 状态已复核。磁盘 /homes 当时仅剩 984G。未接触任何活跃检出或会话。SGLang 同步将采用独立目录。
- 详见 RUNBOOK.md。当前所有 GPU 数值、专家与 SConv Triton 编译、W4A16 驻留、正确性基准、TP/图重放/缓存、互连、显存、真实数据与训练、W&B、导出重载、配对结果均未完成。脚本不自动拉起服务。保留 1 轮用于硬件实测问题。

### 9/10 · 同步与原始输入复核

- 代码提交 445fd3b71d21bea1aedb3ad22064a509038690f9，push 到 loopspec-test 和 ls-remote 回读均 rc=0。新检出 /homes/ruoxi07/repo/sglang-20261226-varloop-d2 使用 git clone --single-branch --no-tags --filter=blob:none -b loopspec-test，rc=0。两仓分支、origin、SHA、工作区 clean 与 SGLang v0.5.22 基线祖先均已核对。SpecForge 保持 80b4ffba152e52a64443240e8a666548e28dffb5。未更新旧检出。
- A10 仅作 NFS Git 和 CPU 分词检查。cd 新检出并 source env.sh，CUDA_VISIBLE_DEVICES 为空，NVIDIA_VISIBLE_DEVICES=void，使用 python -ISB，显式禁用 torch、triton、sglang、specforge 等导入。第一次隔离解释器没有基础 venv 的 transformers，rc=1。按 pyvenv.cfg 的系统包路径显式加入环境已有的 Python 3.12 site-packages，未改依赖或代码。原生 tokenizer 与模板实际渲染样例为 prompt 22、总长 37、监督 15，BOS、思考后继续、末尾 [200010,200006] 与掩码一致，rc=0。chat_template.jinja SHA-256 d2f2458e84188f015f387cffa8777df4970aeacb242732f04b4d809bf9d2b8a8。
- 同一 CPU 隔离设置下只读前 64 行原始 Open-PerfectBlend，64 条均成功编码，mask 冲突 0，rc=0。确认源、demo、6 份 Parquet、七个评测集与 preset 路径存在。未做全量数据构建或去泄漏验收。两份独立检出检查后仍为 clean。
- 本地用真实原始 config 元数据调用 target_configuration → parse_draft → dflash2 转换器，rc=0。解包 inkling2_loop_text，得到三套计划锚点和 H=2304、5 层、非因果、SWA=2048、after_correction。初次查看临时 header 时按 dict 读取了 list，纠正只读检查命令后复核完毕。未启动任何 GPU 进程、W&B 任务、服务或全量数据任务。此为记录归档，不消耗新候选轮次。

### 9/10 · A11 放行后的固定版本诊断（2026-12-27，UTC+8）

- 本轮沿用 445fd3b71d21bea1aedb3ad22064a509038690f9 和 80b4ffba152e52a64443240e8a666548e28dffb5。新指令只放行 A11。经 X5 保活通道核实 a11 的 8 张 A100-SXM4-80GB 为 0–4 MiB、0%、无计算客户端。主机可用内存约 1.7 TiB，swap 已用约 8 GiB，/homes 初检可用 892 GiB，/dev/shm 可用 850 GiB。每次 GPU 准入使用独立 tmux、物理卡锁、端口与进程检查，仅 GPU tmux 内设置 VARLOOP_GPU_RELEASED=1。未访问 A10 或旧任务。
- R=/homes/ruoxi07/experiments/loopspec/2026-12-26-varloop-dflash2，日志统一在 $R/logs/vl-d2-a11-<任务>.{log,rc}，主机日志时间为 UTC。pre9 中 train_anneal.py --cpu-contract、两仓路径、净检出及 W&B 在线账户验证通过，rc=0。未创建训练 run。torch 2.14.1+cu130、triton 3.8.0、transformers 5.19.0、wandb 0.31.3。
- data-r9 执行 python -u "$D/data.py" --workers 24，04:37:55 至 04:43:05，rc=0。checkdata-r9 独立调用 rollout.verify_data(1) 返回 0。源 SHA-256 0aa633c56ccbe3262c33d4c864443bdf83eb405ecaf5b1bdd4eab573b9436771，1420909 行。demo 或共享用户 449570、评测匹配 13737、监督不足 11562、缺用户或助手 62124、空轮次 58。七集条数依次为 GSM8K 1319、MATH-500 500、AIME25 30、HumanEval 164、MBPP 500、BBH 6511、MT-Bench 160。effort=0.9，R3，用户连通组重排交换 246 条。最终 train 882980 条、541026510 token、最长 8192，val 878 条、657260 token、最长 6218。shared_users=0，两侧 mask_conflicts=0，GBS 64 共 13797 步。datasets/varloop-stage1-8192/manifest.json 的 SHA-256 为 f7f2e26b427590efb64bda277ed449bfa8dfead77411d323434e99d1d5969b0c。
- 原入口 probe.py "$R/evidence/residency" --gpu 0、evaluate.py native 在 bf16/w4a16 × TP1/TP2 四路均 rc=1，首个服务前即触发 validate_declarations。dflash-r9 额外调用的模块优先级错误，rc=1。将本任务目录置于 sys.path 首位后 zero-r9 的 evaluate.reload_model 也在解析参数时 rc=1。解析器默认值没有对应的 resolvable 声明。
- 以下补充调用均使用原检出提供的 CLI 或 Python API，未写远端源码。显式 --reasoning-parser inkling --tool-call-parser inkling2 后，sglang.benchmark.one_batch 在 BF16 R5、W4A16 R3、TP2 BF16 R3 的 8192-token prefill 与 decode 都 rc=0。diag-gmini 与 diag-gdraft 各 rc=1，定位到 TritonBackend._apply_cuda_graph_metadata 不接受 EXTEND 全图 prefill。启用 eager prefill、保留 decode/verify 图后 Mini、R3、R4 share TP2 和 DFLASH 实际 HTTP 成功。R3 零样本六次 verify 计数为 6/26/21/22/13/29，重复 1025-token 输入命中 1024，工具返回 weather(Paris)。部分服务退出时出现 NFS 临时目录非空的清理提示，区分服务退出码与请求结果。此处结果不替代正式门禁。
- GPU-7ec706d4-ff8b-5a41-ae89-0ea2488746de 在原版本以显式解析器运行 capture.run，diag-aux-bf16 与 diag-aux-w4a16 均 rc=0。R3/R4/R5 的 8192×9216 捕获通过形状、有限性和末态校验，两种格式 top-1 均为 8178/8191/8191，完整 logits 和特征摘要各异。BF16 峰值 allocated/reserved 为 58752207872/60230205440 字节，W4 为 33272114176/34726739968。diag-eye 的两专家单位矩阵还原值完全相同，diag-expert 普通矩阵乘中 16/32 行块的输出相对 L2 为 5.73e-6/7.29e-5，均 rc=0。Triton IR 中 packed/unpacked 的 dot 操作 kWidth 分别为 4/2。不能将两种存储声明为逐位等价。
- 原默认数值路径在相同 TP 比较 eager 对 chunked+graph 时，BF16 R3 TP2 在长度 1025 的索引 13 首歧，R4 TP1 在 1025、2049 的索引 11、1 首歧，R5 TP1 在 1025 的索引 11 首歧。R3 TP1 的 AR 三组均一致，但对 DFLASH 在 1025 的索引 12 首歧。tops-g3 和 tops-dd 显示连续 AR 下 141、158 的 logprob 同为 -3.667359，DFLASH 选 158，两种服务在固定同一前缀强制重新 prefill 后前五名相同。未据此豁免严格 greedy 校验。
- 增加原生 CLI 参数 --enable-deterministic-inference 的隔离诊断结果如下。diag-daux-bf16 调用原 capture.run，rc=0，R3/R4/R5 各 8192 token，top-1 为 11606/8191/8191，peak reserved 60209233920 字节。该设置改变数值路径，后续捕获、AR 和草稿必须使用同一设置。对 31/1025/2049 的 32-token greedy，比较完整 ID 和 finish，dete/detg（R3 TP1）、dtae/dtag（R3 TP2）、dte4/dtg4、dte5/dtg5 以及 detg/dddet（R3 单卡 AR 对零样本 DFLASH）均 3/3 一致。原始输出见 $R/evidence/diag-*/cases.json。独立诊断不能替代相同 UUID 上的新版本验收。

## 10/10 · 修改前计划（最后一个候选）

1. 目的为使两个目标可在 v0.5.22 原生解析并在 A100 的 Triton 路径完成正式诊断。在 VarLoop 实验内统一捕获、AR 与推测服务的计算设置。
2. 按上游补齐两个解析器字段的 Arg 声明，复用手动 CLI 注册。只对 Inkling2 默认使用 eager prefill，保留分块、RadixCache、decode/verify CUDA Graph 及用户显式配置。为共享启动参数增加原生确定性推理。
3. 范围为 python/sglang/srt/arg_groups 下的 fields/serving.py 与 cuda_graph_hook.py、本目录 service.py、test_serving_cpu.py、test_execution_cpu.py 和 record.md。无 SpecForge、内核、权重或其他任务改动。
4. 验收要求为无额外解析器参数即可启动，单卡和 TP2 同 TP 的 eager 对 graph+chunk ID 和停止位置一致，保留独立的共享 KV 实验。实际命中缓存、工具可用，DFLASH 六例有真实验证，正式训练仍要求全部烟测与重载。
5. 风险包括确定性模式编译和吞吐成本、W4 乘加舍入、同机资源及 NFS 容量。保留严格对比，优先 split+bf16。A10 未满足放行条件前只用 A11，不替代跨机验证。
6. 运行带真实 header 和模板的 CPU pytest、train_anneal.py --cpu-contract、ruff 和 git diff --check。只在本地进行一次代码提交，推送 loopspec-test，A11 诊断进程全部退出后只在 VarLoop 检出 fast-forward。重跑数据复核、probe、native TP1/TP2 与零样本重载，核验原始日志、峰值和差分。失败不再改码。

### 10/10 · 本地唯一候选

- 9/10 全部诊断子进程在 04:58:11 前退出。CPU 测试使用 /tmp/varloop-d2-01a28e82-venv、真实 header 与模板快照、从 test 独立浅克隆的 /tmp/varloop-01a28e82-r10-sf-test（80b4ffba15）。仅在该本地 venv 补装 msgspec 0.23.0，rc=0。未更改集群依赖。
- python -B -m pytest -q -p no:cacheprovider --tb=short 返回 30 passed in 15.89s。train_anneal.py --cpu-contract、实验目录 ruff check .、ruff check --select E9,F,I,B .、ruff format --check .、bash -n env.sh 和 git diff --check 退出 0。
- 两个运行时文件的 ruff check 全规则退出 1，serving.py 36 项、cuda_graph_hook.py 2 项。--select E9,F,I,B 为 55 项和 0 项，包含原 Annotated 描述的 54 个 F722。按整行比较的首次检查将两个字段的外层注解变化也算入，退出 1。逐一比对 45c03edcf0 与本候选的规则、消息、实际告警文本和重复次数，两套检查均新增 0、消失 0，差分脚本 rc=0。运行时 ruff check --select E9,F --ignore F722 退出 0。
- 下一步为唯一候选推送后在空闲 A11 固定该版本，重新建立证据。分离式 BF16 为拟选布局。未启动训练或正式 W&B run。

### 10/10 · A11 固定版本实测（2026-12-27，UTC+8）

- 最后代码候选 651bf015cf4d68300c3fda8d65abe38c0a04f3b9，父提交 45c03edcf0，git push origin HEAD:refs/heads/loopspec-test 和远端回读 rc=0。05:00:24 在没有活动 VarLoop 作业时，对唯一独立 SGLang 检出 git pull --ff-only origin 651bf015cf4d68300c3fda8d65abe38c0a04f3b9，rc=0。两仓 clean，SpecForge 固定 80b4ffba152e52a64443240e8a666548e28dffb5，SGLang 仍基于 v0.5.22。后续均使用这组代码，记录归档不更新运行检出。
- 任务前缀仍为 $R/logs/vl-d2-a11-。pre10 运行 train_anneal.py --cpu-contract 和 rollout.verify_data(1)，rc=0。prepare-r10 运行 capture.py create "$R/clusters/s1-smoke" --stage 1 --mode split --storage bf16 和 pipeline.py prepare --base "$R/checkpoints/varloop-s1" --cluster "$R/clusters/s1-smoke" --chunk 64，rc=0。仅生成配置与烟测数据。
- probe-r10 在 GPU 0（GPU-7ec706d4-ff8b-5a41-ae89-0ea2488746de）执行 probe.py "$R/evidence/residency-r10" --gpu 0，BF16 子进程成功。第二次准入显存 4 MiB、无计算进程、利用率仍报 100%，父进程 rc=1。现场恢复 0 MiB、0%、无客户端后，probe-w4-r10 重新通过 service.admit，用原 probe.py --worker w4a16 和 probe.compare 执行余下步骤，05:04:46 退出 0。同一 UUID 和 source，完整结果在 evidence/residency-r10/{bf16,w4a16,comparison}.json，exact=false。
- 8192 token 下，BF16 和 W4A16 的参数及 buffer 分别为 52141259520 和 26660862720 字节，含 KV 已分配 50.87 和 27.14 GiB，峰值 allocated 54.71 和 30.98 GiB，峰值 reserved 56.07 和 32.34 GiB。R3/R4/R5 的 logits 相对 L2 为 0.019981、0.021613、0.021062，末 token 四路特征相对 L2 为 0.021274、0.029378、0.032619。R3 的 BF16 首两位 11606 与 8178 分别为 29.142204、29.127996，W4A16 同为 29.156183，argmax 改选 8178。R4 和 R5 两端均为 8191。排除 W4A16 同驻，选分离式 BF16。
- zero-r10 在 GPU 7（GPU-9a38aceb-c791-48f7-802f-58e1df195ee3）调用 evaluate.reload_model，R3 原始 Mini 草稿作为零样本，rc=0。evidence/zero-r10/reload.json 的 passed=true，31/1025/2049 × greedy/sampling 均返回 32 token，spec_verify_ct 依次为 6/15/17/27/14/29，目标和草稿 verify 图、选择器折叠均已核实。service.py 在最后的 HTTP 200 后向自身服务进程组发 SIGTERM。日志中 scheduler 返回 -15、SGLang 父进程自清理，r3/exit.json 为 -9。此处单列请求与子进程状态，未将子进程记为正常退出。

### 10/10 · 原生服务门禁失败

- A11 执行 evaluate.py native <目标目录> --gpus <物理编号> --storage <格式>。日志名为 native-{bf16,w4a16}-{tp1,tp2}-r10，BF16 的 GPU 1 与 2/3 对应 checkpoints/varloop-s1/native 和 native-tp2，W4A16 的 GPU 4 与 5/6 对应 evidence/native-r10-w4a16-tp1 和 tp2。05:09:45 至 05:10:02，四组均 rc=1。
- 同一组中 R3 独立 KV 的 eager、graph 各自完成 6 个生成用例和 6 对重复请求，greedy ID/停止一致，graph 模式第二次有缓存命中。八份 check.json 均为 same_greedy=true，工具调用返回 weather。各组 graph 与 share 有目标 decode 图完成标记。十二个服务进程在结束请求后均为 -9，SIGTERM 前无 Python traceback。门禁失败来自父脚本比较结果。
- 四路都在 R3 share 首对重复请求触发 evaluate.py:188 的输出 ID 不等。日志中先计算 511、命中 512，再计算 63、命中 960，两者均为 1023 token 输入。各组只生成 2/11 份 check.json，均未产生 report.json。后续 R4/R5 与 Mini 的原生全套门禁未运行。pipeline.py:740 要求同源且通过的 native/report.json。严禁补造报告或跳过 share，训练阻断。
- ar-zero-r10 使用固定版本的 evaluate.server 与 evaluate.probe 复核 GPU 7，evidence/ar-zero-r10/cases.json 和零样本重载使用相同 UUID、BF16、R3、相同输入。三组 greedy 的 token 及停止条件 3/3 一致，rc=0。该诊断不代表完整原生门禁或配对评测通过。

### 10/10 · 同版差分取证

- 以下为通过原始 evaluate.server、probe、fixture、post 和 http 读取同一候选的额外响应。无修改、无替代报告。replay-share-tp1-r10 与 replay-share-tp2-r10 分别在原 BF16 的 GPU 1、2/3 复现 share 命令、六次 probe 与首对重复请求。两次取证调用均 rc=0，等值比较仍失败。原始响应分别在 evidence/replay-share-tp{1,2}-r10/1023-{0,1}.json。命中 512→960，两次均返回 length=16，TP1 第 13 个 token 143→121，TP2 第 16 个 231→230。
- 本分支 python/sglang/srt/configs/inkling2.py:218–229 在 share 时每个物理层只分配一套 KV，卷积按 visit 保留。models/inkling2.py:115–127、176、363–366 逐圈对同一块 token 写同一个 attention 层。上游 5c7b970 的 arg_groups/fields/model.py:215–221 说明每圈均写共享 KV。前缀命中位置改变时，先前块读到末圈 KV，当前块内前序位置可读到本圈 KV，导致有效上下文随切块而变。这是代码支持的优先假设，尚未做逐层张量定位。若有新预算，优先使前缀恢复点、卷积状态和共享 KV 的执行分块保持一致，再跑原生全部断言。
- GPU 0 独立 KV 的 ar-swa-r10 和 zero-swa-r10 分别于 05:10:58 后与 05:13:48 后退出 0。同一 UUID、R3、BF16、TP1、确定性 Triton、chunk=512、graph 启用，1023/1024/1025/2047/2048/2049 各两次、每次 16 token。两路内部各 6/6 对重复一致，第二次命中 960/960/1024/1984/1984/2048，retractions=0。逐对比较 AR 与 Mini 草稿零样本只通过 6/12，停止位置 12/12 一致。1023 与 1024 两组分别在第 14 与第 13 个输出由 116 变为 230，2049 在第 2 个输出由 5054 变为 5794。三组均重复出现。1023/1024 组每次 15 次 verify、0 个草稿获接受。2049 在首次 verify 就有差异，仅靠此现象不能断言是多次回滚污染。此口径不同于 GPU 7 的 chunk=4096、32-token 重载探针，不能用后者代替前者。

- R3 share 阻断后的补充诊断仍用同一 651bf015cf，BF16 独立 KV、TP1/TP2、chunk=512，分别调用 Mini 和 VarLoop R4/R5 的 server、probe 与六组重复 post。mini-tp1、mini-tp2、graph-r4、graph-r4-tp2、graph-r5、graph-r5-tp2（任务后缀均为 -r10）六路取证 rc=0，均有 decode 图标记，合计 36 次 greedy/sampling 探测、36 对边界重复生成，各对 ID 与停止位置一致，第二次命中 960/960/1024/1984/1984/2048，重排 0。每个服务结束后子进程 -9。没有据此推断全模式通过，也没有创建任何 report.json。

- 同一卡、同一输入顺序开启 return_logprob 和 top_logprobs_num=5，tops-ar-r10、tops-zero-r10 均 rc=0，各自 12/12 复现未取 logprob 时的 ID。服务子进程仍为 -9。首歧位置及前两名的返回值如下，括号中为 logprob。完整响应位于 evidence/tops-{ar,zero}-r10/，相同前缀重新预填充的记录为 prefix-<长度>.json。

| 输入 token 数 | 输出序号（从 1 开始） | AR | DFLASH | 重新输入首歧前共同前缀后 AR / DFLASH |
| --- | --- | --- | --- | --- |
| 1023 | 14 | 116 (-1.4984), 230 (-1.7648) | 230 (-1.5638), 116 (-1.6522) | 116 / 116，命中 1024，再算 12 |
| 1024 | 13 | 116 (-1.4751), 230 (-1.7999) | 230 (-1.5638), 116 (-1.6522) | 116 / 116，命中 1024，再算 12 |
| 2049 | 2 | 5054 (-2.7644), 5794 (-2.9289) | 5794 (-2.7143), 5054 (-2.7686) | 5054 / 5794，命中 2048，再算 2 |

- 原目标配置 sliding_window_size=1024、sconv_kernel_size=4。以上首歧均无同分。重算有前缀复用，不能据此定位为纯数值舍入、KV 或 SConv 故障。尚缺可独立复核的官方全深度参考输出，现有模型目录的评测摘要与移植实现自身的不同模式均不能代替。若追加预算，建议先核对无缓存全前缀与恢复前缀，再逐层比较 Triton decode 和统一 extend/verify 的窗口起点、SConv 恢复状态及提交位置（triton_backend.py:2134、2309，inkling2_sconv.py:97–126，dflash_worker_v2.py:2914–2926）。共享 KV 的重复性与独立 KV 的推测一致性均须通过。
- 05:19:52 复核 A11 GPU 0–7 全部 0–4 MiB、利用率 0、无计算客户端，VarLoop 诊断 tmux 均已退出。/homes 可用约 2.8 TiB，/dev/shm 可用约 850 GiB。独立检出仍为 651bf015cf 和 80b4ffba15，均 clean。未访问 A10 或受限资源。没有跨机 ready、烟测、正式门禁、训练、W&B run、导出或最终配对结果。10/10 用尽，保留全部失败证据。后续仅提交本记录，不同步至运行检出。

## 11/∞ · 恢复执行与修改前六项计划（2026-12-27，UTC+8）

用户于 11:11:20 明确授权「不限制预算。继续扩展」。前十轮按当时的 10/10 原样保留。此后按 n/∞ 续计，行为改动前先记计划，代码与环境故障分开。原 SSH 工具会话和对应 v2 socket 均已失效，经 X5 单一保活 ControlMaster 重建 94640 → A10 41188、A11 37137。11:14:18–19 两机 16 张 A100 80GB 全部 0–4 MiB、0%、无计算客户端，/homes 约 2.8 TiB，两机 /dev/shm 分别可用 989/850 GiB，RAM 约 1.9/1.8 TiB，swap 均已用约 8 GiB。两机 VarLoop 独立检出 clean，SGLang 651bf015cf，SpecForge 80b4ffba15。仅在本任务专用 tmux 放行 GPU。

1. 目的为定位并严格复验独立 KV 的 DFlash 边界分歧、共享 KV 的前缀复用分歧及服务进程退出异常。保持 R3 目标语义、原始模板、BF16 和原生门禁。
2. 固定 GPU UUID、输入和采样参数，分离有无 Radix、graph 和完整预填充，保存首歧、接受情况及真实缓存命中。对照共享 KV 不同命中，核实服务退出路径，优先收集同版证据并修复测试服务的关停。
3. 本轮修改仅限本实验 evaluate.py、service.py、CPU 测试及记录。只读核对 triton_backend.py、inkling2.py、inkling2_sconv.py、dflash_worker_v2.py、调度及缓存实现。根据差分证据另记后续运行时修改计划。无模型、SpecForge 或受保护分支改动。
4. 工具须能在旧版本真实复现问题并拒绝通过，产物区分 HTTP 请求成功和退出状态。最终门禁要求 BF16 TP1/TP2 的完整 native/report.json，独立 KV 12/12 greedy ID 和停止位置一致且无缓存/有缓存相符，共享 KV 重复一致且有非零的不同命中，禁止忽略失败。
5. 风险为同层跨圈覆盖随切块改变、verify 与逐 token 路径数值差异、子进程提前退出和 GPU 被其他任务使用。保留原始证据及严格准入。W4A16 同驻已排除。
6. 本地 pytest、ruff、git diff --check、train_anneal.py --cpu-contract 和 Ouro/Dory/Raven/Huginn CPU 回归。仅推 loopspec-test，空闲时在独立检出 git pull --ff-only，核实 SHA 与导入。A10 同卡测试冷/热边界，A11 TP1/TP2 共享 KV 和退出取证，修复后跑完整 native。全部门禁后才允许 A10 四组 TP2 捕获和 A11 八卡 FSDP，依次 smoke、gate、formal。

### 11/∞ · 验证
- 本地基于 51569ad5a4 新增同 UUID boundary、原生重复取证和父进程优雅关停。git diff --check、uvx --offline ruff format --check .、python -B train_anneal.py --cpu-contract 退出 0，python -B -m pytest -q -p no:cacheprovider --tb=short 退出 0，31 passed in 16.12s。uvx --offline ruff check . 退出 1，新增 evaluate.py 两处与 test_execution_cpu.py 一处 C408。未提交，未远端执行。下一轮只修上述三处，再验证和同步。

## 12/∞ · 修改前六项计划
1. 目的为移除诊断工具的三处 C408，得到可复验的运行时基线。
2. 将三处固定关键字 dict 构造替换为等价字面量，保留原断言、输出与退出检查。
3. 只改 evaluate.py、test_execution_cpu.py 的三处写法。连同 11/∞ 的 service.py 和记录作为同一候选发布。
4. 预期 lint 和 CPU 通过，A10/A11 回收同卡原始生成、冷缓存和退出证据。已知旧运行时有正确性故障，仍须失败关闭。
5. 风险为 CLI 兼容、清缓存、HTTP 退出状态及对照跨设备混用。每对固定 UUID，使用独立路径，复核进程与版本。
6. 复跑完整 pytest、调度契约、ruff、git diff --check 和四模型回归；git push、git pull --ff-only 后运行 evaluate.py boundary 和原生服务 API 诊断。查明根因后下一轮单独改运行时。

### 12/∞ · 本地验证
- uvx --offline ruff check --select C408 --fix --unsafe-fixes 仅对上述两文件调用，三处均为固定字典键，复核差分。ruff check .、ruff format --check .、git diff --check、python -B train_anneal.py --cpu-contract 均 rc=0。使用 10/10 记录的本地 Python、SpecForge 80b4ffba15、真实模板和头快照，python -B -m pytest -q -p no:cacheprovider --tb=short，31 passed in 15.24s，rc=0。独立临时 D2_ROOT 的 python -B -m pytest --noconftest -p no:cacheprovider -q --tb=short test*.py 对 Ouro、Dory、Raven/Huginn 分别 3、6、25 passed，全部 rc=0。下一步为同步并复验。

### 12/∞ · 双机诊断（进行中）
- 代码提交 4c67eceb47ca58197b44030c9ac4b3ce788be063，git push origin <SHA>:refs/heads/loopspec-test、远端回读和共享检出 git pull --ff-only origin <SHA> 均 rc=0。A10/A11 在 env.sh 下 CPU 复核 provenance() 路径与 SHA 均 rc=0。11:18:58–59 再核实所有设备空闲。11:19:09 起，专用 tmux 日志为 $R/logs/vl-{a10,a11}-*-r12.{log,rc}，对应 $R/evidence/{boundary-r12,diag-r12}。16 卡均实际加载了模型。
- A10 GPU 0 执行 evaluate.py boundary，AR 的 18 例完成且退出 0。换服务时 devices.preflight 拒绝 4 MiB、0 客户端、100% 的滞后利用率，命令 rc=1，无合格报告。现场恢复 0 MiB/0% 后在 GPU 0 调用同版 server + boundary_rows 补跑 zero-recheck，单独保存。GPU 1–7 对照 chunk=512/1024/4096、graph 和 eager，下同。A11 使用 0、1/2、3、4、5、6/7 依次执行 sh、sh-tp2、sh-full、sh-eager、sh-r4、sh-r5-tp2，各用 probe + boundary_rows。上述诊断采样进程的 rc=0 仅表示输出采集成功。R3 BF16 TP1/TP2 的 1023 重复输出依然不同。单独 AR 在 2047、2049 的缓存与冷启动输出也不同。原白名单外的模型与进程均未操作。
- A11 sh 日志先出现 HTTP 200，随后 SIGTERM、Gracefully exiting（remaining 0）、Application shutdown complete、Finished server process，exit.json 为 0。其后 NFS 临时目录在 Python finalizer 出现 Errno 39。没有绕过准入或补写门禁。

## 13/∞ · 修改前六项计划
1. 目的为消除独立 KV 上的窗口计数与归约差异、共享 KV 在断点变化后的语义分歧，消除退出和换卡取样干扰。
2. 区分窗口 token 总数和允许的最大相对距离。仅对 Inkling2 的确定性 Triton 路径使用同一个 unified attention 内核处理 decode 与线性 verify，局部层按绝对 tile 对齐。对使用共享 KV 的请求，用原生 SConv 可恢复网格限制一次预填充的长度并对齐分段，保留真实共享、RadixCache 与逐圈卷积。优雅关闭后在释放设备锁前等本批设备彻底空闲，服务临时文件移至主机私有临时子目录。
3. 范围为 python/sglang/srt/{models/inkling2.py,layers/attention/triton_backend.py,managers/scheduler.py}、本实验 service.py、evaluate.py 与 test_serving_cpu.py/test_execution_cpu.py。若差分证据指向其他层，另写下一轮计划。
4. 验收为单卡 BF16 R3 严格 greedy 12/12、冷热相同、独立 KV 与 share 各自重复稳定、不同非零前缀仍命中、TP1/TP2 完整 native 通过并有真实报告。其他模型保持原有路径，退出状态真实。
5. 风险为 CUDA 图中动态长度、最后一个不完整的 tile、缓存点错位、共享模式更多前向导致吞吐降低、NFS 可见性延迟和停机后的利用率采样滞后。不得扩大显存门限或关缓存过测。
6. 本地按 12/∞ 的 CPU 回归、ruff、git diff --check 和调度契约。上一版全部服务退出后同步同一新 SHA。A10 执行 boundary 并实测恢复点，A11 TP1/TP2 复核共享和完整 native。保存原始 ID、命中、位置、版本和 rc，未通过时禁止进入 smoke。

### 12/∞ 补充结果与 13/∞ 本地验证
- 11:25:40 前 12/∞ 所有服务都已结束。除换服务的 boundary 父进程 rc=1 外，14 路 API 采集进程（含 GPU 0 取证）均 rc=0。相同 GPU 0 固定 R3，AR 冷启动对自身热缓存 2047 第 4 个 197→199，2049 第 2 个 5794→5054。DFLASH 相对 AR 冷启动的首歧为 1023 第 14 个 116→230、1024 第 13 个 116→230、2047 第 4 个 197→199，DFLASH 自身冷热相同。其余卡 512/1024/4096 分块和 eager 对照也出现对应的差异。未以异卡数据代替正式门禁。
- 13/∞ 基于 4c67eceb47，python -B -m pytest -q -p no:cacheprovider --tb=short，35 passed in 15.82s，四模型回归 3+6+25，调度契约、运行时 ruff --select E9,F、实验 ruff format --check . 与 git diff --check 均 rc=0。ruff check . 在实验目录退出 1，新增辅助函数 S102 一处。在仓库根运行还会因模块根不同报原有 I001 四处。未提交，下一轮复用原测试加载器。

## 14/∞ · 修改前六项计划
1. 目的为去除 CPU 测试的第二个编译入口，发布 13/∞ 运行时修复候选。
2. 给已有 functions 辅助函数增加可选类名筛选，method 调用该入口，保留全部几何和准入断言。
3. 仅改 test_serving_cpu.py 内部加载方法，随上一轮未提交差分和本文发布。
4. 实验目录 lint 及 35 项 CPU 均通过，GPU 验收仍为严格冷热、12/12、共享模式三种命中深度与双份 native 报告。
5. 风险为选错同名方法或外部任务占卡。用指定类和名称精确定位，现场复核空卡，保持各轮和子进程原始记录。
6. 复跑上述 CPU 命令与回归，核对限定路径差分，push 后在无运行任务的检出快进，A10/A11 同版本并行收证，失败继续定位。

### 14/∞ · 本地验证
- 实验目录 uvx --offline ruff check .、ruff format --check .（14 文件）、git diff --check、运行时三文件 ruff check --select E9,F、python -B train_anneal.py --cpu-contract 均 rc=0。相同 12/∞ 环境和命令，pytest 35 passed in 15.46s，四模型回归 3+6+25 项通过，均 rc=0。新增共享 KV 诊断先清除缓存，再分别以 513/961 个前缀 token 预热，检查 1023 输入在未命中及两个不同非零命中深度下的完整输出及停止位置。下一步同步后验证实际命中。

### 14/∞ · 2026-12-27 11:34 +08 同卡边界、共享 KV 与数据审计

- 当前运行版本为 SGLang loopspec-test 27449088c830976e328e4af2352e2be7f5e793a0、SpecForge test 80b4ffba152e52a64443240e8a666548e28dffb5。两机实查 16 张 A100 空闲且无计算进程后才启用本任务的 GPU tmux。共享独立检出 git pull --ff-only origin 27449088c830976e328e4af2352e2be7f5e793a0 退出 0，A11 复验同一 SHA 和干净状态。以下相对路径在 /homes/ruoxi07/experiments/loopspec/2026-12-26-varloop-dflash2，日志见 logs/vl-{a10,a11}-*-r14.{log,rc}。
- A10 GPU-28724466-676c-013c-747a-ae88ed3f11ec 运行 python -u "$D/evaluate.py" boundary "$R/evidence/boundary-r14" --storage bf16 --gpus 0，rc=0，report.json passed=true，SHA-256 082246a73b4e763afb488c6e09f0c5156e091a3c33b6f6d209ca4b66289a15b7。R3 独立 KV、chunk 512、deterministic Triton 先 AR 后 Mini DFlash2，1023/1024/1025、2047/2048/2049 顺序各两次 12/12，逐长度清缓存冷启动 6/6，两者同输入 token 和停止完全一致。两路实际命中均为 0/960/960/960/1024/1024/1024/1984/1984/1984/2048/2048，独立冷启动全 0。18 次验证请求 spec_verify_ct=7–15。两个 HTTP 父进程 rc=0，均 completed=true、timed_out=false。另在 A10 1..7 卡使用 evaluate.server + boundary_rows 做 eager、不同分块的对照采集均 rc=0，不用于跨 GPU 计算性能。
- A11 独立调用 evaluate.server + share_prefix_check 在 R3 TP1、R3 TP2、R4 TP1、R5 TP1 运行，rc 均为 0。evidence/diag-r14/{sh,sh-tp2,sh-r4,sh-r5}/prefix-{0,513,961}.json 实际命中 0/512/960，1023 提示的完整输出与停止一致。共享模式以每 64 token 可恢复边界分段，会增加长预填充调度次数，不将其与独立 KV 混为同一个目标。
- A11 capture.py create clusters/s1-smoke-r14 --stage 1 --mode split --storage bf16、pipeline.py prepare --base checkpoints/varloop-s1-r14 --cluster clusters/s1-smoke-r14 --chunk 64，rc=0。train_anneal.py --cpu-contract、provenance()、W&B viewer 只读认证和 rollout.verify_data(1) 均 rc=0，不记录密钥。训练 882980 条/541026510 tokens、验证 878 条/657260 tokens，最长分别 8192/6218，双方 mask_conflicts=0，manifest SHA-256 f7f2e26b427590efb64bda277ed449bfa8dfead77411d323434e99d1d5969b0c。未开启在线训练。
- A11 的 evaluate.py native 分别使用 --gpus 0 和 --gpus 1 2，--storage bf16。两侧第一组 R3 eager 已返回天气工具调用，尚待完整 native/report.json 和 native-tp2/report.json。继续验证其它深度、Mini 和共享模式，不以辅助探测代替正式报告。

### 14/∞ · 同版本扩展对照与 A10 预检（11:49 +08）

- 上一笔记录提交 bc05e49538036a1968c32c3108c9c62ca065059b 只归档。双机检出持续锁定 27449088c8 / 80b4ffba15。两份 native 均在原 tmux 运行。下述辅助检查仅调用本轮公开入口，未写远端源码或拼装 gate 报告。
- A10 的 evaluate.server(share=True) + probe + boundary_rows 复核 R3，顺序重复和冷启动结果相同，evidence/diag-r14/sh-matrix，rc=0。A10 TP2 R5 的 share_prefix_check 也命中 0/512/960，rc=0。BF16 独立 KV 的 R3/R4/R5 两种 TP 各自冷热复测无分歧。A11 对 Mini 本身执行 evaluate.server + boundary_rows，TP1 在 GPU 5，TP2 在 GPU 6,7。每对 AR 和官方 Mini 草稿使用相同 UUID，包含冷启动均 18/18，最小验证次数分别为 8、6，四个进程 rc=0，见 evidence/diag-r14/mini-{ar,dflash}-tp{1,2}。VarLoop R3 的 TP2 补充对照 AR 和 DFlash 一致 18/18，但设备不同，不能据此评估速度。
- A11 GPU 4 同卡采用 evaluate.measure 测 R3 greedy，B=1/2/4/8/16 各一批、32 token，31 条均同 ID 同停止，rc=0，见 evidence/wide-r14。GPU 3 对 4095/4096/4097/8176 各运行冷启动和命中，共 8/8 同卡一致，最长命中 8128，16 token，rc=0，见 evidence/long-r14。仍需最终四路 L=2048 和完整原生报告。
- 跨 TP 限制。R3 与 R4 的 2049 人工序列第 2 token 在 TP1/TP2 不同。取证见 evidence/diag-r14/tops-r{3,4}-tp{1,2}。/generate 取 top_logprobs_num=6，分别清空、重复命中 2048、整段重喂共同首 token，三次在各自 TP 内完全复现，均 rc=0。R3 TP1 选 5794，前两项 logprob 为 -2.47536/-2.96525，TP2 选 5054，-2.77820/-3.33247。R4 TP1 选 29593，TP2 选 5054。该现象在无推测、无复用的全量预填充亦存在，不能宣称跨 TP 位等价或已证明是舍入。按计划固定 TP2 训练捕获、同一 TP 内验收服务，各自独立验证缓存。
- 用 capture.load/run(TP1) 和 capture.fetch(TP2) 比较 4 个人工样本与 28 条真实训练序列，四个 tap 在真实样本按 token 加权的余弦分别为 0.9999522/0.9929712/0.9882348/0.9932690。初查 raw topk(2) 有一例与本身 logits 的 argmax 顺序不同。重新用原生 _compute_lm_head 和 argmax，例 11 同分 12.375/12.375，32/32 TP1 末 token 重算与本身一致。换 TP2 特征后使用相同 TP1 head 重算 5/32 的 argmax 不同（含并列），不作为实际服务的准确率估计。rc=0，见 evidence/{tp-delta,tp-head}-r14。一次只读汇总命令误缩进报错，改正重读，未更改产物。
- A10 实查全空闲后 python -u "$D/capture.py" node "$R/clusters/s1-smoke-r14" 常驻，4 组 TP2 的独立探针开关捕获前后 logits 相同、重复特征相同，四组 top1=31，摘要同为 774ab36b5a4f260b7b76007ca63938d104532431bf066cf2b65dd2adad2570be。A11 CPU 使用 capture.fetch 验证同一输入长度 31/956/8192 四组返回均为有限 BF16，形状 [长度, 9216]、摘要完全一致。并发 8 路各两条连接分配至四组，前 64 条 36249 tokens 轮换目标组重取，逐例校验通过，9.197/8.979 秒。logs/vl-a11-fetch-{full,8-ranks}-r14.log 均 rc=0。这是端到端捕获与传输，不计优化器时间或训练吞吐。等待原生门禁，不提前启动训练。

### 14/∞ · 11:52 +08 附加实测与后续评测阻塞

- 归档 1861ed5d74 后，两机仍为 27449088c8 / 80b4ffba15，双路 native 已各完成 R3/R4 三个模式，继续 R5 和 Mini。logs/vl-a11-fetch-spread-r14.log 追加的 128 条随机训练样本、80709 tokens、8 路逐例轮换取回特征哈希相同，rc=0。
- 在正式四路评测前单独按 evaluate.paired 的同一组参数模拟 R3 采样。A11 GPU 4，evaluate.server(bs=16, radix=False, chunk=4096) + probe + distribution，AR 8×128 已保存，零样本 DFlash 服务启动失败，logs/vl-a11-sampling-r14.rc=1，evidence/sample-r14/zero/exit.json 的 rc=-9、completed=false。service.log 记录 torch.OutOfMemoryError，top_p_normalize_probs_torch 申请 294 MiB 时仅有 146.19 MiB。不同于旧清理阶段的 -9，属于驻留池容量问题。严禁用已通过的开缓存小测覆盖此次失败。
- 关闭 radix 且正分块时 SWARequestCapPoolConfigurator 按请求数定 SWA，剩余显存给 full 池。原样实测 full=372505、SWA=43298，草稿又随 full 分配 7.10 GiB。目标图捕获后剩 0.91 GiB。当前 Stage 1 的 capture 另设 --max-total-tokens 8256，native 无正分块关闭缓存的组合，训练和导出重载不采用该全宽配置。仍等待两份原生报告。绝不在运行检出中 pull。

## 15/∞ · 修改前六项计划（仅后续配对服务，14/∞ 既有任务继续）

1. 解决无前缀复用、全宽 CUDA Graph 的 AR / DFlash 配对测试中静态池过量分配导致的 OOM。保留相同输入、图、采样分布及全部验收项目。
2. 使用本分支原生 --max-total-tokens，在未启用 radix 且使用正分块时，把全局 KV 限额设为最大在途请求数乘完整上下文。当前 (16+1)×(8192+64)=140352。由原生 SWA 分配器继续决定滑窗池。AR 和各个草稿一致，不更改模型或推理内核。
3. 仅实验 service.py 的 cli 参数拼接、test_execution_cpu.py 的命令行契约及本记录。保持其它场景原始命令完全相同。
4. 三种深度、AR 与草稿同一配额，R3 B=16 能完成两套图、真实验证与采样，后续按正式口径验证 1/2/4/8/16、L=2048、零重排、严格 greedy 输出、采样分布。失败保持失败，未跑项目不列通过。
5. 风险包括驻留上限过低引发重排、深度改变带来不同显存压力、并发作业污染版本。预留所有请求完整上下文，保留准入与原生重排检查，不降 B、不缩 L。运行中的 14/∞ 必须保持固定 SHA；仅记录的提交不拉到实验机。修改仅作用于配对评测，发布后可在原版运行时用相同的公开 CLI 参数独立探查，和下一次干净检出实际脚本验收分开记录。
6. 本地实验 ruff check .、ruff format --check .、python -B train_anneal.py --cpu-contract、python -B -m pytest -q -p no:cacheprovider --tb=short、四模型 CPU 回归和 git diff --check。核对路径后 commit/push loopspec-test。只在本阶段全部进程退出后的空窗经 Git 同步变更并按新版本重建后续阶段门禁，保留本阶段完整 native 和烟测验收，不能跨 SHA 搬运报告。

### 15/∞ · 本地验证
- 以 1861ed5d74 为本地父提交。git diff --check，实验目录 uvx --offline ruff check .、ruff format --check .（14 个文件）、python -B train_anneal.py --cpu-contract、python -B -m pytest -q -p no:cacheprovider --tb=short 均 rc=0，47 passed in 16.03s。沿用 12/∞ 环境复测 Ouro、Dory、Raven/Huginn 的 test*.py，3+6+25 passed，rc=0。覆盖三种深度、四种模型参数组合以及保留的开缓存、未分块命令。
- 运行机仍固定 27449088c8。14/∞ 的 B=2 正式长度预演也在 B=16 图捕获时出现相同的 294 MiB OOM。B=2 是单个请求批次宽度，进程按完整 BS 1/2/4/8/16 建图。尚无 15/∞ 的实际脚本 GPU 结论。

### 15/∞ · 参数单独复核（仍在 27449088c8 上）
- 本地 CPU 候选 419f7d0bb72b11eff3aade0a50b5e9c2bb003bdd，push 与核对远端 rc=0。未在运行中 pull。14/∞ 的配对长度预演 B=2/4/8/16 均在零样本端建全宽图后出现相同 294 MiB OOM，rc=1。原生 TP1/TP2 继续在原版分别验收。
- A11 通过 service.admit，调用原生 python -m sglang.launch_server，使用当前实验 cli(..., bs=16, radix=False, chunk=4096) 参数另加 --max-total-tokens 140352。仅检查公开参数，非已同步的新脚本。evidence/cli15-r14/sample/service.log 中目标及草稿全局池 140352、SWA 43298，捕获目标和草稿验证图后可用显存为 12.39/12.18 GiB（框架日志单位），BS 1/2/4/8/16。与未限制的同卡 AR 比较，新增参数的零样本端单批上限 2048，B=2/4/8 为 370/2156/3094 tokens，greedy diff 均空，rc=0。两端容量配置不同，不作性能结论。
- 一次独立分布检查 logs/vl-a11-cli15-sample-r14.log 子服务退出 0，外层统计判据 rc=1。AR 样本 evidence/sample-r14/ar 和零样本 evidence/cli15-r14/sample 前二 token 联合分布 mean_tv=0.9521484375、p=0.001。AR 全部 8 组每组 128 次均重复一个 token 对，DFlash 首 token 也各自完全固定，第二 token 有变化。sampling/sampling_batch_info.py:157–170 确定性模式默认种子 42，layers/sampler.py:927–966 在每个位置依种子重现，speculative/dflash_utils.py:1076 起验收另抽随机数。此检验没有得到独立的 AR 抽样，不能用它推断算法偏差或当作通过，保留原始失败。

## 16/∞ · 修改前六项计划

1. 修复重复请求复用缺省种子使分布验收失效及同一随机序列影响各条 on-policy 轨迹的问题。
2. 分布检查为每个深度、方法、输入和抽样序号分配独立不重叠的种子，记录起点和实际输出。成对采样时按批次和请求给出同一输入的可复算种子。轨迹按唯一源行确定种子，thinking 分段续写使用同一流及绝对位置，在构建时核验，元数据记录规则。保持 greedy 及所有采样参数和图策略。
3. 限本实验 evaluate.py、rollout.py、test_execution_cpu.py、test_pipeline_cpu.py、本文。无框架、权重、训练配方、W&B 或 14/∞ 运行检出变更。
4. 每模型 8 组每组 128 条抽样，跨方法和深度无重复种子。拒绝所有组均重放同一结果。按原定义检验前二 token 联合分布，999 次置换，p > 0.05/5 不变。不得以同 seed 逐 token 验收 sampling。轨迹不允许重复源行、错种子、泄露或掩码冲突。
5. 风险为并发共享可变 sampling_params、续写错误偏移、真实偏差与检验失效混淆。为每次调用新建参数，保留分布与种子，保留失败样本不按 p 值挑选随机种子。
6. 复跑 15/∞ 的实验 CPU、回归、调度、ruff 和差分检查，单测覆盖并发种子、异常重放、续写。仅推送至 loopspec-test，在原运行时以原生 sampling_seed 请求独立复查同卡采样，保持两个 native 全量收证。本轮只影响 Stage 2 和评测，待固定检出 Stage 1 退出并完成导出后再同步重做后续阶段门禁。

### 16/∞ · 本地验证与上一轮补充
- 在 419f7d0bb7 上执行与 15/∞ 相同的检查。实验 ruff check .、ruff format --check .、git diff --check、train_anneal.py --cpu-contract、pytest 均 rc=0。49 passed in 15.41s，另有 3+6+25 项回归全部通过。新增断言覆盖 3×4×1024 个分布种子不重用、全组重放拒绝、批内 16 个采样种子、同一 prompt 的两段使用同一种子。
- 15/∞ 原生 CLI 附加 B=16 预演（A11 GPU 3）rc=0，6562 tokens、1872 次验证，greedy diff 空，未以此替代正式配对。下一步用相同 GPU 的独立采样流复核分布。

### 16/∞ · 2026-12-27 12:10 +08 原生参数实测

- 本地 9f1c406d18e4b0d98fdedd0f16df0b558e50391f 已推送，git ls-remote 核验 rc=0。A10/A11 仍为 27449088c8/80b4ffba15。以下用同一运行时公开 CLI 和 /generate 请求实测参数，非新版本脚本验收，未覆盖旧分布及失败。
- A11 GPU-4744fc85-f2c7-28cf-7122-b2eb49639b41，--disable-radix-cache --chunked-prefill-size 4096 --max-total-tokens 140352，分别对 R3 AR、零样本 DFlash 以 temperature 1、top_p 0.95、top_k -1，在 32..39 的 fixture 上每组 128 次、两 token、16 路并发。sampling_seed 起点 20273514 和 20274538，各自连续 1024 个。evidence/cli15-r14/s16-{ar,zero}/distribution.json，子服务和外层均 rc=0。AR 每组 107–124 种 token 对，零样本每组 105–125 种。evaluate.randomization 按原 999 次置换得到 mean_tv=0.857421875、p=0.555，通过 p>0.01 的告警门槛；不能由此认定同分布。旧版重放结果 p=0.001 保留。
- 15/∞ 参数的两端同容量复测。evidence/cli15-r14/{ar1,d1,ar2,b2,ar4,b4,ar8,b8,ar16,b16}。A11 上每个宽度单独核对相同 UUID、提示、参数、输出及停止，B=1/2/4/8/16 分别 GPU 5/5/7/6/3，每档只取 evaluate.suite 首批，长度上限 2048，自然停止后分别 271/370/2156/3094/6562 tokens，31 个请求（含跨批重复）无分歧。全部服务正常退出。R4/R5 的满宽 AR 采样、R3 满宽 DFlash 及 R5 开缓存 16 路原生采样另有先导实测，均未写入训练数据。不同卡、单批等限制使其不能当作最终同卡配对评测。
- 跨机 8 路轮换捕获还覆盖按长度分桶的训练样本、验证集前 64 条和最长 64 条，均 rc=0。最长的 64 条验证共 153617 tokens。以上诊断独立于 smoke 内部的 NCCL、传输、恢复、显存与重载验收。

### 14/∞ 固定版 · 两份原生报告验收（2026-12-27 12:11 +08）

- A11 03:30:05–04:11 UTC 依次运行 11 组各自的 2 路并行序列。python -u "$D/evaluate.py" native "$B/native" --gpus 0 --storage bf16、python -u "$D/evaluate.py" native "$B/native-tp2" --gpus 1 2 --storage bf16 各 rc=0。B=$R/checkpoints/varloop-s1-r14。均为 27449088c830976e328e4af2352e2be7f5e793a0 / 80b4ffba152e52a64443240e8a666548e28dffb5，report.json 均 passed=true。TP1 SHA-256 c78442b8118088e0756ebf40074fde038b79cbfde9b1d39600085e121004c26e，设备 GPU-7ec706d4-ff8b-5a41-ae89-0ea2488746de。TP2 SHA-256 1737cf543a904cfffc1d84b047c547a342e4c47b0ff2930bc7f33c93c2dbbc7f，设备 GPU-a60cb678-4cad-2398-4792-51350e82fc83 和 GPU-ad5d9cfb-e3d2-310e-1371-9a1666fcbdd9。
- 另读两份 report.json 对照所有 check.json、hardware.json、exit.json 和 6 个长度的双次响应，rc=0。每路均通过 VarLoop R3/R4/R5 各 eager、graph、share 以及 Mini R3 eager、graph。22 个服务 completed=true、rc=0、timed_out=false。共享 KV 在各自模式均实际命中 0/512/960。图与 eager 在同一 TP 内保持 greedy ID 和停止一致。不同 TP 的三个 greedy 探针中 Mini 和 R3/R4 分别有 2/3 相同，R5 为 3/3，故不做跨 TP 等价声称。native 的 sampling 只验证可生成，分布结论另见 16/∞。尚无由原生精度独立框架跑出的官方全深度逐 token 真值。
- 12:11 现场 A11 全空闲后在专属 tmux 执行 capture.py node、ready；待实测完成继续 split + BF16 的建立连接、恢复及热启动门禁。

- 12:12:16 前 capture.py node 与 ready 均完成，logs/vl-a11-s1-smoke-admit-r14.rc=0。一次在 ready.json 发布前的只读查询报 FileNotFoundError，未据此准入。发布后复核 ready.json 的 passed、transport_check、双份 native source、4 个端点映射、8 个训练 UUID、BF16 与 stage=1，rc=0。A11 再核实八卡 0–4 MiB/0%/零客户端，在专用 tmux vl-a11-s1-smoke-r14 启动 python -u "$D/pipeline.py" smoke --base "$B" --cluster "$R/clusters/s1-smoke-r14"。本条仅记录启动，后续核验 transport 和四份 smoke 产物。

### 14/∞ 固定版 · Stage 1 split + BF16 训练门禁（2026-12-27 12:32 +08）

- 上一份记录 31e29ec75c。所有运行仍在 27449088c8 / 80b4ffba15 的两份固定独立检出。A11 logs/vl-a11-s1-smoke-r14.log，12:12:20–12:27:04，pipeline.py smoke rc=0。transport 的 8 rank NCCL all-reduce 及 31×9216 真实特征传输通过。日志可见 Using network IB。A10 到 A11 的捕获传输是单独的认证连接，训练进程仅在 A11。
- 首跑 2 步、128 条，A11 峰值 12789 MiB。resume-check.json passed=true，从 2/128 开始，恢复至 8/512 时共新增 6 步，峰值 13507 MiB。连续 8 步峰值 13575 MiB。八步训练 metrics、2/4/6/8 权重张量摘要及第 8 步验证一致，非有限值为零。第 8 步 loss 7.15656，ce_loss 3.76236，grad_norm 17.65409，仅代表合成烟测数据。warm/init-check.json passed=true，单独备份的 smoke-varloop-s1-r14 从 step 8 只载权重，1 步 64 条，峰值 12789 MiB。四组 rc=0。
- 确认 clusters/s1-smoke-r14/running 为空后 A10 capture.py close，node 和 close 均 rc=0。A11 于 12:27:49–12:31:56 执行 python -u "$D/pipeline.py" gate --base "$B" --cluster "$R/clusters/s1-smoke-r14" --gpus 0，rc=0。断点所有文件摘要、各 rank 的 optimizer/rng、特征与样本轨迹、训练指标、验证、全量数据、种子及重载均由原门禁核验。比对权重张量 SHA-256 b425f62bd12f72f7dd6f7d85841fcf626c0b975fbab2ba2afcea182b77ba4033。
- 独立回读 rc=0。checkpoints/varloop-s1-r14/formal-gates.json SHA-256 8f083506114770633c8911abba1868e5f7e1a1dd1c5191251842b0111aae17cb，passed、exact_resume、warm、reload 全为 true，全链路单卡最大 32877 MiB（A10 目标；A11 训练最大 13575 MiB）。smoke-export 六文件，无 mask_embedding.pt。A11 GPU 0 真实重载有目标和草稿两张图及 selector folded，31/1025/2049 × greedy/sampling 的 spec_verify_ct 依次 31/31/31/31/30/31，正常退出。训练门禁执行于 14/∞，原生采样验证覆盖调用与验收计数。独立分布复核另用 16/∞ 显式种子，无跨 SHA 借用门禁。
- 两机全空闲后另建 clusters/s1-formal-r14。capture.py create --stage 1 --mode split --storage bf16，rc=0。确认两个 plan.json 逐字节一致、正式输出尚不存在，分别启动两机 node。下一步复核 ready、正式集群摘要和全部 UUID，启动 A11 8 rank 正式训练，A10 4 组 TP2 持续捕获。

### 14/∞ 固定版 · Stage 1 首次正式建群的端口冲突与原版重试（2026-12-27 12:37 +08）

- clusters/s1-formal-r14 的 A11 node rc=0，A10 node rc=1。a10-group0.log 第 91–95 行，capture.py:184 的 Listener.bind 报 OSError 98 / Address already in use。另三组曾写就绪文件，整体未生成 a10-node.json、ready.json 或正式训练输出。端口从 free_port 返回至加载完目标才绑定，中间并未保留端口。实际抢先占用者未确定。归类为启动时的端口冲突，未发生训练数值失败。
- 保留旧集群及日志。12:36:12 核查 A10 无残留占卡，加查旧路径无运行进程，A10 和 A11 均为 0–4 MiB、0% 且零计算客户端，/homes 余 2.7T。不终止其他进程。原 SHA、门禁、数据与命令不变，另起 clusters/s1-formal-retry1-r14。12:36:27–48 A10 capture.py create rc=0。与 s1-smoke-r14 的 plan.json 逐字节比较通过后，12:36:54 以 vl-a{10,11}-s1-formal-retry1-node-r14 两个 tmux 运行 capture.py node。仅重试基础设施，不新增改码轮次。
- 重试时 A11 node rc=0，A10 四组 a10-group{0..3}.json、a10-node.json 和显存巡检日志齐全，四个 IB 监听均存活。12:38:18–47 A11 的 capture.py ready rc=0，验证 16 张唯一物理卡和 8 条真实取回路径。ready 退出前一次条件检查返回 1，未创建训练进程。待 rc=0 后另外核实四组 invariant、四个不同端点、A11 draft UUID、settings.plan 与两个 plan、smoke 和正式集群及门禁的 cluster_digest（7b5cf3dbcf50b1e312fddc5cc112e7cd3c22a33394955d35edf850f4ea23015c），全部通过。
- 12:38:53 A11 在 vl-a11-s1-formal-retry1-r14 启动 python -u "$D/pipeline.py" formal --base "$R/checkpoints/varloop-s1-r14" --cluster "$R/clusters/s1-formal-retry1-r14"。A10 的 vl-a10-s1-formal-retry1-node-r14 继续运行。日志为 $R/logs/<tmux 名>.log 与 checkpoints/varloop-s1-r14/formal/torchrun-a11.log。正式训练未到终点，不记录最终 rc。

### 14/∞ 固定版 · Stage 1 正式训练首次验证（2026-12-27，UTC+8）

- 门禁和启动归档 38c456df41063a68d2403dd50dbc316beb8ab9e9，git diff --check、提交、push origin HEAD:loopspec-test 和 ls-remote 核对均 rc=0。远端运行仍为 27449088c830976e328e4af2352e2be7f5e793a0、80b4ffba152e52a64443240e8a666548e28dffb5，导出前不 pull。运行目录 B=$R/checkpoints/varloop-s1-r14、C=$R/clusters/s1-formal-retry1-r14。A11 正式输出 $B/formal。
- 12:40:18 以只读 CPU python -B 核对 command-a11.json、recipe.json、formal-gates.json 与 ready.json，rc=0。A10 4×TP2 BF16、A11 8 rank FSDP，batch=1、accumulation=8、GBS=64、chunk=64，R3 taps [5,23,41,48]，max_length=8192。随机初始化（init_checkpoint=null），882980/878，1 epoch、13797 步，lr=5e-4 constant、warmup_ratio=0.05、anchors=512、gamma=7、selector=1、keep-last=2。8 份 capture-provenance-rank 和 worker-rank 文件与源及 UUID 顺序复核通过。每 250 步验证、每 500 步保存，末步全量验证。
- W&B online 运行 [883e61c0](https://forge.coreweave.com/wandb/529513043-tsinghua-university/varloop-dflash2/runs/883e61c0)，项目 varloop-dflash2。首次调用 wandb.Api().run 核对为 running，初始全量验证完成前服务端 lastHistoryStep=-1。
- 12:42:14 的 validation-step-0.json，full=true、878 条，loss=12.586786、ce_loss=12.586722、acc=0/2135829、accepted_draft_tokens=0/308365，均有限。此时尚未做首个更新。原始训练数据在 training.jsonl，以下为首五步的读回结果，学习率取日志字段。

| step | 已消费 | loss | grad_norm | LR | 秒/步 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 64 | 12.69432 | 55.84592 | 1.4514e-6 | 17.435 |
| 2 | 128 | 12.59864 | 54.68645 | 2.1771e-6 | 5.953 |
| 3 | 192 | 12.44047 | 53.97691 | 2.9028e-6 | 7.221 |
| 4 | 256 | 12.26083 | 54.45398 | 3.6284e-6 | 7.292 |
| 5 | 320 | 12.00721 | 51.90868 | 4.3541e-6 | 6.213 |

- 12:44:30 已到 18/13797，1152 条、loss=8.33142、grad_norm=9.15262、学习率 1.37881e-5。只读全行检查步号连续、消费计数和所有标量有限，rc=0。初段累计 8.84 样本/秒，按训练日志推算剩余约 27.71 小时，尚不含后续周期验证和保存开销。A10、A11 最近各 30 条 GPU 采样分别为 30485–31883 MiB、12473–13057 MiB，8 卡平均利用率分别 77.3% 和 47.8%，各有本次 8 个计算进程。/homes 可用约 2.7T。
- 12:44 前后线上复核。W&B SDK 本地逐步提交，sdk.log 为 0 字节。首次 API 取历史仅有 step 0，后续 history() 已返回 1..9，loss 和 LR 逐行与本地一致。重复 scan_history(keys=["_step", "train/lr", "train/loss"], min_step=1, max_step=6) 取到首 5 步，5/5 匹配，rc=0。时刻不同，不能以本地提交步替代服务端实际历史。未到首个 500 步正式断点。后续核对 250 步验证、500 步断点与服务端历史，正式末步通过前不进入导出。
- 本地同一会话开启条件巡检，分钟级计划因调度器频率限制未创建，改为每小时、最多 336 次，完成或取消后停止。定时接续依赖本地环境和跳板可达。远端 tmux 独立运行，按 RUNBOOK 在核实完训、关闭本次捕获组和通过发布校验后才推进 Stage 2。

### Stage 1 固定版恢复 · 2026-12-28 15:04 +08（改码仍累计 16/∞）

- 运行固定为 SGLang 27449088c830976e328e4af2352e2be7f5e793a0、SpecForge 80b4ffba152e52a64443240e8a666548e28dffb5。原路径 $B/formal、$R/clusters/s1-formal-retry1-r14 不写入、不清理，发布前两仓不 pull。14:48 +08 A11 训练在 step 13766、881024 条后发生 unspecified launch failure，torchrun-a11.log:13803 附近记录 CUDA_ERROR_LAUNCH_FAILED (719)，exit-a11.json 和 tmux rc=1。A10 原 4×TP2 等候请求，随后 NCCL checkTimeout，node rc=1。CUDA 异常的具体来源待定，异步报错位置不能证明启动故障起点。
- 按现有配方和门禁恢复，未改源码、测试、脚本或行为配置。旧 shell 句柄失效，经本会话 X5 跳板重建保活会话 X5 76118、A10 84335、A11 47882。15:04 两机独立检出干净，nvidia-smi 核实 16 卡 0–4 MiB、0%、无计算进程，ECC uncorrected 及 remapped 0/0/0/No。/homes 余 5.1T，/dev/shm 余 989G、850G。下一步 A11 八卡 matmul 自检，核实 step-0013500 完整性和稳定拓扑，另建 s1-formal-resume1-r14 集群，使用 formal-resume1 恢复 297 步。若 13767 复发则停止重试，转入逐样本诊断。

- 15:04:41–15:05:18 A11 专用 vl-a11-s1-resume1-cuda-r14 在 service.admit 通过后按 1,4,0,2,3,5,6,7 顺序逐卡执行 python -B 的 1024×1024 全 1 FP32 和 BF16 matmul、torch.cuda.synchronize 和有限值、全等 1024 断言，8/8 通过，rc=0。上文 0/0/0/No 对应不可纠正的 volatile、aggregate、remapped_rows.uncorrectable 和 failure。另查 A11 可纠正重映射行，GPU 0/5/6 各 1，GPU 1/4 均 0，当前 corrected volatile 全零。账户无权读取系统内核日志，未据此排除硬件或驱动问题。
- 15:05:04–24 A10 的 vl-a10-s1-resume1-check-r14 通过 python -B 调用 pipeline.check_files 并比对门禁和原集群，rc=0。断点 13500 / 864000，complete.json SHA-256 d393028c1444335c608b221ae067bee503b6767fe1dc331c6530e80b0779b298，model.pt b5ff5ec1bdd0dc3292327b34cdf76e06d799e0d92639f2d50b22a54054fef309，weight_tensor_sha256 028cadf7143e29d9afb66306d9d01bd21d3d4ce23f9a41781c572528df8c6011。canonical、8 份 rank 和 8 份 profile 摘要通过。旧日志 13766 行连续且标量 nonfinite=0。13750 步 128 例验证 loss=2.897925、ce=2.320367、acc=0.483483、adt=2.926273。只读 wandb.Api 和 scan_history 复核 883e61c0 为 crashed，远端 13764，本地 SDK 状态 finished/13766 不代表上传完整，rc=0。
- 15:05:29–50 A10 执行 capture.py create "$C" --stage 1 --mode split --storage bf16，rc=0。C=$R/clusters/s1-formal-resume1-r14，cmp 原集群 plan.json 通过，B=$R/checkpoints/varloop-s1-r14 原样复用。15:05:56–57 两机分别启动 vl-a{10,11}-s1-resume1-node-r14，capture.py node "$C"，A11 节点准入 rc=0。

- 15:07:16 A10 四组均写出 invariant 且四端口监听成功。15:07:22–52 A11 capture.py ready "$C" rc=0。另行只读检查 4 个端点各服务 2 个 rank、对应物理卡顺序、跨机 transport_check、四组特征摘要、源码和设置一致，cluster_digest=7b5cf3dbcf50b1e312fddc5cc112e7cd3c22a33394955d35edf850f4ea23015c。15:07:56 A11 独立 vl-a11-s1-formal-resume1-r14 运行 python -u "$D/pipeline.py" formal --base "$B" --cluster "$C" --run formal-resume1 --resume "$B/formal/step-0013500"。两机日志 $R/logs/<tmux 名>.{log,rc}，新输出 U=$B/formal-resume1。
- 15:09 两机各 8 个 GPU 进程。resume-check.json passed=true，13500/864000，加载后张量摘要与上述断点一致。原 W&B 883e61c0 远端 running，SDK 与服务端均从 13764 作为已上传末步。rank0 尚在扫描历史时一次只读查询因 capture-provenance-rank0.json 未生成返回 1，15:09:52 文件齐全后原检查 rc=0，训练进程无异常。
- 15:10:47 恢复到 13506/864384。只读逐行复核 13501..13506 的 consumed_samples、learning_rate 和全部 metrics 与原日志严格相等，非有限值为零。13501 loss=2.26481581、grad_norm=0.28606656。CPU 预查确定性窗口（不改样本或调度）按 random.Random(42)、windows(882980,8,1,8) 和 local_slice 得到 schedule[13766]=110128..110135，64 个唯一源行，长度 73–1704，loss_mask 有效数 45–1536，连续监督对 44–1534，按 512 个锚点上限得 44–512 个锚点。未据此判定 CUDA 根因。
- 15:11–15:12 在本地 18ec945a9f 预查下阶段 CPU 环境。启用 VARLOOP_SF_ROOT、VARLOOP_HEADER_JSON、VARLOOP_TEMPLATE，/tmp/varloop-d2-01a28e82-venv/bin/python -B -m pytest -p no:cacheprovider -q --tb=short 对 test_serving_cpu.py、test_execution_cpu.py、test_pipeline_cpu.py 按此顺序两次 rc=1，各 48 passed、1 failed，test_real_cli_to_runtime_parser 加载 TorchDynamo 时重复注册 _inductor_test。常规 execution → pipeline → serving 顺序 49 passed、15.58s，train_anneal.py --cpu-contract rc=0。查到 serving 的 module 级 fixture 用 patch.dict 对 sys.modules 作全表恢复，可能删除进入 fixture 后延迟导入的原生算子模块。此为独立测试隔离问题，未改运行版本，待正式发布后处理。
- 15:16:29–15:17:49 A10 专用 vl-a10-s1-exclusion-audit-r14，用原检出 nice -n 19、CUDA_VISIBLE_DEVICES 为空、python -B 对 Stage 1 排除集做只读计数，rc=0。未调用 prepare、generate 或写候选池。排除原训练、验证、demo、重复用户、评测匹配和不合规长度后各域可用提示（按 768 截顶）为 math 768、code 609、reasoning 495、chat 768。仅说明验证候选基数，生成后仍须逐层逐片核验有效条数。15:18:12 到 13573/868672，73 个重放步的指标均与原始值精确相等。
- 15:38:10 到 13750/880000，恢复前 250 步与旧训练 metrics、步号、样本数、LR 逐项相等。validation-step-13750.json 两次解析后完整相等。峰值 A10 33903 MiB、A11 13179 MiB。15:37:55 服务端仍为 13764，一次过早的只读对照查询在本地尚未重放 13762 时按步索引，引发 KeyError，查询 rc=1，训练无异常，等待本地赶上后再查。
- 15:39:58 完整对照 13501–13766 的 266 个重放步，所有 consumed_samples、learning_rate、metrics 及周期验证完全一致。15:40:03 现场读到 step 13767/881088，loss=2.65690374、grad_norm=0.30210280，单步 5.739 秒。随后 step 13768 及以后正常，未见 CUDA 719。相同调度与输入未复现，暂归为偶发 CUDA 异常，无法仅据此确认硬件、驱动或特定内核为根因。未启动第二次重试。W&B 先用 scan_history 取 13762..13764，与本地重放逐步一致，之后 API 看到原 run 的 lastHistoryStep=13776，均 rc=0。
- 15:41:45 远端仍在更新历史时，按 13762..13776 查询看到部分旧记录重复，逐行对照返回 1。继续只读查询，旧 step 13500..13764 的重复值包含完全相同的 _timestamp、_runtime 和 loss，13765、13767 各一次，尚不能判定归档后情况。禁止修改线上历史或放宽逐步断言，需终态复查。
- 15:43:29 读到 13797/13797，epoch_cursor=1、step_in_epoch=0、consumed_samples=882980；末步实际新增 36 条。U/training.jsonl 297 行连续，所有数值有限，恢复段累计速率 9.41 条/秒，末步 loss=2.4264195、ce_loss=1.930956、acc=0.554709、accepted_draft_tokens=3.476439、grad_norm=0.415942、lr=0.0005。此前 266 个重合步全部精确匹配。此时仍在全量验证，未发布。

### Stage 1 训练完成，原版发布被 W&B 读取契约阻塞（2026-12-28，UTC+8）

- 15:45:48 训练和 vl-a11-s1-formal-resume1-r14 的 .rc 均为 0。outcome.json 给出 full_epoch=true、13797/882980、epochs_completed=1、step_in_epoch=0、stopped_by_signal=false、smoke=false。validation-step-13797.json 全量 878，loss=2.83447647、ce_loss=2.2645233、acc=0.493429、accepted_draft_tokens=2.9977236。U/exit-a11.json 的 8 卡峰值范围为 12817–13179 MiB。15:46:00 通过 pipeline.check_files 和 validate_completion，rc=0，step-0013797/model.pt SHA-256 为 36891e219054aff77b1054f0f0446cb332af9ecd52c8ab66c37cbf0f7c8ba879，权重张量 SHA-256 为 6bf5f213240924bf4c7f18aee4c7e42a2025cee265e333c3326d0af240e28b77。
- 线上 883e61c0 已 finished，初次 lastHistoryStep=13795，随后更新到 13797。确认 C/running 为空、服务属本次集群后 A10 执行 python -u "$D/capture.py" close "$C"。15:46:20 close rc=0，15:46:27 node rc=0，15:46:29 A10 八卡 0 MiB、0%、零计算进程，A11 0–4 MiB、0%、零计算进程。
- 15:47:07–49 A11 vl-a11-s1-resume1-publish-r14 执行 python -u "$D/pipeline.py" publish --base "$B" --cluster "$C" --gpus 0 --run formal-resume1，rc=1。退出点 pipeline.py:302 检查 row["_step"] == seen，真实原因是 W&B 0.31.3 scan_history(keys=["_step","train/lr","train/loss"], page_size=1000) 返回 step 0，两项 train 字段均为 null。线上第 0 步为 878 条验证，loss=12.58678627。另有范围跨越服务端历史文件与实时尾段时重复记录的问题。15:50:07 检查模型、staging、formal-reload、seed-checkpoints/varloop-epoch1 和 evidence/varloop-stage1-export.json 均不存在。SG/SF 均未更新。
- 只读取证。最早整表检查 rc=1，含尚未同步的最后两步。待线上末步 13797 后，use_cache=False 的完整扫描中，除纯验证行外共 14562 条、13797 个步号，13000..13764 各出现两次，无缺失，无指标差异。对照以 13760 为起点、13768 为开区间端点，page_size=4/8 分别返回 9/13 行，位置随页面边界改变。15:49:36 download_history_exports(require_complete_history=True) 返回 IncompleteRunHistoryError，rc=1。15:50:11 仅作诊断的历史快照导出 rc=0，contains_live_data=true，单个 Parquet 共 13765 行，覆盖 0..13764。未将这个快照用于发布。
- 15:49:45 A11 通过 SDK 不用缓存单独读取 0 并严格比对本地初始验证，再按原 run 的断点边界对 [1,13765)、[13765,13798) 两个不重叠区间分别调用 scan_history。共 13797 步，逐条步号、loss、LR 与本地完全一致，非有限值为零，无删除重复行、补行或改写服务端，rc=0。原版发布状态仍为失败。保持固定 SHA，后续须通过真实发布和重载才可放行 Stage 2。

### 固定版 · 独立历史和末步摘要复核（2026-12-28 15:52 +08）

- 崩溃和恢复记录提交 d9e6a6ba6746a6886609afc0ca88aace3117a4bf。首次 push 由于本地 zsh 解析 refspec 变量时把 :r 当作修饰符，rc=1，未更新远端。改用带花括号的完整 SHA 参数重推，git push origin "${ref}:refs/heads/loopspec-test" 和 git ls-remote origin refs/heads/loopspec-test 均 rc=0，远端分支头与该提交一致。训练检出没有 pull。
- 15:51:20 W&B 已 finished/13797，复跑默认查询仍因 step 0 和跨段重复导致严格检查无法通过。原始发布仍为 rc=1。15:51:58–15:52:15 专用 A11 tmux vl-a11-s1-resume1-history-audit-r14 完成独立 CPU 复核，日志 $R/logs/vl-a11-s1-resume1-history-audit-r14.log、rc=0。读取同一 W&B run 的 step 0 验证、训练段 [1,13765) 和 [13765,13798) 及 step 13797 全量验证。训练查询 use_cache=False、page_size=1000，原样逐条检查顺序和有限性、与 F/U 两份日志中的 LR、loss 逐值相等，末步验证样本数、full、acc、loss、ce_loss、accepted_draft_tokens 完全匹配。13797 行 [step,loss,lr] 紧凑 JSONL 的 SHA-256 为 f99efd6dae32739c8949af1feaa12bd47f77b0ce0b8c39a4517cb9cba027f8d7。末步 complete.json SHA-256 7f0c8182f60a6031bc085a32ee7f0495a590d1123c5182409a0b4e56c4de9fe3，全量验证文件 SHA-256 4f05663566e8d2c8e70d7135cdbe39b41e5a6e60cdb05c0b37b3936909446d32，原 step-0013500/complete.json 和 formal-gates.json 摘要未变。
- 这份独立审计仅用于定位接口差异，不替代 pipeline.py publish。两仓固定不变，等待确认独立发布工具的检出边界。未创建任何正式导出、种子或 Stage 2 数据，未修改训练与 W&B 历史。原定时巡检未继承本地工作区，已暂停；本次所有操作均实地通过持久连接完成。

### 固定版 · W&B 完整归档后复查（2026-12-28 15:53 +08）

- 15:53:08 线上 883e61c0 的旧记录重复已消失，默认 scan_history 共 13798 行、13798 个不同步号、无缺失或重复。按原版从 1 开始的断言仍因首行 step 0 失败，检查 rc=1。第 0 步两项训练值确为空，系纯验证。未改线上数据或尝试删除此行。
- 15:53:33–45 A11 CPU 专用 vl-a11-s1-resume1-full-history-r14，rc=0。先断言 finished、lastHistoryStep=13797，单验 step 0 的样本数、初始 loss 和训练字段为空，再用 scan_history(keys=["_step","train/lr","train/loss"], min_step=1, page_size=1000, use_cache=False) 一次顺序读取，13797 个优化器步与本地两份日志逐条相等。另行 download_history_exports(require_complete_history=True) 到 $R/evidence/history-r14-final，contains_live_data=false。完整 Parquet 单文件 13798 行，0..13797，逐条拒绝重复后与本地 13797 个训练步及第 0 步空训练值完全匹配。前述末页重复是合并实时段期间的查询现象，已消失。
- 固定版原命令无法区分初始验证和训练行，唯一剩余的接口问题是 pipeline.py:298–302 默认扫描从第 0 步开始。原检出仍钉住，未放宽门禁。建议独立发布入口严格单验初始验证，并从第 1 步顺序查验全部优化器步，保留原发布的全部检查和真实重载。须获准使用独立发布工具边界才执行。

## 17/∞ · 发布校验、独立入口和测试隔离的修改前六项计划（2026-12-28 16:01 +08）

1. 目的。保留此前 1–10 和 11–16 轮记录。严格区分 W&B 的初始全量验证行与 13797 个优化步，允许以本轮独立工具发布固定 Stage 1，消除 serving 单测回滚整个模块表引起的 Torch 重复注册。
2. 步骤。先从 run 或 history_runs[0] 读取 validation-step-0.json 并对照线上唯一 step 0，再顺序核验 1..N、末步学习率和 finished。仅在 publish 的受限上下文中接受独立工具目录，校验工具和运行时两套来源、所有节点出口与训练链条，重载复用运行时 PYTHONPATH，导出证据追加 publisher_sglang_sha。使用 pytest 的逐项模块替换，补充正反例。先本地验证，push 后 A11 新建工具检出，Stage 1 全部产物验证前不更新训练检出。
3. 范围。仅本目录 pipeline.py、common.py、test_pipeline_cpu.py、test_serving_cpu.py、record.md。不改 python/sglang、train_anneal.py、SpecForge、原始数据与断点。入口目录 /homes/ruoxi07/repo/sglang-20261226-varloop-publish-r17。D2_REPO 固定 27449088c830976e328e4af2352e2be7f5e793a0，D2_SPEC 固定 80b4ffba152e52a64443240e8a666548e28dffb5。
4. 成功标准。两种 pytest 顺序均全过，无跳过。拒绝缺失、重复、非有限、初始验证不符、末步 LR 错误和不合规独立入口。导出证据、源 SHA、候选文件、正式模型、只读种子、独立摘要和六个真实重载用例全部核实后，才准入 Stage 2。
5. 风险。线上历史尚未归档、初始验证字段缺失、来源漂移、服务从工具路径导入、GPU 被占用、NFS 部分产物或后续轨迹分片候选耗尽。保留全部校验，任何异常停止相关阶段，不越过门禁或覆盖已有目录。仅使用通过本对话 X5 跳板连接的 A10/A11。
6. 验证。先运行 ruff check、ruff format --check、git diff --check、带真实模板/模型头和固定 SpecForge 的 python -B -m pytest 两种顺序及 train_anneal.py --cpu-contract。原训练环境在 A11 独立 tmux 运行新工具的 pipeline.py publish --base "$B" --cluster "$C" --gpus 0 --run formal-resume1。验证通过后在干净训练检出 git pull --ff-only origin loopspec-test，A11 重做双顺序与 CPU 契约。按 RUNBOOK 复核候选池、16 个独立 tmux 的 48 份轨迹、分层数量和去污染、双份 native、真实种子 smoke、gate、formal、发布及同卡配对，逐项记录实际 rc 和证据。

### 17/∞ 本地候选验证

- 本地固定 SpecForge 80b4ffba15，使用真实 chat_template.jinja 与 safetensors 几何头缓存。Ruff 首次整理提示测试中的 dict 构造风格（rc=1），完成同一候选的纯格式整理后，`uvx --offline ruff check`、`ruff format --check`（4 个脚本）、`git diff --check` 均 rc=0。
- `python -B -m pytest -p no:cacheprovider -q --tb=short` 依次传入 test_serving_cpu.py、test_execution_cpu.py、test_pipeline_cpu.py，63 passed，16.03 s。再按 execution、pipeline、serving 顺序独立运行，63 passed，15.20 s。两次均 rc=0，0 skip。`python -B train_anneal.py --cpu-contract` rc=0，GBS=64。
- 发布前只读核实 formal-resume1/recipe.json 的 history_runs[0] 指向 formal，plan、ready、formal-gates、exit-a11 的 source 与 recipe 一致。下一步在 A11 的独立工具目录执行发布，正式重载和独立摘要核验前保持训练检出不动。

### 17/∞ · Stage 1 正式发布与独立复核，2026-12-28 +08

- 代码提交 `489690548da6fdadf3912bc08e9acc640fffc9de`，仅限六项计划所列 5 个文件。向 origin 推送 HEAD:refs/heads/loopspec-test、git ls-remote 核实均 rc=0。16:07:44–16:08:18 A11 的 vl-a11-s1-tool-r17 执行 git clone --no-tags --single-branch --branch loopspec-test --depth=1 至 /homes/ruoxi07/repo/sglang-20261226-varloop-publish-r17，分支、SHA、干净工作区检查 rc=0。经 X5 保活终端访问 A10/A11，实测 16 卡均 0–4 MiB、0%、无计算进程，/homes 5.1T 可用。
- 16:08:24–16:12:42 A11 专用 vl-a11-s1-publish-r17 在原训练检出加载 env.sh，以独立检出的 `python -u "$PD/pipeline.py" publish --base "$B" --cluster "$C" --gpus 0 --run formal-resume1` 完成发布，rc=0。B=$R/checkpoints/varloop-s1-r14，C=$R/clusters/s1-formal-resume1-r14。原崩溃现场及恢复产物保留。13,797 步、882,980 样本、全量验证 878，loss 2.83447647、CE 2.26452327、acc 0.49342901、accepted_draft_tokens 2.99772358。[W&B 883e61c0](https://forge.coreweave.com/wandb/529513043-tsinghua-university/varloop-dflash2/runs/883e61c0) finished，初始验证和 1..13797 步完整性均通过，末步 LR 0.0005。
- 实际重载服务 PID 1974937 的 cwd、D2_REPO、PYTHONPATH 均指向训练版 27449088c8 和 SpecForge 80b4ffba15。A11 GPU 0 UUID GPU-7ec706d4-ff8b-5a41-ae89-0ea2488746de。$B/formal-reload/reload.json passed=true。R3 的 31、1025、2049 输入长度分别得到 greedy/sampling 验证次数 9/19、18/27、28/27，target/draft verify CUDA Graph 与 folded selector 均出现，服务 completed=true、timed_out=false、rc=0。
- 16:12:44–16:13:43 A11 专用 vl-a11-s1-proof-r17 使用冻结训练环境回读 `pipeline.check_files`、`common.hashes`、`provenance` 及重载和 W&B 证据，rc=0。正式 /homes/ruoxi07/models/TML-d24-varloop-research-DFlash2 共 6 文件，无 mask_embedding.pt。model.safetensors 的 SHA-256 为 `84ce990d7a47fd873f39288c3aaf43c2c7857083df06c79d076dea2fb3ee6180`。$R/seed-checkpoints/varloop-epoch1 的 20 个文件均 0400，与 step-0013797 和独立 .sha256.json 逐一相同。model.pt 为 `36891e219054aff77b1054f0f0446cb332af9ecd52c8ab66c37cbf0f7c8ba879`，complete.json 为 `7f0c8182f60a6031bc085a32ee7f0495a590d1123c5182409a0b4e56c4de9fe3`，varloop-epoch1.sha256.json 为 `8b87c894337d045aa8ad7d7c1ed03a969d0fbff42bd68460561bdd6439ed9a6f`。$R/evidence/varloop-stage1-export.json 为 `5a4192d9d30ad315ae369595d4e41e7d304d5d2c4bf6d33b8f68e76220fe8728`，publisher_sglang_sha 与 17/∞ 完整提交一致。
- 证据复核通过后才在 A11 执行 `git pull --ff-only origin loopspec-test`。16:13:52 vl-a11-s2-sync-r17 退出 rc=0，NFS 独立训练检出快进到 489690548d，确认干净并核实 419f7d0bb7、9f1c406d18、18ec945a9f 均为祖先。SpecForge 保持 80b4ffba15。
- 16:13:59–16:15:36 A11 的 vl-a11-s2-cpu-r17 只读提取真实 safetensors 中 822 个 model.llm 张量的几何信息并提供原生模板和固定 SpecForge。训练环境 `python -B -m pytest -p no:cacheprovider -c /dev/null --confcutdir="$D" -q --tb=short` 先 serving → execution → pipeline，63 passed / 42.74 s，再 execution → pipeline → serving，63 passed / 41.07 s。均无跳过。`python -B "$D/train_anneal.py" --cpu-contract` 通过 GBS=64，工作区干净，全程 rc=0。A10 复核共享路径和两仓 SHA 相同。下一步按固定 489690548d 构建 Stage 2 候选池并复核分层和泄露，之后再准入两机 16 个独立任务。后续仅文档提交不拉入运行目录。

### Stage 2 轨迹准入与启动 · 2026-12-28 +08，沿用 17/∞

- Stage 1 归档提交 `81c86b0fa30034a37f335a94d0589280957c28fa` 已推送并经 git ls-remote 验证，rc=0。运行版继续锁定 SGLang 489690548d 和 SpecForge 80b4ffba15，不拉入文档提交。16:16:01–16:20:37 A11 专用 vl-a11-s2-prepare-r17 执行 `python -u "$D/rollout.py" prepare`，rc=0。复核第一阶段 train 882980 条、541026510 token，val 878 条、657260 token，mask_conflicts 均 0。候选清单 $R/prompts/varloop/manifest.json SHA-256 `50abd811139457847198fa216520cf48f63264cd3db9ac928fa10c250c687680`。
- A11 专用 vl-a11-s2-pool-audit-r17 等 prepare 正常退出后调用 verify_pool，回读 6 份来源 Parquet 与 demo 摘要、全部候选 ID、用户组、旧验证集隔离、训练来源约束、评测匹配和逐片配额。16:22:01 rc=0，共 276816 条独立候选，无 ID 重复或组交叉、demo/评测命中。按 math、code、reasoning、chat 排列，训练候选 90000 / 60000 / 49176 / 75000，验证候选 768 / 609 / 495 / 768。最小候选/目标比例为训练 1.965、验证 1.5。此项只描述候选容量，输出还须通过截断、特殊 token、答案、重复及防泄漏筛查。
- 16:21:35–38 现场核实两机空闲，0–4 MiB、0%、无 compute app，pmon 无活动记录。/homes 可用 5.1T，/dev/shm 为 989G / 850G。16:22:11–13 启动两机各 8 个专用 tmux，启动命令均 rc=0。会话名 `vl-a10-s2-rollout-{0..7}-r17`、`vl-a11-s2-rollout-{8..15}-r17`，日志 $R/logs/<会话名>.{log,rc}。每片按 R3、R4、R5 顺序执行 `python -u "$D/rollout.py" generate --depth "$r" --shard "$shard" --gpus "$i" --storage bf16`，首个非零返回立即保留退出码。16:23:02 回读 16 份 hardware.json、command.json 和准入记录，逐项核对 host、卡号、16 个不同 UUID、版本、目标、BF16、TP1、Triton 与确定性推理配置，rc=0。
- 16:25:28 回读 16/16 份 server/service.log 均有 target decode CUDA Graph、ready 和 HTTP 200，未发现 Traceback。16:25:49 对当时已落盘的 43 条完整记录交叉检查，ID 唯一、采样种子等于 10000000 + ID、均为 stop 并保留 thinking，token 界限、BOS、停止 ID、mask 通过，均长 172.7。16:25:57–59 nvidia-smi 在 A10、A11 各观察到 8 个计算进程，16/16 张 A100 采样时利用率均 100%，显存分别为 72964–73190、72986–73118 MiB。该瞬时值不代表平均吞吐。此时仅在执行 R3 生成，0/48 份 complete.json，未开训练。后续等待 48 份完整证据后方可 build，任一片不足均不放行。

### Stage 2 · R3 代码验证候选耗尽，2026-12-28 17:01 +08（沿用 17/∞）

- 生成启动记录提交 e7bbfde15f2afc04847095fe69d563b8c818d769 已推送并用 git ls-remote 核实，rc=0。16:27 两机各有 CPU 专用 vl-a{10,11}-s2-join-build-r17，通过 tail --pid 等待本机八个专用会话退出。汇合要求原有 16 份 rc 全为 0、48 份 complete.json 齐全、版本及摘要匹配，才可互斥执行 rollout.py build。因下述非零返回，已不具备放行条件。未构建缓存，未启动 Stage 2 训练。
- 17:00:25 A10 GPU 2 的 vl-a10-s2-rollout-2-r17 退出 rc=1。$R/logs/vl-a10-s2-rollout-2-r17.log 中 rollout.py:400 抛出 `Exhausted val-code-r3-02, 2 missing, Counter({'short_or_truncated': 11, 'eval': 4})`。R3 分给该片 23 个代码验证候选，8 个合格，目标为 10。$R/trajectories/r3-02/server/exit.json 显示服务 PID 3267747 退出 rc=0，completed=false、timed_out=false。外层失败属于固定分片候选不足，未观察到 CUDA 异常。该会话按序停止，不运行此片 R4/R5。没有 complete.json。保留现场，未改写、拼接、重试或降门槛。
- 失败片 val-math-r3-02.jsonl 的 10 条记录 SHA-256 为 `51a2f5413d74972bf35816afb57539b456e8982d8ceb0f4567882a8ef4420d68`。val-code-r3-02.jsonl 的 8 条记录 SHA-256 为 `6ab434eb982e76de88acdc8b2e15acc7db85f90f2d74f6bd4b4803c9a29e8c59`，候选序号从 1 起为 1、2、3、13、14、15、18、22。
- 17:01:17–46 A11 用只读 python -B 对照 rollout.candidates、采样种子、已完成子任务的日志摘要和拒绝计数，rc=0。R3 代码验证共 366 个候选，配额 154。当时完成该域的 14 片合计尝试 239 条，合格 134、过短或截断 82、命中评测 23。由最后一条被接受的候选位置和拒绝计数核实这 14 片剩余 81 条从未使用的同域同深度候选（按排序 ID 列表 JSON 的 SHA-256 为 `cb0a80d270de1506719157080e7185cb1f3f0c9f2c8ae36727dd451faa881741`）。这些候选尚未生成，无法保证合格率。17:01:27 已落盘 522 条（含失败片部分结果），0/48 份完成证据。A10 剩 7 卡、A11 8 卡运行，GPU 2 已释放。
- 现有 rollout.py:345–355 固定归属，:364 拒绝覆盖，:400–402 候选用尽即停止，:466、:489 在构建时按原归属复验。仅改数据或手工挪用其他片会破坏证据。第 17/∞ 轮的 5 文件范围未含 rollout.py，已请求额外授权。在此之前不更改运行检出、源清单或已有轨迹，不启动第 18 轮。

### 18/∞ 六项计划 · 2026-12-28 17:32 +08

1. 目的。解决固定小片局部耗尽但同一 split、domain、R 的其他已完成片仍有未用候选的问题，恢复 A10 GPU 2。保留 17/∞ 运行证据、原配额、采样和防泄漏规则。
2. 步骤。以独立工具检出的 generate/build 作用域绑定固定运行时与 SpecForge。逐块原子写元数据，核实旧片的关闭证据、摘要、计数和候选顺序。只有主候选全部用完仍缺额才排他认领已完成片的未用尾部。成功与拒收分开审计，构建重算分配、认领和全部行的归属。归档失败目录，再从 GPU 2 重跑 R3→4→5，其余 15 个进程保持不动。
3. 范围。仅本目录 common.py、rollout.py、test_execution_cpu.py、record.md。独立工具 /homes/ruoxi07/repo/sglang-20261226-varloop-rollout-r18。D2_REPO 固定 489690548da6fdadf3912bc08e9acc640fffc9de，D2_SPEC 固定 80b4ffba152e52a64443240e8a666548e28dffb5，绝不拉取或改写运行目录。
4. 成功标准。新旧片证据可独立验证，不借用仍在写入或已尝试的 ID，同一候选最多一个接收片认领，全局不足报错。R3 第 2 片 val-code 10 条并进入 train。48 份完成证据才可 build，保持 101024 条及逐域、逐深度、逐片配额，原版 verify_data(2) 通过。
5. 风险。NFS 可见性延迟、未闭合日志、并发和拒收重用、进程中断遗留认领、工具与训练源码混用、其他小片再次耗尽。仅凭已关闭证据和独占认领放行，有界等候，保留异常现场和所有硬门禁。旧 join-build 已因原 rc=1 失去准入条件，禁止改写其证据。
6. 验证。先在本地用 ruff、git diff --check、真实模板和头文件配合固定 SpecForge 的两种顺序 pytest、train_anneal.py --cpu-contract。仅按文件清单提交并推送 loopspec-test 后，经 X5 在 A11 独立干净克隆重做双顺序和契约，0 skip。现场复核 SHA、A10 GPU 2 和专用 tmux、原失败产物哈希后只读归档。实测恢复、审计 donor 与认领以及 GPU 利用率。后续按 RUNBOOK 过 build、原版校验、native、两机 smoke、gate、formal、publish 与 paired。
- 旧终端句柄已失效，重建本会话保活 X5 28497，经同一主连接到 A10 93421 和 A11 44992。17:32 两机固定版本正确，A10 GPU 2 为 0 MiB / 0%，其余 15 卡均 100%，/homes 可用 5.1T。

### 18/∞ 本地验证

- `uvx --offline ruff format --check`、`uvx --offline ruff check`（3 个 Python 文件）、`git diff --check` 均 rc=0。固定 80b4ffba15、原生模板和 822 张量几何头，`python -B -m pytest -p no:cacheprovider -q --tb=short` 按 serving、execution、pipeline 和 execution、pipeline、serving 顺序各 77 passed（16.00 s、15.25 s），均 0 skip、rc=0。`python -B train_anneal.py --cpu-contract` rc=0，GBS=64。
- 覆盖独立入口隔离、普通主片、旧版日志关闭条件与 complete、原子元数据、并发排他、拒收保留、全局不足、构建时拒绝未声明、未耗尽、重复、其他深度、已使用和无认领等情况。下一步以推送提交建立独立工具检出，在 A11 复测并以真实旧版 donor 验证可用尾部，然后恢复 A10 第 2 片。

### 18/∞ · 工具检出、旧片复验与恢复准入

- 本轮 4 文件提交 `e9f05d258c9e414be809a50fa3587ecbed4ba744`，`git push origin HEAD:refs/heads/loopspec-test` 和 `git ls-remote --heads origin refs/heads/loopspec-test` 均 rc=0。17:38:23–17:40:41 A11 专用 vl-a11-s2-tool-cpu-r18 在固定检出加载 env.sh，用 `git clone --quiet --no-tags --single-branch --branch loopspec-test --depth=1` 建立独立工具检出并复核 HEAD、分支和干净状态。提供原生模板、真实 822 个模型头、固定 SpecForge，`python -B -m pytest -p no:cacheprovider -c /dev/null --confcutdir="$R18" -q --tb=short` 两种顺序均 77 passed、0 skipped（45.88 s、45.90 s）。原版和工具版 train_anneal.py 的 cmp 通过，原版 `--cpu-contract` 通过。总 rc=0。
- 17:39:09–29 A11 的 vl-a11-s2-donor-check-r18 通过 rollout_scope 和 verify_pool，核实 489690548d、80b4ffba15、e9f05d258c、原生导入路径和候选清单，拒绝独立 prepare、pipeline publish/formal。对 15 个活跃 R3 的 val-code 使用 closed_entry 和 verify_block，只读交叉核对关闭标记、日志、SHA、行数、种子和接受序号，确认互不重叠的未使用尾部 83 条（上次只有 14 片完成）。rc=0。未对供给片写入或发信号。
- 额外本地临时 CPU 数据兼容性检查。首次命令误从 rollout 取 BOS，输入准备 rc=1。改用 common.BOS 后复跑，实验源码及测试未改。模拟三深度 48 片，包含旧版证据和强制耗尽的新版接收片。新版 build 与从 git show 489690548d 读取的原版 verify_data(2) 均通过，100000/1024、mask_conflicts=0，工具 SHA 匹配，rc=0。合成数据在临时目录内销毁，不作为真实生成或训练证据。
- 17:40:32 A10 GPU 2 空闲（0 MiB、0%、无计算进程，pmon 空），其他 7 卡均 100%，可用内存 1.9 TiB、/homes 5.1T。确认旧会话已退出 rc=1、无 complete.json、目录无符号链接。将 $R/trajectories/r3-02 以 mv -nT 归档至 $R/trajectories/failed/r3-02-r17，移除写权限，迁移前后各 7 项 SHA-256 全部核实，rc=0。

```text
e8d13413805d631d04e2a158857f7e5005159536aec38b7ae0981e840033c3b6  ./server/admit-2/preflight.json
4fe132acf5d61dade4990d27f724956ad4e625d1b050695adf32f72e774d32dd  ./server/command.json
586f90d9f5eacb8cce976cae27a7656fdaf42536e966f4bdfd1eb823ef5ff20f  ./server/exit.json
323d2f6ed53eba67511fcfb733a664575da228976127d8994c2985453131d5f8  ./server/hardware.json
5803b8e2c02ba53a48edcb6721750e275f0db5454470306ce2c6cfbeefdd1c66  ./server/service.log
6ab434eb982e76de88acdc8b2e15acc7db85f90f2d74f6bd4b4803c9a29e8c59  ./val-code-r3-02.jsonl
51a2f5413d74972bf35816afb57539b456e8982d8ceb0f4567882a8ef4420d68  ./val-math-r3-02.jsonl
```

- 17:41:08 A10 在 GPU 2 独立 tmux vl-a10-s2-rollout-2-r18 启动，启动 rc=0。cwd 和 D2_REPO 仍为 /homes/ruoxi07/repo/sglang-20261226-varloop-d2，R18 为独立工具实验目录。按 R3→4→5 执行 `python -u "$R18/rollout.py" generate --depth "$r" --shard 2 --gpus 2 --storage bf16`，保留首个失败码。日志 $R/logs/vl-a10-s2-rollout-2-r18.{log,rc}，启动状态不代表完成。

- 从恢复服务子进程 PID 3397304 核实 cwd、D2_REPO 均为固定 489690548d 运行目录，PYTHONPATH 为 SpecForge-varloop-test 和该运行目录下 python。GPU 2 物理 UUID 为 GPU-7d4b6573-1ea1-7389-a083-e9eb003347cd。17:43:02 完成 R3 target decode CUDA Graph，B=1/2/4/8/16，17:43:05 ready。17:44:32 回读最早 2 行与旧片逐字段一致。17:44:48–49 nvidia-smi 两机各 8 个计算进程，16 张卡采样时利用率均 100%，A10 GPU 2 显存 73080 MiB，A10 范围 73642–75168 MiB（其余 7 卡），A11 73738–74632 MiB。没有向原有服务发送信号，未拉取任何运行中检出。
- 启动专用等待会话 vl-a10-s2-follow-r18 和 vl-a11-s2-follow-r18，tmux 启动 rc=0，各记录 8 个现有 worker 的 pane PID，使用 tail --pid 等待退出。只允许原 R17 的 R4/R5 在明确的局部 val 耗尽、服务正常关闭且设备再次空闲时，核实并只读归档对应失败目录，使用 R18 从失败深度续跑。原日志及 rc 不覆盖。其他错误不重试。两机分别收齐本机成功返回和 24 份证据才写出 .finished，两机均齐、48 份证据、版本、候选摘要和互斥目录检查通过后执行 R18 build 与原生 verify_data(2)。这些是待执行的条件，当前未构建真实训练集。

### 18/∞ · R3 局部耗尽恢复及 64 个验证子任务实测（2026-12-28 +08）

- 上次归档 340b122f222ab59427dbc216458c3e098a3e7c98。18:03 原 X5 连接及复用通道因 Broken pipe 退出 255，原代理端点拒绝连接，间隔后重试仍 rc=255。验证现有主机密钥后，使用本地可达路由重建 X5 保活连接并仅经 X5 恢复双机通道，未修改 SSH 配置。18:06 核对 16 个 worker 的 pane PID 均未变，采样时利用率均为 100%。这是本地连接中断，远端 tmux 未中断。
- 17:49:01 恢复片 val-math 10/10、消耗 11 个主候选，文件摘要与只读原件相同。18:26:52 val-code 10/10，新文件前 8 条与原件逐字段相同。val-code-r3-02.exhausted.json 显示主候选 23/23、缺 2，过短或截断 11、评测匹配 4。第 0 片已闭合，旧日志与文件 SHA-256 为 5525b93143842b41188381a8948812d37a8491d39d81d5c56dfb447dd9e84086，实际消耗前 13/23。第 2 片只从该尾部认领第 14、15 个候选 ID 72875、349492，均来自 val-code R3 且均通过。primary_exhausted=true，spillover_rejected 为空。18:27 A10 用 python -B 复算 candidates、closed_entry、verify_block 与认领，rc=0。
- val-code-r3-02.jsonl SHA-256 为 7b7a27d4369f5b16c98013047928c803ab0a46922cf1a33872e92f35884de87a，.meta.json 为 3686606bb122697b6246fa2046a91a4c35c7e930959c26afd5a3126370a08b47。trajectories/spillover-claims/val-code-r3/ 下 72875.json 和 349492.json 分别为 4e6dafe78ae21a46ab5b15dd8d2892d870d8806ea18d7285837b006a8d8f15d7、4ef77c81e0638d393a99371d43d103b218896c78e5202632c5ec4a3df585155d。
- 18:30:48 val-reasoning 10/10、零拒收，18:37:41 val-chat 10/10、1 条过短或截断。第 2 片 40 条验证样本均含 thinking。18:40:00–31 A11 独立 CPU 会话 vl-a11-s2-val-all-r18 以 python -B 只读核验 verify_pool、closed_entry、audit_family、原生模板、采样种子、quality、七集泄漏、用户组和 Stage 1 两侧隔离，rc=0。64 个已关闭子任务共 614 条，math/code/reasoning/chat 为 154/154/153/153，跨片仅上述两条。此前 vl-a11-s2-val-code-r18 单域复核 154 条亦 rc=0。此处依据关闭证据逐块复验，未写入或替代任何 complete.json。

- 18:37:41 开始 train-math-r3-02。18:44:04 首批已写出 15 条，18:44:09 观察到新一批 16 路 Graph 解码。18:44:10–41 A11 独立 CPU 会话 vl-a11-s2-train-audit-02-r18 使用 python -B，验证首批 15 条均属该片原始训练候选，逐条重渲染并核对种子、旧训练归属、旧验证排除、用户组、去污染、有效终止、无 MASK 及 quality，rc=0。首个 ID 771485，输出共 7276 token，含 thinking 15/15，均在 200010 停止。
- 18:44:09 全部训练轨迹已写 3633 条，0/48 份完整证据。18:44:11–12 两机各 8 个计算进程，16 张卡采样利用率均 100%，不可纠正 volatile ECC 均为 0。A10 显存 73652–75200 MiB，GPU 2 为 75200 MiB，A11 显存 73738–74632 MiB。18:40 复核 16 个 tmux pane PID 不变，原 15 个运行片未受干扰。18:41 三份共享检出均干净，按运行时、SpecForge、工具顺序为 489690548d、80b4ffba15、e9f05d258c。下一步等待后续深度与完整生成证据，只有全部通过才可进入正式数据构建和训练门禁。

### 18/∞ · 固定检出的后续运行安排（2026-12-28 18:48 +08）

- 上次归档 14df78ebc88d1e765c1846d474cc8b8eb2f28e03 已由 git ls-remote 验证。沿用本轮计划和 RUNBOOK，仅执行一次性 tmux 命令，未写入远端源码或脚本。两机先核查凭据存在性、精确 PYTHONPATH、旧审计返回值和新路径未使用，rc=0。命令以 bash -n 和 python -B 的 ast.parse 核验，本地与两端摘要一致，rc=0。
- 18:47:08–09 创建 vl-a10-s2-chain-r18、vl-a11-s2-chain-r18，启动 rc=0。日志和中间返回码均在 $R/logs/ 对应名称下。两个会话仅以 CPU 等待本机 follow PID 3402004 / 2058602 退出，未设置 GPU 准入。首次检查时日志路径覆盖了只读查询中的 PID 变量，查询 rc=1。分开变量复查 rc=0，两个等待会话的命令正文 SHA-256 分别为 dc7518e8b2cf004ea7c9f886c040bc556dd12366923c484d5e2f0ff04e4adcdc 和 b0078855ee4ba01437e8629a61dcc959318827050a5b3ecaf319a2ee02cecd0c，未创建 Stage 2 检查点目录。
- 触发条件为两份 follow 的退出码均为 0、各自 .finished、48 份完整证据、唯一 build、数据清单和固定源码检查。两端重做 CPU 契约及空闲检查。A11 通过原始 489690548d 再次核验 verify_data(2)、48 片与清单逐项相等、100000/1024、60000/20000/20000 与 614/205/205、零 MASK、Stage 1 种子和导出摘要。任何错误均停止后续准入。等待 follow 的单次上限 14 天。原版 R4/R5 仅在匹配已知错误时由 follow 接管，其他故障须保留现场并另查。
- 后续命令只从固定运行目录执行。B=$R/checkpoints/varloop-s2-r18，C=$R/clusters/s2-{smoke,formal}-r18。capture.py create --stage 2 --mode split --storage bf16，pipeline.py prepare --chunk 64。A10 GPU 0 和 A11 GPU 0/1 并行 evaluate.py native，复核两份 report.json 和全部 22 个服务。各阶段通过 capture.py node 与 ready 校验 R3/4/5 后，A10 4×TP2、A11 8 rank。按 smoke、close、gate、新建正式集群、formal、close、publish 顺序推进，阶段一真实种子、exact resume、显存、W&B online、末步两套验证及重载门禁均保留。发布通过才允许 A10 GPU 0 物理 UUID GPU-28724466-676c-013c-747a-ae88ed3f11ec 执行 evaluate.py paired。已安排后续命令，不代表这些阶段已执行或通过。
- 18:47:39–42 两机各 8 张卡 100%，16 个工作会话原 PID 与各自的等待目标一致。GPU 2 训练轨迹 18 条，全机共写出 3787 条训练轨迹，614 条验证轨迹，/homes 可用 5.1T。0/48 份完整证据，仍在生成 R3，尚未开始 Stage 2 优化器训练。
