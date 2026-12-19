# 2026-12-19 Dory Loop=4

## 身份与预算

- 任务 2026-12-19-dory-loop4，DoryForCausalLM 原生 AR、LoopSpec、LCS 和 A13 配对主表。跨阶段共 10 轮，初始 0/10。分支 loopspec-test，起点 05a6c85fe984a931eebbfc33f4b17ac64f7ec143，v0.5.22 基线 baa9befa381511cd4d56f83980951e5a45fffc6d，只读参考 loopspec 41aa710ed7c9ce908cffa03597be5d1df19d7b56。无正式分支许可。保留用户未跟踪的其他任务证据。
- 原 PTY 和 socket 均已失效，13:00 北京时间重建 X5 ruoxi PTY 71086，shell 56510，master 44525，~/.ssh/ls-01a26ffa-dory-X5。经同一 master 的 -W 通道进入 ruoxi07 的 A10 PTY 82373、A13 7837、A11 36853，控制路径同前缀、后缀为主机名，登录来源 18.25.6.221。A10 8 卡均忙。13:04 A11 八张 A100-SXM4-80GB 空闲，优先用于验收。用户指定主表仅用 A13，GPU 0 初查 610 MiB 有进程，永久排除，1–7 基线 9–11 MiB。共享 s1-ib:/data_raid5/NFS/home。原检出 /homes/ruoxi07/repo/sglang-fg-01a26ffa-gr-report 核对分支、HEAD。
- 新检出 $REPO=/homes/ruoxi07/repo/sglang-01a26ffa-dory，日志 $ROOT=/homes/ruoxi07/experiments/loopspec/2026-12-19-dory-loop4，$PY=/homes/ruoxi07/experiments/loopspec/2026-12-04-ouro-dflash2-b8-full/venv/bin/python，$PAPER=/homes/ruoxi07/local/lcs/data_for_paper。

## Phase 0 独立复核

完整阅读 docs/2026-12-19-dory-sglang-support-plan.md。以下是源码与现场文件证据，性能尚待实测。

- $M=/homes/ruoxi07/models/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16。config.json、generation_config.json、chat_template.jinja 摘要分别为 d2d086f5949598a043a00d70e2c28c45305bca7703682de3e4f990a7fd3279a4、55535fcf0e43be7b7968d51a4223182316000b2799c46d75037c23dcca2e467d、a0d00f1c12035773c95fe370ef27da2f29da3f8210be3cea5e9d19dcdd56a302。model.safetensors 实测 7950515472 字节，507 个 BF16 张量，SHA256 207483664dfef54c4c4438863260d3ba423bf3d6009b43fe84264b281e9fda23。真实字段 layer_types，全注意力出现在 6,14,…,70。16+40+16 交替物理层，16:4 GQA，维度 256。两套全维 NeoX RoPE，theta 为 10000 与 10000000。initializer_range=0.0177。默认两圈，原模板默认开启思考，generation 默认 p=0.95、k=0，EOS 2/11。实验显式改 p=0.7，k=0 只转换生成默认值。远端 Transformers 5.19.0 未注册 Dory，裸 AutoTokenizer 失败，需先注册本地配置。
- [vLLM #60149](https://github.com/vllm-project/vllm/pull/60149) 源码 876edc971507f602b18d1ec523c174a068cc02d7 对应原始权重。首轮 state=input_h，注入也执行，循环末再次归一化。每头 RoPE 后做 L2，Q 单边乘平方系数，输出 gate 前置于输出投影。suv 乘 sqrt(hidden_size)，门系数默认 hidden_size^(1/4)/std 后平方，残差率为 abs(alpha*0.05/std)，L2 的 eps 为 1e-6，词表缩放在 FP32。last_loop 的当前调用内各圈覆盖同一批新位置，旧前缀一直是上一次最终圈。整段 prefill 与分块 prefill 可能不同，验证按相同边界执行。
- [Transformers #50099](https://github.com/huggingface/transformers/pull/50099) d48a78353159d8fc8acc66505c72998a0827b191 合并层、重命名并把归一化移到 RoPE 前，不能把这套转换后的代码直接加载原始文件当作精确数值基线。[#50993](https://github.com/huggingface/transformers/pull/50993) c70289f722bf801b4dfddf613264fe41254c448a 以只读历史视图实现早期循环的语义。选择独立 PyTorch 读取原权重，按 vLLM 顺序验证。论文不作为数值或吞吐证据。
- [SGLang #50728](https://github.com/sgl-project/sglang/pull/50728) 1fcf828c88abad9fabd5a6c6c527a461b3bbfa92 仍开放，end_layer=num_kv_slots() 不适用。v0.5.22 的 cuda_graph_setup.py:78 是物理 PP 元数据的预填充检查。保留断言，实际 72 层与逻辑 KV 分开。layer_setup 的列表对齐必须略过 MLP 并同步过滤 companion，按层 ID 重排，不能向 96 再乘四。原仓库配置入口在 utils/hf_transformers/common.py 和 config.py。HF override 在构造后 setattr，派生布局动态计算。
- kv_cache_configurator 的 SWAKVPool 和 Timeline 分支互斥。使用标准全容量分页存储加逐层窗口，推测使用已有固定深度 Timeline，避免第二套淘汰映射。窗口含当前 token 共 1024，Triton extend 的距离上界为 1023，decode 使用 1024 个索引。per_loop 四圈 AR 为 8+80+8，last_loop 为 8+20+8。LoopSpec 的中间 post 需要四份。LCS 私有路径的实际入口是 SharedPagedTailAttention → private_mq_attention，原代码还限制 rows=1/9、dim=64/96。仅给 _ar_verify_row 和 _ar_verify_pair_stage1 加掩码不够，还须验证实际 GQA 前缀、私有尾部和 split 归并。

## 修改前计划

1. 目的。原生适配 Dory，验证四圈跨深度推测的正确性和实测收益。
2. 步骤。先通过 AR 全部验收，再接 LoopSpec 和 LCS，全部通过才签发主表。
3. 范围。configs/dory.py、utils/hf_transformers 配置入口、model_config.py、models/dory.py、layer_setup.py 和必要的 attention、推测调度接口、kernels/ops/attention/lcs_v2.py、本实验目录。原模型、官方仓库、LCSH 和旧归档均不改。
4. 标准。原始权重 507/507。验证 1/2/3/4 圈 × 两种缓存，短和超过 1024 的上下文含 decode，独立参考全词表 logits 记录最大绝对误差及 RMSE，BF16 容差 MaxAbs ≤ 2、RMSE ≤ 0.35，argmax 严格相同。五档 Full Decode 图实际回放与 eager 同 token。推测仅 4 圈 per_loop，拒绝 last_loop，Greedy 与同卡 AR 严格同 token 和停止，Sampling 接受/残差与统计检验 p≥0.001。验证回滚、深度、窗口与已有模型回归。
5. 风险。输入注入与 nGPT 舍入、错层、窗口边界、头维资源、拒绝回滚、图回退、显存与竞争。仅在空卡用隔离进程及保护，竞争只退出自己任务。
6. 验证。ruff、compileall、unittest、git diff --check，Git push/pull 仅 loopspec-test。单卡 native ModelRunner、独立 PyTorch、HTTP 服务、CUDA Graph 和 GPU 核测试。主表 A13 1–7，≤32 MiB、0%、无计算进程且 pmon 空，按 UUID 绑定三方法，七数据集双模式，15 整批+4 尾批共 114 方法分段，复用原口径预热、128 token，记录模板、ID、EOS、各时间、吞吐与接受计数，归档 $PAPER/<测试 SHA>/dory。

## 候选记录

### 1/10 Phase 1

修改前假设与范围见上。先实现原生 AR、配置与层元数据以及独立参考、设备保护和图/单测。推测入口等 AR 验收完成后再改。

本地 1/10 离线。ruff 默认样式初扫退出 1（含既有文件全量与 dict 语法提示）。仅新文件自动排版后 `uvx --offline ruff check --isolated --ignore SIM118`（safe_open 需要显式 keys）及全部修改文件 `--select E9,F` 退出 0，`python3 -m compileall -q`、`git diff --check` 退出 0。Transformers 5.12.1 本地 CPU `uv run --no-project --offline --with transformers python $D/test_dory.py -v` 4/4 通过。计划远端命令为 `$PY $D/test_dory.py -v` 和 `$PY -u $D/devices.py <index> <loops> <mode>`，独立目录 $ROOT/<HEAD>/phase1/<loops>-<mode>/<attempt>。

1/10 实机。e0ff3ad39658a6f775d6637ebcd217d188acc3a9，Git push/pull 0。A11 远端 4/4 CPU 退出 0，sglang.__file__=$REPO/python/sglang/__init__.py。A11 GPU 0 GPU-7ec706d4-ff8b-5a41-ae89-0ea2488746de，devices.py 0 4 per_loop 退出 1。权重加载 507/507，8192 槽位 K/V 各 1.50 GiB。B=16 捕获失败，models/dory.py:76 将带行间距的 QKV 视图合并 token 与 head。未出验收结论。

### 2/10 Phase 1

目的与步骤。只在 models/dory.py 的 DoryAttention 保留 token 维、拆分末维为 heads×dim，避免额外 contiguous 复制。逐头 L2 与由 RoPE 返回的视图必须保持布局，误合并会污染其他 token。重复第 1 轮离线和 A11 原命令，先四圈再全八配置。成功标准不变。

2/10 通过。提交 3f21ef5bcb53758c861ac58751b5a2232d09c900，重复 1/10 离线命令、git push/pull、A11 CPU 4/4 全部退出 0。设备命令同上，测试目录 $ROOT/3f21ef5bcb53758c861ac58751b5a2232d09c900/phase1/<配置>/<attempt>/，preflight.json、service.log、evidence.json、exit.json 和两份 logits PT。短长模板输入分别 31、1425 token，完整 prefill 加两个解码位置。每配置 507/507，EOS 2 和 11，默认 k=-1，模板逐字符匹配。Transformers 提示 tokenizer 正则检查警告，保留原文件与原分词规则，后续方法共用 token ID。全词表比较独立 PyTorch SDPA。每组图在短文本五档、长文本 B=1 分别两次 decode，不计 prefill。

| 配置 | A11 卡 | UUID | 逻辑 KV | 最大绝对误差 | 最大 RMSE | 参考命中 /6 | 图与 eager 最大差 | 图回放 | 退出码 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1-last_loop | 4 | GPU-4744fc85-f2c7-28cf-7122-b2eb49639b41 | 36 | 0.686214 | 0.118571 | 6 | 0.0 | 12 | 0 |
| 1-per_loop | 1 | GPU-a60cb678-4cad-2398-4792-51350e82fc83 | 36 | 0.686214 | 0.118571 | 6 | 0.0 | 12 | 0 |
| 2-last_loop | 5 | GPU-b05e21bb-50bb-3e8e-e8a5-3dba8e0bd24c | 36 | 0.777467 | 0.125971 | 6 | 0.0 | 12 | 0 |
| 2-per_loop | 2 | GPU-ad5d9cfb-e3d2-310e-1371-9a1666fcbdd9 | 56 | 0.768327 | 0.134722 | 6 | 0.0 | 12 | 0 |
| 3-last_loop | 6 | GPU-14379b9a-07a2-0406-94ca-368a777cd712 | 36 | 0.689663 | 0.119526 | 6 | 0.0 | 12 | 0 |
| 3-per_loop | 3 | GPU-5ee22192-4a69-c09b-7d2b-03ce1c64e608 | 76 | 0.671209 | 0.113575 | 6 | 0.0 | 12 | 0 |
| 4-last_loop | 7 | GPU-9a38aceb-c791-48f7-802f-58e1df195ee3 | 36 | 0.765741 | 0.136343 | 6 | 0.0 | 12 | 0 |
| 4-per_loop | 0 | GPU-7ec706d4-ff8b-5a41-ae89-0ea2488746de | 96 | 0.697031 | 0.133146 | 6 | 0.0 | 12 | 0 |

### 3/10 Phase 2

1. 目标。原生接入现有推测调度，四圈 per_loop，无 Dory 混合草稿。
2. 步骤。模型提供 injection 与分段 pre/core/post、按深度读出；LoopSpec 显式 post_kv_repeats=4，LCS 仅最终 post，独立保留各请求暂存槽。补直接 verify 的窗口、GQA 和两阶段划分。Dory 实际私有注意力复用原生 grouped decode 的因果索引，按查询裁剪窗口，draft 深度模 1，避免套用 Raven 的四圈余数。
3. 范围。models/dory.py、speculative/loopspec/{worker,config}.py、lcs_utils 的纯 LCS 策略与注意力、lcs_info 的 private attention 选择、kernels/ops/attention/lcs_v2.py、实验目录。无 LCSH 代码或行为变更。
4. 标准。拒绝 last_loop 和非四圈，显式测试 D=256、16:4、1024、深度隔离和回滚，同卡 AR/两方法 B=1/2/4/8/16 图覆盖，短/长输入 Greedy 逐 token 和停止完全一致，Sampling 统计 p≥0.001。
5. 风险。GQA 跨头读取、非连续切片、拒绝或浅层污染前缀、语义相同但归约次序不同、图容量与吞吐。保留原有默认分支并测试已有模型。
6. 验证。延用前两轮 lint、编译和分支约束；A11 受保护的 GPU 内核单测与 /generate，重复混合长短请求，核对停止、采样与接受统计、图回放和池状态，旧回归单测，所有通过后才开发主表调度。

实装补充。ModelConfig 按算法设定 post_kv_repeats，显式冲突直接报错。所有服务固定原生 Triton 8 splits，普通 BF16、关闭 Lean 自动切换，不用确定性或 invariant linear。LCS 复用现有原生 grouped decode 算子，先按查询实际位置裁剪已映射的因果索引。离线新增配置拒绝测试和准入测试 5/5，ruff 对未使用 noqa 首扫 1，自动排版清理后同上检查、compileall 和 git diff --check 退出 0。远端命令 `$PY -u $D/phase2.py <card> kernel|greedy|sampling`。统计方案为按服务记录每步最终分布 top12 + 合并尾部，对有随机性的步做随机化概率积分变换，单样本均匀和对 AR 双样本 KS 检验，均 p≥0.001，另核对 LCS 逐位 top-p 与既有拒绝采样单测。

3/10 实机。aca436f0b24ab3b401afcce871cd479e08b90305 推送、同步、远端 CPU 5/5 退出 0。A10-1 初检 4 MiB 后二次准入发现 8295 MiB 并有外部进程，退出 1，未占用。A11-2 kernel 套件退出 0，D256 GQA、D64 MHA、window=0/1024、单行和双行共 8 项最大误差 0.0009765625，另通过实际 private 索引深度隔离、拒绝回滚和政策测试，旧 test_lcs_sampling.py --cuda 图测试通过。$O/test_top_p.py、$O/test_lcs_sampling.py 单测退出 0，test_sampling_handoff.py 直接执行退出 0 但未发现 unittest，不能计为已测。
A11-0 Greedy、A11-1 Sampling 共两套 phase2.py 均在 AR 通过后 LoopSpec 捕获失败，退出 1。AR 的 504 步中 59 个有随机性的条件分布 PIT p=0.5025。TimelineTokenToKVPool 物理 36、逻辑 120，MixedTimelineRuntime 在 update_sliding_window_buffer 的 torch.empty(window_kv_indptr[-1]) 读 GPU 标量。无外部冲突。
旧 2026-10-25-native-migration-plan 的 test_ouro、test_raven、test_timeline、test_loopspec 用 python -m unittest -v 执行，在当前提交与从 $OLD/python 加载的基线 05a6c85fe 均退出 1，同为 12/15，Raven 的 CPU 构造缺 vllm、假权重未提供 layout、旧断言重复 post 期望 9 而当前默认紧凑 6。保留原测试和错误摘要，未更动旧模型或安装依赖。

### 4/10 Phase 2

1. 目的。解除 Timeline 图捕获同步并核验其他模型真实服务。
2. 步骤。在 Timeline 已启用滑窗且未提供 workspace 的路径，用 bs × window 静态上界，仍用真实 indptr 标记有效长度；启动已有监控指标获得 prefill；Greedy 和 Sampling 两条服务按相反顺序验证两种投机算法。
3. 文件。layers/attention/triton_backend.py，任务内 serve.py、phase2.py 和 regression.py。未使用 Timeline 的普通路径保持不变。
4. 标准。前述全部门槛和已有三模型 AR / LoopSpec / LCS 同卡小样本冒烟。
5. 风险。窗口 scratch 上界、图内地址、低精度分歧和外部占用。所有冒烟使用 guard 保护，保留错误证据。
6. 验证。延用离线、GPU 和 HTTP 套件，A11 上对各架构用 regression.py 单卡 8 token 测试，执行显式 unittest 发现和基线对照。

4/10 实机。861bb3134f04f105e650c5799f88d5074322f41c，离线 lint/compileall/diff、5/5 单测、push/pull 退出 0。A10 全忙。A11-2 kernel 退出 0。CPU 第一次 unittest 缺 sampling_handoff 相对导入退出 1，补 PYTHONPATH=$REPO/python:$REPO/$O 同命令连同 top_p 与 sampling law 退出 0。A11-1 Sampling 退出 0，三种方法 504 步/方法，AR、LoopSpec、LCS 单样本 PIT p=0.5025、0.3779、0.7920。A11-0 Greedy 退出 1，长 1425 单行第 3 token AR=1395、两方法=25747，完全相同输入混批时 AR 和两方法均为 25747。B=16 LCS 在行 11、12 零基位置 23、15 首差，重复批复现。五档图可用，不能以图成功替代严格一致性。详见 $ROOT/861bb3134f04f105e650c5799f88d5074322f41c/phase2/{greedy,sampling}/*/audit.json。旧三模型 AR 输出正常，服务刚退出后 GPU 采样 util 仍为 100%，切换方法时安全拒绝，3 个回归进程退出 1，未认作通过。NFS tmp 在指标服务退出后报目录非空，迁移临时 IPC 至主机独立临时目录。
A13 对七套数据按旧主表 source 与 Dory 原模板只读分词。GSM8K、MATH-500、AIME25、HumanEval、MBPP、BBH、MT-Bench 各 1319/500/30/164/500/6511/80 条，首轮最长 204/834/818/407/63/585/390 tokens，SGLang tokenizer 对直接读取 tokenizer.json 全 9104 条首轮零差异（样本总数以各行相加为准）。

### 5/10 Phase 2

1. 目的。消除不同并行行数对相同 Dory 输入的 Greedy 分歧。现象同时出现在 AR 自身，先验证普通 BF16 线性层的行数选择。
2. 步骤。仅在 Dory 小行数投影和读出上补齐最小 tensor-core 矩阵行数并立即切回，不补 token、不写虚拟 KV，保持原生 BF16 dispatch。GPU 比较各投影尺寸的单行与宽批差异。
3. 范围。models/dory.py 和本任务 gpu_checks.py、regression.py、phase2.py。保留既有模型、全图、高速路径、采样验证和输入。
4. 标准。复跑全部 AR 验收、相同 Greedy 和 Sampling 检查，严格零首差和停止一致，三种旧架构同卡 smoke 通过。
5. 风险。不同宽度仍可能触发其他 GEMM 选择，额外访存成本。记录实际偏差和吞吐，不针对特定题目改值。服务退出后等待统计窗口刷新并重新四项判空，绝不放松准入。
6. 验证。与前四轮相同，PYTHONPATH=$REPO/python:$REPO/$O 用于旧回归，A11 0/1 分别同卡 Greedy/Sampling，2 号 kernel，其他空卡验证 AR 与回归，按空闲状态交叉进行。

5/10 实机。f1f249dd8a3cabaafca655b4de6dcd85fb9c0e8d，离线和远端 CPU 5/5、push/pull 退出 0。A11 AR 8/8 退出 0，48/48 Greedy，最大误差 0.878027 和 RMSE 0.136448，96 个图输出与 eager 一致。A11-3/4/5 上 regression.py 对 Ouro、Huginn、Raven 三方法同卡各 8 token 一致，三次退出 0。kernel 4/4、sampling、CPU law 均退出 0。A11-0 greedy 退出 1，长输入单行已一致，但混批两算法第 0 行第 27 位 AR=1049、投机=12598，B=16 LCS 行 11、12 仍在 23、15 处首差。短例 B=1 AR 约 24.8→24.1 tok/s。microprobe 同一个 BF16 输入行经 o_proj，M=16 对 M=20/32/40 均有 1002/2560 分量不同。HTTP 合批先后导致 prefill 行数也可变。没有放宽门槛。

### 6/10 Phase 2

1. 目的。消除小批和长 prefill 由 BF16 split-K 导致的不同累加舍入。
2. 步骤。在 Dory 的层段和词表投影作用域内禁用 BF16 部分和降精度与 split-K，退出恢复原始设置。沿用原生 tensor core 和图，扩展行数观测至长 prefill。
3. 范围。models/dory.py、任务 gpu_checks.py。无需修改其他模型。远端 torch 2.14.1+cu130，两开关初值均为 True。
4. 标准。前轮全部正确性、采样及 AR 图标准不变，保留两个以上重复批复查首差。
5. 风险。cuBLAS 设置是进程级，限制在独立模型进程、最小词表与层段上下文并测试恢复。关注吞吐与其他归约顺序差异。
6. 验证。沿用 lint/compileall、CPU、A11 phase1 八模式、phase2.py kernel、greedy、sampling 同卡矩阵。旧架构如无可达行为变化则复用第 5 轮实测。

6/10 实机。e508eb9b461a72e4246fa99774f78fb90f1f2820，ruff 首次 SIM117 退出 1，合并上下文声明后离线与远端 CPU 校验、push/pull 均退出 0。A11 GPU kernel、第一批 5 个 AR 配置及两个服务在首个 linear 报 requires the cuBLASLt backend，退出 1，后续串行配置未启动。没有可报告的 GPU 速度或验收结论。为原生 torch 后端约束，与投机算法无关。

### 7/10 Phase 2

1. 目的。显式满足远端 torch 原生 cuBLASLt 依赖并在真实图中核验累加一致性。
2. 步骤。仅在支持 split_k 的 Dory BF16 投影期间暂用 cublaslt，finally 恢复，增加退出后后端断言。
3. 范围。models/dory.py 和 gpu_checks.py，无环境安装或驱动修改。
4. 标准。保留第 6 轮全部标准，默认后端可直接启动。
5. 风险。cuBLASLt 可能回退、不支持对应矩阵或影响速度；用 microprobe、图和同卡多行服务复核。
6. 验证。第 6 轮同组命令全部重跑，测试作用域退出及异常路径，未通过不进入主表。

7/10 实机。ecefadc3e8e8bbda5823463a0af4d9fe4d79d31a，离线、CPU 5/5、push/pull、CPU 采样与 kernel 退出 0。8 种原生 AR 中 7 种退出 0，4-last_loop 退出 1，1425 输入第 3 token 参考 25747/1395 = 19.105814/19.005381，native 两者 19.020899/19.131245。96 图回放与 eager 全同。A11-0 greedy 退出 1，LoopSpec short-16 与 repeat 均行 11、位置 15，AR 1044、投机 1046；LCS mixed 行 0、位置 27，AR 12598、投机 1049。microprobe 的 o_proj 在 M=20 与 16 间的 1002 个差异降至 5 个，仍足以在多层后翻转。B=1 短例 AR 23.81 tok/s。A13 1–4 各 17 GiB 且有用户计算，5–7 空闲，0 排除。无主表派发。

### 8/10 Phase 2

1. 目的。解决跨调度形状的残余 Greedy 差异，并保留原已验收的非推测 AR 模式。
2. 步骤。所有无推测支持的模式采用第 5 轮通过的原生小批路径。仅对允许推测的四圈 per_loop（包括其 AR）统一 GEMM 下限，按 16 请求、每请求 4 个验证槽 + 1 个 draft 槽覆盖全部图宽度。小服务按调度上限缩小。继续采用 BF16 tensor core，不填充 KV 或改变逻辑 batch。
3. 范围。models/dory.py，任务 GPU 投影测试。无其他路径改动。
4. 标准。全 8 种参考门禁、96 回放、所有 Greedy 零差异、Sampling 门槛和 GPU/旧路径检查保持不变。
5. 风险。扩大矩阵下限可能影响吞吐、参考 argmax 或不同 prefill 聚合。记录实测，未达门槛不开放主表。
6. 验证。延用第 7 轮命令，额外逐维检查 80 行以内真实运行宽度投影完全一致及设置还原。

补录第 7 轮 A11-1 Sampling 全套退出 0，AR、LoopSpec、LCS PIT p=0.16457、0.85292、0.36731，投机对 AR 的两样本 p=0.45258、0.11628。第 8 轮代码准备完毕，本地 ruff、compileall、diff check、unittest 5/5 正常。

8/10 运行时 87f3e952e837af736fcb39a997f9dd1a692963b7。Git push 和 A11 pull、远端 $PY $D/test_dory.py -v、三项 CPU 采样、GPU phase2.py 2 kernel 均退出 0。6 种投影的 M∈{1,2,4,5,8,10,16,20,31,32,40,64,80} 相对 80 行零差异，不宣称任意 prefill 宽度位级一致。所有模式 507/507，原始 PyTorch 参考共 48 个位置，31 与 1425 token 各 3 个位置，全部一致。5 档图和长 B=1 共 96 次实际回放。$ROOT/87f3e952e837af736fcb39a997f9dd1a692963b7/phase1/<loops>-<mode>/<attempt>/{evidence.json,logits-*.pt,preflight.json,exit.json}。

| 圈数与模式 | A11 卡 | UUID | KV 层 | MaxAbs | RMSE 上界 | Greedy 一致/6 | Graph 与 eager 最大差 | 回放 | rc |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1-last_loop | 3 | GPU-5ee22192-4a69-c09b-7d2b-03ce1c64e608 | 36 | 0.709531 | 0.117078 | 6 | 0.0 | 12 | 0 |
| 1-per_loop | 4 | GPU-4744fc85-f2c7-28cf-7122-b2eb49639b41 | 36 | 0.709531 | 0.117078 | 6 | 0.0 | 12 | 0 |
| 2-last_loop | 3 | GPU-5ee22192-4a69-c09b-7d2b-03ce1c64e608 | 36 | 0.744836 | 0.130312 | 6 | 0.0 | 12 | 0 |
| 2-per_loop | 4 | GPU-4744fc85-f2c7-28cf-7122-b2eb49639b41 | 56 | 0.734921 | 0.135815 | 6 | 0.0 | 12 | 0 |
| 3-last_loop | 5 | GPU-b05e21bb-50bb-3e8e-e8a5-3dba8e0bd24c | 36 | 0.675654 | 0.129818 | 6 | 0.0 | 12 | 0 |
| 3-per_loop | 5 | GPU-b05e21bb-50bb-3e8e-e8a5-3dba8e0bd24c | 76 | 0.671209 | 0.126839 | 6 | 0.0 | 12 | 0 |
| 4-last_loop | 7 | GPU-9a38aceb-c791-48f7-802f-58e1df195ee3 | 36 | 0.7485 | 0.136448 | 6 | 0.0 | 12 | 0 |
| 4-per_loop | 6 | GPU-14379b9a-07a2-0406-94ca-368a777cd712 | 96 | 0.81919 | 0.162149 | 6 | 0.0 | 12 | 0 |

8/10 Greedy。A11-0 GPU-7ec706d4-ff8b-5a41-ae89-0ea2488746de，$PY -u $D/phase2.py 0 greedy 退出 0。LoopSpec 与 LCS 单独各 1336/1336 token 和停止相同。以下为同一服务 max_batch=16 的短验收样本，整批 tok/s 和每活跃行周期发出量。LoopSpec 周期为各层流水推进步，含未提交的步，允许小于 1。LCS 周期为整个混合验证块。不得用短样本速度代替正式测量。

| 输入 | AR | LoopSpec | LCS | LoopSpec emit | LCS emit |
|---|---:|---:|---:|---:|---:|
| short-1 | 21.85|42.30|44.58 | 0.793|3.286 |
| short-2 | 42.06|73.43|85.69 | 0.793|3.286 |
| short-4 | 82.57|128.57|160.86 | 0.793|3.286 |
| short-8 | 158.43|203.91|310.62 | 0.783|3.286 |
| short-16 | 292.34|236.17|473.39 | 0.763|3.145 |
| long | 20.96|46.07|45.04 | 0.912|3.444 |
| cross | 21.03|40.31|38.57 | 0.797|2.938 |
| mixed | 79.58|127.98|124.95 | 0.838|3.179 |
| repeat | 294.56|329.61|473.08 | 0.763|3.145 |

### 9/10 Phase 3

1. 目的。将已验证的四圈 per_loop 接入 A13 同卡主表。最后 Sampling 证据须齐备才放行。
2. 步骤。验证运行树与 Phase 1/2 证据、检查 NFS 与模型 SHA、用原模板准备 7 套数据，按 30 个组绑定 UUID，独立整批和 8 个尾批，AR → LoopSpec → LCS。先安排最长 BBH。按需检测 A13 上新空卡，外部竞争只停自有服务，记录待续批；按批核验再原子结算。
3. 范围。仅本任务目录调度/归档、单测与记录；复用 serve.py、devices.py、已有 prompts、bench、sampling_guard、report 的读写与汇总函数，不改运行时与旧任务。
4. 标准。启动前要求同一被验收 runtime 树、8 份 AR 和三套推测门禁、三种旧模型回归。A13 只许 1–7，≤32 MiB、0%、无应用、pmon 空。30 组、38 分段、114 方法分段，计 MT-Bench 第二轮共 71040 次请求。每段独立同卡 AR，输入与第二轮 AR 历史逐请求相同。保留首差与停止审计。
5. 风险。调度冲突、原卡暂时让出、NFS 中断、热身计入指标、长时间任务、异常计数、输入漂移。控制器排他、UUID 不变、记录每次启动与待审核结果，未结算不算完成；不写历史目录。
6. 验证。ruff、compileall、diff check、配置与主表离线测试、A13 首批实机监测、全量归档校验。服务 http-stream，32 token 忽略 EOS 预热且不计分，正式上限 128，EOS 2/11，B=8/16 整批不掺入余下 4 样本。记录按整批、活跃行、未对齐计时、各阶段秒数与原始计数。

8/10 末项结算。A11-1 $PY -u $D/phase2.py 1 sampling 退出 0。每方法 504 步，AR/LoopSpec/LCS 非退化步 58/62/61，单样本 p=0.260720/0.357426/0.588029，后两者对 AR 两样本 p=0.247537/0.467465。与 Greedy、kernel 共同通过，无改变门槛。三种历史模型回归复用 f1f249dd8，后续运行时修改仅位于 Dory 类。第 9 轮开始执行，主表完整性仍待测试。

9/10 离线。新文件 ruff 首次 BLE001 退出 1，缩小硬件读取异常捕获后，沿用 ruff、compileall、diff check、test_dory.py 5/5、python3 $D/test_matrix.py -v 4/4 退出 0。模拟测试含错卡与输入拒绝、原子断点、独立尾批重算、审计检出注入的一处首差，模拟值不进入 NFS。验证后待 A13 实测。

9/10 A13 首批，2026-12-19 14:04 北京时间。提交 bf1cafaf01183e088bab159d13af381b31f064e0，python/sglang 树 944b7ccc186197340343d66fff4667bab6b20c02，和 87f3e952e 逐文件相同。Git push、A13 pull --ff-only、$PY $D/test_matrix.py -v 和 $PY $D/test_dory.py -v 共 9/9 退出 0。由 X5 持久通道在 a13.mit.edu 的 $REPO 执行 $PY -u $D/paper.py prepare（退出 0）后 exec $PY -u $D/paper.py control（PID 588264 运行中）。NFS 正式路径 $B=/homes/ruoxi07/local/lcs/data_for_paper/bf1cafaf01183e088bab159d13af381b31f064e0/dory，$R=$ROOT/bf1cafaf01183e088bab159d13af381b31f064e0，控制器和各组日志在 $R，服务证据含 preflight/command/info 在 $R/services。manifest 规范化 SHA256 5bd0aee0f8ff5e3c2214b4fc8d763b9007136f9d9e933631c25783e6d01604a1。NFS nfs4，A13 临时目录 /tmp/ruoxi07-dory-JdWLibGb，CUDA 13，SGLang 从 $REPO/python 加载。HF 的通用 tokenizer 正则提醒保留，原模板及首轮全部 ID 与 tokenizer.json 直接编码一致，未改分词器。

| A13 | GPU UUID | 首组 | 初始显存 MiB | 首批 AR tok/s | 首批 prefill s |
|---|---|---|---:|---:|---:|
| 5 | GPU-59f5ff86-90f7-34a8-f400-c047533e8548 | BBH Greedy | 9 | 23.863 | 0.17997 |
| 6 | GPU-16632623-0b5c-85fd-e6c4-8b7be50f1906 | BBH Sampling | 11 | 23.762 | 0.17640 |
| 7 | GPU-9fea3133-209f-8ce6-4d9b-b5a323f6318f | GSM8K Greedy | 10 | 23.855 | 0.18698 |

三服务首批均有 128 个输出 token、EOS 2/11、http-stream、Full Decode 图日志与同 UUID 证据，单批不当作完整结果。1–4 号有外部进程且约 17 GiB，0 号始终排除。动态派发每轮等待 10 秒并核验空闲卡，运行中另有独立让卡线程。主表全程固定此检出，汇报提交不在运行中 pull。后续完整审计命令 $PY -u $D/paper.py verify，未完成前不宣称通过。

9/10 扩展核验未通过。14:04–16:15 北京时间，进展快照 69cf1581d0063eb7dc8459b64cce910c0738f453。GSM8K B=1 Greedy A13-7 完成 AR 1319/1319，整批 23.804212 tok/s，输出 168832，decode 167513，prefill/decode/E2E 合计 241.7844/7037.1159/7284.9382 s。随后 LoopSpec 170 条内 49 个请求出现首差，停止位置差 0。BBH Greedy/Sampling AR 各保存 1414/1406 批。旧短验收不够覆盖完整生成。该 SHA 的整个目录保留为不通过的诊断归档，不用作正式结论。
- 用 A11-0/1 逐卡仅调用当前提交的 serve.server、bench.stream、bench.replay，最大服务 B 分别 1、16。诊断在 $R/diagnose、$R/diagnose-{0-1,1-16}.log，输入是上述首差的前 8 条（原始索引 0,5,6,7,10,17,19,26）。A11-0 AR 8/8 与 A13-7 AR 一致，LoopSpec 8/8 与 A13-7 LoopSpec 一致；LCS 也有首差。例 0 零基第 46 步，AR 1454 与候选 1394 的 AR logits 分别 24.618374、24.470959。没有将其他设备数据拼接为倍率。
- A11-2 受保护只读数值核查，$R/diagnose/{probefp,probeunit,observenorm}-*/service.log。独立 GEMM 相同 M=16 的全部 6 种尺寸，跨行差为 0。用真实模块输出核查 12288 个 Dory 子层调用，单行复算与原层零差，将同一残差输入重复为 4 或 5 行时，最终归一化各有 92 个 BF16 分量翻转，mixer 结果归一化各 25 个。PyTorch 按输入总行数切换 FP32 sum 归约方式。A11-3 bigproj 测过的 112 至 4096 行五类投影与 256 行零差，但 80/83/96 行的 o 和 down 投影都有差异。未改远端源文件。
- 确认 owner、cwd、完整 argv、绑定、租约与父子关系后，通过 pidfd 向本任务进程单独发信号。nohup 控制器忽略首次 INT，三 worker 退出后 10 秒内派发三条新预热。再核实后终止该控制器并退出三个新 worker（零正式批）。A13-5/6/7 已恢复 9/11/10 MiB 和空 pmon，未向任何外部进程发信号。旧快照仅反映当时进展。

### 10/10 最后一轮

1. 目的。修复真实长生成中的跨行归一化差异，不能用近并列豁免代替本任务的严格验收。
2. 步骤。四圈 per_loop 的宽向量归一化复用仓库 FLA l2norm_fwd 单行 Triton 实现，保持 FP32 平方和与 1e-6，Q/K 256 维路径保持原样。仅将该模式短 prefill 的线性投影下限设为 128 行，保护不同预填充合批边界，逻辑位置、KV 与解码图不补虚拟 token。增加完整 128 token 实例。
3. 范围。models/dory.py、实验 gpu_checks.py、phase2.py、paper_matrix.py 门禁版本与新增测试校验。保留原有全部断言与案例，LCSH、不相关模型与其他模式不改。
4. 标准。所有第 8 轮标准，另加 8 条 GSM8K 128 token、检查不同图宽度的 L2 一致性、主表按新提交全新同卡重测。新旧结果绝不混用。
5. 风险。FP32 归约与独立参考的 BF16 边界、短 prefill 成本、非连续内存、真实数据仍可能出现差异。若本轮失败，保留原始证据，不自行启动第 11 轮。
6. 验证。延用 lint、compileall、两套 CPU 测试，A11 全 8 配置、kernel、Greedy 与 Sampling、原三架构回归证据复核、A13 的分批逐请求审计。仅以同一新提交全部验收为准。

10/10 运行时与验证提交 cec657a6dc6b7b908a8480cbfb6ad01a5a71d6be。仅在 Dory 四圈 per_loop 的 2D 宽向量路径调用 sglang.kernels.ops.attention.fla.l2norm.l2norm_fwd；不改变 256 维 Q/K、KV 或控制流。短 prefill 使用 128 行投影下限，decode 保留小服务优化。离线 ruff、compileall、diff check、两套 CPU 单测 9/9、push 和 pull --ff-only 退出 0。A11 5/5 配置、A13 4/4 调度、A11-2 kernel 5/5 及旧 sampling CUDA 测试和 CPU 测试退出 0。A11 用 devices.py <index> <loops> <mode> 的各次验收全部退出 0，checkpoint 507/507，48/48 参考 token，96/96 CUDA Graph 回放，最大绝对误差 0.875010，最大 RMSE 0.179134。表中每行均使用 31、1425 个真实模板输入 token，在 5 档短批、1 档长批上验证。

| 圈数与模式 | A11 卡 | UUID | KV 层 | MaxAbs | RMSE 上界 | Greedy 一致/6 | Graph 与 eager 最大差 | 回放 | rc |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1-last_loop | 3 | GPU-5ee22192-4a69-c09b-7d2b-03ce1c64e608 | 36 | 0.709531 | 0.117078 | 6 | 0.0 | 12 | 0 |
| 1-per_loop | 4 | GPU-4744fc85-f2c7-28cf-7122-b2eb49639b41 | 36 | 0.709531 | 0.117078 | 6 | 0.0 | 12 | 0 |
| 2-last_loop | 3 | GPU-5ee22192-4a69-c09b-7d2b-03ce1c64e608 | 36 | 0.744836 | 0.130312 | 6 | 0.0 | 12 | 0 |
| 2-per_loop | 4 | GPU-4744fc85-f2c7-28cf-7122-b2eb49639b41 | 56 | 0.734921 | 0.135815 | 6 | 0.0 | 12 | 0 |
| 3-last_loop | 5 | GPU-b05e21bb-50bb-3e8e-e8a5-3dba8e0bd24c | 36 | 0.675654 | 0.129818 | 6 | 0.0 | 12 | 0 |
| 3-per_loop | 5 | GPU-b05e21bb-50bb-3e8e-e8a5-3dba8e0bd24c | 76 | 0.671209 | 0.126839 | 6 | 0.0 | 12 | 0 |
| 4-last_loop | 7 | GPU-9a38aceb-c791-48f7-802f-58e1df195ee3 | 36 | 0.7485 | 0.136448 | 6 | 0.0 | 12 | 0 |
| 4-per_loop | 6 | GPU-14379b9a-07a2-0406-94ca-368a777cd712 | 96 | 0.87501 | 0.179134 | 6 | 0.0 | 12 | 0 |

10/10 门禁。$ROOT/cec657a6dc6b7b908a8480cbfb6ad01a5a71d6be 以下记为 $V。$PY -u $D/phase2.py 0 greedy 退出 1，1 sampling 退出 0。每方法、每模式各 17 批 61 条 2360 个生成 token，五档完整，均按长度停止，未观察到自然 EOS。除原 9 个场景外加测 GSM8K 8 个长输出，故这些通过率不代表随机测试集准确率。详细时间、accept_length、请求、主机及哈希在 validation-cec657a6d.csv，SHA256 f93ece4101748bc3c9eb921404aca7f53d6cce6a89a3b3ec78d6da01f3226721。正式数据未放行。
- A11-0 GPU-7ec706d4-ff8b-5a41-ae89-0ea2488746de，$V/phase2/greedy/1797668318024158740/audit.json SHA256 0aa51b5d8c4c06f8c760bd9a10dc8ac254e9b30d147a2b823cab6defba80cb03。Greedy 逐请求 60/61 LoopSpec、59/61 LCS，停止各 61/61 相同。0 基索引 7 的输出第 87 位 AR=12598、两者=28191，19 的第 101 位 AR=3367、LCS=45074。A11-2 GPU-ad5d9cfb-e3d2-310e-1371-9a1666fcbdd9 在 max_batch=1 同一张卡三方法复核，$V/diagnose-2-1.log，退出 0 表示采集成功，差异相同；独立审计 AR top2 分别为 24.20716286/24.03905869 和 16.82863235/16.79199409。无豁免。
- A11-1 GPU-a60cb678-4cad-2398-4792-51350e82fc83，$V/phase2/sampling/1797668318024667919/audit.json SHA256 bc462f454ec1a03d7292baac0a8aeb36345778ec76055e86d8ac114a13d598a9。单样本 PIT p=0.369239、0.911477、0.042542，两个方法相对 AR 的 KS p=0.392015、0.025664。各 504 步中有 59/54/59 步支持非退化，满足预设 0.001，仅表示本检验未拒绝，非分布相等证明。
- 追加只读诊断，均用现有 Git 提交与受保护设备。A11-3 $V/diagnose/cohort_observation-1797668691710600160/service.log 退出 0，使用完整 AR ModelRunner eager、相同 prompt 和强制对齐的真实 AR 生成前缀，记录第一行输出。索引 7 复现于 AR 自身。B=1 第 87 位选 12598，B=4/5 均选 28191，后两者在该位的两个分数仅差 0.00000191。第 57 步、展开第 134 个子层（均零基，第三圈物理层 54）最先观察到 B=4/5 与单行分歧。B=16 第 1 步就有浮点差异但这段 argmax 一致。需区分首次浮点差异与首次 token 差异。

A11-2 $V/diagnose/layer_observation-1797668795495209664/service.log 退出 0，SHA256 8461c47804208b95092617c5b7150855fceaae3a85d45586901344573c79f797。逐算子只读观测 GSM8K 7，纯 AR 第 57 步、物理层 54、第三圈。固定第一行和历史。B=4、5 分别与 B=1 比较，两次均得到下表。跨批观测原始日志 SHA256 0c51b54c006c4498198ac1e56aa41378dca03b5b42d3bcef19501c1c68bca91c。

| 位置 | 不同分量 | 最大绝对差 |
|---|---:|---:|
| 层输入、QKV 和门投影 | 0 | 0 |
| RoPE 后 Q 与 K | 0 | 0 |
| 传入 RadixAttention 的 Q 与 V | 0 | 0 |
| 传入 RadixAttention 的 K | 5/1024 | 0.00048828125 |
| 注意力输出 | 77/4096 | 0.00006103515625 |
| 输出投影输入 | 94/4096 | 0.0001220703125 |
| 输出投影结果 | 387/2560 | 0.000244140625 |

该路径的首次差异在 models/dory.py DoryAttention.forward 中 RoPE 到 K 入池之间，即 unit(k.unflatten(...)) 对 256 维的归一化。第 10 轮已稳定宽向量，这个 256 维输入使用独立的非连续打包视图。单圈 Q 当前未见差异，不能由此排除其风险，也未证明 GSM8K 19 首差必为相同原因。建议取得额外预算后先测试打包与连续布局的逐头 FP32 归一化，对每个头固定归约次序，覆盖 Q/K 与长生成，复验 AR 八模式、全部推测门禁、再放行新 SHA。未实施该候选。

10/10 预算用完。按工作区 AGENTS.md 和 loopspec-code-change，停止代码变更与正式派工。状态表 30 个组、114 个方法分段均标注 blocked_greedy_validation。未放宽验收，未使用旧 SHA 数据填表。A13-0 未派工，无租约或本任务残留。仅将文档、轻量验证 CSV 与准确状态提交至 loopspec-test。

## 2026-12-19 用户追加预算与 11/13 六项计划

用户明确授权追加 3 轮（11–13），同任务累计上限 13 轮。前十轮记录、失败样本和旧归档均保留。第 11/13 轮从 loopspec-test 的 0a108736c 开始。旧 SSH socket 拒绝连接，重新建立保活 X5（ruoxi，session 55768，shell 235058），复用其 ControlMaster 到 A11（ruoxi07，73662，3935205）和 A13（ruoxi07，77237，1869844），ControlPath 为 ~/.ssh/ls-01a26ffa-d11-{X5,A11,A13}。两机核实 s1-ib:/data_raid5/NFS/home nfs4，共用 /homes/ruoxi07/repo/sglang-01a26ffa-dory 同一干净提交。按用户指定选择 A11 验收和 A13 主表，跳过其他主机。

1. 目的。恢复常规 BF16 与实际行数的公平 AR 分母，统一 Dory 全模式归一化，验证移除投影补丁后的真实精度与性能。
2. 步骤。移除精度上下文、行数下限和短 prefill 补行。统一 wide_unit，用含打包切片/连续化开销的 CUDA Graph + Events 比较 D=256 Q/K 的融合与原生路径。保留完整 17 样本族，增加同卡 AR 的首差证据，记录真值、位置、长度、停止条件。
3. 范围。运行时只改 python/sglang/srt/models/dory.py。验证限本目录 gpu_checks.py、verify_ar.py、phase2.py、serve.py、paper_matrix.py 和相关测试、审计与报告。不改共享前缀核、LCSH、原始权重和正式分支。
4. 验收。507/507，八配置长短上下文参考 Greedy 48/48，96/96 图回放与 eager 零差，GPU 5/5，KV 隔离、回滚与采样验证通过，T=1.0 top_p=0.7 的 KS p≥0.001。按用户本轮口径记录少量 BF16 近并列漂移及 AR 跨批复现，停止差异与无证据的语义错误仍阻断。
5. 风险。GEMM 恢复默认后不同 batch 形状可能影响后续 argmax；打包 Q/K 非连续，需校验归约维度、计入拷贝开销。短验收吞吐与正式值、运行中部分值均分开标记。
6. 验证。本地 ruff、compileall、test_dory.py、test_matrix.py、git diff --check。仅 loopspec-test 提交与 push，经 A11 快进核验 SHA 和导入，devices.py 覆盖 1–4 圈两种布局，phase2.py kernel/greedy/sampling 与既有采样单测。与 cec657a6d 的同卡短长样本比较。通过后 A13 paper.py prepare/control，限 1–7 号卡、显存≤32 MiB、利用率 0%、无 compute apps、pmon 空闲且持续让卡保护，同机同 UUID 同输入 AR 配对。30 组 38 分段 114 个方法分段独立存入 /homes/ruoxi07/local/lcs/data_for_paper/<新提交>/dory/，按 http-stream 记录 prefill、decode、E2E、whole/live B、接受长度与分母。

11/13 本地。只改 Dory 运行时与本目录六个验证文件。uvx --offline ruff check --isolated（含 E9,F）与 format、python3 -m compileall -q、git diff --check、uv run --no-project --offline --with transformers python $D/test_dory.py -v 和 python3 $D/test_matrix.py -v 均退出 0，5+5 项。A11-0/1 空闲，2–7 有进程。A13-5/6/7 首查 9/11/10 MiB 空闲，1–4 有进程，0 排除。各次启动再次核验。

### 11/13 验证结果

提交 23dae0ab6f2fcc49f01281dcc5312c053376f483（记作 V11）。本地提交、push、A11 pull --ff-only 和 A11/A13 的包路径检查均退出 0。A11 2–7 也已释放，预检通过后并行执行。$ROOT/<V11> 下 chain-*.log 记录 devices.py <index> <loops> <mode> 八次退出 0，每模式 507/507，参考 Greedy 48/48（最大全词表绝对误差 0.943653，最大 RMSE 0.192487），96/96 图回放与 eager 的最大差均为 0。真实 QKV 行数 hook 通过。CPU 头两套 5+5、test_sampling_handoff、test_top_p、test_lcs_sampling 全部退出 0。A11-2 phase2.py 2 kernel 退出 0，GPU 5/5 和采样 CUDA 检查通过。A11-1 phase2.py 1 sampling 退出 0，audit.json SHA256 bfebc596558d3b2b92738217009c4c8186b379da60ff00919b8541a271074b7b，AR、LoopSpec、LCS 非退化步数 60/44/69，单样本 p=0.617647/0.690684/0.359363，后两者对 AR 为 0.810036/0.137268。
A11-0 phase2.py 0 greedy 三个服务退出 0，比较命令退出 1，$ROOT/<V11>/phase2/greedy/1797673044104538630/audit.json SHA256 fe4ba258b839a9bff79a8cb6186106e2eb54f04bc22b112ae4e662974cc32b96。LoopSpec 6/2360、LCS 9/2360 个首差（按每请求至多一次计，分别为 6/61、9/61 条），停止各 0/61。14 个在缩放后 ≤1 ULP。唯一待核项是 LoopSpec 在 gsm8k-0 第 46 位（零基）1454→1394，24.61837387−24.47095871=0.14741516，相当于最终分数 1.179 ULP。Dory 先生成 BF16 输出再以每个 token 的 FP32 gain 乘回，二者对应相同 gain，推算未缩放数值相邻。尚需用实际模型原卡验证。A13 未启动。

### 12/13 六项计划

1. 目的。区分实际 BF16 GEMM 相邻值与 Dory 逐词缩放后 FP32 分数的间距，验证跨批漂移。
2. 步骤。A11-0 原卡在完全相同输入和历史上运行纯 AR，用原生 ModelRunner 记录首差处未缩放投影、gain、真实 logits 和不同批宽的获胜 token。保存完整证据并对原审计单独复核。
3. 范围。仅本目录 greedy_witness.py、paper_matrix.py、test_matrix.py 及记录。V11 的运行时、测量和验收脚本原样保留，Git diff 限定复用边界，旧 audit/exit 文件只读。正式任务使用实际启动提交命名。
4. 标准。所有原始门禁保留。对唯一超出最终分数间距的项，需实际 BF16 投影相邻、同一正 gain、同卡 B=1 复现原始 top2 顺序与得分、跨 batch AR 证据，停止一致。严禁将不同 gain、缺失证据或大于 1 个 BF16 投影间隔的差异按此项放行。
5. 风险。不同 token 的 gain 可不同，反推可能受舍入影响，必须实测投影。控制实验不混入正式吞吐，原审计失败记录不得改写。
6. 验证。重跑离线 lint、compileall、CPU 正反例。V11 通过的 AR、KV、Sampling 验收基于逐文件一致性复用，复核全部 51 条 Greedy 用例汇总与设备、输出证据，执行受监护的 A11 同卡验证。A13 prepare/control 必须独立复查证据后才可派工，其他边界同第 11 轮。

12/13 结果。提交 291e8cf71f26d55c4ecf0028857de097ea0780a7。离线 ruff、compileall、diff check 和 CPU 5+6、push、A11 快进、git diff --exit-code V11 HEAD -- python 及相同测量脚本、A11 CPU test_matrix.py 6/6 均退出 0。A11-0 原卡 $PY -u $D/greedy_witness.py 0 的纯 AR 子进程退出 0，未发生竞争，$ROOT/291e8cf71f26d55c4ecf0028857de097ea0780a7/projection/1797673570614142873/samples.json SHA256 b9e60eef42f98345dfae4dba4af878968165df0fb61c3dcb494450a6eb1e6e17。六种宽度的自然历史均与 46 个输入历史 token 一致。B=1/5/8/16 的原始 BF16 编码 16039、16038，B=2/4 两候选分别都为 16039、都为 16038，均产生相等最高分，纯 AR 选出 1394，与 LoopSpec 相同。校验主程序退出 1，因把 topk(2) 在精确同分时返回的第一个 ID 1454 当作 argmax 的获胜 ID，导致与实际 token 1394 不符。未派工。

### 13/13 六项计划

1. 目的。修正审计器在 topk 同分排序上的错误，维持原卡、相邻 BF16、跨批 AR 复现与完整停止检查。
2. 步骤。对所有纯 AR 对照，核对两候选集合、原始前缀、分数，按最大值和同分最小 ID 校验 argmax，不依赖 topk 同分排序。要求复现来自同一自然历史。
3. 范围。仅 greedy_witness.py 和 test_matrix.py 的证据判定与测试、任务记录。运行时和计时脚本与 V11 相同。
4. 标准。实际 B=1 证据与原始 top2 及分数逐位相符，非最大值、伪同分、不同增益、不同历史、大间距均拒绝。重做受保护的六批宽原卡对照，A13 再核验原始门禁及补充证据。
5. 风险。精确相等的分数需核实实际 argmax 选词，不能仅凭候选出现于 topk 通过。此轮为追加预算最后一轮，不修改其他误差口径。
6. 验证。ruff、compileall、diff、CPU 单测及第 12 轮只读实测样例回放。提交并 push 后 A11-0 复验，通过后立即 A13 独立核验并执行 paper.py prepare/control，记录数据状态与同卡吞吐。

### 13/13 验证及 A13 启动

- 验收及正式启动提交 `c277b2cf17700991ff50928ae9bf16300a6ae39e`，运行时 `23dae0ab6f2fcc49f01281dcc5312c053376f483`。两版间 `git diff --exit-code` 核对 python、旧矩阵脚本和 Dory 的 devices、serve、phase2、reference、verify_ar、gpu_checks。实际只改审计和文档。未改通用 GEMM、LCSH 或共享前缀注意力。预算已用 13/13。
- 本地 ruff、compileall、diff --check、test_dory.py 5/5、test_matrix.py 6/6、第 12 轮原始样例回放、git push、本次 A11 git pull --ff-only、A11/A13 test_matrix.py 均退出 0。两机运行目录 $REPO，sglang.__file__=$REPO/python/sglang/__init__.py。两机 swap 已满，启动前可用物理内存分别约 1.83 和 1.96 百万 MiB，运行前独立核查进程与端口。
- A11-0（GPU-7ec706d4-ff8b-5a41-ae89-0ea2488746de）执行 $PY -u $D/greedy_witness.py 0，进程 3975294 及子程序均退出 0。$ROOT/c277b2cf17700991ff50928ae9bf16300a6ae39e/projection/1797673720729297895/samples.json SHA256 b9e60eef42f98345dfae4dba4af878968165df0fb61c3dcb494450a6eb1e6e17，与第 12 轮逐字节一致。GSM8K 0 自然前缀 46 个 token 全部一致。投影在 B=1 时为 0.326171875 和 0.32421875，共用 gain 75.47669219970703，编码 16039 和 16038。B=2 变为 16039/16039，B=4 为 16038/16038，argmax 均取 1394，复现 LoopSpec。B=5/8/16 同 B=1 取 1454。计为 1 个 BF16 投影间距，仍在 CSV 单独保留最终得分 1.179 ULP；前 11 轮比较结果保持原样。Greedy 61 条停止均由长度触发，未覆盖自然 EOS。少量首差后的后续生成也可能改变，不能声称逐 token 全同。
- A11-1（GPU-a60cb678-4cad-2398-4792-51350e82fc83）Sampling 审计与 A11-0 Greedy 审计的 102 条吞吐记录按输入 SHA256、host、UUID、解码配置复核后与 cec657a6d 逐项对比，见 [CSV](validation-23dae0ab6.csv)。新 Greedy AR 验收带原始 logits 的设备快照，HTTP 窗口外冲刷。A13 主表不启用快照。[首差 CSV](validation-greedy-diffs-23dae0ab6.csv) 含全部 15 个首差。旧模型按 V11 与 f1f249dd8 之间 python 差异仅有 Dory 模型文件以及既有同卡回归记录复核，未新增重跑。
- A11-2（GPU-ad5d9cfb-e3d2-310e-1371-9a1666fcbdd9）$ROOT/23dae0ab6f2fcc49f01281dcc5312c053376f483/phase2/kernel/1797673044103133188/attention/service.log，D=256，16 个 Q 头与 4 个 K 头。CUDA Graph 预热后每组 100 回放，五组中位数。计入 packed 切片连续化，单位 µs/对。所有测点保留融合路径。

| 行数 | 原生 Q+K | FLA Q+K |
|---:|---:|---:|
| 1 | 34.007 | 5.192 |
| 2 | 36.639 | 11.796 |
| 4 | 36.966 | 11.940 |
| 5 | 37.069 | 11.858 |
| 8 | 37.949 | 12.104 |
| 16 | 39.178 | 12.462 |
| 20 | 39.649 | 12.431 |
| 40 | 41.216 | 12.759 |
| 80 | 44.380 | 13.455 |
| 128 | 47.677 | 14.336 |
| 1425 | 172.431 | 53.668 |

A13 于北京时间 2026-12-19 17:50:04 启动 `$PY -u $D/paper.py prepare`，独立验证 41 份证据、模型和模板摘要及 9,104 个首轮 prompt 原生 tokenizer 一致性，退出 0。Transformers 关于正则的警告保留，未启用替代正则。manifest 摘要 3775849172232a832146965fa9586ca2bdad5c2382e141746a4eb23edbd7efda。17:50:37 控制器 `$PY -u $D/paper.py control`（PID 1904645）完成首轮派工。$ROOT/c277b2cf17700991ff50928ae9bf16300a6ae39e/controller.log 为调度日志，$PAPER/c277b2cf17700991ff50928ae9bf16300a6ae39e/dory/ 存正式输入、原始结果、绑定、heartbeat、报告和 CSV。旧 bf1cafaf01183e088bab159d13af381b31f064e0 目录仅作历史诊断。A13-0 始终排除。1–4 有外部进程，5–7 准入 9/11/10 MiB、0%、无计算进程且 pmon 无占用。每次调用重新检查、按 UUID 租约、sampling_guard 遇竞争只让出自己的服务。

#### A13 首批正式请求核验（北京时间 17:53:53）

| GPU | UUID | 工作者 PID | 组别 | 原始 AR 已存 | 前 10 个请求整批 tok/s |
|---:|---|---:|---|---:|---:|
| 5 | GPU-59f5ff86-90f7-34a8-f400-c047533e8548 | 1907536 | BBH B=1 Greedy | 33/6511 | 34.630 |
| 6 | GPU-16632623-0b5c-85fd-e6c4-8b7be50f1906 | 1907537 | BBH B=1 Sampling | 33/6511 | 34.449 |
| 7 | GPU-9fea3133-209f-8ce6-4d9b-b5a323f6318f | 1907538 | GSM8K B=1 Greedy | 33/1319 | 34.559 |

17:53:49 的 [matrix-status.csv](matrix-status-c277b2cf1.csv) SHA256 c9b40e7fab04ecf73027f0894f9324aa5673b2eb65352470dee0f91ed252e5fb。控制器按进度文件计每组 29 批，原始文件与该计数有数批时差。三张卡均复查本机进程，端口 18005/18006/18007，服务配置四圈 per_loop、常规模式，无审计采集。首 10 个正式批的每个输入、请求、选卡、版本、输出、停止、计时与原始文件哈希均通过 paper_jobs.check 及额外同卡核对，按 report.reduce_rows 聚合，见 [初始明细](initial-ar-c277b2cf1.csv)。manifest.json 文件字节 SHA256 a2d659faaeb95834f712856158bada0593c133fbbb441086a11d528f4910c8b3，前文 37758491… 指排序规范化后的对象摘要。

控制器第 18 次心跳索引，0 重试、0 让卡、3 方法分段运行、6 已绑待前序、105 待领取，结算 0/114。主表仍在运行。服务检出保持 c277b2cf1，轻量报告单独推送到 loopspec-test，不在活跃工作树上拉取报告提交。

## 2026-12-19 第 14–18 轮授权

同一任务追加五轮，总上限 18。起点 3efefc7d6，已用 13 轮。原会话 socket 已拒绝连接，恢复保活 X5 ruoxi 68120（shell 290147），同一 X5 ControlMaster 经 -W 转至 A11 ruoxi07 61180（4061662）和 A13 ruoxi07 57097（2309202）。路径 ~/.ssh/ls-01a26ffa-d14-{X5,A11,A13}。按指令只在 A11 验收、A13 正式。19:12 初查 A11 8 卡可用。A13 控制器 1904645 心跳 455，无失败，5–7 运行旧表，1–4 有外部进程，0 永久排除。两机共用 NFS。A11 在 $NEW=/homes/ruoxi07/repo/sglang-01a26ffa-dory-mq 验证，$OLD=/homes/ruoxi07/repo/sglang-01a26ffa-dory 留在 c277b2cf1，验收前不切换。

### 14/18 六项计划

1. 目的。将现有 LCS 共享前缀核扩展到 Dory，减少独立查询对 KV 前缀的重复访问，维持所有原始语义和高性能模式。
2. 步骤。逐查询 positions 定位左界，从最小左界分片并精确掩码；核内按循环数寻址验证与草稿平面，Dory 默认走共享路径，保留 Q1 调试回退。实测每 Q 头和每 KV 头四个 Q 头共享读取的 BN、warps、stages、splits 与 spill。
3. 范围。python/sglang/kernels/ops/attention/lcs_v2.py 的 private_mq，srt/speculative/lcs_utils.py 的 SharedPagedTailAttention，lcs_info.py 的 R32CycleGraph，以及本目录测量、验证、调度门禁和切换工具。LCSH、其他模型与原始权重均不改。
4. 标准。D=256，16:4，1/5 行，窗口 0/1024 对照独立 SDPA（含 1024 内外、逐行不同、跳槽、四深度、拒绝回滚）；旧 64/96 九行四圈核及 Huginn/Raven HTTP 无回归。Full Decode 图、Greedy 沿用 13 轮口径、Sampling 两类 KS p≥0.001。A11 同卡旧版对比要求 15 点整批吞吐与 GPU 验证耗时总体改善，逐点公开波动。
5. 风险。防止混读未提交槽、全空分片 NaN、GQA 错行、D=256 寄存器溢出、舍入误差和计时干扰。先在隔离检出验证。仅可按 UID、PID、argv、进程树、服务记录核实旧测量任务后让出设备，严禁干扰其他作业。
6. 验证。ruff、compileall、CPU 单测、git diff --check，本地 loopspec-test 提交推送，A11 独立 pull 并核验 SHA、导入与四项准入。执行 GPU 核测试与 CUDA Events 微测、regression.py、devices.py、phase2.py、必要时 greedy_witness.py。A/B 用 31/834/1425 token、B=1/2/4/8/16，同 GPU UUID 同 prompt 比较服务流式吞吐与单独 profile 时间。通过后才在 A13 释放旧组、核验回落，快进后重新 prepare/control，1–7 号按 ≤32 MiB、0%、无应用且 pmon 空闲准入，保留让卡，三方法 30 组 38 分段，独立 $PAPER/<SHA>/dory/。

14/18。提交 c86285d15c935b0bb053c3fd4a41082bcaffc3b1。初扫 ruff 报未用变量，自动清理后 ruff、compileall、diff --check、CPU 5+6、push、A11 快进及 $NEW/python/sglang/__init__.py 导入核对均退出 0。A11-2 $PY -u $D/mq_check.py 2 mqcheck 退出 0，独立 SDPA 对照和回滚通过，见 $ROOT/c86285d15c935b0bb053c3fd4a41082bcaffc3b1/mqcheck/1797678988402933566/service.log。A11-3 $PY -u $D/mq_check.py 3 tune 正在完成同提交测量，初始 GQA 32/4/2 有 spill，32/8/2 B=1 无 spill，实测短于逐头，无需改变模型语义。A13 c277b2cf1 旧表保持运行，已结算 GSM8K Greedy AR。

### 15/18 六项计划

1. 目的。选取 A100 无溢出的 GQA 配置，验证生产服务同卡收益。
2. 步骤。依据第 14 轮测量按批量确定 tile 和分片，模型与注意力数学不变。分开测无插桩吞吐和 CUDA Events。独立复核配对数据和进程身份。
3. 范围。只调 LCS shared 路径，本目录 mq_check、A/B 脚本、paper_matrix 门禁、受保护旧进程停止工具及其测试。原版 Dory、Greedy 审计器、LCSH、正式分支不改。
4. 标准。全部原核测试、服务非回归、八种 AR 和四圈推测门禁通过。15 对同 UUID 同输入 LCS，报告四阶段 GPU 验证模型时间和提交开销，几何平均吞吐上升且 GPU 模型耗时下降。旧表切换前二次验证。
5. 风险。混批时钟不等于逐请求周期，分开记录。v11 单独运行的旧模型回归证据不足以覆盖共享核，本轮在当前提交重跑。精确验证 PID 与所属私有会话，拒绝身份不匹配、卡 0 或额外未知子服务。
6. 验证。延用第 14 轮离线检查，A11 mq_check、phase2、devices、regression、mq_ab。无插桩同卡吞吐与 SGLANG_LCS_CYCLE_PROFILE=1 独立采样。A13 通过门禁后仅停止已核实的本任务旧控制器和服务，等 worker 正常清理、确认空闲后 pull 启动，核对首批实测与新旧路径。

14/18 调优补记。A11-3 tune 退出 0，完成 180 个 CUDA Events 配置，原件 $ROOT/c86285d15c935b0bb053c3fd4a41082bcaffc3b1/tune/1797678988410517191/tiles.json，SHA256 aee77a623655f73e0b8cfb28d4040405cffa1d93305c98276ad0437ed6e4775e。1425 token、五行，比较各组无 spill 的最佳测量，逐头→GQA（μs，全局 / 局部）分别为 B1 32.30→24.15 / 26.34→20.87，B4 82.76→43.93 / 66.83→41.41，B16 239.41→138.83 / 207.95→123.21。部分更快配置实际溢出，未选。15/18 默认 4 头共读、8 warps、2 stages，B≤2 采用 BN32、16 splits，B4/8 与 B16 采用 BN64、8 与 4 splits。15/18 本地 ruff、compileall、diff --check、5+7 个 CPU 用例退出 0。

15/18，d07ee5d4cc4a43fdd59ecc0155dab1f85cbaad8e，push、A11 独立快进及导入 0。$ROOT/<SHA>/ 下 cpu-sampling.log 为 cpu-ok，mq_check.py 4 mqcheck 和 phase2.py 5 kernel 退出 0（独立 SDPA、隔离、回滚、旧 5 项、Graph handoff/top-p，默认生产组合 12 种均 0 spill）。devices.py 4/5/6 八组退出 0，507/507，参考 48/48，最大差 0.943653，最大 RMSE 0.192487，回放 96/96 差 0。regression.py 在 2/3/7 号复核 Huginn、Ouro、Raven 的三方法，退出 0。phase2.py 1 sampling 退出 0，AR、LoopSpec、LCS 单样本 KS 分别为 0.617647、0.846410、0.827660，相对 AR 为 1、0.928437、0.611875。
phase2.py 0 greedy 退出 1。LoopSpec 首差 6/2360，LCS 9/2360，停止差 0；greedy_witness.py 0 同卡补测仍退出 1。LoopSpec gsm8k-0 第 46 位原始 16039/16038，相同增益且纯 AR B=2/4 复现。LCS gsm8k-10 第 93 位 1058/94596，最终 gap 0.1344833（1.07587 ULP），纯 AR B=8 虽复现，原始增益 88.7182 与 109.9047 不同，不能通过 13 轮门禁。保留原始位型、差异文件，绝不改变判据。
mq_ab.py 4 1 2、5 4 8、6 16 的 HTTP 吞吐均已产生，短输入 B16 943.63→871.76，1425 token B16 613.81→652.22。A11-4/6 的 profile 被外部作业打断，未形成完整性能结论。A11-0/4/5/6/7 出现竞争时由保护器退出，中断证据保留于 yield-*.rejected，第一次 projection 中断移入 infra/projection，随后仅在原卡判空后补测。4/6 号卡服务 4135532/4135536 启动中途退出，按 SID、PPID=1、账号、cwd、日志 fd、GPU 进程 UUID 逐个核实，调度进程 4137464 自行退出，pidfd SIGTERM 仅收尾本次子进程 4137458、4137461、4137465，复查均消失。未处理其他作业。A13 旧服务仍运行。

### 16/18 六项计划

1. 目的。消除 Dory 短序列把私有 KV 和前缀分开计算 softmax 的额外访存和舍入差异，保证外部任务进场时启动中的服务完整退出。
2. 步骤。D=256 在前缀末块拼接经掩码筛选的私有槽，逐 query 保持真实滑窗和因果可见性，避免按 split 0 单算私有块。保留旧模型分支，增加跨 tile 边界验证，服务退出后核查自己创建的私有会话。
3. 范围。lcs_v2.py 的 Dory 共享分支，mq_check.py 与 devices.py 的子服务回收。LCSH、AR、模型参数和 13 轮判据均不改。
4. 标准。无未授权读取与 spill，全部既有验证通过，15 对 A11 同卡性能与 GPU 模型时间总体改善。服务中断不得转化为测量。
5. 风险。尾槽跨块、空行 stale KV、调度中断、FP32 归约顺序。使用同用户、独立 SID/PGID、原工作目录、日志 fd、进程身份与 pidfd 联合约束，遇未知进程拒绝操作。
6. 验证。复用 15 轮离线与 A11 验证命令。先看 Greedy 与 SDPA，再完成 8 配置 AR、kernel、Sampling、回归和 15 对 HTTP + GPU A/B。重新核对旧表身份及 gate 后才能切换 A13。

第 15 轮补记。已保存 [15 个吞吐点及可用 profile](mq-ab-d07ee5d4c.csv) 与 [15 处首差](mq-greedy-diffs-d07ee5d4c.csv)。同卡吞吐几何均值 1.0408×，31/834/1425 token 分别 0.9611/1.1050/1.0617×。只有 A11-5 的 B=4/8 完成全套插桩，其他空栏因让卡。该版未签发门禁。

### 16/18 A11 验证

运行时 `530b7fcad3f6cb584b20b2ef9af0c00285d36ac3`。本地 ruff format/check、compileall、git diff --check、test_dory.py 5 项和 test_matrix.py 7 项、commit/push 退出 0。mq_ab.py 仅由 ruff 排版词表，长度和输入不变。A11 为避免影响仍在测量的 d07ee5d4c，使用 Git 单独稀疏检出 `/homes/ruoxi07/repo/sglang-01a26ffa-dory-mq16`，从同一 origin 快进 loopspec-test，确认导入为本检出 python/sglang/__init__.py。下列原件均在 `/homes/ruoxi07/experiments/loopspec/2026-12-19-dory-loop4/530b7fcad3f6cb584b20b2ef9af0c00285d36ac3/`，未使用其他 SHA 的通过文件。外部竞争旧尝试保留于 infra/phase1、tune 及 regression 的 yield 记录，另有 B=8/16 首次预检阻止启动。仅统计完整、无竞争的重试。

| 命令（$PY -u $D/ 下） | A11 物理卡 | 退出码 | 验证结果 |
|---|---|---:|---|
| test_matrix、test_dory、test_sampling_handoff、test_top_p、test_lcs_sampling | CPU | 0 | 7+5+2+4 个用例及 3 组 target law 等于 AR，cpu-sampling.log 末行 cpu-ok |
| mq_check.py 0 mqcheck | 0 | 0 | 1/5 行 D256，16:4，W=0/1024，31、32、63、64、1022、1024、1425、空前缀和无效行。逐行左边界、Phase 0 跳槽、4 深度、共享 1 平面、未发布 NaN、拒绝和回滚。另测 D64/96 九行四圈 |
| mq_check.py 1 tune | 1 | 0 | 同机 CUDA Graph 180 组合均对照独立 PyTorch SDPA。五行、1425 token，5 组 × 每组 50 次，CUDA Events 每次耗时取组间中位数 |
| devices.py 2 或 4 <圈数> <缓存模式> | 2 测 1/2 圈，4 测 3/4 圈 | 0 × 8 | 每配置 507/507。31 和 1425 token 的独立参考 Greedy 48/48，最大绝对误差 0.943653，最大 RMSE 0.192487。B=1/2/4/8/16 Full Decode 图 96/96，最大差 0 |
| phase2.py 5 kernel | 5 | 0 | GPU 注意力等 5 项，图回放、bank ownership、top-p 通过 |
| phase2.py 0 greedy | 0 | 1 | 17 个用例 × 3 方法，LoopSpec 首差 6/2360，LCS 8/2360，均无停止差。LCS 最大 0.824143 ULP。仅 LoopSpec 的 gsm8k-0 位置 46 需原始投影复核 |
| greedy_witness.py 0 | 0 | 0 | 六个宽度纯 AR 自然前缀完全匹配。1454 与 1394 原始码 16039/16038，同增益 75.476692，缩放后差 1.179321 ULP，纯 AR B=2/4 同分选 1394，B=1/5/8/16 选 1454。沿用第 13 轮补充判据 |
| phase2.py 5 sampling | 5 | 0 | T=1、p=0.7。每方法 504 步，AR、LoopSpec、LCS 的有效 PIT 分别 60/44/66，单样本 KS p 为 0.617647/0.690684/0.212102，相对 AR 为 1/0.810036/0.154827。LCS nucleus 与 PyTorch AR 逐位核对 |

[102 条短验收](validation-530b7fcad.csv) 的输入摘要与第 11 轮 102/102 一致。含诊断开销，仅用于验收，性能另测。[首差、停止与原请求 ID](mq-greedy-diffs-530b7fcad.csv)。原件 phase2/greedy/1797680308376736842、phase2/sampling/1797680354798568621、projection/1797680660588509793。第 14 轮和第 16 轮分别有 [初始调优明细](mq-tiles-c86285d15.csv) 与 [拼接末块后调优明细](mq-tiles-530b7fcad.csv)。后者 tune/1797680577363391405/tiles.json SHA256 549bbf413277660bcb11bd86f411e432b58e967745b864a01adca58882b85e2e。

同一提交 A11 regression.py 7 Raven-Llama-3.2、6 Huginn-3.5B、0 Ouro-2.6B-Thinking 均退出 0，每种模型的 AR/LoopSpec/LCS 在相同卡、相同模板输入下 8 个输出 ID 一致。Raven 首次尝试在 6 号遇竞争退出，更换到 7 号后三方法均重新配对。进程回收单独使用模拟 pidfd 及模拟进程表核对 10 种身份与拒绝条件，退出 0，未发真实信号。

### 同卡核验与算法范围

- Dory 默认走 `SharedPagedTailAttention`，每个 KV head 合并四个 Q head × 五行。逐行从真实位置计算 `max(position + 1 - 1024, 0)`，共享扫描从最早左端起跳，逐行屏蔽越界项。全局层的窗口分支在编译时消除。尾槽与前缀末块合并，按原有因果掩码读取，未发布槽不取值。Dory 每阶段一圈，草稿平面固定为 0。Huginn 和 Raven 每阶段四圈，仍用原有 split 0 私有块。保留 `SGLANG_LCS_R32_Q1_DEBUG=1` 的 Dory 旧路径。
- A11 1–4 圈与两种缓存模式每种 507/507，独立 PyTorch Greedy 48/48，Full Decode 图回放 96/96 与 eager 最大差 0。原有 GPU 测试 5/5 及新增 SDPA、跳槽、跨 1024、深度隔离、拒绝回滚通过。Huginn、Raven、Ouro 的 HTTP 冒烟各 8 个 token，AR、LoopSpec、LCS 一致。
- A11-0 的 Greedy 对照各 2,360 个生成位置，LoopSpec 首差 6 处，LCS 首差 8 处，停止差均为 0。LCS 最大 0.824 ULP。LoopSpec 的 GSM8K 样本 0 在位置 46 的差为 1.179 个缩放后 ULP。按原判据复核，两候选共用增益 75.476692，原始 BF16 投影相邻，纯 AR 在 B=2/4 同分选 1394，B=1/5/8/16 选 1454。首差均保留，未要求不同批宽逐 token 恒等。
- A11-5 的 Sampling 使用 T=1、top_p=0.7。AR、LoopSpec、LCS 各记录 504 步，非退化样本量分别 60、44、66。随机化 PIT 对均匀分布的 KS p 值分别为 0.61765、0.69068、0.21210，相对 AR 的两样本 p 值为 1、0.81004、0.15483。均通过 0.001 阈值，LCS 最终核采样概率与 PyTorch AR 逐位一致。

[102 条核验数据](validation-530b7fcad.csv) · [14 处 Greedy 首差](mq-greedy-diffs-530b7fcad.csv) · [第 16 轮全部核配置](mq-tiles-530b7fcad.csv) · [逐轮记录](record.md)

### A11-1 逐头与 GQA 的 CUDA Events 微测

五行，D=256，16:4，前缀长 1425。表中仅改变 Q 头分组，保持本次服务使用的 tile、批量和分片一致。每格为单次注意力耗时（微秒），越小越好。生产组合一行和五行均未发生寄存器溢出。全部 180 个配置中个别点有更低的单核时间，未把不同参数下的最低值计入服务对比。

| B | BN / warps / stages / splits | 全局逐头 | 全局 GQA | 窗口逐头 | 窗口 GQA |
|---:|---|---:|---:|---:|---:|
| 1 | 32 / 8 / 2 / 16 | 34.5 | 22.1 | 25.4 | 23.2 |
| 4 | 64 / 8 / 2 / 8 | 96.3 | 53.2 | 74.2 | 31.1 |
| 16 | 64 / 8 / 2 / 4 | 325.9 | 142.6 | 244.8 | 108.6 |

16/18，A11 同卡服务验证命令为 `mq_ab.py 3 1 2 4`、`mq_ab.py 4 8 16`、`mq_ab.py report`，均退出 0。A11-3 为 GPU-5ee22192-4a69-c09b-7d2b-03ce1c64e608，A11-4 为 GPU-4744fc85-f2c7-28cf-7122-b2eb49639b41。先在两卡按旧→新测吞吐，再按新→旧独立计时，无冲突。8 个服务均退出 0，`ab/summary.json` 重算一致。19:54:48（UTC+8）A11 `paper_matrix.verify_gate()` 退出 0，核验 44 个文件。整体吞吐比 1.041764，旧/新模型时间比 1.041915，达成 14/18 与 15/18 写明的综合标准。停止迭代，剩余 2 轮未用。

### A11 同卡 LCS 新旧对照

两版使用同一套原生 SGLang 服务，旧版 `c277b2cf1` 使用 DoryPagedTailAttention，新版 `530b7fcad` 使用 SharedPagedTailAttention。每对固定 A100-SXM4-80GB 的 UUID、输入、四圈 per_loop、Greedy 和 48 个输出 token，忽略 EOS 以固定工作量。对照时每档长度重复同一个提示填满批次。吞吐为 3 次无插桩 HTTP 流式整批解码的中位数，单位 tok/s。接受长度按三次解码总 token 除以总活跃行周期。GPU 计时另开服务，开启 `SGLANG_LCS_CYCLE_PROFILE=1`，取满批时每阶段 CUDA Events 的中位数。

模型时间是一次 LCS 验证周期内四个阶段的模型前向时间之和，含交错的草稿与验证计算。提交时间单列最后阶段的 `verify_commit`。整图回放、各阶段采样数、活跃行吞吐、预填充、解码、端到端耗时及输入和原件哈希见 [A/B 明细](mq-ab-530b7fcad.csv)。这些点用于比较两版 LCS，不能用作 A13 主表的 AR 分母。

| B | 输入 token | A11 GPU | 整批 tok/s 旧 → 新 | 吞吐比 | 接受长度 旧 → 新 | 模型 ms 旧 → 新 | 提交 ms 旧 → 新 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 31 | 3 | 70.39 → 75.40 | 1.071× | 3.357 → 3.615 | 46.23 → 46.44 | 0.187 → 0.186 |
| 1 | 834 | 3 | 55.22 → 56.82 | 1.029× | 2.765 → 2.765 | 48.66 → 47.18 | 0.187 → 0.186 |
| 1 | 1425 | 3 | 71.31 → 73.37 | 1.029× | 3.615 → 3.615 | 49.19 → 47.74 | 0.187 → 0.187 |
| 2 | 31 | 3 | 147.56 → 147.06 | 0.997× | 3.615 → 3.615 | 47.39 → 47.50 | 0.183 → 0.187 |
| 2 | 834 | 3 | 107.25 → 115.92 | 1.081× | 2.765 → 2.938 | 50.09 → 48.74 | 0.183 → 0.187 |
| 2 | 1425 | 3 | 138.43 → 141.70 | 1.024× | 3.615 → 3.615 | 50.73 → 49.40 | 0.183 → 0.188 |
| 4 | 31 | 3 | 267.33 → 247.33 | 0.925× | 3.547 → 3.241 | 48.68 → 48.86 | 0.187 → 0.183 |
| 4 | 834 | 3 | 179.53 → 207.02 | 1.153× | 2.611 → 2.848 | 53.49 → 51.85 | 0.188 → 0.184 |
| 4 | 1425 | 3 | 210.58 → 221.29 | 1.051× | 3.241 → 3.241 | 54.92 → 51.75 | 0.188 → 0.184 |
| 8 | 31 | 4 | 521.71 → 514.27 | 0.986× | 3.581 → 3.387 | 49.71 → 50.06 | 0.188 → 0.187 |
| 8 | 834 | 4 | 355.00 → 372.04 | 1.048× | 2.984 → 2.848 | 58.11 → 54.90 | 0.188 → 0.187 |
| 8 | 1425 | 4 | 348.63 → 369.22 | 1.059× | 3.357 → 2.984 | 61.11 → 55.51 | 0.188 → 0.188 |
| 16 | 31 | 4 | 945.35 → 903.33 | 0.956× | 3.615 → 3.598 | 58.33 → 57.97 | 0.185 → 0.186 |
| 16 | 834 | 4 | 549.01 → 612.45 | 1.116× | 2.695 → 2.996 | 73.50 → 65.63 | 0.185 → 0.185 |
| 16 | 1425 | 4 | 615.58 → 695.40 | 1.130× | 3.564 → 3.465 | 79.98 → 68.46 | 0.185 → 0.185 |

15 对同卡吞吐几何平均提升 4.18%，GPU 四阶段模型时间几何平均缩短 4.02%。31 token 的短输入有 4/5 组吞吐下降，几何平均下降 1.43%。在该长度下，B=4 的接受长度由 3.547 降至 3.241，吞吐下降 7.48%。834 和 1425 token 的 10 组全部提升，分别提高 8.44% 和 5.78%。不同输入的接受长度和服务开销会影响整批吞吐。

### A13 切换与旧数据保护

19:54:56 旧 PID 1904645 的最后一次核对心跳序号 695，已结算 GSM8K Greedy AR 1319 个请求。旧目录 `/homes/ruoxi07/local/lcs/data_for_paper/c277b2cf17700991ff50928ae9bf16300a6ae39e/dory/` 保持原位。进程检查有时遇到额外的瞬时 nvidia-smi 子进程，retire_dory.py inspect/drain 在身份检查阶段拒绝，退出 1，未发信号。约 19:55:10 重验 A11 全部证据、旧控制器身份与每台服务的账号、PID、命令行、目录、会话、绑定和 UUID 后，通过 pidfd 向控制器及三个服务父进程发出 SIGTERM。控制器退出，服务仍收到后续请求，等待 120 秒超时，drain 退出 1。按原始心跳和服务文件重新核验，三个 worker 的 PPID 均已为 1，所属私有 SID、服务 PPID、命令、日志 fd、cwd、UUID 全部一致。只向 worker 1907536、1907537、1907538 逐个发 pidfd SIGINT，19:57:40 核实其与服务 1907903、1907923、2336321 均退出，无子进程或遗留锁。旧目录 raw 在停止后分别保留 BBH Greedy AR 1951、Sampling AR 1934、GSM8K Greedy AR 1319 和 LoopSpec 1135。旧控制器的 CSV/心跳早于最终落盘，不再作为新表进度。旧 manifest.json 文件 SHA256 a2d659faaeb95834f712856158bada0593c133fbbb441086a11d528f4910c8b3 未变。

19:57:45 检查 A13-5/6/7 分别为 9/11/10 MiB、0%、无 compute apps 且 pmon 空闲。1–4 仍有外部进程，0 号排除。仅在旧服务都释放后，对 `/homes/ruoxi07/repo/sglang-01a26ffa-dory` 执行 git pull --ff-only origin loopspec-test，HEAD 与门禁 SHA 均为 530b7fcad3f6cb584b20b2ef9af0c00285d36ac3，sglang.__file__ 指向当前检出 python/sglang/__init__.py，复核 44 个证据，均退出 0。19:58:11 在干净检出启动 `paper.py prepare` 后接 `paper.py control`，日志 `$ROOT/530b7fcad3f6cb584b20b2ef9af0c00285d36ac3/controller.log`。新建独立目录，未复用旧版 AR 分母。

19:58:41（UTC+8），prepare 退出 0，控制器 2539314 启动并认领以下三组，服务端口 18005/18006/18007。A13 域名、NFS、权重、分词器、七个数据集、源输入和 44 个证据已重验。新目录 `/homes/ruoxi07/local/lcs/data_for_paper/530b7fcad3f6cb584b20b2ef9af0c00285d36ac3/dory/`，manifest 对象摘要 224bec9c8eb1a1cedb16abb26a3b1ed44b4f2bba903fd6be88e70cadd3d0c644，文件 SHA256 e56d58f6e17595d07aee2d00cb19ddadd57c024b40fe076cf690cd673bf03048。配置 4 圈 per_loop，EOS 2/11，AR、LoopSpec、LCS，双模式共 30 组、38 分段、114 个方法分段、71,040 个请求，时间和接受长度口径保持不变。

| GPU | UUID | worker / 服务 PID | 任务 | 原始批数 | 已发布计数 | 首 10 批 AR tok/s |
|---:|---|---|---|---:|---:|---:|
| 5 | GPU-59f5ff86-90f7-34a8-f400-c047533e8548 | 2540703 / 2541042 | BBH Greedy AR | 12 | 9 | 34.742 |
| 6 | GPU-16632623-0b5c-85fd-e6c4-8b7be50f1906 | 2540704 / 2541045 | BBH Sampling AR | 12 | 9 | 34.460 |
| 7 | GPU-9fea3133-209f-8ce6-4d9b-b5a323f6318f | 2540706 / 2540910 | GSM8K Greedy AR | 13 | 9 | 34.550 |

20:00:46（UTC+8）[分段快照](matrix-status.csv) 文件 SHA256 46c7863248f86daf5d2d5f144b3931fd1b63b9c05807ce537d56e65dd0c768ed。心跳 11，0 失败，0 让卡。已发布计数来自控制器导出，按批次周期更新，可能滞后于文件数。3 个分段运行，6 个已绑定，105 个待领取，已完整结算 0/114。控制器后台继续运行。每卡已对前 10 个 B=1 正式批调用 paper_jobs.check 并核实服务预检、输入和请求、UUID、SHA、耗时与文件摘要，见 [首批明细](initial-ar-530b7fcad.csv)。该快照不代表全部性能。提交轻量结果后，运行中的检出仍固定在 530b7fcad。
