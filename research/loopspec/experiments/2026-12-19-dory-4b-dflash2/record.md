# 2026-12-19 Dory 4B DFlash2 B8

## 身份与预算

用户授权按工作区 docs/2026-12-19-dory-dflash2-plan.md v2 实施，初始 0/10。SGLang loopspec-test 基线 2e8d88d76d56479b1f2efc3982251cc9ad342df3，runtime 530b7fcad。SpecForge test 仅从 f13a31bf0f0209c0c06a7b8928b3d126ae879156 建立。只读参考 LoopSpec 41aa710ed7c9ce908cffa03597be5d1df19d7b56。不得晋升 loopspec，不改 fork main、原模型或历史实验。不使用 A13 主表的检出、GPU、端口或日志。排除 A13 GPU 0、A11 retriever 与任何其他占用。

## 修改前计划

1. 目的。复用 SGLang DFLASH 和 SpecForge DFlash2，为原始 BF16 Dory 四圈 per_loop、post_kv_repeats=1 训练两份独立草稿。target 仍使用原生逐词增益。
2. 步骤。独立分支与检出 → 两仓适配 → 四圈配置视图和数据隔离 → 小规模验证四项门禁 → 全量 Epoch 1 和独立导出 → 轨迹与种子复验 → 100000 条三轮退火与导出 → 同卡三路评测。两段 W&B 项目 dory-1.0-4b-dflash2，online。
3. 范围。SGLang srt 下 configs/dory.py、models/dory.py、model_executor/model_runner_components/spec_aux_hidden_state.py、speculative/dflash_worker_v2.py 和本实验目录。SpecForge 的 checkpoint/target.py、config/draft/architecture/features.py、Dory preset 和 tests/test_dory_target_binding.py。保留原注意力、selector、采样、绑定与转换内核。
4. 标准。原始 507/507、72 子层、96 逻辑块。五层 7/47/67/87/94 在相同分块和批宽下逐位一致，拒绝 95/96。B8 K32 正确提交 1+A，核对 greedy 全序列及停止、sampling 接受与残差。2→8 对照连续 8 步。正式导出须独立重载，Stage 2 仅从 Stage 1 权重开始，验证全量零 mask 冲突、去泄漏、种子摘要，再完成 4689 步、300000 样本、最终 lr=0。报告真实结果，提升为假设。
5. 风险。防止共享 core 错层、回滚污染、图地址失效、重复缩放、131072 词表峰值显存、数据和评测交叉、挂载或包版本错配。用单独配置副本，不覆盖模型或其他作业。
6. 验证。静态语法、git diff --check、python -m pytest tests/test_dory_target_binding.py。经 X5 按 A10>A11>A12>A13>X5 查验资源及包路径。tmux 内依次测实际头、AR 与特征、跨 1024 和 2048、回滚与 Graph/eager、原生回归、共卡 8192 与断点及 smoke 重载。使用 chat_template.jinja、记录完整 IDs，EOS 2/11，T=1、p=.95、k=-1 及 greedy。主指标为同一 UUID 在固定 suite 上采样 B=1 的批量解码 token/s 比值（Stage 2 对 Stage 1），按相同输入成对重采样 95% 区间，另报 1/2/4/8/16、AR、prefill、TTFT、decode、e2e、输出数、接受长度与接受率。若失败保留首差，按轮次修复。

## 候选 1/10 · 进行中

修改前证据。原生 Dory 未开放 DFLASH，原两圈静态配置在 SpecForge 会拒绝后续 taps。假设在上述范围内复用已有逻辑层号、固定地址的草稿专用头和延迟缩放引用即可解决。四项门禁及正式训练均待实测。

### 1/10 · 基线与绑定

- 本地与 origin 的 loopspec-test 一致。git clone --no-checkout --single-branch -b main --origin upstream 后核实非浅克隆，f13a31b 可达历史 2036 个提交。git switch -c test f13a31bf0f0209c0c06a7b8928b3d126ae879156，添加 fork origin，git push -u origin HEAD:refs/heads/test，均退出 0。SpecForge 候选 74ba268618455eeee36bdbfee3d99aea989c2bef，git push origin HEAD:refs/heads/test 和 git ls-remote 均 0。
- X5 PTY 98976、shell 379021、主连接 71247。经 ~/.ssh/ls-01a28e82-d2-X5 的 -W 通道连接 ruoxi07，A10 PTY 78408、shell 1366310，A11 PTY 90905、shell 146092。目标 socket 使用同前缀和主机名。13:49 UTC 初查 A10 八卡全部有外部进程，A11 八张 A100-SXM4-80GB 为 0–4 MiB、无 compute 或 pmon 进程。A11 可用内存 1.8 TiB，swap 已满，NFS 余 5.3 TiB。每次运行重新准入。
- A11 独立仓库 /homes/ruoxi07/repo/sglang-01a28e82-dory-d2 和 /homes/ruoxi07/repo/SpecForge-dory-test，git clone 各自指定分支以及 git pull --ff-only origin test 均 0。任务根 /homes/ruoxi07/experiments/loopspec/2026-12-19-dory-4b-dflash2，下文简称 $R。Python /homes/ruoxi07/experiments/loopspec/2026-12-04-ouro-dflash2-b8-full/venv/bin/python。torch 2.14.1+cu130、Triton 3.8.0、transformers 5.19.0、flashinfer-python 0.7.1、liger-kernel 0.8.3、wandb 0.31.3。netrc 存在有效条目，wandb.Api().viewer 查询 0（logs/viewer.log）。
- A 系列的 /homes/ruoxi07/models/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 头部读取 507 个张量，原始两圈。词表 16 为工具标记，18 为保留位，embedding 行范数 1.00001454，未见 <|MASK|>，全量语料冲突待审计。沿用 Ouro 草稿 NeoX theta=1000000，最大上下文与 Dory 对齐 262144。模板注入前缀不监督。
- python -m pytest -p no:cacheprovider -q tests/test_dory_target_binding.py --tb=short 本地 macOS 独立 CPU venv 9 passed（34.95s）和 A11 CPU tmux dory2-01a28e82-cpu 9 passed（26.54s），退出 0。两进程 Gloo 分片、保存/重新绑定、转换通过。A11 裸 CPU 环境有驱动版本警告，GPU 运行使用项目既有 CUDA 13 兼容库。日志 $R/logs/cpu-test.log。两仓 git diff --check 和 ruff check --select F,E9 退出 0。
- 后续命令为 source env.sh，python preflight.py <目录>，python gate_target.py <目录> <GPU>。比较实际 post，FP32 atol .001、rtol .0001，BF16 全量头相对 L2 < .004，logits RMSE < .35，Top1 ≥ .8、Top32 ≥ .85。独立 AR 沿用 Dory-19 阈值，graph/eager 逐位相同。未通过前不作性能推断。

### 1/10 · 目标侧验证失败

- SGLang 1918581c46fb7f52b3c9cbefd5a8d881fc9cf5ca，git push origin HEAD:refs/heads/loopspec-test、git pull --ff-only origin loopspec-test、两端核对 SHA 退出 0。首次编排命令误写括号，shell 解析失败，修正后才开始同步。
- A11 GPU 0，GPU-7ec706d4-ff8b-5a41-ae89-0ea2488746de。tmux dory2-01a28e82-target1，日志 $R/logs/target1.log。preflight.py $R/gate1 退出 0，完整 W 相对 L2 为 0.0016579223453723323，初始化、保存恢复和临时转换通过。gate_target.py $R/gate1 0 退出 1。独立 verify_ar.py 退出 0，6/6，max_abs 0.891389、RMSE 0.192487，graph/eager 6/6、最大差 0。capture_worker.py:143 的 GPU 头与 CPU 头相等断言失败，未启动正式训练。
- 只读完整 BF16 权重的 CPU 复现。FP32 张量除以分母和乘以先用双精度计算的倒数，85390 个增益、81906 个 BF16 元素不同（logs/div.log）。先将分母舍入至 FP32 再倒数，最终 BF16 差为 0（logs/coeff.log）。

## 候选 2/10 · 修改前

假设 CUDA 对 Python 标量除法的倒数优化触发了上述差异。仅将 Dory 草稿头分母显式建为单元素 FP32 设备向量，记录原算法差异数，保持目标头与所有验收条件。重新执行完整 preflight、独立 AR、capture，随后按计划对照服务端五层、边界回滚、采样和原路径，继续建设训练和数据流水线。

### 2/10 · 数值与特征捕获

- 33d40f7f2f36bccf143556e123c05f82e1a55f83，push、ls-remote、独立检出 git pull --ff-only origin loopspec-test 和版本核对退出 0。14:05 UTC A10 八卡占用，A11 无计算进程，GPU 0 UUID 同前。tmux dory2-01a28e82-target2，$R/logs/target2.log。
- python preflight.py $R/gate2 与 python gate_target.py $R/gate2 0 退出 0。独立 AR、capture 各退出 0，证据见 gate2/{ar,capture}/evidence.json。原标量实现对应 81906 个 BF16 差异，向量除法后 0。原址刷新、热更新拒绝、非法 tap、独立钩子和开启/关闭 capture 的 logits 逐位核对通过。short、1025、2049 的 FP32 最大误差分别 0.0001831/0.0000496/0.0000544，BF16 RMSE 0.016348/0.012454/0.012870，Top1 1/0.96875/1，Top32 0.99093/0.99121/0.99609。服务端核对命令 python gate_service.py $R/gate2 $R/service2 0，进行中。
- 继续同轮计划内训练与数据脚本。D2_ROOT=/tmp M=/tmp python train_epoch.py --cpu-contract 退出 0，覆盖尾批与每轮 1563 步。Gate 4 默认 micro_bs=2、chunk=256、GBS=64。正式 Stage 1 沿用 5e-4 constant，5% warmup。数据按全量 1420909 行和六个原始分片联接。先保留多轮用户关联组，排除 demo、原 content-hash 验证和七个数据集，旧 user-hash 验证单列为 Dory legacy。先冻结 Stage 2 各领域 768 条验证候选及训练候选，再制备 Epoch 1。Stage 2 最终训练配额 math/code/reasoning/chat 各 30000/20000/25000/25000，验证各 256。工作在独立 CPU 检出，避免改动运行中服务的工作树。

### 2/10 · 服务中断

- 49aa7be5034faadffbfe947e019b2ae266e09a7c 的 push、ls-remote 和 A11 新检出 /homes/ruoxi07/repo/sglang-01a28e82-dory-data 的 pull --ff-only origin loopspec-test 均退出 0。tmux dory2-01a28e82-data2，CUDA_VISIBLE_DEVICES 置空，nice -n 10 python -u prepare_prompts.py --workers 12 进行中，见 $R/logs/data2.log。
- 固定 33d40f7f2 的服务端 AR 和 graph 子进程退出 0，独占监控无冲突。$R/service2/graph 留存逐周期记录与 raw tensors，31/1025/2049 三条输入的五层最大绝对差均为 0。A=0/3/7 实测 commit=1/4/8，未见 greedy 首差。graph 关闭时 NFS 临时目录回收警告。gate_service.py 退出 1，eager 预检 bind 27570 失败。ss -tan 显示前次 /get_server_info 请求停留在 TIME-WAIT，ss -ltnp 无对应监听。未清除任何外部连接。另用 gate_target.checked 在同卡单独验证 graph/sample.pt，日志 logs/sample2.log。未开训。

## 候选 3/10 · 修改前

保持 SGLang 和 SpecForge 核心代码与数值阈值不变。服务按次申请空闲端口，继续由原生 preflight 重新绑定验证、核对监听进程。torchrun 多次启动同样隔离端口。重跑服务端全套对照。保持运行中 CPU 数据检出不变。补齐 CLI 子进程版本记录与正式发布校验。

- 同轮改动前独立运行旧版 gate_sampling.py（dory2-01a28e82-sample2，$R/sample2/evidence.json）退出 0。16384 次合成接受率 0.3001709，理论 0.3000000，残差最大概率差 0.0036865。首个真实前缀的 p 为单点，q 无重合。因此复测时加入短前缀，从实测分布挑选峰值最小者，要求 p 有至少两个正值。加测 K=32 的 selector walk 和 Graph replay 时间。

### 3/10 · 数据与训练准备

- SGLang 2a58363f7f114605b2a26f2d511b2c7cc2508c9a，push、ls-remote 和独立运行检出 pull --ff-only origin loopspec-test 退出 0。14:16 UTC A10 八卡忙，A11 仍空闲，tmux dory2-01a28e82-target3 运行 python -u gate_service.py $R/gate2 $R/service3 0，日志 $R/logs/target3.log。AR 和 Graph 完成，eager 进入实测。
- 固定 49aa7be50 的 data2 退出 0。先完整扫描 1420909 行，六分片联接。预留 200000 个训练候选、3072 个验证候选，均为未生成的提示词，$R/prompts/pools/reserved.json SHA-256 447346e255fb6c2d7d269393a039c4e648be64826941232ebe9ab1135140fbb5。模板 offsets 与 assistant_masks 测试通过。Epoch 1 缓存 $R/datasets/epoch1/manifest.json SHA-256 68a6d2f2b1b069d05026126f2df472771d306f449124ff309872e5b9230e1834。训练 869630 行、506733521 tokens、最长 8192。验证 1218 行、1013577 tokens、最长 4073。二者 mask 冲突均 0。GBS 64 为 13588 步，尾批 62。另执行正式前的独立用户关联组与文件摘要审计。
- 本地 python -m pytest -q -p no:cacheprovider test_pipeline.py --tb=short 退出 0（6 passed，2.21s），涵盖两种数据规模的分片尾批、缓存拒绝损坏、采样质量、成对重采样与首差、导出拒绝损坏、W&B 同步合并事件。ruff check --no-cache --select F,E9 *.py、bash -n env.sh 退出 0。
- 后续顺序为 gate_train.py、formal.py 1、export_dory.py、generate_onpolicy.py、build_onpolicy_cache.py、formal.py 2、export_dory.py、eval_compare.py。正式评测锁定 smoke7 加 AR 历史第二轮（256 tokens）、suite48（512 tokens）和 B=1/2/4/8/16 各 8 批（256 tokens）。主指标为 suite48 sampling 的整批 decode 吞吐比，输入配对，10000 次 bootstrap、种子 20261219。accept length 为去首 token 后输出数 / 活跃行验证轮数，accept rate 为接受的草稿数 / 提议数。

- 0873eb54c453ca2f58dc7bb4457ce7d2465648fb 已推送并在独立 CPU 检出 pull --ff-only origin loopspec-test，退出 0。dory2-01a28e82-audit3 运行 python -m pytest -p no:cacheprovider -q test_pipeline.py --tb=short，A11 CPU 6 passed（4.33s），随后 formal.audit(1) 退出 0。文件完整、验证用户及关联组与训练交集均为 0。七个评测源按 1319/500/30/164/500/6511/160 个文本检查（MT-Bench 两轮）。dory2-01a28e82-plan3 运行 eval_compare.plan(tokenizer()) 退出 0，190 个批次加两次共用 AR 历史的 MT 第二轮。第一轮最长 prompt 366，单批最大含生成预算 6033。日志 $R/logs/{audit3,plan3}.log。service3 的 Graph/eager 均退出 0，各 312 个验证周期，无外部进程冲突。

### 3/10 · 门禁 1 至 3 通过

- dory2-01a28e82-target3 退出 0。$R/service3/report.json 中 diffs 为空，原生 LoopSpec 与 LCS 各 2/2，独立进程均退出 0。AR、DFLASH graph、eager 的 9 个自然输入在逐 token 和停止位置上分别一致，另各验证 3 个强制接受用例和 2 个采样用例。$R/service3/{graph,eager}/cycles.jsonl 分别包含 312 个周期、块位置、槽位、前缀、bonus、接受与提交数。采样时检查 q 归一化及 dense buffer 清零，greedy 不使用 q。
- $R/service3/sampling/evidence.json。Triton 验证 16384 次真实前缀（位置 1033，p 最大概率 0.38740042），未训练草稿在该位置的 q 与 p 无重叠，理论/实测接受率 0/0，最终分布与残差的最大概率差均为 0.00660208。合成分布 16384 次接受率 0.30017090，理论 0.30000001，残差最大差 0.00368653。131072 词表 BF16 含并列的 K=32 测试、FlashInfer、Triton 与 3 次 replay 通过。2 × 7 × 32 × 32 的 walk 24.23 µs，top‑k + walk Graph replay 85.94 µs（200 次均值）。
- dory2-01a28e82-fixture3 的 gate_train.cache 退出 0。14:26 UTC A10 仍有 8 个外部进程，A11 初查未见 retriever，八卡无计算进程，主机可用 1792 GiB，swap 使用 7 GiB，NFS 可用 5.3 TiB，/dev/shm 850 GiB。14:27:31 UTC 独立 GPU 检出 pull --ff-only origin loopspec-test 至 0873eb54c，退出 0。dory2-01a28e82-traincheck3 在各卡 preflight、lease 及 PID 监控下执行 CUDA_VISIBLE_DEVICES= python -u gate_train.py $R/gate2 $R/service3 $R/gate4-3 --gpus 0 1 2 3 4 5 6 7。日志 $R/logs/traincheck3.log 和 $R/gate4-3/*/torchrun.log。未启用正式训练。

### 3/10 · Gate 4 拒绝

- 正式训练未启动。$R/gate4-3/{first,resume,continuous} 的 torchrun 均退出 0。每卡驻留 TP1 原生 target，8 份 capture-provenance 验证通过。8192 长度、micro_bs 2、chunk 256，整卡采样最高 32731 MiB，训练进程 reserved 峰值 18341691392 bytes。step 2 消费 128 条，权重 9e9d1f55c22f522d010e360ea5b41862cb2007791c46ecae10602365d1852f78 在恢复时核验成功。两路均到绝对 8 步、512 条。
- gate_train.py:78 在比较完整训练权重时退出 1。恢复的 step 8 权重 ed2b8dd33b96e4f3ad19c6837aa80944f34b0d85a32176ebdcd9c381a66e6a32，连续路径 698b276db4a211ddb0c48e14f603c92c33456cda4605a1abd69d6f99a9caaed0。两路前两步指标完全相同，恢复后首次 loss 为 26.9744510651，对照为 26.9753360748。只读 CPU torch.load 检查 rank0..7 后确认所有调度器与 CPU、CUDA RNG 相同，主权重不等，详见 logs/diff43.log。
- 对照 $R/inductor/a11 中的 FlexAttention 编译记录，首次任务先处理 8192，随后 640 走动态 KV（IS_DIVISIBLE=False）。恢复从 640 开始，4736 的 KV 专门化为静态（IS_DIVISIBLE=True）。这是路径差异，因果关系待复验。

## 候选 4/10 · 修改前

只调整实验脚本的恢复行为与诊断。为训练进程启用 PyTorch 2.14 本地编译形状记录，按运行和 rank 隔离，检查点保存并在恢复前按 SHA 复原。独立启动的连续 8 步和 weights-only 仍从空记录开始。加入 smoke 输入及 features 摘要以排除数据游标或捕获漂移。保持 8192、GBS、两步后恢复、逐元素和整段指标相等要求，复跑 Gate 4。SGLang、SpecForge 核心、权重和采样推理均保持不变。

### 4/10 · 精确恢复和热启动

- 本地 ruff check --no-cache --select F,E9 *.py、git diff --check 退出 0。python -m pytest -p no:cacheprovider -q test_pipeline.py --tb=short 再次退出 0（6 passed，2.15s）。本地 torch 2.14.1 用两个不同长度验证 torch.compile 的逐任务形状记录写出。SpecForge 原生 build_lr_scheduler CPU 模拟完整 13588 步 constant 和 4689 步 cosine，退出 0。后者基础学习率 0.0003，原生实现第 234 步峰值 0.00030000003729628957，第 4689 步精确为 0.0。
- 1f47c9fd25b1df1ed37952adff77193ca8eae23c，git push、ls-remote、独立 GPU 检出 git pull --ff-only origin loopspec-test 和 SHA 验证退出 0。14:40 UTC 重新准入，A10 八卡占用，A11 八卡空闲。14:40:45 UTC tmux dory2-01a28e82-traincheck4 执行 CUDA_VISIBLE_DEVICES= python -u gate_train.py $R/gate2 $R/service3 $R/gate4-4 --gpus 0 1 2 3 4 5 6 7。日志 $R/logs/traincheck4.log。
- first、resume、continuous、warm 的 torchrun 均退出 0。整卡每两秒采样分别最高 32731、30873、32731、32731 MiB，单训练进程最大 allocated 16804948480 bytes。step 2 权重与上轮相同，恢复后第 3 步 loss 26.9753360748291 与连续路径相同。8 张卡的输入、标签掩码、target 特征、优化器（含主权重）、LR 调度器和随机状态、恢复段指标与验证结果逐项一致。两条路径的 step 8 权重均为 698b276db4a211ddb0c48e14f603c92c33456cda4605a1abd69d6f99a9caaed0。结论支持恢复编译形状记录解决本例分叉。
- $R/seed-checkpoints/smoke-gate4-4 备份后验证 weights-only，warm/init-check.json 的摘要完全相同，额外完成 1 步。临时 canonical 的 config.json 为 f342ee7227e070dbce0f1d126072d57a86acff757b125ac88ba3b4f58eba7629，model.safetensors 为 f119e34d3c3d8fe5203dded9c44c020d2ea71d3c2c11fb65eb920ab0fcecd83a。SpecForge CLI 自证两个包均从当前独立检出加载。
- 14:57 UTC 前临时模型由真实 DFLASH 服务加载，同 UUID 下 31/1025/2049 各 greedy 和 sampling 共 6 条均完成验证。gate_train.py 退出 0，$R/gate4-4/report.json SHA-256 7d0d5ebc1c3f0dc603a6500f9a1bd5b5075beb676a0d9b5e30111b1b6e7217a6，临时 model.safetensors SHA-256 ace185ce99b2e49741a6ed749a47e3d34bd06ec6d95042c47fbce4c11d069f10。四项前置门禁均通过。

### 4/10 · 正式 Stage 1 准入

14:57:18 UTC A10 仅 GPU 6 空闲，不能满足已验证的八卡布局。14:57:20 UTC A11 八张 A100 空闲，无外部 compute、无 retriever，GPU 显存 0–4 MiB，主机可用 1784 GiB，swap 7 GiB 已用，NFS 可用 5.2 TiB。重新检查分支、包路径、门禁、SHA、数据与 W&B 身份后才可执行正式训练。计划命令为 CUDA_VISIBLE_DEVICES= python -u formal.py 1 $R/gate4-4 epoch1-r4 --gpus 0 1 2 3 4 5 6 7，内部 torchrun 明确 --wandb-mode online --wandb-project dory-1.0-4b-dflash2。tmux dory2-01a28e82-stage1r4，独立总日志 $R/logs/stage1r4.log。

### 4/10 · Stage 1 正式运行

149ea7130dbd98e78e007d054ea91d8b1c734ad3 在 loopspec-test push、ls-remote、A11 pull --ff-only 和 SHA 核验均退出 0。2026-12-19 14:57:58 UTC 按上项命令创建 tmux dory2-01a28e82-stage1r4，启动返回 0，训练退出码待完成后核对。独立检查路径 $R/evidence/epoch1-r4/{audit,gates}.json。训练目录 $R/checkpoints/epoch1-r4（torchrun.log、training.jsonl、gpu.jsonl 和各 rank 的 capture-provenance）。项目 dory-1.0-4b-dflash2，[W&B d6d5da39](https://forge.coreweave.com/wandb/529513043-tsinghua-university/dory-1.0-4b-dflash2/runs/d6d5da39)。独立 CPU 端 wandb.Api().run(...).scan_history 检查退出 0，见 $R/logs/wb1b.log。已从在线服务读回 step 0 全部 1218 条验证，loss 14.54290676，acc 0，及 steps 1–3 的 loss 与学习率。下一步持续检查训练、验证和 checkpoint 文件，确认完整退出并复核 W&B 后才可发布。

- 15:26 UTC 网络超时。原 X5、A10、A11 会话分别退出 255，三个 socket 的 -O check 都确认失效。等待超过 30 秒后重新建立唯一 X5 和经其 -W 通道的 A10/A11 主连接，保留原 socket 命名。新 X5 PTY 13429、shell 443147、master 79979，A10 PTY 37476、shell 1696492、master 80009，A11 PTY 5990、shell 295013、master 80016。15:28:17 UTC 核实原 tmux 持续执行，step 290，未重新启动任务。
- 15:49 UTC step 518，33152 条。固定 128 条快速验证 step 250/500 的 loss 为 6.689761/5.735805，acc 为 0.152747/0.211669，训练指标 accepted_draft_tokens 为 0.619945/1.004044。独立 gate_train.check_files(step-0000500) 和 W&B API 回查均退出 0，$R/logs/{ck500,wb500}.log。实际权重摘要 f1b93d6d68ff17b3cf06c3967868cbf7b7deefc69a8d0c11af629597a83e1db8，canonical/model.safetensors SHA-256 e9ddabed333a565c436548f349c569a6313c432d8d24faea1900f9ff771e2323，8 份 rank 状态和 8 份形状记录均通过。
- 12-19 17:20 UTC 第 1501 步，96,064 条，step 1500 快速验证 loss 4.360814、acc 0.350016。20:21 UTC 第 3388 步，$R/logs/wb3386.log 的 API 已确认 3384，step 3250 快速验证 loss 3.877681、acc 0.396742。12-20 01:31 UTC 第 6213 步，397,632 条，step 6000 快速验证 loss 3.632301、acc 0.421937。05:31 UTC 第 8783 步，562,112 条，已有 36 次验证、17 个完整断点，step 8750 验证 loss 3.512856、acc 0.433432。进程监控持续启用，线上曲线随训练上传。

### 4/10 · Stage 1 完成

- 版本 149ea7130dbd98e78e007d054ea91d8b1c734ad3 固定至导出，期间 75182233d 仅追加记录和线上链接并推送，不在训练中切换检出。12-20 05:31 UTC，ck8500 和 wb8783 两次独立核验退出 0。10:32 UTC 第 12033 步训练 770112 条。12:54 UTC 达到第 13588 步，最后两步累计 869568 和 869630 条，尾批 62。12:55 UTC 正式任务及 torchrun 均退出 0，W&B 发送器 finished 和 13588，全量 val 1218。记录至最后一步的累计时间 78657.12 秒，11.0560 样本/秒，整卡每两秒采样最高 36973 MiB。
- 权重摘要 bfdda3ab240114b807ebccadf3621b8ea083d79f18102aa46898147023efcb91。canonical/config.json SHA-256 f342ee7227e070dbce0f1d126072d57a86acff757b125ac88ba3b4f58eba7629，canonical/model.safetensors SHA-256 e7363080e76181953268a3f3af8fc191b862a34b1fcba51d44dd9481253e191c。[W&B 曲线](https://forge.coreweave.com/wandb/529513043-tsinghua-university/dory-1.0-4b-dflash2/runs/d6d5da39) 共 56 个验证点，明细见 [RESULTS.md 的 Stage 1 表](RESULTS.md#stage-1-验证曲线)。step 0 和 13588 全量 loss 14.542907 → 3.476485，CE 14.542664 → 2.652068，acc 0 → 0.436065，accepted_draft_tokens 0 → 2.578209。
- A11 GPU UUID 为 GPU-7ec706d4-ff8b-5a41-ae89-0ea2488746de、GPU-a60cb678-4cad-2398-4792-51350e82fc83、GPU-ad5d9cfb-e3d2-310e-1371-9a1666fcbdd9、GPU-5ee22192-4a69-c09b-7d2b-03ce1c64e608、GPU-4744fc85-f2c7-28cf-7122-b2eb49639b41、GPU-b05e21bb-50bb-3e8e-e8a5-3dba8e0bd24c、GPU-14379b9a-07a2-0406-94ca-368a777cd712、GPU-9a38aceb-c791-48f7-802f-58e1df195ee3。12:55:55 UTC A10 八卡均占用。A11 无 compute、无 retriever，0–4 MiB，主机可用 1788 GiB，swap 使用 7 GiB，NFS 可用 4.7 TiB。12:56:04 UTC tmux dory2-01a28e82-pub1r4 执行 CUDA_VISIBLE_DEVICES= python -u export_dory.py $R/checkpoints/epoch1-r4 $R/gate2 0，日志 $R/logs/pub1r4.log。

### 4/10 · Stage 1 发布

- W&B 服务端 finished，scan_history 逐步确认 1–13588 的 train/loss 和 train/lr 齐全。检查正式训练退出、完整 source、样本和 epoch 游标、验证、canonical 权重与配置摘要后进行 CLI 转换。A11 GPU 0 的 DFLASH 使用独立候选重新加载，短输入与 1025、2049 长输入各跑 greedy、sampling，6 条成功。服务退出 0，无冲突，详见 $R/evidence/reload-1-1899830/{reload,exit}.json。12:59 UTC，pub1r4 退出 0。$R/evidence/stage1-export.json 的 SHA-256 为 d67b7f4769f2211b158413c6af4f18005357a39753ea3935b114de48de80d6e8。
- 发布目录 /homes/ruoxi07/models/NVIDIA-Nemotron-Labs-Dory1.0-4B-DFlash2，model.safetensors SHA-256 66763489ad9b3e246c35f219131869286155fc37e67792c2a4c0364ef7aef79e，config.json SHA-256 07be7a2c047b17ecd54a8cb34642ef28e89bd6a7974612f8f38ff50c7240416f。共 6 个文件，无额外 mask_embedding.pt。$R/seed-checkpoints/epoch1 独立备份包括 20 个文件，完整摘要清单 epoch1.sha256.json 的 SHA-256 为 da37521d5eb75687d570c6e9e2ae88f1962bcbdf144241bccfa6afb604ad6132，model.pt 为 7d87ac9b03a8fb25581ee39fff5ac4554776031636d6e772e3fcc72a75122972，complete.json 为 ed221974ec25f90b23c0ce9c6275edf8c2168789159485e4147fd8a0dc98b3c1。

### 4/10 · 四圈 AR 生成

12-20 13:01:40 UTC A10 八卡均占用、9 个计算进程。A11 八张卡 0–4 MiB，无 compute、无 retriever，主机可用 1787 GiB，swap 占用 7 GiB，/dev/shm 可用 850 GiB，NFS 4.7 TiB。13:01:49 UTC 在 149ea7130dbd98e78e007d054ea91d8b1c734ad3 启动 tmux dory2-01a28e82-roll4，命令 CUDA_VISIBLE_DEVICES= python -u generate_onpolicy.py --gpus 0 1 2 3 4 5 6 7，启动返回 0。八个独立 TP1、每路最多 16 条，Dory 原生 AR、8192 上下文、最多生成 4096，T=1、top_p=.95、top_k=-1，保留终止 ID 2/11。$R/trajectories/contract.json SHA-256 为 f54c8ab693d2b1869d668fae397ad3d6ca09594069bfa8cd0e4f12a871212085，日志 $R/logs/roll4.log。后续需从合格候选中分层抽样，再进行整套跨阶段审计与真实种子验证。

### 4/10 · 轨迹生成完成

- 102af8ad19037f0a503f2b7b526d56f6c6b6c688 仅记录 Stage 1 验证、发布与轨迹生成，push 和 ls-remote 退出 0。运行时继续固定已过门禁的 149ea7130dbd98e78e007d054ea91d8b1c734ad3。12-21 18:07 UTC 本地和 origin 的 loopspec-test 已由其他工作前进至 6f4cbab9a63b05b5edc7ee7036e3e18a4acffda7。确认本任务的四处核心、实验目录及依赖脚本未被修改，保留其他工作，不将新运行时拉入本次训练及评测。SpecForge test 本地、origin 与 A11 仍为 74ba268618455eeee36bdbfee3d99aea989c2bef。
- 12-20 13:04 UTC 8 个 AR 服务均为 16 并发、Graph replay。14:09 UTC 各取开头 600 条，4800 个唯一 ID，4789 条合格，11 条输出匹配评测集被拒，mask 冲突 0。18:06:28 UTC（12-21）roll4 退出 0，8 张独立 UUID，全部服务退出 0 且无冲突，最长运行 104591.35 秒。8 个分片分别为 12927、12932、12929、12943、12934、12939、12942、12948 条，共 103494 条。完整提示和输出 ID、完成原因、质量标签及各路命令见 $R/trajectories/{0..7}/run-*/。生成前后核验 Stage 1 模型和种子。
- 12-21 18:06:56 UTC tmux dory2-01a28e82-build4 执行 CUDA_VISIBLE_DEVICES= python -u build_onpolicy_cache.py，启动返回 0，日志 $R/logs/build4.log。逐条对照冻结的提示池和模板，复核输出、停止、质量标签与唯一性，再按 20261219 随机种子分层抽样。

### 4/10 · Stage 2 数据核查与换机

- 12-21 18:08 UTC，因 Transformers 5.19.0 报 Mistral 正则提示，另启 CPU tmux rawids4，从 checkpoint 直接用 tokenizers.Tokenizer.from_file 加载 tokenizer.json，按原模板启用思考且不重复添加特殊符号。7 套源共 9184 条文本（含 MT-Bench 两轮分别检查）与全部 103494 条实际生成提示的 ID 逐个完全相同，退出 0。保留原始分词与警告。日志 $R/logs/rawids4.log。
- build4 退出 0。103494 条剔除 376 条命中评测规则、29 条长度或尾部退化和 25 条自然终止未闭合样本。有效训练候选 102008、验证 1056，分层后 100000、1024，分别 326794490、3408556 token，最长 6143、6107，mask 冲突均为 0。$R/datasets/onpolicy100k/manifest.json SHA-256 1a0941c316b2fcad8ad883e51beb0d9e8c94b3308435c95b2f74f23272e6e529。训练数学/代码/推理/对话 30000/20000/25000/25000，验证各 256。按预定策略保留 4096 截断，未人为补闭合或终止符。
- 18:22:18 UTC，A10 八张 A100-SXM4-80GB 均 0 MiB，compute 和 pmon 无占用，端口可用，主机可用 1939 GiB，swap 使用 7 GiB，/dev/shm 可用 989 GiB，NFS 可用 2.9 TiB。与 A11 同为 570.195.03 驱动及 EPYC 7763，按优先级改用 A10。复核共享的 $S、$F、$P、.netrc 权限、Gate 4 和新缓存 SHA。18:22:41 UTC tmux dory2-01a28e82-target4a10 执行 CUDA_VISIBLE_DEVICES= python -u preflight.py $R/gate4a10 和 CUDA_VISIBLE_DEVICES= python -u gate_target.py $R/gate4a10 0，独立保留 A10 UUID 和重载输入。
- 18:23 UTC，A10 额外单独复核 labels4 退出 0。逐条读取 TokenCache，验证前缀含 12 且不监督、输出全部监督，无内嵌 2/11，无 18，非自然终止均恰为 4096。训练 312890428 个监督 token，50096 条自然结束，49904 条截断，截断中 5453 条已含 13，44451 条在思考闭合前截断。验证 3271233 个监督 token，484 条自然结束，540 条截断，其中 55 条已含 13。日志 $R/logs/labels4.log。

### 4/10 · A10 准入重试及正式 Stage 2 入口

- target4a10 的 CPU 校验和 AR 均通过，AR 退出 0，无争用。AR 退出文件时间 18:25:56.561 UTC，捕获目录创建时间 18:25:56.563 UTC。随后 devices.py:55 准入发现 GPU 0 利用率 9%，显存 0 MiB，compute 与 pmon 均无进程，拒绝启动捕获，target4a10 退出 1。与上一个任务结束后的短时采样一致，保留首次证据。18:26:37 UTC 复核 8 卡均 0 MiB、0%，无其他计算。未放宽准入、未改代码。
- 18:26:50 UTC tmux dory2-01a28e82-target4a10b 在 $R/gate4a10b 复跑同一 preflight.py 和 gate_target.py。CPU、独立 AR 和捕获均通过，退出 0。物理 GPU-28724466-676c-013c-747a-ae88ed3f11ec，relative_l2=0.0016579223453723323，heads_equal、hook_exact、logits_unchanged 为真，层 7、47、67、87、94。$R/logs/target4a10b.log。
- 18:30:56 UTC A10 八卡 0 MiB、0%，无 compute，主机内存可用 1937 GiB，swap 占用 7 GiB，可用 /dev/shm 989 GiB、NFS 2.9 TiB。18:31:00 UTC tmux dory2-01a28e82-stage2r4，CUDA_VISIBLE_DEVICES= python -u formal.py 2 $R/gate4-4 onpolicy-r4 --gpus 0 1 2 3 4 5 6 7，入口启动返回 0。$R/logs/stage2r4.log。先查环境、门禁、两阶段全部缓存及防泄漏，再验证真实种子 weights-only 单步，成功后从同一种子独立训练。

### 4/10 · Stage 2 开训

- $R/evidence/onpolicy-r4/audit.json SHA-256 d521271032014bf29e9789e2c1c183680e0ca36c5740dbbc8ca667d361f0004a。两阶段共四份缓存均复验通过，mask 18 冲突 0，验证用户、对话组与训练集的交集均 0，评测排除及冻结清单 447346e255fb6c2d7d269393a039c4e648be64826941232ebe9ab1135140fbb5 关联通过。$R/evidence/onpolicy-r4/warm 从真实 Stage 1 种子第 13588 步只加载权重，单步退出 0，最高 32623 MiB。gates.json SHA-256 f3601bc606c1255afcf0ced1c2050482511f104b29bcb65cf58236f2a163047e。
- 12-21 18:35 UTC 再次校验种子与发布目录后启动 $R/checkpoints/onpolicy-r4。warm 和正式进程的 init-check.json 均通过，摘要均为 bfdda3ab240114b807ebccadf3621b8ea083d79f18102aa46898147023efcb91。A10 八卡 UUID 为 GPU-28724466-676c-013c-747a-ae88ed3f11ec、GPU-148b5edb-ba34-b6a7-fbdd-17480baea43f、GPU-7d4b6573-1ea1-7389-a083-e9eb003347cd、GPU-70c9272b-3d2a-e46d-bf9b-411e3f17870c、GPU-575dd5f1-b403-133c-30e6-0b044cde33d7、GPU-82009e07-07c1-3a6c-5613-df2e45f63980、GPU-cb6f61c7-9ca8-fe07-b00e-6f4b177a93e6、GPU-e6c98e24-0316-204b-2aa5-a657d5b7a113。每卡 2 条，累积 4 次，chunk 256，GBS 64。全新优化器与 cosine 调度器，3 轮，每轮 1563 步，基础学习率 0.0003，预热比例 0.05，最低比例 0。正式命令含 --wandb-mode online --wandb-project dory-1.0-4b-dflash2。[W&B 1b646b2e](https://forge.coreweave.com/wandb/529513043-tsinghua-university/dory-1.0-4b-dflash2/runs/1b646b2e)。在第 0 步先验证新旧两套验证集。
- 额外 W&B 核对。初次 CPU 查询 wbval1 把非验证步的空值行也作为验证记录计数，断言退出 1。wbval1b 检查 API 原始空值后按非空记录对齐，56 个验证点的样本数、loss、CE、acc、accepted_draft_tokens 与本地报告一致，退出 0。$R/logs/wbval1b.log。

### 4/10 · Stage 2 前两轮

- 数据与开训记录 35dcc32ddb8fb28cb14559a3fa23cd6681b42311 已 push，ls-remote 一致，退出 0。12-21 18:45 UTC $R/logs/wb2b.log 的 W&B API 回读退出 0。第 0 步 1024 条新验证 loss 4.939734、acc 0.306740、accepted_draft_tokens 1.757349。原验证 1218 条 loss 3.476485、acc 0.436065、accepted_draft_tokens 2.578209，复现 Stage 1 末值。实际第 234 步原生调度器峰值 0.00030000003729628957。第 250 步快速验证 loss 4.059309，acc 0.369478。
- 23:02 UTC，独立运行 gate_train.check_files(step-0000500)，32000 条，摘要 6b839f77efdf45dca9dd2d4c9ce423ff657a31395728d71f73cfa7834f0253ec。W&B API 回读至 748，$R/logs/{opck500,opwb750}.log 均退出 0。第 750 步快速验证 loss 3.831100、acc 0.389321。
- 12-22 04:02 UTC，第一轮尾批为 99968 → 100000，第 1563 步全量 1024 条验证 loss 3.634751、acc 0.409178、accepted_draft_tokens 2.441202。10:02 UTC 2662 步，170336 条。13:03 UTC 第二轮尾批 199968 → 200000，第 3126 步全量验证 loss 3.523812、acc 0.419947、accepted_draft_tokens 2.520161。独立复核该步断点权重摘要 71ad896fbbb30431e2ccdbbdd75ecc7786c4909438713d73688fb4664014bc4b、8 份 rank 状态与 8 份编译记录，W&B API 回读至 3165。$R/logs/{opck3126,opwb3167}.log 均退出 0。

### 4/10 · Stage 2 完成

- 12-22 19:03 UTC 4206 步 269120 条，学习率 8.6170233e-6。21:50 UTC 达到 4689 步，299968 → 300000，学习率 3.729628956381203e-11 → 0.0，epoch_cursor=3，step_in_epoch=0。累计至最后一步 97511.10 秒，3.07657 样本/秒，整卡最高 37399 MiB。约 21:56 UTC 正式 torchrun 和 formal.py 均退出 0，末步检查点 $R/checkpoints/onpolicy-r4/step-0004689。
- 实际权重摘要 479369cc33726a0a0324cf95d3ea9df39766cafbb099467d12d53f9723d2d435，canonical/config.json SHA-256 f342ee7227e070dbce0f1d126072d57a86acff757b125ac88ba3b4f58eba7629，canonical/model.safetensors SHA-256 63e349b871e93de29805cdfe0c6ec58faedabfe6255326063264e4bf11680dbc。[W&B 完整记录](https://forge.coreweave.com/wandb/529513043-tsinghua-university/dory-1.0-4b-dflash2/runs/1b646b2e)，服务端 finished，4689。另用 API 比较每个验证点样本数、loss、CE、acc、accepted_draft_tokens，22 个新验证点及 2 个原验证点全部一致，$R/logs/wbval2.log 退出 0。
- [Stage 2 验证曲线](RESULTS.md#stage-2-验证曲线)。新验证集 1024 条，loss 4.939734 → 3.500788，CE 3.895072 → 2.638758，acc 0.306740 → 0.422453，accepted_draft_tokens 1.757349 → 2.540927。原验证集 1218 条回退，loss 3.476485 → 3.786600，CE 2.652068 → 2.874931，acc 0.436065 → 0.397969，accepted_draft_tokens 2.578209 → 2.271971。所有表格从原始 JSON 直接取六位，纠正 Stage 1 先取七位再取六位造成的末位差异。
- 21:57:07 UTC A10 八卡 0 MiB、0%，无 compute，主机可用 1941 GiB，swap 使用 7 GiB，/dev/shm 可用 989 GiB，NFS 2.5 TiB。21:57:19 UTC tmux dory2-01a28e82-pub2r4，CUDA_VISIBLE_DEVICES= python -u export_dory.py $R/checkpoints/onpolicy-r4 $R/gate4a10b 0，日志 $R/logs/pub2r4.log。

### 4/10 · Stage 2 发布和配对准入

- pub2r4 退出 0。W&B API 复核 1–4689 步 loss、lr 与终值 0.0，独立审计 canonical 摘要、配置与样本游标。SGLang DFLASH 在 A10 GPU-28724466-676c-013c-747a-ae88ed3f11ec 上重载，31/1025/2049 各 greedy、sampling，共 6 条，退出 0，无争用。$R/evidence/reload-2-2294747/{reload,exit}.json，$R/evidence/stage2-export.json SHA-256 b8b6528614e81e63b97b24a124d8ee52fcc179d05649880a6e4f79708c5343af。
- /homes/ruoxi07/models/NVIDIA-Nemotron-Labs-Dory1.0-4B-DFlash2-onpolicy100k 下的 model.safetensors SHA-256 为 6f2e9b8cdce5349bfa0a721174798ab6b229770f95f6c03968b05a1ef170a754，config.json 为 07be7a2c047b17ecd54a8cb34642ef28e89bd6a7974612f8f38ff50c7240416f。保护检查核实 Stage 1 六个文件及种子二十个文件的摘要均未改变，stage1-export.json 仍为 d67b7f4769f2211b158413c6af4f18005357a39753ea3935b114de48de80d6e8，另用 sha256sum 单独核对 Stage 1 模型 66763489ad9b3e246c35f219131869286155fc37e67792c2a4c0364ef7aef79e。
- 12-22 22:01:42 UTC A10 八卡 0 MiB、0%，无 compute，GPU 0 的 pmon 为空，主机可用 1942 GiB、swap 使用 7 GiB、/dev/shm 可用 989 GiB、NFS 2.5 TiB。22:01:48 UTC 固定 149ea7130dbd98e78e007d054ea91d8b1c734ad3，tmux dory2-01a28e82-eval4，CUDA_VISIBLE_DEVICES= python -u eval_compare.py $R/results/paired-r4 0。总日志 $R/logs/eval4.log。按 AR、Epoch 1、OnPolicy 的顺序依次独立起服务，每次准入并核对物理 UUID。

## 候选 5/10 · 仅补充诊断，修改前

1. 目的。第 4 轮长输出中 Epoch 1 的开头 16 条 greedy 只有 5 条与 AR 严格相同，短门禁不能代表长输出。定位首差是否发生在前两候选分数接近的位置，保留无法解释的差异。第 4 轮原始配对按原计划继续。
2. 步骤。只读三路原始输入和输出，重跑含首差的 greedy 批次。开启 SGLang 原生 return_logprob 后核实相同输入、首差前缀和该步实际 winner，取两侧目标候选分数与间距。首差位置从 0 开始。重放未复现、候选不齐或仅停止不同均单列。
3. 范围。仅本目录 audit_parity.py 和文档。保持核心与服务参数、训练、发布物、原始比较和原始数据不变。诊断脚本通过单独的辅助检出拉取，仍从原实验检出加载全部运行时。
4. 标准。每条原始差异都计入统计。输出原始位置和两侧候选 ID、重放复现标志及能取得的目标分数，不覆盖原始 parity 或重算吞吐。
5. 风险。诊断请求开启计分会改变时序，特别是并发成批。只对前缀和选词均复现的首差解释候选分数，不能把分数差直接归因为某个内核。保留独立日志和代码版本。
6. 验证。本地 ruff、解析与人工构造的提取样例、pytest，Git 仅 loopspec-test。原评测结束后按同一 UUID 准入，tmux 内运行 CUDA_VISIBLE_DEVICES= python -u audit_parity.py <原始目录> <新目录> 0，核对记录数、前缀、top logprob 和各服务退出码。

- 前项文档 d7c605456e408947e0b629103caa06d0c229a7ea 已 push 和 ls-remote 确认，退出 0。补充诊断在本地 ruff format --no-cache audit_parity.py、ruff check --no-cache --select F,E9 *.py、5 个构造提取断言及 python -m pytest -p no:cacheprovider -q test_pipeline.py --tb=short 均退出 0，6 passed（2.41s）。仅对出现 token 首差的批次用非流式 /generate 请求 top_logprobs_num=8，原输入、生成上限、模型与采样参数不变。诊断不纳入性能统计。

### 4/10 评测中断与 5/10 诊断准备

- 诊断脚本 ebe428d06355df6ca311074f49ab86260b4a6e1d 的 push、ls-remote、A10 辅助独立检出 /homes/ruoxi07/repo/sglang-01a28e82-dory-data（下称 $SD）git pull --ff-only origin loopspec-test 均退出 0。原服务 $S 仍为 149ea7130，没有在运行中切换。第 5 轮本地 CPU 验证通过，尚未开新服务，诊断须等完整三路评测。
- $R/results/paired-r4 的 AR 和 Epoch 1 各成功 192 批、608 请求，两个服务均退出 0 且无争用。Epoch 1 严格 greedy 91/304，suite48 为 5/48，停止不同 2 条。12-22 23:22:36.060922 UTC，epoch1/exit.json 落盘。23:22:36.063922 UTC 创建 onpolicy 目录，随后 devices.py:55 读到显存 0、无 compute 和 pmon 客户端、利用率 100%，拒绝开服，eval4 退出 1。第三路未启动，原目录完整保留，不与其他运行拼表。23:29:05 UTC 查 A10 八卡利用率 0 且均空闲。

## 候选 6/10 · 评测服务切换，修改前

1. 目的。避免本任务刚释放 GPU 时上个利用率样本仍在统计窗口内，继续严格要求完全空闲。
2. 步骤。仅在关闭上一服务和下一次准入之间增加 4 秒等待。辅助检出提供实验入口，服务与全部依赖沿用 149ea7130，入口版本单独记录。
3. 范围。本实验 eval_compare.py 和记录，复用第 5 轮未改动的 audit_parity.py。不改模型、服务、准入、内核、数据、主指标及计时窗口。
4. 标准。在新目录从头完成相同 UUID 三路各 192 批，检查满宽 Graph、retractions、首差、区间和模型 SHA。独立复验 greedy 分歧，未复现的照实报告。
5. 风险。等待期间可能有其他客户使用该卡，逐服务保持原准入、lease 和进程守护。原始首次结果不拼接。
6. 验证。本地 ruff、pytest，核对 diff 与两份运行时检查点。只通过 loopspec-test 拉到 $SD。A10 重新准入，tmux 独立执行 eval_compare.py $R/results/paired-r6 0，成功后用 audit_parity.py 核验。

### 6/10 · 完整重测启动

- ruff format --no-cache eval_compare.py、ruff check --no-cache --select F,E9 *.py、python -m pytest -p no:cacheprovider -q test_pipeline.py --tb=short（6 passed，2.27s）、git diff --check 均退出 0。ca9969071e2e58039c727efefba8ccb46c596036 的 push、ls-remote 和 $SD 上的 git pull --ff-only origin loopspec-test 退出 0。两份发布报告的 SHA-256 与发布时相同，$S 仍为 149ea7130dbd98e78e007d054ea91d8b1c734ad3。
- 12-22 23:30:17 UTC，A10 八卡 0 MiB、0%，无 compute，pmon 检查 GPU 0 无客户，UUID GPU-28724466-676c-013c-747a-ae88ed3f11ec。主机可用 1942 GiB，swap 使用 7 GiB，/dev/shm 和 NFS 分别可用 989 GiB、2.4 TiB。$XD 表示 $SD 下的同名实验目录。23:30:23 UTC，tmux dory2-01a28e82-eval6 在原 $S 实验目录 source ./env.sh 后执行 CUDA_VISIBLE_DEVICES= python -u $XD/eval_compare.py $R/results/paired-r6 0。$R/logs/eval6.log。

### 6/10 · 配对结果

- 第 4 轮和第 6 轮计划去掉新增加的 driver 字段后逐项相同。A10-0 按 AR、Epoch 1、OnPolicy-100k 的顺序重测。12-23 01:18 UTC 完成，三服务退出 0 且 contested=null，eval6 退出 0。共 576 批 1824 请求，每种方法每种模式 96 批 304 请求。另用独立读取逐批断言同机 UUID、输入、采样参数、终止 ID、宽度和时钟。每批满宽 Graph 有记录，满宽时间均为正，retractions 总数 0。运行前后发布文件和种子检查均通过。
- 主指标 suite48 采样。解码 tok/s 为 33.61、35.69、53.73，e2e tok/s 为 33.30、35.34、52.87。OnPolicy / Epoch 1 为 1.505×，配对 95% 区间 [1.430, 1.589]。OnPolicy / AR 为 1.599× [1.497, 1.712]。B=8 相对 AR 的区间跨过 1，B=16 仅有 0.684×。采样套件各有 46/46/47 条达到 512 token 上限，不能外推至完整回答质量。
- 表中为整批解码 tok/s 和按批配对 10000 次的比值区间，随机种子 20261219。每批解码从全批最晚首 token 到最后响应。接受率为总接受数 / 总提议数，平均长度为去掉首 token 后的输出数 / 活跃行验证次数。[分项耗时、token 及完整定义](RESULTS.md#分项耗时和-token)。

#### Sampling

| 组别 | AR | Epoch 1 | OnPolicy | Epoch 1 / AR | OnPolicy / AR | OnPolicy / Epoch 1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| suite48 | 33.61 | 35.69 | 53.73 | 1.062 [1.005, 1.120] | 1.599 [1.497, 1.712] | 1.505 [1.430, 1.589] |
| B1 | 33.84 | 33.84 | 55.57 | 1.000 [0.851, 1.199] | 1.642 [1.315, 2.090] | 1.642 [1.334, 2.088] |
| B2 | 63.26 | 76.30 | 115.01 | 1.206 [1.079, 1.355] | 1.818 [1.653, 2.040] | 1.507 [1.327, 1.704] |
| B4 | 123.27 | 109.44 | 188.32 | 0.888 [0.824, 0.967] | 1.528 [1.440, 1.626] | 1.721 [1.581, 1.878] |
| B8 | 241.88 | 165.69 | 248.92 | 0.685 [0.649, 0.727] | 1.029 [0.971, 1.099] | 1.502 [1.401, 1.600] |
| B16 | 465.31 | 211.44 | 318.49 | 0.454 [0.428, 0.481] | 0.684 [0.664, 0.704] | 1.506 [1.404, 1.609] |
| smoke7 | 33.97 | 37.69 | 56.75 | 1.109 [0.992, 1.266] | 1.670 [1.488, 1.902] | 1.506 [1.442, 1.585] |

| 组别 | Epoch 1 接受数 / 提议 | 接受率 | 平均长度 | OnPolicy 接受数 / 提议 | 接受率 | 平均长度 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| suite48 | 14393 / 70413 | 20.44% | 2.424 | 17897 / 46613 | 38.39% | 3.674 |
| B1 | 1060 / 6916 | 15.33% | 2.065 | 1471 / 4088 | 35.98% | 3.493 |
| B2 | 2521 / 11102 | 22.71% | 2.573 | 3108 / 7133 | 43.57% | 4.004 |
| B4 | 4748 / 24255 | 19.58% | 2.355 | 6101 / 14924 | 40.88% | 3.827 |
| B8 | 9727 / 46599 | 20.87% | 2.452 | 12087 / 30464 | 39.68% | 3.750 |
| B16 | 20125 / 88704 | 22.69% | 2.576 | 24409 / 59507 | 41.02% | 3.840 |
| smoke7 | 1116 / 6566 | 17.00% | 2.175 | 1432 / 4361 | 32.84% | 3.274 |

#### Greedy

| 组别 | AR | Epoch 1 | OnPolicy | Epoch 1 / AR | OnPolicy / AR | OnPolicy / Epoch 1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| suite48 | 33.90 | 38.93 | 58.43 | 1.148 [1.086, 1.214] | 1.724 [1.621, 1.833] | 1.501 [1.438, 1.571] |
| B1 | 34.27 | 53.22 | 85.22 | 1.553 [1.410, 1.713] | 2.486 [2.251, 2.751] | 1.601 [1.479, 1.741] |
| B2 | 64.49 | 75.94 | 117.47 | 1.177 [1.051, 1.358] | 1.821 [1.666, 2.075] | 1.547 [1.429, 1.653] |
| B4 | 125.60 | 129.38 | 190.69 | 1.030 [0.936, 1.159] | 1.518 [1.431, 1.618] | 1.474 [1.369, 1.558] |
| B8 | 246.80 | 178.47 | 275.80 | 0.723 [0.687, 0.770] | 1.118 [1.055, 1.187] | 1.545 [1.501, 1.591] |
| B16 | 478.07 | 225.12 | 343.14 | 0.471 [0.454, 0.490] | 0.718 [0.696, 0.746] | 1.524 [1.481, 1.563] |
| smoke7 | 34.26 | 40.61 | 59.63 | 1.185 [1.046, 1.354] | 1.741 [1.441, 2.127] | 1.468 [1.367, 1.615] |

| 组别 | Epoch 1 接受数 / 提议 | 接受率 | 平均长度 | OnPolicy 接受数 / 提议 | 接受率 | 平均长度 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| suite48 | 15214 / 65765 | 23.13% | 2.611 | 18378 / 43386 | 42.36% | 3.949 |
| B1 | 1377 / 4746 | 29.01% | 3.009 | 1631 / 2947 | 55.34% | 4.846 |
| B2 | 2565 / 10766 | 23.83% | 2.653 | 3105 / 7028 | 44.18% | 4.064 |
| B4 | 5063 / 22176 | 22.83% | 2.576 | 6090 / 15134 | 40.24% | 3.774 |
| B8 | 10462 / 41839 | 25.01% | 2.730 | 12590 / 27258 | 46.19% | 4.191 |
| B16 | 20499 / 86345 | 23.74% | 2.646 | 24890 / 56329 | 44.19% | 4.056 |
| smoke7 | 1182 / 6139 | 19.25% | 2.326 | 1471 / 4137 | 35.56% | 3.452 |

#### 严格 parity

| 组别 | Epoch 1 一致 | 首差中位位置 | 停止差 | OnPolicy 一致 | 首差中位位置 | 停止差 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| suite48 | 5/48 | 173 | 2 / 2 | 3/48 | 141 | 1 / 2 |
| B1 | 6/8 | 151.5 | 0 / 0 | 4/8 | 122.5 | 0 / 0 |
| B2 | 9/16 | 194 | 0 / 0 | 7/16 | 86 | 0 / 0 |
| B4 | 7/32 | 73 | 0 / 0 | 6/32 | 81.5 | 0 / 0 |
| B8 | 19/64 | 81 | 0 / 0 | 18/64 | 93 | 0 / 0 |
| B16 | 38/128 | 86 | 0 / 0 | 34/128 | 81 | 0 / 0 |
| smoke7 | 5/8 | 228 | 0 / 0 | 2/8 | 87 | 0 / 0 |

严格比对 token 序列和停止条件。首差位置从 0 开始，停止差两数为原因不同、长度不同。第 6 轮分别 89/304、74/304 一致，首差共 215 和 230 条。第 4 轮与第 6 轮的 AR 自身为 244/304，Epoch 1 自身为 234/304，两路都在 suite48、smoke7、B1、B2 完整复现。未用第 4 轮成绩替换任何一项。

#### A10 原始证据

$R/results/paired-r6 下原始输入 ID、输出 ID、采样参数、每批时间事件、停止信息和全部差异均保留。各文件 SHA-256 如下。

| 文件 | SHA-256 |
| --- | --- |
| plan.json | 7a4dd843a19a4a68248c40bb49893bca8c9988d0fcafda3e5fc5a8bc60859c37 |
| ar-histories.json | 047de36eba962846d681cbff0ce31dc418bb1f14bde05114a7749aa2f2678f95 |
| ar/batches.jsonl | b28f56e094036cb51855c6adecda106c9176d6f45e5c90e4624b01e5edce4311 |
| epoch1/batches.jsonl | 24f6312dab5f8a244674f365648c40a09ef473abae17f5b6636a195807ebe7e0 |
| onpolicy/batches.jsonl | 16f168de15501986dd8d4ee8e636f5a402c54d8d3413bc097a9f177b3d695b6d |
| comparison.json | dd0275fd054bcd72053b192f4c09b93bec6bf2f80dafdf3a03cf901c5a100d22 |

### 6/10 · 首差重放

12-23 01:21:30 UTC A10 八卡 0 MiB、0%，无 compute，GPU 0 的 pmon 为空。主机可用 1942 GiB，swap 使用 7 GiB，/dev/shm 可用 989 GiB，NFS 可用 2.4 TiB。01:21:36 UTC 启动 tmux dory2-01a28e82-parity6，CUDA_VISIBLE_DEVICES= python -u $XD/audit_parity.py $R/results/paired-r6 $R/results/parity-r6 0。沿用同卡、同运行时，额外启用原生 logprob 返回。独立日志 $R/logs/parity6.log。

### 6/10 · 最终断点复查

- 12-23 02:02 UTC，原 PTY 13429、37476、5990 已不可用，三个 ControlMaster socket 均不存在。确认失效后等待超过 30 秒，重建 X5（PTY 95786、shell 4178724、master 42780），经同一 X5 的 -W 通道重建 A10（PTY 48474、shell 3127740、master 42785）。未重新登录 A11。A10 的独立 tmux 继续重放，未中断或重启任务。
- 02:03 UTC 只读核验，Stage 2 的 step=4689，epoch_cursor=3，step_in_epoch=0，consumed_samples=300000，ETA=0。最后训练 loss 3.30539370，lr 0.0，grad_norm 0.39191163。W&B API 读取末步及 finished 成功，退出 0。训练期间 A10 GPU 0–7 各自显存最高为 37399、35627、35611、37201、33763、35785、37045、33629 MiB。查询时仅 GPU 0 上的首差重放占 50592 MiB，/homes 剩余 2.4 TiB。
- 在 $R/checkpoints/onpolicy-r4 下用 CPU Python hashlib.file_digest 重算 12 个已存断点（500、1000、1500、1563、2000、2500、3000、3126、3500、4000、4500、4689）。初次附加核验将各步 recipe 与最后一份逐字段比较，因各断点的 wandb_last_uploaded_step 不同退出 1。核对 train_anneal.py checkpoint()、wandb_tracking.py 的 PendingStep 和所有断点，异步上传快照逐次记录当前步减一，最后由 finish 刷新。02:06 UTC 逐步核对该字段、其他全部配置、步数、尾批及累计条数，模型文件、canonical、8 份 rank 状态和 8 份编译记录均与各自 complete.json 的 SHA-256 一致，12/12 退出 0。最后 complete.json 的 SHA-256 为 a4e9ba32e90d62d29021bcd2f0a969f32270d701a86a3d9f053d4f986133116c。

### 6/10 · 首差重放结果与归档

- 12-23 02:12:41 UTC parity6 退出 0。三服务的 exit.json 均为 rc=0、contested=null。$R/results/parity-r6/source.json SHA-256 为 6c170096cfd92173ca4965a54bd2d8248436f0d96eaec3a758e6984aad6b85a6，probes.json 为 5c390f2ff7d5b94bf0fcd6297325d06d2d55177e280f789309a58c5ed00d1b53。诊断入口 ca9969071e2e58039c727efefba8ccb46c596036，运行时和原始配对一致。02:15 UTC 复查 A10 八卡全部 0 MiB、0%，本任务 tmux 均已完成，/homes 可用 2.4 TiB。
- 对照 comparison.json 逐条核准组别、请求、输出偏移与成对 token ID。Epoch 1 的 215 处首差有 159 处同时复现原始前缀与选词，155 处目标候选排序互换，4 处至少一侧并列。OnPolicy 的 230 处有 166 处完整复现，148 处排序互换，18 处并列。suite48 的 88 处全部复现，其中 82 处排序互换、6 处并列。B4、B8、B16 共 120 处未完全复现。分数不能单独确定舍入、注意力或缓存的因果贡献。严格 greedy 未通过，采样吞吐结论限于已测设置。
- 仅归档去掉原始输入和完整输出的两张汇总表。[配对分项指标](paired-metrics.csv) 包含 42 行，SHA-256 378ede0c39aad3c207c5e5befa18cafa74480451a5e33010723c646bc235874e。[首差与重放](greedy-first-diffs.csv) 包含 445 行，SHA-256 93cd13272c0dacdf3f262a60859c1730c3ed55dfb09711274c6914286fca0b4b。字段和示例见 [RESULTS.md](RESULTS.md#首差重放)。记录至 6/10，不对分歧采取改变内核、削弱判据或选择性删样本的处理。

### 6/10 · 结论

本地离线复算 42 组的吞吐、配对比值、接受率、平均长度、请求和停止数，并将 445 行首差与原始一致数逐组对账。两个 CSV 的 SHA 和两份 Markdown 表格列数检查、git diff --check 均退出 0。SpecForge test 的本地、origin 和 A10 独立检出 SHA 相同。SGLang 基线到实际运行时只涉及约定的四处核心。最终文档和小型统计表随 loopspec-test 同步至独立辅助检出，保留 $S 的实测运行时供复现。

四项前置门禁、两阶段训练与独立发布、同机配对和首差检查已完成。第 6 轮主指标支持 OnPolicy 相对 Epoch 1 的采样吞吐提升。B=8 相对 AR 没有明确优势，B=16 变慢。原验证集回退且长输出 greedy 未通过严格一致性，不能视作逐 token 等价替代。保留实验分支，未晋升正式分支。
