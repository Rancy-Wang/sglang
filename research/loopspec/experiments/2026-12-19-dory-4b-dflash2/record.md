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
- 继续同轮计划内训练与数据脚本。D2_ROOT=/tmp M=/tmp python train_epoch.py --cpu-contract 退出 0，覆盖尾批与每轮 1563 步。Gate 4 默认 micro_bs=2、chunk=256、GBS=64。正式 Stage 1 沿用 5e-4 constant，5% warmup。数据按全量 1420909 行和六个原始分片联接；先保留多轮用户关联组，排除 demo、原 content-hash 验证和七个数据集，旧 user-hash 验证单列为 Dory legacy。先冻结 Stage 2 各领域 768 条验证候选及训练候选，再制备 Epoch 1。Stage 2 最终训练配额 math/code/reasoning/chat 各 30000/20000/25000/25000，验证各 256。工作在独立 CPU 检出，避免改动运行中服务的工作树。

### 2/10 · 服务中断

- 49aa7be5034faadffbfe947e019b2ae266e09a7c 的 push、ls-remote 和 A11 新检出 /homes/ruoxi07/repo/sglang-01a28e82-dory-data 的 pull --ff-only origin loopspec-test 均退出 0。tmux dory2-01a28e82-data2，CUDA_VISIBLE_DEVICES 置空，nice -n 10 python -u prepare_prompts.py --workers 12 进行中，见 $R/logs/data2.log。
- 固定 33d40f7f2 的服务端 AR 和 graph 子进程退出 0，独占监控无冲突。$R/service2/graph 留存逐周期记录与 raw tensors，31/1025/2049 三条输入的五层最大绝对差均为 0。A=0/3/7 实测 commit=1/4/8，未见 greedy 首差。graph 关闭时 NFS 临时目录回收警告。gate_service.py 退出 1，eager 预检 bind 27570 失败。ss -tan 显示前次 /get_server_info 请求停留在 TIME-WAIT，ss -ltnp 无对应监听。未清除任何外部连接。另用 gate_target.checked 在同卡单独验证 graph/sample.pt，日志 logs/sample2.log。未开训。

## 候选 3/10 · 修改前

保持 SGLang 和 SpecForge 核心代码与数值阈值不变。服务按次申请空闲端口，继续由原生 preflight 重新绑定验证、核对监听进程；torchrun 多次启动同样隔离端口。重跑服务端全套对照。保持运行中 CPU 数据检出不变。补齐 CLI 子进程版本记录与正式发布校验。

- 同轮改动前独立运行旧版 gate_sampling.py（dory2-01a28e82-sample2，$R/sample2/evidence.json）退出 0。16384 次合成接受率 0.3001709，理论 0.3000000，残差最大概率差 0.0036865；首个真实前缀的 p 为单点，q 无重合。因此复测时加入短前缀，从实测分布挑选峰值最小者，要求 p 有至少两个正值。加测 K=32 的 selector walk 和 Graph replay 时间。

### 3/10 · 数据与训练准备

- SGLang 2a58363f7f114605b2a26f2d511b2c7cc2508c9a，push、ls-remote 和独立运行检出 pull --ff-only origin loopspec-test 退出 0。14:16 UTC A10 八卡忙，A11 仍空闲，tmux dory2-01a28e82-target3 运行 python -u gate_service.py $R/gate2 $R/service3 0，日志 $R/logs/target3.log。AR 和 Graph 完成，eager 进入实测。
- 固定 49aa7be50 的 data2 退出 0。先完整扫描 1420909 行，六分片联接。预留 200000 个训练候选、3072 个验证候选，均为未生成的提示词，$R/prompts/pools/reserved.json SHA-256 447346e255fb6c2d7d269393a039c4e648be64826941232ebe9ab1135140fbb5。模板 offsets 与 assistant_masks 测试通过。Epoch 1 缓存 $R/datasets/epoch1/manifest.json SHA-256 68a6d2f2b1b069d05026126f2df472771d306f449124ff309872e5b9230e1834。训练 869630 行、506733521 tokens、最长 8192；验证 1218 行、1013577 tokens、最长 4073。二者 mask 冲突均 0。GBS 64 为 13588 步，尾批 62。另执行正式前的独立用户关联组与文件摘要审计。
- 本地 python -m pytest -q -p no:cacheprovider test_pipeline.py --tb=short 退出 0（6 passed，2.21s），涵盖两种数据规模的分片尾批、缓存拒绝损坏、采样质量、成对重采样与首差、导出拒绝损坏、W&B 同步合并事件。ruff check --no-cache --select F,E9 *.py、bash -n env.sh 退出 0。
- 后续顺序为 gate_train.py、formal.py 1、export_dory.py、generate_onpolicy.py、build_onpolicy_cache.py、formal.py 2、export_dory.py、eval_compare.py。正式评测锁定 smoke7 加 AR 历史第二轮（256 tokens）、suite48（512 tokens）和 B=1/2/4/8/16 各 8 批（256 tokens）。主指标为 suite48 sampling 的整批 decode 吞吐比，输入配对，10000 次 bootstrap、种子 20261219。accept length 为去首 token 后输出数 / 活跃行验证轮数，accept rate 为接受的草稿数 / 提议数。
