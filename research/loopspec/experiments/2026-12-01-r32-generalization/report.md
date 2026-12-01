# R=32 跨循环 KV 规律与 LCS-v2 泛化验证

状态：前向校验和 Part A 已完成；Part B 全量运行中。下列 Part A 数值为实测，不能替代尚未完成的闭环结论。

## 目前已确认的结论

Ouro 的浅层 K 负相关没有在本次 Raven/Huginn 样本中复现。两个模型全部 core 层的平均 32×32 K/V 相关矩阵均为正值。早循环到晚循环的差异确实存在，Huginn 的 V 尤其明显，但“差异较大”不意味着“必须保护早循环 KV”：在固定目标前缀的替换实验中，Huginn 的零保护深层 KV 读取比浅层或早循环保护取得更高 α。不能根据余弦相似度单独决定保护策略。

是否由 adapter 注入导致这些差异，本实验没有给出因果证明。模型维度、训练方式、归一化和初始化都同时不同；本报告仅区分观察到的规律与架构解释假设。

## 模型、环境与验证门槛

| 项目 | Raven-Llama-3.2 | Huginn-3.5B |
|---|---:|---:|
| HF repo | smcleish/Recurrent-Llama-3.2-train-recurrence-32 | tomg-group-umd/huginn-0125 |
| HF revision | a5f6f126e9d9302445346844f1d7d29d111a06eb | bb6621b65e90b6a4b9b29ef88dc83866d450470c |
| prelude / core / coda 物理层 | 4 / 6 / 4 | 2 / 4 / 2 |
| recurrent steps | 32 | 32 |
| KV heads / head dim | 8 / 64 | 55 / 96 |
| 输入格式 | checkpoint 无 chat template；Question/Answer completion | checkpoint 自带 chat template |
| 原生／自定义 greedy 校验 | 4 条题目，每条 64/64 | 4 条题目，每条 64/64 |
| 所有预测步 max_logit_diff | 0.0 | 0.0 |

模型文件来自用户正在下载的权重目录。运行前检查全部分片的 safetensors header 与文件长度，HF revision 从下载 metadata 核实；未修改模型文件。精确结构以该 checkpoint 配置和加载器为准，而非笼统的“Raven 2/4/2”描述。[Raven 权重](https://huggingface.co/smcleish/Recurrent-Llama-3.2-train-recurrence-32)、[Huginn 权重](https://huggingface.co/tomg-group-umd/huginn-0125)。

实验在 A12 A100-SXM4-80GB 完成／执行，Raven 使用 GPU1，Huginn 使用 GPU2。A10 八卡满负载、A11 显存高度占用，因此按优先级选 A12；两模型在该机的各自 GPU 上分别配对 AR，未跨机器拼接速度比。软件：PyTorch 2.14.1+cu130、Transformers 4.53.1、BF16、原生 SDPA。独立环境仅引用原环境所需 Torch 依赖。当前 SGLang 包本身要求更新的 Transformers，此处是 HF 独立实验，不是 SGLang 运行时验收。

自定义 forward 显式实现 prelude、adapter 注入、单个 core tick 和 coda；K/V 以 recurrence、core layer、position 分开保存。Huginn 的 core 后和 coda 后各有一次最终 norm，Raven 只有 coda 后一次。两者随机初始 latent 均保留原生初始化：第一道 gate 重放 CPU/CUDA RNG；后续轨迹固定每位置的原生初始化样本，并额外与 HF `input_states` 路径逐步核对 64 token。Verifier 不接收 draft carried latent。

为避免 BF16 批形状改变引起的数值偏差，batch=8 探针在首位置检测到 0.125 的 logit 差后被拒绝，完整 Part A 改用 batch=1；256 个探针的 full-depth 对照全部为零误差。Part B 也按行执行数值运算，同时模拟全局 tick，确保与 AR 使用相同运算形状。

## Part A：完整相关矩阵与替换消融

数据是用户既有 AIME25 输入中的题目 0–3，各生成 256 token，并从每条轨迹每隔 4 token 选 64 个探针，总计 256。完整 prompt、渲染文本、模型各自的 token IDs、输出轨迹保存在 JSON 中。四条轨迹均未出现 EOS。相关矩阵使用全部 4×256 个生成位置，按每个 KV head 的 head_dim 计算余弦后平均。Prelude/coda 原生不重复执行，没有人为复制成 32 个循环槽；coda 的浅层前缀另作控制变量。

| 模型，core L0 | K(0,31) | K(1,31) | K(8,31) | V(0,31) | V(1,31) | V(8,31) |
|---|---:|---:|---:|---:|---:|---:|
| Raven | 0.9518 | 0.9889 | 0.9999 | 0.6241 | 0.9033 | 0.9991 |
| Huginn | 0.7971 | 0.7930 | 0.9853 | 0.3237 | 0.4361 | 0.9325 |

完整平均矩阵的最小 K/V 值分别为 Raven 0.9478/0.6173，Huginn 0.7677/0.3234。Huginn 的第 1 循环 K 并不比第 0 循环更接近最终值，不能概括为逐循环严格单调；总体趋同主要发生在前若干循环。

### 原生浅层基线

以下使用原生对齐的 core KV，coda 也读取相同浅层深度的原生前缀；所有分布均在同一条 full-depth AR 轨迹上评估，不是各模型自由生成不同上下文后的比较。α 为 T=1、top-p=0.7 后精确的 `sum(min(p,q))`；KL 为未截断分布上的 KL(target32 || draft)，避免 top-p 支持集差异造成无穷大。

| 模型 | d | greedy top-1 | α | KL |
|---|---:|---:|---:|---:|
| Raven | 1 | 0.9336 | 0.9107 | 0.1335 |
| Raven | 2 | 0.9492 | 0.9418 | 0.0565 |
| Raven | 4 | 0.9844 | 0.9718 | 0.0117 |
| Raven | 8 | 0.9961 | 0.9945 | 0.0012 |
| Huginn | 1 | 0.5312 | 0.4881 | 1.7952 |
| Huginn | 2 | 0.6836 | 0.6609 | 0.9365 |
| Huginn | 4 | 0.8281 | 0.8050 | 0.3663 |
| Huginn | 8 | 0.9180 | 0.9200 | 0.0904 |

Huginn 的浅 draft 明显更难。Raven 在本样本 d=1 已有较高原生对齐率，“R=32 必须 d=4/8 才可用”不适合作为硬前提。

### 固定 target coda 前缀，隔离 core KV 保护效果

下表比较 d=4、source recurrence=31，所有方法统一读取完整 target 的 coda 前缀。它与上表的原生 coda 基线不是同一口径。完整 JSON 同时保存两个 coda 前缀定义、d=1/2/4/8、source=15/23/31/cyclic16 的所有结果；cyclic16 明确指 src=(16+r)%32，而不是声称覆盖所有起始相位。

| core 读取策略 | Raven α | Huginn α |
|---|---:|---:|
| 原生 core 对齐 | 0.9718 | 0.8248 |
| dec0 | 0.9915 | 0.9479 |
| dec_L0 | 0.9905 | 0.9111 |
| dec_L01 | 0.9876 | 0.8491 |
| dec_early_r1 | 0.9911 | 0.9337 |
| dec_early_r2 | 0.9868 | 0.9081 |
| dec_L0 + early_r1 | 0.9893 | 0.9075 |

零保护在这组平均 α 比较中占优，且没有额外受保护 core 前缀读取。Huginn 四题分别比较也均为 dec0 最高；Raven 第3题的 L0/early_r1 保护略好于 dec0，故不声称每题或每个探针都严格占优。保护比例若定义为 draft 的 core 层×循环单元占比，L0 在 Raven 为 1/6=16.67%，Huginn 为 1/4=25%；前两层分别为 33.33%/50%；d=4 下 early_r1/early_r2 为 25%/50%。这些是读取保护占比，不是额外 FFN FLOPs，也不能误报成整个 R32 target 的计算百分比。闭环实际成本须计入 d、生成草稿行数、coda/prelude 与拒绝重启。

## 与 Ouro 原始结果的区别

Ouro Exp1A 的 K_L0(0,1/2/3) 为 -0.64726、-0.63004、-0.61899，三者平均约 -0.6321。本次 R32 模型没有复现这个符号特征。Ouro d1 读 KV3 的 α 从 dec0 的 0.6817，经仅保护 L0 提升至 0.9132、保护 L01 提升至 0.9367；Huginn 的对应保护方向相反。

Ouro Exp1C 中通过四题 greedy 全序列一致的是 `LCS_4_dec2_early_pivot`：γ=3.279、α统计接受率=0.9456、AR-normalized KV=0.3159、FFN=1.3281；sampling γ=3.1424。部分 dec4 配置在原 JSON 中 `all_exact_match=false`，不作为已通过无损验证的基线。Ouro 的结果来自原始独立实验，不能与 A12 的当前模型测量拼接成硬件速度比。

## Part B：待全量闭环完成后填写

短验证已完成：两个模型各一题×32 token，AR、LoopSpec d4、LoopSpec(2,8)、LoopCache、两组 LCS 配置，greedy 与 sampling 均运行结束，greedy 全部逐 token 一致。完整网格与四题×128 对比尚在运行；短验证 γ 不作为最终结果。

调度计数使用真实模型 logits 和真实生成分支，而非用 Part A α 代入几何分布估算。`gamma=32*N/decode_ticks` 保留 Ouro 的历史首 token 口径，同时提供 `gamma_decode_only=32*(N-1)/decode_ticks`，后者使 AR 为 1。前缀流量分别报告理想 core slot 共享读取计数与实际逐行执行的读取估计；均不是 Nsight HBM transaction 测量。Prelude/coda 的重复调用单独计数，不视为免费 logits。K=16 加草稿行会超过 BM=16；行数与 tile 数都会记录。

LoopSpec 按论文 Appendix B 为每个 proposal/verification 深度单独保存 coda KV；prefill 和每个已提交 token 均物化对应浅层 coda，拒绝分支独立回收。采用论文 Raven 配置及单深度消融；原论文没有 Huginn 的最优配置，本次 Huginn 是迁移对照。LoopCache 使用论文公开浅层设置 τ=0.125、前两层、loop gap=1，并保留对应模型的 readout cadence。此处是基于官方调度规则的独立逐行重实现，并未运行官方 fused runtime。复核后按 top1/top2 confidence 在 verifier/speculative 预测源间选择，再以 top1/旧 token 的差值检查更新门槛，并排除已停止推进的陈旧 speculative readout。公开 CLI 为 greedy，本次 sampling 扩展以旧提议分布的 mode 而非实际抽样 token 决定 confidence 更新，保证记录的替换提议分布可用于 exact rejection。[LoopSpec 官方仓库](https://github.com/kaist-flexml-lab/loopspec)、[LoopCache 官方仓库](https://github.com/zZzZ9zZ9/LoopCache)、[LoopCache 论文](https://arxiv.org/abs/2611.24301)。

## 数据和可复现入口

- 本目录 `engine.py`、`gate.py`：精确自定义前向与原生 HF gate；通过提交 499e817d737109c2618af558549f8e32653fd2b1。
- `part_a.py`：Part A；通过的逐位置配置为 `--batch-size 1`，完整执行 SHA 071f5d8cc7d67c91b36fda7c848df64b86f2dd03。
- `closed_loop.py`、`sampling.py`：闭环与采样验证；当前候选 46d11c5b23360263b3ee75b0cc96b3f99cdba6f1。
- `evidence/`：前向 gate、Part A 汇总矩阵、原始 Ouro Exp1A/1C 小型结果副本。
- 工作区 `reports/r32-generalization-20261201/`：两个模型的完整 Part A JSON 与逐层热图；大型完整数据不提交 Git。
- A12 原始轨迹和日志：`/homes/ruoxi07/experiments/loopspec/2026-12-01-r32-generalization/`；模型路径 `/homes/ruoxi07/models/{Huginn-3.5B,Raven-Llama-3.2}`。

初始化种子为 20261201+题目ID，sampling 提议/验证随机流种子为 71+题目ID；固定每位置的原生随机 latent，使不同算法条件于同一张初始化状态表。Part B 使用固定128 token预算，不以 EOS 提前终止。采样算子以归一化 p/q 的接受质量 min(p,q) 加正残差 (p−q)+ 恢复 p；解析与 Monte Carlo 检查验证该算子。四条完整模型采样轨迹不是大规模统计等价性检验，同 seed 的不同序列也不构成失败。

FFN 行数是本逐行调度实现实际执行的 block 行数，包含重复 prelude/coda；尚未加入跨周期复用 prelude 注入状态等运行时优化。因此它不是官方 fused runtime 的最小计算量，scalar elapsed time 也不用于声称硬件速度提升。

四条题目只能支持本次 workload 下的实证判断，不构成所有任务的普遍定理。统计单位包含同一轨迹内相关的 token；最终比较同时保留逐题结果，不把 256 个探针当作 256 条独立题目。当前尚未完成最终 GPU 清理，因 Part B 仍在运行；最终只释放本任务进程，其他使用者的 GPU 任务保持原状。
