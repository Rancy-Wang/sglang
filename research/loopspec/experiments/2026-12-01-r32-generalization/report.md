# R=32 跨循环 KV 规律与 LCS-v2 泛化验证

状态：两个模型的前向校验、Part A、Part B全部完成；原始JSON、审计结果和图表齐备；本任务GPU显存已释放。

## 主要结论

Ouro 的浅层 K 负相关没有在本次 Raven/Huginn 样本中复现。两个模型全部 core 层的平均 32×32 K/V 相关矩阵均为正值。早循环到晚循环的差异确实存在，Huginn 的 V 尤其明显，但“差异较大”不意味着“必须保护早循环 KV”：在固定目标前缀的替换实验中，Huginn 的零保护深层 KV 读取比浅层或早循环保护取得更高 α。不能根据余弦相似度单独决定保护策略。

LCS-v2能保持较高接受率并降低core共享模型下的KV读取，但选中配置的γ均低于LoopSpec(2,8)：Raven的KV削减为1.93×/1.89×（greedy/sampling），Huginn为6.13×/7.10×。最优极简保护均为dec0，额外保护成本0%；整体FFN开销仍须按闭环结果计入。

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

模型文件来自用户下载完成的权重目录。运行前检查全部分片的 safetensors header 与文件长度，HF revision 从下载 metadata 核实；未修改模型文件。精确结构以该 checkpoint 配置和加载器为准，而非笼统的“Raven 2/4/2”描述。[Raven 权重](https://huggingface.co/smcleish/Recurrent-Llama-3.2-train-recurrence-32)、[Huginn 权重](https://huggingface.co/tomg-group-umd/huginn-0125)。

实验在 A12 A100-SXM4-80GB 完成，Raven 使用 GPU1，Huginn 使用 GPU2。A10 八卡满负载、A11 显存高度占用，因此按优先级选 A12；两模型在该机的各自 GPU 上分别配对 AR，未跨机器拼接速度比。软件：PyTorch 2.14.1+cu130、Transformers 4.53.1、BF16、原生 SDPA。独立环境仅引用原环境所需 Torch 依赖。当前 SGLang 包本身要求更新的 Transformers，此处是 HF 独立实验，不是 SGLang 运行时验收。

自定义 forward 显式实现 prelude、adapter 注入、单个 core tick 和 coda；K/V 以 recurrence、core layer、position 分开保存。Huginn 的 core 后和 coda 后各有一次最终 norm，Raven 只有 coda 后一次。两者随机初始 latent 均保留原生初始化：第一道 gate 重放 CPU/CUDA RNG；后续轨迹固定每位置的原生初始化样本，并额外与 HF `input_states` 路径逐步核对 64 token。Verifier 不接收 draft carried latent。

为避免 BF16 批形状改变引起的数值偏差，batch=8 探针在首位置检测到 0.125 的 logit 差后被拒绝，完整 Part A 改用 batch=1；256 个探针的 full-depth 对照全部为零误差。Part B 也按行执行数值运算，同时模拟全局 tick，确保与 AR 使用相同运算形状。

## Part A：完整相关矩阵与替换消融

数据是用户既有 AIME25 输入中的题目 0–3，各生成 256 token，并从每条轨迹每隔 4 token 选 64 个探针，总计 256。完整 prompt、渲染文本、模型各自的 token IDs、输出轨迹保存在 JSON 中。四条轨迹均未出现 EOS。相关矩阵使用全部 4×256 个生成位置，按每个 KV head 的 head_dim 计算余弦后平均。Prelude/coda 原生不重复执行，没有人为复制成 32 个循环槽；coda 的浅层前缀另作控制变量。

| 模型，core L0 | K(0,31) | K(1,31) | K(8,31) | V(0,31) | V(1,31) | V(8,31) |
|---|---:|---:|---:|---:|---:|---:|
| Raven | 0.9518 | 0.9889 | 0.9999 | 0.6241 | 0.9033 | 0.9991 |
| Huginn | 0.7971 | 0.7930 | 0.9853 | 0.3237 | 0.4361 | 0.9325 |

完整热图：[Raven](/Users/x.puppet/Desktop/Undergraduate/Project/LoopSpec/reports/r32-generalization-20261201/raven-kv-heatmaps.png)、[Huginn](/Users/x.puppet/Desktop/Undergraduate/Project/LoopSpec/reports/r32-generalization-20261201/huginn-kv-heatmaps.png)；替换接受率图：[Raven](/Users/x.puppet/Desktop/Undergraduate/Project/LoopSpec/reports/r32-generalization-20261201/raven-acceptance.png)、[Huginn](/Users/x.puppet/Desktop/Undergraduate/Project/LoopSpec/reports/r32-generalization-20261201/huginn-acceptance.png)。

完整平均矩阵的最小 K/V 值分别为 Raven 0.9478/0.6173，Huginn 0.7677/0.3234。这里的正值结论针对按 head/位置平均后的矩阵，不能推断每个单独 head 或位置都为正。Huginn 的第 1 循环 K 并不比第 0 循环更接近最终值，不能概括为逐循环严格单调；总体趋同主要发生在前若干循环。

### 原生浅层基线

以下使用原生对齐的 core KV，coda 也读取相同浅层深度的原生前缀；所有分布均在同一条 full-depth AR 轨迹上评估，不是各模型自由生成不同上下文后的比较。α 为 T=1、top-p=0.7 后直接计算的 `sum(min(p,q))`；KL 为未截断分布上的 KL(target32 || draft)，避免 top-p 支持集差异造成无穷大。原始 KL 未裁剪，近零处保留 FP32 舍入项；最小值为 Raven −2.95×10⁻⁷、Huginn −1.18×10⁻⁷。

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

零保护在这组平均 α 比较中占优，且没有额外受保护 core 前缀读取。Huginn 四题分别比较也均为 dec0 最高；Raven 第3题的 L0/early_r1 保护略好于 dec0，故不声称每题或每个探针都严格占优。保护比例若定义为 draft 的 core 层×循环单元占比，L0 在 Raven 为 1/6=16.67%，Huginn 为 1/4=25%；前两层分别为 33.33%/50%；d=4 下 early_r1/early_r2 为 25%/50%。Ouro的L01对应2/48=4.17%的draft core层，不能直接照搬到仅4或6个core层的模型。上述比例是读取保护占比，不是额外 FFN FLOPs，也不能误报成整个 R32 target 的计算百分比。闭环实际成本须计入 d、生成草稿行数、coda/prelude 与拒绝重启。

## 与 Ouro 原始结果的区别

Ouro Exp1A 的 K_L0(0,1/2/3) 为 -0.64726、-0.63004、-0.61899，三者平均约 -0.6321；对应V余弦为0.06465、0.06763、0.06299。本次 R32 模型没有复现这个符号特征。Ouro d1 读 KV3 的 α 从 dec0 的 0.6817，经仅保护 L0 提升至 0.9132、保护 L01 提升至 0.9367；Huginn 的对应保护方向相反。

Ouro Exp1C 中通过四题 greedy 全序列一致的是 `LCS_4_dec2_early_pivot`：γ=3.279、α统计接受率=0.9456、AR-normalized KV=0.3159、FFN=1.3281；sampling γ=3.1424（仅历史统计，见下述采样审计）。部分 dec4 配置在原 JSON 中 `all_exact_match=false`，不作为已通过无损验证的基线。Ouro 的结果来自原始独立实验，不能与 A12 的当前模型测量拼接成硬件速度比。 Part B 使用同一 AIME25 文件的前四道题，但按各 checkpoint 重新模板化和分词；Part A 的 Ouro 原表为六题384探针，本次为四题256探针。

原始 Ouro Exp1C 另有采样分母更新问题：第368–374行仅在 Handoff 新抽样 token 改变时替换 `spec_probs[0]`；若 token 相同，最新提议来自 q_new，却继续用 q_old 验证。取 p=[0.5,0.5]、q_old=[0.8,0.2]、q_new=[0.2,0.8]，枚举两次抽样与拒绝分支可得输出分布[0.38,0.62]；始终更新 q 后恢复[0.5,0.5]。因此不能将原 Ouro sampling γ 当成已验证的无损基线，历史实际偏差大小尚未测量。该问题不影响其 greedy 对照和 KV 余弦数据；本次 R32 从初版即始终更新 q，未修改用户的原始 Ouro 文件。


## Part B：完整真实闭环结果

两个模型各完成16组 `(d,K)` ×4题贪心网格（另有4条AR）；最终各完成7种配置×4题×2种模式，共56组运行。每个模型24条加速贪心轨迹、3072个输出token全部匹配对应AR；所有sampling运行完成。原生gate、独立coda bank审计、分布解析/Monte Carlo检查均通过。最终数值代码提交为 `f8e9566d1b44dbe45083fde2daa7c0be340d074a`，第8/10轮完成。

策略选择先取 Part A cyclic16 α 距该深度最佳值不超过0.01、且保护单元最少的策略；两个模型各深度均选中dec0。随后按四题贪心γ的算术均值选 `(d,K)`：Raven为(2,16)，Huginn为(4,8)（K=12/16同分，取最小容量）。这是网格内贪心目标的选择；sampling沿用同一配置，未穷举采样网格，也未搜索两行并行草稿。

主表的γ为 `R×Σ(N−1)/Σticks`，扣除prefill首token，使AR=1；逐题均值另列。KV/FFN为原始成本总和除以同模型、同GPU、同模式AR成本总和。接受率为所有实际测试提议的接受数/测试数；双深度方法包括两级测试，不能直接等同于Part A静态α。

“KV共享”只对每个tick中相同core槽的已提交长前缀去重，prelude/coda按调用计费，私有短尾不计；“KV逐行”估算实际逐行执行对所有历史位置的读取。两列均非Nsight HBM事务测量，不包含权重流量、KV写入或完整缓存层次效应。FFN行数包含prelude/core/coda，LM head与adapter另在JSON计数；γ不包含额外readout的硬件耗时。

### 选中配置相对论文双深度LoopSpec

| 模型/模式 | d/K | 接受率 | γ | KV / AR | FFN / AR | KV削减倍数 vs LS(2,8) | γ / LS(2,8) |
|---|---|---:|---:|---:|---:|---:|---:|
| Raven / greedy | 2/16 | 94.96% | 7.155 | 0.657 | 2.030 | 1.93× | 58.2% |
| Raven / sampling | 2/16 | 93.76% | 5.030 | 0.781 | 2.244 | 1.89× | 44.8% |
| Huginn / greedy | 4/8 | 93.18% | 4.000 | 0.438 | 1.672 | 6.13× | 64.6% |
| Huginn / sampling | 4/8 | 95.91% | 3.969 | 0.433 | 1.471 | 7.10× | 65.7% |

两个模型的最优极简保护均为零保护：额外保护core计算为0%，受保护draft core单元占比为0%。这不代表整个LCS无额外工作；其FFN/AR成本见表。相对LoopSpec(2,8)，LCS在本次数据中节省共享模型下的KV读取，但γ较低；Huginn还显著减少分支FFN工作，Raven贪心最高γ配置的FFN则高于双深度LoopSpec。

### Raven：贪心

| 方法 | γ（整体） | γ（逐题均值） | 接受率 | KV共享 / AR | KV逐行 / AR | FFN / AR |
|---|---:|---:|---:|---:|---:|---:|
| AR | 1.000 | 1.000 | — | 1.000 | 1.000 | 1.000 |
| LoopSpec-2 | 7.868 | 8.852 | 93.90% | 1.520 | 1.584 | 1.497 |
| LoopSpec-4 | 6.630 | 6.677 | 97.83% | 1.096 | 1.121 | 1.106 |
| LoopSpec-8 | 3.841 | 3.842 | 99.41% | 1.028 | 1.039 | 1.035 |
| LoopSpec-2+8 | 12.297 | 12.413 | 94.25% | 1.269 | 1.833 | 1.718 |
| LoopCache-M3 | 2.886 | 2.888 | 99.41% | 0.831 | 2.121 | 2.109 |
| LCS-v2-d2-K16-dec0 | 7.155 | 7.838 | 94.96% | 0.657 | 2.099 | 2.030 |

### Raven：采样

| 方法 | γ（整体） | γ（逐题均值） | 接受率 | KV共享 / AR | KV逐行 / AR | FFN / AR |
|---|---:|---:|---:|---:|---:|---:|
| AR | 1.000 | 1.000 | — | 1.000 | 1.000 | 1.000 |
| LoopSpec-2 | 6.701 | 7.104 | 91.54% | 1.592 | 1.660 | 1.660 |
| LoopSpec-4 | 5.552 | 5.639 | 94.29% | 1.216 | 1.242 | 1.228 |
| LoopSpec-8 | 3.735 | 3.736 | 98.43% | 1.041 | 1.052 | 1.051 |
| LoopSpec-2+8 | 11.227 | 11.322 | 92.32% | 1.475 | 2.868 | 2.916 |
| LoopCache-M3 | 2.838 | 2.840 | 99.61% | 0.838 | 2.134 | 2.124 |
| LCS-v2-d2-K16-dec0 | 5.030 | 5.741 | 93.76% | 0.781 | 2.364 | 2.244 |

### Huginn：贪心

| 方法 | γ（整体） | γ（逐题均值） | 接受率 | KV共享 / AR | KV逐行 / AR | FFN / AR |
|---|---:|---:|---:|---:|---:|---:|
| AR | 1.000 | 1.000 | — | 1.000 | 1.000 | 1.000 |
| LoopSpec-2 | 2.915 | 2.986 | 70.28% | 3.234 | 3.339 | 3.242 |
| LoopSpec-4 | 3.805 | 3.837 | 84.65% | 1.507 | 1.535 | 1.564 |
| LoopSpec-8 | 3.205 | 3.211 | 92.32% | 1.126 | 1.135 | 1.138 |
| LoopSpec-2+8 | 6.195 | 6.364 | 74.38% | 2.686 | 7.091 | 6.917 |
| LoopCache-M3 | 4.000 | 4.005 | 99.61% | 1.082 | 2.471 | 2.461 |
| LCS-v2-d4-K8-dec0 | 4.000 | 4.034 | 93.18% | 0.438 | 1.642 | 1.672 |

### Huginn：采样

| 方法 | γ（整体） | γ（逐题均值） | 接受率 | KV共享 / AR | KV逐行 / AR | FFN / AR |
|---|---:|---:|---:|---:|---:|---:|
| AR | 1.000 | 1.000 | — | 1.000 | 1.000 | 1.000 |
| LoopSpec-2 | 2.378 | 2.397 | 62.01% | 3.823 | 3.944 | 3.831 |
| LoopSpec-4 | 3.364 | 3.395 | 80.71% | 1.666 | 1.695 | 1.695 |
| LoopSpec-8 | 3.283 | 3.296 | 93.31% | 1.120 | 1.129 | 1.122 |
| LoopSpec-2+8 | 6.043 | 6.295 | 72.89% | 3.074 | 9.102 | 8.812 |
| LoopCache-M3 | 3.432 | 3.550 | 94.69% | 1.213 | 2.684 | 2.687 |
| LCS-v2-d4-K8-dec0 | 3.969 | 3.977 | 95.91% | 0.433 | 1.474 | 1.471 |

### 不能只选最高γ

Raven的贪心备选 `(4,8,dec0)`：接受率99.19%，整体γ=6.513，KV/AR=0.361，FFN/AR=1.318；对LoopSpec(2,8)的KV削减为3.52×。它的γ低于选中配置，但计算/读取成本更低；这个备选只有完整贪心网格数据，不能把其短sampling smoke当作四题采样结果。

Huginn的贪心备选 `(8,4,dec0)`：接受率96.72%，整体γ=3.155，KV/AR=0.408，FFN/AR=1.363。更深草稿提高接受率，但串行产出容量由8降为4，因而γ下降。

网格图使用逐题算术均值，含成本比率的均值；主表成本使用总和之比，所以两者数值可能不同。完整JSON同时保留两种聚合所需原始数据。
![Raven贪心调度网格](/Users/x.puppet/Desktop/Undergraduate/Project/LoopSpec/reports/r32-generalization-20261201/raven-scheduling-grid.png)
![Huginn贪心调度网格](/Users/x.puppet/Desktop/Undergraduate/Project/LoopSpec/reports/r32-generalization-20261201/huginn-scheduling-grid.png)

### Tile、readout与闭环事件

Raven选中配置峰值17个core行，贪心48.68%的tick超过BM=16，不能声称全程单tile；Huginn峰值9行，所有tick均处于一个BM=16容量内。这只是行容量模型，不是Tensor Core占用率或核性能测量。

Raven：在只融合core的计费口径中，prelude+coda占选中配置前缀读取的78.7%（greedy）/74.9%（sampling）；coda占FFN行数的23.1%/22.3%。Handoff替换次数为46/307，pivot命中/触发为13/32和9/30。这些事件由真实分支运行产生，未用静态α代入几何分布。

Huginn：在只融合core的计费口径中，prelude+coda占选中配置前缀读取的47.8%（greedy）/43.4%（sampling）；coda占FFN行数的10.5%/10.3%。Handoff替换次数为107/231，pivot命中/触发为13/53和2/31。这些事件由真实分支运行产生，未用静态α代入几何分布。

Raven sampling中Handoff替换明显增多，与γ下降同时出现；Huginn这四条sampling轨迹的FFN反而少于greedy。二者都不能推广为所有随机种子的期望表现。本次没有关闭refinement/pivot的独立消融，不单独归因某一组件的收益。

LoopSpec按论文Appendix B为每个proposal/verification深度保存独立coda KV；新增审计将d=2/4/8的prefill及8个AR输入token的coda KV与Part A原生缓存比较，两个模型所有maxdiff均为0。Raven使用论文d1=2/4、(2,8)，另加d1=8；Huginn是迁移基线，原论文没有其最优配置。

LoopCache-M3采用官方README所列论文浅层设置：confidence margin=0.125、前两层、loop gap=1，d=4，Raven宽度8/readout间隔8，Huginn宽度16/间隔4。先按top1/top2 confidence选预测源，再检查对旧token的优势门槛；停止推进的spec分支不使用陈旧readout。此处是独立逐行重实现，不是官方fused runtime；未测试auto/tuned短上下文dynamic策略。公开CLI为greedy，sampling是本次扩展：更新决策用旧提议分布的mode，实际提议按q抽样并记录真实q。
[LoopSpec官方实现](https://github.com/kaist-flexml-lab/loopspec)、[LoopCache官方实现](https://github.com/zZzZ9zZ9/LoopCache)、[LoopCache论文](https://arxiv.org/abs/2611.24301)。

最终Part B概率计算使用FP64：先确定top-p支持集，再在保留logits上重新softmax；残差与接受随机数也保持FP64。原FP32版在Raven第二题双深度采样中出现p/q总质量偏差并被断言阻止；修复后重跑全部最终对比。100组“相同保留logits、不同截断尾部”回归分布完全一致，三个支持集案例解析误差为0，分别100000次Monte Carlo通过；没有epsilon残差兜底、跳过失败配置或降低门槛。

### 与Ouro的同口径γ及比较边界

原Ouro Exp1C的3.279为含首token的逐题均值；其decode-only整体γ可从原始core_steps重算为3.236。对应本次选中配置的同历史口径γ如下。

| 模型 | R | 含首token宏平均greedy γ | decode-only整体greedy γ |
|---|---:|---:|---:|
| Ouro 原Exp1C dec2 | 4 | 3.279 | 3.236 |
| Raven dec0 | 32 | 7.900 | 7.155 |
| Huginn dec0 | 32 | 4.066 | 4.000 |

R不同、每tick层数/宽度不同，跨模型γ不能直接换算tokens/s。Ouro原KV表按完整前缀读取次数计量，并以N×R归一化；本次主表按前缀字节数加权并配对decode AR。历史0.3159等数值保留原口径，不冒充相同硬件流量测量。Ouro采样还存在上述q更新问题，因此“同样无损采样γ”的严格横比需要先修复并重测Ouro；本任务不把历史采样值当成已验证无损结果。

## 数据和可复现入口

- 本目录 `engine.py`、`gate.py`：精确自定义前向与原生 HF gate；通过提交 499e817d737109c2618af558549f8e32653fd2b1。
- `part_a.py`：Part A；通过的逐位置配置为 `--batch-size 1`，完整执行 SHA 071f5d8cc7d67c91b36fda7c848df64b86f2dd03。
- `closed_loop.py`、`sampling.py`：闭环与采样验证；最终数值候选 f8e9566d1b（完整 SHA 见最终 JSON），含独立 coda bank 与 FP64 拒绝采样修复。
- `evidence/`：前向 gate、Part A 汇总矩阵、原始 Ouro Exp1A/1C 小型结果副本。
- 工作区 `reports/r32-generalization-20261201/`：两个模型的完整 Part A JSON 与逐层热图；大型完整数据不提交 Git。
- A12 原始轨迹和日志：`/homes/ruoxi07/experiments/loopspec/2026-12-01-r32-generalization/`；模型路径 `/homes/ruoxi07/models/{Huginn-3.5B,Raven-Llama-3.2}`。

初始化种子为 20261201+题目ID，sampling 提议/验证随机流种子为 71+题目ID；固定每位置的原生随机 latent，使不同算法条件于同一张初始化状态表。Part B 使用固定128 token预算，不以 EOS 提前终止。采样算子以归一化 p/q 的接受质量 min(p,q) 加正残差 (p−q)+ 恢复 p；解析与 Monte Carlo 检查验证该算子。四条完整模型采样轨迹不是大规模统计等价性检验，同 seed 的不同序列也不构成失败。

FFN 行数是本逐行调度实现实际执行的 block 行数，包含重复 prelude/coda；尚未加入跨周期复用 prelude 注入状态等运行时优化。因此它不是官方 fused runtime 的最小计算量，scalar elapsed time 也不用于声称硬件速度提升。

四条题目只能支持本次 workload 下的实证判断，不构成所有任务的普遍定理。统计单位包含同一轨迹内相关的 token；最终比较同时保留逐题结果，不把 256 个探针当作 256 条独立题目。最终确认A12 GPU1/2/3/6均为0 MiB；本任务模型进程已退出，SSH持久会话保留，其他使用者任务未终止。证据见 `evidence/gpu-after.txt`。


复现环境为 `/homes/ruoxi07/experiments/loopspec/2026-12-01-r32-generalization/env/bin/python`，并设置兼容库路径。最终运行命令示例（Raven；Huginn将GPU改为2，模型名和数据目录改为对应名称）：

```bash
cd /homes/ruoxi07/repo/sglang-r32-generalization
R32_ROOT=/homes/ruoxi07/experiments/loopspec/2026-12-01-r32-generalization
export LD_LIBRARY_PATH=/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/compat:${LD_LIBRARY_PATH:-}
CUDA_VISIBLE_DEVICES=1 "$R32_ROOT/env/bin/python" -u research/loopspec/experiments/2026-12-01-r32-generalization/closed_loop.py --model /homes/ruoxi07/models/Raven-Llama-3.2 --part-a-dir "$R32_ROOT/raven-a" --stage full --selection "$R32_ROOT/r5-raven-sweep.json" --out "$R32_ROOT/repro-raven-full.json"
```

完整准备、gate与Part A命令、失败记录和八轮提交见同目录 `record.md`。复现须使用上述最终代码SHA对应的实验文件；模型权重、原始轨迹与大JSON均未纳入Git。

## 完整交付文件

- [Raven完整JSON](/Users/x.puppet/Desktop/Undergraduate/Project/LoopSpec/reports/r32-generalization-20261201/raven-complete.json)：原生gate、全部Part A探针/矩阵、16组网格、56组最终运行及汇总。
- [Huginn完整JSON](/Users/x.puppet/Desktop/Undergraduate/Project/LoopSpec/reports/r32-generalization-20261201/huginn-complete.json)：相同完整结构。
- [两模型对比JSON](/Users/x.puppet/Desktop/Undergraduate/Project/LoopSpec/reports/r32-generalization-20261201/comparison.json)、[Ouro采样审计](/Users/x.puppet/Desktop/Undergraduate/Project/LoopSpec/reports/r32-generalization-20261201/ouro-sampling-audit.json)、[文件校验清单](/Users/x.puppet/Desktop/Undergraduate/Project/LoopSpec/reports/r32-generalization-20261201/manifest.json)。
