# Motivation A–D 实测图表

四组结果来自 A13 的 NVIDIA A100-SXM4-80GB。模型以 BF16、TP1 和完整指定深度运行。以下图名均可在 [figures](figures/) 下找到同名的 360 dpi PNG 和矢量 PDF。运行 `python3 plot.py` 可从当前目录 CSV 重画全部图，需要 NumPy 和 Matplotlib。绘图时校验矩阵覆盖、对角线、计时分量、完整深度命中率和每题验证总数。

## A　不同循环之间的表征

[逐层余弦](figures/A_layers_cosine.pdf) · [逐层相对 L2](figures/A_layers_relative_l2.pdf) · [余弦热图](figures/A_loops_cosine.pdf) · [相对 L2 热图](figures/A_loops_relative_l2.pdf) · [分层摘要](A_depth.csv)

每个模型均使用 MT-Bench 80 道首轮输入，在 full-depth AR 上 greedy 生成至多 16 个位置，遇模型 stop 提前结束。对这些真实轨迹执行一次无缓存前缀的因果回放。第一个位置预测 assistant 的首个生成 token。每个位置分别展平同层所有 KV 头，记录 RoPE 后的 K、V 及核心层输出。Dory 的一层为一对 attention 与 MLP。隐藏态取 MLP 残差之后的输出。逐位置计算余弦及 ‖xᵢ−xⱼ‖₂ / ‖xⱼ‖₂，再按位置等权平均。层曲线比较第一轮与最后一轮，热图再沿核心层等权平均，行是 i，列是 j。相对 L2 有方向性。

Ouro 第 1 与第 4 轮的 K、V、Hidden 余弦在前两层均值分别为 **0.086、0.129、0.200**，其余 46 层为 **0.917、0.762、0.739**。K 的层均值受首层负相关影响，前两层各为 −0.527 与 0.698。这些统计本身不能证明跨深度替换 KV 保持输出不变。

原始 CSV 覆盖全部层与有序循环对。可查看 [Ouro](A_ouro26.csv)、[Dory](A_dory.csv)、[Huginn](A_huginn.csv) 和 [Raven](A_raven.csv)。

## B　单步 AR 的时间分解

| 图 | 固定条件 | 变化范围 |
|---|---|---|
| [B1 Ouro](figures/B1_ouro26_1024.pdf) | 1,024 tokens | B 从 1 到 32 |
| [B2 Ouro](figures/B2_ouro26_8.pdf) | B = 8 | 256 至 4,096 tokens |
| [B1 Ouro 补充](figures/B1_ouro26_2048.pdf) | 2,048 tokens | B 从 1 到 16 |
| [B2 Ouro 补充](figures/B2_ouro26_16.pdf) | B = 16 | 256 至 2,048 tokens |
| [B1 Dory](figures/B1_dory_2048.pdf) | 2,048 tokens | B 从 1 到 32 |
| [B2 Dory](figures/B2_dory_16.pdf) | B = 16 | 256 至 4,096 tokens |

原生 SGLang one_batch 入口，Triton 后端。将冻结 MT-Bench token 序列重复或裁剪到指定长度减一，用实际 prefill 的首个输出做一次 decode。计时重放相同输入及其 KV 位置。每次计时只覆盖模型 forward，含 LM head，排除采样、调度、网络与 prefill。图内 CUDA Event 包围全部 RadixAttention 调用，含 KV 写入。其他时间是同一次 forward 的总时长减去各次 attention 的时长之和，包含投影、MLP、Norm、LM head 等。检查有标记的重放与原始 forward 的 logits 逐位一致。5 次重放预热后取 30 次，按总时长排序取中央两次的对应分量均值。层级事件本身存在开销。

柱顶分别标注逻辑 KV 读取字节相对于首柱的倍数，以及 attention 的用时占比。每层按 B × 可见位置数 × KV 头数 × (K 维数 + V 维数) × 2 字节计算，逐层与循环求和。没有把逻辑读量解释为实测 HBM 流量。Ouro 在 65,536 个位置下仅 KV 即需 96 GiB，因此主图取能装下完整横轴的配置。固定 1,024 tokens 从 B=1 增至 32 时，attention 占比约从 19.2% 增至 63.6%。

Dory 固定 2,048 tokens 从 B=1 增至 32，attention 占比从 12.2% 增至 31.6%。固定 B=16 从 256 增至 4,096 tokens，占比从 9.0% 增至 26.1%。Dory 混合滑窗与全局 attention，超过窗口后部分层读取量饱和，B2 的理论倍数为 1、2、4、5、7。

[Ouro 逐次事件](B_ouro26_full.csv) · [Dory 逐次事件](B_dory_full.csv) · [含四分位数的汇总](B_summary.csv)

## C　同一位置的早期预测与最终预测

[跨模型曲线](figures/C_next_token.pdf) · [按深度汇总](C_summary.csv)

使用与 A 相同的因果回放。Ouro 每次循环读出包含末端 norm，其余模型在同一前缀上重算本深度的 coda 再应用模型 LM head，Dory 保留 logit scale。每次预填充无历史 cache 前缀，临时 coda 覆盖本次全部位置，后续 target 不会读到早期 coda 的历史 KV。Top-5 定义为最终 argmax 落入本深度最高 5 个 token 内。Sampling overlap 对 T=1、未经 nucleus 裁剪的完整 softmax 逐位置求 Σ min(pᵢ, pᵣ)，是理论单次接受率。各模型按位置加权，图中不同面板有各自的纵轴范围。

| 模型 | 有效位置 | 第 1 轮 Top-1 | 第 1 轮 Top-5 | 第 1 轮 overlap | 与生成 argmax 不同的位置数 |
|---|---:|---:|---:|---:|---:|
| [Ouro-2.6B-Thinking](C_ouro26.csv) | 1,280 | 93.75% | 99.61% | 93.35% | 3 |
| [Dory 1.0-4B](C_dory.csv) | 1,280 | 97.73% | 100.00% | 97.32% | 3 |
| [Huginn-3.5B](C_huginn.csv) | 1,261 | 39.73% | 65.11% | 35.03% | 2 |
| [Raven-Llama-3.2](C_raven.csv) | 1,100 | 72.45% | 94.36% | 77.87% | 7 |

回放的最终 argmax 与逐步生成在 4,921 个位置中有 15 处不同，原因未单独定位。指标统一用同次回放的最终 logits 为参照，包括这 15 处。按 prompt 的原始 C 表保存分子与位置数。以上是短轨迹条件一致率，不能外推为长回答的正确率。

## D　单次验证贡献的输出数

[离散分布](figures/D_accept_length.pdf) · [Pure DFlash2 原始计数](D_DFLASH.csv) · [LCSH 原始计数](D_LCSH.csv) · [汇总](D_summary.csv)

Ouro-2.6B-Thinking 和同一 DFlash2-onpolicy100k。全部 164 道 HumanEval，B=16，末批 4，最多生成 512 个 token，stop ID 2。两个方法的验证宽度均为 8，LCSH 使用优化前的实现。每个请求每次验证记一次实际提交长度，含纠正或 bonus，排除 prefill 的首个 token，EOS 与预算按实际提交量截断。Pure 使用原生接受计数直方图，将正确 draft 数加一，若末次有截断则用验证次数相符的逐次 SSE 增量。LCSH 使用 LCS_TARGET 中正的 count，按 rid 核对 cycles。所有均值按验证次数加权。

| 解码 | Pure 周期数 | LCSH 周期数 | Pure E[AL] | LCSH E[AL] | Pure AL=8 | LCSH AL=8 |
|---|---:|---:|---:|---:|---:|---:|
| Greedy | 19,544 | 16,889 | 4.288 | 4.962 | 19.54% | 26.61% |
| T=1, top-p=0.7 | 21,833 | 19,189 | 3.838 | 4.367 | 12.85% | 17.14% |

两服务用不同卡分开采集。D 描述离散分布，不用于构造吞吐加速比。计时与 2,048 token 的配对消融另见任务一。

## 来源与复现

- 采集与计时见 [native.py](native.py)，D 计数见 [collect_d.py](collect_d.py)，调度见 [dispatch.py](dispatch.py)，绘图见 [plot.py](plot.py)。各模型读取原有 max2048/d10137c0ea0ea5743f51e4e85d2ecda45e2b0571/inputs 的模板和 ID，并核对 SHA-256。Raven 沿用冻结评测的无内置模板输入约定。具体 stop、版本、主机及失败运行见 [record.md](record.md)。
- 原始轨迹与日志保留于 A13 的 `/homes/ruoxi07/experiments/loopspec/2026-12-26-paper-motivation-figs/`。ac-模型短名目录下每题的 JSON 包含 prompt token、实际生成序列、回放 argmax 和 stop。DFLASH 和 LCSH 子目录保存逐请求证据。表格和图无需访问 GPU 即可重建。
