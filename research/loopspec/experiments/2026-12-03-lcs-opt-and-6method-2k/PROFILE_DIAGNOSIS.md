# A10 同卡 Profile 与历史回溯

状态：Round 7/10结束。SGLang候选8385144d2（运行时host优化来自767620a9b），官方挡位独立补测驱动53160ab1f；两者运行时树相同。Gate A七格全部通过原1-ULP、branch-stop及真实mixed-depth联合门禁；Gate B指定点和完整矩阵已采集，容量拒绝、OOM及strict分歧分别保留，不能概称全矩阵正确性通过。67个A10 CUPTI格点已闭合，42个AR/LCS格点进一步拆出lm_head；A10同卡两环境Event已复现周期关系反转。冻结参照运行时为Round1（34878c3e9），GPU0/GPU6/A12证据分别标注。

## Gate A：原生CDB与数值门禁

完整摘要见 `GATE_A_R6.csv`，每格21请求，CPU控制进程 `CUDA_VISIBLE_DEVICES=""`、子服务仅物理GPU6、完整R4/R32、native BF16、无invariant，`--bf16-gate --profile-cdb`。Huginn使用checkpoint原生context4096；首次误用默认8192的启动失败原样保留，不属于推理失败。

| 模型/方法 | strict全等 / 21 | first-divergence数 | mixed dispatch数 | 1-ULP / branch-stop / mixed-depth | exit |
|---|---:|---:|---:|---|---:|
| Ouro LCS | 15 | 6 | 165 | True / True / True | 0 |
| Ouro DFlash | 15 | 6 | 136 | True / True / True | 0 |
| Ouro DSpark | 13 | 8 | 124 | True / True / True | 0 |
| Raven LCS | 16 | 5 | 113 | True / True / True | 0 |
| Raven DSpark | 18 | 3 | 121 | True / True / True | 0 |
| Huginn LCS | 18 | 3 | 121 | True / True / True | 0 |
| Huginn DSpark | 18 | 3 | 121 | True / True / True | 0 |

所有mixed证据均为真实晚到请求共享core/GEMM执行，不是修改phase或逐请求独立回放。原6/21等strict差异没有被藏掉；1-ULP仅裁定相同前缀上的首次分歧，首次分歧之后条件前缀不同，不声称每个后续token独立通过。门禁同时保留合法EOS或请求预算的branch-stop证明。Round5固定延迟负载未产生mixed而失败，Round6通过实际decode事件触发晚到负载补足覆盖，没有降低质量阈值。


## Round6 Ouro同卡优化结果与闭合归因

原始normal四次重复与范围见 `PAIRED_OURO_R6.csv`。冻结1e7dff5d3（运行时34878c3e9）与候选8385144d2均使用A10 GPU6、同2K fixture、native BF16、prefill8192、独立HTTP请求、逐请求128输出；无profiler、无统计hook。

| 方法 | B1 frozen → candidate whole tok/s | B16 frozen → candidate whole tok/s | B16 whole变化 | B16 candidate live tok/s |
|---|---:|---:|---:|---:|
| AR | 36.909 → 36.775 | 278.766 → 278.557 | −0.08% | 276.596 |
| LCS | 129.359 → 129.260 | 680.756 → 769.236 | +13.00% | 811.475 |
| DSpark B3b | 199.674 → 199.618 | 701.618 → 798.028 | +13.74% | 868.202 |

DSpark比LCS高3.74%。候选B16四次范围LCS768.261–770.471、DSpark796.630–799.569，未只选最快值。两版本B1三方法均strict匹配各自AR；B16 LCS均8/16匹配、DSpark均16/16匹配，每次重复一致，未将已有LCS native BF16差异写成strict通过。

独立Event pass每regime排除首个诊断dispatch，满批均phase0。严格闭合到相邻dispatch间隔：

| 实现/方法，B16 | GPU stream ms | 周期间剩余间隔ms | dispatch ms |
|---|---:|---:|---:|
| Frozen AR | 56.7675 | 0.5379 | 57.3054 |
| Candidate AR | 56.8596 | 0.5325 | 57.3921 |
| Frozen LCS | 61.9813 | 9.0097 | 70.9910 |
| Candidate LCS | 61.8219 | 0.6720 | 62.4939 |
| Frozen DSpark | 75.0105 | 9.2615 | 84.2720 |
| Candidate DSpark | 74.7666 | 0.6894 | 75.4560 |

LCS/DSpark分别减少8.50/8.82ms调度周期，GPU stream仅变化约0.16/0.24ms。metadata split CPU均值从5.0295/5.1885ms每call降到0.0553/0.0616ms；候选每dispatch有两次轻量身份检查，不能把per-call和per-cycle混用。LCS逐结果处理exclusive约0.310ms/dispatch；`wait_counts`包含GPU等待，不能当CPU计算再加到GPU周期上。GPU stream与周期间隙之和才是本表闭合式。候选LCS减自身AR的dispatch差约5.10ms，冻结版本为13.69ms，已消除主要额外host税。

同一满批窗口用相邻同RID position增量计committed，防止整请求gamma与局部周期混用：

| 版本/方法 | 完整周期数 | 窗口gamma | committed / GPU stream tok/s | committed / dispatch tok/s | 客户端live（独立normal） | 客户端whole（独立normal） |
|---|---:|---:|---:|---:|---:|---:|
| Frozen LCS | 30 | 3.2917 | 849.973 | 741.878 | 729.818 | 680.756 |
| Candidate LCS | 33 | 3.3030 | 855.113 | 845.659 | 811.475 | 769.236 |
| Frozen DSpark | 16 | 4.1875 | 893.551 | 795.045 | 779.874 | 701.618 |
| Candidate DSpark | 20 | 4.2250 | 904.430 | 895.887 | 868.202 | 798.028 |

不同运行的窗口committed/周期数不同，因此此表保留局部gamma，并不冒称同一token窗口。相同GPU6的原Standalone聚合停止口径LCS847.17–848.65、Hybrid911.16–912.08tok/s；候选whole分别低约9.3%/12.5%，但满批dispatch窗口已接近其聚合吞吐。接受长度、停止口径及partial-batch生命周期不同，不能据此声称两者GPU kernel完全等速。

**whole提升的分子/分母拆分**：初始cohort排空后，whole计时窗口均覆盖2032个decode token；冻结LCS/DSpark仅平均1966.5/1916.5个。分子因素分别+3.33%/+6.03%，观察窗口速率因素（旧时长/新时长）分别+9.36%/+7.28%，乘积对应约+13.0%/+13.75%。完整请求E2E时长LCS13.3301→12.8963s（−3.25%）、DSpark13.2917→12.8275s（−3.49%），prefill仍主导E2E。不能将13%以上whole变化全部命名为GPU加速。

长尾掉批仍在：候选LCS live/whole窗口为2.2367/2.6416s，DSpark1.7254/2.5463s。rep0每请求验证cycle分布，冻结LCS为36×4、37×4、41×3、46×4、49×1；候选为36/37/41/46各4。冻结DSpark为23×4、25×2、28×2、33×3、34×1、39×3、40×1；候选为23/28/33/39各4。这一真实部分批次损失必须与Standalone `sum(committed)>=B*128`停止分开。原Standalone AR从cached首token再跑128 decode步，质量账本129 token；B1 LCS/Hybrid账本131/134，吞吐只计新committed，不能贴成逐请求恰好128的输出通过。

本节采用独立四次重复；完整矩阵另用两次重复，二者不能混成六次同一批实验。候选没有修改attention/GEMM/Markov数值实现。

### 原A10 GPU0：三模型Event复核

`EVENTS_R6_A10_CANDIDATE.csv`包含候选20格独立Event，冻结18个服务格点在`EVENTS_R6_A10_FROZEN.csv`。以下两边都为同一GPU0，均排除每regime首个诊断dispatch；不能与GPU6正式吞吐交叉相除。满批均phase0；不同运行的接受长度与有效周期窗口分别保留。

| 模型/B/方法 | frozen → candidate GPU stream ms | frozen → candidate dispatch ms |
|---|---:|---:|
| Ouro/16 LCS | 61.8769 → 61.6381 | 71.5916 → 62.3577 |
| Ouro/16 DSpark | 74.8448 → 74.5008 | 84.0947 → 75.2357 |
| Raven/16 LCS | 88.4183 → 88.1532 | 97.0282 → 88.8757 |
| Raven/16 DSpark | 93.6329 → 92.6987 | 102.2623 → 93.3947 |
| Huginn/4 LCS | 127.2062 → 127.0651 | 129.9109 → 127.6260 |
| Huginn/4 DSpark | 129.1147 → 129.1564 | 131.6571 → 129.6813 |

AR相邻dispatch基本不变：Ouro16 57.3059→57.2648、Raven16 38.2547→38.2470、Huginn4 93.5089→93.5359ms。B1同样没有明显收益，符合“批次元数据重复构建随B增长”的归因；数值kernel没有改动，不将有效窗口的亚毫秒变化全部归为优化。

### 三模型逐点accounting：诊断窗口

`ACCOUNTING_R6_A10_GPU0.csv`为冻结18格与候选20格逐点保存四种口径。稳态窗口只使用连续dispatch且RID集合完全相同的相邻position增量，gamma与对应GPU/dispatch时间在同一窗口；客户端live/whole来自同一Event pass，Standalone列来自同卡当前环境的原函数Event pass，保持累计提交停止。**本表全为诊断结果，不是无hook性能表**，避免将GPU0诊断与GPU6正式吞吐混算。以下展示候选大batch，全部B1数据在CSV。

| 模型/B/方法 | 局部gamma | 满批GPU tok/s | 满批dispatch tok/s | 客户端live | 客户端whole | 原Standalone聚合 |
|---|---:|---:|---:|---:|---:|---:|
| ouro/16/lcs | 3.303 | 857.673 | 847.505 | 809.596 | 766.497 | 848.620 |
| ouro/16/lcsh-dflash | 4.167 | 898.911 | 889.870 | 866.425 | 799.343 | 913.050 |
| ouro/16/lcsh-dspark | 4.225 | 907.612 | 898.510 | 863.587 | 795.745 | 913.050 |
| raven/16/lcs | 7.402 | 1343.951 | 1332.519 | 1211.069 | 1188.926 | 987.480 |
| raven/16/lcsh-dspark | 7.179 | 1239.798 | 1229.804 | 1093.733 | 1073.280 | 886.100 |
| huginn/4/lcs | 5.062 | 159.402 | 158.667 | 149.636 | 125.573 | 133.200 |
| huginn/4/lcsh-dspark | 4.838 | 149.886 | 149.235 | 142.661 | 123.721 | 126.130 |

Huginn4 LCS在满批dispatch窗口为158.667tok/s，却在whole窗口降到125.573；因此其whole低于Standalone133.2不能反推GPU周期更慢。Raven16 LCS从满批1332.519到whole1188.926也有掉批损失。Standalone Hybrid列保留原函数/原drafter，不假设它与两个SGLang draft变体具有相同checkpoint；各R32实现的初始化策略差异仍成立。完整源路径、周期数、committed分子、live/whole窗口时长和分子都在CSV。

## Round6候选CUPTI闭合表

20个候选CUPTI格点与20个独立Event格点全部完成；analyzer exit0、errors=[]。同原A10 GPU0、候选8385144d2、每regime排除首个诊断dispatch。完整分项见`WATERFALL_R6_A10_CANDIDATE.csv`；以下为紧凑表，GPU累计还包含CSV中单列的split-K reduce、RoPE、KV store、activation、copy/memset及Other。单位ms，每行严格满足 **GPU累计 − 重叠 + 剩余间隙 = Event区间**，未四舍五入的闭合误差为0。AR单位是step，LCS/LCSH单位是完整4/8-tick cycle。

| 模型/B/方法 | GEMM含head | 其中head | Attention scan/merge | Norm | GPU累计 | 重叠 | 剩余间隙 | Event闭合ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ouro/1/ar | 16.412 | 0.114 | 4.804/0.744 | 2.827 | 26.783 | 0.060 | 3.723 | 30.447 |
| ouro/1/lcs | 15.750 | 0.510 | 3.443/0.779 | 2.715 | 26.675 | 0.069 | 1.865 | 28.471 |
| ouro/1/lcsh-dflash | 16.708 | 未单分 | 3.602/1.002 | 2.768 | 28.840 | 0.070 | 1.865 | 30.634 |
| ouro/1/lcsh-dspark | 16.820 | 未单分 | 3.588/1.000 | 2.765 | 29.029 | 0.068 | 1.828 | 30.790 |
| ouro/16/ar | 15.753 | 0.131 | 33.862/1.272 | 2.711 | 56.763 | 0.130 | 3.679 | 60.311 |
| ouro/16/lcs | 18.786 | 0.576 | 34.062/1.437 | 3.015 | 62.006 | 0.162 | 1.690 | 63.534 |
| ouro/16/lcsh-dflash | 27.318 | 未单分 | 34.302/3.298 | 3.318 | 74.588 | 0.184 | 1.789 | 76.192 |
| ouro/16/lcsh-dspark | 27.457 | 未单分 | 34.247/3.295 | 3.322 | 74.903 | 0.187 | 1.784 | 76.500 |
| raven/1/ar | 20.016 | 0.289 | 3.517/0.799 | 1.203 | 29.012 | 0.095 | 2.293 | 31.210 |
| raven/1/lcs | 28.485 | 2.348 | 4.272/0.608 | 1.696 | 43.156 | 0.122 | 2.666 | 45.700 |
| raven/1/lcsh-dspark | 28.746 | 未单分 | 4.290/0.614 | 1.693 | 43.759 | 0.122 | 2.651 | 46.288 |
| raven/16/ar | 21.226 | 0.305 | 10.157/0.873 | 1.372 | 37.911 | 0.142 | 4.135 | 41.904 |
| raven/16/lcs | 46.653 | 3.119 | 28.068/2.240 | 1.798 | 88.790 | 0.189 | 3.058 | 91.659 |
| raven/16/lcsh-dspark | 50.040 | 未单分 | 28.324/2.288 | 1.838 | 93.459 | 0.192 | 2.899 | 96.166 |
| huginn/1/ar | 67.710 | 0.429 | 5.354/0.626 | 1.800 | 78.105 | 0.162 | 2.491 | 80.434 |
| huginn/1/lcs | 84.482 | 3.452 | 7.027/0.486 | 2.360 | 101.069 | 0.199 | 2.196 | 103.065 |
| huginn/1/lcsh-dspark | 85.260 | 未单分 | 7.021/0.487 | 2.421 | 102.432 | 0.188 | 2.176 | 104.419 |
| huginn/4/ar | 66.316 | 0.434 | 21.038/0.554 | 1.992 | 92.697 | 0.162 | 1.747 | 94.281 |
| huginn/4/lcs | 96.247 | 3.503 | 20.602/0.957 | 2.486 | 127.405 | 0.197 | 2.235 | 129.443 |
| huginn/4/lcsh-dspark | 97.391 | 未单分 | 20.734/0.986 | 2.561 | 129.516 | 0.200 | 2.112 | 131.428 |

CUPTI与span/event节点有扰动；这些Event区间不能代替前文无CUPTI Event时间或normal吞吐。12个AR/LCS格点进一步按源代码中每个head前的GEMM数量核对（Ouro AR769/LCS193、Raven833/133、Huginn561/85），每个graph数量及总GEMM耗时守恒均通过，head是GEMM列的子项，不重复相加。Hybrid包含draft与target多种head，未用未经核验的顺序猜测单独时间，其总GEMM、tail分解及head行数仍完整保留。

冻结Standalone/服务47格见`WATERFALL_R3.csv`，两者与本表处于同一GPU0；完整新旧Event另表。候选没有改数值kernel，Ouro16 LCS累计62.006ms、DSpark74.903ms与冻结参照接近，再次支持主要收益位于GPU周期外。CUPTI剩余间隙包含instrumentation/driver/device等待，不能再次加到normal dispatch并称作真实host税。

## 官方六方法矩阵的入口与边界

最终矩阵固定A10 GPU6、Torch2.14.1/cu130、e38三模型2K fixture、greedy、128-token预算、忽略EOS、decode CUDA Graph。SGLang四方法共用1/2/4/8/16 graph桶、context4096、prefill8192、position初始化（R32）；每格两次无hook计时。LoopCache与Floodgates均从只读官方实现调用，原始模型、权重、fixture SHA、完整token和命令存于每格provenance。没有复用历史脚本的LoopCache测法。

- **LoopCache**：官方SHA `e8bb649c260dce7ece85958ce1288b131596c74e`。B1使用`loopcache.runtime.generate`单批融合路径，B≥2使用`loopcache.batching.generate_batch`。每B独立worker，先128-token warmup，再两次无hook计时；`method="auto"`在2K解析为M1，显式Cyclic为Ouro M3、R32 M2，分别保存。B1另用官方full-depth eager AR做质量配对，其时间不作为CUDA Graph AR性能。计时pass不统计replaced；独立statistics pass计graph replay，gamma=`decoded_tokens_excluding_prefill/(B*replays)`。M1的一次replay是dynamic tick，另列depth-equivalent gamma，不能直接与M2/M3完整cycle混比；accept_rate标为`N/A (official unexposed)`。统计输出必须与计时输出一致。
- **Floodgates**：官方SHA `351b77a66f18b7e0bd1eee1c651e49345e34fe04`。Ouro B1用融合`Engine`，其他batch用`BatchEngine`；R32用`RavenBatchEngine`，Huginn按官方实现要求选择支持interleaved RoPE的inductor elementwise。`DET=0`，native官方快速GEMM，完整R4/R32；plain为内部AR，fixed与cost分别报告（Ouro B1只有fixed）。所有输出按128预算计数，raw overshoot另存。官方`t_decode`在最后look-ahead drain前结束，因此同时保留同步外层wall；batch路径另列`wall-t_prefill`，B1通过独立diagnostic pass测prefill/drain边界，不把hook混入计时。
- **比较范围**：SGLang主列为whole decode，另列live和E2E；LoopCache主列为官方decode，另列prefill+decode与同步调用时间；Floodgates主列为官方decode，另列完整drain边界。不能把这些边界直接视为严格相同E2E吞吐。R32 SGLang/Floodgates使用position seed0，LoopCache保留官方request-bank seed1234，历史Standalone保留显式state pool seed20261201；即使prompt相同，也不能声称跨实现latent状态完全相同。每种路径分别与自身AR对比。
- **质量及失败**：acquisition exit0仅表示完成采集；所有strict分歧、OOM、容量拒绝与未导出的统计分别记录。Gate A的1-ULP/branch-stop结论限于其21请求负载，不自动覆盖矩阵内每个2K输出。官方库不原生导出的batch AR parity明确为N/A。

Ouro官方矩阵已经完整采集：LoopCache B1 auto/Cyclic均在token26与官方AR严格分歧；Floodgates B1/2/4 fixed/cost匹配自身AR，B8/16两种spec策略均存在严格分歧。这些结果不因吞吐较高而被过滤，也不被称为无损通过。Raven B1 LoopCache双挡均strict匹配自身AR；Huginn B1结果及全部batch列在最终矩阵，未导出的batch parity保持N/A。

## 最终矩阵与Gate B（A10 GPU6）

完整账本见 [MATRIX_A10_GPU6.csv](MATRIX_A10_GPU6.csv)（170条），主表见 [comparison_2k.csv](comparison_2k.csv)（15行）。170条包含60个SGLang格点、30个LoopCache挡位、44个Floodgates挡位及36个Standalone格点；160条完成两次计时，5条KV容量拒绝、2条LoopCache独立OOM、3条Floodgates公共初始化OOM后未进入模式。**完成采集不等于160条均通过正确性。** 每条保留原始路径、driver/implementation SHA、fixture hash、两次范围、质量账本和失败；Standalone来自原实验函数，没有对应独立Git implementation SHA，driver SHA与函数路径另存。

下表单位tok/s，均值取两次，不筛选最快样本。SG列为whole decode；LC/FG为官方decode窗口。†表示至少一次与自身AR strict不一致，尚未逐点1-ULP裁定；‡表示官方batch API未导出paired AR，不能写作通过；无标记的已测格点strict一致。OOM不填零吞吐，不删除该行。表用于并列展示各实现的原生decode口径，不能将不同窗口的比值称为严格相同E2E加速比。

| 模型/B | SG AR | LoopSpec | LCS | LCSH-DS | LC auto | LC Cyclic | FG fixed | FG cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ouro/1 | 36.94 | 102.18 | 128.71 | 199.50 | 85.52† | 67.15† | 180.67 | — |
| ouro/2 | 72.48 | 149.49† | 240.34 | 295.79 | 87.31‡ | 84.74‡ | 439.41 | 442.81 |
| ouro/4 | 126.41 | 181.29† | 334.19† | 356.13† | 139.41‡ | 141.74‡ | 550.88 | 553.48 |
| ouro/8 | 197.81 | 205.17† | 520.37† | 654.94† | 183.92‡ | 232.77‡ | 645.88† | 715.30† |
| ouro/16 | 277.68 | 254.04† | 769.85† | 796.94 | 247.11‡ | 345.65‡ | 769.59† | 936.61† |
| raven/1 | 33.45 | 118.28 | 174.57 | 162.06 | 123.50 | 72.96 | 217.02 | 217.45 |
| raven/2 | 66.52 | 164.13 | 321.15 | 315.34 | 146.93‡ | 88.30‡ | 401.21 | 421.96 |
| raven/4 | 129.63 | 219.63 | 557.92† | 509.48† | 148.78‡ | 168.81‡ | 491.95 | 530.68 |
| raven/8 | 236.31 | 267.01 | 912.79 | 837.14 | 187.79‡ | 293.51‡ | 807.08 | 877.22 |
| raven/16 | 415.75 | 314.82† | 1192.95† | 1076.41 | 201.29‡ | 453.74‡ | 1030.90† | 1261.52† |
| huginn/1 | 12.57 | 39.12 | 65.89 | 61.79 | 25.64 | 48.53 | 63.83 | 64.45 |
| huginn/2 | 23.92 | 41.89† | 80.82† | 75.32† | 34.29‡ | 47.08‡ | 78.26 | 83.05 |
| huginn/4 | 42.54 | 56.28† | 124.94† | 123.16† | 48.39‡ | 80.78‡ | 96.75 | 106.06 |
| huginn/8 | 73.89 | KV容量不足 | 200.03† | 198.09† | 63.86‡ | 112.48‡ | 151.81† | 175.48 |
| huginn/16 | KV容量不足 | KV容量不足 | KV容量不足 | KV容量不足 | OOM | OOM | 初始化OOM | 初始化OOM |

LoopCache在B1走官方单批融合路径；2K auto解析为M1，Cyclic为Ouro M3/R32 M2。28个成功挡位的独立statistics输出全部与timing输出一致，accept_rate为N/A，不累计飞行中replaced。Huginn B16 auto（driver8385144d2）和独立Cyclic（driver53160ab1f）各自warmup prefill在norm_2的FP32临时量申请84MiB时OOM；显存仅余58.94MiB。Cyclic配置已核对requested=2、resolved.method=2、graph_enabled=True，但OOM发生在graph运行之前，不能声称该格完成CUDA Graph性能测量。两次worker exit2，controller exit0表示失败记录与清理完成。

Huginn SGLang B16的AR/LCS容量24724、DSpark24059，LoopSpec B8/16容量16822，均在admission检查拒绝。独立B8/B16服务复测也失败，保存原尝试与独立配置。Floodgates B16在RavenBatchEngine公共V缓存初始化申请372MiB时OOM；plain/fixed/cost均未执行，表中两种spec挡位共享这一初始化失败证据，不能冒称三次独立OOM。未调小B、上下文或输出预算来填充失败格。

### 官方decode与完整调用边界

为避免把遗漏最后drain的官方decode窗口当作同口径服务速度，下表另列同步完整调用（统一B×128输出除平均调用时间，包含prefill；SG包含HTTP/服务开销，LC/FG包含其API实际图准备和最后输出处理）。LC/FG各取前表native decode最快的成功挡位并注明，不能把该选择改称完整调用最快。FG drain后decode来自同步外层wall减官方prefill，仍包含该API的其他调用开销，原始时间全部在CSV。

| 模型/B | SG DSpark完整请求 tok/s | LC选用挡位：官方decode / 同步完整调用 tok/s | FG选用挡位：官方decode / drain后decode / 同步完整调用 tok/s |
|---|---:|---:|---:|
| ouro/1 | 96.72 | auto: 85.52 / 56.68 | fixed: 180.67 / N/A* / 105.49 |
| ouro/16 | 159.66 | cyclic: 345.65 / 170.12 | cost: 936.61 / 929.47 / 281.06 |
| raven/1 | 113.63 | auto: 123.50 / 78.60 | cost: 217.45 / 217.40 / 134.56 |
| raven/16 | 309.48 | cyclic: 453.74 / 192.54 | cost: 1261.52 / 1257.78 / 273.20 |
| huginn/1 | 41.02 | cyclic: 48.53 / 25.91 | cost: 64.45 / 64.45 / 39.43 |
| huginn/4 | 61.75 | cyclic: 80.78 / 41.96 | cost: 106.06 / 105.93 / 51.62 |

*Ouro B1官方引擎不返回prefill分项，故normal pass的drain后decode为N/A；独立boundary-diagnostic.json保存prefill测量，不混入无hook计时列。完整调用包含prefill/setup，与稳态decode排名可以不同；既不能用native decode漏计drain，也不能用某框架每调用重建图的setup成本声称其GPU steady-state更慢。质量标记沿用主表。

### Gate B指定点与Standalone

以下12个模型/B组合的AR/LCS/Hybrid三方法均测得，Standalone与SGLang都固定GPU6和当前环境，每格两次。Standalone仍采用原聚合提交停止，SG逐请求128输出；原Hybrid drafter与SG DSpark也不是跨实现同一权重声明。strict/短输出账本见CSV，不把相同prompt等同于相同R32 latent。

| 模型/B | Standalone AR / LCS / Hybrid | SG AR / LCS / DSpark whole | SG LCS / DSpark live |
|---|---:|---:|---:|
| ouro/1 | 43.44 / 146.57 / 208.66 | 36.94 / 128.71 / 199.50 | 128.71 / 199.50 |
| ouro/4 | 140.80 / 403.82 / 475.00 | 126.41 / 334.19 / 356.13 | 368.47 / 457.92 |
| ouro/8 | 217.23 / 628.44 / 706.72 | 197.81 / 520.37 / 654.94 | 581.98 / 704.04 |
| ouro/16 | 299.08 / 847.91 / 911.62 | 277.68 / 769.85 / 796.94 | 812.84 / 864.40 |
| raven/1 | 25.03 / 120.44 / 117.84 | 33.45 / 174.57 / 162.06 | 174.57 / 162.06 |
| raven/4 | 83.52 / 394.09 / 373.18 | 129.63 / 557.92 / 509.48 | 565.88 / 523.72 |
| raven/8 | 136.10 / 618.89 / 566.93 | 236.31 / 912.79 / 837.14 | 924.37 / 853.97 |
| raven/16 | 250.89 / 987.26 / 885.16 | 415.75 / 1192.95 / 1076.41 | 1210.42 / 1096.20 |
| huginn/1 | 11.44 / 57.75 / 52.03 | 12.57 / 65.89 / 61.79 | 65.89 / 61.79 |
| huginn/2 | 21.44 / 82.16 / 78.59 | 23.92 / 80.82 / 75.32 | 94.86 / 95.06 |
| huginn/4 | 39.02 / 132.69 / 125.57 | 42.54 / 124.94 / 123.16 | 147.84 / 141.98 |
| huginn/8 | 67.70 / 218.31 / 211.16 | 73.89 / 200.03 / 198.09 | 235.63 / 220.54 |

Ouro16本表两次复测DSpark796.94 > LCS769.85；独立四次冻结/候选配对为798.03 > 769.24，均满足用户指定的顺序。对本表同卡Standalone，SG whole LCS低9.20%、DSpark低12.58%；Raven16 LCS/DSpark分别高20.83%/21.61%。这些是明确保留停止/latent/drafter差异的原生吞吐差距，不能代替算法质量等价或相同停止下的加速比。Huginn B≥2的whole仍低于Standalone，而满批live更高，前文matched-window accounting给出了长尾掉批解释。

Gate A七格通过并不覆盖这些2K strict差异；本任务没有把矩阵全部判为“无损通过”。在要求每个矩阵点严格等价后才发表统一速度排名的情形，仍需逐点相同前缀logits裁定及统一R32初始状态。当前提供完整证据，不修改官方算法或削弱门禁来消除差异。

## A10 GPU6 独立配对基线（Round5前）

用户要求寻找可用GPU后，A10 GPU6释放，固定UUID `GPU-cb6f61c7-9ca8-fe07-b00e-6f4b177a93e6`重新测量。driver冻结于只读用途worktree `profile_r4_driver_wt`、SHA1e7dff5d3，运行时仍34878c3e9；主worktree后续pull不会改变此参照。当前Torch2.14.1/cu130、同份Ouro 2K fixture、独立请求、prefill8192、greedy128。normal四次均值：

| Ouro | B1 whole/live tok/s | B16 whole tok/s | B16 live tok/s |
| --- | ---: | ---: | ---: |
| AR | 36.909 | 278.766 | 276.792 |
| LCS | 129.359 | 680.756 | 729.818 |
| LCSH-DSpark B3b | 199.674 | 701.618 | 779.874 |

B16独立Event诊断（排除各regime首个dispatch）再次确认满批同phase0：AR GPU stream56.7675ms、dispatch57.3054ms；LCS61.9813/70.9910ms；DSpark75.0105/84.2720ms。同批metadata split CPU分别LCS5.0295ms、DSpark5.1885ms。该卡重复支持host拆批瓶颈，不依赖A12推算。正常请求gamma有轻微分支变化（LCS3.136–3.175、DSpark4.113–4.164），后续收益同时报告输出/接受长度，不能只除吞吐。原始证据在`profile_r4_a10_gpu6/`，事件分析`event-summary.json` errors=[]。

Round5候选767620a9b的10项原生CPU合约已通过，Round6扩展至13项全部通过；旧timeline测试在冻结参照与候选均存在同一长度外清零断言失败，详情见record。表中不是优化后结果。

### A10 GPU6 真实晚到混phase对照

同一张GPU6、Ouro 2K B16，先提交8请求，确认全部已输出decode token后再提交后8；显式在prefill前开启Event诊断。冻结参照1e7dff5d3与候选767620a9b均保留完整128-token输出，不伪造phase。排除每regime首个诊断dispatch后的满批mixed区间如下。四tick折算仅用于周期尺度比较，不将任意四次调用冒称相同提交窗口。

| 实现 | 方法 | 满批mixed tick数 | GPU stream ms/tick | dispatch ms/tick | 四tick GPU / dispatch ms |
|---|---|---:|---:|---:|---:|
| 冻结Round1 | LCS | 120 | 16.1526 | 18.4382 | 64.6102 / 73.7528 |
| host候选 | LCS | 128 | 16.1540 | 16.4637 | 64.6161 / 65.8547 |
| 冻结Round1 | DSpark | 68 | 20.4277 | 22.9094 | 81.7106 / 91.6378 |

LCS GPU时间基本不变，dispatch减少约1.975ms/tick，即约7.90ms/四tick。此为调度诊断收益，不能替代无hook正式吞吐；不同运行的请求生命周期与有效tick数保留，未把它当逐token配对。候选完整trace有173次mixed dispatch，其中129次满批；原生跨phase共享core/GEMM能力仍在。Round5原质量负载固定延时未覆盖mixed而退出1；Round6改为等待真实decode的到达barrier，保持质量判定不变。

### A10 GPU6 attention 与 Markov复核

1152行attention数据见 `ATTENTION_A10_GPU6.csv`，198行GEMM/Markov见 `COMPONENTS_A10_GPU6.csv`。实际脚本与PYTHONPATH固定1e7dff5d3；provenance的cwd SHA为767620a9b，完整队列命令记录这一区别，两者数值kernel树相同。

| MQ路径，连续/打乱物理页 | 当前 paged MQ ms | 扫描最小 ms | 最小值配置 | 原Standalone MQ ms | AR Q1 ms |
|---|---:|---:|---|---:|---:|
| Ouro B16 连续 | 0.17706 | 0.17476 | S2 BN32 w4 stage3 | 0.18269 | 0.17273 |
| Ouro B16 打乱 | 0.18058 | 0.17798 | S2 BN32 w4 stage2 | 0.18282 | 0.17518 |
| Raven B16 连续 | 0.11383 | 0.10260 | S1 BN64 w4 stage2 | 0.13648 | 0.06037 |
| Raven B16 打乱 | 0.11460 | 0.09819 | S1 BN64 w4 stage3 | 0.13646 | 0.05987 |
| Huginn B4 连续 | 0.13439 | 0.13254 | S4 BN64 w4 stage3 | 0.14233 | 0.12722 |
| Huginn B4 打乱 | 0.13995 | 0.13924 | S4 BN64 w4 stage3 | 0.14222 | 0.13421 |

MQ含多query与tail，AR仅单query共同prefix，工作量不同；表中不能直接用AR列作为MQ等价加速比。候选扫描最小值不是已验证的端到端优化。资源列保留register、spill、shared memory与cubin；没有把静态寄存器数冒称实测occupancy。逐cubin的cuobjdump12.8核验：Ouro当前/最快均72 registers，Raven96，Huginn128，STACK/LOCAL均0；Triton动态shared分别为39168→21632、20736→20480、39168→39168bytes。cuobjdump静态SHARED=0不表示没有运行时动态shared。Ouro分页路径没有比原contiguous MQ慢，支持优先消除已证实host税；Raven存在后续kernel调优空间。

另在空闲A12同型号A100上加载上述A10原cubin，调用CUDA driver `cuOccupancyMaxActiveBlocksPerMultiprocessor`，仅查询资源上限、不执行kernel计时。128 threads/block、真实动态shared下，Ouro当前/扫描最快为4/7 blocks per SM（理论25%/43.75%），Raven5/5（31.25%），Huginn4/4（25%）。SM属性实读为2048 threads、65536 registers、167936 bytes shared。这不是Nsight测得的achieved occupancy；Ouro更高理论occupancy仍只带来约1.3%的该微基准最小值改善，不能按occupancy比外推端到端收益。原始资源查询 `round5_a10_gpu6/attention-occupancy-a12-resource-query.json`，查询后GPU0归零。

MQ combined输出另与同数学输入的FP32 attention参考比较（不计入时间）：Ouro所有配置max-abs误差0.000442–0.000575，Raven0.000481–0.000684，Huginn SGLang0.000469–0.000631；Standalone也在相同量级。逐stage中间值未贴输出误差，AR工作量不同未套用该MQ参考。这是微基准误差报告，不替代生产模型token/1-ULP门禁。

七个依赖Markov步骤的synthetic-hidden/真实权重微基准（ms）：

| 模型/B | 当前 | 复用embedding | fused bias+argmax |
|---|---:|---:|---:|
| Ouro/1 | 0.4460 | 0.4261 | 0.2947 |
| Ouro/16 | 0.6685 | 0.4819 | 0.3531 |
| Raven/1 | 0.6746 | 0.5449 | 0.2879 |
| Raven/16 | 0.8008 | 0.7305 | 0.4312 |
| Huginn/1 | 0.4295 | 0.4126 | 0.2492 |
| Huginn/4 | 0.4392 | 0.4141 | 0.2580 |

全部exact token、bias与最小索引tie检查通过。该量级小于已证实约8ms的host周期税；Round6不引入额外Markov数值候选，收益不叠加进生产结果。

## 历史与初始waterfall的固定口径

- GPU：A10 GPU0，UUID `GPU-28724466-676c-013c-747a-ae88ed3f11ec`，A100-SXM4-80GB。
- 解释器：原 conda Torch2.8.0+cu128 与指定 venv Torch2.14.1+cu130 分开配对。
- e38 三模型 fixture 各4条2048-token输入；完整 IDs 随每次结果保存，较大B重复4条输入。
- 性能无 invariant、无 profiler；诊断 profile 独立运行。Standalone 保留累计提交阈值，服务保持逐请求128输出，不能直接当同一停止口径。
- Ouro完整R4，Raven/Huginn完整R32。R32原Standalone显式随机状态池与服务position初始化分别标记。

## 已核对的历史事实

1. `0ab88db24` 默认无条件安装 invariant GEMM；现有 Dec1报告是TP2/512输出，AR使用另一个冻结SHA。不能由其表格推导TP1/native/128输出优于Standalone。
2. `4473cdaad` 把 invariant linear 改成显式诊断开关，恢复native BF16路径；这是实现变化证据，尚不是本次性能二分结果。
3. Round1 OuroB16 LCS whole673.65/live722.27/gamma3.136，但strict token parity有8/16 mismatch。DSpark B3b16/16通过，DFlash4/16 mismatch，b2b3b目录未保存parity。需独立1-ULP/branch-stop门禁。
4. 69.5ms是全程gamma与live-B吞吐反推值；不是直接event周期。AR57.3ms也由吞吐反推，二者统计窗口有差异。实测waterfall必须另取同批同周期。
5. 当前已取回的Git refs中没有`2026-12-01-lcsv2-bf16`或`2026-10-29-cdb-v2`同名分支，按对应实验目录的提交历史核查。前者`report.md`明确记录LCS checkout5eae4d46b的运行时树等同0ab88db24，AR/其他服务对照使用55bd66a5b，TP2、512输出及invariant路径；后者主`results.md`为9bf97cdca、X5 RTX5090、非Thinking及正常EOS。之后17b55e656/314f62a6d新增的Thinking检查属于独立`2026-10-29-thinking-batch-profile`任务，不能混作同A10/同2K fixture的历史对照。正式`loopspec`及`origin/loopspec`均保持82a851f6fe12c6e17354054fd7b160594f203b66，其speculative树包含LoopSpec但没有LCS worker；本任务仅沿`loopspec-test`推进。

## 历史定位的证据边界

历史指定SHA同卡重测已完成，未观察到所指定区间的B16回退；不能给没有证据的退化区间编造二分结论。事件校准、同窗口accounting、coalesce/SSE消融与显式真实晚到mixed-phase配对已完成；Gate A七格通过；Gate B及官方矩阵结果见前文。没有测得的相邻历史commit净性能变化、未逐点裁定的2K输出1-ULP及未分离的Hybrid head耗时仍明确保留为局限。

### 资源变更与结果分层

02:39UTC起A10 GPU0被外部任务占用，Round4 GPU队列尚未开始；未终止该任务。用户随后明确要求“寻找一切可用GPU”。按A10→A11→A12→A13→X5核查，A12八张A10080GB全部空闲，选择GPU0（UUID `GPU-5a664f81-ad65-8947-c6c2-cbb7b4b50d4e`）继续补充诊断。A10旧等待队列随后取消，避免失效环境自动运行。A12两环境及方法配对固定同一GPU0，独立输出 `profile_r4_a12/` 与 `profile_r4_a12_retry1/`，03:57UTC结束确认0MiB。下文未标A12的既有结果仍来自A10原GPU0，不跨卡相除。

03:55UTC A10 GPU4–7释放，选择GPU6 UUID `GPU-cb6f61c7-9ca8-fe07-b00e-6f4b177a93e6`重建优化前后及Standalone的同卡配对。冻结参照worktree为1e7dff5d3（运行时34878c3e9），输出 `profile_r4_a10_gpu6/`，不与原GPU0/A12合成比值。

## 新实测：原 Torch2.8.0+cu128 / A10 GPU0

入口提交 `20d728b45`。各值为两次无 profiler 测量的范围；源函数、完整输出及 fixture 保存在远端 `profile_r2/standalone-t28-{model}/`。吞吐使用原累计提交停止口径，不能直接与服务逐请求128停止等同。

| 模型 | B | AR tok/s | LCS tok/s | Hybrid tok/s | LCS gamma | Hybrid gamma |
|---|---:|---:|---:|---:|---:|---:|
| Ouro | 1 | 38.828–38.830 | 144.57–144.74 | 201.34–203.93 | 3.611 | 5.542 |
| Ouro | 8 | 175.903–175.923 | 617.64–618.21 | 681.41–681.59 | 3.237 | 4.169 |
| Ouro | 16 | 226.027–226.200 | 804.76–804.88 | 869.09–870.31 | 3.165 | 4.169 |
| Raven | 1 | 23.826–23.911 | 114.35–114.39 | 115.97–117.00 | 7.278 | 7.529 |
| Raven | 16 | 218.159–218.167 | 948.33–951.02 | 884.36–885.07 | 7.250 | 7.236 |
| Huginn | 1 | 11.019–11.021 | 57.30–57.31 | 54.02 | 6.842 | 6.600 |
| Huginn | 4 | 33.660–33.668 | 126.02 | 126.02–126.09 | 5.048 | 5.190 |

Ouro B1 三方法前128 token一致；B8 LCS/Hybrid在重复prompt索引3的行从token11开始不一致；B16 LCS有8/16行在token10/26开始不一致。此处仅记录strict差异，尚未裁定1-ULP。Raven B16 LCS有4行只产生123 token，Hybrid有4行只产生124 token；其已产生前缀一致不能写成每请求128-token parity通过。

旧环境 Ouro B16 与用户历史 A12 数值接近，因此硬件差异并不能解释所述大幅差距；这一结论仅限已测形状及旧环境。新环境结果见下表，不能未经 kernel 分解把环境差异全部归为 cuBLAS。

## 新实测：Ouro / Torch2.14.1+cu130 / A10 同一 GPU0

入口 `d06a1dec1`；只读原函数和权重不变。为兼容原模型使用任务目录中的Transformers4.57.1/tokenizers0.22.2/hub0.36.2/kernels0.11.0，原2.8环境也为Transformers4.57.1/hub0.36.2（无kernels可选包）。SGLang服务仍使用原指定环境的Transformers5.19。此依赖差异明确保留，未改原环境。

| B | AR tok/s | LCS tok/s | Hybrid tok/s | LCS gamma | Hybrid gamma |
|---:|---:|---:|---:|---:|---:|
| 1 | 43.629–43.642 | 146.88 | 208.77–209.11 | 3.611 | 5.542 |
| 8 | 217.807–217.933 | 635.21–635.46 | 714.85–715.79 | 3.195 | 4.067 |
| 16 | 300.155–300.179 | 853.67–855.03 | 915.49–916.75 | 3.183 | 4.025 |

**已证实的重要混杂因素**：同卡B16 AR由226.11升至300.17（约+32.8%），计时循环每step由约70.76ms降至53.30ms；LCS只提高约6.2%。因此不能再把“当前SGLang AR比旧Standalone AR快23.4%”当作服务实现收益，也不能跨Torch版本论证LCS/AR周期关系反转。后续两环境CUPTI将主要变化定位到AR attention，而非GEMM，详见下文。

新环境B1 LCS/Hybrid与配对AR在token26严格不一致；B16 Hybrid中同一累计停止点的输出长度为167/139/106/75（各重复4行），其中两类prompt有token26/11首分歧。不能把915–917 tok/s当作16个请求各完成128的服务吞吐，也不能把前缀一致写成全长parity通过。原始结果：远端 `profile_r3/standalone-t214-compat2-ouro-normal/`。

### R32 / Torch2.14 同卡补齐

| 模型 | B | AR tok/s | LCS tok/s | Hybrid tok/s | LCS gamma | Hybrid gamma |
|---|---:|---:|---:|---:|---:|---:|
| Raven | 1 | 24.960–24.978 | 120.42–120.55 | 117.18–117.89 | 7.588 | 7.529 |
| Raven | 16 | 252.259–252.264 | 989.81–989.82 | 886.07–888.44 | 7.139 | 6.987 |
| Huginn | 1 | 11.491–11.497 | 57.98–58.01 | 52.18–52.21 | 6.842 | 6.286 |
| Huginn | 4 | 39.078–39.117 | 133.41–133.48 | 126.46–126.51 | 5.180 | 5.038 |

原函数及显式状态池策略不变，路径 `profile_r3/standalone-t214-compat2-{raven,huginn}-normal`，两进程exit0。Raven B1前128一致；B16 LCS四行仅115 token，Hybrid四行114 token且token113出现分歧。Huginn B1前128一致；B4 LCS输出179/112/126/105 token，最后一行token69出现分歧。这些未满足完整128-token严格parity，不能仅引用吞吐而省略该限制。

## 首批 CUPTI waterfall（诊断，非正式性能）

Ouro Standalone、当前Torch2.14、GPU0、B16。通过CPU范围中的CUDA runtime/driver correlation选择GPU kernel，AR共128 step、LCS共41 cycle。范围从首个decode replay前最后一次cudaDeviceSynchronize结束，到末个replay后首次cudaDeviceSynchronize结束；排除图捕获。分项为GPU活动累计时间，另按全部GPU活动时间区间的并集扣除重叠，再由范围wall减GPU并集得到间隙；未把嵌套event重复相加。

| 分项 ms/step或cycle | AR | LCS |
|---|---:|---:|
| core GEMM/GEMV | 15.5592 | 18.2550 |
| lm_head GEMM | 0.1300 | 0.5651 |
| cuBLAS GEMM split-K reduction | 0.9688 | 0.6940 |
| contiguous prefix attention | 33.8293 | 33.8751 |
| split/tail merge | 0.4587 | 2.8333 |
| Norm | 1.7675 | 2.0058 |
| RoPE + KV store | 0.5667 | 0.8068 |
| activation | 0.4198 | 0.5590 |
| GPU memcpy | 0.0034 | 0.0216 |
| other GPU kernels | 0.0385 | 0.3686 |
| GPU活动合计 | 53.7417 | 59.9842 |
| 减去GPU活动区间重叠 | -0.1170 | -0.1573 |
| GPU活动时间并集，小计不重复相加 | 53.6247 | 59.8269 |
| 范围内剩余间隙/host/driver | 0.1416 | 6.4293 |
| **闭合范围wall** | **53.7663** | **66.2563** |
| replay CUDA event，另列不相加 | 53.7612 | 65.3329 |

lm_head按原函数的线性层调用顺序识别，并逐graph验证计数：AR769个GEMM中的最后一个；LCS772个中的第193/386/579/772个。计数分别对应192个core layer×4线性层加head。原始trace、replays、`waterfall-exploratory.json`、`lm-head-exploratory.json`留在 `profile_r3/standalone-t214-compat2-ouro-profile/B16-{ar,lcs}`。仓库profiler技能对过滤后的B1 AR也完成分类，`triage.txt`明确graph-on Python调用点不能直接反推到单层。

**解释边界**：LCS CUPTI pass的66.26ms明显高于无profiler的约59.6ms，存在约6ms可见扰动。不得把该扰动写成正常推理开销；后文A10/A12独立event-only校准已将无CUPTI的周期与此表分开。即便只看GPU kernel，LCS相对AR也多约6.24ms：prefix扫描几乎相同，增加主要来自GEMM主体约3.13ms（计入split-K reduction后净增约2.86ms）及tail merge约2.37ms。单周期更慢与总吞吐更高不矛盾，因为LCS每周期提交多个token。SGLang对应waterfall见后文及WATERFALL_R3.csv，不能用此Standalone表替代服务路径的根因结论。

现场模型配置另核实：Ouro及DFlash词表49152，Raven128256，Huginn65536；后续Markov微基准使用实际词表，用户举例的151936不是这组checkpoint的尺寸。

## 历史指定点：同卡重测

- `0ab88db24` 原默认AR：B1约36.8，B8 whole192.10–192.34，B16 whole268.46–268.59 tok/s。该commit使用当时的AR调度语义，不能假设与后续full-depth AR默认路径相同。
- `0ab88db24` native cuBLAS诊断消融，显式绕过默认invariant安装且日志确认，decoupled_layers=4：B1 whole121.106–121.298，gamma3.5278；B8 whole390.70–391.21/live424.49–424.99；B16 whole525.88–526.28/live560.43–561.00，gamma3.331。默认invariant诊断结果单列在本表后，不纳入正式性能排名。
- 首次后续历史启动被端口TIME_WAIT拒绝；没有正在监听的他人服务，也未终止他人进程。保留失败，改用每方法独立端口重新采集，无运行时源码改动。

下面为每格两次均值，单位tok/s；每个提交的AR/LCS使用同一物理GPU0、当前Torch2.14环境、相同e38 fixture、逐请求128输出及stream_interval=1。采集入口为d06a1dec1；原始每次请求事件在远端 `profile_r3/history2-<sha>-<method>/<method>/B*/rep*.json`。50c6e2146与f2e9bb468的 `python/sglang` 树完全相同，选择后者覆盖该历史点。

| 提交 | B | AR whole | LCS whole | LCS live-B | LCS gamma |
|---|---:|---:|---:|---:|---:|
| f2e9bb468 | 1 | 36.852 | 129.446 | 129.446 | 3.4324 |
| f2e9bb468 | 8 | 198.464 | 471.441 | 505.807 | 3.0788 |
| f2e9bb468 | 16 | 279.647 | 642.008 | 689.427 | 3.0741 |
| 66c280111 | 1 | 36.956 | 128.660 | 128.660 | 3.4324 |
| 66c280111 | 8 | 198.590 | 469.478 | 501.336 | 3.0741 |
| 66c280111 | 16 | 278.770 | 644.729 | 692.431 | 3.0788 |
| 34878c3e9 | 1 | 36.742 | 129.525 | 129.525 | 3.4324 |
| 34878c3e9 | 8 | 198.482 | 482.626 | 545.619 | 3.0602 |
| 34878c3e9 | 16 | 279.691 | 669.581 | 718.061 | 3.1358 |

0ab88db24默认invariant路径仅作诊断：B1 whole/live91.811；B8 whole322.344/live342.632；B16 whole403.351/live418.569。它不参加native性能排名。旧AR无当前full-depth opt-out开关，显式native LCS绕过invariant只作为可追溯消融。

**阶段性结论**：上述区间没有观察到B16 LCS回退；Round1相对f2 whole提高4.3%、live提高4.2%。当前尚无证据支持“某个上述commit曾在同卡同环境同停止口径下同时使AR与LCS快于Standalone”。原Dec1记录为A10 TP2/invariant/不同prompt和512输出；Oct29记录为X5 RTX5090、非Thinking模型及可变prompt。它们不能填补该证据缺口。不能把未找到的退化区间编造成已定位的commit。

已测host瓶颈的源码来源可以精确追溯，但须与端到端回退commit区分：`9aefc6d82b3bc792e201ee328d514e7e7edcc96f`把LCS的`split_recurrent_batch`从`[batch]`改成`split_batch(batch)`，并在`forward_recurrent`再次逐请求拆分；该工具对每行先用完整batch重建`SamplingBatchInfo`，再`filter_batch([i])`。`7368fcd62`将各phase合为共享core图时保留了这条拆分路径。Round5候选`767620a9b`在同phase保留batch身份，并让forward使用同一条件拆分，A10配对已量化其所在host路径的收益。这里没有运行`9aefc6d82^`与`9aefc6d82`的完整相邻提交配对，且该提交同时改变CDB能力，所以不能将9aef直接命名为已经二分证实的净吞吐回退点。`8d358db52`的prefill配额与9aef的跨dispatch状态提供初始错相机制；真实晚到CDB仍须保留。

原始服务与Standalone停止边界仍不相同，故这里的历史排序只在服务内部成立；相对Standalone的差距需以稳态事件和掉批长尾继续拆解。

### 已量化的客户端计时窗口差异（Ouro B16 LCS）

| 提交 | whole/live 吞吐比，两次 | 第一请求结束后的长尾秒数 | 长尾token数 | 各请求verify周期范围 |
|---|---:|---:|---:|---:|
| f2e9bb468 | 0.9306 / 0.9318 | 0.7364 / 0.7478 | 359 / 366 | 35–48 |
| 66c280111 | 0.9315 / 0.9308 | 0.7336 / 0.7348 | 359 / 359 | 35–48 |
| 34878c3e9 | 0.9354 / 0.9296 | 0.6077 / 0.6159 | 297 / 297 | 36–49 |

该比值直接来自保存的SSE时间戳，不是GPU吞吐比。Round1的whole窗口从最后一个请求收到首token开始，此时整批已收到82个token；其whole窗口只计1966个token。最终gamma仍使用2032个非prefill token及648个request-cycle。因此用 `16*gamma/live_tok_s` 反推69.5ms不构成严格闭合的周期计时。需另用同一满批区间内的position增量与CUDA event。

### 新环境兼容性

旧 Ouro 脚本硬编码加载 Python3.11 扩展，在 Python3.12.15 下报 ABI mismatch。已从原始未改动 `.cpp/.cu` 在任务目录 `profile_r2/extension-t214/` 编译新扩展：首次因 ninja 未在 PATH exit1；加入现有 venv/bin 后编译 exit0。未修改原参考 `.so`；Round3显式加载适配已通过Ouro全部九格。

旧环境cuBLAS包12.8.4.1，新环境13.1.1.3；Torch、Triton、CUDA及依赖也同时变化。上面的+32.8%是整体环境实测差异，不是单独cuBLAS因果消融。


## Round3 SGLang CUPTI：对齐满批诊断，非正式性能

服务profile在prefill前开启，改变了请求入队节奏。Ouro B16 LCS的33个满批周期均为phase0/coalesce=True；下表不能冒充无profile的mixed-phase测量。通过CPU `user_annotation` scope与CUDA launch correlation选取GPU活动，GPU同名annotation不能重复匹配。Raven每格完整明细在 `profile_r3/service-profile-raven-*/<method>/B*/waterfall-full-event.json`。

| 模型/方法 | B | CUDA stream event ms | GPU kernel累计 ms | GPU活动并集 ms | event内剩余间隙 ms |
|---|---:|---:|---:|---:|---:|
| Raven AR | 1 | 34.9638 | 29.9719 | 29.8776 | 5.0863 |
| Raven AR | 16 | 41.8157 | 37.8973 | 37.7517 | 4.0640 |
| Raven LCS | 1 | 47.0575 | 43.3291 | 43.2066 | 3.8509 |
| Raven LCS | 16 | 92.7429 | 88.9675 | 88.7771 | 3.9658 |
| Raven LCSH DSpark | 1 | 47.5258 | 43.9492 | 43.8272 | 3.6986 |
| Raven LCSH DSpark | 16 | 97.8504 | 94.3110 | 94.1173 | 3.7331 |

严格闭合为 `kernel累计 - GPU区间重叠 + event内剩余间隙 = CUDA stream event`；CPU span及嵌套span另列不相加。表中AR/LCS单位分别为一步/完整循环，不能比较ms而忽略gamma。汇总保留四舍五入误差，完整JSON为准。Raven B16 LCS的GEMM46.684ms、splitK reduction1.457ms、private MQ split28.153ms及merge2.243ms、Norm1.801ms、RoPE0.686ms；其余7.944ms需继续细分。Standalone同格kernel累计116.948ms、GEMM46.140ms，不能把约28ms差值归给GEMM。Standalone仍有大量未融合Torch pointwise，通用mul/cast等未取得唯一来源的保持Other。

Ouro B16对齐profile：LCS kernel累计61.976ms，CUDA event64.727ms；其中GEMM18.780、splitK reduce0.686、prefix34.035、merge1.433、Norm3.016、RoPE0.550、独立KV store0.519、activation0.576、copy0.007、Other2.375ms。相比Standalone同格59.984ms kernel累计，差距约1.99ms；该GPU差距不足以解释客户端whole损失，host与窗口损失另见前文实测。

Ouro LCSH B16 DFlash/DSpark kernel累计分别74.543/74.869ms，draft-tail子scope累计约4.026/4.310ms，其余主要属于target。两种draft的差异远小于整个周期。GraphTiming仅筛选日志 `Profiling starts.` 到 `Stop profiling` 且active_rows=B16：DFlash tail replay4.307ms/19次，DSpark4.494ms/18次；target完整周期分别有20/19次，首次cycle可能无tail，因此每call与每cycle不可混用。DFlash known-context五层合计0.240ms/tail-call，DSpark0.158ms/tail-call；该跨度与tail replay嵌套，不能重复相加。DFlash project_shallow三phase合计0.203ms/cycle、project_committed0.077、append_context0.175；DSpark分别0.180、0.094、0.176。Feature taps的外部event受capture/event节点扰动，这些子项仅作诊断；完整cycle另由后续Event-only表校准，不能声称每个子项已经消除测量扰动。


### 两环境Ouro trace：AR收益主要来自attention而非GEMM

同一原始Standalone函数、GPU0和fixture，旧/新环境诊断kernel分项（ms/step或cycle）：

| B16分项 | Torch2.8 AR | Torch2.14 AR | Torch2.8 LCS | Torch2.14 LCS |
|---|---:|---:|---:|---:|
| GEMM含lm_head | 15.4967 | 15.6892 | 18.7950 | 18.8201 |
| GEMM splitK reduce | 0.9653 | 0.9688 | 0.6939 | 0.6940 |
| attention prefix | 51.5066 | 33.8293 | 33.5485 | 33.8751 |
| attention merge | 0.4288 | 0.4587 | 6.2052 | 2.8333 |
| GPU kernel累计 | 71.1997 | 53.7417 | 63.0590 | 59.9842 |

原AR使用 `_bf16_q1_lptr_stage1`，source未改而环境中的Triton/CUDA工具链变化；GEMM基本一致。环境升级对AR的约17.46ms kernel收益主要由prefix减少17.68ms解释，LCS则主要由merge减少3.37ms解释。该证据反驳将整体版本收益直接归于cuBLAS的假设；尚不能在没有编译器隔离消融时断言某个Triton版本单独造成全部变化。Round4将使用同份AST提取原Q1 kernel的同张量微基准及cubin资源核查。旧trace和闭合JSON位于 `profile_r3/standalone-t28-ouro-profile`。


## Round3 全格点闭合 waterfall 索引

完整分项及原始远端绝对路径见 [WATERFALL_R3.csv](WATERFALL_R3.csv)，47格CPU分析无错误，未四舍五入前闭合误差小于1e-7ms。所有行均为A10 GPU0诊断pass；Standalone闭合到decode同步范围wall，服务闭合到CUDA stream event，二者的host范围不同，不直接相减。服务这里都是prefill前开启profile产生的对齐诊断；正常错相/无CUPTI结果另测。AR单位为step，LCS/Hybrid单位为cycle。

表内GEMM含lm_head；split-K reduction、RoPE、KV store、activation、copy/memset和未归属项在CSV单列，包含在GPU累计中。闭合式为“GPU累计−活动重叠+范围剩余间隙=测量范围”。间隙包含设备/driver/host等待和诊断扰动，不能直接命名为生产host税。

另将20个服务格点的Other按真实kernel操作名进一步拆分，见 `OTHER_KERNELS_R3.csv`；每行子项之和已与最终waterfall的Other列核对（不是额外相加）。Ouro B16 LCS的Other 2.3748ms中，BF16逐元素add0.9098、index select/copy/scatter0.6200、tail commit0.1060、copy/cast0.1705、argmax0.0793，剩余0.4892ms。索引操作可能同时服务隐藏状态和元数据，未把操作名直接冒称单一模块归属。AR的`_fwd_kernel_stage2`已归入attention merge，不重复计入Other。

Ouro B16在相同新环境下，SGLang与Standalone的GEMM总量分别18.7797/18.8201ms、lm_head0.5754/0.5651ms，几乎相同；不能将两实现剩余GPU差距归给大幅GEMM退化。SGLang Norm3.0161ms对Standalone2.0058ms，额外逐元素与索引工作、KV管理和不同attention merge共同构成其余差异。AR→LCS增加的GEMM行数在两个实现中都可见，与“仅SGLang多做十几ms GEMM”是不同命题。

追加30个AR/LCS格点的lm_head精确调用顺序归属，CPU分析errors=[]，所有graph的GEMM数量及累计时间均与原waterfall核对一致。每个head前的线性层数由源码确定：Ouro AR769、LCS每tick193；Raven AR833、LCS每tick133；Huginn AR561、LCS每tick85。每步AR一次head、Ouro LCS每cycle四次、R32每cycle八次。CSV新增lm_head与扣除head的GEMM列，两者属于原GEMM的细分，不额外相加；Hybrid含额外feature/draft/Markov线性层，未用这些规则强行归类。证据 `profile_r4/lm-head-attribution.json` 保存每个head的kernel/grid样例。

| Torch2.14路径 | 模型 | B | AR lm_head ms/step | LCS lm_head ms/cycle |
|---|---|---:|---:|---:|
| Standalone | Ouro | 1 | 0.1137 | 0.5018 |
| Standalone | Ouro | 16 | 0.1300 | 0.5651 |
| Standalone | Raven | 1 | 0.2910 | 2.3503 |
| Standalone | Raven | 16 | 0.3044 | 2.9563 |
| Standalone | Huginn | 1 | 0.4221 | 3.3713 |
| Standalone | Huginn | 4 | 0.4073 | 3.3165 |
| SGLang | Ouro | 1 | 0.1135 | 0.5097 |
| SGLang | Ouro | 16 | 0.1311 | 0.5754 |
| SGLang | Raven | 1 | 0.2889 | 2.3491 |
| SGLang | Raven | 16 | 0.3048 | 3.1203 |
| SGLang | Huginn | 1 | 0.4289 | 3.4538 |
| SGLang | Huginn | 4 | 0.4299 | 3.4568 |

R32 Standalone的Norm由逐replay的8个连续kernel（cast→pow→mean→epsilon→rsqrt→mul→BF16 cast→weight mul）确认后从Other重分类；AR/LCS所有pow均匹配，Hybrid额外未匹配pow仍保留Other。精确同名的AR `_fwd_kernel_stage2` 归入attention merge，`_r32_store_slot_kernel` 归入KV store。原JSON未覆盖，分类证据留在远端 `profile_r4/r32-norm-attribution.json`。

| 路径/环境 | 模型 | B | 方法 | GEMM | prefix | merge | Norm | GPU累计 | 重叠 | 剩余间隙 | 闭合ms |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| standalone/t214 | huginn | 1 | ar | 66.910 | 5.015 | 0.296 | 9.396 | 89.655 | 0.169 | 5.667 | 95.153 |
| standalone/t214 | huginn | 1 | hybrid | 84.013 | 6.948 | 1.411 | 16.284 | 122.184 | 0.198 | 5.927 | 127.913 |
| standalone/t214 | huginn | 1 | lcs | 83.124 | 6.879 | 1.383 | 16.239 | 119.829 | 0.201 | 5.391 | 125.019 |
| standalone/t214 | huginn | 4 | ar | 66.314 | 16.852 | 0.300 | 11.830 | 105.476 | 0.168 | 3.441 | 108.749 |
| standalone/t214 | huginn | 4 | hybrid | 97.877 | 23.491 | 3.131 | 21.156 | 160.855 | 0.201 | 6.322 | 166.977 |
| standalone/t214 | huginn | 4 | lcs | 95.915 | 23.287 | 3.037 | 20.916 | 156.751 | 0.207 | 4.935 | 161.479 |
| standalone/t214 | ouro | 1 | ar | 16.312 | 4.035 | 0.408 | 1.679 | 23.308 | 0.059 | 0.138 | 23.388 |
| standalone/t214 | ouro | 1 | hybrid | 16.564 | 4.319 | 1.248 | 1.801 | 26.460 | 0.071 | 5.176 | 31.566 |
| standalone/t214 | ouro | 1 | lcs | 15.514 | 4.205 | 1.138 | 1.714 | 24.576 | 0.065 | 4.194 | 28.705 |
| standalone/t214 | ouro | 16 | ar | 15.689 | 33.829 | 0.459 | 1.767 | 53.742 | 0.117 | 0.142 | 53.766 |
| standalone/t214 | ouro | 16 | hybrid | 25.841 | 34.384 | 4.241 | 2.386 | 70.674 | 0.186 | 6.135 | 76.624 |
| standalone/t214 | ouro | 16 | lcs | 18.820 | 33.875 | 2.833 | 2.006 | 59.984 | 0.157 | 6.429 | 66.256 |
| standalone/t214 | ouro | 8 | ar | 15.441 | 17.633 | 0.441 | 1.749 | 37.187 | 0.119 | 0.117 | 37.185 |
| standalone/t214 | ouro | 8 | hybrid | 19.882 | 18.332 | 2.778 | 2.078 | 46.017 | 0.163 | 4.748 | 50.603 |
| standalone/t214 | ouro | 8 | lcs | 16.809 | 18.080 | 1.874 | 1.864 | 40.660 | 0.131 | 4.096 | 44.625 |
| standalone/t214 | raven | 1 | ar | 20.282 | 4.828 | 0.379 | 7.055 | 41.295 | 0.096 | 1.816 | 43.016 |
| standalone/t214 | raven | 1 | hybrid | 29.005 | 6.715 | 1.445 | 11.018 | 65.075 | 0.123 | 5.402 | 70.354 |
| standalone/t214 | raven | 1 | lcs | 28.726 | 6.605 | 1.434 | 11.027 | 63.996 | 0.121 | 4.399 | 68.274 |
| standalone/t214 | raven | 16 | ar | 21.137 | 21.882 | 0.480 | 9.727 | 64.826 | 0.150 | 0.492 | 65.168 |
| standalone/t214 | raven | 16 | hybrid | 53.204 | 31.438 | 6.674 | 14.060 | 127.430 | 0.192 | 15.377 | 142.614 |
| standalone/t214 | raven | 16 | lcs | 46.140 | 30.035 | 6.517 | 14.032 | 116.948 | 0.188 | 12.801 | 129.561 |
| standalone/t28 | ouro | 1 | ar | 16.326 | 6.849 | 0.401 | 1.694 | 26.135 | 0.060 | 0.160 | 26.236 |
| standalone/t28 | ouro | 1 | hybrid | 16.565 | 4.409 | 1.776 | 1.838 | 27.139 | 0.071 | 4.274 | 31.342 |
| standalone/t28 | ouro | 1 | lcs | 15.493 | 4.300 | 1.385 | 1.743 | 24.946 | 0.068 | 3.626 | 28.503 |
| standalone/t28 | ouro | 16 | ar | 15.497 | 51.507 | 0.429 | 1.776 | 71.200 | 0.119 | 0.149 | 71.230 |
| standalone/t28 | ouro | 16 | hybrid | 25.628 | 34.551 | 10.059 | 2.392 | 76.463 | 0.189 | 4.364 | 80.637 |
| standalone/t28 | ouro | 16 | lcs | 18.795 | 33.548 | 6.205 | 2.018 | 63.059 | 0.163 | 3.106 | 66.002 |
| sglang/t214 | huginn | 1 | ar | 67.273 | 5.345 | 0.626 | 1.800 | 79.424 | 0.162 | 7.664 | 86.927 |
| sglang/t214 | huginn | 4 | ar | 66.116 | 21.012 | 0.554 | 1.990 | 93.306 | 0.163 | 4.623 | 97.766 |
| sglang/t214 | huginn | 1 | lcs | 84.466 | 6.999 | 0.486 | 2.362 | 101.394 | 0.200 | 4.091 | 105.285 |
| sglang/t214 | huginn | 4 | lcs | 96.174 | 20.557 | 0.957 | 2.487 | 127.544 | 0.197 | 3.885 | 131.233 |
| sglang/t214 | huginn | 1 | lcsh-dspark | 85.224 | 6.986 | 0.487 | 2.419 | 102.683 | 0.189 | 3.817 | 106.311 |
| sglang/t214 | huginn | 4 | lcsh-dspark | 97.290 | 20.729 | 0.986 | 2.557 | 129.610 | 0.200 | 3.437 | 132.846 |
| sglang/t214 | ouro | 1 | ar | 16.403 | 4.796 | 0.744 | 2.828 | 26.768 | 0.060 | 4.035 | 30.743 |
| sglang/t214 | ouro | 16 | ar | 15.755 | 33.833 | 1.270 | 2.711 | 56.740 | 0.130 | 4.125 | 60.735 |
| sglang/t214 | ouro | 1 | lcs | 15.752 | 3.437 | 0.779 | 2.713 | 26.676 | 0.076 | 2.250 | 28.849 |
| sglang/t214 | ouro | 16 | lcs | 18.780 | 34.035 | 1.433 | 3.016 | 61.976 | 0.172 | 2.923 | 64.727 |
| sglang/t214 | ouro | 1 | lcsh-dflash | 16.716 | 3.599 | 1.002 | 2.776 | 28.874 | 0.070 | 2.467 | 31.271 |
| sglang/t214 | ouro | 16 | lcsh-dflash | 27.310 | 34.224 | 3.295 | 3.321 | 74.543 | 0.185 | 4.159 | 78.516 |
| sglang/t214 | ouro | 1 | lcsh-dspark | 16.815 | 3.580 | 1.000 | 2.765 | 29.021 | 0.067 | 2.548 | 31.502 |
| sglang/t214 | ouro | 16 | lcsh-dspark | 27.464 | 34.162 | 3.296 | 3.324 | 74.869 | 0.186 | 3.071 | 77.753 |
| sglang/t214 | raven | 1 | ar | 20.009 | 3.515 | 0.799 | 1.203 | 29.972 | 0.094 | 5.086 | 34.964 |
| sglang/t214 | raven | 16 | ar | 21.225 | 10.150 | 0.874 | 1.372 | 37.897 | 0.146 | 4.064 | 41.816 |
| sglang/t214 | raven | 1 | lcs | 28.508 | 4.243 | 0.607 | 1.701 | 43.329 | 0.122 | 3.851 | 47.057 |
| sglang/t214 | raven | 16 | lcs | 46.684 | 28.153 | 2.243 | 1.801 | 88.968 | 0.190 | 3.966 | 92.743 |
| sglang/t214 | raven | 1 | lcsh-dspark | 28.769 | 4.259 | 0.615 | 1.694 | 43.949 | 0.122 | 3.699 | 47.526 |
| sglang/t214 | raven | 16 | lcsh-dspark | 50.546 | 28.508 | 2.302 | 1.846 | 94.311 | 0.194 | 3.733 | 97.850 |


### R32相对Standalone的GPU差距来源

同A10 GPU0、当前环境的完整kernel归属显示，Raven B16 LCS累计GPU kernel从Standalone116.948ms到冻结SGLang88.968ms；GEMM近似相同（46.140/46.684ms），主要差异包括Norm14.032/1.801、attention prefix30.035/28.153、merge6.517/2.243和Other16.986/6.259ms。Raven AR的prefix也从21.882降至10.150ms。Huginn B4 LCS累计156.751/127.544ms，GEMM95.915/96.174ms，Norm20.916/2.487、prefix23.287/20.557、merge3.037/0.957ms。这里是CUPTI kernel累计，不能直接替代无profiler E2E时间。

Standalone R32的Norm由连续8个kernel构成，按实际执行序列归属并记录未匹配项；SGLang融合Norm使这部分明显缩短。这支持R32的GPU收益主要来自Norm/attention/周边操作，不是更浅target或GEMM数量下降。不同latent初始化仍限制输出层面的跨实现等价声明。

## Round4 A12 同卡补充：attention 与 Markov 微基准

驱动入口1e7dff5d3，运行时代码34878c3e9。A12 GPU0，CUDA Graph重复调用，CUDA Event三组样本取中位数；数据、完整配置和样本见 [ATTENTION_R4_A12.csv](ATTENTION_R4_A12.csv) 与 [COMPONENTS_R4_A12.csv](COMPONENTS_R4_A12.csv)。算子、两环境AR扫描、两环境GEMM与当前环境Markov七个进程全部exit0。此处是隔离算子证据，不是A10端到端收益。B1相同输入反复使用可能驻留L2，B16 KV超过A100 L2，均不得推成权重轮转后的模型单层绝对时间。

- **同源码AR编译环境差异复现**：Ouro B16/L2048/BN32/split1 的原Q1 stage1在Torch2.8/Triton3.4为0.33784ms，Torch2.14/Triton3.8为0.21142ms；该隔离特化均为64 registers/thread、shared2048→1024bytes，0 spills（A10完整模型trace中另一个stride特化为64→80，不能混用资源数）。同张量/同卡/同源码排除了模型、GEMM和服务调度变化，但仍是整体编译环境消融，不是独立更换单一Triton版本。
- **Ouro分页MQ不是当前形状的大幅退化点**：B16连续页当前BN64/split1 stage+merge为0.17687ms，原contiguous MQ同split为0.18196ms，AR prefix-only用默认8split为0.17198ms。扫描最快分页组合0.17457ms，仅比当前组合低约1.3%；随机页当前0.18051ms、最快0.17742ms。二层寻址并未在该微基准表现为十几ms/cycle级别损失。AR只计算一个query且无MQ causal tail，不能把其差值全叫寻址开销。
- **R32有不同形状的调参空间**：Raven B16当前8split/BN64/stage3为0.11297ms，扫描最低为1split/BN64/stage2的0.10171ms；随机页为0.11432→0.09811ms（最低stage3）。Huginn B4当前8split为0.13258ms，4split为0.13022ms，收益小。所有MQ组合都保存对FP32数学参考的误差；最大绝对误差是数值诊断，不构成模型greedy/1-ULP门禁。
- **Norm来源核实**：A10原Standalone Raven B16 LCS的8-kernel Norm序列合计14.0316ms/cycle；Huginn B4为20.9156ms/cycle。SGLang已有融合路径，这部分不能归因给GEMM或错误地留作未知attention时间。

Markov以下为真实checkpoint权重、synthetic hidden/logits，7个依赖草稿位置；单位ms。所有测试格的embedding复用与融合选择都与当前参考token完全相同，bias完全相同，全词表tie选最小索引。7-step整体与单算子处于不同图/缓存状态，不相加当作严格waterfall。Huginn B1仅复用embedding的样本波动较大，不能宣称该单项稳定加速。

| 模型 | B | 单次embedding | add+argmax | fused select | 当前7步 | 复用embedding 7步 | 复用+融合7步 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ouro | 1 | 0.0031 | 0.0229 | 0.0047 | 0.4458 | 0.4266 | 0.2968 |
| ouro | 16 | 0.0099 | 0.0225 | 0.0060 | 0.5535 | 0.4815 | 0.3527 |
| raven | 1 | 0.0030 | 0.0493 | 0.0054 | 0.6783 | 0.6610 | 0.3405 |
| raven | 16 | 0.0098 | 0.0480 | 0.0086 | 0.7988 | 0.7281 | 0.4298 |
| huginn | 1 | 0.0023 | 0.0228 | 0.0038 | 0.3788 | 0.4169 | 0.2460 |
| huginn | 4 | 0.0038 | 0.0247 | 0.0047 | 0.4383 | 0.4132 | 0.2562 |

Ouro B16微基准整个7步减少约0.201ms，Raven B16约0.369ms；即使原样实现到生产，也不能解释或承诺十几ms的整周期提升。后续只有正式模型门禁和服务配对才能裁定实际收益。GEMM权重环至少64MiB，记录4B/5B/8B/9B各层及lm_head；它与实际模型图可能使用不同cuBLAS分块，完整CUPTI仍是周期归因主证据。

### 错相图的额外行与配对事件

`MixedCycleGraph.advance_model` 对齐phase0可使用verify-only行；Hybrid greedy phase2还能只投影draft行。纯LCS phase2走refine，不能删除其完整head。R32的固定phase图还会缩减prelude/coda行；跨phase图必须保留所有行，当前实现没有按各请求phase压缩这些区域。

| 路径 | 对齐一个完整周期的core行总数 | mixed图等价周期core行 | 对齐lm_head行总数 | mixed lm_head行 |
|---|---:|---:|---:|---:|
| Ouro LCS，4 tick | 19B | 20B | 19B | 20B |
| Ouro Hybrid，4 tick | 35B | 36B | 27B | 36B |
| R32 LCS/Hybrid，8 stage×4 core loops | 288B | 288B | 32B | 72B |

以上为图内行数，不是额外提交token数；graph bucket padding仍可能增加实际行数。R32对齐prelude为16B、mixed为72B；对齐post/coda为32B、mixed为72B。这提供错相损失的具体机制，不能将行数比直接转换成速度比；A10 GPU6真实晚到配对事件见文首。Ouro所有core行总数还需乘48个core layer；R32每次core loop按模型的6/4层展开。

## Round4 服务事件：主瓶颈证据与初始假设修正（A12）

完整26格（包括消融）见 [EVENTS_R4_A12.csv](EVENTS_R4_A12.csv)，分析errors=[]。默认配置的三模型事件校准如下，单位ms/step或完整cycle；没有CUPTI，也没有额外GraphTiming捕获节点。每格排除首个诊断dispatch。

| 模型 | B | AR Event | LCS Event | DSpark Event | AR dispatch | LCS dispatch | DSpark dispatch |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ouro | 1 | 26.7276 | 26.4288 | 28.7992 | 27.1243 | 26.9408 | 29.3813 |
| Ouro | 16 | 56.7389 | 61.8193 | 74.7534 | 57.2697 | 70.5369 | 83.3867 |
| Raven | 1 | 29.3573 | 42.5662 | 43.1901 | 29.7511 | 43.0745 | 43.7138 |
| Raven | 16 | 37.6378 | 88.4422 | 93.3277 | 38.1626 | 97.1869 | 101.7357 |
| Huginn | 1 | 78.7046 | 100.6584 | 102.1338 | 79.1178 | 101.1651 | 102.7101 |
| Huginn | 4 | 92.8928 | 126.9189 | 128.9173 | 93.3393 | 129.4784 | 131.3941 |

Ouro DFlash Event B1/16为28.6192/74.4092ms，dispatch为29.1198/82.8667ms。DFlash与DSpark均加载同一个B3b checkpoint，DFlash忽略Markov部分；不是另一个base DFlash权重的比较。R32 checkpoint-only调用从bundle读取配置，不传没有HF config的checkpoint目录为draft-model。

首次服务启动因PATH缺ninja失败，补已有venv/bin后在 `profile_r4_a12_retry1/` 重试。另发现测量入口在同一服务中跨B复用RID，可能触发服务延迟2秒的旧abort任务：LCS/DFlash/DSpark B1成功，随后B16 warmup-0被提前结束，整进程exit1。失败保留，缺失大batch改用独立进程重试；不能把该失败当作模型完成128-token测试。

以下已完成格点使用同一A12 GPU0；事件表排除每regime首个dispatch，原始记录全部保留。`aligned-events`使用batch envelope、prefill预算32768、mem_fraction=.80；AR默认8192/.90，因此不能将两者之差冒充优化收益。后续A10 GPU6已使用相同8192/.90及普通独立请求进行冻结/候选配对，结果见文首。

| 方法/测量 | B | 满批phase | CUDA stream ms | dispatch间隔ms | 元数据拆分CPU ms/call | 逐请求结果处理exclusive ms/dispatch |
|---|---:|---|---:|---:|---:|---:|
| AR event-only | 16 | 普通AR | 56.7389 | 57.2697 | N/A | 含同步等待，不能算纯host |
| LCS aligned event-only | 16 | 全0，34次原始dispatch | 61.7759 | 70.7402 | 4.9582 | 1.9171 |
| LCS deferred CUPTI | 16 | 全0，32次原始dispatch | 64.1232 | 79.4657 | 9.6468 | 2.4338 |
| LCSH-DSpark aligned event-only | 16 | 全0，21次原始dispatch | 74.7642 | 83.6777 | 4.8718 | 1.8905 |

LCS event-only相邻调用之间约8.96ms未包含在cdb_step stream区间中；其中每周期 `split_recurrent_batch` 重新构造B个全批SamplingBatchInfo再逐行filter，CPU约4.96ms/call。CUPTI将该跨度放大至9.65ms，故必须用event-only与normal确认生产尺度。原 `_publish_cycle` 已支持同phase多请求batch，但调用前无条件拆成单请求，导致每周期16个结果处理子调用。该证据促成Round5保留同phase原生batch；不同phase仍共享原混合执行图，其实现、CDB门禁和同卡收益见文首。

**锯齿不是永久错相的充分证据**：deferred CUPTI从全部首token收到后才开启，满批记录仍全部phase0/coalesce=True，日志同时仍有864.82→565.97等锯齿。`batch_result_processor` 对每个单请求结果递增forward_ct_decode，`metrics_reporter`每40个结果结算一次；B16一个周期16个结果，窗口会跨越交替的2/3个周期，并在周期中途重置token计数。这个日志窗口可产生锯齿，而不是GPU周期交替变慢。原用户提出的“前9/16 decode导致永久错相”尚不能由这些记录确认。prefill中途提前decode及其位置进度不齐可在日志看到，但必须与永久phase错位分开。

aligned SSE1的两次无profile LCS为whole670.804/671.448、live723.284/724.327 tok/s，gamma3.09756。event-only同配置whole660.510/live712.136，显示测量仍有约1.5%扰动。两者都没有消除掉批长尾；不能把已经对齐的约671 tok/s与旧约669 tok/s差别称作巨大phase修复收益。

相同满批窗口的严格配对 accounting：用相邻phase0 dispatch中同一16个RID的position增量作为上一周期实际committed数，再分别除以该周期Event时间或相邻dispatch间隔。排除首个诊断dispatch，不使用整请求gamma推算局部周期。

| A12 测量 | 连续完整周期数 | 窗口committed | 窗口gamma | Event ms | dispatch间隔ms | committed/Event tok/s | committed/dispatch tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| LCS aligned event-only | 32 | 1664 | 3.2500 | 61.7569 | 70.7402 | 842.011 | 735.084 |
| DSpark aligned event-only | 19 | 1300 | 4.2763 | 74.7316 | 83.6777 | 915.557 | 817.674 |
| LCS deferred CUPTI | 30 | 1581 | 3.2938 | 64.1115 | 79.4657 | 822.006 | 663.179 |
| DSpark deferred CUPTI | 16 | 1069 | 4.1758 | 77.4937 | 92.8945 | 862.167 | 719.230 |

原始派生数据：A12 `profile_r4_a12_retry1/matched-window-accounting.json`。Event是stream区间，仍含GPU空隙；不是kernel busy time。上述局部gamma与整请求gamma不同，不能互换。

SSE独立normal pass中，LCS interval1/8两次whole均值671.126/678.437，live723.805/719.918；DSpark whole730.649/742.870，live798.107/805.235。输出与gamma保持相同。DSpark rep0的whole token分子由2002变为2032，而decode时间仅2.73835→2.73566s；LCS分子2024→2032。SSE合并改变最后首事件的观察窗口，因此不能把whole tok/s差直接叫作HTTP/SSE性能收益。DSpark全批结束尾部约0.938s，远大于该计时差。

强制关闭coalesce的同配置LCS消融也exit0：满批phase0/1/2/3各34次，平均tick Event15.4345ms，四tick折算61.7380ms。按连续phase0到下一phase0的32个完整周期重新配对，gamma3.25、周期间隔70.4802ms、737.796tok/s；合并模式对应70.7402ms、735.084tok/s。两者小差异不足以支持“继续合并四tick是主要优化”的结论。该强制开关只存在诊断hook中，不改变生产CDB。

decoupled_layers=4的默认请求方式B16 Event62.9013ms、dispatch71.4355ms、整请求gamma3.22029，exit0。相同默认配置decoupled_layers=2单batch重试exit0，Event61.8193ms、dispatch70.5369ms、split4.8713ms，满批32次phase0。增加decoupled层数没有降低周期时间；gamma及请求窗口变化须另外列出，不据此改默认值。

### 对“LCS周期为何比自身AR慢”的同卡回答

Round6在原A10 GPU0（UUID `GPU-28724466-676c-013c-747a-ae88ed3f11ec`）追加同fixture Event-only复核，两个环境各6格均exit0，CPU分析errors=[]。Ouro B16的AR/LCS/Hybrid replay stream分别为：Torch2.8 **70.7800 / 62.3116 / 75.5459ms**，Torch2.14 **53.3061 / 59.1957 / 69.3173ms**。仅环境变化已使LCS减AR从 **−8.4684ms变为+5.8896ms**；AR降低17.4740ms，LCS仅降低3.1160ms。该结论现有直接A10同卡证据，无需由A12推算。原始数据在 `round6_a10_gpu0_frozen_events/standalone-ouro-{t28,t214}/`；每周期单位由原循环计数核实，仍采用原Standalone累计停止口径。以下A12表作为独立重复，不能与A10单项拼接。

原A10 GPU0冻结服务Event随后也完成。三模型全部18服务格点、24个Standalone格点共42行见 `EVENTS_R6_A10_FROZEN.csv`，分析errors=[]。同卡Ouro B16直接对照：

| A10 GPU0 实现/环境 | AR ms/step | LCS ms/cycle | LCS减AR ms |
|---|---:|---:|---:|
| Standalone Torch2.8/cu128 replay stream | 70.7800 | 62.3116 | −8.4684 |
| Standalone Torch2.14/cu130 replay stream | 53.3061 | 59.1957 | +5.8896 |
| SGLang Round1 Torch2.14/cu130 stream | 56.7424 | 61.8769 | +5.1345 |
| SGLang Round1相邻dispatch | 57.3059 | 71.5916 | +14.2857 |

Event测量的host间隔也随主机负载/调度变化；以上不是原69.5ms反推窗口的逐毫秒复刻。GPU6候选前后采用自己的同卡冻结参照（见文首），不与本表混算优化收益。

以下全部为A12固定GPU0 B16独立重复，分别注明环境及计时范围，不使用A10/A12拼接的加速比：

| 实现/环境 | AR ms/step | LCS ms/cycle | LCS减AR ms | 范围 |
|---|---:|---:|---:|---|
| Standalone Torch2.8/cu128 | 70.6962 | 62.2613 | -8.4349 | 每周期decode graph replay stream之和 |
| Standalone Torch2.14/cu130 | 53.3490 | 59.0377 | +5.6887 | 同上 |
| SGLang Round1 Torch2.14/cu130 | 56.7389 | 61.8193 | +5.0804 | AR scheduler.forward / LCS cdb_step stream |
| SGLang同一Event pass相邻dispatch | 57.2697 | 70.5369 | +13.2672 | 包含两次forward之间的调度/结果处理 |

1. **环境已经改变Standalone内部的正负关系。** 新环境AR降低约17.35ms，LCS仅降低约3.22ms；所以旧环境“LCS周期比AR短”不能直接迁移到新环境。A10独立CUPTI及两环境同源AR kernel扫描进一步将主要变化定位到AR attention，GEMM总时间基本不变；尚不能把联合Torch/Triton/CUDA升级拆成单一版本的因果贡献。
2. **相同新环境下，多行推测GPU周期本来就比AR长。** A10 CUPTI已闭合到额外GEMM/head行和tail merge；A12独立Event确认Standalone约+5.69ms、SGLang约+5.08ms。微基准没有发现Ouro paged MQ比原contiguous MQ有数量级退化。
3. **冻结SGLang额外存在约8.19ms的周期间开销差。** A12 LCS相邻dispatch减stream约8.72ms，AR约0.53ms。LCS中metadata拆分约4.87ms和逐请求结果处理约1.91ms是实测大项，余项不强行归类。这曾构成Round5 host优化的依据；文首A10 GPU6配对结果已验证候选将LCS周期间剩余开销降至0.672ms。
4. **原69.5ms是混合计时窗口反推值，不是直接测得的GPU周期。** 全请求gamma、live-B窗口、长尾掉批和SSE事件边界需分开；日志锯齿本身也不能证明永久错相。这里没有把A12诊断冒充原A10计时的精确复现。

## 交付与资源释放

运行时优化提交767620a9b，最终门禁/主矩阵driver8385144d2，独立官方Cyclic补测driver53160ab1f；后续文档提交不改变上述测量SHA。正式loopspec保持82a851f6fe12c6e17354054fd7b160594f203b66，官方参考tracked diff为空。所有源码均本地提交后经origin loopspec-test push及A10 ff-only pull同步；远端没有直接编辑运行时。

原A10 GPU0在05:50UTC完成后已归0MiB，证据`round6_a10_gpu0_candidate_profiles/gpu-after.txt`；06:43UTC外部用户ruitaol重新占用GPU0–3，不终止其任务。最终GPU6在06:47UTC再次核对0MiB，无本任务服务/benchmark进程及32301/32601端口。A12补充GPU0在06:47UTC再次核对0MiB。X5/A10/A11/A12/A13持久连接保持，不将后来外部占用称为本任务泄漏或谎报此刻所有卡空闲。

保留的局限：未测得指定历史点之间的净性能退化，不能伪造相邻commit二分；部分2K strict差异未逐点做1-ULP判定；Hybrid head未脱离总GEMM可靠单拆；子scope event存在扰动；未取得硬件实测achieved occupancy（提供编译资源和CUDA理论驻留上限）；旧timeline单测的长度外scratch断言在冻结参照与候选同样失败。attention/Markov微基准候选未进入生产，不宣称其synthetic收益为模型收益。当前主瓶颈优化和所列门禁/测量在7/10轮结束，没有消耗不必要的第8–10轮。
