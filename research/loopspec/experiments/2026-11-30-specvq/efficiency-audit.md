# SpecVQ / SpecVQ+ 深度性能审计

2026-11-30。生产候选60b1a27ba，运行checkout6b443af46，二者python目录一致。原矩阵与自动监控保持停止。本次仅调用已有算子做诊断，没有修改生产实现，没有恢复服务矩阵。候选预算仍13/13。

## 结论

当前接入不是未使用CUDA优化的reference实现，但**尚未完成针对LoopSpec实际lane形状的高效实现**。功能/数值接入通过不能替代性能验收。本次找到比此前“attention慢”更直接的原因：

- 残差depth adapter将fallback的寄存器从64推到84/thread，512线程CTA的最大驻留数从2降到1。相同输入、相同split、depth全0时，adapter仍比standalone R1慢58.6%。这是真正由接入新增的代价。
- 请求BS8展开为32lane，落出payload的4..16覆盖范围。已有payload正target诊断在B32/N640下比当前adapter R1快47.5%，数值逐位一致。但长历史下收益显著收窄，不能直接删除gate作为完整修复。
- 残差物理grid仍有32个split，动态active不缩小launch。B32/N640只有256个有效CTA，却启动8192个，7936个空CTA仍写scratch。资源退化还放大了这些空CTA的代价。
- 混合depth和分散地址存在额外成本，但受控结果中小于fallback本身的资源/调度损失。CPU准备和merge不是新增GPU时间的主因。

## 真实服务trace：新增GPU时间花在哪

沿用已完成的A13 GPU4/5、TP2、AIME25前8题、64个满并发step trace；同机同卡对。一个step为48个core layer的一次循环推进，不是192层完整AR step。实际core graph为32行。此处尚未改算子。

| 每loop step，ms | LoopSpec | SpecVQ | SpecVQ+ |
| --- | ---: | ---: | ---: |
| 完整墙钟 | 20.5008 | 23.2051 | 28.8356 |
| GPU kernel duration合计 | 8.0752 | 10.4902 | 16.0026 |
| attention合计 | 3.0663 | 4.7065 | 10.1741 |
| attention stage1 | 2.7872 | VQ2.2146＋HP2.1887 | 10.0123 |
| attention merge | 0.2791 | 0.2362 | 0.1619 |
| 两类主要GEMM合计 | 2.6715 | 2.6740 | 2.7558 |
| all-reduce kernel合计 | 0.6740 | 1.2125 | 1.1250 |
| CPU prepare_rows区间 | 6.4508 | 6.8301 | 7.0571 |

SpecVQ+比LoopSpec多7.9274ms GPU kernel时间，其中7.1078ms、即89.7%来自attention。stage1占VQ+ attention的98.4%。只融合merge或少调用这一个kernel最多触及约1.6%，解决不了主要问题。all-reduce调用数仍97，不能将其时间增加等同于通信字节数增加。

GPU kernel合计、graph区间与CPU墙钟是不同计量，不相加。CPU同步等待与GPU工作重叠。现有服务trace中，编码约0.1–0.2ms/step，不支持“CPU编码导致VQ+大部分新增GPU时间”的解释。

## 新配对诊断的控制条件

A10 GPU0，NVIDIA A100-SXM4-80GB，独占选卡。复用原隔离环境与6b443af46源码，调用已有check_cuda_adapter.build及prepare/extension函数。不是新的kernel候选。

- 每rank8 heads、D128，INT4 residual、BF16中心、FP16 scale，HP64+256，context40960，int64 loc。
- 受控随机KV/码本/索引、各行共享逻辑prefix；同一case中所有实现读取同一输入。它用于隔离编译/执行成本，不冒充训练码本上的真实服务收益或准确率。
- standalone R1取plane0视图，adapter取同一底层整表并令depth全0；ptr/loc/q/partition一致。两边只计stage1，不把metadata或merge仅计一边。
- payload以正active_target调用，绕过只支持4..16的负target LUT；与R1保持完全相同partition。生产dispatcher未变。
- 每graph重复32次，9组轮换次序；第二次复核每case先交替预热至少1.5秒。保留全部样本、退出码和命令。17组残差case、4组纯VQ case全部完成；非空残差case检查output/partial/LSE逐位一致，空case检查partial/LSE；纯VQ各路径partial/LSE逐位一致。
- 记录每秒进程与时钟。时钟会随空闲/编译/负载变化，没有修改GPU锁频；主要结论采用同case交替配对，不能将不同case之间的所有差额强行当作单因素净收益。两次B32/N640核心配对稳定。

## 接入新增代价：寄存器跨过驻留门槛

使用实际.so的cuobjdump资源数据，再提取cubin，调用CUDA Driver cuOccupancyMaxActiveBlocksPerMultiprocessor，512线程、13,896 bytes动态shared memory：

| 实现 | registers/thread | 最大驻留CTA/SM | 理论warp occupancy上限 |
| --- | ---: | ---: | ---: |
| 原standalone R1 | 64 | 2 | 50% |
| SpecVQ+ depth-adapted R1 | 84 | 1 | 25% |
| depth-adapted payload | 40 | 3 | 75% |

这是资源允许的最大驻留能力，不是硬件counter实测的achieved occupancy。payload的int64实例还有16-byte stack，不能声称完全没有spill/栈成本。

适配在kernel开头读取DEPTH，动态偏移KC/VC、KR/VR、KS/VS六组指针。即使输入depth全0，编译器仍须保留GPU动态地址计算和对应活跃变量。两个R1的算术、layout、threads、CAP、编译优化选项相同；standalone额外的-Xptxas=-v仅输出编译信息。

第二次充分预热配对，stage1 μs（均不含merge）：

| kernel batch | 历史长度 | 原standalone R1 | depth adapter R1 | 同partition payload诊断 |
| --- | ---: | ---: | ---: | ---: |
| 32 | 0，空行 | 34.112 | 56.160 | 30.464 |
| 32 | 320 | 59.616 | 98.112 | 50.400 |
| 32 | 640 | 94.624 | 150.112 | 78.880 |
| 32 | 2048 | 269.664 | 366.976 | 278.688 |
| 64 | 640 | 196.384 | 297.888 | 180.320 |
| 64 | 2048 | 630.816 | 743.680 | 648.896 |

B32/N640 adapter比standalone慢58.6%；payload比adapter低47.5%延迟（1.90× kernel速比），首测亦为150.176/94.656/78.880μs。B64/N2048 payload仅比adapter低12.7%，且仍略慢于原standalone R1。因此不能用一个短长度case宣称整个服务可获得1.90×。

## 固定32个split的空工作

residual_attention_cuda.py物理launch始终为(B,H,32)。active_target仅在device端计算active/count；无效CTA仍写128个FP32 OUT零和一个-inf LSE。

| B32/H8 | 有效split/head | 物理CTA | 空CTA | 仅空OUT逻辑写入/层 |
| --- | ---: | ---: | ---: | ---: |
| N640 | 1 | 8192 | 7936（96.875%） | 3.875 MiB |
| N2048 | 2 | 8192 | 7680（93.75%） | 3.750 MiB |

48层分别约186/180MiB无效OUT逻辑写入，另有LSE和调度成本。这不是测得HBM字节数，缓存可能吸收写入。全空B32依然耗56.160μs，证实清空/发射不是免费；不能简单从有效case减去全空case，就声称准确分解出每种硬件stall的时间。

pure VQ的物理grid.z会缩小，与residual的“dynamic active”不是同一种实现。高精度窗口的12split则是另一个固定开销。

## lane形状、depth与地址局部性

请求BS8是最多32个lane；不是独立推理B8的算子形状。standalone R13本身也只在B4..16用payload，B32已有性能断层，不能说“原来已验收的B32最佳路径被漏接”。接入没有针对这个新常用形状重新完成性能优化。

B32/N640受控probe：

| 输入组织 | adapter R1 μs | payload μs |
| --- | ---: | ---: |
| 同depth、连续地址 | 150.112 | 78.880 |
| 混合4depth、连续地址 | 154.816 | 90.912 |
| 同depth、间隔31的地址 | 151.968 | 80.448 |
| 混合depth、间隔31的地址 | 170.528 | 96.128 |

新形状增加码本工作集和离散访问代价，但“mixed depth本身必然让时间翻倍”不成立。SpecVQ按lane分配page1 logical slots，实际每请求历史链不保证page8连续，page-head的格式保留不代表局部性保留。这组是受控地址pattern，不是实测模型slot分布，不能将其13.6%差额直接赋给真实服务。

同一fixture下，将HP改为8+64并未更快（R1约161.952μs），因为更多位置进入昂贵的残差读取；context退回32768约150.048μs，与40960约150.112μs接近。这两个消融不支持“单靠恢复小HP或32K即可解决VQ+退化”。HP改变会改变模型数值，本次没有部署它。

## 纯VQ不能套用同一个归因

同输入/同partition纯量化stage1配对（不含HP/merge），μs：

| B / N / quant split | adapter R1 | standalone R1 | standalone R2 |
| --- | ---: | ---: | ---: |
| 16 / 640 / 1 | 30.848 | 31.328 | 26.016 |
| 32 / 640 / 1 | 46.592 | 47.200 | 49.920 |
| 16 / 2048 / 2 | 88.704 | 89.472 | 98.496 |
| 32 / 2048 / 2 | 171.808 | 173.568 | 147.808 |

adapter R1没有残差路径那样的明显额外成本；R2在部分形状快、部分形状慢。禁用R2是一个待补的调度能力，但不能把当前纯VQ全部降速归因于R1。真实trace中纯VQ还同时支付约2.19ms HP和2.21ms量化attention，才形成4.71ms合计。

## 与最初“VQ+接近VQ”的结果如何对齐

旧R13已接受实现主要优化B4..16；R19/R20宽batch adaptive曾更快，但完整greedy失败并回滚。F18/F22来自另一条实验线，只是opt-in，没有晋升production，不能假装已部署到SpecVQ。F18主B16/N2048算子仍比原VQ慢约10%，完整服务约2%的差距是模型其他部分稀释后的效果。

原独立实验为单depth、HP8+64、B16、N2048、context32768；当前LoopSpec常用mixed-depth、32lane、HP64+256、短历史、context40960。当前最严重问题不仅是不同口径，还有已实测的adapter资源退化。两者应分别报告。

## 应优先修改的地方（尚未实施）

1. 修残差depth寻址的资源开销：控制地址变量生存期/线程组织，核对实际register、spill和CTA容量，不以“源码只多几行”判断成本。
2. 为实际32/64 lane设计payload dispatch及split策略；正target诊断通过不代表负target LUT可越界扩用，也不替代32K新增输出和rollback完整服务验收。
3. 消除无效split CTA及无用scratch清写，同时保证LSE有效槽、跨graph重放、dummy行和merge语义；不能只删清零留下旧数据。
4. 再考虑按depth组织复用码本和稳定压缩历史的物理布局。避免为了分组而额外拆出多次完整forward。
5. 之后优化图外prefix/编码维护。它影响整体效率，但并非本次残差GPU增量的主要来源。

需要把B16/32/64、真实mixed-depth/slot分布、HP与context、同输入配对耗时列为独立性能验收项。现有成功标准偏重正确性和能服务，不足以支撑“高效接入已经完成”的结论。

## 证据与限制

本次ncu2026.3.1实测返回ERR_NVGPUCTRPERM，没有硬件counter权限。没有测得具体HBM/L2带宽、long scoreboard或bank-conflict百分比；不得伪造这些归因。CUDA event、PyTorch trace时长与编译资源/occupancy API是本报告依据。

远端A10根：/homes/ruoxi07/experiments/loopvq/2026-11-30-specvq/diagnosis-operator及diagnosis-operator-repeat。保留所有命令、JSON、全部配对样本、进程/时钟审计、资源输出和ncu失败日志。首个occupancy查询因未建立当前CUDA context失败，建立实际CUDA tensor后重新查询四API返回码全0；资源表采用成功结果。

本地轻量证据见evidence/deep-repeat-operator.json、deep-repeat-quant.json、deep-occupancy.json、deep-resources.json、deep-ncu-permission.log以及两个launch-record。初次未充分预热的绝对时间保留，不混作主表。

源码位置：specvq_cuda.py:29–46（depth偏移）；specvq_attention.py:103–105（gate）；residual_attention_cuda.py:95–107,225（active/grid/empty）；residual_attention_payload_cuda.py:86–140（payload资源及LUT）；worker.py:187–201（lane slot）；official_attention.py:51–56（R2选择）。上述文件均位于本仓库python/sglang对应模块。

旧BS8服务0.491×/0.524×的全部差额仍未逐项归因。本次量化了独立的适配代价，不能把合成fixture的收益直接换算成整条AIME25服务速比。所有本次诊断已退出，GPU释放；没有新增定时自动监控，没有修改生产kernel。
