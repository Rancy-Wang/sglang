# A10 同卡 Profile 与历史回溯

状态：阶段 1–2 采集中，Round 3。历史指定点已完成；运行时仍为 Round 1。完整 waterfall、优化和 Gate A/B 尚未完成。

## 固定口径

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

## 待测交付

历史各SHA同卡重测与回退区间、exclusive kernel waterfall与周期残差、attention微基准、GEMM/Markov/phase/host/SSE消融、四种停止计时口径、逐轮收益和Gate A/B均待执行。未测项不得标通过。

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

**已证实的重要混杂因素**：同卡B16 AR由226.11升至300.17（约+32.8%），计时循环每step由约70.76ms降至53.30ms；LCS只提高约6.2%。因此不能再把“当前SGLang AR比旧Standalone AR快23.4%”当作服务实现收益，也不能跨Torch版本论证LCS/AR周期关系反转。具体kernel来源仍待同版本CUPTI/GEMM拆解。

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

**解释边界**：LCS CUPTI pass的66.26ms明显高于无profiler的约59.6ms，存在约6ms可见扰动。不得把该扰动写成正常推理开销；待独立event-only pass校准。即便只看GPU kernel，LCS相对AR也多约6.24ms：prefix扫描几乎相同，增加主要来自GEMM主体约3.13ms（计入split-K reduction后净增约2.86ms）及tail merge约2.37ms。单周期更慢与总吞吐更高不矛盾，因为LCS每周期提交多个token。SGLang对应waterfall仍待采集，不能用此表代替SGLang根因结论。

现场模型配置另核实：Ouro及DFlash词表49152，Raven128256，Huginn65536；后续Markov微基准使用实际词表，用户举例的151936不是这组checkpoint的尺寸。

## 历史指定点：同卡重测

- `0ab88db24` 原默认AR：B1约36.8，B8 whole192.10–192.34，B16 whole268.46–268.59 tok/s。该commit使用当时的AR调度语义，不能假设与后续full-depth AR默认路径相同。
- `0ab88db24` native cuBLAS诊断消融，显式绕过默认invariant安装且日志确认，decoupled_layers=4：B8 whole390.70–391.21/live424.49–424.99；B16 whole525.88–526.28/live560.43–561.00，gamma3.331。默认invariant诊断仍待采集，不纳入正式性能排名。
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

Ouro B16对齐profile：LCS kernel累计61.976ms，CUDA event64.727ms；其中GEMM18.780、splitK reduce0.686、prefix34.035、merge1.433、Norm3.016、RoPE0.550、独立KV store0.625、activation0.576、Other2.269ms。相比Standalone同格59.984ms kernel累计，差距约1.99ms，不能据此解释尚未采集的无profile错相服务全部损失。

Ouro LCSH B16 DFlash/DSpark kernel累计分别74.543/74.869ms，draft-tail子scope累计约4.026/4.310ms，其余主要属于target。两种draft的差异远小于整个周期。GraphTiming仅筛选日志 `Profiling starts.` 到 `Stop profiling` 且active_rows=B16：DFlash tail replay4.307ms/19次，DSpark4.494ms/18次；target完整周期分别有20/19次，首次cycle可能无tail，因此每call与每cycle不可混用。DFlash known-context五层合计0.240ms/tail-call，DSpark0.158ms/tail-call；该跨度与tail replay嵌套，不能重复相加。DFlash project_shallow三phase合计0.203ms/cycle、project_committed0.077、append_context0.175；DSpark分别0.180、0.094、0.176。Feature taps的外部event会受capture/event节点扰动，待event-only校准。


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
