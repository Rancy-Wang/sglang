## 接手记录 · 2026-12-26

实验分支 `loopspec-test`，起点 `10fe6af4263426f2b5380a72210154bf457bcf23`，官方只读参考 `41aa710ed7c9ce908cffa03597be5d1df19d7b56`。独立任务，未发现同名历史记录。未授权晋升。候选 1/10，进行中。

用户限定 A12/A13，经 X5 (ruoxi，35185) 跳转至 ruoxi07 的 A12 (2725)、A13 (89115)。排除 A10/A11、A12:1、A13:0。04:02:07 UTC 三检 A12 无空卡，A13:3/4 已有计算进程，6/7 分别 11/12 MiB、0% 且无进程。两机 home 同一 NFS，主仓库 ddtree 保持原样。使用独立 Git 工作树，按 loopspec-test 精确 SHA 锁定，保留旧工作树。每次调度核对两机 GPU UUID、util、compute-apps、pmon、内存、swap、进程和端口。A13 <32 MiB、A12 <4 MiB。模型在 /homes/ruoxi07/models，环境为 /homes/ruoxi07/experiments/loopspec/2026-12-04-ouro-dflash2-b8-full/venv，CUDA 使用 tp2-20261106/environment 下 compat 和 cuda13/nvidia/cu13。

### 修改前计划与第 1/10 轮假设
原始日志目录 /homes/ruoxi07/experiments/loopspec/2026-12-26-paper-motivation-figs/。

1. 用实测曲线解释深度相关性、预测一致性、注意力时间和逐次接受分布。
2. D 复用现有服务与逐次计数，B 在原生 AR 入口插 CUDA Event，A/C 在同一 MT-Bench 全深轨迹上采集跨循环 K/V/层输出与各深度完整读出。基线不改源码。
3. 本目录下采集、调度、校验及绘图脚本。只读模型和既有评测，独立工作树，不动旧会话。
4. 四模型 4/4/32/32 loops，逐层 cosine、相对 L2 与热图，Top-1/5 与重叠质量。B1 固定 2048，B2 固定 B16，分别标注理论读量倍数、实测占比。D 用 Ouro Thinking onpolicy100k、宽 8，HumanEval，greedy 与 T=1,p=.7。交付实测 CSV、PNG、PDF、脚本。
5. 规避不同轨迹、遗漏 coda、计时同步开销、stop 截断和均值反推分布。模型间只比较相同定义。
6. py_compile 和单测，远端验证导入、冻结模板与 token，核对 full-depth AR、相似度对角线、完整深度命中、CUDA Event 时间闭合及直方图总周期。图表从 CSV 重建。

- D 初始服务运行于独立 /homes/ruoxi07/repo/sglang-motivation-d26 @10fe6af426，A13:5 Pure (2285358, port 24766) 与 A13:1 LCSH (2290293, port 24767)。两卡在 04:04:28、04:05:10 UTC 通过三检，记录见各机 .gpu。服务客户端 f9fb95c676，python collect_d.py DFLASH 24766 和 LCSH 24767，全部 164 题，逐请求真实 stops，B16 末组 4，512 上限，记录 SSE、原生 histogram 和 LCS_TARGET。py_compile=0，已见首批 trace 与 cycles 一致。
- 同一轮 A/C 与 B 独立采集入口为 native.py，未改 D 或模型。A/C 使用 MT-Bench 80 道首轮生成至多 16 个位置，统一 causal replay、零前缀，各层按位置求值，单次 prefill 的中间 coda 不延续缓存，最终 coda 全量覆盖。B 测带 KV 写入的 RadixAttention，CUDA Graph 内 external event，5 次预热后 30 次，单步 replay 对照原生 logits。命令 python native.py AC 或 B、模型短名、端口。

### 第 1 轮中间验证与第 2/10 轮（修改前）

D 抓取与汇总客户端 f9fb95c676，服务 10fe6af426，两个退出码 0，共 77,455 次验证（以 CSV 复核为准）。A/C 与 B 调度 f8982b7f9d，A13:3 B-ouro26 完成 1..16 @2048 后因 32×2048 超池触发 TreeCacheNamespace.evict_for_alloc，退出 1，保留 r1 日志。192 层 × K/V × 16 头 × 128 × BF16 的 65536 个位置需要 96 GiB，超过 A100 80 GB。同理 B16×4096。

第 2/10 轮改 native.py 的 Ouro 采集网格，在同卡测全轴 B1 固定 1024、B2 固定 B8，额外保留 2048 和 B16 下所有装得下的点，逐形状检查容量。Dory 仍按原网格。控制脚本独立记录，原始数据不混写。图表脚本检查每行次数、时间闭合、full depth 和相关性对角线，保持 D 的 512 token 上限并注明。维持同一成功标准与不改核心模型的边界。

### 第 2 轮验证与第 3/10 轮（修改前）

339d079ba6 的 B-ouro26 于 04:15:39 UTC 派给 A13:5，A12 首次启动等待共享 checkout 完成后重试，先前退出 2，仅环境同步。第一轮 B-dory @f8982b7f9d 在 A13:3 完成 B16 后 B32 prefill OOM，退出 1。日志显示同卡另一个进程在入场后出现，整份该次 B-dory 数据排除。原池 160999 槽远超所需。第 3/10 轮只为 Dory B 将池上限降到 69632 槽，留出 prefill 空间，重测原样完整网格，另使用训练外侧进程核对在测时的独占性。仅修改 native.py 的 Dory B 参数、图表与复现文件。A/C 和 D 原始数据不变。

### 第 3 轮与第 4/10 轮修改前

403bbdae20 B Dory 于 A13:6 完整跑出 300 次计时，进程 2399941，退出 0。最后监测快照还出现 PID 2399904，已决定排除该份数据，不能凭空闲入场推断全程空闲。第 4/10 轮在 native.py 里对每个形状的计时前后单独核验 GPU 进程，保留被排除数据并以完整独占重测替换。与任务一同时由 dispatch.py 派发，避免争用。plot.py 的原始数据检查与初步渲染通过。仅将检验合格的计时表纳入交付。

### 第 4/10 轮验收完成

- A/C 使用 f8982b7f9d 的 dispatch.py r1，AC-ouro26、AC-dory、AC-raven、AC-huginn 分别在 A13:1、5、6、7 运行，四个 exit.json 均为 0。每模型 80 个首轮问题。冻结数据 d10137c0ea0ea5743f51e4e85d2ecda45e2b0571 的 MT-Bench SHA-256 前十位及停止 ID 按上面顺序为 792bda6e95 [2]、e3f9179e18 [2,11]、75b7d7d596 [128001,128008]、0519c7299f [65505,65508]。原始轨迹目录 ac-模型名，4,921 个位置中回放与原生成 argmax 不同的 15 处保留，分析见 RESULTS.md。
- B 使用原生 one_batch。339d079ba6 的 r2/B-ouro26 在 A13:5 退出 0，16 个形状 480 行。f38de36f11 的 r4/B-dory 在 A13:5 退出 0，10 个形状 300 行。后一轮与任务一共用派发，admission.json、job.log、exit.json 位于 /homes/ruoxi07/experiments/loopspec/2026-12-26-lcsh-opt4-ablation/r4/B-dory/。20 次独占检查只有进程 2495831。远端 B_dory_exclusive.csv 以 B_dory_full.csv 本地归档，SHA-256 均为 326bc693dca7f29a768b503ad6086e272f15b4d6437ac5e388ca08fb0a544984。远端旧 B_dory_full.csv 为第 3 轮排除项，勿混淆。
- D 的原生服务 10fe6af426 用独立 sglang-motivation-d26，DFLASH 在 A13:5，LCSH 在 A13:1。客户端 collect_d.py METHOD PORT 后用 collect_d.py METHOD 核对直方图，两者均退出 0。656 条请求流分别核对后共 77,455 个逐次提交计数。只作分布比较，不拼接速度。
- 本地 python3 plot.py 退出 0，A/B/C/D 校验通过，16 份 CSV、12 对 PNG/PDF。已检查图例、尺度与标注，数据口径及选图见 RESULTS.md。本任务到此停止候选迭代。

D 的启动参数（执行前另行核验两机空卡、指定 UUID 与端口，使用空的输出目录，日志名分别为 DFLASH.log、LCSH.log）

```bash
# 通用命令，按下面的方法分别传入对应的扩展参数。
python -u -m sglang.launch_server --model-path $HOME/models/Ouro-2.6B-Thinking --trust-remote-code --host 127.0.0.1 --tp-size 1 --dtype bfloat16 --context-length 4096 --max-running-requests 17 --mem-fraction-static 0.88 --disable-radix-cache --page-size 1 --chunked-prefill-size 4096 --attention-backend triton --sampling-backend pytorch --disable-overlap-schedule --return-output-ids --incremental-streaming-output --stream-interval 1 --random-seed 0 --cuda-graph-backend-decode full --cuda-graph-bs-decode 1 2 4 8 16 --cuda-graph-backend-prefill disabled --enable-fp32-lm-head --ouro-fused-sandwich --ouro-decode-profile optimized --triton-attention-num-kv-splits 8 --enable-metrics --speculative-draft-model-path $HOME/models/Ouro-2.6B-Thinking-DFlash2-onpolicy100k --port "$PORT" "$@"
# 对应 DFLASH，SGLANG_LCS_TRACE_LOGITS=0，SGLANG_LCS_PRECAPTURE_SAMPLING=1
# --speculative-algorithm DFLASH --speculative-dflash-block-size 8
# 对应 LCSH，SGLANG_LCS_TRACE_LOGITS=1，SGLANG_LCS_PRECAPTURE_SAMPLING=1
# --speculative-algorithm LCSH --lcs-draft-variant dflash2 --lcsh-verify-width 8
```
