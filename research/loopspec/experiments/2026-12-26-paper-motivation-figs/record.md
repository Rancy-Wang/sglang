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
