## 接手记录 · 2026-12-26

实验分支 `loopspec-test`，起点 `10fe6af4263426f2b5380a72210154bf457bcf23`，官方只读参考 `41aa710ed7c9ce908cffa03597be5d1df19d7b56`。独立任务，未发现同名历史记录。未授权晋升。候选 1/10，进行中。

用户限定 A12/A13，经 X5 (ruoxi，35185) 跳转至 ruoxi07 的 A12 (2725)、A13 (89115)。排除 A10/A11、A12:1、A13:0。04:02:07 UTC 三检 A12 无空卡，A13:3/4 已有计算进程，6/7 分别 11/12 MiB、0% 且无进程。两机 home 同一 NFS，主仓库 ddtree 保持原样。使用独立 Git 工作树，按 loopspec-test 精确 SHA 锁定，保留旧工作树。每次调度核对两机 GPU UUID、util、compute-apps、pmon、内存、swap、进程和端口。A13 <32 MiB、A12 <4 MiB。模型在 /homes/ruoxi07/models，环境为 /homes/ruoxi07/experiments/loopspec/2026-12-04-ouro-dflash2-b8-full/venv，CUDA 使用 tp2-20261106/environment 下 compat 和 cuda13/nvidia/cu13。

### 修改前计划与第 1/10 轮假设
原始日志目录 /homes/ruoxi07/experiments/loopspec/2026-12-26-lcsh-opt4-ablation/。

1. 依据 A13 上 2026-12-26-dory-lcsh-profile-agy 的 microbench、profile_results、trace_summary、paper_baseline 检验 tile、早期 pivot 与 target 排序开销，保持原默认值。无新 profiling 和 bank 改写。
2. 放行私有 4 阶段 DFlash2 W7，增加可选 Phase 0 残差 root 与 Phase 1 耦合，切换大批次 R9 group4，独立算末行 append 的 draft q。对 4b 做 FP32 等价性检验，不能证明则禁用。
3. 限于 srt/speculative/lcs_utils.py、lcs_info.py、必要的 lcs_worker.py、相关 attention/验证约束以及本目录测试和评测脚本。禁止 LoopCache 改动。
4. 冻结 HumanEval 全部 164 题，Ouro-2.6B-Thinking 4 步与 Dory 4 循环 per_loop、post_kv_repeats=1，onpolicy100k。B=1/2/4/8/16，greedy 与 T=1,p=.7，实际 EOS/stop，最多 2048。每组同卡 AR/LCS/Baseline W8/V1 (2+4a)/V2 (V1+3)/V3 (V1+1)，V4 仅当 4b 通过。输出 CSV/Markdown 吞吐、双基准、AL、周期、reset、宽度、回放和回撤。只观察加速，零回撤，门禁未通过不声称无损。
5. 重点防旧根条件、跨分支复用、proposal 分布错配、私有 KV 越界及 FP32 cutoff 变化。诊断与计时分离。
6. python -m py_compile、unittest，远端隔离环境验证 import、AR、greedy token 与停止、nucleus 位级、残差和统计分布，预热后同卡单次全量配对，分别统计输入输出、prefill、decode、E2E，附首差和失败记录。
