# LCS-v2 BF16 native serving

## 身份与预算

- 状态：进行中；已用轮次：1/10（候选1开始，尚未验证）。正式分支未晋升。
- 本地工作树：`/Users/x.puppet/.codex/worktrees/lcsv2-bf16/sglang`，基线 `a322ee6315e98a52dc91761417617091c09a1a23`，包含阶段一 runtime `55bd66a5b`。
- 官方 LoopSpec：`41aa710ed7c9ce908cffa03597be5d1df19d7b56`；官方参考只读。
- 开发隔离 worktree，发布通过主工作区 loopspec-test 快进和 origin push；远端独立目录，不修改任何 `~/repo/sglang`。
- X5 session 19470、shell 3107543、socket `/tmp/lcsv2-01a23122-x5.sock`；A10 session 73130、shell 2138439、socket `/tmp/lcsv2-01a23122-a10.sock`，经上述 X5 master。
- A10 GPU0/1 本次快照0MiB，可用于功能验证；最终矩阵按用户同物理卡约束使用阶段一 A12 GPU4/5，UUID `GPU-25a02b46-4353-43fa-acf3-62bedbd98cb6` / `GPU-77884f42-7b1e-cd9f-5040-d63776da5190`。阶段一当前仍占用，不抢卡。
- 原型 A10 `/homes/ruoxi07/experiments/loopspec-codesign-20261201/scripts/exp7_e2e_prototype_bench.py` SHA256 `b37267facb8f1d83ee46adaa2a3299f626d5763ed8a4e06cdc7bb58e25d0e279`；exp1c SHA256 `960992b7a4f12845af3e59944141d83ac5c052f9d33841d42cb39823cf7008c9`。本地只读副本 hash 一致。

## 修改前计划

1. 目的：原生 SGLang 中实现完整 R4 target、BF16 权重/KV 的 LCS-v2，消除跨深度 lanes 和 tick 间 host 决策，不量化。
2. 步骤：分页 MQ attention/尾窗合并和采样 oracle → GPU 周期状态与延迟提交 → worker/scheduler/TP2 → 静态 graph → 正确性 → 对齐矩阵和 profiler。
3. 范围：新增 `speculative/lcs_v2_worker.py`、`speculative/lcs_v2/`、`layers/attention/triton_ops/lcs_v2.py`；修改 `spec_info.py`、参数定义/校验、Ouro 接口和 recurrent 入口；本任务验证/启动/报告脚本。
4. 成功标准：算子相对 FP32 max_err<1e-2；AIME25 BS1/8 128 tokens greedy 与 AR 一致且 gamma>=3.1；T1/top-p.7 无损采样分布测试及 gamma>=3.0；CPU<0.2ms/cycle。五系统同 A12 GPU4/5 TP2、2048/4096→512、ignore_eos、BS1/2/4/8/16/32 至真实容量边界；所有可比 BS 不慢于 fixed，BS8/16 >=1.7x–2.4x 且显著高于其他系统。未达不报完成。
5. 风险：refinement 概率所有权、pivot 条件分布、目标 KV 污染、拒绝尾部回收、BF16 reduction、graph buffers、TP 决策一致和资源竞争。exp1c 的 matching-redraw 旧 q 已有偏差反例，必须始终保存实际 proposal。
6. 验证：CPU 解析拒绝采样/状态 oracle；CUDA paged shuffled slot / heterogeneous lengths / empty splits / masked stale tails / graph mutation / delayed commit；模型 greedy/sampling 和生命周期；完全复用阶段一 inputs.json、launch.json、invariant math profile、完整512-token预热+3次中位数、decode/E2E/显存/容量口径；不混用原型吞吐。每轮记录 SHA/命令/退出码与日志。先在 A10 独立 clone 核实环境，正式测速等 A12 原卡空闲；不终止别人的任务。

## 候选1/10

- 范围：分页 BF16 MQ1/4/5、FP32 Split-K/tail merge、延迟提交、proposal/拒绝采样基础及对应 oracle。
- 假设：req_to_token → timeline depth map 双索引支持现有 KV Pool，无须复制完整前缀；临时尾窗只按 mask 可见，commit 只写完整4-depth接受行。
- 验证状态：未执行；服务集成/性能未验收。

## 已核实的限制

- 阶段一 native BF16 BS8 token gate 失败；其正式矩阵采用 invariant GEMM + FP32 lm-head output（权重/hidden/KV仍BF16）。本任务必须披露并保持同配置，不将不同数值路径的数据拼接。
- exp7 的4/5行融合、dec2和延迟提交可参考；其 tick 间 `.tolist()` 和 CPU 元数据不能直接用于本任务延迟目标。
- exp1c 在同 tick 验证后再运行独立 spec；exp7 使用融合 forward 后修正下一 tick。本任务遵循后者及用户指定接口，接受率需重新测量。
