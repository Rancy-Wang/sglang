# GPU 常驻 LoopSpec 元数据与四系统对齐测试

- 任务 ID：2026-12-01-gpu-metadata；状态：进行中。
- 基线：loopspec-test@1fd5341571b1c5b092a3f9b62ed21cd1e8b6ac7d；官方 LoopSpec：41aa710ed7c9ce908cffa03597be5d1df19d7b56。
- 新工作树：/Users/x.puppet/Desktop/Undergraduate/Project/LoopSpec/sglang-gpu-metadata，初始 detached 基于 loopspec-test；发布前核实并使用 loopspec-test 分支，不混入其他提交。
- 已用轮次：0/10；正式分支未获晋升授权。
- X5：session 56137，shell 2882431，ruoxi@x5；ControlPath /tmp/loopspec-meta-x5-primary.sock。A10：session 53082，待核实身份。管理型 worktree 工具未返回，终止其编排后以 git worktree add 创建本路径。

## 修改前计划

1. 目的：根除 prepare_rows / fork / retain 对完整历史的 Python 遍历与逐 lane H2D，保持 full R=4 target、greedy/sampling 决策及 KV 所有权。
2. 步骤：请求持有固定 GPU mapping 行；prefill 一次初始化；历史以已提交前缀和有界分支尾部表示；每步传固定宽度控制包，以单 kernel 更新 mapping 和 batch metadata；验证生命周期及图回放后做服务对照。
3. 范围：python/sglang/srt/speculative/loopspec/{worker,pipeline,utils}.py、新 metadata/graph kernel、research 本任务测试与实验驱动。官方 branching/manager.py 和 graph_ops.py 只读参考；它们不在移植版调用链。
4. 成功标准：BS1/8，至少128输出 tokens，LoopSpec orig/fixed/AR BF16 greedy token IDs 与停止位置精确一致，orig/fixed接受计数一致；BS8 L2048 prepare_rows 完整 CPU/GPU 区间均 <0.3ms。BS8/16前后 profiling。四系统同卡TP2 BF16无KV量化、graph开启，2048/4096→512，BS1/2/4/8/16/32 至OOM/retraction边界，每点至少三次预热后中位数。
5. 风险：异步拒绝/提交后旧slot引用、请求row复用和graph padding；BF16 shape导致argmax分歧；官方LoopCache的TP/graph适配约束；共享GPU资源。不得弱化标准或伪造完成。
6. 验证：本地CPU生命周期oracle与静态检查 → A10>A11>A12>A13>X5选机，经X5持久会话 → CUDA mapping/graph oracle → full-depth AR与原版/修复版服务逐token对照 → profiler → 四系统矩阵。保存模板/prompt IDs/seed/stop/配置/SHA/环境/GPU UUID；pure decode和E2E分计，接受率保留分母定义，显存峰值和边界逐项记录。只清理本任务进程，最后检查所用卡是否0MiB。

## 只读发现

- 当前 worker._prepare_rows 对每lane遍历完整prefix检查materialized，并生成完整chain CUDA tensor；pipeline._child 复制完整prefix，RequestContext.retain再次扫描prefix。
- 旧6.45ms证据来自2026-11-30-specvq/efficiency-audit.md的A13 GPU4/5 trace，并非本次固定L2048实测。
- 原工作树未跟踪的其他实验数据全部保留。

## 候选 1/10（开始）

- 假设：将prefill前缀保存在每请求固定width个GPU行，只将已提交增量广播到这些行，再写入至多R个未提交slot即可精确重建每lane映射；开销不随L增长。
- 本轮范围：GPU metadata bank/kernel、SlotPrefix有界尾部、worker单控制包、retain生命周期和验证驱动。
- A10身份：ruoxi07@a10.mit.edu，shell1748609，session53082，ControlPath /tmp/loopspec-meta-a10.sock。8张A100均有活跃任务（96–100%利用率），跳过；继续A11。
- GPU验证：未执行；代码轮次：1/10，尚未验收。
