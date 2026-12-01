# 最终验收证据清单

状态：按任务1冻结的客户端wall decode口径和用户明确调整的dec4、1-ULP及Host统计标准完成验收。整请求E2E另列，5个点慢于LoopCache，不能宣称该口径全面领先。证据已核对，最终运行进程全部结束。

用户最新授权：默认dec4，允许1-BF16-ULP argmax等价和Host中位/均值门槛；正确性仍用任务1冻结拼接输入；允许其他GPU，因此五系统统一迁移到A10 GPU0/1。停止QK rounding微调。

被测checkout：`5eae4d46bc27ee68297c27025d53de5fe3694e3e`。与算法冻结提交`0ab88db247009f4e3813a8ea9057963737dd8a4e`相比，`python/sglang`无差异。四基线采用任务1原实现：SGLang `55bd66a5b0a3f2021b73a24831d2593417b521d9`，LoopCache `e8bb649c260dce7ece85958ce1288b131596c74e`。

| 要求 | 当前证据 | 最终状态 |
|---|---|---|
| 全batch锁步四Tick，无跨深度lane | worker `split_recurrent_batch`保持原batch；runtime `run_tick`完整0..3 | 实现已核对 |
| Tick0 B×4，其余B×5，每Tick完整48层 | runtime `run_tick`/`attend`，target保持独立hidden | 实现已核对；最终TP2/Graph矩阵及双rank trace已运行 |
| 验证尾KV隔离，接受后四depth批量提交 | `commit_verified_tail`在`finish`精确验证及EOS/长度裁剪后调用 | [分页commit oracle](evidence/r27/oracle-r27.json)通过 |
| Handoff与内部Early-Pivot | `refine`在Tick1/2执行；内部条件`j < width-1`；采样阈值`p < .35q`，重置spec尾mask起点 | 实现已核对；[完整周期oracle](evidence/r31-precheck/cycle-final-r31.json)通过 |
| 贪心与标准块级拒绝采样 | `sampling.verify_block`及`reject_sample`保留实际q、按正残差抽样；残差不重复top-p处理 | 单步及3/5-token联合分布oracle通过；统计测试不替代任意分布的数学证明 |
| 仅浅层spec读KV0，其余共享KVut | runtime `attend`浅层MQ4+Q1，其余MQ5；默认4，可显式设2 | 实现已核对，遵循用户dec4授权 |
| req_to_token分页、GPU长度、MQ1/4/5 | attention算子通过分页表和depth_map读取BF16主池 | [数值oracle](evidence/r27/oracle-r27.json)覆盖三种行数及Graph长度变化 |
| BM16/BN32、共享前缀扫描、Split-K | attention stage1、`pick_splits(...,sm_count=108)`；target QK兼容AR舍入，draft使用TC；PV使用TC残差分解 | 实现已核对；不是纯粹只做一次TC QK的理想化原型 |
| 单核Split/LSE与异构tail归并 | `_merge_splits_and_tail_kernel`合并前缀和verify/spec尾部 | 数值oracle通过 |
| 所有权重、hidden与KV保持BF16 | runtime尾buffer和主pool类型；无KV量化路径 | 实现已核对；FP32/FP64概率累加不属于KV量化 |
| 完整周期CUDA Graph与TP2同步 | 四静态Tick录在单个cycle graph；采样每周期广播一次uniforms | eager/Graph完整周期oracle通过；最终TP2矩阵和双rank trace通过 |
| 单算子max_err <0.01 | MQ1/4/5最大误差0.007560/0.008980/0.009228 | 通过；已确认最终源码未改变该算子 |
| BS1/8贪心128 tokens、γ≥3.1 | A10最终3.256410/3.107034 | [最终正常生成通过](evidence/final-a10/functional-final-a10-r31b.json) |
| 1-ULP argmax等价 | A10最终同前缀254/2032位置，argmax分叉0/6，ULP外分叉0/0；完整logits非bit-exact | [最终审计通过](evidence/final-a10/target-audit-final-a10-r31b.json)，遵循用户认可的argmax等价范围 |
| T1/top-p .7，无崩溃/乱码、γ≥3.0 | A10最终γ3.215190/3.046477，18条均128 tokens，文本检查通过 | [最终正常采样通过](evidence/final-a10/sampling-text-final-a10-r31b.json) |
| Host中位/均值<0.2ms | A10全部380个rank周期中位0.184595、均值0.191821ms；BS1/8各rank均通过；最大0.500051ms | 通过已认可统计口径；部分过渡BS分组>0.2ms，外层scheduler未计入，明细完整披露 |
| 同卡TP2、2048/4096→512、BS1..32 | A10 GPU0/1，五系统串行；每cell512预热+3测；冻结fixture逐字节复制 | 五系统60个cell均已记账，54有效/3KV OOM/3计时无效 |
| 所有BS不慢于fixed，BS8/16≥1.7× | A10同卡11个有效点全部2.086–2.504×，四个BS8/16点均≥1.7×；两者4096/BS32均KV OOM | [fixed decode门槛通过](evidence/final-a10/lcs-vs-fixed.json)；未跨卡拼比值 |
| 显著高于LoopCache/DFlash/AR | A10同卡对LoopCache的11个有效decode点为1.259–2.569×；DFlash的10个有效decode点为2.771–7.682×且整请求E2E均领先；AR的11个有效decode点为2.273–6.683×；43个可比decode点全部领先 | [LoopCache decode已核验](evidence/final-a10/lcs-vs-loopcache.json)；5个整请求E2E点较慢，不能宣称全面领先 |
| 最终Profiler拆解 | 每个dec4周期应有204个MQ stage1；按CUPTI correlation筛选decode，再生成三表 | [A10最终四份trace通过](evidence/final-a10/profile/profile-summary.json)，BS8/16各rank54/64周期，三表已生成 |
| 干净worktree、启动脚本、总表、报告 | [启动脚本](launch_lcs_bf16.sh)、[完整验收驱动](run_final_pair.py)、[双口径总表生成器](compare_five_systems.py) | 启动脚本、完整五系统双口径表、PNG/SVG/PDF及Profiler报告均已完成；运行代码与被测提交一致 |
| 完成后释放GPU | 每个服务finally停止自身进程并保存gpu-after；禁止停止其他用户进程 | [最终清理通过](evidence/final-a10/final-gpu-cleanup.json)：两卡0MiB、无计算进程、服务端口关闭 |

正式产物根目录：`/homes/ruoxi07/experiments/loopspec/2026-12-01-lcsv2-bf16/a10-final`，attempt `final-a10-r31b`。GPU UUID固定为`GPU-28724466-676c-013c-747a-ae88ed3f11ec`及`GPU-148b5edb-ba34-b6a7-fbdd-17480baea43f`。每阶段重复检查卡占用与三个源码HEAD，不修改`~/repo/sglang`。

接口支持范围为Ouro R4/48层、CUDA、BF16、page_size=1及本次冻结服务配置；不支持的penalty、grammar、logit_bias等请求显式拒绝。不能把本任务验收外推为全部SGLang模型或调度功能的验证。
