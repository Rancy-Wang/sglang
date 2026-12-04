# Ouro DFlash2 block8：全量训练完成，评测进行中

**当前状态（2026-12-05 04:33 +08）：完整1 epoch已完成：13,961步、893,469训练样本，末步1,232条全量验证loss 3.003107、accuracy 47.56%。正式DFlash2导出已校验；A10完整2K配对评测正在运行，尚无最终矩阵结论。**

本任务独立预算目前10/10（验证已通过）。旧specforge-2k自动化已暂停；旧DFlash导出、旧实验记录、底座权重均未修改。

| 门禁 | 当前证据 |
| --- | --- |
| 完整数据源与去泄露 | 1,420,909行全部处理；893,469 train、1,232 val；与demo、既往val和本次val的user-prompt交集均0；fixture原SHA一致 |
| Ouro特征 | 完整48物理层×4循环；最终循环taps [1,12,23,34,45]；hook/capture/SHM、embedding、head均逐位一致 |
| DFlash2模型/导出 | 5层/block8/conv2/group16/selector256/top16/SWA2048；canonical前后向有限；官方sglang converter通过 |
| 单机训练 | A10 split4+4与colocated8均跑到8步，有限loss、保存与验证通过；全部为smoke |
| 断点恢复 | step2/64samples权重tensor SHA完全一致，继续到step8/256samples |
| 服务闭环 | A12 GPU0，L2048/gen16/B1，临时随机DFlash2与同卡AR的16个token及停止位置一致；CUDA graph运行通过 |
| 评测驱动冒烟 | A10 GPU0，L2048/gen16/B1/repeats1，AR与临时随机DFlash2均完成；1/1请求输出一致；15 cycles对应105候选槽 |
| 双机IB/NCCL | 未通过。ping与A12→A10 rendezvous可用，但A10→A12已监听端口超时；未改系统网络策略 |
| 正式训练与导出 | 完整1 epoch、末步全量验证、官方转换与独立SHA校验完成 |
| B1/2/4/8/16×gen128矩阵 | 运行中；AR B1/B2/B4已完成，完整配对/parity待汇总 |

## 配方来源

Inkling公开配置只用于确认DFlash2结构。已检索其[官方模型页](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)、[DFlash仓库](https://github.com/z-lab/dflash)和[发布博客](https://inco.ai/blog/dflash2/)，未找到Inkling专用完整训练YAML、lr/epoch/样本预算；不声称复现其原训练配方。

训练配方取固定SpecForge SHA `f13a31bf0f0209c0c06a7b8928b3d126ae879156` 的 `qwen3.8-27b-dflash2-4server-dp4.yaml`：完整1 epoch、CE+selector、gamma7、lr5e-4、constant+warmup0.05、max_length8192、BF16、FlexAttention、SHARD_GRAD_OP、anchors512。数据按用户指定的完整PerfectBlend源去泄露，未经目标模型重新生成，因此不等同于官方Qwen3.8的on-policy数据。Ouro几何、R4与五tap保留；不挪用Inkling专属softcap或四tap。

## 单机拓扑冒烟（不作为全量耗时保证）

| A10八卡拓扑 | Global batch | 计时区间 | 排除首次编译后的samples/s |
| --- | ---: | --- | ---: |
| 4 Capture + 4 Trainer | 32 | 恢复后的step4–8，160样本 | 13.55 |
| 8个Target/Trainer同置rank | 64 | step2–8，448样本 | 18.37 |

样本长度和覆盖区间不同，短测只支持优先试验同置拓扑，不证明全epoch最优。两组共同覆盖的源shuffle序号128–255可由原始step时间单独比较；正式双机吞吐仍需实测。首次编译、加载、验证与checkpoint耗时不在上述warm step吞吐内。

## 证据与路径

- 本地小型审计：`evidence/data-manifest.json`、`cpu-contract.json`、`target-gate.json`、`r4-summary.json`、`r5-driver-summary.json`、`pre-full-gates.json`。
- 远端根：`/homes/ruoxi07/experiments/loopspec/2026-12-04-ouro-dflash2-b8-full/`。
- 全数据缓存：`datasets/ouro-full-8192/`；训练短测与恢复：`checkpoints/r4-*`。
- 网络日志：`logs/r1-nccl-a10.log`、`r1-nccl-a12.log`、`nccl-*.log`、`a12-port-probe.log`。
- 独立代码：`/homes/ruoxi07/repo/sglang-ouro-dflash2-01a23b07`；SpecForge独立clone：`/homes/ruoxi07/repo/SpecForge-dflash2`。
- 正式目标目录 `/homes/ruoxi07/models/Ouro-2.6B-Thinking-DFlash2` 已导出并校验，详见 `evidence/epoch1-export-verified.json`。临时smoke导出仅在 `evidence/r3-target-envfix/serving`。

历史下一步（已被下方方案A替代，不再执行）：恢复A10/A12之间NCCL所需双向TCP bootstrap连通性→重跑真实双机IB collective与训练/恢复smoke→全部门禁通过后干净启动全数据1 epoch→最终全量val、导出和正式2K矩阵。不能只凭ping通过启动双机训练。

2026-12-04 12:49 +08最终资源复查：A10/A12共16张GPU均0MiB、无compute进程，本任务Python/NCCL进程及SHM缓冲已清理。证据见`evidence/a10-final-resource.txt`与`evidence/a12-final-resource.txt`。当时运行候选为`95b46097b9e3c9e35e45a11cd9759d0ab239587e`；当时未启动后台正式训练。


## 方案A（2026-12-04 13:43 +08）

A12八卡Capture → A10八卡Trainer，跨机仅IB TCP；FSDP/NCCL仅在A10机内。逐位特征、16卡短训、完整断点恢复全部通过；前8步loss和权重SHA与原单机colocated完全一致。CPU协议、跨epoch游标、导出拒绝不完整epoch、constant LR恢复到第3epoch均通过。详见evidence/r7-*.json。

| 短测区间 | 消费样本 | warm samples/s | 说明 |
| --- | ---: | ---: | --- |
| 原单机colocated step2–8 | 448 | 18.37 | 相同样本顺序基线 |
| 方案A step2–8 | 448 | 19.78 | 同区间约+7.7%，前8步权重逐位一致 |
| 方案A恢复后step10–16 | 448 | 17.48 | 样本长度不同，不直接计算相对前区间加速比 |

正式任务仅1 epoch（893469样本、13961step），先不追加epoch2–3。纯训练短测线性外推12.5–14.2小时，尚不包含验证/保存/评测；正式长区间吞吐将用于更新ETA。输出checkpoints/full-epoch1-plan-a，双端tmux为ouro-dflash2-train-a10/a12。训练结束的shell闭环：全量1232val→严格正式导出→A10完整2K配对矩阵。旧模型与旧实验均保持原样。


## W&B接入（Round8–10）

正式旧段按新增W&B要求安全停在step21/1344样本，完整非smoke checkpoint保留。独立venv安装wandb0.31.3，真实API鉴权通过；全部缓存在本任务/homes根。GPU恢复smoke到step24，每步263项指标与val成功上传；同run恢复/旧step去重online验证通过。正式续训从原step21开始，输出full-epoch1-plan-a-wandb，前21步补录已有指标，step22起每步完整详细指标。云端可见性存在短暂延迟，本地training.jsonl为权威账本。完整1epoch尚未完成，不能用smoke结果代替收敛或正式推理速度。

最新运行状态见`evidence/current-status.json`。A10占用属于guest/liuenxu/sglang-loopcache的run_aime25_8gpu.sh，未干预；本任务A12等待进程已清理，下一次发射使用新输出tag保留审计。


## 正式运行（2026-12-04 14:26 +08）

[W&B正式训练曲线](https://forge.coreweave.com/wandb/529513043-tsinghua-university/ouro-2.6b-thinking-dflash2/runs/1c91c789)

- 运行目录：`ROOT/checkpoints/full-epoch1-plan-a-wandb-02`，ROOT为上述远端任务根；双机专属tmux保持运行。
- 从正式step21完整断点恢复，权重SHA一致；已连续新增19步到step40，loss约7.95，每步263项指标。单个早期loss不能代表收敛。
- 云端已读到续训后新步骤，本地JSONL为权威账本，界面可有短暂延迟。
- 目标仍为1个完整epoch、893469训练样本、13961步与末步1232条全量验证；之后自动导出并在A10进行B1/2/4/8/16配对评测。15分钟续查已切换为运行中监控。
- 发射时16卡0MiB；当前GPU正在用于训练，尚未执行最终释放。运行起点Git SHA为6429556f0c354d1af18c860ba1fde066fbdd8b08；详细证据见`evidence/formal-02-started.json`。


## 完整epoch验收

完整checkpoint为 `full-epoch1-plan-a-wandb-02/step-0013961`。全量验证loss 3.003107、CE loss 2.397157、accuracy 0.475650。W&B已完成并上传到step13961：[正式训练曲线](https://forge.coreweave.com/wandb/529513043-tsinghua-university/ouro-2.6b-thinking-dflash2/runs/1c91c789)。训练验证accepted_draft_tokens不等同于服务端接受长度。

权重SHA-256：`82de99a05300009e2c8c4d2d75de1cc57d633c81d04b3c74028304b7db44d49e`；config：`defe0d97b7648b5c6440fa4e48816f2e391e86cfaeebfb6c2eadcc5759f35ba0`。训练期间曾出现其他任务共享A10 GPU0–3，故不能将全程耗时表述为独占16卡性能；配对评测独立执行每格空闲检查。A12八卡已释放，A10评测尚在进行。上方启动/阻塞段落保留为历史记录，以本节和页首当前状态为准。
