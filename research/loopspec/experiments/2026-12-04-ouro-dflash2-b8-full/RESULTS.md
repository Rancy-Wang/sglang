# Ouro DFlash2 block8：完整训练与2K评测结果

**完整1 epoch训练、正式导出及全部10格评测已完成；严格greedy parity仅B=1/2通过，B=4/8/16失败。失败格的速度比仅为观测值，不能称为已验证无损加速。**

截至2026-12-05 05:01 +08：A10/A12退出码均0，16张GPU全部0MiB，两端专属tmux正常结束。无OOM/KV容量失败；进程成功退出不代表parity通过。代码预算10/10已用完，后续源码诊断/修复需用户追加预算。

## 配对矩阵

A10 GPU0 / GPU-28724466-676c-013c-747a-ae88ed3f11ec，SGLang、native BF16、完整Ouro R4、L=2048、gen_len=128、warmup后repeats=2。数值为均值 [min, max]。

| B | AR decode tok/s | DFlash2 decode tok/s | 观测速度比 | accept length | accept rate % | parity请求匹配 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 37.05 [37.03, 37.07] | 66.19 [66.12, 66.26] | 1.787× | 5.522 [5.522, 5.522] | 68.94 [68.94, 68.94] | 2/2 |
| 2 | 72.42 [72.41, 72.44] | 128.83 [128.78, 128.87] | 1.779× | 5.644 [5.644, 5.644] | 69.21 [69.21, 69.21] | 4/4 |
| 4 | 126.33 [126.29, 126.36] | 134.35 [134.11, 134.59] | 1.064×（未通过） | 3.878 [3.848, 3.908] | 42.70 [42.32, 43.08] | 7/8 |
| 8 | 198.75 [198.66, 198.85] | 268.54 [268.28, 268.80] | 1.351×（未通过） | 4.032 [4.032, 4.032] | 45.58 [45.58, 45.58] | 8/16 |
| 16 | 280.06 [279.70, 280.41] | 436.40 [436.28, 436.52] | 1.558×（未通过） | 3.848 [3.848, 3.848] | 42.21 [42.21, 42.21] | 24/32 |

全部字段、范围、verify cycles、accepted drafts、候选槽及日志路径见[MATRIX_A10_GPU0.csv](MATRIX_A10_GPU0.csv)。每次重复各请求输出128个token、length停止；decode排除prefill首token，每请求计127个token。

| B | 方法 | live-B tok/s | E2E tok/s | prefill s | decode s | E2E s |
|---:|---|---:|---:|---:|---:|---:|
| 1 | ar | 37.046 [37.026, 37.067] | 31.122 [31.105, 31.138] | 0.680 [0.680, 0.681] | 3.428 [3.426, 3.430] | 4.113 [4.111, 4.115] |
| 1 | dflash2 | 66.188 [66.118, 66.259] | 49.172 [49.134, 49.210] | 0.680 [0.680, 0.681] | 1.919 [1.917, 1.921] | 2.603 [2.601, 2.605] |
| 2 | ar | 72.146 [72.128, 72.163] | 52.519 [52.495, 52.543] | 1.361 [1.361, 1.361] | 3.507 [3.506, 3.508] | 4.874 [4.872, 4.877] |
| 2 | dflash2 | 134.121 [134.088, 134.153] | 76.688 [76.665, 76.711] | 1.363 [1.362, 1.363] | 1.972 [1.971, 1.972] | 3.338 [3.337, 3.339] |
| 4 | ar | 125.606 [125.567, 125.645] | 77.563 [77.560, 77.566] | 2.574 [2.573, 2.574] | 4.021 [4.020, 4.023] | 6.601 [6.601, 6.601] |
| 4 | dflash2 | 188.334 [186.426, 190.242] | 80.443 [80.359, 80.527] | 2.579 [2.578, 2.579] | 3.781 [3.774, 3.788] | 6.365 [6.358, 6.371] |
| 8 | ar | 197.428 [197.334, 197.522] | 99.986 [99.958, 100.014] | 5.124 [5.123, 5.124] | 5.112 [5.109, 5.114] | 10.241 [10.239, 10.244] |
| 8 | dflash2 | 323.922 [323.913, 323.932] | 114.775 [114.724, 114.826] | 5.134 [5.132, 5.136] | 3.783 [3.780, 3.787] | 8.922 [8.918, 8.926] |
| 16 | ar | 278.066 [277.709, 278.423] | 117.136 [117.062, 117.211] | 10.226 [10.225, 10.228] | 7.256 [7.246, 7.265] | 17.484 [17.473, 17.495] |
| 16 | dflash2 | 545.564 [545.395, 545.733] | 137.404 [137.386, 137.421] | 10.243 [10.241, 10.245] | 4.656 [4.655, 4.658] | 14.905 [14.903, 14.907] |

Prefill来自单独启用scheduler timing的诊断pass；主吞吐测试关闭该观测，保持参考口径。各格启动/退出GPU空闲检查见原始provenance/gpu-after；同一A10卡配对，没有跨机拼接。

## 正确性与接受率边界

- B1：2/2；B2：4/4。B4：rep0为4/4，rep1为3/4；request3首次分歧在0-based token69（AR 1644 / DFlash2 1032）。
- B8：两次均4/8；request0/4在token26分歧（3 / 4），request3/7在token11分歧（260 / 623）。
- B16：两次均12/16；request0/4/8/12在token26分歧（3 / 4）。所有输出长度与停止原因均一致，token内容不一致。
- AR自身两次重复在所有B完全一致；DFlash2 B4自身重复在request3/token69不同，其余B的自身重复一致。不能仅凭此归因BF16舍入、KV缓存或验证错误，根因尚未定位。完整逐请求清单见evidence/benchmark-final.json与benchmark-audit.json。
- accept_length=实际输出decode token数/verify cycles；accept_rate=100×服务端正确draft计数/(7×verify cycles)，不含bonus。服务计数包含末轮验证成功但因gen_len截断未输出的draft，因此不能用(gamma-1)/7替代接受率。B1为127/23=5.521739、111/(23×7)=68.9441%。
- 未新增invariant调试变量、修改精度或缩小B/L/gen_len来掩盖分歧。后续建议同prefix对比AR单token与DFLASH验证logits、检查动态batch/CUDA graph及KV回滚；这些尚未执行。

## 完整训练与导出

完整PerfectBlend源经保守去泄露后893469 train/1232 val，所有训练样本完成1 epoch，GBS64、13961优化步；不是10K抽样预算或6 epoch。lr5e-4 constant、warmup698、CE+selector1.0、gamma7、anchors512、BF16/FlexAttention/SHARD_GRAD_OP；A12八Capture经IB TCP输送A10八Trainer。数据manifest SHA及完整配置在export验收证据。

正式恢复段step22–13961账本elapsed=50120.262秒（13.92小时），有效17.80 samples/s；含验证/保存间隔，训练期间曾有他人共享GPU，不是16卡独占性能结论。完整曲线覆盖step1–13961，前21步来自原正式checkpoint历史。

固定128条快检loss从step500的4.687917下降至step13500的2.920324；末步全量1232条loss3.003107、CE2.397157、acc47.56498%。快检和末步验证集合大小不同，不直接把二者差值判为退化；完成指定epoch不等于证明训练已达到最优。

![训练与验证曲线](TRAINING_CURVE.png)

曲线CSV：TRAINING_CURVE.csv（100步均值）、VALIDATION.csv（所有验证点）。完整每步263项含position指标保存在远端training.jsonl和[正式W&B](https://forge.coreweave.com/wandb/529513043-tsinghua-university/ouro-2.6b-thinking-dflash2/runs/1c91c789)，run finished且上传13961。

交付目录：/homes/ruoxi07/models/Ouro-2.6B-Thinking-DFlash2，5层DFlash2DraftModel/block8/conv2/group16/selector256/top16、mask16、taps[1,12,23,34,45]。原DFlash目录和原始target未改。

| 文件 | SHA-256 |
|---|---|
| model.safetensors | 82de99a05300009e2c8c4d2d75de1cc57d633c81d04b3c74028304b7db44d49e |
| config.json | defe0d97b7648b5c6440fa4e48816f2e391e86cfaeebfb6c2eadcc5759f35ba0 |
| export-manifest.json | 538b357da9dd1e4f460d48dcf133563843b0b5965ca2089a3950d6a93833a412 |

权重/config权限0644，manifest0664，均可读。独立SHA复算与tokenizer清单见evidence/epoch1-export-verified.json。

## Provenance与资源

- SpecForge：f13a31bf0f0209c0c06a7b8928b3d126ae879156；训练/评测SGLang：6429556f0c354d1af18c860ba1fde066fbdd8b08（代码候选76db8ea06）。记录提交与运行SHA分开。
- Fixture：/homes/ruoxi07/lcs-lcsh-20261202/e38/ouro-reference-fixture.json；SHA47df8be5bd52db10f68483980e22019a989fe32a9d260bc726e05ef790c0ec40；无二次模板。
- 数据manifest：7dda36715b42792f8255c2fb85073e63bbecf93f2b7bbfa81aedd5b1c472f399。完整原始数据源1420909行，去泄露计数与交集验证见evidence/data-manifest.json。
- 远端任务根：/homes/ruoxi07/experiments/loopspec/2026-12-04-ouro-dflash2-b8-full；正式run：checkpoints/full-epoch1-plan-a-wandb-02；完整断点step-0013961；日志logs/full-epoch1-plan-a-wandb-02-*；评测results/full-epoch1-plan-a-wandb-02。
- 所有10个主测格和10个prefill诊断格status=ok；完整两端exit0；无OOM、KV容量失败或重试隐藏。parity失败格明确保留。
- 16卡全部0MiB，专属tmux不存在，训练/捕获/评测进程结束，IB TCP已关闭；/dev/shm匹配目录均为12月3日旧任务残留，未越权删除。SSH专属ControlMaster保留。

## 历史门禁与配方说明（以下保留阶段记录）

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
