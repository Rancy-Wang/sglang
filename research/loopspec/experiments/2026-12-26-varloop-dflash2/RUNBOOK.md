# VarLoop 方案 B 运行手册

本手册中的集群步骤均待验。只使用 A10、A11 的独立检出。两节点上的 Huginn 作业均释放后才进入 GPU 阶段，不能依据历史快照推断空闲。每次在目标机的专用 tmux 中从检出根目录开始，输出与退出码写入本任务根的独立日志。运行期间禁止更新两仓。以下命令按一次成功的执行列出，失败的目录保留用于审计，禁止覆盖已有导出或跳过检查。

## 固定版本与 CPU 检查

```bash
cd /homes/ruoxi07/repo/sglang-20261226-varloop-d2
source research/loopspec/experiments/2026-12-26-varloop-dflash2/env.sh
R=$D2_ROOT
D=$D2_TASK
git status -sb
git -C "$D2_SPEC" status -sb
git rev-parse HEAD
git -C "$D2_SPEC" rev-parse HEAD
python -B "$D/train_anneal.py" --cpu-contract
```

使用验收记录中的代码提交或其仅含归档变化的后继，SpecForge 固定 80b4ffba152e52a64443240e8a666548e28dffb5。开始前检查 Python 版本、导入路径、W&B 账户可用性和 /homes、/dev/shm 容量。禁止将凭证打印到日志。预检和训练必须来自同一份 clean checkout，任何新提交需要重新建立门禁证据。

CPU 测试从本目录运行 `python -B -m pytest -q --tb=short`。设置 VARLOOP_SF_ROOT 为匹配的 test 检出，VARLOOP_TEMPLATE 为原生 chat_template.jinja，VARLOOP_HEADER_JSON 为 test_serving_cpu.py 的脱敏模型头快照，即可启用可选测试。没有这些输入时 pytest 会报告跳过。SpecForge 另运行 tests/test_varloop_dflash2.py、tests/test_dory_target_binding.py、tests/test_raven_target_binding.py 与 tests/test_modeling/test_canonical_dflash2.py。模型头和模板不入 Git。

阶段一用 `python -u "$D/data.py" --workers 24` 从完整源构建。核对源 SHA、1420909 行、七集文本数量、demo、用户连通分量、有效词表、掩码零冲突和 train/val 实际计数，按 ceil(train/64) 计算步数。模板 effort=0.9，BOS 只加一次，assistant 角色至采样结束标记参与监督。Stage 1 只冻结目标 embedding 与 head，草稿随机初始化。绝不将 Mini 草稿用于初始化。

## GPU 释放后才可进行的预检

核对 A10/A11 的 nvidia-smi、compute apps、pmon、端口、主机 RAM 和 swap、磁盘、当前进程及计划使用的物理 UUID。目标 GPU 须为 0–4 MiB、利用率 0、无客户端。只在核实释放后的本任务 tmux 设置 `VARLOOP_GPU_RELEASED=1`，不要写进长期环境文件。任何冲突停止本任务启动，不终止其他会话。认证密钥只在任务目录内共享。

1. 在同一空卡运行 `python -u "$D/probe.py" "$R/evidence/residency" --gpu 0`。记录 R3/R4/R5、8192 token、同 UUID 的 BF16 与 W4A16 参数及 buffer 字节、含 KV 分配、峰值和输出差异。未达成数值一致时先解释，不将打包权重与原生低精度激活混为一谈。原始目标全深度正确性须另与可信原始推理结果核对，不能以同一移植实现的两个模式互相证明。
2. 默认采用 split + bf16。A10 运行 4 组 TP2 prefill，A11 运行 8 rank FSDP，每个训练 rank 的微批为 1，梯度累积 8。colocated + w4a16 在每卡放置单独的 TP1 捕获进程和一个训练 rank，16 rank 累积 4。仅在探针和对应同驻烟测均满足条件时选用。正式训练使用与烟测相同的存储和设备映射。
3. 每个阶段使用新的 B 和 C，均在对应的子目录内。下例 S=1。第二阶段改为 S=2，先完成后文的轨迹构建。预检用单卡及 TP2 各一次，以相同输入核对两个报告。默认独立 KV，share 只作为独立实验变量。

```bash
S=1
B="$R/checkpoints/varloop-s$S"
C="$R/clusters/s$S-smoke"
python -u "$D/capture.py" create "$C" --stage "$S" --mode split --storage bf16
python -u "$D/pipeline.py" prepare --base "$B" --cluster "$C" --chunk 64
python -u "$D/evaluate.py" native "$B/native" --gpus 0 --storage bf16
python -u "$D/evaluate.py" native "$B/native-tp2" --gpus 0 1 --storage bf16
```

## 捕获、训练、导出

- 先在两机各自的独立 tmux 执行 `python -u "$D/capture.py" node "$C"`。split 模式的 A11 仅完成准入并退出，A10 保持服务。检查两份节点 JSON 和各组摘要后，在 A11 执行 `python -u "$D/capture.py" ready "$C"`。训练开始前先进行 NCCL all-reduce 和实际特征传输。冷启动等待有超时。对于同驻模式还要检查 IB 使用记录。
- 在训练节点执行 `python -u "$D/pipeline.py" smoke --base "$B" --cluster "$C"`。split 仅 A11，colocated 两机各一次。依次执行互连检查、2 步、恢复到 8 步、连续 8 步、1 步权重热启动。核验模型与优化器、随机数、样本、特征摘要、验证和峰值。阶段二须使用真实阶段一种子。
- 训练节点退出后确认 running 下没有活动记录。在每个持有目标服务的节点执行 `python -u "$D/capture.py" close "$C"`。等服务退出再检查空闲。用 `python -u "$D/pipeline.py" gate --base "$B" --cluster "$C" --gpus 0` 复验完整数据，导出 smoke 草稿并真实重载。任何失败都不得启动正式训练。
- 令 `C="$R/clusters/s$S-formal"`，用与 smoke 相同的 stage、mode、storage 重做 create、两机 node、A11 ready。不要重建 B。相同主机、GPU 顺序、源码和配方用于正式训练，端口、认证及进程可更新。每个训练节点执行 `python -u "$D/pipeline.py" formal --base "$B" --cluster "$C"`。若确需恢复，用全新的 `--run formal-resume1` 和 `--resume "$B/formal/step-XXXXXXX"`，以完整断点为准。
- 核实首批与定期验证、有限损失和梯度、W&B 项目 varloop-dflash2 的在线 URL 和上传步数。Stage 1 常数 5e-4，Stage 2 3e-4 余弦至零，均 5% warmup、GBS=64、anchors=512、gamma=7、selector=1、keep-last=2。完成后在目标服务节点执行 close。训练和捕获均退出后使用 `python -u "$D/pipeline.py" publish --base "$B" --cluster "$C" --gpus 0`，如有恢复带入相同的 --run。导出前校验全轮、最终验证、断点与 W&B finished 和完整步数。独立临时目录重载通过再发布。目标为 TML-d24-varloop-research-DFlash2、种子 varloop-epoch1、TML-d24-varloop-research-DFlash2-onpolicy100k。实际摘要和重载证据写在 evidence。

## Stage 2 轨迹

在已完成的 Stage 1 上运行 `python -u "$D/rollout.py" prepare`。分层候选由六份上游 Parquet 的 source 与固定 JSONL 对齐，排除 demo、Stage 1 验证及重复用户，训练从 Stage 1 训练 prompt 再生，验证独立于 Stage 1 两侧。每组均过滤 NFKC、8 词和 64 字符匹配。16 片固定编号。A10 的 GPU i 负责 i，A11 的 GPU i 负责 8+i。每张合规空卡在独立 tmux 依次运行三个 r，各组合一次。

```bash
for r in 3 4 5; do
  python -u "$D/rollout.py" generate --depth "$r" --shard "$shard" --gpus "$i" --storage bf16 || break
done
```

单条上限 2048 新 token，T=0.7、top_p=0.9。保留真实 thinking，思考消息关闭后可以用已有 token 再生成最终消息。无答案、截断、循环、越界、MASK、泄漏均拒绝。确认 48 份 complete.json 后执行 `python -u "$D/rollout.py" build`。所选存储格式应与第 2 阶段的捕获一致。重新核验各域及深度的数量、模板重渲染、验证隔离和按行掩码。训练 math/code/reasoning/chat 各 30000/20000/25000/25000，按 R3/R4/R5 各 60000/20000/20000。1024 条验证分为 614/205/205。训练 3 轮，累计 300000 条、4689 步。

## 最终验收

在同一 A10 物理卡运行 `python -u "$D/evaluate.py" paired "$R/results/paired" --gpus 0 --storage bf16`。核对真实 UUID，R3 顺序 AR、Mini 草稿零样本、Stage 1、Stage 2；R4/R5 各 AR 与 Stage 2。每组 B=1/2/4/8/16，八批，最多生成 2048 token，保留完整输入、输出、终止和首分歧。greedy 要求 token 与停止 100% 一致，sampling 用 T=1、top_p=0.95 并检查前两 token 联合分布。置换检验只作偏移告警，未拒绝原假设不能证明同分布。

以 HTTP 端观察到的批内最晚首 token 为界分别报告 TTFT 和后续 decode，e2e 含首 token。TTFT 含调度和网络，不能当作纯内核 prefill 时间。每次验证接受的草拟 token 数、接受比例及含额外 token 的提交长度分列。保存 paired-metrics.csv 和 report.json，计算相同输入批次配对的 10000 次 bootstrap 区间。无满宽图重放、回退重排、容量不足或 greedy 不一致时不得宣称无损加速。
