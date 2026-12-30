# Ouro-2.6B-Thinking LCSH-DFlash2 · 2026-12-30-ouro-2.6b-lcsh-dflash2

独立预算 1/10。2026-12-30 13:09 +08，CPU 准备中。基线 SGLang loopspec-test 8001d41d0239c5915b8d36b7dae5e82c4fa1be3f，SpecForge test 80b4ffba152e52a64443240e8a666548e28dffb5。无正式分支授权。使用用户最终指定的路径 B，从 Stage 1 step-0013961 开始。设计稿中的 Stage 2 起点与混合日程不适用。

## 1/10 改动前六项计划

1. 目的。冻结 Ouro R4、48 层、norm 前五个 tap [1,12,23,34,45]。用共享 fc/hidden_norm/context_kv 匹配真实 LCSH 条件尾部，保持现有 Pure、V1、V3 和 checkpoint 参数集合，验证是否减少无目标支持的提议。
2. 步骤。经 X5 在独立目录以 CPU 复核只读 TokenCache、prompt、实际采样来源和完整断点，建立不可写权重副本。先按样本与 epoch 抽 anchor、h/W，再取 R4 和同位 h−1 个浅层特征。按 22/2/25/51 和 W8/W7 60/40 起步，八槽前向后移到相对尾槽，复用 K16、rank256、γ7 和现有 selector。准备探针、GPU 等价、等成本 Pilot、双阶段训练、发布、同卡验收和等待命令。先测共享投影，不添加 shallow_fc 或 B1。
3. 范围。SpecForge test 的 algorithms/objectives/{inputs,lcsh,protocols/dflash2,execution}.py、modeling/draft/layers/attention/masks.py、必要的 batch 接口与 tests。SGLang 仅本目录的审计、采集、探针、训练、门禁、评测、接续脚本及记录。独立 /homes/ruoxi07/repo/{SpecForge-ouro-lcsh-test,sglang-20261230-ouro-lcsh}，任务根 /homes/ruoxi07/experiments/loopspec/2026-12-30-ouro-2.6b-lcsh-dflash2。禁止改 runtime、保护模型或 VarLoop 的固定检出和进程。
4. 标准。Gate 0 给出两个原始集合实际重复率和校验摘要，单列受污染与独立验证口径。Gate 1 全 h/W、saved/live/reset、首尾监督、严格 SWA2048、越界、隔离、ADT、Pure h1/W8 损失与梯度回归。探针用相同前缀与真实头，d0 对真实 tail ADT 差≤0.02 时优先 d0，否则 replay。Gate 2A/2B 通过后 C0–C3 各 256 步同 16384 条，比较 1e-4/3e-4，纯路径退化时停止扩训并审查 B1。3A 893469×1、13961 步，3B 100000×3、4689 步，GBS64、5% warmup、后段 cosine 到零、W&B online、只读种子和防覆盖真实重载。
5. 风险。原 1024 条可能已被旧训练看到，不能宣称无泄漏。饱和头部、掩码跨轮、h3 误读 P1、浅层污染、BF16 近并列、图回放、NFS 争用与跨机重复接管均须核查。VarLoop 绝对优先，当前不占用 GPU。仅在其已发布且单机配对期间允许另一整机空闲时跑先导，双机正式训练须完整 paired 成功且两机都通过实时准入。任何缺证、冲突或失败均不准跳过。
6. 验证。本地运行 ruff、git diff --check、python -B -m pytest 和 CPU 小模型前反向。按路径检查提交、push，专属 X5 转发到 A10/A11，仅独立干净检出同步并复测。CPU 审计低优先级、单进程，日志放任务根。后续在独立 tmux 验证 Stage 0A/B、真实 MixedCycleGraph 与 HybridTailGraph、恢复/热启动、16 桶、同卡八方法另加 Baseline W8，B1/2/4/8/16、固定输入 2048 与 HumanEval 164 上限 2048 分表。T1/p0.7 Sampling 检验分布、零支持、尾部贡献、零回缩和满宽图，Greedy 单列 ID 与停止边界。计时独立于详情，区分 TTFT、decode、e2e。未经实测不报收益。

## 1/10 准备结果与 2/10 修改前六项计划

- 13:09–13:12 +08。原会话句柄已失效，旧控制套接字拒绝连接。重新验证 X5 主机密钥并通过专用保活通道转发 A10、A11，X5 ruoxi 77684，A10 ruoxi07 1508，A11 ruoxi07 46273。A10 专用 tmux ol30-isolate-1 对上述两个新目录执行 git clone --single-branch --depth=1，rc=0，干净，SHA 同基线。未向原实验机器发出 GPU 查询或 GPU 任务。
- 1/10 首版 audit.py 未提交。uvx --offline ruff format rc=0，ruff check rc=1（4 项 C408、RUF059、SIM118）。运行时审计未开始，不把格式修正计作数据结果。
1. 目的。消除首版 lint，完成 1/10 同一策略的缓存/权重实测、Scheme A 和接续。保持原保护范围。
2. 步骤。用字典字面量和明确的 safetensors 键列表，核对逐行 mask、原始输出和用户键，推送单独审计提交先跑。并行实现 h/W、双轨注意力、相对尾部、真实捕获接口和分阶段门禁。
3. 范围。沿用 1/10 限定的 SpecForge objectives、masks、测试及 SGLang 本实验目录。训练和服务运行时代码不会写入其他历史目录。
4. 标准。保持 1/10 全部门槛，权重 SHA、canonical、rank 文件、两份缓存、prompt 交叠和可独立评估的子集均可复查，CPU 必须通过 Pure 梯度和逐槽 oracle。
5. 风险。safe_open 不是普通字典，不盲用自动修复。不能由 length 统计反推温度，不能让受污染样本决定 Pilot。所有 GPU 门禁仍以后续实测为准。
6. 验证。ruff、git diff --check 和 pytest，A10 低优先级 CPU 执行 audit.py，新检出仅同步两测试分支。沿用 1/10 Gate 2–5、主机隔离和所有失败停止条件。
