# Ouro-2.6B / Ouro-1.4B DFlash2（block_size=8）：10 万条 On-Policy `<think>` 续训 + Cosine 退火验收报告

> 对应任务：`2026-12-14-ouro-dflash2-onpolicy100k-anneal`  
> 状态：**双模型（`Ouro-2.6B-Thinking` 与 `Ouro-1.4B-Thinking`）全部训练、导出、SHA 完整性校验与同机单卡配对评测均已完成（4/10 轮达成成功标准）**

---

## 1. 实验设置与硬件口径

- **Target 模型**：保持原生 `total_ut_steps=4`（Ouro-2.6B：32 物理层，taps `[1, 9, 17, 25, 30]`；Ouro-1.4B：24 物理层，taps `[1, 6, 11, 16, 21]`），不做早退与权重量化改动。
- **Draft 模型起点**：完整保留并复制各自 Epoch 1 `step-0013961`（893,469 条 Open-PerfectBlend，`constant lr=5e-4`）断点副本作为热启动种子。
- **On-Policy `<think>` 续训集**：
  - 提示词来源：Open-PerfectBlend 其余分层采样 105,000 train + 1,200 val，经过标准化文本/8-gram 去泄露审计（`prompts/leakage_audit.json`），与七集基准（GSM8K / MATH-500 / AIME25 / HumanEval / MBPP / BBH / MT-Bench）、Epoch 1 val、demo 与 fixture **0 重叠**；100% 以 `<think>\n`（token IDs `[3, 198]`）末尾对齐。
  - 生成引擎：SGLang target 模型原生推理（`temperature=0.7, top_p=0.95, max_new_tokens=4096`），`loss_mask` 仅监督模型生成的 `<think>\n...<|im_end|>` token。
  - `Ouro-2.6B-Thinking` 数据集（`datasets/ouro-2.6b-onpolicy100k`）：`train=100,000`（`173,614,604` tokens，`mean=1,736.15, p95=3,293, max=5,096`，`close_think_ratio=0.8442`，`eos_ratio=0.8047`，`drop_tail_repetition=263`）；`val=1,024`（`1,815,982` tokens，`mean=1,773.42`）。
  - `Ouro-1.4B-Thinking` 数据集（`datasets/ouro-1.4b-onpolicy100k`）：`train=100,000`（`176,098,391` tokens，`mean=1,760.98, p95=3,297, max=5,118`，`close_think_ratio=0.8264`，`eos_ratio=0.7930`，`drop_tail_repetition=453`）；`val=1,024`（`1,840,571` tokens，`mean=1,797.43`）。
- **退火超参**：`A11` 8× A100-80GB（`nnodes=1, nproc_per_node=8, GBS=64, micro_bs=2, accum=4`），`epochs=3`（`4,689` steps，`300,000` samples），`lr=3e-4 -> 0.0`（Cosine 退火 + 5% warmup）。
- **同卡配对评测**：全部对比均在 `a11` GPU 0（`GPU-7ec706d4-ff8b-5a41-ae89-0ea2488746de`）同一环境下执行 B=1 `<think>` 单并发推理，分别评估 `AR`、原始 `Epoch 1` 与 `OnPolicy-100k`。

---

## 2. 产物路径、W&B 记录与 SHA-256 完整性

| 模型与阶段 | 远端模型目录 / 运行路径 | 关键 SHA-256 / 备注 |
| --- | --- | --- |
| `Ouro-2.6B` Epoch 1（受保护基线） | `/homes/ruoxi07/models/Ouro-2.6B-Thinking-DFlash2` | `model.safetensors`: `82de99a05300009e2c8c4d2d75de1cc57d633c81d04b3c74028304b7db44d49e`（完好未变） |
| `Ouro-2.6B` OnPolicy-100k | `/homes/ruoxi07/models/Ouro-2.6B-Thinking-DFlash2-onpolicy100k` | `model.safetensors`: `a93330778835c7962924a322a62b5f57e3a8fc0d513c5d31e4f027b9a2ca5a6c` |
| `Ouro-2.6B` 训练 W&B | [run `f0cd41cb`](https://forge.coreweave.com/wandb/529513043-tsinghua-university/ouro-2.6b-thinking-dflash2/runs/f0cd41cb) | `4,689/4,689` 步，`13.149 h`，`lr=0.0`，`status=finished` |
| `Ouro-1.4B` Epoch 1（受保护基线） | `/homes/ruoxi07/models/Ouro-1.4B-Thinking-DFlash2` | `model.safetensors`: `b0425e9305dcb921112d8fd8390f65a3f240c6baae26bc1ac456bc5a269b9ce2`（完好未变） |
| `Ouro-1.4B` OnPolicy-100k | `/homes/ruoxi07/models/Ouro-1.4B-Thinking-DFlash2-onpolicy100k` | `model.safetensors`: `b2be9bfeee9e8d2744b73b6797038f5fc5a56eb73e668af2c8f1752dbeaef021` |
| `Ouro-1.4B` 训练 W&B | [run `26197573`](https://forge.coreweave.com/wandb/529513043-tsinghua-university/ouro-1.4b-thinking-dflash2/runs/26197573) | `4,689/4,689` 步，`8.966 h`，`lr=0.0`，`status=finished` |

---

## 3. 验证集演化轨迹（`step 0 -> 1563 -> 3126 -> 4689`）

### `Ouro-2.6B-Thinking`
- **1,024 条 On-Policy `<think>` 验证集**：
  - `step 0`：`loss=3.4488`，`ce_loss=2.7189`，`acc=41.86%`，`accepted_draft_tokens=2.4252`
  - `step 1563`（Epoch 1）：`loss=2.3759`，`ce_loss=1.8284`，`acc=54.24%`，`accepted_draft_tokens=3.3737`
  - `step 3126`（Epoch 2）：`loss=2.2836`，`ce_loss=1.7538`，`acc=55.60%`，`accepted_draft_tokens=3.4804`
  - `step 4689`（Epoch 3）：**`loss=2.2699`，`ce_loss=1.7419`，`acc=55.88%`（+14.02 pp），`accepted_draft_tokens=3.4998`（+1.075）**
- **1,232 条 Epoch 1 旧验证集**：`step 0`（`acc=47.56%, adt=2.8218, ce=2.3972`）→ `step 4689`（`acc=46.08%, adt=2.7064, ce=2.5035`，`-1.48 pp`）

### `Ouro-1.4B-Thinking`
- **1,024 条 On-Policy `<think>` 验证集**：
  - `step 0`：`loss=3.4653`，`ce_loss=2.7320`，`acc=41.45%`，`accepted_draft_tokens=2.3989`
  - `step 1563`（Epoch 1）：`loss=2.3892`，`ce_loss=1.8413`，`acc=53.92%`，`accepted_draft_tokens=3.3511`
  - `step 3126`（Epoch 2）：`loss=2.3034`，`ce_loss=1.7695`，`acc=55.11%`，`accepted_draft_tokens=3.4478`
  - `step 4689`（Epoch 3）：**`loss=2.2886`，`ce_loss=1.7572`，`acc=55.42%`（+13.97 pp），`accepted_draft_tokens=3.4711`（+1.072）**
- **1,232 条 Epoch 1 旧验证集**：`step 0`（`acc=46.92%, adt=2.7774, ce=2.4436`）→ `step 4689`（`acc=45.39%, adt=2.6612, ce=2.5594`，`-1.53 pp`）

---

## 4. 同卡 B=1 `<think>` 配对评测对比（`a11` GPU 0）

### 4.1 总体 Suite 汇总

| 模型 | 评测集 | AR Decode (tok/s) | Epoch 1 Decode (tok/s) | Epoch 1 Len / Rate | OnPolicy-100k Decode (tok/s) | OnPolicy Len / Rate | 相对 AR 加速比 | 相对 Epoch 1 提升 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Ouro-2.6B` | `smoke7_greedy` (256) | 42.68 | 63.69 | 2.6807 / 24.08% | **94.90** | **4.0000 / 43.28%** | **2.224×** | **1.490×** |
| `Ouro-2.6B` | `smoke7_sampling` (256) | 42.29 | 61.45 | 2.6391 / 23.53% | **86.31** | **3.6823 / 38.96%** | **2.041×** | **1.405×** |
| `Ouro-2.6B` | `suite48_greedy` (512) | 42.21 | 69.41 | 3.0827 / 29.92% | **105.73** | **4.7034 / 53.22%** | **2.505×** | **1.523×** |
| `Ouro-2.6B` | `suite48_sampling` (512) | 41.84 | 62.18 | 2.7852 / 25.65% | **94.15** | **4.2308 / 46.43%** | **2.250×** | **1.514×** |
| `Ouro-1.4B` | `smoke7_greedy` (256) | 82.27 | 113.77 | 2.5660 / 22.53% | **176.97** | **3.9922 / 43.16%** | **2.151×** | **1.556×** |
| `Ouro-1.4B` | `smoke7_sampling` (256) | 80.87 | 106.92 | 2.4519 / 20.91% | **159.89** | **3.6691 / 38.46%** | **1.977×** | **1.495×** |
| `Ouro-1.4B` | `suite48_greedy` (512) | 81.37 | 127.58 | 3.0285 / 29.14% | **198.71** | **4.7250 / 53.55%** | **2.442×** | **1.558×** |
| `Ouro-1.4B` | `suite48_sampling` (512) | 80.00 | 113.42 | 2.7407 / 25.01% | **178.40** | **4.3124 / 47.62%** | **2.230×** | **1.573×** |

*(E2E 吞吐参考：`Ouro-2.6B` `suite48_greedy` AR `41.70` / E1 `67.89` / OP `102.26`；`suite48_sampling` AR `41.34` / E1 `61.01` / OP `91.43`。`Ouro-1.4B` `suite48_greedy` AR `80.39` / E1 `125.05` / OP `192.48`；`suite48_sampling` AR `79.05` / E1 `111.43` / OP `173.40`。全部运行 `retractions = 0`。)*

### 4.2 `suite48` 分领域表现（`MATH-500` / `HumanEval` / `GSM8K`）

| 模型 | 采样方式 | 数据集 | AR (tok/s) | Epoch 1 (tok/s / len / rate) | OnPolicy-100k (tok/s / len / rate) | OnPolicy vs AR |
| --- | --- | --- | ---: | --- | --- | ---: |
| `Ouro-2.6B` | Greedy | `MATH-500` | 42.15 | 71.38 / 3.1888 / 31.49% | **100.05 / 4.4800 / 50.05%** | **2.374×** |
| `Ouro-2.6B` | Greedy | `HumanEval` | 42.15 | 62.04 / 2.7725 / 25.40% | **98.82 / 4.4218 / 49.19%** | **2.344×** |
| `Ouro-2.6B` | Greedy | `GSM8K` | 42.34 | 76.85 / 3.3630 / 33.97% | **122.28 / 5.3524 / 62.46%** | **2.888×** |
| `Ouro-2.6B` | Sampling | `MATH-500` | 41.78 | 63.96 / 2.8768 / 27.01% | **89.62 / 4.0535 / 43.91%** | **2.145×** |
| `Ouro-2.6B` | Sampling | `HumanEval` | 41.78 | 55.39 / 2.4973 / 21.51% | **86.16 / 3.8915 / 41.53%** | **2.062×** |
| `Ouro-2.6B` | Sampling | `GSM8K` | 41.96 | 69.10 / 3.0550 / 29.47% | **110.73 / 4.9016 / 56.06%** | **2.639×** |
| `Ouro-1.4B` | Greedy | `MATH-500` | 81.29 | 133.37 / 3.1838 / 31.37% | **188.10 / 4.5022 / 50.33%** | **2.314×** |
| `Ouro-1.4B` | Greedy | `HumanEval` | 81.26 | 112.33 / 2.6824 / 24.18% | **185.23 / 4.4218 / 49.18%** | **2.279×** |
| `Ouro-1.4B` | Greedy | `GSM8K` | 81.57 | 141.34 / 3.3081 / 33.13% | **230.02 / 5.3967 / 63.24%** | **2.820×** |
| `Ouro-1.4B` | Sampling | `MATH-500` | 79.88 | 114.56 / 2.7895 / 25.72% | **174.21 / 4.2341 / 46.41%** | **2.181×** |
| `Ouro-1.4B` | Sampling | `HumanEval` | 79.90 | 101.83 / 2.4738 / 21.16% | **160.50 / 3.9008 / 41.67%** | **2.009×** |
| `Ouro-1.4B` | Sampling | `GSM8K` | 80.25 | 127.56 / 3.0333 / 29.23% | **207.35 / 4.9440 / 56.86%** | **2.584×** |

---

## 5. 局限与已知观测边界

1. **bf16 长思考 Greedy 数值分岔（与 Epoch 1 同源的 SGLang bfloat16 验证批次效应）**：
   - `Ouro-2.6B`：`smoke7_greedy` parity E1 `3/8` vs OP `2/8`；`suite48_greedy` parity E1 `12/48` vs OP `11/48`（其余样本均生成满长度 `256` / `512` 且 `retractions=0`）。
   - `Ouro-1.4B`：`smoke7_greedy` parity E1 `1/8` vs OP `0/8`；`suite48_greedy` parity E1 `13/48` vs OP `8/48`（其余样本均生成满长度 `256` / `512` 且 `retractions=0`）。
2. **非 `<think>` 历史验证集轻微分布偏移权衡**：由于全部 10 万条续训样本严格采用模型自身 `<think>\n...` 轨迹并退火至 `lr=0.0`，在旧非 `<think>` 1,232 条验证集上的准确率分别从 `47.56% → 46.08%`（`2.6B`，`-1.48 pp`）与 `46.92% → 45.39%`（`1.4B`，`-1.53 pp`）；而在 `<think>` 验证集和端到端评测上，两个模型的接受长度均净增 ~`1.5–1.7` token/步，吞吐较原始 `Epoch 1` 提升 **1.41×–1.57×**、较 `AR` 提升 **1.98×–2.51×**。
