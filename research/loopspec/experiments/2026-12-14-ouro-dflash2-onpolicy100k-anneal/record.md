# Ouro-2.6B / Ouro-1.4B DFlash2（block8）：10 万条 On-Policy `<think>` 续训与 Cosine 退火试验记录

## 任务与计划

- 任务代号：`2026-12-14-ouro-dflash2-onpolicy100k-anneal`
- 预算与上限：最多 `10` 轮修改＋验证（当前 `1/10`）
- 目标仓库与分支：`/Users/x.puppet/Desktop/Undergraduate/Project/LoopSpec/sglang`（`loopspec-test` 分支）；远端独立检出 `/homes/ruoxi07/repo/sglang-ouro-onpolicy100k`；远端实验根目录 `/homes/ruoxi07/experiments/loopspec/2026-12-14-ouro-dflash2-onpolicy100k-anneal`

### 六项计划

1. **修改目的**
   - 完整保留 `Ouro-2.6B-Thinking` 与 `Ouro-1.4B-Thinking` 各自的 Epoch 1 导出模型（`/homes/ruoxi07/models/Ouro-{2.6B,1.4B}-Thinking-DFlash2`）与原断点（`step-0013961`），从各自复制的 checkpoint 副本出发，分别开展 10 万条 on-policy `<think>` 轨迹生成与 3 epoch Cosine 退火续训（`3e-4 -> 0`），导出至独立 `-onpolicy100k` 目录并在同机同物理 GPU 上完成与 Epoch 1 版的配对 `<think>` 对比评测。
2. **修改步骤**
   - 阶段 A（零 GPU 准备）：新增实验目录与脚本并同步至远端，完成 CPU 合同测试、分层 10 万条提示词去泄露构建及 `Ouro-2.6B` Epoch 1 `step-0013961` 副本校验；
   - 阶段 B（不中断 Epoch 1）：持续守护 `Ouro-1.4B-Thinking` Epoch 1 训练直至 `step 13961` 完成，执行正式导出至 `/homes/ruoxi07/models/Ouro-1.4B-Thinking-DFlash2` 并复制其 `step-0013961` 副本；
   - 阶段 C（门禁＋双模型实施）：按 `Ouro-2.6B` → `Ouro-1.4B` 顺序执行 100 条生成冒烟门禁、8 卡 10 万条 `<think>` 生成与 `loss_mask` 校验、2-step 热启动与断点续训门禁、3 epoch Cosine 退火续训、独立 `-onpolicy100k` 导出以及同物理 GPU AR / Epoch 1 / OnPolicy-100k 配对对比评测。
3. **修改范围**
   - 仅新增 `research/loopspec/experiments/2026-12-14-ouro-dflash2-onpolicy100k-anneal/` 下脚本/配置/记录，以及 `1.4B` Epoch 1 完成后更新 `research/loopspec/experiments/2026-12-13-ouro-1.4b-dflash2-b8-full/record.md`。
4. **预期效果与可检验的成功标准**
   - 原 Epoch 1 模型与原 `step-0013961` SHA-256 前后 100% 不变；
   - 10 万条训练提示与 1,024 条验证提示覆盖 `math` / `code` / `reasoning` / `chat`，对 Epoch 1 val、fixture 与 GSM8K / MATH-500 / AIME25 / HumanEval / MBPP / BBH / MT-Bench 七集零泄露；
   - `TokenCache` 中每条序列 `prompt_ids[-2:] == [3, 198]`，`loss_mask` 精确覆盖 `<think>\n...<|im_end|>`；
   - 双模型完成 3 epoch（`4,689` steps，`GBS=64`，`cosine` 退火至 `0`）并导出 `-onpolicy100k` 模型；
   - 同机同物理 GPU 配对对比给出 Greedy parity、`accept length`、`accept rate %` 与吞吐/耗时变化。
5. **风险**
   - 集群与他人任务/旧评测队列共卡风险（每次启动前强制校验 GPU 占用与进程）；
   - `<think>` 长序列生成与特征捕获显存风险（门禁实测验证，必要时调低 `mem_fraction_static` 或 `batch_size=1`）；
   - 根分区磁盘余量限制（全部分流至 `/homes`）。
6. **验证计划**
   - CPU 合同单测（`test_contract.py`、`train_anneal.py --cpu-contract`、`prepare_prompts.py` 去泄露审计）；
   - 100 条生成＋缓存校验、2-step 热启动与 6-step resume 门禁；
   - W&B 在线曲线、退火终点 `lr≈0`、fail-closed 导出校验与 SGLang 同卡配对评测。

---

## 轮次记录

- 轮次：1/10
- 修改前证据与假设：`Ouro-1.4B` Epoch 1 在 `A10+A11` 正常运行（step `2858/13961`）；`SpecForge-dflash2/specforge/lr_scheduler.py` 已内置 `cosine` / `wsd`；Open-PerfectBlend 含 `source` 标签可用于分层采样；七集固定提示已存在于 `2026-12-13-floodgates-lcsh-matrix` 与缓存目录。
- 具体修改：新建 `research/loopspec/experiments/2026-12-14-ouro-dflash2-onpolicy100k-anneal/` 全套配置、提示构建/去泄露、多机生成、缓存构建、热启动退火训练、导出、配对评测与单测脚本。
- 验证结论：
  - `test_contract.py` 6/6 通过，`train_anneal.py --cpu-contract` 通过；
  - `prepare_prompts.py`（`prompts/leakage_audit.json`）完成：`105,000` train（`math=31,500, reasoning=26,250, chat=26,250, code=21,000`）+ `1,200` val（每域 300 条）；与七大评测集、Epoch 1 val、demo 与 fixture 重叠均为 `0`，100% 末尾 `<think>\n`（`[3, 198]`）；
  - `Ouro-2.6B` Epoch 1 `step-0013961` 已保护性复制至 `seed-checkpoints/ouro-2.6b/step-0013961`（`model.pt` SHA `36a485c67e889312d5c0ae849b3531617708f9511836dc896cf26d1b17abc20c`），原模型 `model.safetensors` SHA `82de99a05300009e2c8c4d2d75de1cc57d633c81d04b3c74028304b7db44d49e` 完好未改。

---

- 轮次：2/10
- 修改前证据与假设：`Ouro-1.4B` Epoch 1 已于 `A10+A11` 完成并正式导出；`A11` GPUs `0–7` 全部释放（仅剩 `ruoxi07` 常驻 `retriever.py` 占 `2.1–2.4 GiB / 0%`），`A10` GPUs `0–3` 空闲（`0 MiB / 0%`）。
- 具体修改：`run_gen.sh`、`run_train.sh` 与 `eval_compare.py` 放开 `A11` 全 8 卡（0–7）的 `retriever.py` 白名单限制（仍严拒一切外部进程）；并复制 `Ouro-1.4B` `step-0013961` 种子副本。
- 验证结论：`abaf535fa` 远端同步并完成 `1.4B` `step-0013961` 复制校验（`model_file_sha256=16f41eb8c74b204c3810a73c67f96b3ef2c0bc42c8491bcd03fca8924ecc7185`）；Gate 0 启动时 `str.splitlines()` 将 JSON 字符串内 `\u2028/\u2029` 误拆行导致 `JSONDecodeError`（exit 1）。

---

- 轮次：3/10
- 修改前证据与假设：Gate 0 报错 `json.decoder.JSONDecodeError: Unterminated string starting at: line 1 column 196`，原因系 `read_text().splitlines()` 对 Unicode 行分隔符拆行。
- 具体修改：将 `generate_onpolicy.py`、`build_onpolicy_cache.py`、`prepare_prompts.py`、`eval_compare.py`、`wandb_tracking.py` 中所有 JSONL 读取改为按 `\n` 逐行流式读取（`with path.open(encoding='utf-8')`）。
- 验证结论：
  - 提交 `8824bce47` 同步后，按用户要求释放 `A10` GPUs 0–3（`0 MiB`）并将全部生成/训练/评测收敛至 **`A11` 全 8 卡**；
  - `A11` GPU 0（`ouro-2.6b`）与 GPU 1（`ouro-1.4b`）Gate 0（100 train + 32 val）全部 exit `0`：
    - `Ouro-2.6B`：`100/100` 清洁无丢弃，`close_think_ratio=0.85`（train）/ `0.8333`（val），`eos_ratio=0.80` / `0.8333`，`mean_total_tokens=1739.7`，`max=4002`；因 `mem_fraction_static=0.78` 留空 16.5 GiB 导致 8 次 KV 回收，均速 `301.64 tok/s`（`507.05 s`，含末尾 3 条 3072 长尾抽空）；
    - `Ouro-1.4B`：`100/100` 清洁无丢弃，`close_think_ratio=0.825`（train）/ `0.875`（val），`eos_ratio=0.7875` / `0.8333`，`mean_total_tokens=1771.6`，`max=4042`；0 次 KV 回收，均速 `594.09 tok/s`（`261.18 s`）。

---

- 轮次：4/10
- 修改前证据与假设：`Ouro-2.6B` 100 条冒烟在 `mem_fraction_static=0.78, concurrency=32` 触发 KV 回收使 8 卡粗估达 ~18.7h；实测仍剩 16.5 GiB 空闲显存（GPUs 1–7 扣除 `retriever.py` 2.4 GiB 仍余 ~14 GiB）。
- 具体修改：`run_gen.sh` 将 `A11` 的 `mem_fraction_static` 提升至 `0.85`；`generate_onpolicy.py` 将日志/进度刷新步距从 `100` 改为 `25` 条；正式全量生成按 `ouro-2.6b`（`--concurrency 26`）→ `ouro-1.4b`（`--concurrency 56`）先后独占 `A11` 全 8 卡执行，不触碰 `A10`/`A12`/`A13`。
- 验证结论：
  - **`Ouro-2.6B` 10 万条 on-policy `<think>` 生成与缓存（`datasets/ouro-2.6b-onpolicy100k`）已完成**：
    - `train`：精确 `100,000` 条（`173,614,604` tokens，`mean=1,736.15, p95=3,293, max=5,096`），`close_think_ratio=0.8442`，`eos_ratio=0.8047`，`drop_tail_repetition=263`；域分布 `math=30,004 / reasoning=25,142 / chat=24,969 / code=19,885`；
    - `val`：精确 `1,024` 条（`1,815,982` tokens，`mean=1,773.42`），`close_think_ratio=0.8369`，`eos_ratio=0.7881`；
  - **Gate 4a & 4b（`A11` 8 卡 `127.0.0.1`）全部通过**：`r4-26b-smoke-s2`（exit `0`，`init-check.json` 校验 `seed_step=13961` 权重 SHA `5d88b098db4c722e74ae593ee33777ee69191c77586fd49f4a220a28341b0451` 精确一致）与 `r4-26b-smoke-s6`（exit `0`，`resume-check.json` `passed=true`，steps 3–6 Cosine warmup LR `5.13e-6 -> 8.97e-6`）；正式门禁 `evidence/ouro-2.6b-onpolicy100k-gates.json` 已落盘；
  - **`Ouro-2.6B` 3 epoch Cosine 退火正式续训已于持久 `tmux` 启动**：
    - 会话：`ouro-2_6b-anneal-a11`（`A11` GPUs `0–7`，run_name `ouro-2_6b-onpolicy100k-cosine-e3`，`4,689` steps，`GBS=64`，`lr=3e-4 -> 0`，5% warmup）；
    - **Step-0 双验证基线**：
      - `validation-legacy-step-0.json`（1,232 条原验证集）：`acc=47.565%`、`accepted_draft_tokens=2.8218`、`ce_loss=2.3972`、`loss=3.0031`（与 Epoch 1 `step-13961` 逐位一致，证明种子权重加载精确）；
      - `validation-step-0.json`（1,024 条 on-policy `<think>` 验证集）：`acc=41.855%`、`accepted_draft_tokens=2.4252`、`ce_loss=2.7189`、`loss=3.4488`；
    - 实测进度（截至 `step 13 / 4689`）：`lr=1.795e-5`、`loss=3.2332`、`ce_loss=2.5178`、`acc=43.93%`；热态 steps 2–13 均步耗时 **`10.581 s/step`**（预估总耗时约 **`13.74 h`**），每卡显存 `33.5–34.3 GiB / 81.9 GiB`；
    - W&B 在线运行：`https://forge.coreweave.com/wandb/529513043-tsinghua-university/ouro-2.6b-thinking-dflash2/runs/f0cd41cb`（`wandb_run_id=f0cd41cb`，`status=online`）。
  - **`Ouro-2.6B` 3 epoch Cosine 退火完成与导出验收（2026-12-16 12:09 +08）**：
    - `outcome.json`：`step=4689, consumed_samples=300000, full_epoch=true, epochs_completed=3`，总耗时 `13.149 h`，末步 `lr=0.0`，`A11` exit `0`，W&B `status=finished`（上传 `4,689` 步）；
    - 全量 `1,024` 条 on-policy `<think>` 验证进展：`step 0`（`loss=3.4488, ce=2.7189, acc=41.86%, adt=2.4252`）→ `step 1563`（`2.3759 / 1.8284 / 54.24% / 3.3737`）→ `step 3126`（`2.2836 / 1.7538 / 55.60% / 3.4804`）→ `step 4689`（**`2.2699 / 1.7419 / 55.88% / 3.4998`**，**`+14.02 pp acc, +1.075 adt`**）；原验证集 `step 4689` 为 `acc=46.08%, adt=2.7064`；
    - 独立导出 `/homes/ruoxi07/models/Ouro-2.6B-Thinking-DFlash2-onpolicy100k`（`model.safetensors` SHA `a93330778835c7962924a322a62b5f57e3a8fc0d513c5d31e4f027b9a2ca5a6c`），原模型 `/homes/ruoxi07/models/Ouro-2.6B-Thinking-DFlash2/model.safetensors` SHA `82de99a05300009e2c8c4d2d75de1cc57d633c81d04b3c74028304b7db44d49e` 完好未改；
    - **`A11` GPU 0 同卡配对 `<think>` 对比实测（`eval_compare.py`，B=1）**：
      - `smoke7_greedy`：`AR 42.68` / `Epoch 1 63.69 (len=2.681, 24.08%)` → **`OnPolicy-100k 94.90 (len=4.000, 43.28%, 2.224× AR)`**（parity：`E1 3/8` vs `OP 2/8`）；
      - `smoke7_sampling`：`AR 42.29` / `Epoch 1 61.45 (len=2.639, 23.53%)` → **`OnPolicy-100k 86.31 (len=3.682, 38.96%, 2.041× AR)`**；
      - `suite48_greedy`：`AR 42.21` / `Epoch 1 69.41 (len=3.083, 29.92%)` → **`OnPolicy-100k 105.73 (len=4.703, 53.22%, 2.505× AR)`**（parity：`E1 12/48` vs `OP 11/48`；分域：`GSM8K len 3.36→5.35 / 122.28 tok/s`、`MATH-500 3.19→4.48 / 100.05 tok/s`、`HumanEval 2.77→4.42 / 98.82 tok/s`）；
      - `suite48_sampling`：`AR 41.84` / `Epoch 1 62.18 (len=2.785, 25.65%)` → **`OnPolicy-100k 94.15 (len=4.231, 46.43%, 2.250× AR)`**。
  - **`Ouro-1.4B` 10 万条 on-policy `<think>` 生成与缓存（`datasets/ouro-1.4b-onpolicy100k`）已完成**：
    - `train`：精确 `100,000` 条（`176,098,391` tokens，`mean=1,760.98, p95=3,297, max=5,118`，`mean_supervised_tokens=1,615.84`），`close_think_ratio=0.8264`，`eos_ratio=0.793`，`drop_tail_repetition=453`；域分布 `math=30,053 / reasoning=25,103 / chat=24,985 / code=19,859`；
    - `val`：精确 `1,024` 条（`1,840,571` tokens，`mean=1,797.43, p95=3,316, max=5,073`，`mean_supervised_tokens=1,645.42`），`close_think_ratio=0.8184`，`eos_ratio=0.7852`，`drop_tail_repetition=4`；域分布 `reasoning=262 / chat=251 / math=258 / code=253`。
  - **`Ouro-1.4B` Gate 4a & 4b（`A11` 8 卡 `127.0.0.1`）全部通过**：`r4-14b-smoke-s2`（exit `0`，`init-check.json` 校验 `seed_step=13961` 权重 SHA `0c0d6d4e6b0f5989e5421594b32f4108e56dd452cd0a0b9d44119a64b95cb5a5` 精确一致）与 `r4-14b-smoke-s6`（exit `0`，`resume-check.json` `passed=true`）；正式门禁 `evidence/ouro-1.4b-onpolicy100k-gates.json` 已落盘。
  - **`Ouro-1.4B` 3 epoch Cosine 退火完成与导出验收（2026-12-17 03:27 +08，独占 `A11` GPUs `0–7`）**：
    - `tmux` 会话：`ouro-1_4b-anneal-a11`，run_name `ouro-1_4b-onpolicy100k-cosine-e3`，`4,689` steps，`GBS=64`，`lr=3e-4 -> 0`，5% warmup；
    - `outcome.json`：`step=4689, consumed_samples=300000, full_epoch=true, epochs_completed=3`，总耗时 `8.966 h`，末步 `lr=0.0`，`A11` exit `0`，W&B `https://forge.coreweave.com/wandb/529513043-tsinghua-university/ouro-1.4b-thinking-dflash2/runs/26197573`（`wandb_run_id=26197573`，`status=finished`，上传 `4,689` 步）；
    - 全量 `1,024` 条 on-policy `<think>` 验证进展：`step 0`（`loss=3.4653, ce=2.7320, acc=41.45%, adt=2.3989`）→ `step 1563`（`2.3892 / 1.8413 / 53.92% / 3.3511`）→ `step 3126`（`2.3034 / 1.7695 / 55.11% / 3.4478`）→ `step 4689`（**`2.2886 / 1.7572 / 55.42% / 3.4711`**，**`+13.97 pp acc, +1.072 adt`**）；原验证集 `1,232` 条：`step 0` 为 `loss=3.0533, ce=2.4436, acc=46.92%, adt=2.7774` → `step 4689` 为 `3.2269 / 2.5594 / 45.39% / 2.6612`；
    - 独立导出 `/homes/ruoxi07/models/Ouro-1.4B-Thinking-DFlash2-onpolicy100k`（`model.safetensors` SHA `b2be9bfeee9e8d2744b73b6797038f5fc5a56eb73e668af2c8f1752dbeaef021`，`config.json` SHA `a1b2e5270570aeb04b8c0e66afb9114d27f33c95f2dc0892381f6829828958e5`）；原模型 `/homes/ruoxi07/models/Ouro-1.4B-Thinking-DFlash2/model.safetensors` SHA `b0425e9305dcb921112d8fd8390f65a3f240c6baae26bc1ac456bc5a269b9ce2` 与 `/homes/ruoxi07/models/Ouro-2.6B-Thinking-DFlash2/model.safetensors` SHA `82de99a05300009e2c8c4d2d75de1cc57d633c81d04b3c74028304b7db44d49e` 完好未改。
  - **`Ouro-1.4B` `A11` GPU 0 同卡配对 `<think>` 对比实测（`eval_compare.py`，B=1，`GPU-7ec706d4-ff8b-5a41-ae89-0ea2488746de`，exit `0`）**：
    - `smoke7_greedy`：`AR 82.27` / `Epoch 1 113.77 (len=2.5660, 22.53%)` → **`OnPolicy-100k 176.97 (len=3.9922, 43.16%, 2.151× AR)`**（parity：`E1 1/8` vs `OP 0/8`）；
    - `smoke7_sampling`：`AR 80.87` / `Epoch 1 106.92 (len=2.4519, 20.91%)` → **`OnPolicy-100k 159.89 (len=3.6691, 38.46%, 1.977× AR)`**；
    - `suite48_greedy`：`AR 81.37` / `Epoch 1 127.58 (len=3.0285, 29.14%)` → **`OnPolicy-100k 198.71 (len=4.7250, 53.55%, 2.442× AR)`**（parity：`E1 13/48` vs `OP 8/48`；分域：`GSM8K len 3.3081→5.3967 / 230.02 tok/s`、`MATH-500 3.1838→4.5022 / 188.10 tok/s`、`HumanEval 2.6824→4.4218 / 185.23 tok/s`）；
    - `suite48_sampling`：`AR 80.00` / `Epoch 1 113.42 (len=2.7407, 25.01%)` → **`OnPolicy-100k 178.40 (len=4.3124, 47.62%, 2.230× AR)`**（分域：`GSM8K len 3.0333→4.9440 / 207.35 tok/s`、`MATH-500 2.7895→4.2341 / 174.21 tok/s`、`HumanEval 2.4738→3.9008 / 160.50 tok/s`）。
  - 汇总报告已写入 `RESULTS.md`，双模型（`Ouro-2.6B` + `Ouro-1.4B`）10 万条 `<think>` on-policy 续训与退火阶段验收完毕（轮次 4/10 达成成功标准）。
