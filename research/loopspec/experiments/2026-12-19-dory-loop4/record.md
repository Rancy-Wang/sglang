# 2026-12-19 Dory Loop=4

## 身份与预算

- 任务 2026-12-19-dory-loop4，DoryForCausalLM 原生 AR、LoopSpec、LCS 和 A13 配对主表。跨阶段共 10 轮，初始 0/10。分支 loopspec-test，起点 05a6c85fe984a931eebbfc33f4b17ac64f7ec143，v0.5.22 基线 baa9befa381511cd4d56f83980951e5a45fffc6d，只读参考 loopspec 41aa710ed7c9ce908cffa03597be5d1df19d7b56。无正式分支许可。保留用户未跟踪的其他任务证据。
- 原 PTY 和 socket 均已失效，13:00 北京时间重建 X5 ruoxi PTY 71086，shell 56510，master 44525，~/.ssh/ls-01a26ffa-dory-X5。经同一 master 的 -W 通道进入 ruoxi07 的 A10 PTY 82373、A13 7837、A11 36853，控制路径同前缀、后缀为主机名，登录来源 18.25.6.221。A10 8 卡均忙。13:04 A11 八张 A100-SXM4-80GB 空闲，优先用于验收。用户指定主表仅用 A13，GPU 0 初查 610 MiB 有进程，永久排除，1–7 基线 9–11 MiB。共享 s1-ib:/data_raid5/NFS/home。原检出 /homes/ruoxi07/repo/sglang-fg-01a26ffa-gr-report 核对分支、HEAD。
- 新检出 $REPO=/homes/ruoxi07/repo/sglang-01a26ffa-dory，日志 $ROOT=/homes/ruoxi07/experiments/loopspec/2026-12-19-dory-loop4，$PY=/homes/ruoxi07/experiments/loopspec/2026-12-04-ouro-dflash2-b8-full/venv/bin/python，$PAPER=/homes/ruoxi07/local/lcs/data_for_paper。

## Phase 0 独立复核

完整阅读 docs/2026-12-19-dory-sglang-support-plan.md。以下是源码与现场文件证据，性能尚待实测。

- $M=/homes/ruoxi07/models/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16。config.json、generation_config.json、chat_template.jinja 摘要分别为 d2d086f5949598a043a00d70e2c28c45305bca7703682de3e4f990a7fd3279a4、55535fcf0e43be7b7968d51a4223182316000b2799c46d75037c23dcca2e467d、a0d00f1c12035773c95fe370ef27da2f29da3f8210be3cea5e9d19dcdd56a302。model.safetensors 实测 7950515472 字节，507 个 BF16 张量，SHA256 207483664dfef54c4c4438863260d3ba423bf3d6009b43fe84264b281e9fda23。真实字段 layer_types，全注意力出现在 6,14,…,70。16+40+16 交替物理层，16:4 GQA，维度 256。两套全维 NeoX RoPE，theta 为 10000 与 10000000。initializer_range=0.0177。默认两圈，原模板默认开启思考，generation 默认 p=0.95、k=0，EOS 2/11。实验显式改 p=0.7，k=0 只转换生成默认值。远端 Transformers 5.19.0 未注册 Dory，裸 AutoTokenizer 失败，需先注册本地配置。
- [vLLM #60149](https://github.com/vllm-project/vllm/pull/60149) 源码 876edc971507f602b18d1ec523c174a068cc02d7 对应原始权重。首轮 state=input_h，注入也执行，循环末再次归一化。每头 RoPE 后做 L2，Q 单边乘平方系数，输出 gate 前置于输出投影。suv 乘 sqrt(hidden_size)，门系数默认 hidden_size^(1/4)/std 后平方，残差率为 abs(alpha*0.05/std)，L2 的 eps 为 1e-6，词表缩放在 FP32。last_loop 的当前调用内各圈覆盖同一批新位置，旧前缀一直是上一次最终圈。整段 prefill 与分块 prefill 可能不同，验证按相同边界执行。
- [Transformers #50099](https://github.com/huggingface/transformers/pull/50099) d48a78353159d8fc8acc66505c72998a0827b191 合并层、重命名并把归一化移到 RoPE 前，不能把这套转换后的代码直接加载原始文件当作精确数值基线。[#50993](https://github.com/huggingface/transformers/pull/50993) c70289f722bf801b4dfddf613264fe41254c448a 以只读历史视图实现早期循环的语义。选择独立 PyTorch 读取原权重，按 vLLM 顺序验证。论文不作为数值或吞吐证据。
- [SGLang #50728](https://github.com/sgl-project/sglang/pull/50728) 1fcf828c88abad9fabd5a6c6c527a461b3bbfa92 仍开放，end_layer=num_kv_slots() 不适用。v0.5.22 的 cuda_graph_setup.py:78 是物理 PP 元数据的预填充检查。保留断言，实际 72 层与逻辑 KV 分开。layer_setup 的列表对齐必须略过 MLP 并同步过滤 companion，按层 ID 重排，不能向 96 再乘四。原仓库配置入口在 utils/hf_transformers/common.py 和 config.py。HF override 在构造后 setattr，派生布局动态计算。
- kv_cache_configurator 的 SWAKVPool 和 Timeline 分支互斥。使用标准全容量分页存储加逐层窗口，推测使用已有固定深度 Timeline，避免第二套淘汰映射。窗口含当前 token 共 1024，Triton extend 的距离上界为 1023，decode 使用 1024 个索引。per_loop 四圈 AR 为 8+80+8，last_loop 为 8+20+8。LoopSpec 的中间 post 需要四份。LCS 私有路径的实际入口是 SharedPagedTailAttention → private_mq_attention，原代码还限制 rows=1/9、dim=64/96。仅给 _ar_verify_row 和 _ar_verify_pair_stage1 加掩码不够，还须验证实际 GQA 前缀、私有尾部和 split 归并。

## 修改前计划

1. 目的。原生适配 Dory，验证四圈跨深度推测的正确性和实测收益。
2. 步骤。先通过 AR 全部验收，再接 LoopSpec 和 LCS，全部通过才签发主表。
3. 范围。configs/dory.py、utils/hf_transformers 配置入口、model_config.py、models/dory.py、layer_setup.py 和必要的 attention、推测调度接口、kernels/ops/attention/lcs_v2.py、本实验目录。原模型、官方仓库、LCSH 和旧归档均不改。
4. 标准。原始权重 507/507。验证 1/2/3/4 圈 × 两种缓存，短和超过 1024 的上下文含 decode，独立参考全词表 logits 记录最大绝对误差及 RMSE，BF16 容差 MaxAbs ≤ 2、RMSE ≤ 0.35，argmax 严格相同。五档 Full Decode 图实际回放与 eager 同 token。推测仅 4 圈 per_loop，拒绝 last_loop，Greedy 与同卡 AR 严格同 token 和停止，Sampling 接受/残差与统计检验 p≥0.001。验证回滚、深度、窗口与已有模型回归。
5. 风险。输入注入与 nGPT 舍入、错层、窗口边界、头维资源、拒绝回滚、图回退、显存与竞争。仅在空卡用隔离进程及保护，竞争只退出自己任务。
6. 验证。ruff、compileall、unittest、git diff --check，Git push/pull 仅 loopspec-test。单卡 native ModelRunner、独立 PyTorch、HTTP 服务、CUDA Graph 和 GPU 核测试。主表 A13 1–7，≤32 MiB、0%、无计算进程且 pmon 空，按 UUID 绑定三方法，七数据集双模式，15 整批+4 尾批共 114 方法分段，复用原口径预热、128 token，记录模板、ID、EOS、各时间、吞吐与接受计数，归档 $PAPER/<测试 SHA>/dory。

## 候选记录

### 1/10 Phase 1

修改前假设与范围见上。先实现原生 AR、配置与层元数据以及独立参考、设备保护和图/单测。推测入口等 AR 验收完成后再改。

本地 1/10 离线。ruff 默认样式初扫退出 1（含既有文件全量与 dict 语法提示）。仅新文件自动排版后 `uvx --offline ruff check --isolated --ignore SIM118`（safe_open 需要显式 keys）及全部修改文件 `--select E9,F` 退出 0，`python3 -m compileall -q`、`git diff --check` 退出 0。Transformers 5.12.1 本地 CPU `uv run --no-project --offline --with transformers python $D/test_dory.py -v` 4/4 通过。计划远端命令为 `$PY $D/test_dory.py -v` 和 `$PY -u $D/devices.py <index> <loops> <mode>`，独立目录 $ROOT/<HEAD>/phase1/<loops>-<mode>/<attempt>。

1/10 实机。e0ff3ad39658a6f775d6637ebcd217d188acc3a9，Git push/pull 0。A11 远端 4/4 CPU 退出 0，sglang.__file__=$REPO/python/sglang/__init__.py。A11 GPU 0 GPU-7ec706d4-ff8b-5a41-ae89-0ea2488746de，devices.py 0 4 per_loop 退出 1。权重加载 507/507，8192 槽位 K/V 各 1.50 GiB。B=16 捕获失败，models/dory.py:76 将带行间距的 QKV 视图合并 token 与 head。未出验收结论。

### 2/10 Phase 1

目的与步骤。只在 models/dory.py 的 DoryAttention 保留 token 维、拆分末维为 heads×dim，避免额外 contiguous 复制。逐头 L2 与由 RoPE 返回的视图必须保持布局，误合并会污染其他 token。重复第 1 轮离线和 A11 原命令，先四圈再全八配置。成功标准不变。
