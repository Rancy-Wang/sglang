# 三模型原生 LoopCache auto，Greedy 2048

2026-12-25，新任务独立预算 1/10。起点 `dadee94fb2241dbb4a9517c48ce514f7e48ee988`，已执行 `git pull --ff-only origin loopspec-test`，返回 0。并行窗口及本地已有无关改动均保留，按路径提交。仅开发和同步 loopspec-test，不改正式分支、权重、官方实现、Track A 或 Ouro 10/10 实验。两端只读官方版本 e8bb649c260dce7ece85958ce1288b131596c74e。

## 1/10 六项修改计划（实施前）

1. **目的**　补齐 Huginn-3.5B、Raven-Llama-3.2 与 Dory 1.0-4B 的 2K Greedy 论文主表。官方 LoopCache 支持 Ouro 和前两个 R32 模型，后两种 R32 在 tuned 下为 M1 dynamic 与 M2 cyclic，无 M3 shallow KV。Dory 是 SGLang 原生公平扩展，单独标识，不声称官方支持。保留 Ouro 036086449b 的 M1/M3 auto 行为。
2. **步骤**
   - 对照官方 config.py 和 batching/{model,dynamic,decoder}.py。RavenForCausalLM 的两模型使用 32 圈、位置键控初始化与持久 injected，稀疏 prelude 只算新 lane，adapter 拼接 hidden 和 injected，Huginn 在 post 前额外归一化。可信 pre 与投机 pre 按未发布槽位隔离，post 只允许完整深度提交，草稿读出不得污染已验证 KV。Huginn M1 为 draft_depth=4、width=9、always，M2 为 draft_depth=4、max_active=min(16,256//B)、cost、work_penalty=0.1、readout_interval=4、sparse_prelude、draft_full_layers=0、split_size=512。Raven M1 为 draft_depth=1、width=33、基于隐态变化选 16 行、patience=2，M2 为 draft_depth=4、max_active=min(8,256//B)、cost、work_penalty=0.1、readout_interval=8、sparse_prelude、draft_full_layers=0、split_size=2048、gqa_query_block=8。按 B=1/2/4/8/16 及 2048 输出实测标定 auto。
   - Dory 仅允许四圈 per_loop 和 post_kv_repeats=1，复用原生 prepare、advance 与 finish，保留 g_proj、wide_unit、nGPT alpha 和交替 MLP。共享前缀、tail、exact_trusted 和 pre/core/post 均保留逐层、逐行的 1024 滑窗或全注意力。以 depth=4、draft_depth=1、width=max_active=5 比较 M1 margin=0.125 与 always、M2 无浅层，可选 M3 消融。标定同样的 B 与长度。
   - 通过门禁的轨道可先占 13–14 卡扫表，保留 1–2 卡给另一轨道。仅经 X5 复用 A12 GPU 0–7、A13 GPU 1–7，禁用 A10、A11 和 A13 GPU 0。共享 UUID 锁、空闲复查和外部竞争退避。归档在 /homes/ruoxi07/local/lcs/data_for_paper/max2048/loopcache-auto-3models-<runtime_sha>/ 或按 raven-huginn、dory 分 SHA 隔离。
3. **范围**　python/sglang/srt/speculative/loopcache/ 的 config、method_config、worker、dynamic、pipeline、attention、routing 及必要的独立模块，kernels/ops/attention/loopcache_attention.py，srt/configs/dory.py，按需使用 recurrent_runner 和 models/{raven,dory} 现有接口，配套单测及本任务目录。不改 AR、LoopSpec、LCS/H、DFlash2 算法。
4. **成功标准**　Ouro 原有 LoopCache 回归全过。两种 R32 同卡对官方 M1/M2 速度至少 0.90×，核对发射长度和 step。三模型相对同卡 SGLang AR 短长输入参考零首差零停位差，高速口径保留误差审计。SPECVQ_REQUIRE_CUDA_GRAPH=1 时回放 100%，无 retraction。Raven/Dory B=16×2048、Huginn B=8×2048 和 B=4 尾批合规，42/42 单元可追溯。
5. **风险**　防 pre/post、depth、branch、拒绝分支及 pad 行污染或泄漏，Dory 超 1024 滑窗静默错误，Huginn 80GB 容量不足，另一个窗口并发提交。锁定实际运行 SHA、设备和输入，容量不足不降并发或截断。
6. **验证**　运行 ruff、compileall、LoopCache 原单测及新单测。只通过本地提交推送和 NFS 独立干净 Git 检出核对 HEAD、sglang.__file__、环境和冻结输入。GPU 对照短 prompt、1200–2048 长 prompt、图回放、吞吐、正确性、KV 隔离和满载。通过后在每一 UUID 上依次执行 AR 和 auto。只运行 AIME25、MT-Bench、HumanEval、MATH-500、MBPP、GSM8K，完全排除 BBH。两种多批集 B=1/2/4/8/16，B=8/16 独立 tail B=4，其余 B=1。采用 Track A prompt、chat template、stop ids、HTTP SSE、32 token 预热，Greedy T=0、k=1、p=1、正式 2048，MT-Bench 第二轮沿用同卡 AR 第一轮历史，Huginn 第二轮预算 min(2048,max(1,4096-prompt_len-16))，B=16 full AR 不可容纳则标 capacity，保留 tail。每模型 14 单元，导出同卡主表、状态、请求首差与停位、prefill/decode/E2E 耗时和 token、whole/live 吞吐、倍率、loopcache_method、m1/m2/m3_steps、gamma_per_tick、depth_equivalent_gamma（32 或 4 倍）、num_retractions。保留证据以合入论文表。

## 现场核验

20:56 +08，经 X5 核对 A12 0–7 显存 0 MiB、A13 1–7 为 9–13 MiB，全部 0% 且无 compute app，pmon 空。两机同一 NFS s1-ib:/data_raid5/NFS/home，Track A 清单 d10137c0ea0ea5743f51e4e85d2ecda45e2b0571 可读。正式派工前需重新核实。实验日志 /homes/ruoxi07/experiments/loopspec/2026-12-25-loopcache-auto-3models-2k/。
