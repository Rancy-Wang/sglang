# Ouro LoopCache auto · 六集 2048

日期 2026-12-25，loopspec-test。新任务独立 10 轮预算，起点 0576f901de574f3533114ab03d0c02e6983a6f16。官方 LoopCache e8bb649c260dce7ece85958ce1288b131596c74e 只读。原 d10137c0ea、6945db2e 和所有模型文件保持不变。前置 Dory 同步已完成。

## 1/10 修改前六项计划

1. 修复原生 Ouro 4 圈 Greedy 的 cyclic 吞吐瓶颈，补齐官方长度规则和实测负载选择，生成独立同卡 AR 与 auto 表。
2. 先建立同卡基线。复查官方 periodic_attention、路由门及单请求和批量引擎，随后开放 optimized、按有效前缀切分、融合 trusted 与 spec、分 phase 捕获、统一 cohort。性能门禁通过后才开放正式队列。
3. 本目录测量与调度脚本、CPU 和 CUDA 测试，srt/speculative/loopcache 的 config、method_config、worker、pipeline、routing、attention，kernels/ops/attention/loopcache_attention.py 和启动参数。第 1 轮仅加测量工具，运行时保持原样。无正式分支晋升。
4. 两模型 hf_reference 四挡相对同卡 AR 的 first_diffs、stop_diffs 都为 0。optimized 保留首差审计，零回退、100% 图回放。原生 M3 逐设置至少为官方 M3 的 0.90 倍，B8、B16 和 Lin=16384 快于 M1。两模型强制 B16×2048 满载零 OOM。主表每模型 14 个整批、4 个尾批，两模型 28 单元、72 方法段。仅 AIME25、MT-Bench、HumanEval、MATH-500、MBPP、GSM8K，禁止 BBH。
5. 跨深度、拒绝分支和 padding 必须隔离。保留精确 BF16 舍入路径。避免 auto 混批拆跑、graph 池重叠、容量超标、外部争卡、错权重、短样本计时偏差。原始日志、token 和失败记录仅存 NFS。
6. 本地 Ruff、compileall、unittest、git diff --check，向 loopspec-test 推送，经 X5 在隔离检出复核 SHA、sglang.__file__、NFS 和环境。A10 1–7、A11 0–7、A12 0–7、A13 1–7，保留 A10:0、A13:0。用共享 GPU 锁、四项判空、独立进程及让卡守卫。基线使用同卡同输入，冻结 MATH-500 的模板 token 拼接成精确 512/2048/16384 长度诊断，B1 全长度，B2/4/8/16 为 2048，预热后固定生成 128，重复 3 次取中位数。官方 B1 用 runtime.generate、多行用 batching.generate_batch；原生用 HTTP SSE，分列时钟、首差和吞吐。原版 M3 不支持 optimized，按 hf_reference 记录。正式任务独立使用原模板、EOS、预热 32、2048 自然停止及相同 UUID 的 MT-Bench AR 历史。

## 现场

X5 ControlMaster 经本对话 01a26ffa-auto-X5 跳转。四机均挂载 s1-ib:/data_raid5/NFS/home，09:57 全部 30 张授权卡通过只读准入。工作目录 /homes/ruoxi07/experiments/loopspec/2026-12-25-loopcache-auto-2k。原生 Python 为 /homes/ruoxi07/experiments/loopspec/2026-12-04-ouro-dflash2-b8-full/venv/bin/python。NFS 官方仓库 /homes/ruoxi07/repo/LoopCache-official 与本地同 SHA，已有未跟踪缓存，禁写 bytecode。Ouro 1.4B 原主表使用 2026-12-13-floodgates-lcsh-matrix/assets/Ouro-1.4B-Thinking，2.6B 为 /homes/ruoxi07/models/Ouro-2.6B-Thinking。

### 1/10 执行

a6d24102af1c40b23d68a1185080582fdecfd76f。uvx --offline ruff check、python3 -m compileall -q、采集字段自检、git diff --cached --check、test_2k.py 14 项均退出 0。A10:1 GPU-148b5edb-ba34-b6a7-fbdd-17480baea43f，独立检出 /homes/ruoxi07/repo/sglang-01a26ffa-loopcache-auto-r1，已校验导入路径。diagnose.py $LOG/round1 $PIN1 1 both official opt-1 hf-3 hf-1，PID 3529323，启动 10:10，结果以原始文件及下文补记为准。不同进程顺序独占同卡，官方使用独立 Transformers 依赖搜索路径。

## 2/10 修改前六项计划

1. 消除按最大容量分配、每层重复读前缀、每步动态路由及四圈之间的 host 开销。
2. 两个 profile 共用分页寻址。精确模式保留归一化后再舍入，快速模式合并十行查询，按实际长度动态划分固定数量的 split。静态 phase 在同一图中展开四圈，保留原调度器提交。增加长度、并发及 KV 阈值和同批晋级，未验证槽不作前缀。补测环境问题沿用初始口径。
3. 只改上述原生 LoopCache 核、attention、routing、worker、pipeline、method_config、config，arg_groups/fields/spec.py 及本目录门禁脚本、单测。
4. 延续 1/10 全部验收目标。支持显式 1/2/3 和 auto，长输入阈值 8192/16384。并发阈值待同卡数据标定。
5. 保留四圈提交边界。检查图借用输出、非连续 QKV、padding 的独立 tag、分片空区间、切换时尚未提交的槽及共享图池。
6. 本地 Python CPU、Ruff、compileall 与 git diff --check。全新干净 Git 检出核对运行包。基线和新版本同卡比对，先跑 hf_reference、optimized 短验及分层核测试，再做速度、容量和正式门禁。原始输出按轮次隔离，正式表不得提前启动。

### 1/10 与 2/10 首批证据

1/10 A10:1 official 2.6B 退出 0，外部竞争记录为空。每项固定 128，3 次 decode tok/s 中位数。B16 首次分配时 allocator 输出一次重试警告，随后的 M1/M3 均有 3 份有效结果，不能据此推断原生容量已过。

| 输入 | B | 官方 M1 | 官方 M3 |
|---|---:|---:|---:|
|512|1|87.27|65.86|
|2048|1|76.34|62.24|
|16384|1|32.87|45.56|
|2048|2|79.09|79.33|
|2048|4|135.26|143.62|
|2048|8|185.67|227.05|
|2048|16|243.27|330.01|

2/10 c3087d74f0daca40a798e0d2bef9ddbee83598ce。CPU test_auto.py 4 项通过，GPU 项本地跳过，compileall、git diff --check、新脚本和 attention、routing、worker、config、核 Ruff 均退出 0。附加全文件 E9,F 对既有 Annotated 帮助文本报告 F722，剔除此类后退出 0。A10:2 的 diagnose.py r2-check 26 kernel 退出 1，test_paged_exact_and_shared 的 18432 个元素中 12 个不完全相等，最大绝对误差 0.00048828125，严格门禁未通过。A10:3/4 和 5/6 同卡 AR 对照在跑，A10:2/7 的 r2-view26/14 仅作优化诊断。

## 3/10 修改前六项计划

1. 消除 2/10 的精确核非零误差，保持正式零差门槛。
2. 不复刻浮点计算，直接调用原生 Ouro Triton 微核。按请求行定位逻辑页、按深度基址定位物理 KV，向原微核提供相邻的前缀开始与结束。继续禁止按 B×容量构造索引。检查高速实测后处理必要的调度或配置问题。
3. 仅 LoopCache attention、内核、worker、调度配置及本轮实验目录。精确微核本身和全局 Ouro 模型不改。
4. 2/10 相同核测试完全一致，补位行 0，两个 profile 逐设置与 AR、新旧版本和官方比较，保持 1/10 所有门槛。
5. 防止跨层指针偏移、非连续投影布局、mask 及精确模式受高速路径影响，避免任何提前启动。
6. CPU 和实机同一套 test_auto.py。再次按索引和 UUID 查验空卡，独立服务和锁，保留各轮日志。在门禁全部通过前仅做诊断。

附加诊断。2/10 两模型原生 M1 在 hf_reference 的 31 个短请求中已有 2 和 5 条首差，均无停位差异。此路径没有使用本轮新增 cyclic 核。为分离 GEMM 归约差异，在 3/10 新增仅限 hf_reference audit 的 --full-reduction，AR 和四挡使用相同 PyTorch cuBLASLt、BF16 禁用低精度归约及 split-K，保留原始默认结果。此控制实验不能替代常规高速模式数据，绝不写入主表或计算性能。
