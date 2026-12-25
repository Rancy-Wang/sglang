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

### 3/10 初步核验

56f06ff03e627a2bb148c64ece21d30b37acdb2b，Ruff、compileall、CPU 4/4、git diff --check 均退出 0。A10:7 r3-26hf 的 kernel/server/service.log 实机 5/5 退出 0。A10:2 与 A11:7 分别重测 2.6B、1.4B 的官方 M1/M3 和高速原生 M3/M1 三次配对。另在 A11 查 B2/4/8/16 的 128/512/2048 负载拐点，r3-stress26/14 使用 MATH-500 最长的 16 条，分别为 A11:5/6，B16 预热均峰值 16。以各目录完整输出为准。

## 4/10 修改前六项计划

1. 按原生实测标定 auto，建立不覆盖 M1 或主轨的六集 2048 补测管线，严格核验上线证据。
2. 确认可选并发及总 KV 阈值，避免把装载中短暂的低并发留成串行混批。逐请求记录方法及实际 tick。检查 HF、optimized、核、双满载、速度与同卡证据后才允许建立正式 manifest。对 28 个单元原子绑定，顺序测 AR 与 auto，按段归档导出。
3. 本任务目录下的门禁、控制器、导出、单测及 LoopCache 的 method_config、worker 等必要修订。旧测量器只导入，不改文件。
4. 明确排除 BBH。28 个单元，36 个独立分段，72 个方法段，不跨卡。保留严格 0 首差、0 停位差、100% Graph、0 retraction 与逐设置速度标准。仅常规高速路径正式计时。
5. 防范过期门禁、不同 runtime、未使用的草稿残留、重复请求、MT 历史错配、NFS 竞态与外部竞争。服务退出后保留已审核的同卡进度。
6. CPU 测试覆盖矩阵、哈希、选择边界、调度、统计与门禁拒绝。远端重验新提交、同卡 A/B 及容量。环境和实际 CLI 留证。守卫与共享锁覆盖服务间隙，导出状态、计算两种 gamma 与吞吐，结果仅进 max2048/loopcache-auto-<sha>。

4/10 追加定位与调整。r3-stress26/14 各输出 32768、峰值均为 16，所有行均达到峰值，分别 57996/57996 和 59648/59648 图 tick，整批 435.742 与 648.216 tok/s，retractions=0。3/10 完整归约对照仍出现首差。1.4B B8 的第 2 条在 AR 为第一批单独 prefill，M1/2/3 则在第二批 7 条内 prefill。2.6B B16 从 AR 的 16 行变为 M2 的 160 行时仍有首差。改为仅在 hf_reference 审计中使用同一个 HTTP 批请求，固定同序同批。仅在 LoopCache hf_reference 的解码投影上将真实行分为每组 B 行，与 AR 同形，不 padding、不改 AR、不改 optimized、不使用确定性开关。仍用原 31 条、64 token、原始默认归约逐 token 复验。高速实际吞吐继续采用独立 SSE、原生融合实现。

### 4/10 运行时标定

r3-load26 与 r3-load14，A11:3/4，128 个输出，两次实测。B2、输入 512 时 M3 比 M1 慢，输入 2048 时两模型均反超。2.6B 在 B4、Lin 128 的 M1/M3 为 301.74/289.42，Lin 512 为 279.44/287.97。1.4B B4、Lin 128 为 414.30/438.67。B8 和 B16 在两种短输入均选 M3。因此单请求先按官方长度，B≥2 且累计 KV≥4096、B≥4 且 1.4B 或累计 KV≥2048、B≥8 均可整批晋级。用户提供阈值时按其并发与 KV 两个条件共同判断。一次提交确立的 M3 不降挡，记录晋级前后消耗的真实 tick。运行时先独立提交用于门禁，驱动随后独立提交并校验所用模型代码相同。
### 4/10 执行

运行时 036086449b4e8cc917f63ec78fc726b1868d28ec。diagnose.py r4-26hf/14hf 与 r4-26opt/14opt，各用 hf 或 opt 的 ar 1 2 3 auto，--grid audit --tokens 64 --natural --repeats 1，在 A10:3、4、5、6 上分别完成。每档每模型 31 个请求，hf_reference 248 对首差 0、停差 0。optimized 的 2.6B 依序首差 3/3/3/3，1.4B 为 2/3/2/4，均无停差。r4-kernel A10:7 退出 0，7 项通过。r4-switch26/14 在 A11:2/3 上 18 项符合预期。r4-stress26 在 A11:0 遇到竞争，guard 隔离，服务 -15，未使用此数据。r4-stress26-retry 与 r4-stress14 分别在 A11:4/1 满载成功，B16 各生成 32768、437.123 与 658.525 tok/s。三次取中位的同卡速度对照见后续门禁表。

驱动候选 compileall 和 git diff --check 退出 0，Ruff 检出 ISC004、C408，退出 1。本地 unittest discover -s 本目录 -p 'test*.py' 退出 1，12 项中 9 通过、1 GPU 跳过、2 错误。绑定与报告使用了 diagnose 未导出的 BASE_SHA，未发正式任务。

## 5/10 修改前六项计划

1. 修复基线提交号引用与导出，保留已测试运行时。
2. 从冻结协议直接取 BASE_SHA，修复格式问题，校验旧版同卡表和门禁细节，提交独立 driver。
3. 仅本目录 paper.py、control_auto.py、certify.py、test_paper.py 与记录，不修改运行时代码。
4. 本地测试全部通过，远端导入、绑定、哈希一致，正确区分 14 个速度设置及旧版同卡基线。门禁通过才投产 28 单元。
5. 严防新旧时钟、SHA、UUID 混淆，保留让卡日志和原始证据。严禁提交任何模型或原始请求。
6. Ruff、compileall、unittest、git diff --check，独立 checkout 确认 python/sglang 整树一致，核对各主机、按优先级启动，通过 heartbeat、GPU、service 和状态审计复核。
### 5/10 执行

独立 driver e6b19810d0156f6caaa62c37b4088c014b087c43，运行时沿用 036086449b。Ruff 修复两处 dict 样式，git diff --check 首次发现记录末尾多出空行，格式化后复查、compileall、unittest discover、git diff --check 均退出 0。11 项 CPU 通过，唯一 GPU 项另在 A10:7 实测通过。四机 Git、s1-ib NFS、sglang.__file__、28 单元清单及 python/sglang tree 4dd24f91d17e5a78dda9ed39c14e65fe456f92e0 核对均退出 0。回读 248 严格与 248 高速比较，与 4/10 一致。A11:7 的 1.4B 七项 M3 对官方最低 0.959。

10:43:11+08，A10:2 第三次 B16 时收到 SIGTERM，服务、驱动均退出，未产生退出凭证。A10:1 的旧版两模型官方 M1/M3、原生 optimized M1 和原生 hf_reference M3 都已完成，额外 hf_reference M1 只完成 2.6B。原因未证实。调度进程 3529323、3680653 和服务 PID 均消失，端口空、四项判空、dispatch 排他锁重新取得后只把两个本任务的失效 lease 与未封存的 M3 目录移至 $LOG/retired-round1-3529323 和 retired-r4-speed26-3680653，未删除数据，未发信号。10:44 后 A10/A11 在做其他训练，不能使用在跑卡。未放行主表。

## 6/10 修改前六项计划

1. 确保中断的速度样本不会被用于验收，允许保留原始证据并在另一空卡完整复验。
2. 以独立目录同卡重跑 2.6B 官方 M1/M3 与原生 optimized M1/M3。只接纳唯一完整的一套，不能按速度挑选，不能使用之前的两次重复或异卡官方结果。旧版表列全所需的四组测量，额外的 hf_reference M1 独立标注。
3. 本目录 certify.py 与 test_paper.py，必要的调度审计与记录。运行时代码不改。
4. 仍要求每项 3 次，14 项全部原门槛通过，核查输入、退出凭证、设备、运行时及图回放。严守 28 单元六集白名单。
5. 再次遇竞争由守卫让卡，监控 GPU 和控制器。旧版额外行不拼接，不影响必选的 M1/M3 对照。
6. 离线 Ruff、compileall、unittest、Git 校验，远端隔离检出，先复核同卡证据再 init，按实际空卡顺序启动。
### 6/10 实施和输入复核

driver 3f4e488f28e30d215ff88484e6269e744e4fad43。Ruff、compileall、git diff --check、unittest discover -s research/loopspec/experiments/2026-12-25-loopcache-auto-2k -p 'test*.py' 均退出 0，12 个 CPU 项通过，1 个 CUDA 项已由 r4-kernel 覆盖。新增断言拒绝半套重试、回填异卡官方对照和多份成功结果。未更改运行时。通过 X5 用 Git 快进至新检出 /homes/ruoxi07/repo/sglang-01a26ffa-loopcache-auto-r6，四机仍从 /homes/ruoxi07/repo/sglang-01a26ffa-loopcache-auto-r4/python/sglang/__init__.py 导入。A13 首次读取新检出时 NFS 未显示 paper.py，随后文件与 Git 树已可见。临时检查命令中另有一次变量未展开，重查退出 0。运行时和 driver 的 python/sglang 树完全相同。A13 CPU 按原始模型重新渲染并逐条比较六集输入、模板、停止符及配置，两个模型均通过。每种方法、每模型预计 5329 条请求，含 MT-Bench 第二轮和 4 个独立尾段。

基线 A10:1 第 1 轮 14 个同卡设置已复核。B16、输入 2048 时，2.6B 官方 M1/M3 为 243.27/330.01，原生 M1/M3 为 269.44/187.95。1.4B 官方为 465.81/609.27，原生为 415.21/315.28。原生 M1 是 optimized，原生 M3 是修改前唯一可用的 hf_reference，不能把差距全部归因于同一算法。16K 时旧原生 M3 分别只有官方的 0.119 和 0.124 倍。官方为 generate 或 generate_batch 的 decode 秒，原生为 HTTP SSE 整批时钟，均按固定 128 token、3 次中位数报告。

A12:0 GPU-5a664f81-ad65-8947-c6c2-cbb7b4b50d4e，10:46:24+08 由 PID 3006 启动 diagnose.py $LOG/r4-speed26-retry $PIN4 0 26 official opt-1 opt-3。旧 A10:2 的不完整结果不计。1.4B 在 A11:7 运行的 r3-speed14/official 和 r4-speed14 的两挡共用同一 UUID。原始证据在 $LOG 下按轮次及模型隔离。

### 6/10 门禁复核和正式启动

A10:1 原卡通过准入后，10:57 以相同参数续跑 1/10，PID 3738412 只补齐缺少的 1.4B hf_reference M1，B16 为 317.08 tok/s。baseline.csv 的 14 行、两套原生 M1 profile、旧 M3 以及官方 M1/M3 至此全部完整。A12:0 新的 2.6B 复测三项服务均正常退出，每个速度设置为 32 token 原生预热、3 次 128 token 正式计时的中位数。官方预热为 128 token，B1 使用 generate，批量使用 generate_batch。两种时钟与 1/10 相同，原生 M1/M3 均为 optimized。2.6B M3 的 B16 预热只有 13 行同时活跃，正式三次峰值均为 16。独立满载验证另见 gate-capacity.csv。

| 模型 | 输入 | B | 官方 M1 | 官方 M3 | 原生 M1 | 原生 M3 | 原生 M3 / 官方 M3 | 原生 M3 / 原生 M1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2.6B | 512 | 1 | 87.59 | 66.13 | 114.69 | 88.33 | 1.336 | 0.770 |
| 2.6B | 2048 | 1 | 76.68 | 62.51 | 95.69 | 82.39 | 1.318 | 0.861 |
| 2.6B | 16384 | 1 | 32.98 | 45.70 | 42.75 | 53.34 | 1.167 | 1.248 |
| 2.6B | 2048 | 2 | 79.29 | 80.25 | 144.66 | 147.71 | 1.841 | 1.021 |
| 2.6B | 2048 | 4 | 136.17 | 143.37 | 201.22 | 230.53 | 1.608 | 1.146 |
| 2.6B | 2048 | 8 | 186.47 | 229.31 | 232.95 | 326.37 | 1.423 | 1.401 |
| 2.6B | 2048 | 16 | 244.89 | 331.58 | 277.45 | 373.21 | 1.126 | 1.345 |
| 1.4B | 512 | 1 | 157.51 | 117.73 | 170.05 | 142.76 | 1.213 | 0.839 |
| 1.4B | 2048 | 1 | 145.86 | 119.07 | 152.31 | 138.57 | 1.164 | 0.910 |
| 1.4B | 16384 | 1 | 61.32 | 81.84 | 72.90 | 89.68 | 1.096 | 1.230 |
| 1.4B | 2048 | 2 | 133.63 | 129.13 | 204.14 | 220.11 | 1.705 | 1.078 |
| 1.4B | 2048 | 4 | 227.75 | 246.14 | 263.22 | 355.21 | 1.443 | 1.350 |
| 1.4B | 2048 | 8 | 357.94 | 409.13 | 352.36 | 504.09 | 1.232 | 1.431 |
| 1.4B | 2048 | 16 | 469.10 | 613.93 | 383.23 | 588.93 | 0.959 | 1.537 |

两模型各有 7 个设置。所有原生 M3 / 官方 M3 均超过 0.90，最低为 1.4B B16 的 0.959。B1 的短前缀 M1 更快，16K 时 M3 对原生 M1 高 23% 至 25%。2K 时拐点在 B2，2.6B 的增幅只有 2.1%，不可推断对其他硬件或所有长度都更快。卡号、完整 UUID、原始输入哈希与提交见 gate-speed.csv，选择测试 18/18 见 gate-selection.csv。

- 核与正确性审计通过。hf_reference 的 248 个对照首差和停差均为 0，26028/26028 图 tick。optimized 为 23/248 个首差，0/248 个停差，26071/26071 图 tick，按用户口径保留差异。gate-audit.csv 为逐配置汇总，NFS admission.json 保留全部短审计的不同 token、位置及长度。这些短审计不代表正式长输出一定相同。
- A11:4 与 A11:1 的独立强制满载测试均为 16×2048，生成 32768，回退 0。2.6B 整批 437.12，活跃行 448.84 tok/s，58020/58020 图 tick。1.4B 整批 658.53，活跃行 681.00 tok/s，59540/59540 图 tick。两次均无 OOM。
- A12 在 10:58:58 启动 control_auto.py init r4，退出 0。control_auto.py baseline 退出 0。四机均校验正式 manifest SHA256 为 82fcb698378bd14642e92671c5b9e346189607ede094af08dd3e2e1c264dda82。正式归档为 /homes/ruoxi07/local/lcs/data_for_paper/max2048/loopcache-auto-036086449b4e8cc917f63ec78fc726b1868d28ec/，只使用原 Track A 的六集冻结输入。旧归档和 LoopCache-official 的源码未改。
- 10:59:28 起按 A10、A11、A12、A13 顺序启动 control_auto.py control，PID 分别为 3745909、1608502、28307、3456955。10:59:54 已绑定 28 个不同 UUID，11:01:47 28 卡 92%–97% 利用率。A10 使用 2–7，当时 1 号卡在补旧版最后一项。A11 的训练计算进程释放后使用 0–2、4–7。A12 使用 0–7、A13 使用 1–7。A10:0、A13:0 始终排除。共 28 个单元，每个 UUID 顺序执行 AR 与 auto，尾段同卡另计。11:02 每单元已有正式 AR 请求返回。尚无完整配对结论。
- 入口位于独立 driver 下的 research/loopspec/experiments/2026-12-25-loopcache-auto-2k/control_auto.py，cwd 为运行时检出，PYTHONPATH 仅指向其 python/。每机 heartbeat-<host>.json 记录环境、实际 PID 和活跃分配。A10 自动刷新 status.json、matrix-status.csv、RESULTS.md，有完整方法段后开始写 main-summary.csv。原始请求置于 jobs/<单元>/<full 或 tail>/<方法>/raw/，每段 audit.json 保留首差及停位。正式 AR 及 auto 在 /generate SSE 上预热 32 个 token，正式请求最多 2048，自然 EOS [2]。先测完每段的同卡 AR 才能开始该段的 auto。
### 首批中断记录

11:02:59 A10 六个服务，11:03:09 A11 七个服务同时收到 SIGTERM，两个控制器和相关 worker 均消失，无 exit.json，日志未说明信号来源。A12 和 A13 的 15 个 worker 未受影响。A10 同时段出现新的 Raven 训练，A11 一度空闲。仅核验本任务已消失的控制器、服务与 worker PID、端口、UUID 和共享锁 owner，并成功拿到 dispatch flock 后，将失效的 owner 目录移入 incidents/{a10-3745909,a11-1608502}。无信号、无删除。两机原始 AR 通过守卫的分别为 25 和 14 个批次，每个服务另有 1 个待复核批次，待复核数据绝不计入。首次重开日志因独占模式拒绝已有文件，改用 r6-resume-control-<host>.log。11:05:00 重启 A10 控制器 3777033、A11 控制器 1633908，A10 恢复汇总，A11 原卡原绑定恢复 7 项，A10 训练卡不发任务。28/28 绑定不等于 28/28 结算。

## 7/10 修改前六项计划

1. 处理外部中断后原卡已被训练占用，其他空卡可接续的情况，保留已审核结果。
2. 对确有终止记录、原卡已出现其他计算进程且整组没有任何封存方法的尝试，确认原 worker、服务与锁均已释放。在每 GPU 调度锁和汇总锁下将未完成 AR 数据、游标及原绑定整体隔离，最后释放旧绑定。原控制器重新领空卡，完整从 AR 开始。
3. 本目录单独的运维入口和测试，不改线上 driver、运行时、manifest、任何正式完成的 point、服务日志和其他任务。
4. 仅释放满足全部条件的中断单元。A11 原卡续跑，A12/A13 不中断。原有 6 个 A10 尝试的所有文件可追溯，重派后同卡配对。旧卡的 AR 片段不参与新卡倍率。
5. 预防 PID 复用、锁竞态、移动运行中目录、NFS 暂时不可见及迁移失败。原卡空闲则保留原绑定。禁止向进程发信号，禁止删除原始文件。
6. 测试拒绝活跃设备、已有 point、完成标记、锁占用、原卡空闲与迁移回滚。新 Git 检出只执行本次运维，干跑核对后执行，复核归档、动态调度、新旧 UUID 和原控制器心跳。
### 7/10 离线结论

Ruff 和 compileall 退出 0，unittest 退出 1。macOS 的临时目录经 /var 到 /private/var 的符号链接触发 unsafe move，且本机无 Linux /proc，指定存活 PID 的测试没有按预期拒绝。两项失败，未部署。本轮期间 A11 原卡 7 个服务继续跑，A10 计算进程仍在。无正式封存件被改动。

## 8/10 修改前六项计划

1. 修复迁移验证的跨平台问题，防止缺失进程信息时判断失误。
2. 将测试临时路径解析为真实路径，引入隔离的 proc 目录 fixture，生产要求 Linux procfs 可读且本进程存在，旧 PID 必须明确不存在。保留路径一致和原有身份检查。
3. 只改 retire_partial.py、test_retire_partial.py 和记录。
4. 不放宽 7/10 的任何迁移条件。进程不确定、原卡空闲、他人锁、完成结果一律不迁。
5. 针对 PID 复用、权限、路径别名与归档中断测试，避免写入任何现有结果。
6. 同步前执行 Ruff、compileall、unittest、git diff --check。验证 dry-run 精确集合，看过日志后才执行，并复读所有保留的哈希和控制器状态。

### 8/10 执行与核查

- 运维提交 2f33abccc5d1fe15094726c1735b1c18f5f7b597。uvx --offline ruff check、compileall、git diff --check、本地 unittest discover 退出 0。17 项中 16 项通过，独占 GPU 测试本地跳过，运行时保持 4/10 版本，该测试已有实机证据。此提交与 036086449b 的 python/sglang 树都是 4dd24f91d17e5a78dda9ed39c14e65fe456f92e0。
- A10 经 Git 建立干净的 sglang-01a26ffa-loopcache-auto-r8 检出。原卡仍有计算进程。retire_partial.py 3745909 干跑和加 --apply 各退出 0，精确命中 A10 的 2、3、4、5、6、7 号卡原来的 6 个未完成尝试。隔离至 incidents/a10-3745909/attempts/，服务日志仍在原位。在 A12 重算 37/37 份 JSON 哈希相符，其中 25 份为原中断尝试中的批次。旧尝试不计入新结果。manifest.json SHA256 仍为 82fcb698378bd14642e92671c5b9e346189607ede094af08dd3e2e1c264dda82。
- 11:11:08 A11:3 GPU-5ee22192-4a69-c09b-7d2b-03ce1c64e608 重新认领 2.6B HumanEval B1，从 AR 开始。23 组运行，5 组等待空卡，四机原控制器正常。11:12 首个正式 AR 方法段 1.4B HumanEval B16 full 在 A11:4 完成，160 条 701.28 tok/s，0 回退，已启动同卡 auto。未以此单独计算倍率。

## 9/10 修改前六项计划

1. 正式长测仍在进行。定时检查环境没有当前仓库和 SSH 会话，已暂停。保证完整结算后可由原工作区独立复核轻量导出并同步至实验分支。
2. 本地只经已验证的 X5 和 A12 复用通道读取状态，完成时获取三份轻量输出、绑定和封存证据。复核版本、哈希、配对、输入、两种 γ、请求覆盖、首差停差和退回计数。只接受 28/28、36/36、72/72。全部通过后仅同步任务四个指定文件。
3. 本目录 finish.py、test_finish.py、record.md 及指定导出，不改服务、驱动、远端检出或正式归档。
4. 不完整、混用旧版、混卡、缺失尾批或封存不符均不得产生最终提交。当前快照可只读查验。完整时每个模型每种方法 5329 条请求。
5. 防止断线后重连绕过 X5、并发写入、误推其他提交和覆盖本地改动。只使用已存活的主连接，读失败不得自行直连。发布前核对分支、干净目标路径及与远端一致的父提交。
6. 本地 Ruff、compileall、unittest 覆盖完整与篡改条目和保留卡。现场只读核验后仅在原工作区运行，输出状态记录于 Git 外，最终提交前检查 diff 和完整签名。

### 9/10 本地及现场只读验证

- uvx --offline ruff check、python3 -m compileall -q、python -m unittest discover 和 git diff --check 退出 0。20 项中本地通过 19 项，独占 GPU 项本地跳过。运行时自 4/10 未改。完整模拟表可核验，损坏的印记、错卡、丢图、假 γ、错误尾批及保留卡均被拒绝。在临时本地裸库中验证指定文件提交，其他暂存项未被提交。
- finish.py 默认只读。11:16 经本对话已存活的 X5 和 A12 ControlMaster，复核身份、清单及准入文件 SHA256、23 个有效绑定、前 2 个 AR 完整方法段及导出表，退出 0。未重复建立 SSH 登录。11:16:30 四机控制器心跳距今 0 至 2 秒。A11:4 HumanEval B16 最先通过守卫的 4 个正式 auto 批次均为 M3，64 条请求合计 186228/186228 图 tick，无回退。A11:7 同模型 B8 进入 auto。
- 本机 --watch 每 300 秒读取一次 status.json，只在结算完整后读取轻量证据，完成 36 对核验后才提交。它依赖本机与既有主连接，失效时不自行重连。NFS 结算与 GPU 守卫由远端 6/10 的控制器负责，和本机连接无关。

### 首个正式单元与接续

收尾校验提交 c1390186720ce1e32c5712c5d35addf017925014。2026-12-25 11:23:27+08 核验 1/28 单元、2/36 配对段、8/72 方法段，24 个单元已有绑定，23 个执行中，4 个排队。bad=0，num_retractions=0。首份三文件快照经 A12 读取，逐条复核 CSV 与 points，验证已结算的 points 哈希和记录，未包含旧尝试。本机通过 finish.py --watch 等待最终状态，使用前缀 ~/.ssh/ls-01a26ffa-auto 的 X5 和 A12 两个主连接。控制器仍按 6/10 运行。

首个单元为 1.4B HumanEval B16，A11:4 GPU-4744fc85-f2c7-28cf-7122-b2eb49639b41。整批 160 条 AR 701.28、auto 665.90 tok/s，倍率 0.950。auto 活跃行 770.86 tok/s，γ 0.547，4γ 2.187。509348/509348 图 tick，其中 M1 为 20、M3 为 509328，10 条请求从 1 晋级到 3，结束时全部为 3。首差 160，停止差 90，首差从 0 起计范围 14 至 1718，中位 169.5。相同输入旧 M1 记录的首差和停差为 158 与 87，仅作差异数量参考。不能把长输出差异全部归因于舍入，也不能把 M3 与官方的固定长度门禁倍率当成相对 AR 的倍率。独立尾批 4 条 AR 232.46、auto 321.84 tok/s，倍率 1.384，首差 4、停差 2。

11:23:13 同卡自动接续先前 A10 中断的 1.4B HumanEval B1，全新 AR 开始。A10 仍有外部计算进程，未触碰。

## 10/10 A11 紧急交还与后续六项计划

用户于 11:31+08 要求立即交还 A11，后续本任务限定 A12 0–7 和 A13 1–7。先按现场命令核验 ruoxi07、运行时工作目录、driver 路径、PID 与所属关系，停止 A11 控制器 1633908 和 A10 控制器 3777033。向 A11 本任务八个 worker 请求中断，核实服务父子关系后终止仍在退出中的本任务服务。已核对八个服务的 exit.json、八个 worker 的退出记录和已释放的共享锁。另外以进程组、日志和 cwd 核实并收掉本任务早期容量验证残余的两个 CPU 子进程。没有向外部任务发信号。11:32:53 复核 A11 的 0–7 号卡分别为 4、4、4、4、4、4、4、1 MiB，全部 0%，compute-apps 与 pmon 均无占用。此后不再使用 A10 或 A11，所有远端操作只允许在 A12 和 A13。此前 A10 导出停止后最后的 status.json 为 3/28 单元及 16/72 方法段，含未结组的方法段。

1. 固化双机限制并在 A12 接续汇总，保留所有原始证据，不让 A11 未完绑定阻塞队列。
2. 明确区分可读的历史绑定与允许派发的两机。用 NFS 控制器独占锁、服务退出记录、owner、UUID 和无活动租约等确认停止。从 A12 将 A11 八个未结单元的部分方法、原始数据、当前游标和旧绑定整体隔离，校验哈希，最后释放绑定。A11 已结的三组及全套原始文件保留。A12/A13 自动重领后，各组在新原卡完整配对。单独在 A12 运行只导出的进程，不重启现有 15 个 worker。
3. 修改本目录 control_auto.py、paper.py、diagnose.py、test_paper.py，增加双机切换和测试，复用 finish.py。仅记录及导出同步。运行时、manifest、冻结输入、其他实验不变。
4. 新控制器和服务拒绝 A10、A11、A13:0。A11 过往合法封存可读，退出中的单元不跨卡拼接。新队列仅六集，最终口径 28/36/72 不变。A12 上汇总持续更新。
5. 关注并发读写、历史点误计与同名冲突。如仍有活动锁、旧控制器、缺失退出凭证、封存记录冲突则拒绝迁移。原尝试文件和哈希持久保留，新卡只从 AR 开始。旧的本机收尾监测进程 39484 已停止，快照更新后重新启动。
6. 本机 Ruff、compileall、unittest、git diff --check。通过 Git 在 A12 独立 driver 检出，先 dry-run 后执行，核对八个归档和三组封存、双机心跳和导出，复读 CSV、UUID、manifest、运行时树与本机只读校验。

### 10/10 离线验证

Ruff、compileall、git diff --check 退出 0。本地 unittest discover 退出 1，22 项中 20 项通过、1 项独占 GPU 跳过、1 项错误。test_exact_release 创建的临时根目录缺少 incidents 父目录，handover.transfer 的 inc.mkdir() 在无父目录时抛出 FileNotFoundError。未修改候选或断言。单独按现场条件建立空的测试 incidents 目录后运行原 Handover.test_exact_release 全部断言通过，退出 0。A12 已核实正式 incidents 目录真实存在且非符号链接，包含两次旧中断记录。新双机白名单测试通过，覆盖 32 个卡号并在准入前拒绝 A10、A11 和 A13:0。预算已满，保留上述原始单测失败记录，今后若扩预算应在测试 fixture 显式创建父目录或让迁移入口按需创建它。

### 10/10 A12 现场切换

- 5e191fc745eb470754d1ffcd7d1f8c420a494e7d 已推送。首次 A12 检出的 Git 对象借用链过长，弃用该检出，改用同 SHA 的干净 /homes/ruoxi07/repo/sglang-01a26ffa-loopcache-auto-r10a。运行时仍为 036086449b4e8cc917f63ec78fc726b1868d28ec，两个 python/sglang 树哈希均为 4dd24f91d17e5a78dda9ed39c14e65fe456f92e0，已通过工作区及 sglang.__file__ 核查。
- 使用 A12 已有 X5 通道，cwd 为 -r4，PYTHONPATH=$PWD/python，CUDA_VISIBLE_DEVICES 为空。handover.py check 与 release 均退出 0。八个退出服务均能对应先前 worker，确认无活动锁，三组已结 A11 单元完全保留。八组未结尝试放入 incidents/a11-1633908/attempts，五个部分方法段放入其同级 interrupted。A13 与 A12 复读核验 235/235 份原尝试 JSON（含 201 批原始结果）以及额外 5/5 个 point 哈希。先前的 2.6B HumanEval B16 整批 359.80 / 444.77 tok/s 属于已隔离的未结尝试，不能拼接其他卡的尾批。所有重领单元都从 AR 开始。manifest.json 仍为 82fcb698378bd14642e92671c5b9e346189607ede094af08dd3e2e1c264dda82。
- 只剩 A12 PID 28307、A13 PID 3456955 两个调度器，均未重启。A12 的 0–7 和 A13 的 1–7 共 15 个 worker 的 PID 均与各自两份设备锁匹配。旧双机心跳移入对应 incidents。A12 handover.py follow PID 316723 只负责汇总，持有两个已停用主机的调度锁，日志为 $LOG/r10a-export-only-a12.log。归档总目录沿用原任务，exporter-a12.json 与 status.json 已更新。今后禁止在 A10、A11 启动本任务任何进程。
- 11:39:01+08 快照复核退出 0。4/28 单元已封存，15 组运行，9 组排队，16/72 方法段，6/36 同卡配对段。bad=0，回退 0。522 个配对请求中首差 521，停止差异 274。历史 A11 三组继续计入已结数据。仅本机读取汇总的 finish.py --watch 在本次快照提交后按原规则重开，只经 X5 复用 A12 连接。

### 双机正式表范围复核 · 2026-12-25 11:43+08

用户最新要求全部 28 个正式单元均在 A12 的 0–7 号与 A13 的 1–7 号卡完成。包括基线、审计、速度、容量在内的任何后续任务均限定这两台机器。A10、A11 和 A13:0 禁用，不进行远端探测。沿用 10/10 的入口和测试结果，没有再改代码。本次只在 A12、A13 检查共享盘并整理历史记录。

- 5e191fc745 的 ACTIVE_CARDS 对诊断、控制器、worker、准入和服务有效。两个已在运行的旧控制器仅对本机派发。A12 的只读汇总与导出进程 316723 持有 a10.lock、a11.lock，防止旧控制器被重启。它们是互斥文件，不是占卡租约，保留。所有诊断目录的 locks 均空，含 round1、r4-speed26、r4-speed26-retry。正式目录与共享 BASE 各 15 份有效设备锁均对应双机活动 worker，未发现 A10、A11 的残留设备锁或未结绑定。未向这两台机器发出任何新命令。
- r4-speed26 旧中断尝试从未用来补拼。r4-speed26-retry 在 A12:0 GPU-5a664f81-ad65-8947-c6c2-cbb7b4b50d4e 的 official、opt-1、opt-3 三组均有同卡完成凭证，均退出 0 且无竞争，7 个设置全部通过，原生 M3 对官方最低 1.126 倍。此前在其他机器完成的基线和门禁仍按原主机记录。没有待补的中断门禁。
- 本次范围调整取代此前保留 A11 三组计入正式表的安排。11:43:25 在导出锁内将原已结算的 1.4B AIME25 B1、HumanEval B8、B16 三组移入当前归档的 incidents/a11-1633908/settled-before-a12-a13-only-20261225/。保存切换前清单、准入证据、报告与汇总。原 3 组全部签名、10 个方法段和逐批数据在 A12 与 A13 交叉复核 SHA256SUMS，173/173 相符。原始服务日志路径未变。3 组已回到同一任务队列，须在双机新卡从 AR 开始，含独立尾批，无跨卡复用。
- 11:43:53 正式快照仅有 A12、A13 的结果，已结 1/28、运行 15、排队 12，6/72 方法段，1/36 配对段，bad=0，回退 0。首个符合范围的单元是 A13:5 的 1.4B HumanEval B4，AR 257.89、auto 354.44 tok/s，1.374 倍。164 条有首差，88 条有停止差异。清单哈希未变，仍仅含 6 个数据集。对应导出及签名经 finish.py 只读复核，退出 0。
