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
