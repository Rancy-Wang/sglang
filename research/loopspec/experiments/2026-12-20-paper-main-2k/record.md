# 2026-12-20-paper-main-2k · 五模型论文主表

## 身份与预算

用户单独立项，启动于北京时间 2026-12-21。仅在 loopspec-test 开发，基线 102af8ad19037f0a503f2b7b526d56f6c6b6c688，官方参考 41aa710ed7c9ce908cffa03597be5d1df19d7b56 只读。已用 8/10，正式测试进行中。无正式分支晋升授权。初始范围为 A12 0–7 与 A13 1–7，2026-12-24 追加 A10 1–7 与 A11 0–7，均经 X5。A10:0、A13:0 排除。

## 修改前六项计划 · 1/10

1. **目的**　把正式输出上限独立设为 2048。原 Dory 评测默认上下文 4096、KV 32768，旧主表按 128 校验，不能沿用这两个限制。五模型均排除 Floodgates。只测两款 Ouro 的 onpolicy100k DFlash2 与 LCSH。
2. **步骤**　复核现有 bench、prompts、Dory serve/devices/paper_jobs、sampling_guard，固化输入、模板、EOS 和权重摘要。识别并退出自有空闲旧主表监控，执行独立实机门禁，再启动两机常驻控制器。按 AIME25、MT-Bench、HumanEval、MATH-500、MBPP、GSM8K 优先派工，前六集全量处理后才允许 BBH，每模型每模式 BBH 固定 16 片。
3. **范围**　仅新目录的 matrix2k.py、measure2k.py、campaign2k.py、test_2k.py、记录及辅助运维脚本。复用已有高速 BF16 实现与 HTTP SSE 计时，不改引擎、官方仓库、原权重或既有 128 归档。新 NFS 根 /homes/ruoxi07/local/lcs/data_for_paper/max2048/<完整提交>/。
4. **成功标准**　五模型 150 逻辑组、190 段、722 方法段。7 数据集全量共 449920 个方法请求。AR 与候选逐请求绑定同一 host、UUID、输入、预算和停止规则，MT 第二轮只取同组 AR 首轮历史。B8/16 余 4 条单独统计。预热 32 忽略 EOS，正式 T=0/k=1/p=1 与 T=1/k=-1/p=.7，常规高速，零 retraction。记录 whole/live 吞吐、accept_length、三段耗时与计数、Greedy 首差和停止统计。BBH 仅完整覆盖 6511 后按总 token / 总 decode 秒合并。
5. **风险**　Huginn 4096 只为 MT 第二轮按原公式缩容，高并发触顶保留 OOM/容量失败。Dory 强制 4 圈 per_loop 并扩大 KV。Raven 保留既有已验证 tokenizer 修正。防止 NFS 重复领取、部分发布、跨卡拼接和孤儿进程误伤。四项判空和进程守卫，竞争只释放自有服务。
6. **验证**　运行 ruff check、compileall、unittest、git diff --check。Git push/pull 后在 A12/A13 核对 SHA、sglang.__file__、输入和草稿 SHA。实测 Ouro-2.6B B16 LCSH 长输出及两模型两种草稿服务，检查实际并发和回退。验收后启动控制器，首批核验 GPU、服务日志和请求落盘。启动快照不代表全部完成。

## 现场与候选 1/10

- X5 持久通道转发至 ruoxi07@a12.mit.edu、ruoxi07@a13.mit.edu。首查 UTC 2026-12-20 16:00:59，A12 0–7 为 0–4 MiB，A13 1–7 为 9–11 MiB，利用率均为零，compute-apps 与 pmon 空。两机同挂 s1-ib:/data_raid5/NFS/home，余约 4.7 TiB。启动前逐卡重新核查。
- 预定独立检出 /homes/ruoxi07/repo/sglang-01a26ffa-max2048，环境 /homes/ruoxi07/experiments/loopspec/2026-12-04-ouro-dflash2-b8-full/venv/bin/python。两份 onpolicy100k 导出 manifest 均为 step 4689，正式启动需复算文件 SHA。
- 修改前已确认旧配置的 Dory 默认 n_recurrent_loops=2，Raven 无 chat template 且 config EOS 指向普通词。按 SGLang 原生修正和已验输入契约记录这两处差异。

### 1/10 验证与 2/10 修改前计划

1/10 本地未提交草案。ruff 0.17.8 check --isolated 退出 1（导入顺序、字典风格等），compileall 和 git diff --check 退出 0，unittest 退出 1，6/7 通过。双草稿测试在模拟 Path.home 之前拼接了本地路径，触发 launch 的目标校验。尚未执行远端实验。

2/10 目标为恢复准确的路径模拟并通过离线检查。步骤为修复测试夹具、整理导入和格式、再核查 CLI。范围仅新目录五个脚本。标准为原七项测试和 ruff、compileall、diff 均通过，线上门禁不变。风险是导入顺序需在旧模块前设置数据路径。按前述命令离线验证，再 commit、push、pull 并执行清理及实机检查。

### 2/10 验证与 3/10 修改前计划

2/10 候选 543fa59d722576acb0a0f0649b8b87ec79ee0f74，本机、origin、A12/A13 共享独立检出一致。ruff、compileall、diff --check、本机与两机 unittest（7/7）均退出 0。首次纯 CPU 导入提示当前 shell 未设置 CUDA 13 兼容库，已按原实验环境恢复 CUDA_HOME、LD_LIBRARY_PATH、PATH（tp2-20261106/environment），不改系统。retire2k.py 只读预检两机均退出 1。已核准的 finish_watch 没有 --cycles 参数，安全检查拒绝，未发信号。准备日志保留在 max2048/543fa59d722576acb0a0f0649b8b87ec79ee0f74/prepare.log。

3/10 仅修正 retire2k.py 的旧 dispatch 白名单。采用现场三条完整 argv 匹配，再次分开执行只读和 --execute。保留 PID、启动时间、用户、日志、工作目录、子进程和 pidfd 复核，目标为仅退出空闲历史主表守护和确证孤儿。风险为查卡瞬间有短命子进程，等到无子进程才发 TERM。复跑离线验证及 A12/A13 同提交准备与门禁，保持 2048 正式协议不变。

### 3/10 验证与 4/10 修改前计划

3/10 f949b788089a6f4b236688ac2eede97bde4aaf7a 已同步，离线与远端单测全过。A13 预检退出 0，A12 预检退出 1，未发信号。孤儿 PID 183173 的进程标题由 setproctitle 覆写，psutil 返回首项和尾部空字符串。只读核查 /proc/183173/cmdline 去除 NUL 后只有 sglang::detokenizer，PPID=1，SID=PGID=182531，原 leader 已不存在，stdout 精确指向 f4df24412 的 Ouro-2.6B HumanEval B8 Sampling AR server-1797228144077283968.log。A13 另有 17 个属于 530b7fcad 的 Dory 孤儿，未纳入 f4df24412 清理名单。UTC 16:11:54，A13 1–7 均出现 wenkunh 的 compute 进程，保持避让。

4/10 仅修正 retire2k.py 对这个孤儿标题的解析。先查首项，尾部只允许全空，其他身份条件全部保留。要求预检及执行两次相同且无子任务，禁止按标题批杀。复跑本地检查、双机预检与退出核对，A12 先执行 GPU 门禁，A13 等合规判空。

### 4/10 验证与 5/10 修改前计划

4/10 aafa7075edf6ce2f953426ac34c7e21ba47de01d，Git 同步、离线检查、双机 7/7 单测、输入准备、两机只读预检通过。A13 --execute 退出 0，19 个核准旧进程退出，证据在该 SHA 的 retirement/a13。A12 退出 1，未发送信号。ps 明确 PID 47241 仅有 3748915–3748922 八个 Z 状态已退出子进程，双机旧派发配对停止后父进程不会进入回收逻辑。无在跑服务。完整模板输入中 Huginn 首轮最长 1009，Dory 834，两款 Ouro 935，Raven 800。Transformers 的 Dory 正则提示需以 checkpoint 原生 tokenizer.json 实际逐条验证。

5/10 在 retire2k.py 仅把内核已标记 Z 的子进程从活跃判断中剔除，双重复核后只对父进程发 TERM；对其他状态保持等待。另在 matrix2k.py 恢复历史 Dory 输入与原始 tokenizer.json 全量比对，防范正则偏移。目标为完成 A12 核准进程退出与新门禁。风险为短时进程消失，检查异常保留重试。重跑离线、Git 同步、输入准备、A12 预检及执行、双机现场与实机验收。

### 5/10 实机与派发

- 运行提交 d10137c0ea0ea5743f51e4e85d2ecda45e2b0571。origin/loopspec-test、A12 与 A13 同一 NFS 独立检出一致。输入与两机账本根为 /homes/ruoxi07/local/lcs/data_for_paper/max2048/d10137c0ea0ea5743f51e4e85d2ecda45e2b0571/。此前各候选 SHA 目录仅保留准备与运维证据。
- 经 X5 长连接转发，远端 Python 3.12.15，sglang 0.5.22 来自 /homes/ruoxi07/repo/sglang-01a26ffa-max2048/python/sglang/__init__.py，torch 2.14.1+cu130，Triton 3.8.0，transformers 5.19.0。既有 /homes/ruoxi07/experiments/loopspec/tp2-20261106/environment 的 compat 与 cuda13/nvidia/cu13/lib 提供 CUDA 环境。未做系统更改。
- 本机 uvx --offline ruff check --isolated、python3 -m compileall -q、python3 -m unittest discover、git diff --check 均退出 0。两机 unittest 均 7/7 通过，git pull --ff-only origin loopspec-test 退出 0。控制器运行期间保留代码版本，记录提交单独导出。
- 已核准的 128-token 旧队列自有进程共 38 个。A13 的 19 个于 4/10 退出，A12 的 19 个于 5/10 退出。A12 首次执行时 PID 2873210 新起了 nvidia-smi 查询，复核拒绝，退出 1。等待查询结束后同一版本续执行退出 0，含 PID 183173。均核对快照、用户、命令、cwd、日志、进程时间和活跃子进程，pidfd 仅向对应进程发 TERM。证据分见 aafa7075edf6ce2f953426ac34c7e21ba47de01d/retirement/a13 和本版 retirement/a12。未清理 530b7fcad 的独立 Dory 孤儿，未动其他作业或 tmux。
- campaign2k.py prepare 完成，五个模型各 7 集。两机 manifest.json SHA-256 均为 6e674f1d03f7856617260345d817f05861980ba53bd0d3f9af69fc3601f95c1d。Dory 原生 tokenizer.json 逐条校验通过。Ouro-1.4B 旧只读模型资产与 /homes/ruoxi07/models/Ouro-1.4B-Thinking 的权重、配置、tokenizer 及其配置逐文件校验相同。两款 onpolicy100k 的目标、DFlash2DraftModel 架构、step、权重 SHA 和清单匹配。Pure 使用原生 DFLASH worker 加载 DFlash2DraftModel，LCSH 使用 LCSH 与 --lcs-draft-variant dflash2。
- A12 0–7 各运行 measure2k.py gate i i，全部生成 pass.json。完整实测见 launch-gates.csv 与 gates/0–7。第 0、1 项分别在 GPU 0/1 用 MATH-500 输入最长的 16 条进行压力验证，预热 32 后单独忽略 EOS。两次均输出 32768 个 token、峰值 16 个活动请求，零回退。Greedy 整批 1270.09 tok/s，Sampling 1073.11 tok/s。其余 6 项是 48 token 以内的功能检查。Dory 实际载入 507 个张量，KV 分配 65536，context 8192。门禁均不计入主表，无跨卡倍率。
- UTC 2026-12-20 16:18:29 左右，通过两机各自会话 nohup 启动 campaign2k.py control。PID 为 A12 3779049 与 A13 2387828。首批 A12 按 0/1、2/3、4/5、6/7 依次绑定 Ouro-2.6B、Ouro-1.4B、Huginn、Raven 的 AIME25 B1 Greedy/Sampling。A13 1–7 有外部进程，自动候补。主控约每 6 秒加实际探测时间复查未分配卡，运行中的服务由 sampling_guard 持续查竞争。无其它主机参与。

### 首批确认与结论

- 北京时间 2026-12-21 00:22，A12 8 张卡均有本次原生 AR 服务，已核对 preflight、命令、监听者、warm.json 和正式进度。利用率 92%–99%。8 个进程各返回至少 1 个正式请求。对快照中已由守卫发布的 27 个请求逐条复核模型、UUID、输入、参数、token、停止、retraction 和请求 ID，全部通过（退出 0）。Huginn 首条 Greedy、Sampling 均已生成 2048 个 token，零回退，仍在 pending，未计入 27 条。
- A13 控制器心跳正常，候选卡均有外部计算任务，未派发。A12 与 A13 共 32 个物理方法点已绑定（包括同卡候选），未结算整组。此次交付为启动验收，完整结果以工作目录 status.json 与各 CSV 为准。未把守卫待确认输出、短验收或长压力探测当作正式组速度。后续若遇容量失败，保留 failure.json 与原服务日志，不降低并发和深度。
- 已用 5/10，运行时 d10137c0ea0ea5743f51e4e85d2ecda45e2b0571，正式分支未晋升。

## 2026-12-24 四机扩容 · 6/10 修改前六项计划

基线 f79811b8a65a4c8c8d8df17f54e817a402f5f850。用户本次明确授权 A10:1–7、A11:0–7、A12:0–7、A13:1–7。两轨分别沿用 6/10 和 4/10。
1. 目的为在不打断 A12/A13 的 15 个 worker 下扩容，避免已绑定的慢单元阻塞其他卡的 BBH。
2. 核实 A10 旧 128-token 空闲守护并用 pidfd 定点退役。先在独立 driver 检出预检，再按 A12/A13 主控热切换、导出核验、A10/A11 双轨接入的顺序部署。A10:0 全程保留，A13:0 排除，A11 仅监测并等待四项判空。
3. 涉及两个实验目录下的 matrix2k.py、campaign2k.py、protocol.py、controller.py、调度辅助及单测和记录。改为按未绑定的非 BBH 任务判断优先级，控制器识别存活的独立 worker。只改调度，不改模型、算法、测量口径、冻结检出、原始结果和 manifest。
4. 验收需两轨原 SHA、输入、目录、绑定和同卡 AR 不变。七张 A10 卡各有独立服务和 >80% 利用率，A11 避让外部作业，原卡 worker 延续，A12 导出可识别新绑定。已确认两版 python/sglang 相差 31 个文件，应在各自实际运行目录逐一比对对应提交，并单查本次 driver 增量为空。
5. 风险包括跨轨争用、父进程重启后子进程失联、NFS 锁竞争及旧导出拒绝新主机。保留 UUID 共享锁和服务让卡守卫，在派发前跨轨互斥，锁后复查实时 GPU 状态。只向核验后的旧主控 PID 发 TERM，不向进程组发信号。
6. 本地执行 ruff、compileall、unittest、git diff --check。经 X5 复用四机终端，只用 loopspec-test 推送和 Git 检出。检查 sglang.__file__、manifest SHA、用户、端口、内存、GPU、compute-apps、pmon、心跳、绑定、serving preflight 和 CSV。保持 2048 上限、原模板和停止条件、双模式、零回退与同机 UUID 配对。

### 6/10 结果及 7/10 修改前计划

- 候选在本地 f79811b8a6 基础上验证。原 A10 的 5 个 PID 及另 16 个重复实例均属 ruoxi07，12 月 15–16 日以独立 SID 启动，日志位于 f4df24412 或已 pause 的 38ef3afe0。旧表无 A10 运行点，后续 paired-20261217 为 48/48。首次同时检查时遇到短时 nvidia-smi 查询，未发信号。逐个等到查询结束并复核后，仅向 21 个核准空闲旧守护的 pidfd 发 SIGTERM，退出 0，剩余 0。身份快照见 /homes/ruoxi07/experiments/loopspec/2026-12-20-paper-main-2k/scale-20261224/idle-a10.json。
- 本地 compileall、ruff format --check、diff --check、两套 unittest 11/11 和 6/6 退出 0。仓库默认 ruff check 退出 1，测试文件有 23 个 C408，含既有写法。未部署该中间候选。
1. 清除测试代码的字典构造规范问题。
2. 逐项替换仅含命名参数的 dict 调用，格式化并审查 diff。
3. 仅限两套 test_2k.py、test_increment.py 的上述写法和记录，保留前一候选调度逻辑。
4. 要求默认检查零错误且全部 17 项仍通过，四机验收条件保持。
5. 防范误改字典键值和测试强度，不采用忽略规则。
6. 重跑全部离线命令，按上轮顺序在 X5 后四台机器实测。

### 7/10 部署与 8/10 修改前计划

- 本地、origin 与独立 driver /homes/ruoxi07/repo/sglang-2k-driver-d9bf2276ec 一致，提交 d9bf2276ec83b43c66dfc8bfc69437503f2f6bb1。默认 ruff、格式检查、compileall、diff --check 和 17 项单测退出 0。四机分别在各自冻结 cwd 以对应 PYTHONPATH 跑 11+6 单测、门禁回读和 sglang 路径检查，全部通过。未重新运行任何门禁 GPU 任务。
- 06:53 UTC 只向核验后的 A12 2741603/2917673 与 A13 211549/2727098 主控 PID 各发一次 TERM。切换前后 15 个 worker 的 PID、启动时间、绑定和 UUID 锁相同，子进程独立 SID。A12:3 在切换前已自然退出旧单元，原日志 exit 0，改由 2464568 接续。两台旧主机先启动，A12 重新导出后才启动 A10/A11。06:54:30 UTC，A10:1–7 获得 Track A 首批 7 个 BBH 分片，状态 CSV 新增 29 个绑定方法点，A11 全卡避让 siqic。06:55:43 七卡利用率为 96/92/92/92/99/98/97%，各有一个自有 sglang::scheduler。06:56:49 审计 71 条 AR 原始请求通过，含 2048 长度和自然停止，所有回退为 0。见 scale-20261224/a10-confirmed-1798095409294784108.json。
- 06:56:13 UTC，A12 Dory 主控一次捕获 unexpected or duplicate worker，跳过该轮，下一轮恢复，服务和唯一 UUID 锁正常。只读采样复现 PID 2552973 在 SID 1470398 短暂继承 runner.py 命令行，2 ms 后是 nvidia-smi 查询。没有重复推理、KeyError 或主机范围异常。
1. 消除 fork 到 exec 之间的重复检测误报，保证持续巡检。
2. 读取 ps 的 pid、sid 和完整命令。所有正式 worker 都以 start_new_session 创建，只认独立会话首进程，同时接管第一版独立 driver 启动的 worker。
3. 仅改 campaign2k.py 的进程识别、test_increment.py 和两处记录。保持资源范围、真实冲突检查、双锁、运行时及数据不变。
4. 继承命令行的子进程不重复计数，两个真实会话抢同卡仍须拒绝，切换前后核对 22 个自有 worker。
5. 风险是漏识别旧路径，部署前新旧扫描结果应与账本一致，旧 driver 保持原位，保留外部竞争让卡。
6. 默认 lint、compileall、unittest、git diff 及四机干净预检，分轨仅切换自有控制器，检查两轨心跳、实际进程与导出。

### 8/10 四机验收 · 2026-12-24 15:03 UTC+8

- 2026-12-24 的最终 driver 是 `9b124e0510a68e6580ced1d7ee7b25638e6255f4`。四机共用独立干净稀疏检出 `/homes/ruoxi07/repo/sglang-2k-driver-9b124e0510`，仅检出实验文件，不包含 python/sglang 工作树。保留第一版独立 driver，已启动的 7 个 A10 worker 仍从该目录运行。两个调度版本的 measure2k.py 与 runner.py 均未改变。
- 本地与四机经 X5 逐机执行对应实验目录的 `python -m unittest discover`，分别 11/11 和 7/7，退出 0。默认 Ruff 0.17.8 检查与格式检查、compileall、git diff --check、本次代码提交范围 `git diff --exit-code f79811b8a6..9b124e0510 -- python/sglang` 均退出 0。测试覆盖 138 个已结算、2 个绑定中的前置单元、空闲卡可领 BBH、两轨导出与真重复冲突。四机已核验 NFS、锁、环境、导入、已有门禁、GPU、端口和内存。均为 ruoxi07，使用 /homes/ruoxi07/experiments/loopspec/2026-12-04-ouro-dflash2-b8-full/venv/bin/python。
- 运行时独立锁定。分别在下表两处运行目录做 `git diff --exit-code <对应 pin>..HEAD -- python/sglang` 和相对 HEAD 的工作区差分，结果均为空，Git 状态干净。控制器和服务的 cwd、PYTHONPATH、sglang.__file__ 均以对应目录为准。没有在这两处执行 pull。两个历史提交的 python/sglang 树原有 31 个文件不同，不能用同一个 driver 的 HEAD 同时表示它们。

| 轨道 | 运行目录（/homes/ruoxi07/repo/ 下） | 运行 SHA | manifest SHA256 |
|---|---|---|---|
| Track A | sglang-01a26ffa-max2048 | `d10137c0ea0ea5743f51e4e85d2ecda45e2b0571` | `6e674f1d03f7856617260345d817f05861980ba53bd0d3f9af69fc3601f95c1d` |
| Dory | sglang-dory-dflash2-lcsh-2k-r3 | `6dbf9f2b457d942716edd130acd6fb00b0c493fc` | `cab95f42fc7590f52c2295d28a1e595964b22660a96bb569747c1faceaae3a03` |

- 两个 manifest 的内容、时间戳与目录不变。根路径 `/homes/ruoxi07/local/lcs/data_for_paper/max2048/` 下分别用完整运行 SHA 和 `dory-dflash2-lcsh-<完整运行 SHA>`。各自 control-<host>-driver-9b124e0510.log、heartbeat-<host>.json、status.json、matrix-status.csv 持续记录。driver_sha 和 runtime_sha 分列，按 UUID 先取可继承的 dispatch 文件锁，再由服务在共享 BASE/locks/<uuid> 下独占复检。控制器按 1 秒间隔循环，实际还需加上设备查询与 I/O 时间。A10/A11/A12 上限 4 MiB，A13 上限 32 MiB，均要求 0% 利用率、无计算进程且 pmon 明确空闲。A10:0 同时按索引和 UUID 排除，A13:0 按索引排除。
- 轮换预检第一次因旧日志名不匹配安全退出，未发信号。保留原快照，用确切日志名重取 before-confirmed 身份。先在 A12/A13 按轨逐个替换已核对的主控，确认新导出后再轮换 A10/A11。X5 长连接终端 16491，四机终端依次 99631、91612、63955、55542。切换证据在 `/homes/ruoxi07/experiments/loopspec/2026-12-20-paper-main-2k/scale-20261224/`，含 *-before-confirmed-9b124e0510.json、*-after-9b124e0510.json、*-audit-*.json。

| 主机 | Track A 主控 PID | Dory 主控 PID | 运行 worker | 状态 |
|---|---:|---:|---:|---|
| A10 | 2918578 | 2920582 | 7 | 1–7 号卡均为 Track A BBH。0 号保留 |
| A11 | 2707445 | 2708471 | 0 | 原 8 个 siqic 计算进程仍在，双轨轮询 |
| A12 | 2577791 | 2580369 | 8 | Track A 在 2 号卡，另外 7 卡为 Dory |
| A13 | 3295603 | 3305235 | 7 | 1–7 号均为 Dory，0 号排除 |

第二次按轨切换后 22/22 个 worker PID、启动时间、key 和 UUID 未变，逐卡核实共享锁 owner、preflight、调度器所属服务、CUDA_VISIBLE_DEVICES 和运行时。以下为 07:03:07 UTC 利用率，以及 07:03:18 复核的 A10 BBH 第 0 片各自 AR 初始记录。吞吐仅对应每卡第一条正式请求，不是整片均值。每片 406 条，后续方法复用该片同 UUID 的 AR。

| A10 | 模型及模式 | worker | scheduler | 利用率 | 已核验 AR 条数 | 首条输出 token | 首条整批 tok/s |
|---:|---|---:|---:|---:|---:|---:|---:|
|1|Ouro-2.6B Greedy|2855813|2859349|96%|36|410|46.29|
|2|Ouro-2.6B Sampling|2855814|2859776|96%|34|450|45.69|
|3|Ouro-1.4B Greedy|2855815|2860250|92%|62|250|89.20|
|4|Ouro-1.4B Sampling|2855816|2860416|92%|58|757|85.28|
|5|Huginn Greedy|2855817|2859355|99%|82|2|13.20|
|6|Huginn Sampling|2855818|2859348|99%|191|74|13.27|
|7|Raven Greedy|2855819|2859998|97%|8|2048|35.16|

- 在 A10 对 471 条 raw 用 measure2k.check 核对输入 token、摘要、绑定、HTTP SSE、停止、计时和 num_retractions=0，退出 0。见上述证据目录 a10-confirmed-1798095798449995928.json。七个服务均有 CUDA Graph 解码日志。A10:0 只读复查为 0 MiB、0%，没有绑定或锁。初始化监测曾短暂显示 1 MiB、0%，未向该卡派过作业。
- A12 导出复查退出 0。主表 status.json 包含 A10 的 7 个绑定单元，matrix-status.csv 的 29 个 A10 方法点和绑定一致。两轨总计分别 1292 和 204 个物理点，逐行核对主机、卡号、UUID、SHA 和状态数。新控制器日志无 KeyError、out-of-scope 或重复 worker。Track A 为 138/300，666 个已完成方法段，原有 4 个容量失败和 8 个缺 AR 点照实保留。160 个 BBH 片中本次接续 7 个，其他 153 个尚未绑定。Dory 为 28/60，14 个在跑、18 个排队。
- A12:2 原 dory-sampling-MATH-500-b16 的历史错误包括 A13 旧缓存带来的 bad binding 和 A12 服务换挡时的 UUID 锁冲突。逐条复核同一 A12:2 绑定下既有 full AR 与 LoopSpec 各 496 条，均通过。用现场 bindings 运行 choose 确认当前 dory-greedy-GSM8K-b1 收尾后将从 LCS 接续，原结果不重跑。
- 扩容验收通过，控制器继续运行。A11 尚未发生真实释放，验证了全忙时的避让和判空测试，未模拟抢占。仅向 loopspec-test 提交，无正式分支操作。

## 2026-12-24 取消 BBH · 9/10 修改前六项计划

1. 按 23:25 UTC+8 指令撤出所有 BBH，继续按原 GPU 和输入完成六个数据集。已先停四机八个调度进程，再让经过 PID、会话、UUID、锁、服务日志及绑定核实的 27 个 BBH worker 退出。
2. 保留完整冻结矩阵和 manifest 的逐字节校验。派发、绑定恢复、心跳、完成判定和 CSV 只看活跃单元。对已绑定、已结算及未领取的 BBH 均拒绝派发，另列排除清单。
3. 修改 matrix2k.py、campaign2k.py、test_2k.py 及共享 choose 的 LoopCache 测试断言、记录和轻量汇总。只在 loopspec-test 开发并单独检出 driver。两个 runtime、manifest、原始记录和权重不动。
4. 有效 140 单元、684 方法段，排除 160 片。只在 A12 运行控制器，本轨只跟进 2 号卡原绑定直至结算。其余机器不重启。
5. 主要风险为旧 worker 未被认出、旧 BBH 结果混入分母、重派和误伤同卡服务。核对旧 driver 路径与进程 SID、PID 启动时间、原锁、既有文件哈希及导出状态。保留历史容量和缺 AR 标记。
6. 本地执行 Ruff、compileall、unittest discover 和 git diff --check。经 X5 在 A12 新检出复查两个 pin、sglang.__file__、manifest、单测与导出，跟踪存量服务和进度。四机复查 compute-apps、pmon、利用率与锁，不做性能或算法改动。

### 9/10 验证与 10/10 修改前六项计划 · 2026-12-24 23:42 UTC+8

- 候选 `1658d87b9e9838d8319d9898f094199b3cf71e61` 从两轨移出 BBH。本地与 A12 各运行 test_2k.py 13 项、Dory test_increment.py 8 项与共用选队的 LoopCache 6 项，全部退出 0。compileall、Ruff format --check、Ruff E9/F/I 和 git diff --check 退出 0。全文件 Ruff 检查在 Dory runner.py 返回 1，逐行对比上一提交发现仍为原有 5 处 C408，调度改动未增加警告。
- 独立目录 `/homes/ruoxi07/repo/sglang-2k-driver-1658d87b9e`，仅在 A12 启动 3240823 和 3240824。23:37 首次导出分别为 139/140 和 26/28。A12:2 的 PID 3048204 于 23:40:42.653 正常结算，约 0.39 秒后旧一轮轮询仍派出 PID 3257179。它检测到已有全部分段，日志为 0 字节，退出 0，未启动服务或重跑请求。Track A 于 23:40:45 完成 140/140 后主控自行退出。该竞态和 BBH 无关。
1. 防止最后一个活跃单元在控制器读取目录与 worker 退出之间完成，造成无效子进程。
2. 在 UUID 派发锁内按原绑定直接读取结算文件，已结算则跳过；绑定不一致拒绝启动。两轨共用判定。
3. 仅改 campaign2k.py、controller.py、对应两个单测、记录与汇总。保留原绑定、两套 manifest、runtime、全部服务和采集实现。
4. 模拟在准入阶段完成的单元，启动次数为零，保留 140/28 口径、BBH 排除与原卡续跑能力。Track A 不再启动，只切换运行中的 Dory 控制器。
5. 风险为误判文件缺失、遗漏真中断、误停存量 worker。只对文件不存在允许恢复，核验进程身份、原 PID、锁与 UUID。
6. 两轨运行 Ruff、compileall、单测和 git diff --check。新 driver 通过 Git 干净检出，A12 复核测试和双轨哈希，Dory 接管后核对心跳、CSV 和四机无 BBH 重拉。

### 10/10 验收与取消 BBH 操作记录 · 2026-12-24 23:45 UTC+8

用户于 23:25 取消两轨全部 BBH 实验。经同一条 X5 持久跳板和四台主机的独立长连接操作。先按进程用户、启动时间、SID、argv、日志、主控心跳与 runtime 核验，依次对 A10、A11、A13 六个主控及 A12 两个主控发送 SIGTERM。确认原 30 个 worker 全部保持，再按 manifest 数据集、绑定、UUID、服务目录、GPU 调度进程、共享锁和进程树逐一比对。23:28:36–37 只通过 pidfd 向 27 个 BBH worker 发送 SIGINT。各自执行原服务回收与释放流程，未发进程组级别的信号。

| 主机 | 原主控 PID（主表 / Dory） | 主表撤出卡号 | Dory 撤出卡号 | 23:43 复查 |
|---|---|---|---|---|
| A10 | 2918578 / 2920582 | 1、2、3、5、6、7 | 4 | 7 卡均 0 MiB |
| A11 | 2707445 / 2708471 | 0、1、2、5、7 | 3、4、6 | 3 号 4 MiB，其余 0 MiB |
| A12 | 2577791 / 2580369 | 无 | 0、3、4、6、7 | 撤出 5 卡均 0 MiB |
| A13 | 3295603 / 3305235 | 1、2、3 | 4、5、6、7 | 1–7 号依次为 10、9、11、11、13、11、12 MiB |

- 撤出 14 个主表和 13 个 Dory 分片。两次复核 27 卡均为 0% 利用率、compute-apps 空、pmon 空闲。原有 143 个相关进程均退出，原会话无残留，ruoxi07 僵尸进程为零。UUID 租约目录自动释放，dispatch 文件无独占持有者，保留 flock 使用的常驻文件。未对驱动基线做 GPU 重置。A10:0、A13:0、其他用户进程、与本次进程树无关的旧休眠进程均未操作。
- A12:2 的 `3048204`（`GPU-70859fd0-1839-71a2-2ad4-76f495f0d055`）持续运行到全部结果写入并自然退出。跨切换由同一 PID 完成整批 LCS 和 4 行尾批的 AR、LoopSpec、LCS。整批 AR 和 LoopSpec 已由 `2974967` 在同卡完成。逐请求核验最初错误地要求所有分段来自同 PID，读取原 preflight 后按上述分段 PID、同机同卡及同输入重新核验，1,500 条全部通过，零回退。A12:1、5 的原进程与锁保留。
- Track A 已由 `1658d87b9e` 最终导出，140/140 单元结算，672 个有效方法段，4 个容量不足，8 个缺 AR。160 片 BBH 记为 excluded，含已结算的 12 片。首轮审计逐字典比较时发现方法点 CSV 对失败专用列 pid、service、time、reason 写空值，成功汇总没有这些列。按列名并集统一空值后完整核对，其余字段逐项相等。未调整正式数据。
- 收尾保护提交 `de5d92867a2ecd6ff6005c3b1ace0620ea3eee19` 在 `/homes/ruoxi07/repo/sglang-2k-driver-de5d92867a` 干净检出。新增测试在判空期间写入结算文件，确认两轨均无重复派发。对本轮 4 个 Python 文件运行 `uvx --offline ruff check`、`ruff format --check`、`python3 -m compileall -q` 与 `git diff --check` 均退出 0。本地及 A12 分目录运行 `python -m unittest discover -s <目录> -p 'test_*.py'`，Track A 14/14、Dory 9/9、LoopCache 6/6 通过。没有再启动已完成的 Track A。只在 A12 将 Dory 主控 3240824 换成 3267050。
- `git diff --exit-code 356067ca13 de5d92867a -- python/sglang` 退出 0。原 runtime 分别锁定 `d10137c0ea0ea5743f51e4e85d2ecda45e2b0571` 和 `6dbf9f2b457d942716edd130acd6fb00b0c493fc`，git status 均干净，服务包路径在各自的 python 子目录。两个 manifest 的 SHA-256 保持为 `6e674f1d03f7856617260345d817f05861980ba53bd0d3f9af69fc3601f95c1d` 和 `cab95f42fc7590f52c2295d28a1e595964b22660a96bb569747c1faceaae3a03`。基准 1,282 份 manifest、binding、settled、point 文件逐份哈希复查通过，后续 5 份仅为新结果与结算。所有 BBH 历史数据保留。
- 两轨正式目录仍为 `/homes/ruoxi07/local/lcs/data_for_paper/max2048/` 下的原运行时目录。六份轻量 CSV 与远端 SHA-256 一致。完整审计在 `/homes/ruoxi07/experiments/loopspec/2026-12-20-paper-main-2k/drop-bbh-20261224/` 下，包括四机 control-before、control-stop、inventory、stopped、postcheck、a12-baseline、a12-final-math、a12-resume-guard 和 a12-verified-export 等 JSON。[正式结果与最后一组实测](RESULTS.md)。
- 本轨 10/10 已用完。本次仅向 loopspec-test 推送。正式分支、模型权重和历史实验运行时均未改动。
