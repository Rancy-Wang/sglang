# 2026-12-20-paper-main-2k · 五模型论文主表

## 身份与预算

用户单独立项，启动于北京时间 2026-12-21。仅在 loopspec-test 开发，基线 102af8ad19037f0a503f2b7b526d56f6c6b6c688，官方参考 41aa710ed7c9ce908cffa03597be5d1df19d7b56 只读。新预算 10 轮，当前 1/10，进行中。无正式分支晋升授权。用户指定仅经 X5 到 A12 0–7 与 A13 1–7，不访问 A10/A11，不分配 A13 GPU 0。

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
