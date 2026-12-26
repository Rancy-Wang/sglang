# Dory Sampling LCSH 只读诊断

新任务 2026-12-25-dory-lcsh-sampling-audit，独立预算 1/10。2026-12-26 +08 启动，开发分支 loopspec-test，起点 9e2579d90d。多窗口并行，仅提交本目录。用户明确禁止生产修改、LoopCache 改动及未经确认的优化。A10/A11、A13:0、他人进程全部排除。复用 X5 32839、A12 98700、A13 96414。A12:1 初查空闲，按物理 UUID 保护。两机 NFS 已核验。

## 1/10 六项计划

1. 目的　解释 Dory 在 Sampling 下相对 LCS 和 Pure DFlash2 的 AL 优势为何不足以换来吞吐，对照两种 Ouro，区分架构、通用成本与草稿接受行为。
2. 步骤　审计两个正式归档和冻结代码，导出按段周期表。以正式 6dbf9f2b45 运行时在同一物理 A100 重放 HumanEval 输入，采集 AR、LCS、Pure、LCSH 在两模式和两批量下的 SSE、分阶段事件、主机和请求级记录。独立测算 attention 分组及固定负载的成本。以输出日志核验历史图捕获和回放的证据边界，归纳瓶颈与建议。
3. 范围　仅本目录独立诊断脚本、报告与轻量 CSV。只读模型、正式命令、冻结输入、两个历史结果与源码。诊断进程内仅观测，禁止写入运行时检出、正式目录结果、权重或修改算法。共享锁沿用已有路径。
4. 标准　正式数据覆盖三模型 B=1/2/4/8/16 双模式。受控复测在同一 UUID 取得 32 格数据，核对输入、运行 SHA、配置、零回退、图与槽位计数。专列无法精确观测项，优化估计说明上限与假设。
5. 风险　不同归档可能同名异卡，长输出不同会改变有效活跃度。CUDA 事件和日志改变控制时延，异步区间不得重复相加。只用空闲 A12 或 A13 合规卡，持有共享锁并启用实时避让，遇竞争保留中断证据。旧采样、其他窗口的消融与本次实测分别标注。
6. 验证　本地 ruff、compileall、离线校验，Git 同步到独立驱动目录，核对固定运行时包路径。复用原生服务和 HTTP 流式接口，开 SGLANG_LCS_CYCLE_PROFILE=1、SGLANG_LCS_HOST_TIMING=1，记录实测、条件拒绝率、分阶段耗时与估算。原始日志在 /homes/ruoxi07/experiments/loopspec/2026-12-25-dory-lcsh-sampling-audit/。交付 report.md 后停止，等待优化授权。

### 1/10 本地检查与 2/10 计划

首轮初稿未部署。compileall、diff --check 为 0，ruff check 报导入顺序及字典写法（1）。A12:1 已被外部任务使用，两机暂无可用卡，未干预。
1. 目的　修正诊断脚本格式，部署到独立检出。
2. 步骤　仅格式化本目录、静态检查、核对 16 个历史启动模板。A12/A13 两端使用一个原子绑定，第一台合规卡获得所有服务，同一 UUID 顺序执行。
3. 范围　仅 collect.py、micro.py、hooks/sitecustomize.py、记录，不接触运行时代码。
4. 标准　每次从只读 6dbf9f2b45 导入。32 个设置各两批 256 输出，另做不计时的 LCSH 观测。32 token 预热，固定长度诊断与原表自然 EOS 分开。
5. 风险　事件和 Python 观测对读回有影响。独立 detail 只采中间量，不并入计时。守卫判空后按原卡续跑，无空卡则等待。
6. 验证　ruff、compileall、Git 对照、两机 collect.py check，检查 logs/exit 与统计守恒。

### 2/10 部署与 3/10 证据提取计划

abd7ef3b2b，ruff、compileall、git diff --check 均 0。双机从独立驱动 sglang-audit-01a26ffa-r2 执行 collect.py check 均退出 0。实际包为只读 sglang-dory-dflash2-lcsh-2k-r3/python/sglang/__init__.py，HEAD 6dbf9f2b45，16 个服务模板及草稿 SHA 检查通过。20:02 双端监听，单个 GPU 原子绑定，PID A12 237572，A13 155548。所有卡当前被占，未进入 GPU 计时。
1. 目的　准确还原正式 2K 自然停止条件下的活跃行周期，并区分真实图回放计数和日志采样。
2. 步骤　读取归档的主表、原始 SSE 事件、请求 ID 与服务日志，验证哈希、命令、计数、设备，重算两个周期口径与配对归属。
3. 范围　限当前目录 history.py 与报告相关 CSV。保留第 2 轮采集器，生产路径只读。
4. 标准　全三模型六集 36 个模式分段逐一覆盖，Dory 保留两个不同同卡 AR，绝不跨卡计算加速比。
5. 风险　部分服务中断重启或混入预热；只认实际原始记录中的服务和请求 ID，日志采样频率不等于图覆盖率。
6. 验证　ruff、compileall、Python 在 A12 空 CUDA 可见设备下读取 NFS，核验同一版本的本地汇总字节，汇总轻量证据。

### 3/10 检查及 4/10 执行计划

3/10 的 compileall、diff --check 为 0，ruff 检查发现 SIM905（返回 1），未部署。
1. 目的　完成正式数据全量重建。
2. 步骤　按工具建议改为等价列表字面量，同步后执行审计。
3. 范围　history.py 与记录，不碰采集器。
4. 标准　468 个归档方法段含 Dory 两套 AR，原始哈希、计数与正式 CSV 匹配。
5. 风险　保留缺失字段和异常，不猜填未记录的 verify_cycles。
6. 验证　同第 3 轮；在 A12 用 CPU 执行 history.py，输出仅在本实验日志目录。

### 4/10 执行与 5/10 诊断工具复核

ccbddffe83。ruff、compileall、diff --check、Git 同步退出 0。A12 零 GPU 的 history.py 正在读取两套正式结果。审阅 2/10 的观察钩子时发现 Greedy 无 bank.proposals 写入，不能给这条分支登记单边的 CUDA 结束事件。两机尚未取得绑定。持有 select.lock 并核实调用参数、UID、无 worker 后只停本任务两个空闲轮询器，未向其他进程发送信号。
1. 目的　避免为未执行的 Greedy 操作记入无效事件，细分目标与草稿图。
2. 步骤　结束事件需配对，记录图内实际 logits 形状，Pure 的 replay 字段缺值保留空。按真实源码行校对事件边界。
3. 范围　仅审计脚本、单测及证据导出，继续使用相同归档 runtime。
4. 标准　Greedy 无未配对事件，Sampling 提供有独立标记的额外观测，固定长度、同卡每方法两次，独立执行明细不纳入计时。
5. 风险　Tracing 日志可能放大 host 控制，另分离计时与 detail。原卡竞争后同卡续跑。
6. 验证　ruff、compileall、局部观察器测试、两机预检和原子绑定后实测，保留每条命令及日志。收集历史全量与受控阶段统计并交叉验证。

4/10 补记　history.py 扫描完成。NFS 与取回本地的 history.csv 均为 468 行，SHA256 1fec14da4ad2f4ad8965fe15a74933e463cc98d005ab45bc5c2749731832d6ae。5/10 同时在 core 内每个 phase 分别观测第一次滑窗和全局 attention 调用，含 KV 写入，不能直接当作所有层的平均。

### 5/10 预检与 6/10 只读分析计划

5/10 诊断脚本 2a25195ca47c1e9eb755a89cdb8c34e09d7f3ff3。本地 ruff check、compileall、test_audit.py 1/1、diff --check、Git 同步退出 0，A12 与 A13 的 collect.py check 退出 0，均加载 6dbf9f2b45 原始包。20:11 +08 以 collect.py session5 启动 CPU 准入监听 A12 334920、A13 173292，两机只竞争一个 UUID。守卫检查 compute、pmon、使用率及静息显存（A12 ≤4、A13 ≤32 MiB），A13:0 禁止派工。此时无空卡。第 5 轮采集与后续离线分析分开记账。

1. 目的　量化 AL、活跃行周期与整批有效周期之间的关系，并从独立诊断日志提取阶段成本与复用率。
2. 步骤　合并 468 行历史，构建逐方法的 S−G、同组同卡 AR、独立来源的周期比；用事件与日志交叉验证各模块时间，另从未计时明细按可达槽位重建拒绝与头尾贡献。
3. 范围　本目录内的离线分析程序、轻量表与报告。仅审核 6dbf9f2b45，不改模型、内核、调度、历史结果或其他实验。第 9 行虽不参与前 8 行的最终验收，仍在提交前用于下一链条的 append。
4. 标准　历史 108 个模型/模式/分段，受控 32 格各两次；分开标注同卡同源、异源描述、固定长度采集、估算与既有消融，绝不跨卡配倍率。
5. 风险　服务日志有预热、缩批及异步记录，需按请求和批次界限审计；全局日志样本不等于每轮回放证明。事件为嵌套时间，输出一律保留原始口径。
6. 验证　Ruff、compileall、CPU 核对历史计数和公式，独立核对未争用绑定、调用次数、token 守恒与分母，生成报告摘要。脚本及成品仅在此目录提交。

5/10 采集推进　20:16:45 +08 A13:6 通过准入并绑定 GPU-16632623-0b5c-85fd-e6c4-8b7be50f1906，任务路径 session5。拟合本次采集用的 batch=16 服务参数，B=1 诊断是同一服务缩批，故 Ouro 主实验的两个 B 均为 W7，原始 2K 表的 B=1 是 W8。micro.py 96 条，退出 0，未受竞争。实测分组变化与切分变化分开核查。

6/10 本地　ruff format 和自动修正后，ruff check、compileall、test_audit.py（2/2）、compare.py 均退出 0。历史已复算 108 行横表、54 行差值，36 组 Dory 两轨输入哈希一致，32 组物理卡不同。

### 6/10 现场核查与 7/10 计划

efab1473e2。独立驱动 Git 同步、A13 CPU 的 summarize.py session5 preview05 均返回 0。Dory Sampling LCSH 的两个 B 共 1413 次真实 replay，回撤 0。核对日志行 108–150 发现 Sampling 预捕获后的服务器启动预热还会单独构建 Greedy B1 图。6/10 取最后一次建图会把 B1 phase 0 的形状记成 9 行，实际应取预捕获的 1 行。计时仍取各自请求区间。
1. 目的　正确区分预捕获和启动预热，补足正式 Ouro B1 的 W8 口径。
2. 步骤　按原始预捕获顺序取形状，校验 Sampling phase 0 的单行及真实词表维度，保留重复建图的证据。仅在同卡主诊断完成后复用原始 B1 命令及相同输入另收 W8 Greedy 与 Sampling 计时及分支明细，不复跑其他项。
3. 范围　本目录诊断工具与报告，session5 不变，扩展使用独立补充目录，同一物理卡且无新的运行时选项。
4. 标准　所有计时区间只登记实际调用，核实 W7/W8 及召回的同卡输入。明细不计入计时。
5. 风险　B1 启动形状与 B16 服务缩批不同，W8/W7 不是单变量比较；保留两个命令与两套证据，若卡已被别人占用则原卡等待。
6. 验证　ruff、compileall、CPU 单测、Git 同步、对照预捕获日志和服务命令，独立工作目录 4 次同 UUID 服务、零回撤，复核总表。

### 7/10 阶段结果与 8/10 表格复核计划

805d163d24。ruff、compileall、test_audit.py、diff --check、Git 同步，preview06/08/09/11 均退出 0。已核实 Dory 与 Ouro Sampling 在 phase 0 均只对 1 行做词表输出，B1 和 B16 均覆盖。第 7 轮补充 B1 仅在 session5 完成后启动。预览发现 CUDA 字段 model 与模型名称同名，扁平导出会覆盖名称。另外以候选数至少 3 筛选会误剔除满批的正常 LCS 短链，B16 Sampling 只剩 11 个周期。原始日志不受影响，预览表不进入最终结果。

1. 目的　纠正聚合表标签冲突，按真实活跃行和图尺寸定义满批服务阶段，消除对草稿宽度的筛选。
2. 步骤　统一将嵌套 CUDA model 时间导出为 model_ms，防止同名覆盖，按 B 行、固定四阶段及完整尾图统计，去掉首轮，不按接受率或候选数过滤。逐试次另列输入摘要与原始耗时。
3. 范围　仅 summarize.py、test_audit.py、实验记录和报告，不替换正在运行的驱动。
4. 标准　所有阶段都有真实模型名，分组按请求与服务宽度可追溯，完整链与短链都入表；聚合可由独立轮次与请求计数复算。
5. 风险　图内包围事件有嵌套，CPU 等待与 GPU 重叠，不能把控制、模型和子计时重复相加。日志含启动预热，轨迹应以请求范围为准。
6. 验证　离线单测、ruff、compileall 及相同输入哈希对比，A13 仅 CPU 重读原始 session5 与补充的 ouro26-w8；旧证据不删除、不覆写。

### 8/10 最终证据与收口

运行时固定为 6dbf9f2b457d942716edd130acd6fb00b0c493fc。驱动目录为 /homes/ruoxi07/repo/sglang-audit-01a26ffa-r{4,5,6,7,8}，经 Git 在独立稀疏检出上同步。R5 为 2a25195ca4，R6 为 efab1473e2，R7 为 805d163d24，R8 为 82dc187866。两机复用 X5 长连接，全程仅 A13:6 实际执行本诊断 GPU 任务。A12 在 A13 取得绑定后只读数据或同步脚本。用户排除的卡均未派工。

- 本地 `uvx --offline ruff check`、`python3 -m compileall -q`、`test_audit.py`（3/3）、`compare.py`（108 横向组与 54 行差值）、`git diff --check` 均返回 0。
- R5 `collect.py session5` 达到 finished.json。A13:6 的 UUID 为 GPU-16632623-0b5c-85fd-e6c4-8b7be50f1906。20/20 服务及 micro 子进程的 exit.json 退出 0，无外部竞争；`summarize.py session5 session5-final` 退出 0。32 个 timed 设置和 8 个 detail 设置齐全，Dory 与 Ouro26 均使用 AR/LCS/Pure/LCSH、两模式和 B1/16。LCS 和 LCSH 计时区间采集到 10,209/10,209 图调用，回撤 0。
- R7 `collect.py ouro26-w8` 同卡补充原 B1 形状。两次 timed 和 Sampling detail 三个有效服务均 rc=0。三次竞争使守卫只结束自有尝试（exit.json 均 −15，保留 rejected 目录），其中 Sampling 计时在同卡重试通过，另两次为补充 Greedy detail。21:04 +08 复核 PID 276235 的 UID、argv、fd1、无子进程、无卡租约，持有本实验 select.lock 时经 pidfd 停止空闲 CPU 轮询，避免在外部连续作业间隙抢占。之后连续准入复查遇 active compute，未重新派工。主实验不受影响，额外 W8 的 Greedy 逐槽重放缺失，头宽与尾调用有真实 timed 样本。
- R8 在 A13 以 CUDA_VISIBLE_DEVICES 为空执行 `summarize.py session5 verify23 ouro26-w8` 退出 0，86 个试次 SHA、输入、单卡绑定、每批 256 token、回撤、AL、活跃行周期、可达槽计数和图合计交叉检查退出 0。全量导出 43 个设置、100 行阶段计时、18 行满批合计、19 行头部统计、172 行槽位统计、96 行微测。原始目录为 /homes/ruoxi07/experiments/loopspec/2026-12-25-dory-lcsh-sampling-audit/，结果和记录无生产修改。归档 manifest SHA256 仍分别为 6e674f1d03f7856617260345d817f05861980ba53bd0d3f9af69fc3601f95c1d 和 cab95f42fc7590f52c2295d28a1e595964b22660a96bb569747c1faceaae3a03。
- 核心结论见 [report.md](report.md)。同卡 B16 Sampling 的 Dory 满批周期 65.14→84.56 ms，其中 core +10.34 ms；头部接受数每轮少约 0.80。外部消融只作单独的收益参照。8/10 收口，未经用户确认不实施优化。
