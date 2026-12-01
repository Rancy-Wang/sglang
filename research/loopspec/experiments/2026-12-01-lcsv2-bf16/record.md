# LCS-v2 BF16 native serving

## 身份与预算

- 状态：持续开发；旧10轮限制已由用户撤销，以下保留各轮历史。正式分支未晋升。
- 本地工作树：`/Users/x.puppet/.codex/worktrees/lcsv2-bf16/sglang`，基线 `a322ee6315e98a52dc91761417617091c09a1a23`，包含阶段一 runtime `55bd66a5b`。
- 官方 LoopSpec：`41aa710ed7c9ce908cffa03597be5d1df19d7b56`；官方参考只读。
- 开发隔离 worktree，发布通过主工作区 loopspec-test 快进和 origin push；远端独立目录，不修改任何 `~/repo/sglang`。
- X5 session 19470、shell 3107543、socket `/tmp/lcsv2-01a23122-x5.sock`；A10 session 73130、shell 2138439、socket `/tmp/lcsv2-01a23122-a10.sock`，经上述 X5 master。
- A10 GPU0/1 本次快照0MiB，可用于功能验证；最终矩阵按用户同物理卡约束使用阶段一 A12 GPU4/5，UUID `GPU-25a02b46-4353-43fa-acf3-62bedbd98cb6` / `GPU-77884f42-7b1e-cd9f-5040-d63776da5190`。阶段一当前仍占用，不抢卡。
- 原型 A10 `/homes/ruoxi07/experiments/loopspec-codesign-20261201/scripts/exp7_e2e_prototype_bench.py` SHA256 `b37267facb8f1d83ee46adaa2a3299f626d5763ed8a4e06cdc7bb58e25d0e279`；exp1c SHA256 `960992b7a4f12845af3e59944141d83ac5c052f9d33841d42cb39823cf7008c9`。本地只读副本 hash 一致。

## 修改前计划

1. 目的：原生 SGLang 中实现完整 R4 target、BF16 权重/KV 的 LCS-v2，消除跨深度 lanes 和 tick 间 host 决策，不量化。
2. 步骤：分页 MQ attention/尾窗合并和采样 oracle → GPU 周期状态与延迟提交 → worker/scheduler/TP2 → 静态 graph → 正确性 → 对齐矩阵和 profiler。
3. 范围：新增 `speculative/lcs_v2_worker.py`、`speculative/lcs_v2/`、`layers/attention/triton_ops/lcs_v2.py`；修改 `spec_info.py`、参数定义/校验、Ouro 接口和 recurrent 入口；本任务验证/启动/报告脚本。
4. 成功标准：算子相对 FP32 max_err<1e-2；AIME25 BS1/8 128 tokens greedy 与 AR 一致且 gamma>=3.1；T1/top-p.7 无损采样分布测试及 gamma>=3.0；CPU<0.2ms/cycle。五系统同 A12 GPU4/5 TP2、2048/4096→512、ignore_eos、BS1/2/4/8/16/32 至真实容量边界；所有可比 BS 不慢于 fixed，BS8/16 >=1.7x–2.4x 且显著高于其他系统。未达不报完成。
5. 风险：refinement 概率所有权、pivot 条件分布、目标 KV 污染、拒绝尾部回收、BF16 reduction、graph buffers、TP 决策一致和资源竞争。exp1c 的 matching-redraw 旧 q 已有偏差反例，必须始终保存实际 proposal。
6. 验证：CPU 解析拒绝采样/状态 oracle；CUDA paged shuffled slot / heterogeneous lengths / empty splits / masked stale tails / graph mutation / delayed commit；模型 greedy/sampling 和生命周期；完全复用阶段一 inputs.json、launch.json、invariant math profile、完整512-token预热+3次中位数、decode/E2E/显存/容量口径；不混用原型吞吐。每轮记录 SHA/命令/退出码与日志。先在 A10 独立 clone 核实环境，正式测速等 A12 原卡空闲；不终止别人的任务。

## 候选1/10

- 范围：分页 BF16 MQ1/4/5、FP32 Split-K/tail merge、延迟提交、proposal/拒绝采样基础及对应 oracle。
- 假设：req_to_token → timeline depth map 双索引支持现有 KV Pool，无须复制完整前缀；临时尾窗只按 mask 可见，commit 只写完整4-depth接受行。
- 验证状态：未执行；服务集成/性能未验收。

## 已核实的限制

- 阶段一 native BF16 BS8 token gate 失败；其正式矩阵采用 invariant GEMM + FP32 lm-head output（权重/hidden/KV仍BF16）。本任务必须披露并保持同配置，不将不同数值路径的数据拼接。
- exp7 的4/5行融合、dec2和延迟提交可参考；其 tick 间 `.tolist()` 和 CPU 元数据不能直接用于本任务延迟目标。
- exp1c 在同 tick 验证后再运行独立 spec；exp7 使用融合 forward 后修正下一 tick。本任务遵循后者及用户指定接口，接受率需重新测量。

### 候选1结果

- 提交/local/origin/A10均 `53c5e325d7e98dde8bc42686e1b69a94aa1ceb99`；独立clone `/homes/ruoxi07/repo/sglang-lcsv2-bf16`，未修改旧仓库。
- 本地 compileall/diff-check exit0；macOS 无 torch，不称为本机数值验证。
- A10 GPU0（UUID见上文首次快照），执行 `CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 <venv>/bin/python research/loopspec/experiments/2026-12-01-lcsv2-bf16/oracle.py --cuda --output <log>/oracle-r1.json`，exit0。
- venv `/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/venv`，Torch2.14.1+cu130、Triton3.8.0；CUDA_HOME为同environment的cuda13/nvidia/cu13，compat库优先。模型实际config确认R4、48core层、16头、D128、hidden2048、BF16。
- 日志 `/homes/ruoxi07/experiments/loopspec/2026-12-01-lcsv2-bf16/oracle-r1.{json,log}`；MQ1/4/5最大误差0.007560/0.007719/0.007701，图回放均<0.01；masked NaN、变长分页、空split、4-depth延迟提交通过。采样5组各200000次最大频率误差0.001605、8组强制块验证通过。
- 算子验证后GPU0为0MiB；未运行模型服务，未声称gamma/速度达标。

## 候选2/10（开始）

- 目的/步骤：把候选1基础接入原生recurrent scheduler的4-tick周期；GPU resident请求状态、dec2 attention接口、greedy/sampling refinement与最终提交、TP广播随机数、静态tick图。
- 范围：spec_info/spec_registry/spec_utils、字段及请求验证、recurrent入口、Ouro attention扩展；新增lcs_v2 runtime/worker；本任务服务验证驱动。
- 标准：沿用全部最终门槛，不降标；本轮先验证可启动TP2、真实AIME greedy与采样、回收/重用，然后进入对齐矩阵。算子oracle回归。
- 风险：图capture集体通信、非连续QKV视图、padding请求、结果stride、剩余token/停止截断、周期末allocator释放与owner生命周期。
- 验证：静态→Git→A10新clone同SHA→空闲GPU0/1 preflight→TP2服务smoke/greedy/sampling；所有失败保留，修复进入下一轮。

### 候选2结果 / 候选3/10计划

- 候选2 `7ec1b7b2cf67f5c2fcd0d0583f338b057c0935f7` 本地静态exit0；A10同SHA TP2 correctness driver PID2169029退出1，模型加载前配置失败：optimized Ouro白名单未包含LCS_V2。证据`correctness/lcs-r2/server.log`/`driver-r2.exit`，不能算模型验证。
- 代码审查另发现 RequestBank dummy=size 与 ReqToTokenPool 实际合法最高row=size碰撞；必须单独增加dummy行，BS32测试前修复。
- 候选3范围：kv_cache_hook只在BF16 optimized校验中允许LCS_V2；bank保留0..size真实索引再加dummy=size+1；增加完整GPU周期状态/graph oracle（最高row/padding、连续回放、变更owner、长度/停止）。不改算法或测量标准。
- 目的：修复新算法接入遗漏和owner边界。风险：误开放量化路径，故保留量化白名单和显式BF16限制。验证：静态、配置解析、周期oracle、原TP2 BS1/8 128-token服务；GPU占用重检后启动。


### 候选3验证进展

- 提交 `a7288f68f56836292b0be632ff53b07d11c6d718`，A10 pull同SHA。
- cycle_oracle.py exit0，eager/graph×greedy/sampling四组均通过；每组连续周期发出数1,4,4,3；最高合法owner、padding不碰撞、更换owner、块内EOS截断通过。此为合成target状态测试，不代表Ouro模型正确性。
- r3真实TP2启动因PATH缺少项目venv/bin的ninja失败（exit1），属于环境阻塞；未改源码，加入venv/bin和CUDA_HOME/bin后r3-env2重试，driver PID2173986、port31523。r3清理后GPU0/1各0MiB。
- 原型补充审计：exp7的功能检查是BS1/64tokens，打印agreement但没有强制assert全部相等；矩阵生成长度与本任务512不等。它是有效算法/算子参考，不替代本任务BS1/8×128与真实服务验收。

### 候选3结果 / 候选4/10计划

- r3-env2成功加载TP2 BF16/R4 Ouro，timeline full-depth容量87107，BS1/2/4/8/16/32两rank所有四tick graph捕获完成。
- 服务内置warmup被HTTP400阻止：`LCS-v2 sampling requires unrestricted top-k (-1)`。根因是SamplingParams规范化把temperature0改成temperature1/top_k1，把-1改成TOP_K_ALL。不是GPU/算法数值失败；真实128token未运行，driver退出1并清理。
- A10同卡AR基线序列PID2177209，等待r3-env2退出后运行，port31524；其运行期间远端源码保持a7288f68f。
- 候选4：按规范化top_k=1识别greedy，TOP_K_ALL识别无限top-k；拒绝未支持的logit_bias而不是忽略。采样top-p cutoff严格沿用pytorch sampler的`cdf-p <= top_p`，CDF用总质量/nextafter保障零概率尾部不被浮点误选，拒绝时FP64归一化保存的实际权重。新增归一化参数/支持集边界测试，复跑所有oracle和TP2真实服务。目标/风险/最终速度门槛不变。

### 候选4结果 / 候选5/10计划

- 7133e38fceecb4142458e56bbbc761f548d80dd6：A10 oracle/cycle/TP2服务驱动均exit0；真实greedy仍失败。BS1两次128tokens匹配；BS8两次分别4/8、4/8完整匹配，首分叉22/25/61/65，不能归为已证明的1-ULP并列。详情evidence/comparison-r4.json。AR自身重复完全一致。
- gamma按实际emitted/cycles汇总：BS1=3.02381，BS8=3.00592，低于3.1。sampling服务未执行；性能未验收。
- 候选5目的：减少当前MQ P×V中的BF16概率舍入，并检查AR Q×K数值语义；保持BF16权重/KV、单次HBM前缀扫描与Tensor Core布局。
- 范围/步骤：attention stage1用p高位+残差双BF16 dot累加；oracle增加AR元素积/FP32归约与Tensor Core QK比较，随后原算子、周期、TP2 greedy/sampling验证。
- 预期：消除可定位的舍入误差，仍以原逐token/γ/性能门槛验收，不以近似结果替代。风险是第二次TC dot成本及AR产品精度差异；若残留分叉，记录数值证据再决定下一候选。

### 候选5结果 / 候选6/10计划

- f3623ee3a2650db040c17db4b326ddd373928e6d：oracle exit0，MQ max_err仍<0.01；真实TP2 greedy driver exit0但token gate未过，BS1两次匹配，BS8分别4/8、6/8匹配。首分叉22/65/69/81。gamma BS1=3.02381、BS8=3.04648。
- QK诊断：AR与逐元素BF16舍入乘积参考差9.54e-7，与FP32乘积参考差0.0450125；TC与FP32参考差5.72e-6。这是明确的算术语义差别。
- 候选6目的：保持既有AR baseline及四tick算法，补偿TC scores中缺少的BF16逐元素乘积舍入，检查完整采样链的联合分布。
- 步骤/范围：attention stage1在同一已加载K tile中逐verify行计算BF16乘积舍入残差，叠加到TC score；tail merge相同规则；MQ1草稿仍原TC。runtime/worker加仅诊断启用的最终target top4 logits记录（正式测速关闭）；cycle oracle添加多深度不同分布的完整生产状态采样统计；评测驱动暴露decoupled-layers默认2便于预先计划的4层消融。
- 预期/标准：原数值/token/采样/γ门槛不变；诊断记录不能作为无开销性能结果。dec4只报告为独立消融，不冒充dec2。
- 风险：舍入残差的算力与寄存器开销可能抵消TC收益，需profile；不同softmax归约仍可能留下边界差异，必须逐token/并列logits证据判断。
- 验证：本地静态→Git同SHA→A10空闲GPU预检→算子/完整周期分布oracle→BS1/8 greedy与sampling→必要的top4诊断/dec4独立消融/CPU-GPU profiler；源码在候选5采样完成前不pull。

- 候选5采样driver exit0（sampling/lcs-r5），BS1/8均完成128tokens，但部分γ约2.59，未达3.0。第6轮修改前补充：sampling handoff使用标准拒绝采样把旧root proposal耦合到新reference law，代替独立重抽；无论token是否改变都保存新law，保留分布同时提高链复用。完整三token联合分布oracle验证该改动，仍不要求same-seed序列相同。

### 候选6结果 / 候选7/10计划

- d816792fb59d3975b7cf74328620a9213b019b85：A10 oracle/cycle exit0；MQ1/4/5 max_err .007560/.008980/.009228；生产refinement/pivot/复用的三token联合分布131072样本最大绝对频率误差.001040。
- A10与A12真实TP2 greedy均完成，但BS8仍有token分叉，A10首分叉处top2 gap .0019–.0581，小于对应BF16 ULP .125；这尚不证明所有位置一致。A12 gamma BS1=3.02381、BS8=3.01484。A10采样BS1=2.64583、BS8=2.90701，未达门槛；日志未发现NaN，但此检查不等于所有logits有限。
- A12 session23277/shell1134187/socket`/tmp/lcsv2-01a23122-a12.sock`经现有X5 master；GPU4/5原UUID确认空闲后运行，模型两种路径readlink都落到`/homes/ruoxi07/models/Ouro-2.6B-Thinking`。A10/A12 findmnt均为`s1-ib:/data_raid5/NFS/home`，共享repo与日志已核实。完整input IDs/template与阶段一完全相等；A12日志在任务根`a12/`。
- 候选7目的：核验全部同前缀logits，并减少早期错误pivot对下一周期草稿长度的损失，保留4tick/dec2/完整target。
- 步骤/范围：runtime.refine在tick2重新评估先前pivot，允许按更深reference修正pivot token或返回尾行handoff；位置变化强制清空spec可见窗，位置不变用已有无损耦合。新增任务内audit hook，以AR序列teacher forcing审计target（明确不计为正常生成/吞吐），AR diagnostic收集top-logprobs；复用完整周期分布oracle检验sampling。
- 成功标准：原有全部门槛不变；audit单独报告每位置、并列间隔和超ULP不一致，不通过更换target/tie规则掩盖分叉。
- 风险：重新pivot时的branch位置/概率所有权和残留spec污染；teacher forcing仅诊断，不能混入性能。
- 验证：静态、所有算子/周期/采样oracle、BS1/8真实greedy/sampling、独立target audit；等待候选6 profiler结束后才pull共享目录。根据profile决定后续优化。

### 候选7结果 / 候选8/10计划

- dcc19c874226e835e5596cde4c4bfd151462ba76：cycle joint error .001040，TP2 greedy/sampling/audit驱动exit0。BS1 greedy与AR匹配，gamma3.175；sampling gamma3.29870。BS8 greedy gamma3.01932、sampling2.89459，仍失败。
- A12同前缀audit：BS1 254个decode位置零分叉；BS8 2032位置，12处在1ULP内，1处超出（request5/position123，gap .137365>ULP .125）。此为teacher forcing诊断，不计生成/吞吐或γ；正常生成仍有差异。AR audit 8条128token全部匹配冻结基线，但流式meta仅保留最后一次top-logprobs，下一候选补齐客户端累积，不能拿1条日志冒充完整128。
- 候选6 profile按lcs_v2.cycle区间过滤：BS8 66周期，GEMM合计2307.61ms，MQ1081.51ms，merge58.41ms，AllReduce1shot116.84ms；BS16 107周期，GEMM3603.63ms，MQ1917.97ms，merge101.76ms。CPU cudaMemcpyAsync含等待GPU执行的阻塞，不能等同纯Host控制开销。profile原始trace显示重复同名CPU span，计周期采用recurrent jsonl去重。
- 候选8目的：减少小M GEMM的128行tile空算，并批量准备/发布Host元数据；补全AR stream logits证据。
- 步骤/范围：新增LCS专用small-M invariant GEMM，沿用原kernel与BK64累加顺序，以BM16/BN64组织；仅LCS decode context激活，prefill/AR不变。以逐bit矩阵oracle验证所有模型形状/多BS，失败不进入性能结论。worker以预分配pinned索引、批量output/length/count副本替代每request复制，prepare/publish/wait分开profile。driver累积incremental top-logprobs。
- 预期与标准：原全部成功标准不变；改善GEMM/Host成本，不把profiling或teacher forcing误计为正式吞吐。
- 风险：tile变化改变舍入、quant-method包装泄漏到prefill、pinned buffer复用时序、批量result视图被下次graph覆盖。
- 验证：本地静态/Git、空闲A10 GPU上的GEMM逐bit与图测试、完整周期oracle、TP2 greedy/sampling与同前缀audit；A12同卡profile。保持无量化、dec2默认，未达正确性前不签发五系统速度验收。

### 候选8结果 / 候选9/10计划

- e6de1f905711c460b61e0ba824d9cd0eee8c5ffa：重放于并行任务的纯报告提交991d862bc之后，未覆盖其文件，未force push；runtime候选与原未发布2275bf84e一致。GEMM120组BF16/FP32输出逐bit相同、bias/graph mutation通过；独立热kernel40×2048×3072为.043373→.022429ms，不等于服务加速。cycle oracle exit0。
- A10 greedy BS1两次匹配gamma3.175，BS8 gamma3.04192仍低于3.1，常规生成仍有并列附近分叉。采样gamma BS1=3.29870、BS8=3.12135，两者达到本次门槛；随机序列不要求same seed相等。
- A12 AR审计每请求128位置top-logprobs完整收集。原候选7 position123的AR winner/候选gap=.0326824<ULP.125；先前.137365是LCS侧间隔，不等于AR并列判据。候选8同前缀审计BS1 254位置无分叉、BS8 2032位置9个argmax分叉全部落在AR的一ULP并列集合；非并列argmax相同。完整logits非bit-exact，中心化top4差异另存，不将argmax结论冒称完整logits一致。
- 候选9目的：提高greedy BS8接受率，使用已有计算产生的、位于纠正位置之后的候选作为新proposal，避免一处root更改就丢掉全部后续候选。
- 步骤/范围：runtime.finish按绝对token position选择当前spec链或原verify块尚未测试的后缀，补成连续候选段；每个sampling token携带实际生成q。下一周期仍重新运行完整4-loop target且严格拒绝采样，不复用拒绝KV/hidden，不改dec2、四tick或target。cycle_oracle增加五token联合分布（243种序列）检验选择偏差。
- 成功标准：原全部数值、greedy/采样γ和速度门槛不变；保留AR并列集合及完整logit差异证据。
- 风险：后缀来源条件化与q所有权、绝对position索引、只允许复用未曾作为纠正边测试的后续候选；不能把branch候选当作已接受。
- 验证：静态→Git→3/5token分布和生命周期oracle→同卡真实greedy/sampling及audit→正确性门槛核对后原物理GPU五系统矩阵；候选8 profile结束前不pull共享目录。

- 候选9验证记录补充：prepare/publish spans记录实际BS与graph bucket；新增仅诊断的Host计时开关，以完整cycle wall减去显式CUDA completion wait测控制区间，包含准备、graph launch、结果发布；测量记录写日志在计时区间之后，正式矩阵关闭。避免把开启PyTorch profiler时graph launch instrumentation成本冒充正常Host控制延迟。

- 候选9验证前审查修正范围：后缀复用仅作用于greedy。Interior Pivot已观察原verify未来token，按pivot位置选择原后缀可能条件化其分布；直接拿旧q继续sampling缺乏无损保证。因此sampling保留候选8通过的保守复用策略，不将未经证明的后缀选择推广到随机采样。五token联合分布测试仍增加。该修正在本轮任何验证/远端同步前完成。

### 候选9结果 / 候选10/10计划

- 293205d6263f0e2ccce3d099a9ed82f3a0950091（保留并行报告提交1464ec333后重放；未改变候选代码）：3/5token联合分布与生命周期exit0；A10 BS1 greedy gamma3.175，BS8=3.04192，后缀复用尚未改善门槛。A12采样BS1=3.29870、BS8=3.00592，达到此次门槛。
- 未启用PyTorch profiler的Host控制计时仍失败：BS8 30周期/rank，中位TP0/1=.669075/.702650ms，均值.674996/.717223ms；BS1中位.313236/.324845ms。control包含完整worker准备/launch/发布，明确减去显式CUDA completion wait；日志在计时之后写出。没有将wait剔除之外的控制工作排除。
- 候选10目的：减少主机多次graph launch、逐request future-map publish及结果切片/复制开销；继续提高greedy接受率。
- 步骤/范围：runtime把四个静态tick区域录入一次完整cycle graph（仍4/5行/48层/4depth），GPU末尾打包输出；worker一次batch publish、一次packed clone、批量切视图。greedy仅保留两次refinement之前的候选token/绝对位置作为后缀备选，不保留其KV/hidden；sampling策略不变。补充标准启动脚本及packed-output生命周期测试。
- 标准：所有原始门槛不变，greedy≥3.1、sampling≥3.0、Host<.2ms、算子<.01、非AR一ULP并列的argmax一致、对齐五系统目标。完整logit非bitexact事实继续披露。
- 风险：单graph内scratch生命周期、批量callback索引和输出视图被复写、历史候选位置。未来长度发布仍在结果交付之前，输出仍拥有独立copy；不通过去掉copy牺牲安全。
- 验证：静态/脚本语法→同SHA→全部GPU oracle→A10功能/Host实测→A12原卡greedy/sampling/audit/profile→满足正确性后完整512token预热+3轮矩阵。第10轮若失败，停止代码改动并按AGENTS报告证据、未达项和后续修改建议，不自行进入第11轮。

### 候选10结果（核验与清理完成，验收失败）

- 4570aab2aa96008970d8ce0fb013fc2a64b59395，2026-12-01 A10/A12共享clone核对同SHA；本地compileall、bash -n、diff --check通过。oracle/linear_oracle/cycle_oracle exit0。Attention最大误差0.009228；GEMM120组逐bit相同；三/五token联合误差0.001040/0.000915。
- 首次A10服务调用因fixture保存symlink路径字符串而传入canonical路径，启动前assert退出1；使用原路径参数重试，未改checkpoint/源码/fixture。A10 correctness driver-r10-host.exit=0，A12 correctness+sampling driver-r10.exit=0。执行完成不等于数值或性能通过。
- A12 greedy gamma BS1=3.097561、BS8=3.001477，均未达3.1；sampling BS1=3.298701、BS8=2.975110，BS8未达3.0。A10 greedy BS1=3.097561、BS8=2.966423。第10轮候选历史token保留未改善gamma，不以更长候选段冒称更多接受。
- A12独立Host计时BS8 TP0/1中位0.357449/0.337523ms，未达0.2ms；A10同卡中位0.380020/0.377120ms，较r9下降但仍失败。
- 正常greedy128tokens：A12 BS1 2/2完全相等，BS8 9/16；A10 BS1 2/2，BS8 8/16。A12同前缀teacher forcing audit：254/2032位置，0/11处分叉，11处全在AR一ULP并列集合；完整top4中心化logits最大差0.326907/3.231028，不能声称完整logits一致。
- 采样18条128tokens全部完成，tokenizer解码非空/无Unicode替换字符，抽查数学文本正常；日志无NaN报错。未记录所有中间张量有限性，不将日志检查替代这一证明。
- 前置门槛失败，正式512-token五系统LCS矩阵未执行，不能以功能测试/teacher forcing/原型吞吐填表。当前报告保留四个冻结基线及LCS未执行状态。
- 已达到10/10，不再修改运行代码；请求用户明确追加第11–20轮预算，答复前仅完成当前候选Profiler/证据/清理。

- A12第10轮audit+profile driver退出0。Profiler TP0 cycle统计BS8=71、BS16=109；GPU kernel主要为GEMM42.68%/44.07%、PagedMQ34.97%/35.70%，AllReduce4.12%/3.93%、tail merge2.01%/1.88%。BS16 TP1 recurrent JSONL为空，报告注明，不使用该缺失数据。
- 本轮结束GPU清理：A12 12:09:06 UTC GPU4/5均0MiB，A10 12:10:28 UTC GPU0/1均0MiB；均无task compute进程/服务端口。SSH会话保留。
- 报告/证据收尾不构成第11轮运行代码改动；正式分支未晋升，goal未完成，等待追加预算答复。

### 继续开发：原AGENTS约束由用户撤销；第11轮诊断

用户明确撤销此前AGENTS.md，随后要求继续active goal。旧十轮阻塞不再适用；保留历史计数，不改原验收门槛，不将goal文本中旧约束当作高于最新用户指令的限制。沿用独立clone和loopspec-test，避免影响其他工作。

目的：用同一Q/K/V和可见尾窗比较真正AR与LCS算子，检验算术语义/归约顺序，而不是根据最终输出猜原因。范围仅新增test/manual/kernels/lcs_v2_ar_parity.py，runtime保持445def5c2。覆盖BS1/8、2047/2048/4095/4096、不同query幅值、native固定8 splits与LCS自适应splits，记录FP32/最终BF16差异。不是端到端正确性通过。风险：重建索引错位；按显式可见mask独立拼接AR分页索引，核对空闲GPU后运行。验证：静态编译/diff检查、Git同步同SHA、A10单卡算子运行及清理；按实际诊断决定后续候选，不修改target或降低γ/速度标准。

### 第11轮结果 / 第12轮候选

第11轮3f43d913c，首次独立SSH命令缺少venv CUDA compatibility库环境，driver版本检查失败（exit1）；补齐原LD_LIBRARY_PATH后原代码运行exit0，未改系统驱动。原交互session的非空stdin曾被工具策略拒绝，后续使用可审查的显式SSH命令并复用已确认存活的ControlMaster。
同输入真实AR对照：verify FP32最大误差2.09e-7至1.12e-5，最终BF16不同比例约0.07%–0.34%；固定/自适应split都存在，不足以把完整模型logit差异全部归因于此，但证明算子不bit-exact。
第12轮目的：去掉TC score加抵消残差引入的舍入，降低p双BF16拆分余差。范围仅attention/lcs_v2.py；目标仍一次K/V前缀读取和MQ5，四个verify score直接使用AR逐元素BF16产品/FP32归约，第五行保留TC；P×V加第三个BF16残差乘积。风险：多一次TC dot增加时间、归约次序仍非ARbitexact。验证：原FP32数值oracle、真实AR算子对照量化改善；再以相同TP2 greedy/sampling/audit测真实模型。保持4tick/dec2/拒绝采样/commit规则，不改AR基线。

### 第12轮结果 / 第13轮诊断

728d035247：A10真实AR算子对照/原oracle/TP2 correctness driver全部exit0。BF16不同比例均值0.00204849→0.00100899，FP32最大误差1.12e-5→1.08e-5；仍非bitexact。greedy BS1 gamma3.175、BS8=2.975110。不能由单算子改善推断端到端验收。
已在A12原物理GPU4/5开启该SHA完整matrix（r12-diagnostic），明确为未验收诊断，四基线同setting512预热+3repeats，用于暴露实际速度瓶颈；不将正确性失败的速度数据宣称通过。该clone冻结，后续候选使用另一个独立Git worktree。
第13轮仅增加定位证据：既有trace开关下保存两次refinement的旧/新pivot、root、reset、chain长度与base；Host计时拆分plan/prepare/replay/readback/publish完整区间。无新行为配置、不改生成规则；关trace时无trace张量/复制。风险为诊断本身增加开销，traced生成不计速度，Host计时包含新增计时成本。验证静态、cycle oracle trace开关、同模型BS1/8真实trace与独立Host计时，量化丢失proposal来自pivot、handoff还是拒绝。

### 第13轮结果 / 第14轮批量发布

第13轮e71846a79e：合成cycle oracle第五token联合测试在capture中失败，日志先出现CUDA graph reset during capture，再在sampling分配处报capture invalidated；真实TP2 trace与Host服务另行运行均exit0。不把合成失败遗漏或称通过。Host BS8 TP0/1中位control .36075/.35620ms，publish .24898/.24098ms，占主要部分；plan约.0075、prepare .061、replay .025、readback control .020ms。765条诊断周期中Tick1/2 reset分别323/87次，包含启动探测；需按真实RID分析，不混为正式γ。

第14轮目的：消除LCS逐请求拆批/结果复制，降低完整Host开销。范围：原生batch保留，worker只按请求建立GPU行映射；一次packed D2H获得token/length/count，CPU owned clone保证队列生命周期；GPU仅clone bonus/length，callback批量stash+publish；coordinator跳过已完成的逐请求D2H与事件。EOS/长度裁剪后的最后实际输出作为relay token。复用既有freeze_gc(False)保护capture，避免旧CycleGraph环引用在录制期间析构。算法、四tick、dec2、精确验证和拒绝采样不变。
风险：批次/行映射、padding泄漏、返回值被后续replay覆盖、EOS后relay错token、GC保护行为。验证：静态/diff→publication oracle（多个native batch、混合接受数、dummy、replay及staging复写）→原cycle oracle（额外EOS relay断言）→真实TP2 greedy/Host/sampling；原A12矩阵clone仍冻结728d035247。所有原验收门槛保持，尚未达标。

### 第14轮结果 / 第15轮GEMM tile诊断

a34c7e6d6eb9ccbbf8b561e11309d08807d07627：publication oracle与cycle oracle均exit0，之前合成capture失败本轮未复现；真实TP2 greedy/Host及sampling driver退出0。A10 BS1/8 greedy γ=3.175/2.953488，sampling=3.256410/2.983847，BS8均仍未通过。Host BS8 TP0/1中位control=.32460/.31234ms、publish=.18834/.17858ms；只说明批量化有改善，不宣称<.2ms。

第12轮完整A12诊断矩阵已收尾：10个有效cell、2048/BS32 invalid_decode_barrier、4096/BS32 KV pool OOM（申请512、available0）。BS8两长度相对fixed=1.9301×/1.8841×；BS16=1.6114×/1.5985×，4096/BS16低于LoopCache。报告已更新真实五系统诊断表，验收仍失败。A12原4/5释放为0MiB。

第15轮仅新增GEMM tile sweep诊断，无服务算法修改。依据历史Profiler GEMM占43–44%，比较BM16/32/64、BN32/64/128，固定BK64/K累加顺序；对每个模型形状与实际M逐FP32 bit核对，通过者才计三次独立hot graph kernel中位值。禁止把microbenchmark当服务吞吐。风险为热cache偏差/低occupancy/不同tile数值差，后续选型必须重跑linear oracle和真实TP2。A10 GPU0在本任务结束后被其他进程占用，单卡诊断改用核对空闲的GPU1，不接触占用卡；A12独立clone可同时复核第14轮的真实正确性/审计。

### 第15轮结果 / 第16轮GEMM选型

1800ee3ed8：单卡A10 GPU1 sweep exit0，60个模型形状/M组合、360个tile配置均与冻结invariant GEMM FP32结果逐bit相同。大M核心线性层和LM head有显著hot kernel改善，小M按实测保守选型；完整结果保存evidence/r15/linear-tiles.json。这不是端到端速度结论。
A12第14轮greedy γ BS1/8=3.175/2.983847，sampling=3.256410/3.064857；Host BS8中位TP0/1=.318074/.309164ms。只有该次sampling γ达标，greedy/Host仍失败。同前缀audit驱动执行完成，数值差异待独立汇总；其约522tok/s是teacher forcing诊断，绝不可填性能表。A12原4/5释放为0MiB。
第16轮范围：将测得的A100 TP2 M/N tile接入linear.matmul，BK64保持；未知设备/形状回退原16×64。LM head只替换局部GEMM，保持LogitsProcessor既有TP gather、softcap、FP32输出和prefill原路径。激活标志从模块可变global移入ForwardContext.use_lcs_v2_linear，防止跨forward泄漏。风险：LM head dispatch或上下文作用域错误、hot benchmark不能预测全模型缓存。验证：120组linear oracle+bias/graph mutation+嵌套forward恢复，原cycle oracle，真实TP2 greedy/sampling/同前缀audit及相同A12矩阵；不改算法/γ定义/基线配置。

### 第16轮初验 / 第17轮同步元数据路径

06d6847549：A10 linear120组、bias/graph mutation/forward作用域及cycle oracle通过；真实TP2 greedy完成，sampling继续。A12启动完整r16-diagnostic矩阵，独立clone冻结该SHA，不能在其运行时更新。A10单卡测试前GPU0已重新空闲，故仍使用原0/1功能卡组。
第14轮同前缀审计汇总：BS1/8共254/2032位置，argmax分叉0/10，10处均在既有proxy ULP阈值内；完整共同top4中心化漂移最大1.659235/3.428397，仍不能称full logits一致。ULP使用LCS raw-logit幅值，因为AR接口仅提供logprob；这只是proxy并列检验，不能冒称已保存AR原始logits。

第17轮目的：去掉同步LCS中无消费者的FutureMap副本，而非减少合法状态发布。依据：LCS配置强制disable_overlap、拒绝mixed_chunk；recurrent路径在run_batch提前返回，跳过resolve_seq_lens_cpu；LoopSpecInput.prepare_for_decode直接使用自有GPU bonus/new_seq_lens。范围：policy声明uses_recurrent_future_map=False，coordinator仅在该模式跳过FutureMap写入/事件及future_indices，仍保存独立GPU relay和CPU output；其他算法默认原路径。风险：隐藏的relay消费者、prefill转decode生命周期；源码调用点已审查，batch合并/过滤保留直接状态。验证publication oracle含callback有/无两条路径、真实TP2 greedy/sampling/Host及后续全矩阵。所有门槛保持，不改R16冻结测量。

### 第17轮初验与dec4消融 / 第18轮prefill工作预算

2d6143e26d：publication oracle两路径通过；默认dec2 A10 greedy γ BS1/8=3.175/2.915352、sampling=3.256410/3.055639。Host BS8中位TP0/1=.29081/.28902ms，publish约.134ms，仍未达.2ms。该时段prepare/replay成本比先前更高，不以跨时段差额冒称纯发布优化收益。
按用户预留的参数运行dec4消融（默认仍dec2）：greedy γ BS1/8=3.256410/3.121352，通过该次γ阈值；sampling尚在运行。dec4不是“仅第0/1层”的dec2交付，不以其结果替代默认方案验收。
R16 A12矩阵2048/BS16三次约607tok/s，已超过fixed该点1.7×底线；BS32仍decode barrier无效，双长度扫描未全部结束。

第18轮目的：修复4-Tick策略与native prefill调度单位不一致造成的首token接纳过慢。范围仅scheduler prefill工作预算：AR/LoopSpec仍每decode调度1个core step对应1步prefill；LCS一个decode调度执行4步，因此在两个cycle之间允许4步pending prefill。保持chunked_prefill_size512、请求输入、输出512、物理卡和其他setting；没有强制全请求prefill完才decode。风险：prefill/streaming公平性、入队/完成时批次变化；以真实128token功能及完整矩阵BS32 barrier核验，不靠调整计时分母。R16矩阵clone继续冻结；本轮在dev worktree单独验证。

### 第19轮延迟提交槽打包计划

第18轮8d358db523正在A10独立验证；第16轮矩阵仍在A12运行，均不更新其checkout。第19轮目的：降低未接受KV槽释放的Host成本。将各请求已接受尾行按GPU counts前缀和映射到预留slot列表的连续前段；未使用槽成为单一后缀，worker仅一次slice+allocator.free，消除逐request切片、列表构造和额外torch.cat。这里连续的是reservation列表，实际物理页仍可乱序；不提前写主KV，完整4-depth target确认后才commit。
风险：跨request KV串写、padding/zero-count、Graph重放时offset变化、错误释放已提交槽。验证：commit oracle使用乱序物理slot和request row、不同length/count；capture后改变counts含zero-count并将该行tail设NaN，确认已提交KV逐bit匹配且未提交槽保持sentinel；publication oracle核对释放连续后缀；完整cycle、TP2 greedy/sampling/Host和BS32矩阵。新增GPU cumsum在graph内部，Host计时定义不变。

### 第19轮初验 / 第20轮greedy历史链选择

dfb9765a88：A10原oracle、commit Graph count变更、publication、cycle全部通过；服务启动前0/1被他人进程占用，preflight正确拒绝并退出1，无服务启动/无kill他人。随后A10八卡均占用；A11只读检查八卡也均占用。A12原4/5空闲后运行r19-host/sampling/matrix，clone冻结dfb9765a88；A12满BS8 Host中位TP0/1=.22560/.22121ms，greedyγ BS1/8=3.175/2.966423，均未全面达标。A13只读检查发现2/6约4MiB，需确认无compute进程后用于独立功能开发，避免干扰A12正式配对矩阵。
第17轮dec4 sampling γ BS1/8=3.215190/3.064857，两项达标；与greedy结果一起仅作为显式消融，不替代dec2。第18轮默认dec2 greedy BS8=2.940666；调度预算明显减少首token barrier前已生成token数，但接受率尚未解决。
第20轮目的：避免较新的错误root链覆盖已有正确root链。第13轮BS8非末尾665周期中22次出现current root不匹配最终纠正token、而archive root匹配。仅greedy finish在原有猜测基础上优先选择base==count且root==最终correction的archive后缀，仍以较新匹配链优先；全部候选下一轮重新完整R4验证，不保留旧KV/hidden；sampling完全不变。
风险：绝对position/链优先级；验证cycle oracle添加device law在graph capture后变化的5→4→5→4 root轨迹，要求保留正确[4,6]而不是错误[5,8]，下一周期必须严格接受6再输出7；再跑真实TP2 greedy/sampling/审计。没有宣称该改动必然足够达到γ3.1。

### 第21轮稳定batch输入映射

第20轮473cc5d36尚未GPU验证；将和本轮一同验证，并单独保留两个提交。第21轮目的：避免稳定batch每cycle重复复制相同bank row IDs。每个CycleGraph持有CPU owner_rows tuple，只有成员/顺序/数量变化才更新pinned staging和GPU bank_ids；长度、tokens、masks仍每cycle由GPU bank更新，slots仍更新。相同物理row分配给新request不需要改索引，prefill已经重置该row的bank内容。
风险：重排/缩小batch后stale索引与dummy填充、跨请求row复用。publication oracle增加不变/重排/缩小/恢复的实际_prepare_cycle输入检查；现有cycle oracle覆盖owner复用，真实TP2连续请求覆盖调度/完成路径。预期减少约一次H2D调用，但以未开Profiler的完整Host control实测为准。A12第19轮矩阵仍冻结dfb9765a88；A10/A11均占用，不接触；A13核查后使用空闲2/6开展独立功能验证，避免与A12测量争抢CPU。

### 第21轮结果 / 第22轮AR原始logits审计

2bf9dc7e85：A13空闲GPU2/6上publication和cycle oracle均通过，真实TP2 correctness/sampling驱动exit0，结束后2/6均4MiB且无本任务进程。默认dec2 greedy γ BS1/8=3.175/2.975110，sampling=3.256410/2.915352，BS8均失败。两rank合并的Host BS8中位.210806ms、均值.267239ms、最大1.820161ms，仍未达.2ms；BS1中位.195657ms，但均值.217442ms，不能仅凭中位数称全部通过。计时含首次graph replay初始化；完整摘要远端a13/host-gamma-r21.json。
第19轮A12矩阵2048/BS32已有有效512token warmup和测量（约794tok/s），修复了此前barrier失效；全矩阵未结束，继续冻结dfb9765a88。
第22轮只补诊断：AR audit专用sitecustomize在原生sample_generation之前保存每请求每位置原始top4 logits及全vocab finite检查，保留真实采样不改输出。通过native recurrent plan建立request row映射，不从输出token猜身份；正常服务/矩阵不加载该hook。目的为替换原先LCS幅值代理ULP，仍不把top4一致冒称完整logits一致。风险为hook映射与诊断同步干扰，所有数据仅用于数值审计。先静态核查再同模型AR audit，与同前缀LCS审计对齐；继续保留原γ/速度门槛。

### 第23轮独立重抽proposal补全

第22轮AR/LCS同前缀audit驱动均exit0，原始logits逐位置汇总另行保存。第23轮范围仅runtime.finish与cycle oracle：greedy用已算出的最终verify预测作为旧suffix备选；sampling在失去可复用chain时，从已算出的verify/chain分布选择下一候选的q，再使用本周期从未使用过的独立uniform重新抽样。匹配root的合法chain部分继续保留；所有新增候选都必须经过下一轮完整R4拒绝采样，未提前提交KV，不增加forward、不改dec2/4tick。
条件化依据：给定本周期全部已观察历史，新增q已确定，而新增uniform独立；因此新token条件分布恰为保存的q。q可以来自旧条件前缀，这是proposal质量问题，不改变标准拒绝采样所需的实际proposal所有权。与直接回收已被pivot条件化的旧token不同。不得将贪心suffix直接推广为sampling旧token复用。
风险：未使用uniform索引冲突、绝对位置对齐、q与token不一致；已审查tick0 index5..7在其他路径未用。验证原eager/graph生命周期、3/5token完整联合分布，并新增T1/top-p.7五token联合分布；通过后真实TP2 greedy/sampling/Host。原门槛全部保持，γ改善尚未验证。

### 第23轮结果 / 第24轮Host尾槽归还与首次replay

6933d6facf：A10空闲GPU5的cycle oracle通过，新增top-p0.7五token联合分布通过；A13真实greedy γ BS1/8=3.175/2.962099、sampling=2.988235/2.988235，未通过全部γ门槛。不能把独立重抽的无损分布测试当作接受率提升证明。BS8 Host中位.215036ms、均值.242266ms、最大1.855802ms，replay首次设置出现约1.58ms。
第19轮A12完整矩阵11个有效点保存evidence/r19，2048/BS8、BS16为482.08/644.71tok/s，4096为366.97/453.53tok/s；所有可比baseline都更慢，但数值/γ/Host未全过，仍是diagnostic_not_acceptance。4096/BS32真实KV pool OOM，清理4/5均0MiB。随后Profiler启动被新出现的其他用户进程占用拦下，preflight失败且未启动本任务服务，不终止他人任务。
第22轮初次临时汇总遗漏prefill首token偏移，出现大面积错位；未据此作数值结论。新增compare_raw_audit.py用generated+j+1对齐并断言AR argmax与强制输出均对应参考位置。正确对齐后254/2032位置分叉0/13，均在AR自身raw ULP内；完整top4中心化漂移1.659234/3.602845仍披露。
第24轮目的：减少Host不必要concat及首请求graph实例化。Token allocator新增显式free_unmodified路径：仅调用者保证不再修改索引、且同storage连续邻接时恢复原free list视图；普通free保持复制所有权，sorted/free_group保持旧路径。Timeline仅static且无SpecVQ副作用时允许该优化，其他情况回退标准free。LCS预留索引本身从未写入，只有KV被commit，因此可用该接口。Graph在全部dummy owner时完成一次实际replay，移出首用户周期的CUDA executable上传/实例化成本。
风险：跨allocation误回收、借用mutable view、dynamic timeline/量化release副作用、dummy warmup写入真实state。验证新增CPU allocator用例覆盖连续尾部/中间仍存活owner/不同storage/普通free复制/group deferred/sorted；原publication/cycle oracle回归，再真实Host。没有剔除首次用户周期计时来伪造达标。

### 第24轮验证进展 / 第25轮sampling历史分布候选

11db40d71a：CPU allocator四项测试通过；首次用空CUDA_VISIBLE_DEVICES运行时test_utils导入因空字符串索引失败，改用不存在的设备99隐藏全部GPU后通过，没有更改生产逻辑。GPU publication和完整cycle oracle通过。服务在4/6、随后2/3卡组两次被占用预检拒绝：其他用户在两次检查间启动任务，无本任务服务启动。A10/A11/A12全部有占用，X5两张5090也占用；A13再检查3/4空闲后启动第三次服务尝试，source继续冻结。
第25轮仅继续proposal策略：撤回第23轮未改善贪心γ的verify预测suffix替换，恢复第21轮greedy候选规则。sampling保存两次refinement之前的实际proposal laws，并按绝对位置优先选取root匹配最终correction的旧chain分布；一律使用独立uniform重新抽样其token，不复用被选择条件化的历史token。合法当前chain仍保留原token及原q。全部新q由过去历史决定，fresh uniform独立，下一周期标准拒绝采样负责精确target校正。
风险：archive概率存储/索引、旧分布与新draw混淆、额外sampling scratch和GPU工作；将以已有3/5token及top-p.7联合分布、真实greedy/sampling验证，不用统计正确性代替γ。未改变4tick/dec2/完整target/KV精度或速度评测输入。原始AIME单题与任务1拼接AIME输入的正确性门槛解释已向用户澄清，答复前继续保留冻结输入作为默认，不自行更换失败门槛。

### 第26轮候选来源诊断

第24轮A13 GPU3/4真实Host重试完成：BS8 TP0/1中位.189852/.190532ms、均值.193957/.193617ms，首次replay毫秒级峰值消失；最大.285011/.299022ms仍保留。随后同SHA profiler正在导出，不能将历史GPU清理当作当前释放。第25轮尚未部署。
第26轮只扩展已有SGLANG_LCS_TRACE_LOGITS诊断字段，记录原有archive/current chain的tokens、base和length。目的是在下一周期同一实际前缀上比较第一个draft位置的候选命中，定位greedy来源选择错误，而不是盲目改变优先级。只在既有诊断开关下CPU回读/写日志，正式吞吐关闭；不增加正常生成kernel或修改proposal策略。本轮与第25轮一起验证，但分开提交以保持行为/观测边界。

### 第27轮算子命名空间整理（与算法调优分离）

第26轮远端主clone冻结467f694494做联合分布及真实trace/sampling；dev checkout仍11db40d71a用于已完成Profiler源码映射。新改动仅在本地进行。
按kernel-organization要求，把callable attention、KV commit和GEMM入口归入sglang.kernels.ops对应group；runtime继续持有Graph scratch/request state，模型dispatch仍在SRT。先在原位置将PagedMQAttention调用体的partial/lse/splits显式传参，随后纯移动函数/更新导入，再独立添加lazy KernelSpec。严格按mechanical-refactor-verify分开prepare/move/postpare，搬迁体用重放proof核验，不在搬迁里改变数学、布局、split或tile。
风险为导入/注册入口错位、scratch所有权变化、Triton编译路径变化；通过语法/namespace inventory/注册检查与GPU oracle再验证。源码定位和文档另作最小更新，历史profile和matrix保留原SHA，不用新布局冒充旧实测。

### 第28轮草稿QK算术对齐

第26轮默认dec2真实trace greedy γ BS1/8=3.175/3.010370，sampling=3.135802/2.911175，BS8未达标。候选来源诊断在740个可衔接周期里当前首draft命中654；历史/verify备选仅8个错误存在可挽回候选，单纯替换优先级不足以解释主要损失。用户已明确确认正确性也继续使用任务1冻结输入。
本轮保持verify计算不变，仅将draft MQ1/MQ5最后行的QK乘积语义对齐原生AR的BF16逐元素产品舍入。原Tensor Core tile保留，修正使用已经载入的K，不增加前缀读取；tail draft分数同样舍入。动机为消除已量化的AR/TC算术差异对proposal的影响，不承诺能改善γ；dec2/4tick/拒绝采样/q所有权完全不变。
风险是寄存器/运算开销增加及draft质量可能下降。先FP32 oracle和cycle联合分布，再冻结输入真实greedy/sampling；若无改善则回退本轮数学改动，保留证据。第27轮三个纯迁移的完整chain proof全部PASS；命名空间CPU/GPU回归另行记录。

第27轮GPU回归在A13空闲GPU2完成：oracle、linear、cycle全部exit0。CPU namespace 69通过、1个已有loopvq分组失败；467f694494迁移前Git树已含此目录，未修改该无关模块以掩盖失败。proof完整核验范围467f694494..71f117211，三次迁移全部PASS；prepare参数重构、postpare元数据与路径修正逐项审查记录于evidence/r27/proof/review.md。第24轮profile两组已完整导出、相关三表与Host更新report；当前服务无存活进程后才更新dev checkout用于第28轮。

### 第29轮完整logits与逐层同前缀诊断

此前top4并列审计不能证明完整logits一致。新增仅audit phase可启用的--audit-tensors，保存原始全词表FP32 logits及4×48层BF16输出；AR正常生成，LCS仍显式teacher forcing，逐位置按generated+1对齐。诊断copies录入CUDA Graph并同步保存CPU文件，明确不得用于任何吞吐/Host数字。只TP0存数据，所有张量finite断言；每BS必须覆盖2×BS×127位置，重复/缺失立即失败。
风险：图捕获buffer所有权、不同batch padding/输出位置错位、诊断改变时序。buffer跨图保留单一独立存储，服务禁用overlap；不把保存张量反馈给模型，不改变AR数值路径。用完整输出请求ID与位置映射核对，再定位首个不同层，避免仅从最终top4漂移推测原因。

第28轮e61aea7bf真实服务两阶段exit0，greedy γ BS1/8=3.175/2.975110，sampling=3.135802/2.949202，BS8仍均不达标；本轮未证明总体改善，因此撤回draft QK修正，保留数值/服务结果。R29逐层审计回到R27已通过oracle的数学实现。

R29两服务均正常结束，完整logits采集254/2032位置，argmax分叉0/6且均在AR raw 1-ULP内。初次layer汇总无效：原生AR的advance固定传Python depth=0，实际depth由GPU Timeline映射；初版hook误把四次循环覆盖到同一depth，并按执行row而非request row保存。不得据此声称第0层数学错误或后续层差异。R29补丁在RecurrentRunner.advance仅观测真实GPU depths/req_pool_indices，按owner+depth散射；新增每层position stamp与发布时绝对位置断言，防止stale/重排/未写入记录。LCS另断言保存的full logits top4与原target_top完全相同。重跑单独attempt和目录，不覆盖第一次证据；原tensor-audit-r29.json整体标为invalid_layer_indexing，等待更正。

### 第30轮最终验收配置冻结（用户明确调整验收标准）

用户批准：(1) 默认可切换为已验证的dec4，或在任务1拼接输入上允许dec2 γ≈3.0；(2) 认可1-ULP argmax等价与Host中位/均值<0.2ms；(3) 停止QK rounding微调，完成A12原GPU4/5最终配对验收。采用默认dec4，显式--lcs-decoupled-layers 2仍可做消融；QK已经回退到R27数学实现，不再微调。BF16权重/KV、4tick、TP2、原prompt与512warmup+3次矩阵保持不变。历史raw logits非bitexact、Host最大值超过0.2ms继续如实披露，但不再作为用户已放宽标准下的失败条件。
R29修复后A12空闲0/1上完整同前缀审计结束，254/2032位置argmax分叉0/8，全部在AR raw 1-ULP内，position stamps通过；所有自身GPU资源已释放。A12原4/5仍被他人占用，不能启动最终服务；先在空闲0/1验证最终dec4的greedy/sampling/Host，最终配对驱动等待4/5进程列表清空后自动启动，保留每次等待及启动来源。

### 第31轮仅恢复已经验证的采样策略

最终配置预检查9a465a21b（A12空闲0/1）greedy γ BS1/8=3.256410/3.107034，sampling BS8=3.010370，但BS1=2.886364。第25轮historical q补全改变了采样轨迹，未保住此前dec4的BS1门槛。本轮仅把sampling.finish恢复为第17/21轮已验证的策略：仅保留精确验证root通过的当前chain及其实际q，否则下一块只含exact correction。删除不再使用的archive_probs分配/拷贝，greedy候选规则、所有QK/PV/softmax算子、4tick、Host/allocator路径完全不变。不是新QK或草稿策略搜索。
验证已有eager/graph生命周期、三/五token联合分布与top-p.7联合分布，然后只重跑T1/top-p.7预检查；greedy数学未变，最终原卡组仍完整测量。完整配对runner尚未启动，A12 GPU4/5仍有外部任务，未触碰。恢复后重新冻结最终SHA，保留失败预检查证据。

第31轮最终源码冻结为0ab88db247009f4e3813a8ea9057963737dd8a4e。cycle oracle通过；A12 GPU0/1采样预检查exit0，BS1 γ=254/79=3.215189873，BS8 γ=2032/666=3.051051051，均达到3.0。18条输出均128tokens、非空、无Unicode替换字符，抽查为正常数学推理；服务日志无NaN/Inf提示，此检查不声称监测每层全部hidden。预检查后0/1均0MiB。小型证据见evidence/r31-precheck，先前失败候选汇总另存evidence/final-precheck。

同SHA的final-r31驱动已自动进入原GPU4/5等待状态，两卡UUID锁定，未启动矩阵、未占用任何GPU。汇总脚本compare_five_systems.py仅处理已有JSON，分别生成decode和whole-request E2E五系统表；用第19轮12个容量点验证43个有效基线比较，全部decode领先，但whole-request存在6个较慢比较。该验证不属于最终第31轮吞吐。后续报告文件可以本地整理，远端被测checkout保持0ab88db24直至全部阶段结束。

### 最终验收卡组迁移（用户授权，运行算法不变）

用户明确允许其他GPU跑矩阵。重新检查A10>A11>A12后，A10 GPU0/1均空闲0MiB，优先选择它们；A11全部占用，A12原4/5仍占用。只终止本任务A12等待进程1436054（核实无子服务），未终止任何GPU任务。新卡组固定GPU-28724466-676c-013c-747a-ae88ed3f11ec / GPU-148b5edb-ba34-b6a7-fbdd-17480baea43f。
验收驱动增加显式卡号/UUID及四基线路径，所有源码SHA仍冻结、每阶段检查空闲并清理。顺序为LCS、LoopSpec_fixed、LoopCache、DFlash、AR完整矩阵，然后正确性/Host、采样、同前缀AR审计和Profiler；不把A10结果与旧A12结果拼成配对加速比。四基线复用任务1源码55bd66a5b0（LoopCache官方e8bb649c26）和原驱动/环境。新root独立保存原fixture副本并断言token IDs/模板完全一致。风险为基线参数或环境漏传，通过启动参数逐项核对、静态检查与真实启动验证；不改变任何运行算法、量化、prompt或计时公式。

首次A10驱动164397e58在打印主机名时将nodename属性误写成函数，在模型启动前退出。修正为5eae4d46b，通过五次矩阵和五次验证/Profiler命令的无GPU控制流程检查后，以新attempt final-a10-r31b启动；旧失败日志保留。该提交与0ab88db24的python/sglang无差异。

A10最终LCS矩阵已完成：2048的BS1/2/4/8/16/32为125.238/196.359/330.769/495.495/656.208/838.555 tok/s（decode中位）；4096的BS1/2/4/8/16为121.210/188.273/272.430/369.760/453.273 tok/s，BS32真实KV pool OOM。精确数值以evidence/final-a10/lcs/capacity-results.json为准。逐项核对11个有效cell的512-token预热和3次正式测量，282条正式请求共144384输出tokens；从原始SSE重算decode和整请求吞吐全部一致，无重入或提前结束。申请512个KV token时可用数为0，原execution退出1保留，单独capacity-results标记OOM。LCS cleanup快照GPU0/1均0MiB，随后同卡fixed基线已自动启动；这是LCS阶段清理，不代表全部验收完成后已释放。

fixed同卡矩阵已完成11个有效点，4096/BS32为申请512 token、available=0的真实KV OOM。当前驱动已进入LoopCache。核对发现冻结基线55bd66a5b0中的旧collect_matrix.py尚无任务1后来补充的OOM/双rank审计逻辑，单独汇总将BS32误标missing；原始日志、execution、l4096-b32目录均完整。用被测主repo已有的新版collect_matrix.py重新审计，all_cells_accounted=true，双rank计数及全部测量检查通过。保留旧fixed-matrix-audit.json，正确结果为fixed-matrix-audit-current.json。最终四基线需使用同一新版审计器重新汇总，保留旧结果，不改任何原始测量。
交付驱动本地修正为从自身repo加载新版审计器，同时继续从冻结基线repo加载原run_service.py。此修正仅改变事后分析；运行中的远端checkout保持5eae4d46b，待整个suite结束才同步。当前运行末尾产生的旧paired-baselines.json必须保留并用新版另生成paired-baselines-audited.json，最终五系统报告引用后者。

LoopCache同卡矩阵完成并经新版审计器核验：11个有效点的实际batch等于请求BS，TP双rank计数一致，CUDA Graph实际执行；4096/BS32为invalid_decode_barrier，不能赋予有效吞吐。LCS在11个有效decode点全部领先，倍率1.258821–2.568569。整请求E2E有5个点慢于LoopCache：2048/BS16、32，4096/BS4、8、16。两种口径必须分开报告，不能宣称整请求全面领先。LoopCache阶段cleanup两卡均0MiB，驱动随后启动DFlash；完整suite尚未结束。审计与逐点比值保存evidence/final-a10/loopcache及lcs-vs-loopcache.json。

报告工具补充：compare_five_systems保留各系统三次实测的min/max范围、完整启动来源，并强制五系统物理GPU UUID及公共模型/TP/dtype/长度配置一致，防止跨卡混比。plot_five_systems生成decode/E2E双口径×双输入长度的PNG/SVG/PDF，误差棒表示三次范围而非置信区间，OOM/无效点保持缺口。用历史R19的同A12配对数据验证43个比较、范围包含中位数及跨卡输入拒绝，完成排版视检；预览仅在/tmp且标注历史SHA。最终图必须从本次A10完整五系统数据重新生成。以上只改本地报告工具，不更新运行中远端checkout。

最终A10延迟分解：对5个LCS整请求E2E慢于LoopCache的有效cell，逐项读取三次测量的TTFT/TPOT中位数。LCS均有更低TPOT但更高TTFT：例如4096/BS16为33731.83ms vs 7496.22ms，TPOT为33.80ms vs 41.67ms。这解释了为何decode提升未全部转化为整请求收益，但TTFT含接纳与prefill，不能仅凭此推断具体kernel原因。原始中位数保存evidence/final-a10/loopcache-latency-diagnosis.json，不改源码或计时口径。

报告整理计划：主报告改以最终A10同卡证据为中心；现有历史报告原文归档development-history.md，保留旧失败与限制。当前仅填已完成三系统，DFlash/AR与最终功能/Host/Profile明确待完成。后续由完整审计结果更新，不用历史数据补空缺；此整理不改变运行行为。

DFlash最终同卡矩阵已结束，新版审计器all_cells_accounted=true：10个有效点，2048/4096的BS32均invalid_decode_barrier。所有12个组合共378条正式请求均完成512tokens；不能将无效BS32的原始整请求时间冒充完整BS32并发decode。LCS对10个有效点decode倍率2.771295–7.681707，整请求E2E也全部领先。GPU UUID与公共启动参数一致；服务cleanup两卡均0MiB，随后AR自动启动。证据见evidence/final-a10/dflash及lcs-vs-dflash.json。

最终五系统矩阵收齐：AR11个有效点，4096/BS32真实KV OOM，cleanup两卡0MiB。使用当前新版collect_matrix生成独立paired-baselines-audited.json，all_cells_accounted=true，旧paired-baselines.json保留且不用于结论。五系统60个cell中54有效、3KV OOM、3invalid_decode_barrier；43个有效基线比较全部LCS decode领先，AR倍率2.273378–6.682564。fixed全BS不慢且四个BS8/16≥1.7门槛通过；整请求E2E仍有5个LoopCache较慢点。正式A10图重新生成PNG/SVG/PDF，视检通过，三次min/max不是CI；源码及GPU UUID/公共参数断言通过。驱动继续最终correctness/sampling/audit/profile，矩阵完成不等于全部验收完成。

A10最终正常功能验收完成：greedy γ BS1/8=254/78=3.256410、2032/654=3.107034；sampling=254/79=3.215190、2032/667=3.046477，全部过线。两种模式各18条128tokens；采样解码非空、无替换字符、ID在词表内，预览正常数学文本，日志NaN/Inf匹配0。Host全部380个rank周期中位0.184595、均值0.191821ms；BS1/8各rank中位和均值均<0.2ms。最大0.500051ms，部分过渡BS2/3/4/6统计>0.2ms，BS5中位0.2013ms，完整保留而非删样；outer scheduler仍不在计时区间。两个功能服务结束时各自GPU0/1均0MiB，随后继续同前缀AR/LCS审计；不能把阶段清理当最终释放。

A10最终同前缀审计完成：BS1/8覆盖254/2032位置，argmax分叉0/6，AR raw 1-ULP外分叉0/0，无AR winner缺失于LCS top4。共同top4中心化最大漂移1.659234/3.359610，完整logits非bit-exact，仍按用户明确认可的argmax等价口径报告。AR与LCS audit服务均exit0，阶段清理均释放两卡；之后启动BS8/16最终Profiler。该teacher-forcing审计不用于γ或吞吐。

最终Profiler及清理完成：四份trace通过204 MQ/cycle断言，BS8两个rank均54周期/219087 kernels，BS16均64周期/259659 kernels。TP0 BS8 GEMM38.508%、MQ36.428%、tail2.304%、AllReduce4.625%；BS16分别33.078%、46.012%、2.004%、4.235%。BS8/16统一三表均无过1%阈值的overlap归因项、无中等置信度source-backed fuse匹配；Python源码位置unresolved，未外推优化收益。原始/筛选trace共8文件SHA256已保存。最终suite exit0，GPU0/1均0MiB、无计算进程、31544关闭。completion-audit逐项校验54有效/3OOM/3无效、43decode比较全领先、四个fixed BS8/16门槛、γ、ULP、Host、oracle、四trace、清理、启动脚本语法和runtime与被测SHA无差异。按任务1decode口径验收完成；5个LoopCache整请求E2E较慢及Host/logit边界完整披露，不宣称所有E2E点或所有Host周期通过。
