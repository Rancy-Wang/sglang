# DFlash 10K预算训练与2K评测

截至 2026-12-03T18:03:27.211182+00:00。三模型已完成指定10,000步预算、末步全量验证和权重导出；四个DFlash目录齐备。评测尚未全部通过：20个DFlash格点中14格完成计时、5格Ouro启动失败、1格Huginn KV容量拒绝；14个已计时格点中5格greedy全等、9格有分歧。Inkling四种对照方法的20格全部因计时包装错误失败。不能把这些结果称为全矩阵无损加速。

## 训练与收敛

5层、block_size=16、max_length=3072、anchors=512、loss_decay_gamma=7、BF16、FlexAttention；lr=6e-4，400步warmup，严格10,000步余弦至0，clip=1。使用隔离held-out/fixture的完整源随机采样，**并未遍历6 epoch**。Raven采用8卡同置target+trainer；Huginn与Inkling采用5个producer、3个FSDP SHARD_GRAD_OP trainer，batch2，无CPU saved-tensor offload，保留CUDA缓存。

|模型|步数|global batch|消费样本|完整验证条数|val loss|token accuracy|末三次loss相对范围|平台判据|
|---|---:|---:|---:|---:|---:|---:|---:|---|
|raven|10000|8|80000|1328|3.749813|20.254%|7.237%|未通过|
|huginn|10000|6|60000|1327|3.396371|21.970%|8.081%|未通过|
|inkling|10000|6|60000|1330|3.305684|24.023%|8.243%|未通过|

Raven约96分钟，Inkling约2小时30分钟（含末步验证/保存），Huginn约4小时47分钟。预算完成不等于充分收敛：三者末三次固定256条验证loss范围均超过预先定义的5%，manifest保留converged=false；准确率范围均在3个百分点内。不得擅自延长用户硬停预算。完整训练曲线metrics.jsonl与checkpoint留在远端，最后验证每位置统计见 [VALIDATION_TOKEN_POSITIONS.csv](VALIDATION_TOKEN_POSITIONS.csv)，其teacher-forced token/prefix accuracy不是下表decode接受率。Ouro沿用原10K权重，无本次重训或新验证loss。

## 指标定义和运行边界

L=2048、每请求128输出、B=1/2/4/8/16、两次重复取算术均值及[min,max]，warmup后计时。greedy temperature=0/top_k=1/top_p=1/ignore_eos=true/seed=0；完整R32 position初始化，Inkling完整3passes。原fixture token IDs直接复用，不重新套模板。SGLang TP1、context4096、mem0.90、禁radix、page1、chunked_prefill8192、triton attention、pytorch sampling、禁overlap、decode full graph/prefill disabled，native BF16无invariant。DFLASH block16。

whole decode从prefill首token之后计时，分子127×B；live_B仅满批窗口；E2E按128×B。accept_length=127×B / sum(per-request verify_cycles)。每个active request-cycle固定15个nominal proposal slots；accept_rate_pct=100×accepted_draft_tokens/nominal_proposal_slots，不含bonus，接受计数保留最终输出截断前的已接受前缀，因而不能简单用gamma−1反推。CSV保留计数与两次原值范围。

SGLang prefill来自单独启用scheduler timing的诊断pass，主throughput未开计时hook；TTFT不替代prefill。Inkling为standalone同步cohort，prefill包括必要context transfer/projection，graph setup不计入计时，与SGLang服务边界不同。只在同GPU同framework配对AR计算speedup。分歧格点speedup仅为所观测路径的计时比，不是无损加速结论。

## 四模型DFlash矩阵

吞吐单位tok/s。匹配数合并两次repeat；失败格点为未测而非0。

|模型|主机/框架|B|whole decode 均值[min,max]|accept length|accept rate %|verify cycles均值|同卡AR比|greedy匹配/请求|状态|
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
|ouro|a10/sglang|1|—|—|—|—|—|—|optimized_profile_rejection|
|ouro|a10/sglang|2|—|—|—|—|—|—|optimized_profile_rejection|
|ouro|a10/sglang|4|—|—|—|—|—|—|optimized_profile_rejection|
|ouro|a10/sglang|8|—|—|—|—|—|—|optimized_profile_rejection|
|ouro|a10/sglang|16|—|—|—|—|—|—|optimized_profile_rejection|
|raven|a10/sglang|1|38.73 [38.72, 38.73]|2.646|11.389|48.0|1.151|2/2|exact|
|raven|a10/sglang|2|66.33 [66.32, 66.34]|2.442|9.936|104.0|0.986|4/4|exact|
|raven|a10/sglang|4|124.47 [124.44, 124.50]|2.515|10.429|202.0|0.955|8/8|exact|
|raven|a10/sglang|8|154.65 [154.58, 154.72]|2.466|9.935|412.0|0.648|12/16|strict_mismatch|
|raven|a10/sglang|16|212.23 [209.24, 215.21]|2.513|10.418|808.5|0.506|32/32|exact|
|huginn|a12/sglang|1|26.71 [26.71, 26.71]|2.702|11.348|47.0|2.110|2/2|exact|
|huginn|a12/sglang|2|34.21 [34.21, 34.22]|2.396|9.308|106.0|1.420|0/4|strict_mismatch|
|huginn|a12/sglang|4|49.33 [48.90, 49.76]|2.238|8.459|227.0|1.150|0/8|strict_mismatch|
|huginn|a12/sglang|8|73.12 [72.82, 73.41]|2.238|8.399|454.0|0.981|8/16|strict_mismatch|
|huginn|a12/sglang|16|—|—|—|—|—|—|KV_capacity|
|inkling|a10/standalone|1|38.83 [38.81, 38.85]|1.764|5.185|72.0|0.830|0/2|strict_mismatch|
|inkling|a10/standalone|2|59.46 [59.46, 59.47]|2.048|6.989|124.0|0.797|2/4|strict_mismatch|
|inkling|a10/standalone|4|76.27 [76.27, 76.27]|1.888|5.973|269.0|0.643|4/8|strict_mismatch|
|inkling|a10/standalone|8|129.48 [129.48, 129.48]|1.910|6.115|532.0|0.570|8/16|strict_mismatch|
|inkling|a10/standalone|16|180.43 [180.39, 180.47]|1.875|5.855|1084.0|0.429|16/32|strict_mismatch|

## DFlash时间与其余吞吐

均值[min,max]，时间单位秒。完整60格（含所有AR和失败对照）见 [MATRIX_DFLASH_2K.csv](MATRIX_DFLASH_2K.csv)。

|模型/B|live_B tok/s|E2E tok/s|prefill s|whole decode s|E2E s|
|---|---:|---:|---:|---:|---:|
|ouro/1|—|—|—|—|—|
|ouro/2|—|—|—|—|—|
|ouro/4|—|—|—|—|—|
|ouro/8|—|—|—|—|—|
|ouro/16|—|—|—|—|—|
|raven/1|38.73 [38.72, 38.73]|35.38 [35.37, 35.39]|0.3345 [0.3342, 0.3347]|3.2793 [3.2787, 3.2798]|3.6179 [3.6168, 3.6190]|
|raven/2|70.08 [70.07, 70.10]|56.84 [56.84, 56.85]|0.6688 [0.6688, 0.6689]|3.8291 [3.8285, 3.8297]|4.5036 [4.5030, 4.5042]|
|raven/4|134.70 [134.14, 135.26]|96.27 [96.27, 96.28]|1.2312 [1.2302, 1.2321]|4.0812 [4.0804, 4.0821]|5.3182 [5.3179, 5.3185]|
|raven/8|154.77 [154.54, 155.00]|114.00 [113.99, 114.01]|2.4078 [2.4054, 2.4102]|6.5697 [6.5667, 6.5727]|8.9824 [8.9819, 8.9829]|
|raven/16|216.60 [215.08, 218.12]|142.64 [141.16, 144.13]|4.7778 [4.7632, 4.7924]|9.5765 [9.4419, 9.7112]|14.3592 [14.2099, 14.5085]|
|huginn/1|26.71 [26.71, 26.71]|21.98 [21.97, 21.98]|1.0640 [1.0634, 1.0646]|4.7552 [4.7548, 4.7556]|5.8240 [5.8225, 5.8255]|
|huginn/2|37.95 [37.95, 37.96]|26.77 [26.77, 26.77]|2.1414 [2.1384, 2.1445]|7.4240 [7.4228, 7.4253]|9.5630 [9.5620, 9.5640]|
|huginn/4|57.77 [57.03, 58.50]|35.35 [35.15, 35.54]|4.1798 [4.1717, 4.1879]|10.2989 [10.2084, 10.3893]|14.4851 [14.4052, 14.5649]|
|huginn/8|84.72 [84.29, 85.15]|46.06 [45.99, 46.13]|8.3404 [8.3136, 8.3673]|13.8960 [13.8404, 13.9516]|22.2325 [22.2003, 22.2647]|
|huginn/16|—|—|—|—|—|
|inkling/1|38.83 [38.81, 38.85]|31.73 [31.73, 31.74]|0.7633 [0.7619, 0.7646]|3.2705 [3.2686, 3.2724]|4.0338 [4.0333, 4.0343]|
|inkling/2|70.13 [70.11, 70.14]|44.29 [44.24, 44.33]|1.5091 [1.5032, 1.5150]|4.2716 [4.2712, 4.2720]|5.7807 [5.7744, 5.7869]|
|inkling/4|98.96 [98.96, 98.96]|52.91 [52.91, 52.91]|3.0159 [3.0157, 3.0161]|6.6608 [6.6605, 6.6610]|9.6766 [9.6762, 9.6771]|
|inkling/8|167.06 [167.05, 167.06]|74.24 [74.15, 74.33]|5.9462 [5.9300, 5.9624]|7.8468 [7.8467, 7.8470]|13.7930 [13.7767, 13.8094]|
|inkling/16|236.09 [236.04, 236.13]|87.63 [87.59, 87.66]|12.1091 [12.1022, 12.1159]|11.2621 [11.2597, 11.2644]|23.3711 [23.3620, 23.3803]|

## Greedy分歧与失败

[GREEDY_DIVERGENCES.csv](GREEDY_DIVERGENCES.csv)逐请求列出repeat、0-based首次分歧位置、AR/candidate token及长度。Raven B8两次均6/8匹配，请求3/7在token7分歧（353→9）；其余四档通过。Huginn B1通过，B2/4/8分别合计0/4、0/8、8/16匹配。Inkling B1/2/4/8/16分别0/2、2/4、4/8、8/16、16/32匹配；B1首分歧103，其他档主要45/114。尚未做逐分歧数值归因，不能据native BF16直接宣称仅为舍入误差。

- Ouro DFlash B1/2/4/8/16：模型加载前被optimized profile白名单拒绝，错误为“requires Triton with AR, LoopSpec or LCS-v2”；不是OOM。AR五档成功。需修正kv_cache_hook.py并验证，不通过换profile掩盖。
- Huginn B16：AR KV容量24724、DFLASH22152，均不足34880；configured_kv_capacity_limit，未修改B/L/gen_len，无有效吞吐或parity。
- Inkling LCS_v2/LCSH/LoopCache/Floodgates全部五档：LegacyTrace.instrument编译装饰函数时globals不包含torch，NameError；在warmup前失败，无可报告的吞吐或接受率。需检查inspect.unwrap后的源函数与globals一致性。
- Inkling初次relay评测因cwd不在Git仓库失败；保留原日志，从固定repo cwd以原源码原参数运行后，AR/DFlash完成，四种旧方法暴露上述独立问题。
- 本次60格中33格有计时、25格启动/包装错误、2格KV容量拒绝；未观测到额外CUDA OOM，不将容量拒绝改名为OOM。

## 参考窗口并列比较

参考为2026-12-03-lcs-opt-and-6method-2k/MATRIX_A10_GPU6.csv（SHA256 3a0679f4f0024c37343e5362fff53cab644e66765b838b0248177f3e574e4dae）。参考GPU6与当前A10/A12 GPU0不同；下表仅并列，**不跨卡或框架拼接加速比**。†为strict_mismatch或其他非exact质量状态；历史完整质量标签保留在 [REFERENCE_COMPARISON.csv](REFERENCE_COMPARISON.csv)。历史LoopCache/Floodgates属于不同框架/计时口径，沿用原RESULTS.md边界说明，不在此伪作同框架排名。

|模型/B|参考SG AR|参考LoopSpec|参考LCS|参考LCSH|当前DFlash|当前质量|
|---|---:|---:|---:|---:|---:|---|
|ouro/1|36.94|102.18|128.71|199.50|—|not_measured|
|ouro/2|72.48|149.49†|240.34|295.79|—|not_measured|
|ouro/4|126.41|181.29†|334.19†|356.13†|—|not_measured|
|ouro/8|197.81|205.17†|520.37†|654.94†|—|not_measured|
|ouro/16|277.68|254.04†|769.85†|796.94|—|not_measured|
|raven/1|33.45|118.28|174.57|162.06|38.73|exact|
|raven/2|66.52|164.13|321.15|315.34|66.33|exact|
|raven/4|129.63|219.63|557.92†|509.48†|124.47|exact|
|raven/8|236.31|267.01|912.79|837.14|154.65|strict_mismatch|
|raven/16|415.75|314.82†|1192.95†|1076.41|212.23|exact|
|huginn/1|12.57|39.12|65.89|61.79|26.71|exact|
|huginn/2|23.92|41.89†|80.82†|75.32†|34.21|strict_mismatch|
|huginn/4|42.54|56.28†|124.94†|123.16†|49.33|strict_mismatch|
|huginn/8|73.89|—|200.03†|198.09†|73.12|strict_mismatch|
|huginn/16|—|—|—|—|—|not_measured|

## Provenance与权重

运行时固定SGLang SHA 4c19ddd28fa08f697ab5db64320e3eabc04458d9，checkout /homes/ruoxi07/repo/sglang-dflash-01a23b07-r13；SpecForge SHA 40d8feffdc7ef77a38278802301981897bb6f250，保留原有未提交文件。报告后续提交不代表重新运行模型。A10 GPU0=GPU-28724466-676c-013c-747a-ae88ed3f11ec；A12 GPU0=GPU-5a664f81-ad65-8947-c6c2-cbb7b4b50d4e。SGLang环境为tp2-20261106/environment/venv，torch2.14.1+cu130；trainer为anaconda3/envs/spec，torch2.11+cu130，均CUDA13 compat；Inkling standalone环境为inkling2-lcs-20261203/venv，torch2.8+cu128。每格provenance在CSV，准确命令/launch.json及server/worker日志在source对应目录。

|模型|推理目录|config SHA256|model SHA256|manifest SHA256|fixture SHA256|
|---|---|---|---|---|---|
|ouro|/homes/ruoxi07/models/Ouro-2.6B-Thinking-DFlash|53f5bda531f90430a379a69a4ee68df1ffbe5e09ca96d00225bce6e3843d418d|d7757a0958fe3d62df63baf3451457df4f0f05f0a3f949cf9ca70e44cbf9067c|04fe50b6147590126c9092c18d242ce4cc4f96e63f7a255603a44051e9f391da|47df8be5bd52db10f68483980e22019a989fe32a9d260bc726e05ef790c0ec40|
|raven|/homes/ruoxi07/models/Raven-Llama-3.2-DFlash|062b9aa6af6404d489f9837811d691c22ff5a7e13d9f91ce9d0ed01aae941e0c|6b4418b67faf3a809f7771d8d299f368855e0a786d168b7e1fa6286a400eb10d|8a655bd8fcfea40ec21981e9b27f2fadab70ac1d843a7556f2f945a0b82c270d|0d0aa5c01f31e75a7eb9b3a452cbdc1a56cee82b2493a7434a9f7520931a2f23|
|huginn|/homes/ruoxi07/models/Huginn-3.5B-DFlash|61131787e4cfe2c7e2520cb5205f3ed3b91261680fcc92dbc69402a1547d5568|9bab9bd1f471c3c751753a631ec8113dc56104f5fbff42349313900d7bdc9c59|18ebdd58e4700be1ac91861d631916153511ad6c855fc161d0f2bbb02f26c017|7965fb761fb145599d382e98f928be435a9ce87409db632df389d38af3e1f18a|
|inkling|/homes/ruoxi07/models/Inkling-2-Mini-DFlash|5c766210d1c880fd3f0368a535526867e3b7501124a59920632c99e003682ac1|b84499d060abe04c0f07b3b265163910c9bfe7de3e231c99e1856cc105568cd9|ee32b08516e8ffe0922000499b1cea2b353e4b4c44cb6429fc24e07c12b149f3|2fa4c9126e0c3791e25fa0a79717a63ca4c75ca59e63bc2ed2782fceb4e57c95|

Ouro源目录保留，复制时三文件SHA相同、目标可读；原训练SpecForge SHA af1c3f3868e0ad1d1bc4a3bc4c577f2c9d3fa7b5。新模型manifest记录target taps、feature/embedding/head语义、训练budget、完整验证及日志SHA；Inkling不是官方mtp.safetensors。

|模型|taps|feature semantics|训练曲线日志|
|---|---|---|---|
|raven|1,50,99,148,197|zero-based full-depth unrolled block OUTPUT before extra stage/final norm|/homes/ruoxi07/experiments/loopspec/2026-12-03-specforge-full-dflash-2k/ouro-aligned-raven-a10/metrics.jsonl|
|huginn|1,33,65,97,129|zero-based full-depth unrolled block OUTPUT before extra stage/final norm|/homes/ruoxi07/experiments/loopspec/2026-12-03-specforge-full-dflash-2k/ouro-aligned-huginn-a12/metrics.jsonl|
|inkling|5,17,23,41,48|logical visit INPUT at 5/17/23/41; final normalized OUTPUT at 48|/homes/ruoxi07/experiments/loopspec/2026-12-03-specforge-full-dflash-2k/ouro-aligned-inkling-a10/metrics.jsonl|

所有远端产物根目录：/homes/ruoxi07/experiments/loopspec/2026-12-03-specforge-full-dflash-2k。Ouro/Raven评测final-a10-gpu0；Huginn final-a12-gpu0；Inkling final-a10-gpu0-inkling-cwd。旧251K方案产物full-raven-a10/full-huginn-a12保留。原始聚合JSON round13/completed-evaluation-audit.json SHA256=395a8582293fd5cc4bcaf67e456e3abd9e6f0835be4f2081c5d6635eef107291；本地证据摘要去掉重复token/event数组，完整原始结果仍在远端。

A10与A12八卡在本次收尾检查中全部0MiB，完整时间戳与GPU UUID见evidence/round13/final-resource-check.json；先前18:02:57Z亦均空闲。所有本任务训练/评测进程已结束，SSH ControlMaster保留，不占GPU。代码预算13/13已耗尽，Ouro兼容修复与Inkling计时包装修复尚未授权；当前报告记录实际结果，不表示任务全部验收完成。
