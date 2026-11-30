# 后续优化 reader 接入设计（尚未实施）

首版 specvq.py 是审计用的直接 Triton reader。它使用近 HF 的 BF16 中间舍入，不等价于已优化的 standalone 官方 VQ / VQ+ reader；不能将它冒充旧 reader 的性能。完整性能阶段应恢复对应的已验证 CUDA 算术和访问布局。

## 纯 VQ

复用 official_quant_cuda 的 R1 CUDA source，新增 per-row depth 指针及 codebook depth stride，在每个 CTA 中把 K_CB/V_CB 平移到该行的 loop depth；index 仍只按 base-layer 选择，四深度共享。不能直接用现有 R2，因为它给一个 block 的两行共享单一 depth 的表。

metadata 一次构造 quant CSR、HP CSR、每行 depth、full length；quant CSR保留稳定 logical id；HP CSR通过 hp_map，编码为 hp_local + depth * 48 * hp_size，以现有 official_hp 的 base-layer HP view 直接寻址，无需解压历史。HP numerical path及 split/reduce保持不变。quant splits 用 R1合同（48，上限CAP2048，occupancy2waves），HP12。metadata仅每个core的base-layer0更新。

## VQ+

优先复用当前接受的 residual payload source / R1 fallback，增加 depth tensor，CTA开头平移每行的 codebook、residual、scale 指针。HP地址由metadata编码depth，index只按base选择。保留当前INT4/group32/FP16 scales、pre-RoPE FP32重建以及BF16旋转后的K/V舍入，不能采用首版reference中“先BF16舍入残差重建值”的近似。

HP+quant全序列表在metadata生成。恢复 page-head residual物理布局：quant_size须ceil8，编码传paged=2，任意logical token仍可scatter到对应页位置；分支不参与量化。payload仅在原来已接受的batch regime启用，其他混合lane批次保留R1，不把未经测量的拓扑扩展叫作优化完成。

## 验证门槛

分别与原 standalone reader 按depth分行计算的结果对照（相同Q、codebook、CSR位置、HP窗口和残差），包含空/padded、不同depth、不同seq len、32769/40960、Graph replay及slot复用。独立dense重建oracle与旧reader误差标准沿用。恢复CUDA后重新做TP2服务token检查。使用 profiler确认生产调用落到新CUDA适配，最后在无profiler时计时。

## 数值问题（当前正在检查）

第3轮：旧BF16 CDB也存在AR B1 vs B2的greedy输出差异。第4轮固定core graph为8行用于诊断，不能用人为padding后的AR速度当原始BF16基线。需要区分core GEMM、LM head形状及attention归约拓扑；不能通过变更prompt、忽略分歧或只检查能生成来通过。
