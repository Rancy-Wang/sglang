# Dory 4B BF16 · 四圈 per_loop

测量提交 `bf1cafaf01183e088bab159d13af381b31f064e0`，已验证的运行时代码 `87f3e952e837af736fcb39a997f9dd1a692963b7`。A13 同 UUID 配对。已测 0/114 个方法分段，Greedy 首差 0 行。

HTTP 流式，预热 32，正式至多 128 个新 token，停止 ID 2 和 11。Greedy 使用 T=0、k=1，Sampling 使用 T=1、p=0.7、k=-1。按最后一行首 token 到最后一行结束计算整批吞吐，活跃吞吐只计所有行同时解码的区间。每行周期发出量为去除各行首 token 后的输出数除以活跃行周期数。LoopSpec 的流水步可以没有提交，LCS 按整块周期计。尾批单独配对，详见 main-summary.csv。

原始数据 `/homes/ruoxi07/local/lcs/data_for_paper/bf1cafaf01183e088bab159d13af381b31f064e0/dory/groups`，服务证据 `/homes/ruoxi07/experiments/loopspec/2026-12-19-dory-loop4/bf1cafaf01183e088bab159d13af381b31f064e0/services`。

| 模式 | 数据集 | 设定 B | 分段 | 实际 B | 卡 | 方法 | 整批 tok/s | 同卡倍率 | 每行周期发出 | 首差 |
|---|---|---:|---|---:|---:|---|---:|---:|---:|---:|
