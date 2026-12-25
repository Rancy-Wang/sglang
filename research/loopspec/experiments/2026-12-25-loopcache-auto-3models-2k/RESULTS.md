# LoopCache auto · Greedy 2048

运行提交 `7571935bdebaff816f67691690046e0028a350e1`，0/42 单元，0/108 方法段，含 0 个 AR 容量不足段。

六集均按 prompt 长度小于 8192 选用 M1，无批量切换。Huginn 和 Raven 使用官方 tuned M1 参数。Dory 为 SGLang 原生扩展，官方未支持。整批 tok/s 采用总 decode token 与总秒数的商。尾批独立，倍率仅用同 UUID 同输入 AR。

|单元|段|方法|状态|GPU|tok/s|倍率|M|γ/tick|深度等效 γ|首差|停止差|
|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|
