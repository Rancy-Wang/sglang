# A10 同卡 Profile 与历史回溯

状态：阶段 1。Round 2 已取得下列同卡参考数据；运行时仍为 Round 1。历史二分、waterfall、优化和 Gate A/B 尚未完成。

## 固定口径

- GPU：A10 GPU0，UUID `GPU-28724466-676c-013c-747a-ae88ed3f11ec`，A100-SXM4-80GB。
- 解释器：原 conda Torch2.8.0+cu128 与指定 venv Torch2.14.1+cu130 分开配对。
- e38 三模型 fixture 各4条2048-token输入；完整 IDs 随每次结果保存，较大B重复4条输入。
- 性能无 invariant、无 profiler；诊断 profile 独立运行。Standalone 保留累计提交阈值，服务保持逐请求128输出，不能直接当同一停止口径。
- Ouro完整R4，Raven/Huginn完整R32。R32原Standalone显式随机状态池与服务position初始化分别标记。

## 已核对的历史事实

1. `0ab88db24` 默认无条件安装 invariant GEMM；现有 Dec1报告是TP2/512输出，AR使用另一个冻结SHA。不能由其表格推导TP1/native/128输出优于Standalone。
2. `4473cdaad` 把 invariant linear 改成显式诊断开关，恢复native BF16路径；这是实现变化证据，尚不是本次性能二分结果。
3. Round1 OuroB16 LCS whole673.65/live722.27/gamma3.136，但strict token parity有8/16 mismatch。DSpark B3b16/16通过，DFlash4/16 mismatch，b2b3b目录未保存parity。需独立1-ULP/branch-stop门禁。
4. 69.5ms是全程gamma与live-B吞吐反推值；不是直接event周期。AR57.3ms也由吞吐反推，二者统计窗口有差异。实测waterfall必须另取同批同周期。

## 待测交付

历史各SHA同卡重测与回退区间、exclusive kernel waterfall与周期残差、attention微基准、GEMM/Markov/phase/host/SSE消融、四种停止计时口径、逐轮收益和Gate A/B均待执行。未测项不得标通过。

## 新实测：原 Torch2.8.0+cu128 / A10 GPU0

入口提交 `20d728b45`。各值为两次无 profiler 测量的范围；源函数、完整输出及 fixture 保存在远端 `profile_r2/standalone-t28-{model}/`。吞吐使用原累计提交停止口径，不能直接与服务逐请求128停止等同。

| 模型 | B | AR tok/s | LCS tok/s | Hybrid tok/s | LCS gamma | Hybrid gamma |
|---|---:|---:|---:|---:|---:|---:|
| Ouro | 1 | 38.828–38.830 | 144.57–144.74 | 201.34–203.93 | 3.611 | 5.542 |
| Ouro | 8 | 175.903–175.923 | 617.64–618.21 | 681.41–681.59 | 3.237 | 4.169 |
| Ouro | 16 | 226.027–226.200 | 804.76–804.88 | 869.09–870.31 | 3.165 | 4.169 |
| Raven | 1 | 23.826–23.911 | 114.35–114.39 | 115.97–117.00 | 7.278 | 7.529 |
| Raven | 16 | 218.159–218.167 | 948.33–951.02 | 884.36–885.07 | 7.250 | 7.236 |

Ouro B1 三方法前128 token一致；B8 LCS/Hybrid在重复prompt索引3的行从token11开始不一致；B16 LCS有8/16行在token10/26开始不一致。此处仅记录strict差异，尚未裁定1-ULP。Raven B16 LCS有4行只产生123 token，Hybrid有4行只产生124 token；其已产生前缀一致不能写成每请求128-token parity通过。

旧环境 Ouro B16 与用户历史 A12 数值接近，因此硬件差异并不能解释所述大幅差距；这一结论仅限已测形状及旧环境。新环境尚未配齐，不能提前把差距归为 cuBLAS。

### 新环境兼容性

旧 Ouro 脚本硬编码加载 Python3.11 扩展，在 Python3.12.15 下报 ABI mismatch。已从原始未改动 `.cpp/.cu` 在任务目录 `profile_r2/extension-t214/` 编译新扩展：首次因 ninja 未在 PATH exit1；加入现有 venv/bin 后编译 exit0。未修改原参考 `.so`，显式加载适配尚待下一轮。
