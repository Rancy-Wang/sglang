# A10 同卡 Profile 与历史回溯

状态：阶段 1，尚无本次新 GPU 性能数据。Round 2 是独立测量入口；运行时仍为 Round 1。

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
