# LoopCache auto · Greedy 2048

运行提交 `7571935bdebaff816f67691690046e0028a350e1`，21/42 单元，52/108 方法段，含 1 个 AR 容量不足段。

六集均按 prompt 长度小于 8192 选用 M1，无批量切换。Huginn 和 Raven 使用官方 tuned M1 参数。Dory 为 SGLang 原生扩展，官方未支持。整批 tok/s 采用总 decode token 与总秒数的商。尾批独立，倍率仅用同 UUID 同输入 AR。

|单元|段|方法|状态|GPU|tok/s|倍率|M|γ/tick|深度等效 γ|首差|停止差|
|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|
|huginn-greedy-MT-Bench-b1|full|ar|complete|a12/7|13.0054|1.0000|—|—|—|0|0|
|huginn-greedy-MT-Bench-b1|full|loopcache|complete|a12/7|28.9909|2.2291|1|0.2007|6.4223|79|67|
|raven-greedy-MT-Bench-b1|full|ar|complete|a13/7|34.1566|1.0000|—|—|—|0|0|
|raven-greedy-MT-Bench-b1|full|loopcache|complete|a13/7|163.3332|4.7819|1|0.8153|26.0903|73|32|
|dory-greedy-MT-Bench-b1|full|ar|complete|a13/7|32.1716|1.0000|—|—|—|0|0|
|dory-greedy-MT-Bench-b1|full|loopcache|complete|a13/7|60.8466|1.8913|1|0.8747|3.4988|158|43|
|huginn-greedy-HumanEval-b1|full|ar|complete|a13/6|13.0784|1.0000|—|—|—|0|0|
|huginn-greedy-HumanEval-b1|full|loopcache|complete|a13/6|31.5995|2.4162|1|0.2187|6.9984|34|25|
|raven-greedy-HumanEval-b1|full|ar|complete|a13/1|35.1215|1.0000|—|—|—|0|0|
|raven-greedy-HumanEval-b1|full|loopcache|complete|a13/1|178.4624|5.0813|1|0.8652|27.6878|93|34|
|dory-greedy-HumanEval-b1|full|ar|complete|a13/5|32.8253|1.0000|—|—|—|0|0|
|dory-greedy-HumanEval-b1|full|loopcache|complete|a13/5|64.3712|1.9610|1|0.9140|3.6559|164|42|
|huginn-greedy-HumanEval-b2|full|ar|complete|a13/6|14.8222|1.0000|—|—|—|0|0|
|huginn-greedy-HumanEval-b2|full|loopcache|complete|a13/6|35.6726|2.4067|1|0.2140|6.8475|35|25|
|raven-greedy-HumanEval-b2|full|ar|complete|a13/1|56.6142|1.0000|—|—|—|0|0|
|raven-greedy-HumanEval-b2|full|loopcache|complete|a13/1|235.6972|4.1632|1|0.8667|27.7354|88|40|
|dory-greedy-HumanEval-b2|full|ar|complete|a13/5|58.9209|1.0000|—|—|—|0|0|
|dory-greedy-HumanEval-b2|full|loopcache|complete|a13/5|108.8632|1.8476|1|0.9137|3.6546|163|38|
|huginn-greedy-HumanEval-b4|full|ar|complete|a13/5|17.4645|1.0000|—|—|—|0|0|
|huginn-greedy-HumanEval-b4|full|loopcache|complete|a13/5|42.2064|2.4167|1|0.2203|7.0496|34|23|
|dory-greedy-HumanEval-b4|full|ar|complete|a13/2|111.8278|1.0000|—|—|—|0|0|
|dory-greedy-HumanEval-b4|full|loopcache|complete|a13/2|180.6618|1.6155|1|0.9150|3.6602|164|41|
|huginn-greedy-MATH-500-b1|full|ar|complete|a12/6|13.0611|1.0000|—|—|—|0|0|
|raven-greedy-MATH-500-b1|full|ar|complete|a13/1|35.6628|1.0000|—|—|—|0|0|
|raven-greedy-MATH-500-b1|full|loopcache|complete|a13/1|170.9904|4.7946|1|0.7996|25.5881|283|213|
|dory-greedy-MATH-500-b1|full|ar|complete|a12/5|32.8229|1.0000|—|—|—|0|0|
|huginn-greedy-MATH-500-b2|full|ar|complete|a13/4|17.2116|1.0000|—|—|—|0|0|
|huginn-greedy-MATH-500-b2|full|loopcache|complete|a13/4|40.5425|2.3555|1|0.2172|6.9488|251|188|
|raven-greedy-MATH-500-b2|full|ar|complete|a13/6|45.9646|1.0000|—|—|—|0|0|
|raven-greedy-MATH-500-b2|full|loopcache|complete|a13/6|205.6964|4.4751|1|0.7975|25.5203|282|217|
|dory-greedy-MATH-500-b2|full|ar|complete|a13/3|55.2807|1.0000|—|—|—|0|0|
|dory-greedy-MATH-500-b2|full|loopcache|complete|a13/3|102.2045|1.8488|1|0.9089|3.6357|496|217|
|huginn-greedy-MATH-500-b4|full|ar|complete|a12/3|24.5190|1.0000|—|—|—|0|0|
|raven-greedy-MATH-500-b4|full|ar|complete|a13/6|65.4800|1.0000|—|—|—|0|0|
|raven-greedy-MATH-500-b4|full|loopcache|complete|a13/6|252.6193|3.8580|1|0.7920|25.3446|286|214|
|dory-greedy-MATH-500-b4|full|ar|complete|a12/7|103.0825|1.0000|—|—|—|0|0|
|dory-greedy-MATH-500-b4|full|loopcache|complete|a12/7|168.7565|1.6371|1|0.9100|3.6399|494|225|
|raven-greedy-MATH-500-b8|full|ar|complete|a13/3|103.4589|1.0000|—|—|—|0|0|
|dory-greedy-MATH-500-b8|full|ar|complete|a13/7|198.8576|1.0000|—|—|—|0|0|
|dory-greedy-MATH-500-b8|full|loopcache|complete|a13/7|269.8151|1.3568|1|0.9086|3.6346|490|216|
|dory-greedy-MATH-500-b8|tail|ar|complete|a13/7|108.4422|1.0000|—|—|—|0|0|
|dory-greedy-MATH-500-b8|tail|loopcache|complete|a13/7|179.2408|1.6529|1|0.9104|3.6415|4|1|
|huginn-greedy-MATH-500-b16|full|ar|capacity|a13/5|—|—|—|—|—|—|—|
|huginn-greedy-MATH-500-b16|full|loopcache|blocked_ar|a13/5|—|—|—|—|—|—|—|
|huginn-greedy-MATH-500-b16|tail|ar|complete|a13/5|31.4674|1.0000|—|—|—|0|0|
|huginn-greedy-MATH-500-b16|tail|loopcache|complete|a13/5|67.4362|2.1430|1|0.2230|7.1362|3|2|
|huginn-greedy-MBPP-b1|full|ar|complete|a12/3|13.2149|1.0000|—|—|—|0|0|
|huginn-greedy-MBPP-b1|full|loopcache|complete|a12/3|29.4704|2.2301|1|0.1973|6.3125|132|113|
|raven-greedy-MBPP-b1|full|ar|complete|a13/2|35.4897|1.0000|—|—|—|0|0|
|raven-greedy-MBPP-b1|full|loopcache|complete|a13/2|168.8644|4.7581|1|0.7998|25.5944|389|222|
|dory-greedy-MBPP-b1|full|ar|complete|a12/4|32.7969|1.0000|—|—|—|0|0|
|huginn-greedy-GSM8K-b1|full|ar|complete|a12/0|13.2930|1.0000|—|—|—|0|0|
