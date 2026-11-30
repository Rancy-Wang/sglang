# LoopVQ attention optimization and residual codesign

Evidence cutoff: 2026-11-30, after completed F20 qualification and C11. The fixed-format investigation used its 20-round allowance; codesign completed 11 rounds within its separate 20-round allowance. All required runs described as completed below have finished. Production defaults have not been promoted. Historical experiments retain their original identities and are not counted as new successes.

## Result

**Fixed residual format:** F18 is the fastest validated exact candidate in the principal B16/N2048 operator screen. Its monitored A13 latency is **111.894–111.970 microseconds**, versus **101.338–101.606 microseconds** for original VQ in the same run: a **10.20–10.48% latency overhead**. It reduces current VQ+ latency by about 12.5%, but does not meet the 3% operator target. Its BUS2 service median is **405.0224 tokens/s**, 8.89% above the same-machine current VQ+ median of 371.9665 tokens/s. The first matched A13 service run measures F18 at **404.9800 tokens/s** versus original VQ at **413.4674 tokens/s**, a **2.0527% deficit**, meeting the service target. Raw-event recomputation verifies all nine samples; both TP hook identities and same-format lifecycle/wide references pass. The first run's monitor covers every timing window but not the initial F18 startup. [First-run audit](../evidence/f20-service-a13-first-audit.json). The extension-link-corrected reverse-order repeat measures F18 at **404.86595 tokens/s** and original VQ at **413.65952 tokens/s**, a **2.12580% deficit**; BF16 measures **412.37579 tokens/s**. All three arms and the final raw-event audit pass. [Repeat audit](../evidence/f20-service-a13-linked13-audit.json). Each environment is compared internally; samples are not pooled. This service pass does not change the operator failure. [F18 operator](../evidence/f18-a13-repeat2.json), [operator ownership](../evidence/f18-a13-repeat2-ownership.json), [BUS2 F18 service](../evidence/service-f18-bus2-g67-2k.json), [BUS2 current service](../evidence/service-current-bus2-g67-2k.json).

**Residual/attention codesign:** C08 and its exact C09 table compaction provide a measured precision/speed tradeoff on the layer-23, N2048 fixture. In C09's paired four-loop replay, **C09 takes 101.2492 microseconds per attention versus 102.7668 for original VQ**, or **1.48% lower latency**. It is bit-exact to the corresponding C08 output, partials and LSE. Its held-out attention-output error against BF16 is **9.88–24.64% of original VQ's error**, but **11.19–14.38 times current INT4's error**. It passes the stated original-VQ quality comparison, not the stronger INT4-fidelity comparison. This is a single-layer operator result, not complete-model accuracy or service acceptance. [C09 result](../evidence/c09-a13-kernel.json), [C09 ownership](../evidence/c09-a13-ownership.json).

For serving today, retain the current residual format and treat F18 as an opt-in experiment. C08/C09 are the measured codesign tradeoff: C09 has the lowest operator latency, while C08 has much smaller per-token storage. C10 validates table-address pressure and C11 extends the frozen-codec attention proxy across lengths. Real layer distributions, online encoding costs, complete-model accuracy and service integration remain unvalidated. No evidence here supports a guarantee of BF16 task accuracy or an unconditional production recommendation.

## Evaluation contract

The workload is Ouro-2.6B-Thinking with TP2, all four recurrent loops, eight local heads per rank, head dimension 128, page size 8 and BF16 high-precision prefix/recent windows of 8/64 tokens. A-series measurements use A100-SXM4-80GB; BUS2 measurements use the available SM80 environment and remain separate comparisons. Hardware, software, source and input identities are retained in each JSON.

The reference for the user's 3% requirement is **original trained VQ without residuals**, using its production reader and original book. BF16 is the quality reference and an auxiliary speed baseline. Historical percentages against BF16 must not be reused as deficits against original VQ. The fresh initial service baseline measured current VQ+ at 371.6803 tokens/s and original VQ at 413.9890 tokens/s, a 10.22% deficit. [Initial three-arm service](../evidence/service-baseline-2k.json).

Two acceptance tests are distinct:

| Test | Acceptance rule | What it measures |
| --- | --- | --- |
| Attention operator | Candidate latency / original-VQ latency ≤ 1.03 | Matched attention replay, including the reader's final reduction |
| Service decode | Candidate tokens/s / original-VQ tokens/s ≥ 0.97 | Matched full-service decode throughput |

A service pass cannot erase an operator failure, and an operator pass cannot establish a service pass. Ratios must use matched hardware, workload and measurement protocol; no A13/A10/BUS2 denominator mixing is permitted.

Fixed-format candidates retain shared uint8 parent indices per group of four across loops, BF16 residual-path centers, signed INT4 residuals in [-7, 7], FP16 group-32 scales, FP32 reconstruction and RoPE followed by the existing BF16 boundary. The logical split policy remains capacity 324, separately from measured resident CTA capacity. Candidate arithmetic must pass independent materialized-oracle checks and bitwise output/partial/LSE comparison with current VQ+.

The principal operator fixture has 16 distinct captured requests, N2048, layer 23 and four loops. Historical screens use 30 paired, rotating/reversed CUDA-graph samples with 32 launches per graph. Four-loop rotation measures a sequence of four attention calls and divides by four. Setup, encoding and validation are excluded and reported separately. These are single-layer replays; allocating a large table does not prove that all its bytes were accessed.

Service uses B16, 2048 input tokens and 128 output tokens, TP2/R4, context capacity 32768, KV capacity 65536, maximum running requests 64 and graph buckets 1/2/4/8/16/32/64. Each arm has three retained samples. The metric is the client full-batch decode window from completion count 2 to 128, excluding prefill and the first decode. JSON evidence verifies sustained batch size 16 and graph use. Lifecycle/wide-greedy comparisons check token IDs against the unchanged current-format reference; they are not BF16 task-accuracy evaluations.

## Fixed-format rounds F01–F20

All successful numerical screens below preserve the tested codec. Latencies are ranges of loop medians in microseconds, not confidence intervals. Each row links the actual result rather than inferring success from a plan. Numerical success does not imply promotion.

| Round | Change or experiment | Measured result and disposition |
| --- | --- | --- |
| F01 | 256/128 physical threads retaining 512 logical reduction lanes | 256: 128.28–128.51 versus current 128.47–128.76; negligible gain. 128: 236.66–236.84; reject. Exact/oracle checks pass. [JSON](../evidence/f01-b16-2k.json) |
| F02 | Consume each reconstructed RoPE pair immediately | 256: 118.27–118.32 versus current 128.60–128.76; 512: 123.33–123.39. Exact checks pass; useful parent for later experiments, outside 3% of original VQ. [JSON](../evidence/f02-b16-2k.json) |
| F03 | Launch-bound/register and no-alias ablations | Bounds 4/5/7/8 regress to 157.90–182.98. Bound 6 and restrict variant remain about 118.02–118.23; no meaningful new gain. [JSON](../evidence/f03-b16-2k.json) |
| F04 | Exact packed-byte to FP16-pair LUT | Global LUT 127.32–128.05; shared LUT 118.60–119.78 versus F02 117.77–117.87. Reject. This uses only the old signed grid, not C03 learned entries. [JSON](../evidence/f04-b16-2k.json) |
| F05 | Location staging and shallow QK unroll | Location-only 115.66–115.86 versus F02 118.17–118.39. Unroll and combined versions regress to about 119.63–120.39. Retain location staging. [JSON](../evidence/f05-b16-2k.json) |
| F06 | Packed-half integer conversion | QK/PV/both take 119.33–124.74 versus F02 117.74–117.89. Exact but slower; reject. [JSON](../evidence/f06-b16-2k.json) |
| F07 | `clock64` phase diagnosis | Perturbed mean CTA residence: QK 84,360.53 cycles, softmax 4,862.17, PV/store 50,240.93. These are not additive device latency, bandwidth or stall counters. No optimization claimed. [JSON](../evidence/f07-phases.json) |
| F08 | Fewer physical CTAs, unchanged 32 logical slots | Six/eight/sixteen-CTA variants take 125.33–126.15 versus F02 117.73–117.88. Reject. [JSON](../evidence/f08-b16-2k.json) |
| F09 | Exact paired BF16 rounding | PV 116.72–116.92 versus F02 118.13–118.37. QK and both are also exact, but not better than PV. Retain as a small component gain. [JSON](../evidence/f09-b16-2k.json) |
| F10 | Guarded 32-bit address intermediates | Row-only 124.53–124.61 and both 123.76–123.80 regress; RoPE-only 117.62–117.72 versus F02 117.68–117.89 is negligible. [JSON](../evidence/f10-b16-2k.json) |
| F11 | One warp per QK token, exact dot order | 256-thread 153.70–154.15 and 512-thread 158.24–158.57; reject. [JSON](../evidence/f11-b16-2k.json) |
| F12 | Combine location staging and paired rounding | PV 114.74–114.96 versus current 128.50–128.72 and original VQ 100.87–101.06. Combining both QK/PV changes regresses to 126.89–127.01. Retain PV parent, not a 3% result. [JSON](../evidence/f12-b16-2k.json) |
| F13 | Bounded next-token QK prefetch | 194.60–252.50 versus F02 118.03–118.18. Reject. [JSON](../evidence/f13-b16-2k.json) |
| F14 | Cross-shape matrix | All 24 B/N/loop cases pass exact/oracle checks. Strong shape dependence rejects a global 256-thread choice; details below. The F14 layer-0 INT32 follow-up passes six cases; its layer-47 attempt was incomplete. F20 below supplies the final F18 layer-0/47 matrix. [1K](../evidence/f14-matrix-1024.json), [2K](../evidence/f14-matrix-2k.json), [4K](../evidence/f14-matrix-4096.json), [8K](../evidence/f14-matrix-8192.json), [INT32 layer 0](../evidence/f14-int32-layer0.json) |
| F15 | Experimental B16 F12 service hook | BUS2 median 400.6073 tokens/s versus current 371.9665, a 7.70% gain; no matched BUS2 original arm. Lifecycle/wide comparisons pass. Not a general length-aware dispatch. [Service](../evidence/service-f15-bus2-g67-2k.json), [identity](../evidence/service-f15-bus2-identity.json) |
| F16 | Exact-partition grouped consume | N2K 164.45–165.91; N1K 108.63–109.83. Exact but slower; reject. [2K](../evidence/f16-a13-b16-2k.json), [1K](../evidence/f16-a13-b16-1k.json) |
| F17 | Two device-gated stage-1 launches | Clean BUS2 repeats pass 18 cases. B16/N2K gated 122.55–122.57 versus F12 about 114.54–114.78; B8/N1K about 38.46–38.49 versus consume512 34.57. Extra launch cost rejects this dispatch implementation. No original-VQ arm in these repeats. [1K](../evidence/f17-bus2-1024-no-original.json), [2K](../evidence/f17-bus2-2k-no-original.json), [8K](../evidence/f17-bus2-8192-no-original.json) |
| F18 | Vectorized QK scale loads on the retained parent | Monitored A13 111.894–111.970 versus current 127.886–128.013 and original 101.338–101.606. Exact; best fixed-format candidate here, still 10.20–10.48% above original. Scale broadcast regresses to 119.73–119.80. [JSON](../evidence/f18-a13-repeat2.json), [ownership](../evidence/f18-a13-repeat2-ownership.json) |
| F19 | Exact 32-slot merge port, then last-CTA fusion | Standalone passes 24 BF16/FP32 cases. Full fused output/partial/LSE, changing-length Graph and separate-stream checks pass, but fused 121.50–121.71 versus F18 111.88–112.05. Reject. [Standalone](../evidence/f19-bus2-standalone.json), [full](../evidence/f19-a13-full.json), [ownership](../evidence/f19-a13-ownership.json) |

F20 closes the fixed-format budget with final qualification rather than a new algorithm. All 16 INT32-location cases at B16, N1024/2048/4096/8192, layers 0/47 and loops 0/3 pass the independent oracle and exact output/partial/LSE controls. Maximum oracle absolute output error is 0.000244140625 and LSE error 2.861e-6. Its full 256-probe GPU3 monitor completes with exit 0 and no foreign/unknown processes. [All-case audit](../evidence/f20-matrix-audit.json), [monitor](../evidence/f20-a13-matrix-ownership.json).

| F20 context | F18 latency overhead vs actual original VQ, all four layer/loop cases | Cases within +3% |
| --- | ---: | ---: |
| 1024 | +37.00% to +51.81% | 0/4 |
| 2048 | −6.19% to +6.28% | 2/4 |
| 4096 | −6.19% to −0.22% | 4/4 |
| 8192 | −4.55% to −0.12% | 4/4 |

The actual original reader performs `metadata.update` in layer0/loop0, so those cases include an extra operation. Excluding that slot, ranges are +48.98–51.81%, +2.16–6.28%, −1.88 to −0.22%, and −2.05 to −0.12% respectively. Do not average different slot scopes to claim universal acceptance. These results cover only the declared layer0/47, B16, INT32-location fixtures; they do not replace the principal layer23 result or qualify all B16 contexts.

F07 does not establish a hardware bottleneck: NCU access was unavailable, and instrumentation changes scheduling/register use. F19's standalone original merge took 3.352 microseconds in that diagnostic, while the CUDA diagnostic also wrote an extra FP32 output and is not a fair speed comparison. Saving a launch did not outweigh the fused implementation's measured cost.

The selected F18 and F19 A13 ownership records complete with exit 0, no foreign/unknown GPU processes and 25/52 probes respectively. Earlier F17 A13 timings are excluded following the recorded GPU-competition incident; the table uses the clean BUS2 repeats. Numerical checks from an affected timing run do not rehabilitate its latency measurements.

### Shape coverage and the unresolved dispatch boundary

F14 favors consume512 at B4 for all four measured lengths, B8 at 1K/2K/4K, and B16 at 1K. F12 PV is favored at B8/8K and B16/2K/4K/8K. At B16/N1024, F12 PV takes 97.33–97.34 microseconds versus current 75.21–75.29 and consume512 71.89–71.95. At B16/N8192 it improves current 438.12–438.18 to 388.44–388.61, but original VQ is still 369.06–369.16. [Dispatch audit and complete matrix](F17-dispatch-audit.md).

The F15/F18 hook selects the candidate from `q.shape[0] == 16` and falls back to the original payload extension for other payload batch sizes. It **does not inspect runtime context length**. “B16/N2048 qualified” describes the measured service regime, not a guard that rejects short contexts. Graph padding can also map fewer actual requests to B16. Therefore the hook does not solve short-context fallback and must not become a general default. The rejected F17 dual-launch gate does not supply that missing policy. [Hook source](../hooks/sitecustomize.py), [F20 scope](F20-final-validation.md).

### Service evidence remains separate

| Matched environment/run | Current VQ+ | Candidate VQ+ | Original VQ | BF16 | Conclusion |
| --- | ---: | ---: | ---: | ---: | --- |
| Initial A10 baseline | 371.6803 | — | 413.9890 | 420.6314 | Current VQ+ is 10.22% below original VQ. [JSON](../evidence/service-baseline-2k.json) |
| A10 F02 comparison | 371.5600 in preceding current repeat | 387.1782 | 413.3566 | — | F02 deficit 6.3331%; does not meet service 3%. [Current repeat](../evidence/service-current-repeat-2k.json), [F02/original](../evidence/service-f02-2k.json) |
| BUS2 GPU 6/7 | 371.9665 | F15: 400.6073; F18: 405.0224 | Not completed | Not completed | F18 improves current by 8.8868%. Original-VQ service acceptance cannot be calculated. [Current](../evidence/service-current-bus2-g67-2k.json), [F15](../evidence/service-f15-bus2-g67-2k.json), [F18](../evidence/service-f18-bus2-g67-2k.json) |
| A13 F20 first matched arms, GPU2/3 | — | F18: 404.9800 | 413.4674 | 412.3840 | Service deficit 2.0527%; lifecycle/wide gates pass. The worst F18 repeat versus best original repeat is 2.1137%. A separate extension-link-corrected repeat is reported below; samples are not pooled. [JSON](../evidence/f20-service-a13-first.json) |
| A13 F20 extension-link-corrected repeat, GPU2/3 | — | F18: 404.8660 | 413.6595 | 412.3758 | Service deficit **2.1258%**, worst observed sample combination **2.1639%**; all gates pass. [Audit](../evidence/f20-service-a13-linked13-audit.json) |

The extension-link-corrected A13 repeat reverses the service order to original VQ → F18 → BF16. Its original-VQ samples are 413.8200500, 413.6595203 and 413.5692377 tokens/s; F18 samples are 404.9786134, 404.8653367 and 404.8659507. Their median deficit is 2.1257989%, and min(F18)/max(original) gives a worst observed deficit of 2.1639148%. This latter number is an observed cross-sample bound, not a statistical confidence bound. The BF16 samples are 412.3757871, 413.6601508 and 412.3476294 tokens/s (median 412.3757871). All nine raw-event rates are independently recomputed; source/book/input identities, dual-TP hooks, lifecycle/wide references and the complete 182-probe ownership record pass. [Repeat summary](../evidence/f20-service-a13-linked13/summary.json), [audit](../evidence/f20-service-a13-linked13-audit.json), [monitor](../evidence/f20-service-a13-linked13-ownership.json).

The BUS2 F18 samples are 405.0378, 405.0224 and 404.9734 tokens/s. Both TP hook receipts/source identities, lifecycle reference comparison and wide-greedy reference comparison pass in the saved identity file. Wide B32/B64 checks primarily exercise fallback paths and are not proof that F18 executed there. [F18 identity](../evidence/service-f18-bus2-identity.json).

### Numerical and sanitizer status

F02 boundary validation passes 100 cases and dynamic/padded Graph replay. The F02/F15/F18 context checks each report 60 cases through 40960 tokens plus changing-length/dummy/padding Graph checks. Under the candidate hook, both the 32K and 40K objects in the context test use the candidate at B16: `old_range_bit_exact` is cross-capacity equivalence, not an unhooked-current comparison. Separate paired operator fixtures provide the bitwise current control. [F02 boundaries](../evidence/f02-boundaries.json), [F02 context](../evidence/f02-context40k.json), [F15 context](../evidence/f15-context40k.json), [F18 context](../evidence/f18-context40k.json).

**The extension-link-corrected F18 full-reader default memcheck passes.** Its unfiltered Compute Sanitizer 2026.3 run exits 0 with `ERROR SUMMARY: 0 errors`; all 60 context cases and dynamic Graph/padding checks pass, with maximum oracle absolute error 0.0009765625. The complete 257-probe ownership record has no foreign/unknown processes or monitoring errors. [Application result](../evidence/sanitizer-linked13/context.json), [tool log](../evidence/sanitizer-linked13/context-tool.log), [monitor](../evidence/sanitizer-linked13/ownership.json).

Earlier failures remain part of the record. A numerical JSON marked `passed=true` does not override a sanitizer exit 99. The F20 memcheck ownership receipt reports child failure/99 despite the application completing its numerical checks. Minimal pair isolation passes its application checks; default tool mode exits 0, while strict API-reporting mode exits 99. These are diagnostic outcomes, not a clean full-reader memcheck. [F20 application](../evidence/f20-f18-memcheck.json), [F20 failed ownership receipt](../evidence/f20-f18-memcheck-ownership.json), [pair default](../evidence/sanitizer-isolation-pair/pair-default.json), [pair strict](../evidence/sanitizer-isolation-pair/pair-all.json).

The read-only linker investigation established why NVCC-13 extensions acquired a CUDA-12 runtime dependency: `CUDA_HOME/lib64` contained `libcudart.so.13` but lacked the unversioned `libcudart.so` name required by `-lcudart`, allowing the host link to resolve to the system CUDA-12 library. A task-private shadow `CUDA_HOME` supplies that alias to CUDA 13 while retaining the same NVCC 13.0.88 compiler. With a fresh extension cache, all 13 inspected extension DSOs require `libcudart.so.13`, the isolated checker's actual maps contain only runtime 13, and the full F18 default memcheck completes without the earlier handle error. The context process exited before its live maps were sampled; no full-context maps were fabricated. Strict `--report-api-errors all` was not rerun after correction, and the old F12/F15 failures are not relabeled as passes. In the later complete service, both F18 scheduler processes still map CUDA-12 and CUDA-13 runtimes from the wider software stack, although all four loaded task extension DSOs require runtime 13. A read-only audit of both BF16 schedulers finds eight already-mapped shared SGLang JIT-cache modules that require runtime 12: activation, clamp-position, communicator, CUDA IPC, custom all-reduce, fused RoPE, KV cache and RMSNorm. The original-VQ arm was not sampled before exit and is marked missing; F18's first runtime-12 loader was not separately attributed. The correction therefore qualifies task-extension linkage; it does not establish a pure-CUDA-13 serving process or invalidate an internally matched comparison. [Actual service mappings](../evidence/f20-service-a13-linked13-runtime.json). No runtime errors were disabled. [Investigation, exact correction and validation](sanitizer-isolation.md).

## Codesign quality contract

**A** is lower BF16 attention-output RMSE against the BF16 teacher than the actual original-trained VQ production reader. This implements “closer to BF16 than original VQ” for the measured attention proxy.

**B** is the additional, stronger requirement that output RMSE and teacher-to-candidate softmax KL be no worse than current INT4 in every tested loop. B is not silently added to the user's A requirement. A codec may pass A and fail B; that tradeoff must be explicit.

Completed quality experiments use layer 23, N2048, four loops and eight held-out requests, with one final-token query per request on BF16 teacher histories. Dictionary fitting uses requests 0–7; evaluation uses 8–15, with separate input hashes. Normal code selection uses a token's KV but does not refit the dictionary. These are not perplexity, task scores, greedy-generation equivalence, statistical independence or compressed autoregressive trajectories.

C01–C03 parent-only controls use the residual-trained parent bundle. They are **not** actual original-trained VQ quality controls. The original-VQ controls in C04/C06 and the matching C08/C09 experiments use the separately trained original book and actual production output. The candidates themselves retain the residual-trained parent bundle. Original-VQ internal QK/KL and precast FP32 output are not observed and are not invented.

### Completed rounds C01–C11

| Round/codec | Held-out result | Matching reader evidence and decision |
| --- | --- | --- |
| C01 factorized RVQ4/G4 | Output RMSE 7.54–11.66× INT4; B fails | No reader timing. Reject as an INT4-preserving replacement. [JSON](../evidence/c01-rvq-layer23.json) |
| C01 factorized RVQ8/G2 | Output RMSE 2.53–3.70× and KL 3.70–10.86× INT4; B fails despite lower average QK RMSE | QK reconstruction alone is insufficient. No matching speed claim. [JSON](../evidence/c01-rvq-layer23.json) |
| C02 larger unweighted fits | RVQ4 output 7.28–10.92× INT4; RVQ8 1.89–7.61× | More training coverage/iterations did not retain INT4 quality; stop that expansion. [JSON](../evidence/c02-rvq-layer23.json) |
| C03 shared refinement LUT, K+V | Local served reconstruction SSE is nonincreasing, but loop-0 output is 1.3274× and KL 1.0776× INT4 | B fails. A local reconstruction guarantee does not imply attention fidelity. [JSON](../evidence/c03-lut-layer23.json) |
| C03 **V-only** refinement LUT | Output ratios 0.9941/0.9855/0.9762/0.9033; identical K means identical KL | **B passes on this limited proxy.** Same payload bit rate plus a 1 KiB table; no matching learned V-only reader timing. [JSON](../evidence/c03-lut-layer23.json) |
| C04 K4/V2 group 32 | A passes; output 4.13–6.10× INT4, B fails | C05: 115.62–115.85 microseconds, about 14.77–15.11% above original VQ; no useful gain over its F05 parent. [Quality](../evidence/c04-lowbit-layer23.json), [kernel](../evidence/c05-lowbit-kernel.json) |
| C04 K4/V2 group 16 | A passes; output 3.68–5.12× INT4, B fails | C05: 115.33–115.46 microseconds; at most about 0.27% below F05, still 14.39–14.65% above original. [Quality](../evidence/c04-lowbit-layer23.json), [kernel](../evidence/c05-lowbit-kernel.json) |
| C04 K4/V3 group 32 | A passes; output 1.56–1.87× INT4, B fails | C05: 118.01–118.09 microseconds, slower than F05 INT4 and 17.01–17.38% above original. Best tested scalar lower-bit precision point, not an acceleration solution. [Quality](../evidence/c04-lowbit-layer23.json), [kernel](../evidence/c05-lowbit-kernel.json) |
| C04 K3/V3 group 32 | A passes; output 1.85–5.46× and KL 4.58–8.36× INT4, B fails | No matching C05 reader timing. [JSON](../evidence/c04-lowbit-layer23.json) |
| C05 low-bit reader screen | Exact packed-code/oracle validation passes for the three K4/V2/V3 variants | Lower V byte count did not produce material reader speed improvement. No claim that memory traffic alone determines the bottleneck. [JSON](../evidence/c05-lowbit-kernel.json) |
| C06 parent-conditioned child4/G4 | A passes; output 11.19–14.38× and KL 47.44–89.00× INT4, B fails | Frozen precomposed BF16 tables; matching C08/C09 results below. [JSON](../evidence/c06-conditional-layer23.json) |
| C07 analysis | No new fitted model or measurement | Compared subsequent directions; not an additional speed/quality result. [Analysis](C7-analysis.md) |
| C08 precomposed-table reader | Reproduces C06 held-out bytes; actual output A passes and B-output fails | Monitored consume256 hot overhead 0.12–0.48%; four-loop rotation 0.30% faster than original. [JSON](../evidence/c08-a13-repeat2.json) |
| C09 exact compact-table/direct-ID reader | All 8,388,608 table vectors remap bit-exact; output/partial/LSE exactly equal C08 | Hot overhead ranges from −1.50% to +0.35%; four-loop rotation 1.48% faster than original in its paired run. [JSON](../evidence/c09-a13-kernel.json) |
| C10 48-core table-address pressure | All cloned table words exact; all 192 attention calls included; C08/C09 output gates pass | C08 101.4251 µs, C09 101.2133 µs, original 101.9392 µs: respectively 0.5044% and 0.7121% lower latency. A table-only stress result, not full-model serving. [JSON](../evidence/c10-a13-cache-stress.json) |

C11 freezes the same C06 tables and selector at N1024/4096/8192, layer 23, requests 8–15, all four loops. All **12/12 A gates pass** and **0/12 B gates pass**; all 64 request/head output comparisons in each case improve over original VQ and regress against materialized INT4. Independent byte/materialization and provenance checks pass. The complete ownership monitor has 33 probes and exit 0. [Frozen quality result](../evidence/c11-frozen-context-quality.json), [independent audit](../evidence/c11-a13-audit.json), [monitor](../evidence/c11-a13-ownership.json).

| Frozen-codec context | Output RMSE / actual original VQ | Output RMSE / current materialized INT4 | Softmax KL / INT4 |
| --- | ---: | ---: | ---: |
| 1024 | 0.22979–0.43112 | 8.619–11.253 | 60.14–79.53 |
| 4096 | 0.05251–0.11751 | 5.137–11.662 | 32.47–42.71 |
| 8192 | 0.01683–0.06689 | 5.404–11.621 | 23.97–39.51 |

The maximum training/evaluation shared prefix is 17 tokens. The same held-out request shares 1007 tokens between 1K and 4K/8K captures, and 4079 tokens between 4K and 8K. Thus 96 final-query instances are correlated, not 96 independent prompts. C11 evaluates the materialized codec; it neither extends the C08/C09 CUDA reader beyond its B16/N2048 prototype nor measures compressed autoregressive trajectories.

C03 is a necessary exception to any statement that “all new codecs fail B.” Its learned V-only quality result cannot be combined with F04's timing: F04 uses the old signed grid on both K and V, with no learned refinement entries. There is no measured joint learned-V-only precision/speed point.

### The matched C06/C08/C09 point

C06 freezes the residual-trained parent assignments and learns up to 15 children plus an immutable zero child per parent/head/group/loop/kind. Parents need at least 64 training coded tokens and four training requests; unsupported parents use the fixed parent. The table exports BF16 precomposed vectors. K chooses a joint 16×16 pair using actual served RoPE/BF16 error; V chooses among 16 vectors. The reader replaces scale/dequantization arithmetic with a vector lookup while retaining the tested RoPE and HP contract. The zero child guarantees only local SSE relative to the same BF16 parent, not relative to INT4 or complete-model accuracy.

Eligible parents cover about 97.26% of held-out K and 96.73% of V assignments. Fallback is not dominant by token count, although its contribution to attention error was not isolated. The observed quality loss cannot be attributed exclusively to outliers, fallback, training convergence or rounding from these measurements alone. [C06 support and quality](../evidence/c06-conditional-layer23.json).

The following are actual reader output RMSEs against the same BF16 teacher, measured on held-out requests 8–15 in the C09 fixture. C09 and C08 produce identical outputs.

| Loop | C08/C09 output RMSE | Error / original VQ | Error / current INT4 |
| ---: | ---: | ---: | ---: |
| 0 | 0.00331385 | 0.20847 | 12.55078 |
| 1 | 0.00206736 | 0.09882 | 11.18724 |
| 2 | 0.00372272 | 0.14935 | 12.10606 |
| 3 | 0.00435202 | 0.24641 | 14.37570 |

These ratios describe attention-output error, not percentage changes in model accuracy. [C09 actual-reader quality](../evidence/c09-a13-kernel.json).

| Paired operator run | C08 consume256 | C09 direct uint16 | Original VQ | Interpretation |
| --- | ---: | ---: | ---: | --- |
| C08 monitored repeat, four-loop average | 102.0736 µs | — | 102.3856 µs | C08 is 0.305% faster; 44 ownership probes, exit 0. [Result](../evidence/c08-a13-repeat2.json), [monitor](../evidence/c08-a13-repeat2-ownership.json) |
| C09 monitored run, four-loop average | 101.8376 µs | 101.2492 µs | 102.7668 µs | C09 is 0.578% faster than its same-run C08 control and 1.477% faster than original; 80 probes, exit 0. [Result](../evidence/c09-a13-kernel.json), [monitor](../evidence/c09-a13-ownership.json) |

Both monitors complete without foreign/unknown GPU processes. The first C08 run's monitor ended early during a connection failure; its numerical JSON is retained, but the completed monitored repeat is the selected performance evidence. C08's location-staged parent is slower than consume256 and is not selected.

### Storage, tables and encoding costs

All payload figures below are for coded K+V, one token/head/loop at D128. Stored parent bytes are amortized across four loops. HP, metadata, RoPE, allocator padding and table reads are separate; logical read bytes are not measured HBM traffic.

| Representation | Stored KV payload | Logical per-loop payload read | Total stored bits/value |
| --- | ---: | ---: | ---: |
| Original VQ shared parent indices | 16 B | 64 B | 0.5 |
| Current INT4 residual codec | 160 B | 208 B | 5.0 |
| C06/C08 shared parent8 + child4/G4 | 48 B | 96 B | 1.5 |
| C09 direct uint16 ID/G4 | 128 B | 128 B | 4.0 |

C08's child code costs one residual bit per value, plus 0.5 amortized parent bits. C09 instead stores the complete direct vector ID: **four total bits/value**, not one residual bit. Its 20% payload reduction relative to current INT4 comes with 166.67% more stored payload than C08.

C08 allocates 16 MiB of K/V tables per active loop, 64 MiB per core layer across four loops, and 3 GiB per rank across 48 core layers. The original/current parent tables occupy 192 MiB per rank across the same geometry. C09's exact per-group bitwise deduplication measures K maxima of 541 entries and V maxima of 511; aligned pitches K544/V512 require **2.0625 MiB per active loop and 8.25 MiB for the measured core layer**. Tight unpadded vectors would use 6.34539 MiB plus optional offsets, but the measured reader uses uniform pitches. These pitches were measured for layer 23, not every layer. If all 48 layers had the same chosen sizes, decode tables would occupy 396 MiB/rank; that is an extrapolation, not a measured whole-model allocation. [CPU census](../evidence/c09-table-census.json), [C09 conversion and accounting](../evidence/c09-a13-kernel.json).

The naive retained parent/child-to-direct-ID encoder map costs another **16 MiB/core layer**, or **768 MiB/rank** across 48 layers. It is not read by attention, but serving must retain, stream or independently compress it. At this fixture's 31,616 coded tokens across the batch, C09 adds 77.1875 MiB of payload per core layer relative to C08 while saving 55.75 MiB of tables: **cache plus decode tables are 21.4375 MiB larger than C08**, before the encoder map. C09 is a measured speed/addressing choice here, not a total-memory improvement over C08.

The C09 run measured 2.948 seconds for CPU exact table conversion. Its per-loop GPU encoding/remapping/validation setup was 1.48–1.58 seconds for the whole 16-request fixture; the C08 repeat's setup was 1.41–1.51 seconds. These include offline selection and validation, not a production eight-token flush benchmark, and are excluded from reader timing. Parent assignment and joint K child search have not been eliminated by storing direct IDs. No new codec is integrated into all serving dispatches, fallback readers or the cache planner. The current C09 prototype still retains and reads the expanded C08 tables during encoding (`compact_conditional_probe.py`, encoding/setup paths); **396 MiB of decode tables plus 768 MiB of maps is not its complete existing encoder/service footprint**. A future encoder could read compact vectors through the map, but that rewrite has not been implemented or timed.

The two codesign reviewers therefore recommend **C08 for the first complete-model new-format experiment at this B16/N2048 workload**. C09 is only 0.2088% faster than C08 in the matched C10 stress protocol, while C08 stores 48 rather than 128 bytes per coded token/head/loop. At the measured 31,616 coded tokens, the 48-layer extrapolated C09 cache-plus-decode-table excess is 1029 MiB/rank, or 1797 MiB with its retained encoder map, before the current prototype's expanded/control tables. Under the measured layer-23 pitches, decode-table-plus-payload break-even is 22,835.2 total coded tokens; adding the map lowers it to 16,281.6. These are accounting estimates, not a measured whole-model allocation. C09 remains an optional direction for low total active KV after compact encoding exists, rather than the automatic default based on its slightly smaller latency.

The next deployment experiment should first fit frozen conditional tables for all 48 real core layers on separate calibration data, then measure an actual eight-token cache flush and replay under the C08 representation. Relevant implementation boundaries are the current C06 selector/export helpers, `conditional_source.py` reader, production residual encoder/pool allocation and serving dispatch. It must preserve four-loop identity, HP windows, RoPE and page lifetime, compare full-model held-out likelihood/task accuracy against BF16/original VQ/current INT4, and measure matched original-VQ service including online writes. Promote only if both the chosen accuracy contract and service >=97% of original VQ pass; reject an encoder slowdown or unsupported fallback despite a favorable reader microbenchmark. This is a concrete next experiment, not a result claimed in C01–C11.

Allocated tables also overstate the single-layer addressed set: C09 records about **5.41 MiB** of distinct 32-byte address sectors for C08 and **4.80 MiB** for compact C09 across four loops. These are addresses, not measured traffic or miss rates. A positive single-layer replay therefore does not settle full-model table-cache behavior. C10 tests this limitation with 48 distinct table replicas per arm. Both warm4 and stress192 use graph inner=1 and divide the measured sequence by 4 or 192 respectively. All 192 attention calls are included in the loop-outer/core-inner sequence; no eviction work is hidden outside timing. Original/current tables are equally replicated at independent addresses. Original quantized attention, HP attention, LSE initialization and final reduction are timed; its once-per-forward metadata refresh is performed once in setup and excluded from both protocols. Compare within-protocol ratios: the lower stress absolute latency does not imply that cold cache is faster, nor is it directly interchangeable with C09's inner32 measurements. Its corrected-CUDA-13 run passes every numerical gate and a complete ownership monitor. C08 takes **101.4251 µs**, C09 **101.2133 µs**, and actual original VQ **101.9392 µs** per attention: C09 retains a **0.7121% latency advantage**. The corresponding warm four-loop sequence measures C09 at 101.5808 µs versus original 103.2192 µs. The distinct addressed sectors rise to about 259.61 MiB for C08 and 230.22 MiB for C09, while Q/KV/HP remain reused. This does not reproduce other layers' data distributions, model-weight traffic, flush costs or service throughput. [C10 protocol and raw samples](../evidence/c10-a13-cache-stress.json), [complete monitor](../evidence/c10-a13-ownership.json).

## Artifact identities and important revisions

The residual-trained book hashes in the captures and tested residual arms are:

- K: `bb20d06b1c187bfaf7f03456ce2536fb505429fe365a4a2ee7a1cedf7e97a2a7`
- V: `c5becdb3b882ee8584cb8cf163ca96a928fb838c459ba417270a6ccb295b06db`

The actual original-VQ book hashes used by the operator controls are:

- K: `01082911f0f352058aaffa8589f2a641e8bd6fd257ace7082beb7236653277f0`
- V: `49641d553b891cc87ac571134111a3629891d8f8bdb7f54e0fb4a51d0cfdcfd4`

The frozen C06 table artifact is SHA256 `94df6794bd791c6606b99540aada5fb55fe7677933eda1ccce6094880cb612df`. C08/C09 verify that artifact, the completed quality evidence, snapshot/book provenance and the unchanged C06 selector helper; C09 does not refit centroids. [C06 provenance](../evidence/c06-conditional-layer23.json), [C09 provenance](../evidence/c09-a13-kernel.json).

| Revision | Role |
| --- | --- |
| `625c451d1` | F02 screen and initial three-arm service evidence |
| `34d6c4106` | F12 combination screen |
| `065e39228` | F15 opt-in service qualification hook |
| `566e5dbfd` | C05 low-bit reader and C06 conditional-codec measurements |
| `5e30828d5` | F18 scale-load candidate source |
| `4ed900cdc` | F18 opt-in service hook; BUS2 service result |
| `3205b828f` | GPU ownership monitoring revision used by accepted C08/F18 repeats |
| `26935d2a0` | F19 standalone/fused merge experiment |
| `22e4a782c` | C09 compact direct-ID source and completed measured run |
| `39a0924e9` | C11 completed frozen cross-context quality validator |
| `bb841ead6` | C10 completed table-address stress validator |

Every result file's recorded source/hash fields remain authoritative; a later repository HEAD does not retroactively relabel an earlier run. All new kernels/codecs are task-local experiments, and the service hook is explicitly opt-in.

## Final qualification and remaining deployment limits

F20 is complete: both matched A13 service comparisons meet the <=3% service-deficit criterion; the INT32 layer-0/47 matrix, full default memcheck, C10 table pressure and C11 frozen-quality validation are complete and documented above. This completes the bounded experiment request, without converting unmet operator or deployment-wide claims into successes.

The fixed-format budget stops at F20. F18 has not met the principal operator <=3% criterion, and its B16-only dispatch has an observed short-context regression. Meeting the qualified N2048 service criterion does not authorize general promotion.

The codesign investigation stops at C11 with a concrete measured recommendation, within its separate 20-round allowance. C08/C09 improve the tested attention proxy relative to original VQ and meet the measured reader-speed criterion, but neither preserves current INT4 fidelity. Unmeasured deployment items are all-layer codec fitting/generalization, complete-model likelihood/task quality, compressed autoregressive error propagation, online cache-flush cost, total live encoder/planner memory, all-shape fallback integration and matched service throughput. The exact next experiment and rejection criteria are given above; no BF16 task-accuracy guarantee is supported by these proxies.
