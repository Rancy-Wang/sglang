# F20/20: bounded final qualification of F18

1. **Purpose.** Conclude the fixed-format optimization budget using the fastest
   measured exact candidate. F19 last-CTA fusion is correct but121.50–121.71us,
   versus F18 111.88–112.05us in the same run, so it is rejected. F18's matched
   microkernel gap remains about10.2–10.5% at B16/N2048; do not call it <=3%.
2. **Steps.** Run F18/current-original-VQ/BF16 service arms on the same A13
   GPU2/3 pair with complete hash-matched books and frozen source. Compare
   F18 lifecycle/wide output IDs to the existing current-VQ+ reference. Take
   three decode repetitions per arm and an original→F18 reverse-order repeat.
   Complete F18 int32 and layer0/47 microchecks at the actual1K/2K/4K/8K
   snapshots. Preserve all regressing short-context cases.
3. **Scope.** Validation, task-local hook and final evidence only. No further
   fixed-format algorithm candidate after this round, no default change, and
   no change to residual representation/reconstruction or evaluator. The hook
   remains an explicitly qualified B16/N2048 experimental path; its B16-only
   dispatch does not solve short-context regression.
4. **Acceptance.** Independent oracle, bitwise output/partial/LSE and Graph
   gates must pass. Service throughput must be >=.97 times same-GPU original
   VQ, reported separately from the <=1.03 microkernel-latency requirement.
   A service pass cannot overwrite a kernel failure. Preserve unresolved
   sanitizer API reports; neither numerical success nor a tool hypothesis
   permits claiming memcheck clean or general production readiness.
5. **Risks.** GPU competition invalidates timing, sustained service order can
   affect clocks, and these fixtures do not cover every production workload.
   Existing GPU ownership checks plus before/after receipts accompany runs;
   no unrelated process is stopped. Same model, TP2, R4, graph sizes, request
   limits, B16/input2048/output128 and timing definition remain frozen.
6. **Validation/report.** Retain raw samples, book/source hashes, both TP hook
   receipts, hardware identities, monitor outcomes, lifecycle/wide results
   and40K checks. Report the best result and unmet criteria honestly when the
   20-round fixed-format cap is reached. Codesign rounds retain a separate
   budget and do not change this frozen-format result.

The first BUS2 matrix launch stopped before numeric work because its copied
snapshot directories contain only layer23 files although their manifests list
layers0/47. All eight attempts are infrastructure failures, not validation
passes or kernel failures. Use the complete A13 shared snapshots for the
planned layer0/47 matrix; do not transfer the large fixtures over the degraded
route or silently substitute repeated layer23 inputs.
