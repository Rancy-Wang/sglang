# F16: grouped packed-consume with exact per-request partitions

Pre-edit plan, 2026-11-30. One new fixed-format mechanism; F17–F20 are reserved
by root for integration/validation. No production or evaluator change here.

1. **Purpose.** Test cross-request RoPE reuse with immediate packed payload
   consumption while retaining R13's numerical identity. Historical R2 gained
   at large/long batches after moving to512 threads and sequential PV, but
   page-head R2 at B16/N2K was226.10 us versus R1's220.93 us. Its old arithmetic
   and partition choices therefore are not a measured current improvement.
2. **Steps.** Add task-local `grouped_consume_source.py`. Use two requests per
   CTA,512 physical/logical threads and launch bounds(512,2). Retain each
   request's R13 `PAYLOAD_SPLITS` lookup using actual batch B, its own length,
   per/start/count,32 partial slots and original softmax/PV summation tree.
   CAP is1024 (1280 for40K). Extract F02's pair8 immediate helper with cos/sin
   passed in: load once when both requests have the same start; otherwise load
   their respective positions. Use existing packed PV16, with only one
   request's16 accumulators live at once.
3. **Scope.** This plan and one new source generator/extension module only.
   Provide `source_for`, `build`, `get_extension`/`prepare` returning the
   extension and actual resident CTA capacity. Root integrates the harness.
   No format/encoder/API promotion, split-policy tuning, FP16 MMA, original-VQ
   arithmetic substitution or fixed_probe edit.
4. **Success.** Bitwise equality of output, all32 partials and LSE to R13, plus
   unchanged independent oracle tolerances. A useful candidate must improve
   against current F12 PV and actual original VQ in paired timings; no promise
   that grouping beats either. Keep logical policy capacity324 independent of
   reported physical grouped capacity.
5. **Risks.** Double query storage can raise registers;512-thread grouping can
   underfill N1K and smaller batches; sequential PV adds barriers. Global
   codebooks are already cacheable and are not copied to shared, so no claim of
   halved codebook/LOC/KV traffic is made. Uneven or padded pairs must use each
   request's own positions and preserve every inactive partial sentinel.
6. **Validation.** Static scoped-helper and partition/tree review,32K/40K
   generation, synthetic all supported B/length/padding partition equivalence
   and RoPE-bound proof. Root first runs B16/N1K and2K/four loops, int64,30 paired
   samples with R13/F02-512/F12/original VQ and old forced R2 if useful. Follow
   with uneven/empty/page-boundary,32K/40K,int32/int64,Graph and memory checks.
   Any numerical mismatch is rejection, not a relaxed tolerance. A speed
   winner still needs fresh full-service lifecycle/wide greedy token-ID
   agreement and same-GPU unprofiled original-VQ comparison. Short-context
   regressions cannot be hidden behind a B16-only deployment hook.
