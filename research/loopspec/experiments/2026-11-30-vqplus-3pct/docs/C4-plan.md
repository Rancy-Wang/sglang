# C04: lower-bit residuals with actual original-VQ output control

Status: authorized offline screening round; no production codec changes.

1. **Purpose.** Restore the user-named original-VQ quality comparator and test
   four formats that reduce residual traffic, after C03's same-rate LUT did not
   preserve attention fidelity in every loop. Show two distinct criteria:
   A=closer to BF16 than actual original-trained VQ output, B=no worse than
   current INT4 output/KL. Passing A while failing B is an explicit tradeoff.
2. **Steps.** Use layer23, held-out requests8–15, all four loops and HP8+64 from
   the same hashed teacher snapshot. No fitting uses these requests. Keep the
   residual-trained base book/production parent assignment frozen for all new
   residual candidates. Predeclare K4/V2g32, K4/V3g32, K4/V2g16, K3/V3g32.
   INT2 uses signed[-1,0,1], INT3 uses[-3..3], INT4[-7..7]. For each group,
   scale is `FP16(absmax(error)/qmax)` clamped to FP16 minimum normal; codes use
   nearest-even rounding and symmetric clipping. Use actual2/3/4bit packed
   buffers and independently reconstruct from their bits, including3bit
   cross-byte values. Freeze current K/V rounding, RoPE and HP behavior.
3. **Scope.** New task-local `offline_lowbit_screen.py` and this plan. Reuse
   independent metrics/codec helpers and existing source encoders. Adapt the
   actual `OfficialAttention` pool assembly already used in `fixed_probe.py`
   for the separately supplied original-trained book, retaining its FP16 center
   and production arithmetic. Record original-book hashes; they are not
   required to equal the residual-ft hashes recorded in the capture manifest.
   No production reader, model, evaluator, cache format or existing C01/C03
   script is modified. Root handles commit/sync/GPU execution.
4. **Success/decision.** Verify snapshot/residual-book hashes, actual original
   book identity, production INT4 bytes/scales and original-byte reconstruction
   bit-exact. Prove packed roundtrip for each code/group and compare sampled
   bytes with a separate Python-integer packing reference. Report served K/V
   reconstruction, QK, softmax KL, FP32/BF16 attention output error per request,
   loop and head. Original VQ contributes its observed production BF16 output
   error only; do not fabricate its unobserved scores/KL or FP32 accumulator.
   Present A and B independently for each loop and candidate, plus exact
   storage/per-loop payload accounting. No model-quality or speed guarantee
   follows from this one-layer screen.
5. **Risks.** Ternary2bit residuals can be much coarser, and group16 scales add
   bandwidth while mitigating outliers. INT3 reduces bytes but complicates
   packing/decoding; it may be slower. Different trained books and attention
   arithmetic are deliberately preserved for the real original-VQ comparator;
   the candidate's matched materialized oracle is not a production kernel.
   Teacher trajectories and related prompt templates limit generalization.
   New formats require all dispatch branches to understand their layouts;
   changing only the B4–16 payload reader would corrupt other shapes.
6. **Validation/resources.** Local syntax/source review and an independent
   review, then one free A100 using the existing environment. CLI takes
   `--snapshot`, `--book` (manifest-matched residual-ft), `--original-book`
   (same book as the original-VQ service arm), `--output`, `--layer`,
   `--eval-requests`, `--wall-seconds 1800`. Expected allocation budget is
   below8GiB; no measured runtime is assumed. Persist progress and failures.
   Report actual environment/source hashes, peak memory, wall time and explicit
   packed-buffer validation outcomes. Root validates the selected original-book
   hashes against service identity before interpreting criterion A.
