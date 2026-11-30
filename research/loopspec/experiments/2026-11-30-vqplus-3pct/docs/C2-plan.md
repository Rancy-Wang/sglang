# C02 proposal: distinguish limited fitting from codec limitations

Status: proposed; no source changes and no GPU launch by this subagent.
Cross-reviewed with `codesign_kernel`.

1. **Purpose.** Test whether C01's failure to match INT4 attention-output
   fidelity comes mainly from using4096 fitting examples/group and eight Lloyd
   steps. C01 completed in19.19seconds on A10080GB, peak3.2025GiB allocated,
   with production INT4 codes/scales bit-exact. RVQ8/G2 reduced overall QK RMSE
   but increased softmax KL by3.70–10.86times and BF16 attention-output RMSE by
   2.53–3.70times. This round tests fitting coverage/convergence only.
2. **Steps.** Rerun the unchanged C01 script with `--max-train-tokens 16384`
   and `--lloyd-iters 32`. There are actually8×(2048−8−64)=15808 distinct
   training positions, so the larger cap selects all of them. Freeze seed,
   request split, manifest, layer23, all four loops, BF16 residual export,
   zero centroid, arithmetic contracts, and both candidate formats. Do not
   change initialization, objective or quality thresholds in this round.
3. **Scope.** No Python/source edits. New output files
   `c02-rvq-layer23.json`, `.dictionaries.pt` and partial progress artifacts
   under the task run directory. Preserve every C01 artifact. Confirm script
   SHA256 remains
   `61aa90b53fc8a88e27c62feac9a2f89b2adf9879be3fe3735c1612095cd579b7`
   and the imported encoder/pack hashes match C01 before launch.
4. **Success/decision.** Require the same exact INT4 and finite/zero-candidate
   checks. Compare matched request/loop/head reconstruction tails, QK error,
   softmax KL and BF16/FP32 output error against C01 and current INT4. To
   advance as a quality-preserving candidate, output RMSE and softmax KL must
   be no worse than INT4 in every tested loop, with no concealed severe head
   regression. A gain over C01 alone does not pass. If RVQ8 remains materially
   worse, stop increasing unweighted Lloyd budget and diagnose error location
   and K/V contributions before changing the codec. A pass remains a one-layer,
   final-query screen, not full-model accuracy or ≤3% performance success.
5. **Risks.** Larger fitting coverage and more iterations change together, so
   a win establishes that C01 fitting was insufficient but does not identify
   which factor mattered. Static codebooks still lack token-adaptive range
   protection. Unweighted reconstruction MSE ignores the softmax distribution,
   and longer fitting can improve average error while worsening tails. The
   captured prompts share a generator/template; request-disjoint validation
   is not independent-domain validation. Keep all original limitations in the
   result rather than extrapolating to autoregressive generations.
6. **Validation/resources.** Root rechecks GPU availability and runs the same
   environment/source as C01, one GPU, same manifest-matching residual-ft book:

   ```sh
   CUDA_VISIBLE_DEVICES=<free GPU> <C01 env>/bin/python \
     research/loopspec/experiments/2026-11-30-vqplus-3pct/offline_rvq_screen.py \
     --snapshot /homes/ruoxi07/experiments/loopvq/2026-11-26-vqpage/a12-inputs-2k \
     --book /homes/ruoxi07/experiments/loopvq/2026-11-26-residual/artifacts/residual-ft \
     --output /homes/ruoxi07/experiments/loopvq/2026-11-30-vqplus-3pct/c02-rvq-layer23.json \
     --layer 23 --train-requests 0 1 2 3 4 5 6 7 \
     --eval-requests 8 9 10 11 12 13 14 15 \
     --max-train-tokens 16384 --lloyd-iters 32 --seed 20261130 --wall-seconds 1800
   ```

   Budget remains30minutes and less than8GiB allocated GPU memory. A rough
   expectation is1–5minutes based on C01, not a measured C02 result. The
   training-distance working set grows with sample count; retain the existing
   group chunking and collect actual peak memory/runtime. Preserve partial
   output on failure. No new code candidate is introduced during the run.

## Why not immediately fit to the single captured attention query?

C01 already shows a distinction between average and tail error. RVQ8's maximum
served-K absolute errors are1.44–2.13 versus INT4's0.31–0.38; V maxima are
0.75–1.05 versus0.10–0.15. These are measured tails. Their overlap with
high-attention tokens has **not** yet been measured, so a causal statement
about outliers dominating output would be premature.

For small score perturbations, teacher-to-candidate softmax KL has leading
term `0.5 * Var_{p_teacher}(delta_score)`. This is a probability-weighted,
centered error; uniform QK MSE optimizes a different quantity. C01's higher
softmax KL establishes a K-side attention-distribution problem even where
uniform QK error is smaller. V's separate contribution requires an ablation.

If C02 fails, the next proposed round should first reuse its frozen dictionaries
to compare `(K_candidate,V_BF16)`, `(K_BF16,V_candidate)` and the combined
candidate. Add per-head weighted centered score error, top-attention-token
error, tail quantiles, signed bias and teacher-probability weighted V-output
error. Only then choose a train-only attention-weighted fitting objective or
an outlier-preserving codec. Fitting directly to the one last-token query can
overfit that position; additional queries would be needed before general
quality claims. This diagnostic extension is not implemented or authorized
by this proposal alone.
