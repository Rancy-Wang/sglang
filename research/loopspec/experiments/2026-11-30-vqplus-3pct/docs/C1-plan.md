# C01: held-out residual-codec screening

This is the first **new** codesign implementation/validation round in this
task's 20-round budget. The parent agent approved this concrete plan before
implementation. No production kernel or training run is changed.

1. **Purpose.** Measure whether scale-free residual VQ offers a useful
   rate/distortion tradeoff on captured Ouro inputs, before paying for a new
   serving kernel. Compare RVQ4/G4 (latency-oriented) and RVQ8/G2
   (accuracy-oriented) against unchanged INT4, BF16 and parent-only controls.
2. **Steps.** Verify snapshot/book/file SHA256 values. Freeze the base
   manifest-matching codebook and use production `encode_steps` for shared
   parent assignment. The matched bundle was identified as `residual-ft`:
   parent-only controls therefore do not represent a separately trained
   original-VQ model. They isolate the residual contribution to this book.
   Requests0–7 fit residual dictionaries; requests8–15 evaluate them, with
   disjoint input-ID hashes. Use only `[8,N-64)` tokens for fitting and
   reconstruction metrics. Fit each kind/loop/head/group separately using
   at most4096 training token positions, deterministic seed20261130,
   eight Lloyd iterations and fixed zero correction. Export residual vectors
   in BF16. RVQ4 uses BF16-precomposed centers; RVQ8 adds BF16 residual vectors
   to BF16 parents in FP32. Evaluate the exact stated arithmetic, with HP8+64
   unchanged. Persist per-stage progress and trained dictionaries.
3. **Scope.** Add task-local `offline_rvq_screen.py` and this plan only.
   Dynamically import existing `loopvq_pack.py`, `encode.py` and
   `residual_encode.py`; do not edit them. Local syntax validation and review
   are followed by parent-managed Git sync and a single-GPU launch. This agent
   does not commit or launch remote GPU work.
4. **Success/decision.** The harness must validate all hashes and split
   boundaries, reproduce production INT4 packed codes/scales exactly with its
   independent Torch formula, and emit finite per-request/loop/head errors for
   raw/served K/V, fixed-query QK, softmax KL and attention outputs relative to
   BF16. The zero candidate must not worsen the encoder's actual chosen
   pre-RoPE loss relative to the same BF16 parent. Report ratios to INT4 and
   parent-only controls without asserting a required algorithmic win. Only
   promising held-out codecs advance to kernel design; this screen is not
   full-model accuracy, final-output KL, or a speed measurement.
5. **Risks.** Only one layer and each request's last-token query are captured.
   All histories follow the teacher, not the compressed autoregressive model.
   Prompt templates may be related despite disjoint IDs. Lloyd fitting has
   local minima, static dictionaries may miss outliers, and BF16 precomposition
   adds a K rounding point. FP16-parent materialized VQ is explicitly labeled
   a matched-arithmetic reference rather than the exact official VQ kernel.
6. **Validation/resources.** Run `python3 -m py_compile offline_rvq_screen.py`
   locally and review source before sync. Remote command from the target
   repository, after discovering the exact snapshot-matching book:

   ```sh
   CUDA_VISIBLE_DEVICES=<free GPU> <existing env>/bin/python \
     research/loopspec/experiments/2026-11-30-vqplus-3pct/offline_rvq_screen.py \
     --snapshot <verified a12-inputs-2k> --book <matching bundle> \
     --output <new run>/c01-rvq-layer23.json --layer 23 \
     --train-requests 0 1 2 3 4 5 6 7 --eval-requests 8 9 10 11 12 13 14 15 \
     --max-train-tokens 4096 --lloyd-iters 8 --wall-seconds 1800
   ```

   Proposed resource budget: one A10080GB, less than8GiB allocated GPU memory,
   initial expectation5–15minutes, hard task wall budget30minutes. These are
   budgets, not measurements. Candidate distances are chunked; do not allocate
   all token/group/centroid products at once. Output records actual runtime,
   peak allocated memory, versions and source hashes. On timeout/failure keep
   the partial JSON and report incomplete; do not silently weaken the split or
   number of iterations. Code changes after a failed run require C02.
