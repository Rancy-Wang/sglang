# C11: frozen conditional-codec quality across captured context lengths

Root authorized this validation round. Only this plan and the new
`frozen_conditional_quality.py` are written. C06/C08/C09 sources, tables,
shared report/context, production readers and evaluators remain unchanged.

1. **Purpose and contract.** Evaluate the already fitted C06 layer23 codec
   at captured lengths1024,4096,8192, requests8–15 and all four loops' final
   queries. Freeze BF16 precomposed tables, parent assignments/encoder,
   child selection, packing, RoPE and output boundaries. This extends the
   fixed-query quality evidence; it does not measure full-model accuracy,
   compressed rollouts, speed or real multi-layer generalization. A means
   lower BF16 output RMSE than actual original-trained VQ's production
   output. B separately means no worse output RMSE and KL than current INT4.
2. **Steps and leakage checks.** Verify the C06 completed JSON, table artifact
   digest, full provenance and selector/metric/INT4-helper hashes. Read the
   original2K training snapshot only on CPU to verify request0–7 token IDs
   against the hash-bound training manifest; never use their KV to refit.
   For each new manifest, require the exact residual/original book identities,
   layer23, same TP/head geometry, four loops and the predeclared length.
   Load only held-out requests8–15 into the GPU experiment. Reject duplicate
   evaluation token hashes, training hash matches or a complete shorter
   token sequence equal to a training-sequence prefix. Record common-prefix
   lengths, including same-request prefix correlation across contexts; these
   captures may be related rather than independent samples. Select frozen
   children and decode actual packed bytes with the unchanged C06 helper.
3. **Scope and controls.** New script accepts three `--snapshots`, original
   `--training-snapshot`, residual/original `--book` paths, C06 `--tables` and
   `--quality-json`, and a new output JSON. Reuse `read_inputs`, `select_k/v`,
   `packed_decode`, `local_check`, scalar INT4 and metric helpers read-only.
   Independently require production INT4 packed bytes/scales and materialized
   values to agree exactly. Run unchanged OfficialAttention with the actual
   original FP16 book. Also report the current page2 ResidualAttention output
   on the same teacher target as an auxiliary deployed-INT4 control; the
   primary B gate remains the C06 materialized output/KL definition so a
   dispatch/reduction change cannot silently redefine it. No new conditional
   CUDA reader is generalized beyond its B16/N2048 prototype here.
4. **Success and stop rules.** Persist per context/loop reconstruction,
   support/child usage, QK error, softmax KL, FP32/BF16 output error and
   request/head rows. Record original VQ output-only errors; its internal
   QK/KL/precast FP32 result are not observed. Report A and B independently
   for every context/loop, plus regression counts, without failing execution
   merely because a quality gate fails. Any hash, shape, byte/scale or
   materialization mismatch stops as a validation failure; do not refit,
   relax equality or silently adapt C06 encoder semantics. Require all12
   predeclared context/loop cases for a complete result.
5. **Risks and resources.** Frozen parent support may deteriorate at longer
   contexts; report eligible-token coverage and unsupported fallback rather
   than interpreting failure as a universal format result. A fixed query on
   BF16 teacher histories omits compressed-history propagation. Full prompt
   prefix relationships limit independence even when request IDs are disjoint.
   Process one context at a time, free its pools before the next, enforce a
   PyTorch allocator cap of16GiB and a900s wall cap. Selection remains the
   unchanged chunked16x16 K search; no training tensors enter fitting because
   no fit function is called. Driver/extension memory is outside the allocator
   cap and must be monitored by root.
6. **Verification and execution.** Locally check AST/CLI, source/helper
   identities, frozen-helper call sites and the leakage-prefix logic; request
   peer read-only review. Root owns commit/sync and one monitored GPU run.
   Before launch, verify all three snapshot paths/manifest lengths and an
   unoccupied supported SM80 GPU. Persist JSON after every kind/loop and
   context; report peak allocation and actual wall time. Stop on an
   incompatible capture/helper contract and preserve the error. Full-model
   task accuracy remains explicitly unmeasured even if all A gates pass.

Local pre-GPU checks pass: Python AST compilation, extracted CLI `--help`,
synthetic complete-prefix/equality leakage rejection and nonidentical-prefix
acceptance, absence of fitting calls, and exact agreement of all frozen C06
selector/metric/scalar/encoder/original-reader/reference file hashes. Local
PyTorch/CUDA execution is unavailable; no GPU success is inferred.

CLI contract (root supplies the verified capture directories):

```text
frozen_conditional_quality.py
  --snapshots SNAPSHOT_1024 SNAPSHOT_4096 SNAPSHOT_8192
  --training-snapshot ORIGINAL_C06_SNAPSHOT_2048
  --book RESIDUAL_FT_BOOK
  --original-book ORIGINAL_TRAINED_VQ_BOOK
  --tables C06_CONDITIONAL_TABLES_PT
  --quality-json C06_COMPLETED_JSON
  --output NEW_C11_JSON
  --wall-seconds 900
```

Snapshot order is immaterial; manifests must identify exactly1024,4096,8192.
The script evaluates in increasing length order and checkpoints all12 cases.
Its top-level `passed` means validation/execution completed, while A/B results
are reported separately and may fail. A failed quality gate never causes a
refit or a relaxed comparator.

Peer read-only review also passes without a blocking issue: original/paged
pool closure binding, cross-context garbage collection, eight-request/HP
geometry, original FP16 book/slot selection, shared-parent support masks,
INT4 bit checks and the common BF16 teacher/B definition are consistent.
No GPU compilation or execution has been performed by this subagent.
