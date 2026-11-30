# F22 — Fuse query RoPE and raw HP writes

Status: standalone implementation approved by the parent agent. This is
candidate F22, the second candidate in the newly authorized F21–F30 allowance.
The parent schedules GPU execution and commits; this agent creates only the
new standalone source/probe files. Service activation must wait for standalone
gates. The parent agent is implementing F21 separately.

Inspected source: local `loopspec-test` at
`53ea03e7eedb4131b052f38c56b1986713bd90cb`. The completed service control was
measured at `bb841ead6b84d111c16141868293e9b82aa53412`; source hashes must be
checked again before implementation. Keep the F01–F20 record intact.

## 1. Purpose and frozen contract

Remove a redundant per-attention invocation while retaining the existing
compressed cache exactly: shared parent indices, BF16 parent centers, INT4
`[-7,7]`, FP16 group-32 scales, pre-RoPE reconstruction, and served BF16 rounding
are unchanged. F22 changes current-token preparation only. It introduces no
reconstructed-history cache and does not use the C08 codec.

The two acceptance objectives remain separate:

- Principal attention latency must be at most `1.01 * actual_original_VQ` under
  the unchanged operator protocol. F22 prelude savings cannot be counted toward
  that result.
- Full service throughput must be at least `0.99 * actual_original_VQ`, using
  matched A12 GPU2/6 (parent-verified pair; A13 is fallback), TP2, four loops,
  B16, input 2048, output 128, the unchanged
  common-token-barrier evaluator, and the declared runtime/link environment.

The corrected F20 medians are original VQ 413.6595202689 and F18 VQ+
404.8659506876 tokens/s. The new service threshold is 409.5229250662 tokens/s.
At B16 this is a reduction from 39.5192531573 to 39.0698518219 ms per decode
step: approximately 449.4013 us, or 1.1372% of candidate step time. This is an
arithmetic target, not an attribution of the gap to the prelude.

Source path and current behavior:

1. `OuroAttention.forward` in `python/sglang/srt/models/ouro.py` projects QKV and
   calls `OuroRotaryEmbedding.decode(..., preserve_key=True)` for LoopVQ.
2. `decode` substitutes a persistent scratch K tensor, then invokes the generic
   Q+K RoPE kernel. Its transformed scratch K is discarded; the original raw K
   remains available to the cache writer.
3. `loopvq_backend.forward_decode` calls `pool.set_kv_buffer(...,
   is_decode=True)`. This calls `encode.write_hp` and returns immediately.
4. `_write_hp` stores raw BF16 K and V at `out_cache_loc - hp_global_offset`.
   It writes only when the local slot is in `[0, hp_size)`.
5. The unchanged `ResidualAttention.forward` then reads the HP and compressed
   tiers and invokes the existing merge.

Thus a full four-loop/48-layer decode step contains 192 generic RoPE calls
and 192 separate HP-store calls. CUDA Graph replay captures these device
operations; removing Python allocations or function calls alone does not remove
their replay cost.

## 2. Proposed implementation sequence

First implement and validate a standalone task-local prelude. Retain the exact
query computation from
`python/sglang/kernels/jit/csrc/elementwise/rope.cuh::rope_rotate_head` and the
existing fused RoPE compiler settings. The query branch still reads FP32 RoPE
coefficients and writes BF16 Q in place. In the other head branch, replace
scratch-K rotation with bit-preserving loads of raw K/V and writes to the same
HP locations as `_write_hp`. Do not rotate K, modify raw K/V, or touch parent
indices/residuals/scales. Preserve actual Q/K/V strides from the QKV projection.

Use SGLang's existing `load_jit` path with a unique F22 module name and an
absolute task-local CUDA header path. The loader explicitly supports external
absolute sources and supplies the same TVM-FFI/includes/default compiler flags
as the existing RoPE module. Include or reuse the frozen RoPE helper directly;
do not hand-rewrite its arithmetic or silently introduce `--fmad=false`, fast
math changes, or a lower-precision coefficient path. Record the generated
build specification and all helper hashes. A compiled query-bit mismatch is a
rejection, not a reason to relax the gate.

After standalone gates pass, add an explicit opt-in import hook, enabled only
for the VQ+ service arm. It patches `OuroAttention.forward` after the normal
module import. A narrowly copied, source-hash-guarded decode branch will:

1. Run the unchanged `qkv_proj` and split Q/K/V.
2. Obtain `self.attn[depth]`, its logical layer ID, the original RoPE cache,
   `forward_batch.out_cache_loc`, and that layer's HP K/V buffers.
3. Invoke the fused prelude.
4. Call the unchanged attention object with `save_kv_cache=False`, since this
   call has already written exactly the required raw HP rows.
5. Run the unchanged `o_proj`.

All nonselected branches call the saved original `OuroAttention.forward`:
prefill, nonoptimized mode, original VQ, BF16, SpecVQ, unsupported hardware,
unsupported dtype/strides/head geometry, and nonselected batch sizes. The first
service specialization is residual INT4, SM80, local H8/D128, full-depth
ordinary decode, and captured B16. Its explicit batch guard does not imply any
runtime-length guarantee for the separate F18 attention hook.

Prepare the F22 module in a wrapped `OuroAttention.__init__` after the normal
constructor, once per device via a cache, before graph capture. Preparation
must reject capture-time compilation. The opt-in sitecustomize imports no
torch/SGLang eagerly. It can execute the existing task-local payload hook under
a private module name before installing its own Ouro import finder, preserving
the chosen F18/F21 core hook and its original source receipts.

No cross-call pending-write flag is needed: the special forward branch passes
`save_kv_cache=False` explicitly. No tensor-ID cache, host length readback,
global monkeypatch of `pool.set_kv_buffer`, or skipped pool-lifetime event is
allowed. A single fused prelude completes its writes before attention on the
same stream, avoiding a cross-CTA publication race inside attention itself.

## 3. File and API scope

Approved new task-local standalone files:

- `prelude_f22.cuh`: fused query-RoPE/raw-HP-store CUDA implementation and
  strict shape/stride/dtype/device validation.
- `prelude_source.py`: deferred compilation, source/build hashes, and a
  capture-safe invocation API. Inputs are Q, raw K, raw V, positions, FP32 RoPE,
  HP K/V for one logical layer, out-cache locations, and HP global offset.
  Mutations are Q and those HP buffers only.
- `prelude_probe.py`: independent bitwise, graph, padding and timing checks.
- Deferred `prelude_hooks/sitecustomize.py`: opt-in delayed Ouro import hook, with
  separate `VQ3_PRELUDE_HOOK` installed/prepared/selected receipts.

If promoted to the service test, extend the existing task-local
`service_baselines.py` with an explicit prelude selection. It must clear the
prelude environment from original VQ/BF16 arms, select the prelude hook path
only for VQ+, retain all server/evaluator flags and references, and record the
new source hashes and both TP preparation receipts. The existing main kernel
candidate option remains independent. These edits require parent approval and
ownership coordination before implementation.

Production source files remain unchanged. Source anchors to validate include
`OuroAttention.forward`, `OuroRotaryEmbedding.decode`,
`loopvq_backend.forward_decode`, `LoopVQKVPool.set_kv_buffer`, `_write_hp`,
`rope_rotate_head`, and the RoPE JIT loader/default flags. The original VQ
reader, baseline prelude, residual encoder, pool allocation, metadata and
allocator lifetime/flush behavior remain the frozen controls.

## 4. Expected effect and decision criteria

The expected mechanism is one prelude device launch instead of two per
attention and elimination of discarded scratch-K rotation. It does not speed
the residual reconstruction instructions in the main attention kernel.

Historical 2026-11-27 CUPTI traces at B16 contain 1920 `_write_hp` calls over ten
decode steps, totaling about 4.00–4.16 ms per TP rank; Q+K RoPE totals about
4.35–4.41 ms. These old traces are useful for identifying repeated operations,
not for attributing the final F18 gap or predicting a speedup. They used older
source, hardware/runtime conditions and profiled execution. New fused work is
not free, and graph-node timings need not add linearly to service walltime.

Retain F22 only if all byte/graph/lifecycle gates pass and a paired standalone
prelude benchmark improves reproducibly. The decisive service result remains
the unchanged unprofiled evaluator. A prelude-only gain does not establish the
separate core-kernel 1% objective. Reject an output or HP-bit difference,
capture-time compile, changed cache lifetime, baseline-arm hook activation,
measurable prelude regression, or failed full-service reference comparison.

## 5. Risks and explicit correctness boundaries

- Query rounding must match the actual optimized generic RoPE implementation,
  including compiler contraction behavior. An algebraic rewrite is insufficient.
- Raw K and V must remain byte-identical after Q's in-place update. Test the
  real strided split views of one QKV projection, not only contiguous tensors.
- Graph padding can map fewer real requests to B16. Query RoPE must retain the
  existing behavior for every captured row; HP writes must use the same bounds
  predicate as `_write_hp`. Zero/negative/out-of-range locations must not write.
- Positions and out-cache locations can have distinct INT32/INT64 types. The
  implementation must support or explicitly fall back on each declared pair;
  no unchecked narrowing is permitted.
- The HP prefix/recent ring, slot offsets, physical request reuse and logical
  `depth * 48 + layer` identity are unchanged. No write may alias another layer.
- `save_kv_cache=False` is used only after the fused write has completed in
  stream order. Existing scheduler/forward event ordering and eight-token flush
  remain untouched. Do not move the write into main attention without solving
  publication to other CTAs.
- Every compiled module and test tensor must exist before CUDA Graph capture.
  Separate streams/graphs need independent test buffers; a mutable Python
  singleton must not carry request-specific state between replays.
- A no-change main attention replay may still coexist with a service regression
  caused by the new prelude. Measure both, never combine independent best runs.

## 6. Validation and measurement plan

Before GPU execution, require source-hash guards, AST/import-path inspection,
no eager torch/SGLang import in sitecustomize, and a cross-review. The parent
will schedule all GPU work on isolated A12 GPU2/6 with same-device controls
(A13 fallback), under the corrected
CUDA environment; this plan does not launch anything.

Cross-review additions: raw-K/V heads use their local KV-head number, never the
generic RoPE host-side pre-offset K-pointer convention; position and location
index types are dispatched independently; invalid locations suppress only HP
writes, never query rotation.

The standalone reference is the actual existing optimized Q+scratch-K RoPE
followed by production `write_hp`. Compare:

- All Q bits after preparation, all written HP K/V bits, and unchanged raw K/V.
- Unwritten HP sentinel rows, surrounding allocations, and every logical layer
  slot. Include noncontiguous QKV split strides and finite BF16 edge values.
- B1/2/4/8/16/32/64 fallback contracts; B16 active and padded populations;
  positions around RoPE boundaries through the supported context limit;
  repeated positions; valid HP prefix/recent locations; invalid/padding locs.
- Repeated/changing-location graph replay, abort/reuse, ring wrap, and separate
  streams. Check the downstream attention output/partial/LSE against the exact
  unchanged main kernel when fed the two resulting Q/HP states.

For prelude-only latency, time **both** baseline operations together against
the single fused operation. Use precreated independent QKV fixtures in a graph
so each is transformed once per graph execution. Reset fixtures identically
outside each event interval; no reset work is moved out of a service timing.
Use the same fixture count, streams, outputs, warmup and paired-order samples
for both arms. Report this as a prelude diagnostic, including both operations
for the baseline, not as the principal attention benchmark.

For complete service, use `service_baselines.py` with the new explicit prelude
option, an independently selected fixed-format attention parent, the existing
current-INT4 lifecycle/wide references, and the unchanged B16/2048/128 flags.
Collect three samples per arm, original VQ and BF16 identities, raw JSONL timing
events, hook receipts from both TP ranks, runtime/link provenance, and complete
ownership monitoring. Independently recompute all rates. Profiled timelines
may diagnose residual costs but are not acceptance throughput.

Suggested implementation order is standalone bit-exact prelude, standalone
paired diagnostic, opt-in service hook, then lifecycle/wide and three-arm
service. Do not integrate the service hook if standalone correctness fails.
Keep F21 main-kernel measurements and F22 preparation measurements separately
named throughout the report.

### Standalone implementation checkpoint

The three standalone files now exist. The hook and service-driver changes are
deferred. The CUDA source directly includes the frozen production RoPE header;
its query helper and compiler defaults are not copied into a new arithmetic
implementation. Independent position/location dispatch covers all four
INT32/INT64 combinations. The host accepts aligned canonical strided QKV views
or nonoverlapping query inputs and rejects unsafe query/HP aliases.

Local checks completed without torch or a GPU: Python AST, CLI `--help`, frozen
helper/compiler hashes, CUDA brace balance, and an independent worker/channel
census showing exactly one owner per Q/K/V element for B0/1/2/4/8/16/32/64.
CUDA compilation and numerical/performance execution are not yet results.

Parent-run interface from the repository root:

```sh
python research/loopspec/experiments/2026-11-30-vqplus-3pct/prelude_probe.py \
  --output RUN/f22-prelude.json --fixtures 32 --repeats 30
```

`RUN` is the parent-selected remote evidence directory. Default scope is 384
exact cases, host rejection checks, changing-input/padding graphs, two
independent stream pairs, an unchanged F18 mixed-history downstream bit check,
and paired prelude timing. The default 900-second alarm and 8-GiB torch
allocator cap exclude compilation/driver allocations from the memory cap.
Optional `--rope` supplies an existing FP32 cache with at least128 positions;
the default is synthetic FP32 NeoX coefficients through40960, with no model
quality claim. No service activation follows automatically from this script.
