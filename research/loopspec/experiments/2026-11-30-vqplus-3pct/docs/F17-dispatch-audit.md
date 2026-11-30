# F17 dispatch audit: length-aware selection without device-to-host reads

This is a source/evidence audit and a proposed next experiment, not an
implemented optimization. No production code, graph keys, evaluators or
kernel sources were changed for this audit. F15 remains an explicitly
qualified N2048 experiment; its B16-only hook is not a general performance
policy. The source review includes F15 commit `065e39228`; local HEAD advanced
to `230c4fc6800bbe44f3a18576616bf2107678c57b` during the audit.
Subsequent task-local implementation was authorized separately and is
described in `F17-gate-plan.md`; the source/evidence audit below remains
distinct from GPU validation of that implementation.

## Measured evidence and its limits

F14's four `evidence/f14-matrix-{1024,2k,4096,8192}.json` files identify source
`b1c6c1d74a`, A100-SXM4-80GB, CUDA 13/PyTorch 2.14, layer 23, INT64 locations,
16 independently captured requests, and loops 0/3. Every file reports
`passed=true` and `bitwise_control_passed=true`. The table gives the range of
the two per-loop median latencies, in microseconds. These are hot-cache
single-layer CUDA-graph measurements, not full-service measurements.

| B | N | Original residual control | F02 consume512 | F12 combined PV | Original VQ |
|---:|---:|---:|---:|---:|---:|
| 4 | 1024 | 22.59–22.61 | 22.05–22.05 | 27.31–27.35 | 32.97–32.98 |
| 8 | 1024 | 34.97–35.02 | 34.61–34.78 | 41.71–42.53 | 50.28–50.43 |
| 16 | 1024 | 75.21–75.29 | 71.89–71.95 | 97.33–97.34 | 63.20–63.40 |
| 4 | 2048 | 32.46–32.62 | 31.98–32.06 | 40.75–41.92 | 52.73–52.78 |
| 8 | 2048 | 62.94–62.95 | 59.60–60.14 | 81.17–82.09 | 62.31–62.34 |
| 16 | 2048 | 127.99–128.02 | 122.71–122.76 | 114.88–114.90 | 101.41–101.52 |
| 4 | 4096 | 61.98–62.54 | 58.96–59.50 | 80.64–80.80 | 59.70–59.86 |
| 8 | 4096 | 116.59–116.64 | 110.22–110.33 | 151.85–152.02 | 99.99–100.87 |
| 16 | 4096 | 226.51–226.83 | 214.45–214.78 | 203.69–204.87 | 192.85–192.92 |
| 4 | 8192 | 116.60–116.69 | 110.22–110.23 | 150.96–151.08 | 98.92–98.92 |
| 8 | 8192 | 224.61–224.75 | 211.94–212.07 | 199.10–200.32 | 191.43–191.61 |
| 16 | 8192 | 438.12–438.18 | 415.53–416.57 | 388.44–388.61 | 369.06–369.16 |

F12's independent four-loop N2048 file, `evidence/f12-b16-2k.json`, reports
PV 114.742–114.962 us, control 128.504–128.718 us and original VQ
100.866–101.056 us. `combined_both` instead takes 126.893–127.006 us.
PV is still approximately 13.8% slower than original VQ in that file; selecting
the correct residual candidate does not itself meet the 3% goal.

The evidence supports a length-dependent experiment: B16 favors F12 at
2K/4K/8K, B8 favors it only at 8K, and B4 favors 512 threads at every measured
length. It does **not** locate the exact crossover, validate arbitrary mixed
lengths or padding, or establish performance throughout the gaps or beyond
8K. F14's local matrix alone also does not establish INT32 or other-layer
performance. Correctness and speed are separate claims.

## Actual data and graph paths

The relevant repository-relative source locations are:

- `python/sglang/srt/layers/attention/loopvq_backend.py:33`:
  `forward_decode` receives the real `ForwardBatch`, but passes only Q,
  layer, device `kv_indptr`/`kv_indices`, RoPE and scale to
  `backend.loopvq_official.forward`. A payload-extension proxy has no host
  length argument.
- `python/sglang/kernels/ops/loopvq/residual_attention.py:111`:
  payload preparation retains the hardware/head/layout guards and policy
  capacity 324. `use_payload` at line 133 restricts B4–B16. `forward` at
  line 140 performs static shape dispatch; the caller reduces its partials
  once through `official_reduce` after the selected stage1 launch.
- `python/sglang/srt/layers/attention/triton_backend.py:548`:
  `_fill_kv_indptr_and_indices` writes device indptr from the cumulative sum
  of `seq_lens` and packs read locations. `_update_decode_kv_buffers` at
  line 569 refreshes these buffers. Graph replay preparation at lines
  775–839 updates their contents while reusing captured views.
- `python/sglang/kernels/ops/loopvq/residual_attention_cuda.py:95`:
  the authoritative per-request length is `PTR[b+1]-PTR[b]`. The existing
  dummy rule changes it to zero if nonempty and `LOC[PTR[b]]==0`.
- `python/sglang/srt/model_executor/forward_batch_info.py:595`:
  `seq_lens_cpu` is an optional host mirror. Normal non-speculative
  `ScheduleBatch.prepare_for_decode` increments both mirrors at
  `python/sglang/srt/managers/schedule_batch.py:3613`. Other paths can omit
  the mirror; for example the recurrent merged-work path explicitly sets
  it to `None`. Triton advertises `needs_cpu_seq_lens=False` at line 148.
- `python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py:1469`:
  real batch size is padded to a graph bucket. Metadata is refreshed, then
  `backend.replay` executes the captured graph at line 1640. The Python
  payload proxy is not called anew for each replay. Changing a Python
  length condition after capture cannot change the already captured kernel.

Consequently, none of these are sound substitutes for an actual runtime
length predicate: `q.shape[0]`, allocated `kv_indices.numel()`, configured
`max_context_len`, an average inferred from `seq_lens_sum`, or lengths seen
only during capture. Device `.item()`, `.cpu()` and `.tolist()` would add
the prohibited synchronization; they must not be used for dispatch.

## Recommended next bounded experiment: two device-gated stage1 launches

This is the small next experiment requested after F16, not an instruction to
implement graph variants now. Derive one stage1 from frozen original payload
512 and another from F12 PV 256; preserve their numerical bodies, 32 logical
partial slots, R13 partition policy and current 32K/40K source transforms.
Add complementary predicates immediately after each kernel's existing
length/dummy normalization and **before any partial write or barrier**:

```cpp
const int begin = PTR[b];
int length = PTR[b + 1] - begin;
if (length && LOC[begin] == 0) length = 0;
const bool fast = (gridDim.x == 16 && length >= 2048)
               || (gridDim.x == 8 && length >= 8192);
// Compile-time FAST_BRANCH differs between the two unchanged bodies.
if (fast != FAST_BRANCH) return;
// Original split-policy computation, empty handling and stage1 body follow.
```

Every thread in a CTA sees the same request and predicate, so the early return
is CTA-uniform and precedes all `__syncthreads()`. All 32 split CTAs for a
given request agree. Empty and graph-dummy requests always use the original
branch, which must write every zero partial and `-INFINITY` LSE slot. The
skipped branch must write nothing; otherwise it could erase completed
partials from the branch that owns that request.

The extension wrapper launches original512 and F12-256 on the same existing
stream with their original physical geometries and shared-memory sizes.
Both receive the same tensors and logical split target. Their writes are
disjoint by request. After both launches the unchanged caller runs exactly
one `official_reduce`; do not call two complete attention forwards, merge
twice, allocate separate scratch, or copy partials between kernels. Separate
extension builds/names are the simplest way to retain distinct compile-time
thread constants without combining incompatible source globals.

Restrict the dual-launch wrapper statically to B8/B16. Other batches use the
original launch directly, retaining existing grouped/B1/B2/out-of-payload
dispatch. The predicate still uses actual device lengths at every graph
replay; no new argument from the scheduler, host length read, CPU
synchronization, graph-key dimension or CUDA Graph recapture is needed.
Keep the original policy capacity 324 distinct from either resident-capacity
measurement. Use original512 as the fallback control to isolate dispatch;
substituting consume512 is a separate implementation decision after F16.

The threshold policy is a **performance hypothesis**. In a mixed batch only
a few rows may take F12, so its utilization can differ from the homogeneous
F14 measurements. B9–B15 padded to B16 is another unmeasured physical-load
regime. Values above 8K require the existing numerical gates but have no
F14 speed evidence. Do not label the proposed lower-bound thresholds a
proven no-regression policy.

### Concrete experiment and decision rule

1. Compare unmodified original512, unmodified F12, and the complete pair of
   gated launches plus the single unchanged merge. Include disabled-branch
   CTA scheduling in the timings; measuring only the active kernel would
   omit the mechanism's main cost. Keep the existing 30 paired/rotating
   graph samples and original-VQ arm.
2. Use B8/B16 at N1024/2048/4096/8192, plus 2047/2048/2049 and
   8191/8192/8193, and the actual N2048 service decode interval. Also test
   1/2/4/8/15 fast rows mixed with short rows, reversed row orders, empty
   rows, and 9–15 real requests padded to B16. Preserve frozen arithmetic
   and compare output, every partial and every LSE bitwise to the original.
3. Capture once, mutate only PTR/LOC data, and replay transitions in both
   directions: all-short → mixed → all-fast → empty/dummy → all-short.
   Prefill scratch with NaNs each time. Verify there are no unwritten or
   multiply-overwritten logical slots. Keep INT32/INT64 and 32K/40K cases.
4. Reject if correctness differs or complete dual-launch latency erases the
   target benefit. Report short/mixed/padded regressions individually; do
   not average them away. Full service must still compare the same greedy
   IDs and satisfy its original-VQ target. Do not infer a service win from
   standalone stage1 savings.

At B16/N2048 F14 leaves only about 13.1 us of savings versus original
residual control. Both grids still schedule all their CTAs even when one
branch returns; dispatch has a finite overhead budget. Its overhead cannot
be assumed negligible from the uniform predicate's instruction count.

## Longer-term option already supported by this runner

If dual-launch overhead is too large, the repository already exposes
`AttentionGraphVariants`, `ShapeKey.attention_variant`, capture labels and
`get_capture_attention_variant`. The runner captures each label at
`decode_cuda_graph_runner.py:1207`, then selects the label before replay.
A future LoopVQ residual variant can select original/F12 graphs using the
existing CPU mirror **only when present and on CPU**, otherwise select the
original graph. This preserves a one-stage1 graph with no D2H synchronization.
Ordinary decode's host mirror is maintained from host state; it need not be
reconstructed from a device tensor.

`Dsv41CandidateGraphVariants.select` is the appropriate structural precedent
for a missing-metadata fallback. Do not copy `DsaGraphVariants.select`'s
GPU `.max().item()` fallback. A future selector must check real batch size,
padding and min/max lengths, not only the longest request. Only residual
page-head SM80 callers should receive a new selection argument; the shared
LoopVQ backend also constructs `OfficialAttention` for residual_bits=0 and
must preserve that interface. This option changes capture and dispatch
integration and is explicitly outside the current read-only task.

## Exact F15 context/reference and memcheck procedure

The current remote tool was confirmed by the root agent as
`/usr/bin/compute-sanitizer`, version **2025.1.0**, with key-form
`--kernel-name`. It is not at `$CUDA_HOME/bin`; the historical 2023 help
artifact's `--kernel-regex` spelling must not be reused. Before the run save
the actual version and `--tool memcheck --help` output. The commands below
use that confirmed spelling and existing test CLI; fill the four path/device
variables with the selected frozen worktree, its Python, evidence directory
and an idle GPU. Keep the established CUDA/compiler/library environment.

```bash
# Existing values to set: vq_repo, vq_python, vq_out, vq_gpu.
vq_task="$vq_repo/research/loopspec/experiments/2026-11-30-vqplus-3pct"
vq_profile="$vq_repo/research/loopspec/experiments/2026-11-27-residualquant-profile"
vq_check="$vq_repo/research/loopspec/experiments/2026-11-27-sglang-accuracy/check_context.py"
/usr/bin/compute-sanitizer --version > "$vq_out/sanitizer-version.txt"
/usr/bin/compute-sanitizer --tool memcheck --help > "$vq_out/sanitizer-help.txt"

# Generate the oracle cache in the same environment, with the candidate disabled.
env -u VQ3_FIXED_CANDIDATE CUDA_VISIBLE_DEVICES="$vq_gpu" \
  PYTHONPATH="$vq_profile:$vq_repo/python" \
  "$vq_python" -u -c \
  'import runpy,sys; from run_isolated import bootstrap; bootstrap(); p=sys.argv.pop(1); runpy.run_path(p,run_name="__main__")' \
  "$vq_check" --write-reference "$vq_out/context-oracle.pt" \
  --output "$vq_out/context-original.json" > "$vq_out/context-original.log" 2>&1

# F15 changed-kernel memcheck, with the same saved oracle and current hook.
env CUDA_VISIBLE_DEVICES="$vq_gpu" VQ3_FIXED_CANDIDATE=combined_pv_b16 \
  PYTHONPATH="$vq_task/hooks:$vq_task:$vq_profile:$vq_repo/python" \
  /usr/bin/compute-sanitizer --tool memcheck --error-exitcode 97 \
  --kernel-name kns=combined_stage1 \
  "$vq_python" -u -c \
  'import runpy,sys; from run_isolated import bootstrap; bootstrap(); p=sys.argv.pop(1); runpy.run_path(p,run_name="__main__")' \
  "$vq_check" --read-reference "$vq_out/context-oracle.pt" \
  --output "$vq_out/context-f15-memcheck.json" > "$vq_out/context-f15-memcheck.log" 2>&1
vq_memcheck_rc=$?
printf '%s\n' "$vq_memcheck_rc" > "$vq_out/context-f15-memcheck.exit"
test "$vq_memcheck_rc" -eq 0
```

Use the project's normal non-errexit status-capture wrapper around the final
command so a failing sanitizer still leaves its `.exit` file. The explicit
`bootstrap` wrapper is necessary if using the isolated kernel package
environment: `run_isolated.py`'s CLI allowlist does **not** accept
`check_context.py`. The wrapper leaves `check_context.py` unmodified and
retains ordinary hook import interception. A full-serving Python environment
may instead run `"$vq_python" -u "$vq_check" ...` directly.

To cover all original/fallback/grouped stage1 kernels in the same test,
replace the single filter with `--kernel-name kns=stage1`; it also matches
`combined_stage1`. This is broader stage1 coverage, not a claim that every
PyTorch/oracle/merge kernel was instrumented. F12's preparation checker is
named `bfround_check_kernel`, so it is not matched by either stage1 filter;
its existing exhaustive conversion test still runs, but a stage1-filtered
pass does not constitute a memory-sanitizer pass for that checker. Use its
own filter or an unfiltered run if that extra coverage is required. Future
F17 kernel names must be checked again rather than copying the F15 filter.

`check_context.py` compares the cached test-source SHA, seeded pool/RoPE SHA
and every query/PTR/LOC input fingerprint. A cache from a different seed,
test source or RNG environment must fail rather than be regenerated in the
middle of a sanitizer run. This cache is an independent oracle, not a
cached F12 output. It avoids large oracle decoding temporaries while leaving
the tested full-batch candidate launch and assertions unchanged.

The context test exercises 60 normal cases and graph length/padding replay,
including B16/40K. Under the hook, **both** its `old` 32K object and `new` 40K
object use F12 for B16; therefore `old_range_bit_exact` there proves 32K/40K
source consistency, not F12-versus-original bitwise equivalence. Keep the
independent fixed_probe exact-control evidence and same-format service token
comparisons as separate gates. The isolated context run has one process;
verify its two context-specific preparation receipts and hashes. The
service run separately requires two TP PIDs through `verify_hook`.

Acceptance requires successful application JSON, process exit zero, zero
reported sanitizer errors, correct source/extension receipts, and evidence
that the requested filter actually matched the loaded candidate kernel.
An empty matching set plus `ERROR SUMMARY: 0 errors` is insufficient. No
memcheck result or new dispatch performance result was produced by this
read-only audit.
