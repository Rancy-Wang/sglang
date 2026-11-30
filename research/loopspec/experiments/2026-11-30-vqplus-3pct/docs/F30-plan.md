# F30 — Return empty CTAs before computing per-split length

Status: parent authorized implementation after the read-only proposal. F30 is
the tenth and final candidate in the user's additional F21–F30 allowance.
F01–F20 remain historical completed rounds; this does not authorize F31 or a
replacement candidate after rejection. No GPU/commit is delegated to this
subagent. Parent: independent F18 `scale_source.vector`, inspected from
`9f08bac20b1f9d9d6cd1675e508a10d84e9a906e`.

## 1. Purpose and evidence

Avoid the runtime integer division and subsequent partition arithmetic in
CTAs that are already known to be empty. The principal B16/H8/N2048 policy
uses5 active splits out of32:640 active and3456 empty CTAs. All4096 still
launch, and all32 output/LSE slots remain written. This changes early-exit
work, not physical grid size, split policy or the number of active CTAs.

The independent reviewer found a long F18 entry sequence (287 instructions
before the first barrier in the inspected SASS) including runtime division
before the old empty test. Static instruction count is not its measured time.
The experiment needs compiled control-flow evidence that empty CTAs skip the
division. It is distinct from rejected F08, which compressed the physical grid
and serially visited logical splits with another barrier.

## 2. Exact change and proof

Move the existing declaration

```cpp
const long dst = ((long)b * H + h) * SPLITS + split;
```

to immediately after the unchanged `active` expression and before `per`.
Insert one uniform CTA branch:

```cpp
if (!length || split >= active) {
    if (tid < 128) OUT[dst * 128 + tid] = 0;
    if (!tid) LSE[dst] = -INFINITY;
    return;
}
```

The write statements exactly match the old empty branch. Keep the original
`per`, `start`, `count`, `CUDA_KERNEL_ASSERT(per <= CAP)` and `if (!count)`
branch unchanged. Do not add vector stores, change the table/prepass or combine
F23–F29. The earlier batch/target assertion and graph-dummy length handling
remain in their original positions.

For positive length and active>=1, `per=ceil(length/active)` implies
`active*per >= length`. Thus every split>=active has start>=length and original
count0. At length0, per/start/count are0 for every split. The new branch writes
exactly the original values in both cases. Other CTAs run precisely the old
partition and arithmetic path, including any remaining count0 case. The proof
covers any active1..32, so it does not depend on the B16 policy choosing5.

## 3. Scope and interface

Add only task-local `empty_source.py` and this plan. Use strict replacement
anchors, an independent kernel/module name and the standard
`prepare(device, max_context_len=32768) -> (extension, actual_capacity)`.
Preserve the16-tensor/3-scalar ABI, policy324 versus diagnostic capacity,
SM80 flags, context32K/40K expansion, packed-BF16 checker, GLOBAL=1/ASYNC=0,
256 physical threads,512 logical reduction topology, every barrier and the
full B*H*32 grid. Root owns fixed_probe selection, SASS gate and GPU execution.

Original parent indices, BF16 centroids, INT4 bytes, FP16 scales, FP32 recovery
and RoPE, BF16 boundaries, HP paths and all FP32 sum trees remain untouched.
Actual original-trained VQ remains the denominator; operator and service
targets remain <=1.01 latency and >=0.99 throughput, measured separately.

## 4. Expected effect and decision criteria

Only the work performed by empty CTAs can shrink; launch count and zero-output
traffic remain. No numeric speed estimate or claim of eliminating the full
remaining gap is justified. Confirm in actual INT32 and INT64 SASS that the
uniform empty decision dominates the variable-division sequence (or otherwise
predicates that sequence off for empty CTAs). Reject before attention timing
if division still executes for these CTAs. The inherited BF16 checker during
preparation is allowed; it is not an attention performance measurement.

After the SASS gate, require exact all32 partial/LSE/output and independent
oracle, then reproducible paired improvement over F18. A useful local gain is
not completion of the original-VQ1% targets. Report the outcome honestly if
the final round does not close either gate.

## 5. Risks and boundaries

The extra branch may lengthen active-CTA entry, alter register allocation or
change scheduling, erasing the empty-path saving. Since F18 already returns
empty CTAs before QK, the avoidable work is only the earlier entry arithmetic.
The compiler may hoist the division; source order alone is not evidence.

For unsupported oversized contexts, active CTAs retain the same per<=CAP
assertion; empty CTAs may now return without executing that assertion. This
does not enlarge the supported input contract. Existing32K/40K and valid
location/stride constraints remain. Length0 and first-location0 dummy requests
retain full zero/-Inf outputs. No short-context dispatch improvement is assumed;
retain the512-thread control and existing fallback boundaries.

## 6. Validation and final-round ledger

Before GPU: AST/compile/whitespace, generated32K/40K source, exact inverse to
F18, unchanged barrier count and identical original empty writes. Exhaustively
check every length0..40960 and active1..32; monotonic start means testing the
first skipped split proves every higher split. Independently check policy
outputs for B4..16/negative target, every length and positive targets0..33 plus
INT_MAX (larger targets are bounded by the same min operations). Include
dummy effective-length0. All arithmetic within supported lengths stays INT32
safe except original wide destination addresses, which remain wide.

Root then compiles on its isolated SM80 environment, records source/runtime
identity and resource reports, and inspects both compiled entry control flows.
Only after the SASS gate use unchanged fixed_probe on B16/N2048/layer23, four
loops and both LOC widths, current/F18/F30/actual-original arms,30 paired graph
samples, exact all partial/LSE/output and materialized oracle. Preserve raw
results. A winner must also pass short/long/uneven/empty/dummy/HP/page/40K,
dynamic Graph, default memcheck and lifecycle/wide/service gates before any
promotion. Validation of this unchanged candidate does not create a new
optimization round. Root records the final decision and stops new changes
after F30 absent explicit new user authorization.

Ledger at authorization: F21/F23/F24/F25 rejected; F26 not promoted; F22 prelude
correctness/memcheck passed and service evaluation is separate; F27/F28/F29
measurement preparation is ongoing. Their results are not combined into F30.
No CUDA compilation, attention correctness or speed result is claimed here.

Local implementation checks passed: AST/bytecode/whitespace, exact inverse
source restoration at both contexts, unchanged barrier count and byte-identical
original empty writes. Exhaustive CPU proof covers1,310,752 length/active
geometries,532,493 negative-target B4..16 policy cases and1,433,635 positive
target cases. It checks the first skipped split and monotonic starts, active
range, effective length0 and supported-context per bounds. No attention or
GPU compilation result is implied.

Generated CUDA SHA256:32K
`5c70d05d7b6b46963c9d533216e61b7bdd8281a90a43c45d5cdf96181f60fb5f`;
40K `7b278fec78589432c73b83bba30756d2e6bf2d7213634e21cc92e6be1b48ad78`.
