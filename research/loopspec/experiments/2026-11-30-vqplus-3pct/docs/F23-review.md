# F23 independent source and semantic-gate review

Verdict: **CLEAR for compilation and the planned GPU gates**. No blocking
source defect was found. This is a read-only review of the candidate files;
CUDA compilation, the actual IEEE corpus, SASS/FTZ inspection and attention
correctness/performance have not been run by this reviewer. It is not a
promotion or a statement that the 1% objective is met.

Reviewed `max_source.py`, `max_semantics_probe.py`, `F23-plan.md` and their
complete F18 generation chain. The independent local AST evaluator produced:

| Context | Generated source SHA256 |
| --- | --- |
| 32K | `3beaee0de1ff60884625cf8fe57ff22d8b43429d0db8c30d058f95dc99205f4a` |
| 40K | `137d0f6f9071b09e720b82656525e1dbf444a31ef816378dc25871574b2f8dbb` |

Removing the appended checker/guard and reversing the declared QK/max edits
and kernel rename restores F18 vector source byte-for-byte. The generated
attention core has exactly one fewer `__syncthreads()`. Its complete tail
starting at `float sum = 0` is unchanged after the kernel rename, including
the logical512 softmax sum, sixteen PV partial rows, output writes and host
launch path. Python AST/bytecode and whitespace checks passed.

## Ownership, masks and publication

For every count from0 through1280, an independent CPU enumeration confirms
both schedules own every live token exactly once. The old scan uses logical
warps0–15 and stride512; the new QK uses physical warps0–7, two leaders per
warp and token stride16. An odd final token does not cause a second-half
read or update. Nonleaders and warps with no tokens retain -Inf.

All32 lanes execute the new `warp_max` after the QK loop. Lane0 writes one
physical maximum and one -Inf slot, covering all16 slots without overlap.
The first remaining CTA barrier publishes both `prob` and those slots before
warp0 reads them. The existing second barrier publishes `stats[0]` before
softmax. Empty splits retain their original uniform early return. The source
guard correctly rejects ASYNC!=0, GLOBAL!=1 or THREADS!=256; the removed
historical asynchronous table-copy block is therefore unreachable by design.

## IEEE behavior and the checker

The checker is appropriately independent of attention logits: raw INT32 input
preserves signaling-NaN encodings and signed zero before device interpretation.
Two separate CUDA kernels reuse the actual `warp_max` helper and the literal
old/new schedules under the same compiler flags. The old kernel publishes
shared logits before scanning; the new one consumes the identical input bits
at the two producer leaders. The original QK expression and the use of the
same `dot * scale` value for shared storage and max are separately covered by
the full-reader exact gate, not by this isolated test.

The integer oracle orders negative numeric values using complemented bits
and positive numeric values using the sign-bit flip. It masks NaNs and
inactive positions to the -Inf key. This correctly places +0 above -0 and
retains all-negative-zero results as -0. No CPU floating-point NaN handling
or FTZ mode enters the expected result. An independent scalar integer model
checked both reduction schedules at critical boundaries through1280 and the
NaN/zero/subnormal/Inf/finite ordering rules; this is not a CUDA execution.

The corpus declares16 constant, nine mixed and four random families for every
count0..CAP, plus eight full-CAP position sweeps:37917 cases for CAP1024 and
47389 for CAP1280. It covers both signs of zero, subnormal/normal boundaries,
infinities, quiet/signaling NaNs with payloads, finite/NaN mixtures, random raw
bits and poisoned inactive tails. Diagnostic count0 is explicitly outside
the attention core's nonempty max path. Results are compared as INT32 bits
against both the old kernel and the independent oracle; mismatches stop
`prepare` before it returns a usable extension. The failure receipt retains
counts and representative bit patterns.

PTX documents the numeric-max treatment of a single NaN, +0 above -0, and
default preservation of FP32 subnormals. This does **not** establish the
installed compiler's emitted instruction semantics. Root must inspect the
actual attention and checker MAX/FTZ instructions, then run the corpus on
both context variants. If the baseline itself differs from the oracle, the
current gate rejects and records it; it must not be relaxed silently.
Reference: [NVIDIA PTX max instruction](https://docs.nvidia.com/cuda/parallel-thread-execution/#floating-point-instructions-max).

## Remaining acceptance work

Run the mandatory prepare-time corpus and BF16 conversion checker, inspect
registers/spills and occupancy, then run all partial/LSE/output exact gates
and the materialized oracle before paired timing. The added live QK maximum
can change resources even though shared-memory size is unchanged. Full
40K/short/tail/dummy/Graph/lifecycle and service checks remain as planned.
No GPU launch, production edit or commit was performed during this review.
