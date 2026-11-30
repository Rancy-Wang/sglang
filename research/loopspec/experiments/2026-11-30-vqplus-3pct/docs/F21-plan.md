# F21: PV shared-scratch bank permutation

Status: root authorized implementation before editing. This is F21, the first
of the user's additional ten fixed-format rounds F21–F30. The new target is
1%; operator latency and full-service throughput remain separate measures.
Parent source is F18 `scale_source.source_for("vector")`, inspected at
`53ea03e7eedb4131b052f38c56b1986713bd90cb`. No GPU execution is authorized to
this subagent, and no performance result is claimed.

## 1. Purpose and evidence

Remove the bank conflicts implied by F18's scalar PV partial stores without
changing the cache format, reconstructed values, token ownership or addition
tree. F18 writes `values[logical_warp*128 + vgroup*16 + j]` from lanes0–7.
At fixed `j`, these eight distinct FP32 words address two shared-memory banks.

This is supported by read-only inspection of the existing corrected-link F18
object on A13, not only by the C++ source: both index-width instantiations use
16 scalar `STS` instructions for PV coordinates, with no `STS.64/128`. The
INT64 sequence appears at SASS offsets0x4c60..0x5280, and INT32 at
0x4c30..0x5250, with byte offsets0x1200..0x123c. The two `LDS.128` instructions
belong to query loads; query layout is deliberately outside this candidate.
The inspected object is:

```text
/homes/ruoxi07/experiments/loopvq/2026-11-30-vqplus-3pct/extensions-cuda13-corrected/vq3_f18_scale_t256_vector/vq3_f18_scale_t256_vector.so
```

Static addresses/instructions do not establish the fraction of latency lost
to conflicts. NCU counters remain unavailable. The32-bank/32-bit-word mapping
is documented in the [NVIDIA CUDA Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#shared-memory-and-memory-banks).

## 2. Concrete change

Within each logical warp's128-word scratch row, permute coordinates using
`s(c) = c ^ (c >> 5)`:

- PV stores use `logical_warp*128 + s(vgroup*16+j)`.
- Final output threads read `w*128 + s(tid)`, retaining the exact sequential
  `w=0..15` accumulation and the existing division by `stats[1]`.
- Keep the scratch allocation, logical-warp identity, per-lane token order,
  two shuffle additions, CTA barriers, softmax,32 split slots and merge
  unchanged. Only internal scratch addresses change.

For each fixed `j`, the eight stores now hit eight distinct banks. For each
32-thread final-reader warp, the permutation preserves32 distinct banks.
The128-word coordinate map is bijective, so every value is read from exactly
the location to which it was written. No shared-memory or payload bytes are
added. This is a layout change, not a reassociation or reduced-precision path.

## 3. Scope and API

Only add task-local `bank_source.py` and this plan. The new module derives
F18 vector source, adds a forced-inline coordinate helper and substitutes
the two scratch address sites. Use a distinct `vq3_f21_pv_bank_t256` extension
name, including the existing40K suffix behavior. Preserve the16-tensor ABI,
SM80 guard, `--fmad=false`,256 physical/512 logical threads, context-source
transformation, exhaustive packed-BF16 conversion checker and actual-capacity
diagnostic. Logical policy remains324. Root owns harness/hook integration.
Do not edit production readers, encoder, training, dispatch or the evaluator.

## 4. Expected outcome and stop rules

The hypothesis is lower PV scratch-store serialization; the gain is unknown.
Require bitwise equality of output, all32 partial slots and LSE against
unswizzled F18/current controls, plus the independent materialized oracle.
Reject on any mismatch, spill/resource regression that outweighs the gain,
or no repeatable paired latency improvement. Meeting1% against original VQ
requires the matched operator/service evaluations; static bank analysis alone
does not satisfy either target.

## 5. Risks and short-context boundary

The extra address operations could offset the reduced bank conflicts, change
register allocation or inhibit compiler scheduling. Confirm the generated
candidate's SASS rather than assuming it remains scalar or faster. Numerical
association must stay unchanged even when the compiler rearranges stores.
The map is valid for both32K and40K contexts and either LOC width, but all
old runtime bounds still apply.

This candidate does not fix F18's short-context dispatch regression. The
initial screen is the existing B16/N2048 regime. Test N1024 and uneven/padded
requests as regression evidence, retain the existing512-thread reader as
the short-context control, and do not promote a global B16 hook merely
because the primary screen wins. A graph-safe length-aware single-launch
fallback, if implemented, is a separately planned later round; F17's rejected
dual-launch gate is not silently reused.

## 6. Validation and first experiment

Before GPU: Python AST/compile; exhaustive128-coordinate bijection and
per-bank mapping checks; exact inverse source transformation back to F18;
32K/40K generation; peer read-only review. Root then compiles in the verified
SM80/CUDA13-link environment and compares unchanged current, unswizzled F18,
F21 and actual original-trained VQ on the same snapshot/book/GPU, all four
loops, B16/N2048, both LOC widths. Retain the existing30 paired graph samples
and all raw timings. Inspect registers, stack/local memory and PV store/load
instructions. No new profiler timing replaces the established evaluator.

If positive, include short/long/uneven/dummy boundary and Graph cases, the
existing materialized-oracle checks, default memcheck and full lifecycle/wide
greedy gates before matched service timing. Root records executable commands,
source identities, exit codes and results in the task record. No GPU pass or
speedup is implied by completing the local source checks.

Local checks completed before GPU: AST/bytecode compilation and whitespace
checks; removing the coordinate helper and reversing the two address edits
restores F18 source byte-for-byte; barrier count and final logical-warp loop
are unchanged;32K/40K source generation succeeds. Exhaustive coordinate tests
verify the128-word bijection, store/read identity for all16 logical rows,
eight distinct store banks and32 distinct final-reader banks. Generated
source SHA256:32K `cdffe92303d3af1aef2390abf9709f236ede14407bd69fb66853ba5bd61c5df3`;
40K `487cade70df6c88057f95059432c1817a8f2819875acc39cac74925e540bce42`.
