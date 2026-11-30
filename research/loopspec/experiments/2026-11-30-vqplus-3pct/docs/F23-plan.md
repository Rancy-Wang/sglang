# F23 — Produce the softmax maximum during QK

Status: implementation authorized; GPU execution belongs to the parent agent.
F23 is the third candidate in the user's additional F21–F30 allowance of ten
fixed-format rounds. It derives independently from F18 `scale_source.vector`,
not from the unmeasured F21 scratch permutation. Relevant source is frozen at
`13e6530b4`; the F18 source itself is unchanged by that commit. The concurrent
F22 prelude files and all other agents' files are outside this edit scope.

## 1. Purpose and frozen contract

Remove the shared-memory scan used only to compute the softmax maximum and
one CTA barrier. QK already computes every logit exactly once. Accumulating a
maximum at its producer may save a scan, but adds a live register throughout
QK. This is an unmeasured mechanism, not a claim that the scan is a measured
bottleneck. NCU hardware counters remain unavailable.

The actual original-trained VQ reader remains the comparator. Principal
attention latency must be at most `1.01 * original_VQ`; separately, complete
service throughput must reach `0.99 * original_VQ`. Prelude savings cannot
be counted as core attention savings. Preserve shared parent UINT8 indices,
BF16 centers, signed INT4 residuals, FP16 group-32 scales, FP32 reconstruction,
FP32 RoPE and the existing BF16 boundaries. API, partition policy324, 32 split
slots, all summation trees and cache lifetimes remain unchanged. Target SM80,
B16/N2048, H8/D128, page8, four loops, both LOC widths, then established edge
and service gates. F18's short-context dispatch limitation remains explicit.

## 2. Concrete change

Inside the existing 256-thread stage1, initialize `qk_mx = -INFINITY` before
the unchanged QK loop. Only the two token leaders (`g == 0`) with `n < count`
compute the existing `dot * scale` expression once, write that same FP32 logit
to `prob[n]`, and update `qk_mx = fmaxf(qk_mx, logit)`.

After QK, all 32 lanes of each physical warp participate in the existing
`warp_max`. Lane0 writes its maximum to `reduce[warp]` and `-INFINITY` to
`reduce[warp + 8]`. The remaining first CTA barrier publishes both `prob` and
all 16 reduction slots; the original warp0 maximum and its following barrier
remain. Remove the earlier post-QK barrier and old 512-logical-thread scan.
The build is explicitly restricted to GLOBAL=1, ASYNC=0, THREADS=256. No K/V
table-copy overlap is supported by this candidate.

Softmax exponentiation, 512-logical-thread sum, PV, final 16-row sum and merge
are byte-for-byte preserved. QK dot arithmetic and its width16 shuffle tree
are unchanged. Empty splits retain the early return before any maximum work.

## 3. File and API scope

New task-local files only:

- `max_source.py`: strict source transformations from F18, independent module
  names for 32K/40K, unchanged 16-tensor attention ABI, existing BF16 conversion
  checker and a separate CUDA max-semantic checker entry point. `prepare`
  returns the extension and actual capacity; policy324 remains the caller's.
- `max_semantics_probe.py`: deterministic CPU raw-bit corpus, integer max
  oracle, direct old/new CUDA reduction comparison, per-context JSON receipts
  and source/environment hashes. No snapshot, trained book or GPU model is
  required for this isolated gate.
- This plan. Root owns fixed_probe selectors, hooks, records and commits.

The checker accepts INT32 raw bits and count vectors, never host-converted
NaN floats. It runs distinct old and new CUDA kernels compiled in the same
extension with the actual `warp_max` helper and candidate flags. Old uses
the literal 512-logical scan; new uses the exact producer leader ownership
`warp*2 + lane/16`, stride16. Both return UINT32 bit patterns via INT32 tensors.
These logits are already computed; the check does not replace the full reader
exactness/oracle gates.

## 4. Expected effect and success criteria

The hypothesis is fewer shared loads and one fewer barrier, traded against
additional QK live state and max instructions. Inspect actual SASS/PTX and
resource reports: require matching `max` NaN/FTZ semantics, no unexplained
register/spill regression, and unchanged dot/softmax/PV arithmetic. Static
reasoning cannot estimate the resulting latency reliably.

Any old/new max bit mismatch or mismatch against the independent integer
oracle rejects the candidate. This includes signed-zero differences, NaN
handling and subnormal flushing. Full reader partial/LSE/output must remain
exact. Timing only follows semantic correctness. Retain only a reproducible
paired improvement over F18; final success still requires the separately
measured original-VQ 1% operator and service gates.

## 5. Risks and boundaries

`max` can be reordered only under the compiled operation's precise behavior.
NVIDIA PTX specifies +0 above -0, a numeric operand above a single NaN for
ordinary max, and no default FP32 subnormal flushing. An all-NaN input to
these initialized reductions should leave -Inf. This expectation must be
checked on the installed compiler and actual instructions, not assumed from
finite model snapshots. Primary reference:
https://docs.nvidia.com/cuda/parallel-thread-execution/#floating-point-instructions-max

The leader predicate must guard only its load/store/update, not the final
full-warp shuffle. Odd counts must not read the second token. Initial -Inf
values cover warps without tokens. The first remaining barrier must precede
any read of `prob` or `reduce`. A longer register lifetime may reduce occupancy
or spill even though shared-memory use is unchanged. GLOBAL/ASYNC guards are
mandatory because the removed barrier also protected historical table-copy
paths. This change does not repair short-context or graph-padding dispatch;
do not promote a general B16 hook based only on the primary workload.

## 6. Validation and first experiment

Local: Python compile/AST, generated 32K/40K source, exact inverse transform
back to F18, one fewer stage1 barrier, unchanged sum/PV tail, exhaustive token
ownership/count coverage, independent read-only review by fixed_audit.

Parent first runs, from this task directory under the verified SM80 environment:

```bash
python max_semantics_probe.py --device cuda:0 --output /absolute/task/evidence/f23-max-semantics.json
```

Both contexts are mandatory by default: CAP1024 and CAP1280. For every count
1..CAP (plus empty diagnostic), cover signed zeros, both signs of subnormal
boundaries and normal boundaries, infinities, positive/negative quiet and
signaling NaNs with payloads, NaN/finite mixtures and seeded random raw bits.
At full CAP, move a single +0, finite or subnormal value across every token
offset to exercise both leaders and every scan position. Masked tails contain
arbitrary poison bits. Compare bit patterns against both CUDA reductions and
an integer-order oracle, including all -0, mixed zeros and all-NaN expectations.
The normal attention `prepare` path also runs this gate once per context/device
before returning, outside graph capture. Preserve raw counts/failures in JSON;
never silence NaN cases or reinterpret numerical equality as bit equality.

Then root runs unchanged paired fixed_probe controls, F18, F23 and actual VQ,
four loops, B16/N2048 and both LOC widths with 30 paired graph samples. Record
compiler/source identities, registers/spills, SASS maximum modifiers, and all
raw timings. Positive results require short/long/uneven/dummy/Graph boundaries,
materialized oracle, default memcheck, complete lifecycle/wide greedy checks
and matched three-arm service timing. No GPU run is claimed by this plan.

Local implementation checks: Python bytecode/AST and whitespace checks pass;
reversing the three core substitutions, guard and name restores F18 source
byte-for-byte. Stage1 has exactly one fewer barrier; its sum/PV/host tail is
unchanged. Exhaustive counts0..1024/1280 cover every token exactly once through
the producer leaders. The integer-order oracle model matches an independent
numeric/sign-zero comparison on100,000 random/boundary sets. This model check
does not execute the PyTorch corpus or CUDA checker on this local host.
The planned complete corpora have37,917/47,389 cases and38,827,008/60,657,920
input values respectively, streamed in bounded256-row chunks. Independent
review is recorded in `F23-review.md`.

Generated CUDA source SHA256:32K
`3beaee0de1ff60884625cf8fe57ff22d8b43429d0db8c30d058f95dc99205f4a`;
40K `137d0f6f9071b09e720b82656525e1dbf444a31ef816378dc25871574b2f8dbb`.
