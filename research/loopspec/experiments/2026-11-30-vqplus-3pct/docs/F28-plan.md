# F28: explicit common base for PV bank addresses

Status: parent reviewed the six-part plan and authorized implementation before
editing. This is F28 within F21–F30. F29/F30 remain for integration/verification
or repairs. Keep the rejected F21 result intact. Parent source is F18 vector,
independently of F23/F24/F25/F26/F27. This subagent owns only the new
`bank_base_source.py` and this plan; no CUDA compilation/GPU run or commit is
authorized to it. Root owns the mandatory SASS gate and subsequent measurements.
Final gate: **FAIL**, rejected before attention execution. Actual32K/40K,
INT32/INT64 SASS still uses92 PV address-preparation instructions, equal to
F21; see [the compiled gate report](F28-sass-gate.md). No attention latency or
output test was run for F28 after this rejection.

## 1. Purpose and observed evidence

F21's mathematically valid PV bank permutation regressed on A12:119.470–119.635
us versus F18 111.459–112.005 us, with all eight exact/oracle cases passing.
Both had40 registers and capacity648. The [SASS audit](F21-sass-audit.md)
identifies repeated address work before scalar PV stores: a representative
coordinate expands into six predicated SHL/LOP/SHF/XOR/IMAD instructions,
followed by STS. F18 instead uses a common base with immediate offsets.
F21 also moved later PV center-load issue points behind earlier-group math.

The proposal tests whether writing the common coordinate base explicitly
produces fewer actual address instructions. This is new evidence for a bounded
retry of the same scratch mapping, not a claim that F21's regression is fully
explained or that eliminating those instructions guarantees a win. NCU bank
or stall counters are unavailable.

## 2. Concrete source changes and exact identity

In F18's PV section, after `const int vgroup = lane & 7`, propose:

```cpp
const int bank_base = (vgroup << 4) ^ (vgroup >> 1);
```

Keep both logical warp iterations and their existing accumulation/shuffle
order. Only the final store address becomes:

```cpp
values[logical_warp * 128 + (bank_base ^ j)] = acc[j];
```

Inside the final `tid < 128` reader, compute the coordinate once:

```cpp
const int bank_read = tid ^ (tid >> 5);
// Existing w=0..15 loop, in exactly the existing order:
total += values[w * 128 + bank_read];
```

For g0..7 and j0..15, `(g << 4) + j` equals `(g << 4) | j`, and its shift by5
equals `g >> 1`. Therefore
`((g << 4) + j) ^ (((g << 4) + j) >> 5)` is exactly
`((g << 4) ^ (g >> 1)) ^ j`. The candidate's entire address map is identical
to F21, while its source expression exposes the common part before the loop.
The128-coordinate map remains a bijection, stays within each128-word row,
and retains eight writer banks and32 reader banks. No FP expression changes.

Do not add volatile values, inline assembly, new padding, a different swizzle,
register limits, unroll changes or another optimization if the compiler still
rematerializes the base. Such changes are outside this candidate plan.

## 3. Scope and integration boundary

Add task-local `bank_base_source.py` and its
`prepare(device, max_context_len=32768)` API from
`scale_source.source_for("vector")`, with distinct extension
names and the existing32K/40K context behavior. Preserve the16-tensor ABI,
SM80 flags, BF16 checker, GLOBAL=1/ASYNC=0,256 physical/512 logical threads,
policy324, all32 split slots, dynamic shared bytes and every barrier.
Root owns the fixed_probe selector, commit/sync and hardware execution.

Do not replace `bank_source.py` or its recorded F21 evidence. Keep F18 as the
current control and F21 as the rejected compiled-code counterexample. Query
storage remains unchanged because it currently benefits from LDS128. No
production dispatch or automatic B16 promotion is included.

## 4. Success criteria and expected mechanism

First, the generated SASS must actually reduce PV store-address work relative
to F21. Source-level common-subexpression placement is insufficient. Only
after this code-generation gate may root start correctness/performance GPU
experiments. Preserve16 scalar PV partial stores and the final16-row sum;
verify that a changed store count is explained rather than silently credited.

The hypothesis is lower address-issue overhead while retaining the bank map.
It is not a numerical latency prediction. Require exact partial/LSE/output
and independent oracle, then repeatable paired improvement over F18. Meeting
the task still requires operator <=1.01 times actual original VQ and service
>=0.99 times its throughput, measured separately. Improving F21 alone is not
acceptance because F21 is already slower than F18.

## 5. Risks and rejection rules

The compiler may rematerialize the common base to avoid keeping another
register live through PV's16 accumulators. Conversely, retaining it may reduce
register availability, spill or alter center-load overlap. F21's equal final
register count did not prevent a substantial scheduling change. Examine
emitted register/stack/spill/occupancy data and actual center-load issue points,
not just one scalar resource count.

Reject before GPU timing if store-address work is not reduced, if inverse
source/address proof fails, or if an unexplained spill/resource regression
appears. Do not force a desired outcome by changing launch bounds or the
register budget. After the code-generation gate, reject any numerical mismatch
or a nonrepeatable/regressive comparison with F18. Short-context dispatch risk
remains unchanged; this proposal does not justify a universal B16 reader.

## 6. Validation sequence

Before compilation, enumerate all8x16 writer coordinates and all128 reader
coordinates; prove exact equality to F21 and row bounds/bank properties.
Generate both context sizes and inverse-transform the explicitly allowed
address edits back to F18 byte-for-byte. Check barriers, sum/PV expression
order, ABI and original split policy. Obtain independent peer review.

Root may then compile under the verified SM80/CUDA13 environment, without an
attention workload launch, and inspect both LOC instantiations using the
existing cuobjdump workflow. Compare against frozen F18/F21: all coordinate
store-address instructions, actual load order, registers, stack/spills and
shared byte requests. Do not infer dynamic cycles from static counts.
If the mandatory code-generation reduction fails, stop this candidate and
record the failed mechanism without running its latency benchmark.

If it passes, root runs the unchanged paired graph screen: B16/N2048,
layer23/four loops, both LOC widths, trained snapshot/books, original/current/
F18 controls and30 paired samples. Positive results require N1024/4096/8192,
uneven/HP/tail/dummy/Graph/40K materialized oracle, default memcheck, lifecycle/
wide greedy and matched service validation before any integration decision.
Preserve the original raw F21 rejection alongside the new result.

Local implementation checks completed before compilation: Python AST/bytecode
and whitespace; source inverse equality to F18 at32K/40K; barrier counts;
all128 writer/reader coordinates exactly equal F21; all16 scratch-row bounds;
eight distinct writer banks and32 distinct reader banks. Generated source
SHA256:32K `b966b6ed89113f09d659af859357462da42d0ab0a433ea91ff83380f30caa7fd`;
40K `40966e790e9c800dafe5437efa4241044402f0f2d7a86b1b15910aee29d34e4a`.
The parent completed compilation and the inherited BF16 checker. The mandatory
actual-SASS reduction gate then failed; attention execution remains unrun.
