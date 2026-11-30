# F18/20: QK scale-load alternatives on F12 PV

## Source feasibility

`consume_source.py::pair8_dot` loads FP16 scales at `row*4+group/8` and
`row*4+group/8+2`, with group0..15. `loopvq_pool.py` allocates contiguous
FP16 tensors shaped `[layer, quant_slots, heads, 4]`; the page-head reader's
row formula only permutes those8-byte rows. A layer slice starts at an8-byte
multiple, and every row starts at `base+row*8` bytes. Under this existing
pool/layout contract, one `uint2` read at `scales+row*4` is aligned and stays
within the same four-scale row, including the final row. This is not a new
claim of support for arbitrary misaligned or strided scale views.

On SM80's little-endian words, `uint2.x` contains scale0/1 and `.y` contains
scale2/3. Shift `(group/8)*16`, extract the low16 bits from each word,
reinterpret with `__ushort_as_half`, then use the unchanged `__half2float`.
This preserves every source half bit and the later FP32 FMA. It replaces
two source-level scalar loads with one vector load plus bit selection; it
does **not** eliminate the two FP16-to-FP32 conversions. The source evidence
alone cannot establish a lower SASS instruction count or shorter latency.
No F12 SASS artifact is present in the local evidence directory, so existing
compiler merging is unverified and must be inspected on the actual build.

The QK loop assigns16 lanes to each token. Within each token, group0..7 and
group8..15 each share both selected scales. Thus lanes0/8/16/24 can load and
convert two scales and broadcast within their respective8-lane subgroups.
Use a subgroup membership mask `0xffu << (threadIdx.x & 24)` and
`__shfl_sync(mask, value, 0, 8)` after the leader-only loads. This avoids a
full-warp mask when the other token is HP or past the tail. Every participating
subgroup has all8 members active: token validity and compressed/HP choice
are constant across its16-token lanes. HP executes its original branch and
never loads scales or enters these shuffles. The existing paged reader's
cooperative scale code is a source precedent, but it is not performance
evidence for this QK-only F12 variant.

## Six-part pre-edit plan

1. **Purpose.** Measure whether QK scale load/conversion dependencies can be
   shortened without changing residual representation or reconstruction.
2. **Steps.** Add only `scale_source.py` with two predeclared variants on
   F12 PV: `vector` uses the aligned four-scale `uint2` read and exact half
   selection; `broadcast` uses two scalar loads/conversions per8-lane leader
   and two width8 broadcasts. Replace only the two scale declarations inside
   the compressed `pair8_dot` branch. Preserve HP, all later math, PV, LOC
   staging, topology, split policy and32K/40K transforms. No combined third
   variant or follow-on microcandidate is authorized here.
3. **Scope.** New task-local source module and this plan. Root owns
   fixed_probe/hook integration, Git synchronization and GPU runs. No
   production, encoder, precision or evaluator changes.
4. **Success.** Bitwise output/partial/LSE equality to frozen residual
   control, unchanged independent-oracle gates, and a reproducible paired
   improvement versus F12 PV including the same merge. Correctness is a
   prerequisite; rejected variants remain evidence rather than defaults.
5. **Risks.** Vector selection may add shifts/live registers without reducing
   actual load instructions. Loads already coalesce across lanes; broadcasting
   may add divergent predicates and two shuffle instructions without useful
   memory savings. The compiler may change occupancy or spill. Partial-token
   and mixed HP/compressed warp cases require explicit mask validation.
6. **Validation.** Local inverse-source, alignment/address, all65536 half-bit
   patterns and subgroup-participation checks; source macro preprocessing at
   both context capacities. Prepare retains F09's compiled rounding checker.
   Root compiles on SM80, compares actual resources/SASS before making load
   count claims, and runs paired B16/N2K four loops plus relevant F14/tail/HP/
   INT32/INT64/Graph cases for a promising result. Do not use profiler time as
   the performance result. This is the final newly proposed microcandidate
   class; failure does not authorize another local optimization round.

API: `source_for(variant)` and
`prepare(device, variant, max_context_len=32768) -> (extension, actual_capacity)`;
variants are exactly `vector` and `broadcast`, with independent extension
names/caches. Policy capacity remains324 in the caller.

Local validation passed: both variants at32K/40K invert exactly to F12 PV
after removing only the scale replacement and kernel rename. The remainder,
including HP/PV, barriers and partition policy, is unchanged. Clang
preprocessing with empty header stubs passed all4 sources; this is not CUDA
compilation. Exhaustive four-half patterns covered2,097,152 selected half
values; every selected16-bit pattern equals the original scalar load's bits.
Mixed compressed/HP/inactive token models checked768 lane masks, and all
QK loop counts0..1280 across8 physical warps checked1,640,960 tail subgroups:
each shuffle group is entirely active or entirely absent. Row/layer alignment
and final-row bounds were checked against the actual contiguous four-scale
layout. Python syntax and `git diff --check` passed. GPU compilation, actual
SASS/resource changes, numerical execution and speed remain unmeasured.

## Service integration follow-up (same F18 candidate, before edits)

1. Purpose: validate measured `vector` (112.21–112.28 us, four exact loops on
   A800) against the full-service current reference and original VQ baseline.
2. Steps: extend the existing opt-in B16 hook to `scale_vector_b16`, preserving
   original512 fallback and logical policy324; include scale_source in hashes.
3. Scope: task-local hook/service harness only. No default, codec or evaluator
   changes. The B16/N2048 qualification remains explicit; short-context
   performance is not certified by this integration.
4. Success: both TP receipts with matching source hashes, exact lifecycle/wide
   token IDs, three matched decode repetitions; report kernel and service gaps
   separately, and require all numerical/memory gates before promotion.
5. Risks: candidate occupancy may differ from F12 (record the queried value,
   do not hardcode648 for F18); capture-static B16 includes padded requests.
6. Validation: local syntax/deferred import/branch review, frozen Git source on
   BUS2, current reference from the same model/book/GPU pair. Full original VQ
   book hashes must match before the original arm can be run.
