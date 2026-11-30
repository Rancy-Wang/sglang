# C09: exact compact tables and direct16-bit vector IDs

Status: **CPU census complete; root authorized the exact compact reader and
probe after reviewing C08**. No C09 GPU result exists. Initial source reviewed at
`f8bbc906d72886cc6ba6e604a1d233f8da585e36`; preserve concurrent task edits.

## 1. Purpose and fixed numerical contract

Remove C08's separate shared-parent and child loads/combination, and shrink
its padded precomposed tables without changing a single selected BF16 vector.
The new cache writes a direct uint16 centroid ID for each four-dimensional
group in each loop. It represents **4 total payload bits per element**, not
one residual bit and not a shared-parent-plus-child payload.

This is an exact reindexing of the completed C06/C08 codec. It does not fit
centroids, change child selection, restore current-INT4 fidelity, or convert
an A-only result into B. If the C08 output arithmetic remains unchanged and
selected table bits are identical, C09 can preserve that codec's outputs;
compiled output/partial/LSE equality must still be checked. Full-model quality
and service speed remain unverified.

## 2. Exact conversion and proposed reader steps

First verify the original C06 table artifact and quality JSON hashes, their
book/snapshot provenance and the C06 selector helper hash, exactly as C08 does.
The original table hash is
`94df6794bd791c6606b99540aada5fb55fe7677933eda1ccce6094880cb612df`.
The original census channel completed after connectivity returned; no duplicate
CPU job was launched. Its measured bitwise counts appear below. The source
artifact was read on CPU and was not modified.

For each `(kind, loop, head, group4)` independently:

1. View the4096 BF16x4 vectors as **four raw16-bit words**, or their exact8-byte
   record. Deduplicate records by bit identity, never floating equality or a
   distance tolerance. Preserve `+0` versus `-0`. Reject nonfinite source
   artifacts as C08 does. The C06 JSON's floating `==` duplicate statistic is
   useful context but is not a bit-exact unique-count measurement.
2. Produce an ordered compact vector table `Tg[Ug,4]` and a deterministic
   uint16 mapping `Mg[parent256,child16]`. Order canonical IDs by first source
   occurrence, record the algorithm/version, and retain every possible source
   vector, including unused and fallback vectors. Do not prune using held-out
   occupancy. Since `1 <= Ug <=4096`, every direct ID fits uint16 safely.
3. Independently assert, on raw16-bit words, that
   `Tg[Mg[p,c]] == old_table[g,p,c]` for **all4096 entries**, not only the
   selected fixture codes. Include synthetic signed-zero records in the
   converter checks. Never deduplicate across head/group boundaries in this
   round; that would require a different global-ID/address design.
4. Run the unchanged C06 parent/child encoder on the same sixteen real
   requests. First reproduce C06's eight held-out packed child hashes, then
   write `direct_id = Mg[parent,child]` per loop/group. Decode the actual
   uint16 payload independently and compare its BF16 bits with C08's packed
   parent/child result. The cache does not retain the parent or child buffers
   as part of the new format; they are temporary encoding inputs.
5. Store each D128 vector as32 uint16 IDs,64bytes, in the same page8/head-local
   row order. A Torch int16 backing tensor is acceptable because all IDs are
   nonnegative and below4096; its bytes must be interpreted as uint16 by the
   new reader. Document this backing choice explicitly. QK loads one aligned
   uint16 per low/high group. PV loads four IDs with one aligned8-byte `uint2`
   at byte offset `row*64 + group16*8`. No nibble extraction, parent load or
   parent/child combination remains. HP values and their addressing remain
   unchanged.
6. Preserve C08's FP32 RoPE, BF16 boundary, ordered QK/PV arithmetic,
   logical partitions and final reduction. Change only direct-ID/table
   addressing, not their arithmetic. Use a dedicated experimental entry
   signature with explicit direct-ID and table-metadata tensors/scalars;
   do not pass uint16 tensors through an unchanged uint8 typed accessor or
   mislabel them as production INT4 support.

## 3. Table layouts, address tradeoffs and scope

The CPU bit census must report `Ug` min/median/p90/p99/max for each of the
eight kind/loop tables, plus exact byte totals for both layouts below. No
layout is selected from average unique count alone.

| Layout | Decode-table storage per kind/loop | Address calculation and cost |
| --- | --- | --- |
| Variable group offsets | `8*sum_g Ug` bytes plus256 uint32 starts, optionally one final sentinel | Load group start, then `base + 4*(offset[g]+id)` in BF16 elements |
| Uniform pitch | `8*256*P` bytes, `P=max_g Ug` for that kind/loop | `base + 4*(global_group*P+id)`; no group-offset memory load |

Here `g` includes eight heads and32 groups/head. Different kind/loop tables
may have different `P`; do not impose the largest pitch across all eight
tables without reporting its additional padding. Every vector is8-byte
aligned even without power-of-two pitch. Padding to a32-byte group boundary
is optional and must be included in byte accounting. Power-of-two pitch is
not assumed beneficial, since group-base arithmetic can be moved outside the
token loop.

Prefer the uniform-pitch prototype when its measured padding is modest; it
removes the parent/child load dependency without introducing an offset load.
If the largest group makes padding expensive, a variable-offset prototype is
reasonable. Hoist the two QK and four PV group bases outside their token loops
where possible; this avoids repeated metadata loads but can increase register
lifetime. These are source expectations, not speed claims. Root should choose
one or predeclare both after the census and C08 result, before GPU timings.

Root authorized exactly two new task-local files:
`compact_conditional_source.py` and `compact_conditional_probe.py`, with a
distinct artifact format version. Conversion lives in the new probe. Select
the measured C08 `consume256` parent and uniform K544/V512 pitch for this round.
The new public entry takes12 tensors (Q, direct K/V IDs, compact K/V tables,
HP K/V, PTR, LOC, RoPE, partial, LSE), followed by offset/scale/target. Typed
int16 storage contains nonnegative uint16-equivalent IDs; unused legacy
parent/scale device parameters receive null pointers and are never read.
Reuse C06 selection, C08 provenance and C08's independent oracle/measurement
helpers read-only. The source changes affect C08 `pair8_dot`, `pv16`, K/V table
base selection, host tensor guards and the extension entry signature. Remove
the old fixed4096 head stride for compact tables; a variable layout's head
cannot silently retain `h*TABLE` from C08. No production source, model,
fallback dispatch or memory planner changes are part of this prototype.

## 4. Byte accounting and measurable success

The following is K+V for one coded token/head/loop at D128. Table/HP/metadata
costs are separate; read bytes are logical payload bytes, not measured traffic.

| Codec | Stored KV payload | Per-loop KV payload read | Total stored bits/value |
| --- | ---: | ---: | ---: |
| Original VQ shared parents | 16B | 64B | 0.5 |
| Current INT4 residual codec | 160B | 208B | 5 |
| C06/C08 parent+child | 48B | 96B | 1.5 |
| C09 direct uint16/group4 | 128B | 128B | 4 |

C09 reduces payload storage20% and payload reads38.46% relative to current
INT4. Relative to C08 it increases stored payload166.67% and reads33.33%.
Its hypothesis is that fewer dependent instructions and a smaller table can
outweigh those extra payload bytes. It is not automatically a memory win over
C08.

For the actual fixture, `16*(2048-72)=31616` coded tokens, eight local heads and
four loops mean the80-byte increase over C08 adds **77.1875MiB per core layer**.
C08's entire four-loop decode table is64MiB per core layer. Even an almost-zero
C09 table could not offset that increase: cache plus decode tables would be at
least13.1875MiB larger per core layer than C08 at this workload, excluding any
encoder mapping. The best possible break-even is below26214 total coded tokens
across the batch; exact break-even depends on the measured compact table size.
For smaller total contexts the compact table can offset more of the payload.

The encoder mapping also has a cost. A naive retained `Mg` array is
`256HG*256parents*16children*2B =2MiB` per kind/loop,16MiB for a full core layer,
and **768MiB/rank for48 layers**. It is not read by the attention reader and
can be freed after fixture preparation for the prototype. Full serving must
retain it, stream it, or implement an independently verified compressed map.
Do not omit it when claiming complete model resident memory. The frozen parent
assignment and parent/child selection are still encoding work; replacing their
stored result with direct IDs does not eliminate their computation.

Success requires all-entry bitwise remap proof, actual packed-ID roundtrip,
unchanged HP and C06 held-out byte reproduction, followed by bitwise
output/partial/LSE equality to the corresponding validated C08 reader. Also
retain the independent materialized oracle checks. A candidate must improve
paired reader time over C08 beyond noise; report its ratio to original VQ and
the <=3% target separately. C06/C08 quality A/B labels remain attached to the
same codec. An exact C09 reader cannot repair its failed B criterion.

## 5. Risks and stopping rules

- Deduplication size is measured only for the selected layer23 artifact.
  Do not extrapolate these pitches to unmeasured layers or other trained tables.
- Signed-zero merging or table casting would violate the exact contract.
  Retain raw BF16 vector bits; no normalization or re-quantization is allowed.
- Direct IDs have more payload bytes than C08. Table-size savings and simpler
  addressing may not outweigh that cost, especially when C08's observed hot
  entries already fit cache.
- Uniform pitch can waste most deduplication savings; variable offsets add
  metadata and register pressure. Count both table allocations and observed
  entry/sector address footprints without calling them cache-miss rates.
- No prototype-only dummy parent buffers may be counted as real production
  format savings. Report both the true format's bytes and fixture allocations.
- If C08 correctness is unresolved, resolve it before interpreting an exact
  speed comparison. If direct IDs are correct but slower, retain the failure
  and stop this addressing candidate. No new fit or relaxed B criterion is
  hidden inside this round.
- Task-only B16/N2048 results do not cover encoding cost, other batch/length
  dispatch, full-model table/mapping residency or autoregressive quality.

## 6. Validation and first execution step

The completed first step is a CPU bit census with an all-entry deterministic
remap proof, without GPU kernels. The new probe will emit source,
table and mapping hashes, per-group unique counts, both layout byte totals,
all-entry bitwise verification and the exact selected pitch/offset policy.
Keep original C06/C08 artifacts unchanged. CPU construction can process one
kind/loop at a time; its uncompressed table is only8MiB, and its full mapping
is2MiB. This is feasible within ordinary task memory without allocating a
full48-layer table or new training corpus.

Next perform local syntax, index/alignment/bounds and generated-source inverse
audits, followed by independent review. Root runs the task-only prototype on
the same A100 fixture, int64 locations, all four loops and unchanged logical
policy capacity324. Use30 paired rotating/reversed graph samples,32 launches
per graph, for single-slot replay and four-loop rotation. Compare original VQ,
current INT4/F12, the same-parent C08 control, and the predeclared C09 layout(s).
Retain actual capacities/resources, all raw timings, compact-table allocations,
payload sizes, observed address footprints and conversion/encoding/setup cost.

Use the same hashes/books/snapshot and held-out quality definition as C08.
The remap check must cover all source entries, not just hot fixture values.
When reporting whole-service memory, add the retained encoder-map strategy;
when reporting reader latency, state that offline conversion and encoding are
excluded. No kernel implementation starts until root decides from C08 and the
plan. Root has now authorized implementation of the two files above; no claim
of a faster or smaller complete deployment is made here.

### CPU census attempt and recovery

Root authorized the read-only CPU census using the recovered A10 master.
The local master check returned pid11711, but the census produced no first-
table progress or JSON, and a separate bounded `hostname` command on the same
master timed out after15s. Root confirmed the route failure and instructed this
agent to preserve the original channel without retrying until recovery.
`../evidence/c09-census-attempt-status.json` records the pending session and
the failed responsiveness check and its later resolution. When root restored
connectivity, the original session33275 returned the census and exited0; no
replacement census or new SSH master was launched. No GPU or remote file write
was requested.

### Measured CPU census and chosen layout

Evidence: `../evidence/c09-table-census.json` (40025bytes). A10 CPU run22.898s,
Torch2.14.1+cu130, NumPy2.3.5, CUDA_VISIBLE_DEVICES empty and
`cuda_initialized=false`. All8,388,608 source BF16x4 vectors reconstruct
bit-exact through first-occurrence canonical IDs. The artifact contains no
negative-zero words; the independent signed-zero probe still verifies their
distinction. Every unsupported parent has exactly one bitwise unique child
vector. The original artifact SHA256 matches the completed C06 result.

| Table | Total unique vectors | Min / median / max per group | Tight vector bytes | Uniform exact-max bytes | Chosen pitch / bytes |
| --- | ---: | --- | ---: | ---: | --- |
| K loop0 | 104210 | 286 /406 /541 | 833680 | 1107968 | 544 /1114112 |
| K loop1 | 104274 | 286 /406 /541 | 834192 | 1107968 | 544 /1114112 |
| K loop2 | 104292 | 286 /406 /541 | 834336 | 1107968 | 544 /1114112 |
| K loop3 | 104288 | 286 /406 /541 | 834304 | 1107968 | 544 /1114112 |
| V loop0 | 103642 | 316 /406 /511 | 829136 | 1046528 | 512 /1048576 |
| V loop1 | 103656 | 316 /406 /511 | 829248 | 1046528 | 512 /1048576 |
| V loop2 | 103667 | 316 /406 /511 | 829336 | 1046528 | 512 /1048576 |
| V loop3 | 103674 | 316 /406 /511 | 829392 | 1046528 | 512 /1048576 |

The eight tight tables total6,653,624bytes (6.345390MiB), plus8224bytes for
eight257-entry uint32 offset arrays. Uniform exact maxima use8.21875MiB.
Rounding group pitch to a multiple of four vectors gives **K544/V512**, totaling
8.25MiB over four loops or2.0625MiB per active K/V slot. This is30.02% above
tight vector storage, but avoids dependent group-offset loads. The32KiB extra
over exact-max pitch ensures32-byte group-base alignment. Speed remains
unmeasured.

Uniform512 everywhere would allocate8MiB but is invalid: seven K groups in
each loop need more than512 entries. Uniform1024 everywhere is safe but costs
16MiB. Power-of-two K1024 plus V512 costs12MiB; no timing evidence justifies
that padding over K544, since group bases can be computed outside token loops.
The selected pitches apply only to this artifact and must be checked at load.

At this fixture's31616 coded tokens, the chosen C09 table plus payload is
**21.4375MiB/core layer larger than C08**:77.1875MiB extra payload minus55.75MiB
saved tables. The naive encoder mapping remains an additional16MiB/core layer
if retained. This round tests speed from direct IDs and table locality, not
a claim of smaller total memory than C08.

### Implementation and pre-GPU verification

The two authorized files are implemented. Peer kernel review found no blocking
issue in head/group strides, raw-bit mapping, page2 ID decoding, HP branching,
the12-tensor ABI, or four-loop closure lifetime. Local Python AST compilation
passes. Generated CUDA reverses exactly to C08 consume256 after undoing only
the explicit address/ABI edits; this audits unchanged arithmetic. Both32K and
40K source-generation variants pass. Independent NumPy checks cover signed
zeros and random duplicate records, and32776 rows of QK uint16/PV uint2 ID
extraction and alignment. See `../evidence/c09-local-static.json`. No local
Torch/CUDA compiler is installed, so this is **not** GPU compilation or kernel
validation. Root owns commit, remote compilation, execution and monitoring.

Run after synchronizing the reviewed task files and verifying the free GPU:

```bash
python research/loopspec/experiments/2026-11-30-vqplus-3pct/compact_conditional_probe.py \
  --snapshot /homes/ruoxi07/experiments/loopvq/2026-11-26-vqpage/a12-inputs-2k \
  --book /homes/ruoxi07/experiments/loopvq/2026-11-26-residual/artifacts/residual-ft \
  --original-book /homes/ruoxi07/experiments/loopvq/2026-11-23-reproduction/artifacts/ouro_2p6b_think_loopvq8b_g16_lvgqe2e \
  --tables /homes/ruoxi07/experiments/loopvq/2026-11-30-vqplus-3pct/c06-conditional-layer23.tables.pt \
  --quality-json /homes/ruoxi07/experiments/loopvq/2026-11-30-vqplus-3pct/c06-conditional-layer23.json \
  --output /homes/ruoxi07/experiments/loopvq/2026-11-30-vqplus-3pct/c09-compact-kernel.json \
  --compact-artifact /homes/ruoxi07/experiments/loopvq/2026-11-30-vqplus-3pct/c09-compact-layer23.tables.pt \
  --layer 23 --loc-bits 64 --repeats 30 --wall-seconds 1800
```

The artifact flag is optional. All outputs must be new paths; original C06
files are hash-verified and read-only. The optional artifact contains the
compact BF16 tables and int16-backed encoder maps, format version and C06
provenance. Neither it nor source-address accounting is a serving integration.
