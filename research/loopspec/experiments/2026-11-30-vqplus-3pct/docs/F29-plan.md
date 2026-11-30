# F29 — Reorder CTA grid axes on the unchanged F18 reader

This is F29, candidate 9 of the explicitly authorized F21–F30 allowance.
F30 remains reserved for final integration/verification. The parent approved
these two variants before implementation. This agent owns this plan and the
new task-local `grid_order_source.py`; root owns fixed_probe integration,
commits, GPU execution and final selection. Inspected local HEAD was
`9d2ac32b4d4927138aaa653e0dac7008913dd8fa`.

## 1. Purpose and evidence

Test whether a different CTA coordinate order improves measured attention
latency without changing residual storage, recovery or arithmetic. The F18
vector reader launches `grid(B,H,32)` with `(b,h,split)=(x,y,z)`. Its global
codebook base is `KC/VC + h * TABLE`: requests at the same head use the same
static tables. Reordering the same logical work may alter cache reuse or
concurrent work distribution. This is a hypothesis, not a measured cache
bottleneck. CUDA does not guarantee a mapping from linear block index to SM;
do not model actual scheduling as `linear_id % 108` or promise a hit-rate gain.

This differs from F08's compact split-axis launch and F16's multiple requests
per CTA. F29 launches exactly the existing B×H×32 logical CTAs, one request,
one head and one split per CTA, including every empty-split write.

## 2. Concrete edits

Derive each variant independently from `scale_source.source_for("vector")`.
The predeclared variants are exactly:

| Variant | Grid dimensions `(x,y,z)` | Logical `(b,h,split)` |
| --- | --- | --- |
| F18 reference | `(B,H,SPLITS)` | `(x,y,z)` |
| `head_fast` | `(H,B,SPLITS)` | `(y,x,z)` |
| `head_outer` | `(SPLITS,B,H)` | `(y,z,x)` |

Replace the single stage1 coordinate declaration and the host launch grid.
Both new variants have batch in `gridDim.y`; replace the R13 policy lookup
`PAYLOAD_SPLITS[gridDim.x - 4]` and the negative-target B4..16 assertion with
the corresponding `gridDim.y` expressions. Use exact single-occurrence
anchors and a unique stage1 name. Do not globally rewrite `blockIdx.x`:
F18 also contains the independent BF16 rounding-check kernel.

Preserve the R13 policy table, negative/positive target interpretation,
`active`, `per`, `start`, `count`, destination `((b*H+h)*32+split)`, graph-dummy
handling, zero/−infinity empty writes, all 32 partial slots, and the unchanged
final merge. No payload/scale/HP/LOC/RoPE layout or token arithmetic changes.
The existing 32K/40K context transform remains unmodified.

## 3. Scope and interface

Create only `grid_order_source.py` and this plan. The source module exposes
`VARIANTS`, `edits(variant)`, `source_for(variant)`, and
`prepare(device, variant, max_context_len=32768) -> (extension, actual_capacity)`.
Reuse F18's SM80 compiler flags, 256 physical/512 logical threads, rounding
checker, extension initialization and per-device capacity query. Return the
actual capacity for diagnostics; the caller retains logical R13 policy 324.
No service hook, production source, encoder or evaluator change is included.

## 4. Success and rejection

All output, partial and LSE bits must match the frozen INT4 reference, with the
same independent-oracle checks. A candidate may be considered only after these
and its compiled BF16 rounding check pass. Measure paired full attention plus
the same final merge against F18 vector and actual original VQ. Principal
kernel acceptance remains latency ≤1.01× original VQ; service acceptance
remains throughput ≥0.99× original VQ under the unchanged service protocol.
Neither source order nor a prelude improvement proves either threshold.

Reject changed partitions, lost empty-slot writes, invalid Graph/padding
behavior, numerical differences or a repeatable latency regression. Record
unmeasured variants as unmeasured. Do not add another axis permutation, grid
compaction or combined optimization after observing results.

## 5. Risks

The most serious correctness risk is accidentally indexing the policy table
with heads or splits rather than batch. All `gridDim` uses in stage1 must be
audited. Output slots are identified by logical `(b,h,split)`, so changing only
the launch dimensions without changing the kernel mapping corrupts results.
Changing global text could also alter the rounding checker. Reordering may
reduce useful reuse, expose scheduling tails, or have no effect; theoretical
linear enumeration is a coverage proof, not a device schedule prediction.

## 6. Validation plan

Before any GPU run, enumerate every physical CTA for B4..16/H8/S32 in both
variants. Require a bijection onto the exact F18 `(b,h,split)` set, no duplicate
destination, and identical per-request partitions and empty slots. Exercise
negative policy targets and explicit positive/zero targets with zero/dummy,
HP-only, mixed and boundary lengths through 32768/40960. Use the unchanged
policy formula/table; the 40K transform still indexes chunks in units of1024
and only enlarges scratch CAP to1280.

Generate both contexts for both variants, reverse only the declared edits and
kernel rename, and require byte-for-byte identity with the matching generated
F18 source. Verify the BF16 checker text is unchanged, all stage1 batch-axis
uses are `gridDim.y`, and Python AST/source compilation passes without GPU
imports. Obtain a peer review before handing off.

Root then compiles on the selected isolated SM80 GPU, records occupancy and
resources, and runs the unchanged paired probe and bitwise/oracle gates. Cover
INT32/INT64 locations, empty/padded requests, uneven lengths, 2K four-loop
attention and relevant boundary/Graph tests for any promising variant. Keep
both variants and F18 on the same card, source and timing scope. No GPU run is
performed by this agent, and no performance result is assumed in this plan.

### Local implementation checkpoint

The two variants are implemented. CPU-only source generation, with imports
stubbed and no torch/CUDA execution, passed all four variant/context pairs.
Reversing the four declared edits and kernel rename restored the matching
32K/40K F18 source byte-for-byte. The entire independent BF16 checker suffix
was unchanged; the three stage1 batch-dimension references all became y.

Enumeration decoded the coordinate mapping and grid dimensions from each
generated source, then checked 66,560 physical CTA coordinates across both
variants and every B4..16/H8/S32 case. Logical triples and destination slots
were exact bijections. There were 41,932,800 partition comparisons with
request-dependent boundary lengths, graph-dummy conversion, both context
capacities and targets `-324,0,1,5,16,32,324`; all matched the unchanged policy
formula, including empty slots. This verifies coordinate/partition identity,
not actual CUDA scheduling or compiled numerical execution.

Generated source SHA-256 values:

| Variant | Max context | SHA-256 |
| --- | ---: | --- |
| head_fast | 32768 | `c7a3d78372451cd32b9f28cee42479d1be686046453477b13c5bb418bf9e3296` |
| head_fast | 40960 | `a813fa73b130a0c660753c4c4e184506d01efa64d12c8a80d4ff97dc65b9bd56` |
| head_outer | 32768 | `7777b3741a90abb9680fd78b5e94145ac7810b5e6d501eda674dee7fc7195702` |
| head_outer | 40960 | `a548386988c6a940803927ebcbdf9c7d243a14e013645bfcb7b1ab525bc4d6af` |

Peer read-only review found no blocking issue and independently enumerated
both coordinate maps. In particular, `head_outer` retains the empty-split CTAs;
it does not compact active work and may worsen ordering. No GPU compilation,
numeric result, timing result or service activation is claimed by these local
checks. The two files are ready for root-owned integration and execution.
