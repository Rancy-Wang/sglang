# F24: precompute shared 64-bit payload rows

Status: parent authorized this candidate and implementation before editing.
This is F24, candidate four in the additional F21–F30 allowance. The independent
parent is F18 `scale_source.source_for("vector")`; F21/F23 are not composed.
Inspected checkout: `loopspec-test`, `13e6530b455e8dcccbf56aa7e1d6c287ba3fade7`.
The parent owns GPU execution, harness integration and commits.

## 1. Purpose and evidence

F05 caches each original location as an INT32 shared word. F18 still recomputes
the same page/head row in `pair8_dot` and `pv16`: respectively sixteen QK lanes
and eight PV lanes use a token's row. These are lane-expression counts, not
twenty-four independent warp instructions. Precompute one signed 64-bit row
per token in the existing metadata prepass and reuse it in both helpers.

This is distinct from rejected F10. F10 retained the two helper computations
and narrowed their intermediates to INT32; its row-only candidate measured
124.53–124.61 us against approximately 117.8 us F02. F24 retains 64-bit address
range and removes duplicate computation by increasing shared metadata width.
Source repetition supports the hypothesis; no profiler has established its
latency contribution, and no F24 speedup is claimed.

## 2. Concrete steps and address proof

Replace the F05 `int loc_s[CAP]` scratch with `long row_s[CAP]`. Preserve the
original first cast `int loc = (int)LOC[begin + start + n]`. For compressed
locations store `((long)(loc >> 3) * H + h) * 8 + (loc & 7)`. For HP locations
compute the original `long row = (long)(loc - offset) * H + h` and store
`-row - 1`. Compressed rows are nonnegative; HP tags are strictly negative,
including HP row zero, whose tag is -1. Helpers branch on the tag, use the
nonnegative value directly or decode `-tag - 1`, and keep every subsequent
address and floating-point expression unchanged.

Under the existing valid-location contract, `loc >= 0`, `0 <= h < H`, and an
HP location satisfies `loc >= offset >= 0`. For H8 and INT32 location maximum,
either row is at most `8 * (INT_MAX + 1) - 1 = 2^34 - 1`; the most negative tag
is `-2^34`, far above LONG_MIN. More generally positive signed-INT32 H and a
valid head keep either row below `2^31 * H <= 2^62 - 2^31`, within signed INT64.
The HP subtraction remains the original INT32 subtraction before widening;
its nonnegative difference is bounded by INT_MAX. No narrowing of pointer or
row arithmetic is introduced. Malformed negative locations are outside the
existing contract and must not be presented as a newly supported input.

The prepass uses the existing pre-QK `wait_table()` barrier. Its original
valid-token bounds, empty-CTA early return and graph-dummy handling remain.
No new barrier, launch, allocation or CPU length read is added.

## 3. Scope and interfaces

Add only task-local `row64_source.py` and this plan. Preserve the 16-tensor
extension ABI, `prepare(device, max_context_len=32768) -> (extension, capacity)`,
SM80 guard, F18 BF16 rounding checker, compiler flags, unique extension cache,
32K/40K source transformation and all original split choices. Capacity is an
actual occupancy diagnostic; it must not replace policy324.

Source substitutions are limited to the two active helpers and call sites,
the metadata prepass/pointer, scratch byte count and distinct kernel name.
Unused original `row4`, query, residual storage, recovery math, RoPE, QK dot,
softmax, logical512 sum tree, all sixteen PV rows and split merge remain.

## 4. Expected result and acceptance

The hypothesis is less dependent integer address work before payload loads.
The trade is LDS64 instead of LDS32 and four extra shared bytes per CAP slot.
Require bitwise equality of all partial slots, LSE and output against F18 and
current controls, plus the existing independent materialized oracle. Reject
any mismatch or nonrepeatable/regressive latency. The separate operator and
service objectives remain within 1% of actual original VQ; a local improvement
over F18 alone does not satisfy that target.

## 5. Resources and risks

With the retained global codebook mode, dynamic shared bytes increase from
16968 to 21064 for CAP1024 and from 19016 to 24136 for CAP1280. The start at
`stats + 2` is respectively byte12872/13896, both divisible by eight. The
tagged rows stay inside the enlarged allocation for both contexts. Nominal
six-CTA storage fits A100 shared capacity, but actual occupancy, register
allocation/granularity and local spills must be measured rather than inferred
from this byte sum. The 64-bit value can add a register versus INT32 LOC, while
removing address intermediates may shorten others; the net effect is unknown.
LDS64 transactions or HP tag decoding may offset the eliminated arithmetic.

This experiment does not fix F18's short-context performance regression or
justify a universal B16 dispatch. Do not combine an independent candidate's
best timing or prelude savings with its result.

## 6. Validation and measurement

Before GPU, AST/compile the Python source, generate both context variants,
reverse every permitted edit to recover F18 byte-for-byte, and compare barrier
counts. Use a seeded CPU integer proof covering page boundaries, offset
boundaries, HP row zero, INT32 maximum, all H8 heads and representative larger
head counts. Verify original and tagged/decoded rows and every helper address;
include high-bit INT64 LOC patterns that narrow to valid original INT32 values.
Check scratch alignment, maximum row/tag bounds and source identities.

Root then uses the existing isolated SM80 corrected-CUDA13 environment and
unchanged paired graph benchmark: F18, F24, current and actual original VQ on
the same snapshot/device, B16/N2048, all four loops and both LOC widths. Keep
30 raw paired samples, original split policy and all output/partial/LSE exact
checks. Capture ptxas registers/stack/spills, emitted shared loads, dynamic
shared bytes and occupancy-derived capacity for both32K and40K. After a win,
run N1024/4096/8192, uneven/empty/dummy/HP/page boundaries, Graph/40K oracle,
default memcheck and existing lifecycle/wide reference gates before service.
Do not call unrun checks passed. No GPU work is authorized to this subagent.

Local checks completed before GPU: Python AST/bytecode compilation and full
source generation; inverse transforms restore F18 byte-for-byte at both
context sizes; barrier counts match. The seeded integer audit passes31206
row/tag cases and499296 group-address tuples, including page/HP/INT32 limits,
H8 heads, larger H, and high-bit INT64 values narrowing to original valid
INT32 locations. It checks both tag branches and HP zero, not an enlarged
input contract. Scratch alignment and row-array maximum offsets pass. Source
SHA256:32K `2ce76ecadddc2c3dafc1a8fdfadcacc5590abfb8d3bab0f7eccd4c5f791a543b`;
40K `ebdec7c545ddcb0756b81da80dbfc47a6a96d98c2291268d5aa3ef133a5f687b`.
CUDA compilation, actual register/SMEM/capacity, exact output and performance
checks remain unrun.
