# F25 — Exact FP32 copies of static parent centroids

Status: implementation authorized; GPU execution and harness integration belong
to the parent. F25 is candidate five in the additional F21–F30 allowance of
ten rounds. Parent: unchanged F18 `scale_source.vector`; do not combine F23,
F24 or rejected F21. Inspected frozen checkout: `3dd6b09e0`.

## 1. Purpose and contract

Move BF16-to-FP32 centroid expansion out of the attention hot path. The cache
contains only static learned parent weights. It contains no reconstructed
historical K/V and grows with model slots, not context length. Original BF16
parent tables, shared UINT8 indices, signed INT4 residual bytes, FP16 group-32
scales, encoder and pool allocations remain unchanged. Every loaded center
has exactly the same finite FP32 bit pattern as before; reconstruction FMA,
FP32 RoPE, BF16 boundaries and all QK/softmax/PV/merge trees remain unchanged.

Actual original-trained VQ remains the baseline. The independent acceptance
gates remain attention latency <=1.01 times original and complete service
throughput >=0.99 times original. A warm microbenchmark does not establish
the table-working-set or full-service result. Target SM80, H8/D128, page8,
B16/N2048 and all four loops, both LOC widths, with policy324 and 32 slots.

Source/SASS evidence: F18 QK loads each of its two BF16x4 centroids with a
64-bit global load; PV loads four BF16x4 centroids. Unpacking expands their
raw values before FMA. The actual INT64 F18 SASS contains81 PRMT instructions
over the whole kernel, but this is not a centroid-only attribution or a
measured bottleneck. The experiment tests an instruction-versus-cache trade.

## 2. Concrete steps

Predeclare three ablations in one candidate collection: `qk`, `pv`, `both`.
For selected kinds, replace the active helper's BF16x4 center gather with one
aligned FP32x4 gather and use its FP32 elements directly in the existing FMA.
Unselected kind and HP branches retain BF16 gathers/conversions. Introduce
explicit K/V center pointer types and host dtype/shape/device/alignment guards.
Keep the 16-tensor attention ABI, with KC/VC dtype determined by the variant.
Restrict compilation to GLOBAL=1, ASYNC=0, THREADS=256. Historical no-op table
copy calls can be removed in this guarded configuration; barriers stay intact.

Before graph capture, explicitly register the selected pool slots. Convert
each selected contiguous BF16 table to FP32 once, check finiteness and the
identity `FP32_bits == BF16_bits << 16` for every entry (including signed zero),
and retain both tensors strongly. Register only required kinds. The three
benchmark ablations share one K and one V derived cache, not three copies.

The fixture pool has only four slots after selecting actual layer23; root
registers IDs0..3 (`a.loops`), not actual-model IDs23+48*loop. A later model
adapter must explicitly register its real192 slots. Never allocate or cast
lazily inside a launch or graph capture.

## 3. Scope and adapter API

Add only task-local `centroid_source.py` and this plan. Root owns fixed_probe,
table-pressure integration, service hooks, commits and GPU execution.

- `prepare(device, variant, max_context_len=32768) -> (extension, actual_cap)`
  follows F18's SM80/capture/context/packed-BF16 checks and independent names.
- `CentroidCache(pool, layer_ids, kinds=("k", "v"))` explicitly prepares the
  static copies and records per-slot shapes, source/derived SHA256 and bytes.
- `cache.wrap(extension, variant)` supplies the same `residual_cuda` call. It
  matches KC/VC against pre-registered source signatures, substitutes only
  selected static tables, and forwards the other14 tensors/scalars unchanged.
  Multiple readers of the same pool can share this registry.
- `cache.receipt` exposes provenance/bytes/guard policy; `assert_unchanged()`
  rechecks hashes and exact raw-bit equality outside capture and timing.

Source signatures include device, data pointer, storage offset, shape, stride
and dtype; strong references prevent pointer reuse. Normal tensors also retain
their version counter. Inference tensors have no version counter: accept that
case only when `is_inference()` confirms it, report the explicit immutable
registration/identity contract, and use pre/post measurement hash checks.
Do not silently claim mutation detection from identity or suppress unrelated
version exceptions. Any unregistered input, changed tracked version, changed
hash, dtype or shape must reject rather than fall back to reinterpreting bytes.

## 4. Expected effect, resources and decision

The hypothesis is fewer BF16 expansion instructions before FMA. Every selected
centroid load doubles from8 to16 bytes, though the number of gather instructions
can stay the same. Actual cache-sector traffic, registers, instruction overlap
and speed must be measured. This is distinct from F04's integer lookup table,
F06's scalar decode and F13's prefetch changes.

At H8/D128 each kind/slot has262144 values: BF16 is512KiB, FP32 is1MiB. Active
K+V tables therefore grow from1MiB to1.5MiB for one-kind variants or2MiB for
both. Four fixture loops add4MiB for one kind or8MiB for both. Full192-slot
TP-rank derivation adds192MiB/384MiB respectively while retaining192MiB of
original BF16 tables. Total original-plus-derived tables would be384MiB or
576MiB; these are table bytes, not complete serving memory. Three ablations
share the same derived tensors. No latency estimate is asserted.

Require exact current/F18 partial, LSE and output plus the existing independent
oracle before timing. Retain a reproducible gain over F18 only if a matched
48-core table-address stress does not reverse it. Final promotion additionally
requires the original-VQ 1% and lifecycle/wide/service gates. Any changed
reconstruction result rejects; do not reinterpret a memory/quality tradeoff as
fixed-format numerical equivalence.

## 5. Risks and limitations

Larger gathers may increase sector misses or bandwidth, and doubled tables
may lose locality despite simpler source. The pointer element-size change
must apply to head/group/code strides consistently. Vector alignment and
mixed K/V dtypes require explicit checks. Inference tensors are mutable
despite lacking version counters, so the static-table immutability and hash
checks are part of the experimental contract. Nonfinite parent books are
rejected at registration; the real trained book is expected to be finite.

This candidate does not change the known short-context dispatch limitation.
Keep F18 and the512-thread short-context control; no universal B16 promotion
based only on N2048. Static-cache preparation is excluded from attention timing
as is original book preparation, but report startup time and extra resident
memory. A service integration must prepare/register before graph capture.

## 6. Validation and measurement

Local: AST/bytecode, all six variant/context generated sources, inverse source
transform to F18, unchanged barrier/sum/PV topology, typed table/address bounds,
and independent review. CPU fake-tensor adapter checks cover kind selection,
multiple readers, unregistered signatures, tracked mutation and explicit
inference-tensor identity handling. No local CUDA result is implied.

Root first explicitly creates one registry for the fixture's four loops,
then prepares/wraps all three variants. Require per-book finite/raw-bit/hash
checks. Check every finite BF16 pattern's exact FP32 expansion, signed zero
and subnormal preservation before the real-book reader screen. Compare
current, F18, actual original VQ, QK-only, PV-only and both with the unchanged
B16/N2048 four-loop, both-LOC-width,30-pair protocol. Call registry hash
revalidation before graph creation and after timing, outside all event ranges.
Capture actual register/spill counts, occupancy and centroid load/unpack SASS.

For a winner, use the established C10 loop-outer/core-inner192-call table-only
address stress with48 distinct copies per kind/loop. Clone the actual selected
FP32/BF16 tables for F25 and matched original/current/F18 tables; verify distinct
addresses and raw contents. Use `inner=1`, report sequence/192 latency separately
from four-loop warm latency, and keep peak resident memory <=16GiB. Reuse of
layer23 contents is address pressure, not actual48-layer accuracy or service.
Root supplies the task-local harness selector and exact command after review;
do not invent a command for an interface that is not integrated yet.

Positive screens proceed through short/long/uneven/dummy/HP/page/40K/Graph
checks, default memcheck, lifecycle/wide greedy reference and matched three-arm
service. Do not combine best results from independent variants or environments.

Local checks completed: Python compile and whitespace checks; all three
generated variants reverse byte-for-byte to F18, with identical barrier counts.
All65,536 H8/group/parent vector offsets satisfy table bounds and8-byte BF16 /
16-byte FP32 alignment. CPU fake-tensor adapter checks cover all variants,
shared registration, unchanged non-table arguments, unregistered pointer
rejection, tracked mutation and inference tensors whose version accessor
raises. No Torch/CUDA finite-pattern or actual-book check has run locally.

Generated CUDA SHA256 (32K / 40K):

- qk: `f3dbd1954bd0559508db7bd6f22504471fbffc78ab637d2aa905f5f724a4071e` /
  `d2157f706981622e30cf5743b7cc60cf3617ab25d6699b5d502844b61a490c70`
- pv: `9c6c03ebd52e93b1314428cc976bb2fb8c5844c2b2986c90754892fa08ef6732` /
  `45b42fb7a5d652cb5d69aee70ac2033095e402d1af5c9c9451f8e63c81a0d6ad`
- both: `2b72a5d67c69c3d64215a097dc616412323fce4e19b32be51034f93b6d4eccc5` /
  `1bb0787ed14c76d697234ffc166985b9551a71accbc3662b91f24c05c432d318`
