# F26: compile-time H8 address specialization

Status: parent authorized this candidate and implementation before editing.
This is F26 within the additional ten fixed-format rounds F21–F30. Independent
parent: F18 `scale_source.source_for("vector")`, inspected at frozen batch
`3dd6b09e0`. F21/F23/F24/F25 are not composed. Root owns GPU execution, harness
selection, any future hook integration and commits.

## 1. Purpose and evidence

Replace the runtime local-head count with compile-time eight for the already
qualified H8 payload workload. The original CUDA stage receives H as a kernel
argument even though `ResidualAttention.__init__` selects its payload path
only for `pool.head_num == 8` and108 SMs. The task's trained B16 fixture also
has H8/D128. Its query shape is checked against the pool in `forward`.

Actual A12 F18 INT64 SASS still computes QK page/head rows using `IMAD.WIDE`
with H from `c[0x0][0x1e0]`, at instruction0x1880. The corresponding PV row
at0x3fc0 has the same runtime multiplier; HP rows use it at0x13f0/0x3ae0.
Thus constant propagation has not already
eliminated this multiply. H8 may replace multiplication with shifts and fold
subsequent address expressions. This is evidence of an instruction opportunity,
not a prediction of latency savings.

F26 differs from F24: F24 precomputes each row once and shares an eight-byte
tag through shared memory; F26 recomputes rows as before with a constant H,
without new shared bytes, loads or HP tags. It differs from F10 because every
original `long` intermediate and pointer address remains64-bit.

## 2. Concrete change

In the stage1 signature rename only `int H` to `int runtime_heads`; preserve
the argument list and call ABI. Add `constexpr int H = 8` at the start of the
body. All original uses of H, including the inlined helper arguments, then
receive a compile-time constant. Do not hand-reassociate the page/head formula,
shrink integer types, change stride arguments, or modify reconstruction/math.

Add `TORCH_CHECK(q.size(1) == 8, ...)` in the extension's host entry before
launch. The private candidate accepts H8 only; this guard must not be removed
to claim wider support. Existing non-H8 production calls retain their saved
original reader at selection time. No production dispatch is changed in this
round, and the candidate must not be installed as a general replacement.

## 3. File and API scope

Add only `heads_source.py` and this plan. Preserve
`prepare(device, max_context_len=32768) -> (extension, actual_capacity)`, the
16-tensor ABI, SM80/pre-capture guards, packed-BF16 validation, source-context
conversion, compiler flags and unique extension names. Root adds the explicit
fixed_probe selector. Keep actual capacity diagnostic and logical policy324
separate. No codebook cache, new metadata, storage conversion or generic-head
kernel is introduced.

The exact source delta consists of the kernel-parameter rename, local H8
constant, host shape guard and distinct kernel name. F18's query, QK/PV loads,
INT4/FP16 reconstruction, RoPE, BF16 boundaries, split choices, softmax and
all addition trees remain the parent source.

## 4. Expected result and acceptance

The hypothesis is less integer address work on the same loaded data. Require
all32 partial slots, LSE and output bitwise equal to F18/current controls, plus
the independent materialized oracle. Retain only a repeatable paired gain
over F18. The independent objectives remain operator latency <=1.01 times
actual original VQ and service throughput >=0.99 times actual original VQ.
A successful source simplification or gain over F18 alone meets neither
objective automatically.

## 5. Risks and address limits

The compiler can alter scheduling and allocation outside the affected integer
expressions. F21 demonstrates that small source changes can cause a measurable
regression despite the same register count; inspect actual emitted code.
No occupancy or speed improvement is presumed. Reject a spill/occupancy or
timing regression rather than combining this candidate with another winner.

For valid nonnegative original INT32 locations and H8, a compressed page/head
row is at most2^34-1. HP uses the unchanged nonnegative INT32 `loc-offset`
difference widened before multiplication by8; its row has the same bound.
Subsequent pointer byte arithmetic remains64-bit. Host q.size(1) is tensor
metadata, so the guard introduces no GPU-to-CPU length synchronization. Query
strides, HP offset, LOC narrowing and graph dummy handling stay unchanged.

F18's short-context performance limitation persists. The candidate is not
globally safe merely because H8 is now explicit; context/shape regression and
future dispatch checks are still mandatory.

## 6. Validation and measurement

Local: AST/bytecode, 32K/40K generation and inverse source equality to F18;
verify the host guard precedes launch, count every H use, and preserve every
`long` row expression. Enumerate page/offset/INT32-limit cases for all eight
heads and compare original runtime-H8 addresses with constant-H8 addresses.
Confirm scratch size/barriers and the16-tensor ABI are unchanged. Independent
peer source review precedes GPU execution.

Root compiles under the verified SM80/CUDA13 environment in a fresh candidate
cache and checks QK/PV row SASS for eliminated runtime H multiplication. Record
registers, spills, shared bytes and actual capacity for32K and40K. Attempt an
unsupported-head call and require the explicit host rejection before any
kernel launch; no failure may be reported as a supported fallback test.

Use the existing same-device graph benchmark, unchanged original/current/F18
controls, B16/N2048, trained snapshot/books, four loops, both LOC widths and30
paired samples. Positive results require N1024/4096/8192, uneven/tail/HP/dummy,
Graph/40K oracle, default memcheck and lifecycle/wide gates before full-service
integration. Prelude and codebook-cache improvements remain separate arms.
No CUDA compilation or GPU run is performed by this subagent.

Local validation completed: Python compile/AST/whitespace; inverse source
restores F18 byte-for-byte at32K and40K; barrier count and every original
`const long row` expression remain unchanged. The H8 host guard is before the
launch grid/dispatch. CPU proof covers30536 H8 row cases and488576 address
tuples, including all heads and page/offset/INT32 boundaries. Shared bytes
remain16968/19016. Generated source SHA256:32K
`e8a16daa314bdca80fab54c67146f6eb4d1e2196a0abc0a01e5ee369d75fa305`;
40K `6756772a212443a4bf8814ec1baaffd65a8327a0054b3cfdb2010ed8ef4d7e03`.
Actual CUDA guard execution, generated instructions/resources and all GPU
correctness/performance results are still pending.
