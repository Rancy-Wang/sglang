# F30 compiled early-empty gate

**PASS for the declared control-flow gate**, independently inspected on A12
at revision `0f57ffca1a9d80230a2e559996efd381faf77909`. Both 32K/40K contexts
and both INT32/INT64 LOC kernels bypass the entire variable `per` division
when effective length is zero or `split >= active`. This permits the planned
attention correctness and paired timing experiment; it does not establish
an attention correctness result or a speed improvement.

Subsequent paired attention measurement **rejected F30 on performance**:
all eight principal cases were bit-exact, but their medians were
2.336–2.471% slower than same-case F18. The separate
[benchmark audit](../evidence/f30-a12-audit.json) records the complete samples,
source and ownership checks. The compiled-code PASS below remains valid;
it is not a promotion decision.

The parent completed preparation and the inherited BF16 rounding checker.
The reviewer only read the prepared CUDA source, actual ELF, SASS and resource
report. No GPU work or compilation was started by this audit. Concurrent
service activity does not affect this static inspection; attention timing
still requires the parent's isolated measurement window.

## Actual control flow

The following PCs are the same in both context sizes. `R25` is the effective
length after the existing graph-dummy check, `R2` is `SR_CTAID.Z`, and `R4`
is the unchanged active-split result. The early predicate depends only on
CTA-uniform values, before any barrier.

| LOC | Predicate | Taken branch | Skipped division block | Empty terminal block |
| --- | --- | --- | --- | --- |
| INT64 | `0x0590`: split >= active; `0x05b0`: OR length == 0 | `0x0600 @P0 BRA 0x57d0` | `0x0610–0x07c0` | `0x57d0–0x5840` |
| INT32 | `0x0560`: split >= active; `0x0580`: OR length == 0 | `0x05d0 @P0 BRA 0x57a0` | `0x05e0–0x0790` | `0x57a0–0x5810` |

The skipped 28-instruction block includes the absolute-value preparation,
integer-to-float conversion, reciprocal, float-to-integer conversion,
high-half multiply and quotient corrections. Its `MUFU.RCP` is at `0x0680`
for INT64 and `0x0650` for INT32. There is no reciprocal before the early
branch. Constant-policy shift arithmetic still executes, as intended.

The branch target contains eight instructions and no branch or call back to
the division. Threads 0–127 store zero to their output coordinate. Every
thread except thread 0 then exits. Thread 0 reloads the LSE destination,
loads `0xff800000` and stores negative infinity before exiting. In INT64:

```text
0x57d0 ISETP.GT.AND P0, PT, R0.reuse, 0x7f, PT
0x57e0 ISETP.NE.AND P1, PT, R0, RZ, PT
0x57f0 @!P0 STG.E [R18.64], RZ
0x5800 @P1 EXIT
0x5810 LDL.LU.64 R2, [R1+0x8]
0x5820 IMAD.MOV.U32 R0, RZ, RZ, -0x800000
0x5830 STG.E [R2.64], R0
0x5840 EXIT
```

The source-level proof remains the one in [F30-plan.md](F30-plan.md): for
positive length, `active * ceil(length / active) >= length`; the original
count was zero for every skipped split. The old count-zero path and per-CAP
assertion remain on the active path. This audit additionally establishes
that the compiled empty path really skips the division rather than relying
on source order.

## Resources and limits

All four kernels report `REG:40 STACK:16 LOCAL:0 SHARED:0`. The zero reported
static shared memory does not remove the existing dynamic allocation.
Preparation reports actual capacity 648 at both context sizes; policy
capacity remains 324. F18 had stack 8, so F30 increases reported stack size
by 8 bytes. The actual early path also has a 64-bit stack store before its
branch and a thread-0 reload for the LSE destination. These costs and changed
active-path scheduling must be evaluated by timing; passing this gate does
not imply a net gain.

The prepared CUDA sources, after removing only the three `load_inline`
include lines, exactly match the previously reviewed generated hashes:

| Context | Generated CUDA SHA256 | Actual ELF SHA256 |
| --- | --- | --- |
| 32K | `5c70d05d7b6b46963c9d533216e61b7bdd8281a90a43c45d5cdf96181f60fb5f` | `a4703a22f8297aacb27b32b72553c2b7dba0676338ae9ff21ea1752fa12d44ce` |
| 40K | `7b278fec78589432c73b83bba30756d2e6bf2d7213634e21cc92e6be1b48ad78` | `5d2ca87824b457bd7f45766810c0db9ae50d696cffd56de37945ce71e65763a5` |

## Evidence and next gate

The compact [SASS receipt](../evidence/f30-a12-sass-gate.json) records every
kernel's predicate, division and terminal snippets, source/ELF/SASS hashes,
resources and remote paths. The full local `f30-a12-disassembly.json` is a
raw diagnostic artifact and must not be staged. Remote preparation receipt:
`/homes/ruoxi07/experiments/loopvq/2026-11-30-vqplus-3pct/f30-a12-prepare.json`.
The actual ELFs are under that run's `extensions-cuda13-corrected/` directory
with module names `vq3_f30_empty_before_per_t256` and
`vq3_f30_empty_before_per_t256_ctx40k`.

Next require the unchanged all-partial/LSE/output exact gate, independent
oracle and isolated paired F18/F30/actual-original timing. Any improvement
must still satisfy the separate shape, lifecycle, sanitizer and service
checks before promotion. This remains F30, the final authorized candidate;
no additional candidate is inferred from this gate result.
