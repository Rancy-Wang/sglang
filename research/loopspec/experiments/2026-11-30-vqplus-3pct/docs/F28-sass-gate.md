# F28 SASS gate: rejected before attention execution

**FAIL.** The actual32K and40K modules do not reduce PV store-address
instruction work relative to F21. The parent accepted this gate result and
will not run F28 attention correctness or latency measurements. This is a
failed compiled-code mechanism, not an observed F28 performance regression.
No extra source rewrite or unplanned compiler constraint is proposed.

## Artifacts and scope

Parent compile/check run: A12 GPU0, checkout `9f08bac20`,
`RUN/f28-a12-prepare.json`, where
`RUN=/homes/ruoxi07/experiments/loopvq/2026-11-30-vqplus-3pct`.
The completed receipt has `passed=true`, capacity648 for both contexts and
successful actual F26 H4/H16 host-guard rejection checks. F28 preparation
includes the inherited BF16 checker; it does not run the attention workload.

This independent audit waited for that completed receipt, then invoked only
`/usr/bin/cuobjdump --dump-sass` and `--dump-resource-usage` on its actual ELF
paths through the existing A12 ControlMaster. No GPU launch or compilation
was performed by the reviewer.

| Context | Actual extension under RUN | ELF SHA256 |
| --- | --- | --- |
| 32K | `extensions-cuda13-corrected/vq3_f28_pv_bank_base_t256/vq3_f28_pv_bank_base_t256.so` | `1504f4d137109a4de3f05600f59c413e17fb5c53e3abe5be11f98264d8dcd5d2` |
| 40K | `extensions-cuda13-corrected/vq3_f28_pv_bank_base_t256_ctx40k/vq3_f28_pv_bank_base_t256_ctx40k.so` | `8a41b3d7073941204bba9a237c3c08116dd603e140ba676b5e598949fa081f64` |

The compact reproducible receipt is
[f28-a12-sass-gate.json](../evidence/f28-a12-sass-gate.json). It contains hashes,
remote paths, resource text, all16 per-coordinate counts and representative
instruction windows. The local3.9MB `f28-a12-disassembly.json` contains the
full F18/F21 reference text and both F28 disassemblies; retain it locally as a
raw artifact and do not stage it. Reference hashes match the earlier
[F21 audit](F21-sass-audit.md).

## Mandatory address-work comparison

For each of the16 predicated PV partial stores, count the predicated integer
address instructions between the preceding store and that store. For the
first store, inspect its preceding12 instructions. Retain the windows so the
selection can be checked rather than relying on total-kernel opcode counts.
The F28 source changes no preceding PV address setup that would establish a
shared, retained base; its common components are still repeatedly emitted.

| Module | LOC | PV stores | Address counts for j0..15 | Total |
| --- | --- | ---: | --- | ---: |
| F21 reference32K | INT64 | 16 | `[5,6,6,6]` repeated four times | 92 |
| F21 reference32K | INT32 | 16 | `[5,6,6,6]` repeated four times | 92 |
| F28 32K | INT64 | 16 | `[5,6,6,6]` repeated four times | 92 |
| F28 32K | INT32 | 16 | `[5,6,6,6]` repeated four times | 92 |
| F28 40K | INT64 | 16 | `[5,6,6,6]` repeated four times | 92 |
| F28 40K | INT32 | 16 | `[5,6,6,6]` repeated four times | 92 |

For example, F28 INT64 j1 at0x4ac0–0x4b30 still has six address instructions:

```text
@!P0 IMAD.SHL.U32 R8, R31.reuse, 0x10, RZ
@!P0 LOP3.LUT R4, R31, 0x6, RZ, 0xc0, !PT
@!P0 LOP3.LUT R9, R8, 0x70, RZ, 0xc0, !PT
@!P0 LEA.HI R9, R4, R9, RZ, 0x1f
@!P0 LOP3.LUT R9, R9, 0x1, RZ, 0x3c, !PT
@!P0 IMAD R9, R30, 0x80, R9
@!P0 STS [R9.X4+0x1200], R26
```

The intervening FADD is omitted here because it is not an address instruction;
the complete raw instruction order is retained in the disassembly. The source
name `bank_base` has not made the compiler keep one shared base across j.
Coordinates4/8/12 sometimes use a different immediate store offset, but their
five address instructions still repeat; they must not be omitted by matching
only the literal `+0x1200` store offset.

## Other compiled observations

Whole named-kernel static instruction counts remain1928 for INT64 and1920
for INT32, matching F21. Both F28 contexts show the same counts. These totals
include outlined/control paths and are not dynamic work or cycle estimates.

Compared with F21, each index variant changes12 `SHF.R.U32.HI` instructions
into12 additional `LEA.HI` instructions:22→10 and14→26 respectively.
`LOP3.LUT` stays111; `IMAD` stays31/30, `IMAD.SHL.U32`61/59, and scalar
STS/LDS stay58/68. The four compressed PV center-load issue points remain
the F21 sequence0x4080/0x4290/0x4490/0x4690 in the32K INT64 disassembly.
This does not restore F18's earlier grouped center-load sequence.

All four actual F28 kernels report REG40, STACK0, LOCAL0 and diagnostic
capacity648. `cuobjdump` reports static SHARED0; the reader still requests
dynamic shared storage16968/19016 bytes from its unchanged source, so static
SHARED0 must not be described as using no shared memory. No resource improvement
establishes a reduction in the mandatory PV address work.

Different instruction forms could have different dependencies or throughput,
but those possibilities are not the predeclared acceptance criterion. They
do not justify bypassing the agreed instruction-reduction gate. The existing
F21 regression remains the measured counterexample; F28's attention output,
memory-check and latency tests are intentionally unrun after this rejection.
