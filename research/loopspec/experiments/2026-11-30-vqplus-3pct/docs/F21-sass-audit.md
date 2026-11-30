# F21 rejection: observed SASS differences

This is a read-only inspection of the actual A12 F18/F21 disassemblies after
F21's completed paired experiment. It records instruction differences and
plausible mechanisms, not a causal attribution. No GPU counters, CUDA launch
or recompilation were performed for this audit. Source F21 is frozen at
`13e6530b4`; the parent recorded all eight cases exact/oracle passing but
119.470–119.635 us versus F18 111.459–112.005 us. Both have40 registers and
actual capacity648. F21 is rejected.

## Evidence identity and counting scope

Read through the existing A12 ControlMaster
`/tmp/vq1-20261130-a12-live.sock` after a successful local master check, with
`ControlMaster=no`, `ProxyCommand=false`, `BatchMode=yes`. Files under
`/homes/ruoxi07/experiments/loopvq/2026-11-30-vqplus-3pct`:

| File | Bytes | SHA256 |
| --- | ---: | --- |
| `f18-a12-sass.txt` | 941181 | `8a819d1cdaf1fa92dfd5f41f2de89088a99e6e41ed03b15ca8ba966e8c3a1bcb` |
| `f21-a12-sass.txt` | 966966 | `1a81c1953ae66b03841b2b8794c6e0025b50783c40ddb88b23460dd60501ed23` |

Counts below parse instruction lines in each complete named kernel section,
including outlined/helper/control paths within that section. They are static
counts, not dynamic instruction counts or the number issued for one token.
The detailed offset observations below use the INT64 LOC instantiation.

| Instruction/category | F18 INT64 | F21 INT64 | F18 INT32 | F21 INT32 |
| --- | ---: | ---: | ---: | ---: |
| All parsed instructions | 1872 | 1928 | 1872 | 1920 |
| `LOP3.LUT` | 85 | 111 | 85 | 111 |
| `SHF.R.U32.HI` | 10 | 22 | 10 | 22 |
| `IMAD.SHL.U32` | 39 | 61 | 40 | 59 |
| `IMAD` | 14 | 31 | 15 | 30 |
| Scalar `STS` | 58 | 58 | 58 | 58 |
| Scalar `LDS` | 68 | 68 | 68 | 68 |
| `LDS.128` | 2 | 2 | 2 | 2 |
| `F2FP.BF16.PACK_AB` | 40 | 40 | 40 | 40 |
| `FFMA` | 90 | 90 | 90 | 90 |
| `I2F` | 25 | 25 | 25 | 25 |
| `PRMT` | 81 | 81 | 81 | 81 |

The parent resource report shows F18 stack8 versus F21 stack0 and LOCAL0 for
both. The INT64 SASS likewise has local load/store instructions in F18 and
none in F21. Their reduction did not produce a measured speedup; this alone
does not identify the actual limiting resource. Other instruction counts also
change in both directions (for example S2R36 to12), so a single count cannot
be treated as a latency model.

## PV store addresses gained repeated work

F18's partial stores use a common byte base and immediate offsets, for example
`STS [R11+0x1204], R10` at0x4cc0 and offsets through0x123c. F21 retains sixteen
scalar stores, but its coordinate helper is expanded repeatedly before them.
A representative F21 sequence at0x4c50–0x4cc0 is:

```text
@!P0 IMAD.SHL.U32 R4, R31, 0x10, RZ
@!P0 LOP3.LUT R4, R4, 0x70, RZ, 0xc0, !PT
@!P0 LOP3.LUT R4, R4, 0x3, RZ, 0xfc, !PT
@!P0 SHF.R.U32.HI R9, RZ, 0x5, R4
@!P0 LOP3.LUT R9, R9, R4, RZ, 0x3c, !PT
@!P0 IMAD R9, R30, 0x80, R9
@!P0 STS [R9.X4+0x1200], R26
```

The bank permutation's static bank-count proof remains valid, but the emitted
address work is larger than a single XOR shared across all coordinates. The
compiler did not consistently factor the common `vgroup >> 1` component out
of the unrolled coordinate stores. Some coordinates use a shorter LEA form;
the representative sequence is not an assertion of identical cost at all16.

## PV center-load scheduling also changed

F18 emits its four compressed PV center `LDG.E.64.CONSTANT` instructions at
0x4280,0x42e0,0x4360,0x43a0, before the group reconstruction sequence beginning
near0x43b0. F21 emits corresponding center loads at
0x4080,0x4290,0x4490,0x4690. Reconstruction and accumulation of an earlier
group appear between later center-load issue points; for example FMA/BF16
pack instructions at0x4260–0x4270 precede its second center load at0x4290.

Thus two internal address substitutions caused a broader register-allocation
and scheduling change despite equal final register counts. The later load
issue points may reduce overlap, while extra address instructions consume
issue slots. These are hypotheses consistent with emitted code; without
counters or a controlled isolation experiment neither is established as the
cause of the observed regression, and their costs cannot be added to predict
the measured difference.

## Implications for later work

Keep F21 rejected. If the parent elects a separately planned later experiment,
the algebraic identity
`s((g << 4) + j) = ((g << 4) ^ (g >> 1)) ^ j`, for g0..7/j0..15, permits an
explicit common base. That proposal would need to demonstrate fewer actual
address instructions and preserved load scheduling before drawing a new
performance conclusion. It has not been implemented or assigned a result.

A separate confirmed opportunity is runtime H multiplication in F18's address
paths: QK HP/compressed at0x13f0/0x1880 and PV HP/compressed at0x3ae0/0x3fc0
use `IMAD.WIDE ..., c[0x0][0x1e0], ...`. F26 tests compile-time H8 independently
and does not inherit the rejected permutation. I2F/PRMT totals do not establish
that those conversions are redundant; deleting or moving them requires a
separate exact source and data-lifetime argument.
