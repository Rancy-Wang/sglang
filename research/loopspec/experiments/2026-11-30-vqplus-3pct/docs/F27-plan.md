# F27 — One cooperative residual word load per QK lane

Status: implementation authorized; GPU execution/harness/commits belong to the
parent. F27 is candidate seven in the additional F21–F30 allowance. The parent
is independently F18 `scale_source.vector`, inspected at `9d2ac32b4d4927138aaa653e0dac7008913dd8fa`.
Do not combine unmeasured F25/F26 or rejected F21. F29/F30 remain reserved by
the parent; no further candidate is implicitly authorized by this plan.

## 1. Purpose and frozen contract

Replace the two QK compressed-path UINT16 residual loads with one aligned
UINT32 load and two width16 shuffles. Actual F18 INT64 SASS has separate U16
loads at0x19b0/0x19f0 in the inspected A12 build. Combining them can remove one
warp-level global instruction, but not residual bytes or theoretical sectors.
The new load-to-shuffle dependency may be slower; this is an unmeasured trade.

Keep UINT8 parents, BF16 centers, packed INT4 bytes, FP16 group32 scales,
pre-RoPE reconstruction, all FP32 operations/BF16 boundaries, page8/HP8+64,
all512-logical sum trees, split policy324 and32 slots. Exact current/F18
partial/LSE/output and independent oracle remain prerequisites. Actual
original-trained VQ is the comparator: attention <=1.01 times original and,
separately, matched service throughput >=0.99 times original.

## 2. Concrete mechanism and bit proof

Each token uses16 QK lanes `g=lane&15`. Original `z0` is the UINT16 at
`row*64 + g*2`, and `z1` is at that offset plus32. Lane g instead loads one
aligned UINT32 at `row*64 + g*4`. All16 lanes therefore load the same64 total
bytes as before. The source lane for z0 is `g/2`, for z1 `g/2+8`; shift either
shuffled word right by `16*(g&1)` and mask0xffff. This restores both original
zero-extended UINT16 values exactly. The original four signed nibble extracts
and every subsequent FMA/RoPE/dot statement remain unchanged.

Shuffle width is16 and membership is `0xffffu << (threadIdx.x & 16)`. Calls
occur only inside the existing `n<count` and compressed-location branch, each
uniform over one token's16 lanes. A missing odd tail or an HP token in the
other half must not be named by this mask. The helper contains no full-warp
collective. The main kernel's existing QK sum shuffle is untouched.

Alignment follows from the residual allocation's UINT32-compatible base and
64-byte rows plus4*g. The private entry explicitly rejects a KR base not
aligned to4 bytes; production pool allocations satisfy this, while unaligned
external buffers must retain the parent reader. All source lanes stay within
the same token half. The
proof covers every packed nibble, including -8, even though the deployed
encoder emits only[-7,7]. HP and all PV code remain byte-for-byte unchanged.

## 3. File and interface scope

Add only task-local `residual_word_source.py` and this plan. Source generation
inserts a force-inline word-recovery helper, replaces the two active QK loads,
adds explicit GLOBAL=1/ASYNC=0/THREADS=256 compile guards and gives the kernel
an independent name. The16-tensor/3-scalar attention ABI is unchanged.
`prepare(device, max_context_len=32768)` returns extension/actual capacity,
preserving policy324, SM80/capture/context checks and existing BF16 checker.

The same file supplies an independent CUDA bit checker and a CLI. It accepts
raw INT32 words, counts, compressed/HP mode and starting rows; it compares
direct original UINT16 loads with the actual new helper and checks all signed
nibble extracts. It records tested-group counts as well as bit mismatches.
Preparation runs this gate once per device/context, before graph capture.
The checker has no bearing on timed operator scope.

## 4. Expected effect and acceptance

Old path: two independently issued U16 loads. New path: one U32 load, two
SHFLs, shifts/masks and possibly a changed register schedule. Bytes remain64
per token; no bandwidth or cache-miss reduction is claimed. Unlike the failed
scale broadcast, the global instruction count can fall; the broadcast's
negative evidence still warns about extra dependencies. Inspect actual SASS
and registers rather than infer speed from shorter source.

Any word/nibble mismatch or wrong tested-group coverage rejects. Require all
reader exact/oracle checks before30-pair timing. Retain only a repeatable F18
improvement; final success still requires the independent original-VQ1% gates.
Do not relax tests, change partition or combine separately measured gains.

## 5. Risks and boundaries

Incorrect half-warp membership can hang or read undefined data at odd counts
and HP/compressed boundaries. Every named lane must execute both shuffles.
Mixed-format or noncontiguous residual inputs remain outside the existing
page8 contract. The new helper lengthens the critical dependency from load to
decode; SHFL/register/address costs can exceed the saved load issue cost.
Neither this candidate nor its checker fixes the short-context dispatch
regression. Preserve existing512-thread controls and do not generalize a
primary B16/N2048 win to every captured B16 population.

## 6. Validation and first experiment

Local: AST/compile, both context source generations and exact inverse to F18;
unchanged barrier count, HP/PV and arithmetic tails; exhaustive65536 halfword
patterns in low/high placements across all16 group sources, all signed
nibbles, and half-mask/count ownership throughCAP1280. These are CPU/static
checks, not a CUDA pass.

Parent first runs from the task directory under the isolated SM80 environment:

```bash
python residual_word_source.py --device cuda:0 --output /absolute/task/evidence/f27-word-check.json
```

The default checks bothCAP1024 andCAP1280. A raw65536-row corpus permutes all
16-bit values across both halves of each word. Full-count coverage blocks
exercise every corpus row; additional count0..CAP cases use all-compressed,
left-only, right-only, HP-prefix/recent, alternating token-pair and mixed
compressed modes. These include odd tails and both half-warp divergence
orientations. Compare words/nibbles and an independent closed-form expected
number of tested groups. The existing BF16-rounding gate runs as well.

Then root's unchanged fixed_probe compares current, F18, F27 and actual VQ:
B16/N2048, all four loops, both LOC widths,30 paired graph samples, exact all
partials/LSE/output and materialized oracle. Record load/SHFL instructions,
registers/spills, resident capacity and source/runtime identities. A positive
screen proceeds through short/long/uneven/empty/dummy/HP/page/40K and dynamic
Graph checks, default memcheck, lifecycle/wide greedy and matched service.
No CUDA or performance result is claimed by completing this local plan.

Local checks completed before GPU: bytecode/AST/whitespace, generated32K/40K
sources and exact inverse to F18, unchanged barrier count;2,097,152 recovered
halfwords match an independent little-endian byte-offset oracle, and262,144
signed-nibble cases include all16 possible codes. The corpus's odd-multiplier
high-half construction is a full65536-value permutation. All counts0..1280
cover each token once; all six compressed-mode group counts match independent
enumeration, and every shuffle source belongs to its16-lane membership mask.
Independent fixed_audit review is CLEAR. GPU checks remain unrun.

Generated CUDA SHA256:32K
`3dec62b6ab82fd48c9047f52ddc2161661ddc0e3edb4c8d0068649d3c541b3ae`;
40K `d2456f7ec6e7a222d3a49800fd043dd700150bf4c7d0eca0f94509cc0231e3a2`.
The planned GPU corpora have6218/7741 cases, respectively, including explicit
coverage of all69,632 raw rows (65,536 exhaustive-pattern rows plus4096 random).
