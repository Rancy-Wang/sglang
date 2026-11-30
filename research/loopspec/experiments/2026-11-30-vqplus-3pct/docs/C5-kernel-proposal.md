# C05 proposal: retain K4, reduce the V residual stream

2026-11-30. Design only; no new codec, encoder, reader or production dispatch
has been implemented by this proposal. C04 quality measurements determine
whether root authorizes a prototype. This document uses the actual C04 codec
contract, not a new quantization objective.

## Decision and evidence

Prototype **K4/V2 group32 first if it passes the user's accuracy gate**. Its V
payload matches the existing PV16 work assignment: one aligned 32-bit load
contains exactly the 16 residuals owned by one lane. K4/V2 group16 is the next
quality/capacity tradeoff; it keeps the same packed reader and changes the
scale address. K4/V3 group32 is a third option if it retains materially more
quality. A two-plane V3 layout avoids unaligned 48-bit tile loads and does not
change its quantized values.

These candidates have no measured performance result yet. F02 consume256
measured about 118.3 us versus original VQ about 101.2–101.6 us in the B16/N2K
replay. F05 LOC-only measured 115.66–115.86 us versus its paired F02 control
118.17–118.39 us; it remains subject to broader validation. F04's global and
shared residual LUT variants were slower, so C05 introduces no residual LUT.
C03 proved that local K/V reconstruction improvement does not imply better
attention output: its joint LUT increased loop0 output RMSE by 32.7% versus
INT4. These are recorded in `../record.md` and `../evidence/`.

Keep two quality gates separate:

- **A, user objective:** closer to BF16 attention output than the actual
  original-trained VQ bundle and `OfficialAttention`, on the frozen held-out
  samples. The original bundle has different parent assignments and FP16
  centers; residual-ft parent-only output is not this control.
- **B, conservative retention:** no worse than the current K4/V4 group32
  codec on the predeclared aggregate and tail checks.

A candidate passing A and failing B is an explicit accuracy/performance
tradeoff worth measuring. It must not be described as preserving current
INT4 quality. Passing either offline gate is not yet model-level task
accuracy. A candidate failing A is not a recommendation for the user's goal.

## Six-part experiment contract

1. **Purpose:** reduce V payload traffic with no additional codebook gather,
   retaining existing K reconstruction, RoPE, QK, softmax and PV reduction.
2. **Steps:** freeze the C04 winning codec; implement a task-local native
   encoder/decoder and page8 packing; derive a PV-only reader from F02; compare
   against an independent native materialization of the same new codec;
   subsequently test the identical change on F05 LOC-only if its validation
   remains clean. Time original VQ, current INT4, best fixed-format reader and
   the new codec with the existing paired graph harness.
3. **Scope:** initially new task-local encoder, reader source and probe only.
   Production integration and training changes are separately listed below;
   neither is authorized or completed by this document.
4. **Success:** exact encoding/packing and native-versus-fused correctness;
   quality A and B reported independently; measured latency improves over
   the same fixed-format parent. The final user target remains at most 3%
   overhead versus original VQ, with service encode/flush costs included.
5. **Risks:** unchanged decode instructions can dominate the saved bytes;
   V3 needs two loads and additional bit arithmetic; group16 increases scale
   traffic and encoder programs. Incorrect legacy fallback dispatch can read
   the shorter V buffer out of bounds. No byte-count-based speed promise.
6. **Validation:** bit-pack tests including reserved patterns and page edges;
   independent served-value oracle; output/partial/LSE checks; boundary,
   padding, mixed HP, graph and memory checks; paired timings and SASS resource
   inspection; then full-service quality and speed with the new encoder.

## Frozen codec semantics

Parent indices remain uint8 per four channels, shared across four loop steps.
The parent assignment and BF16 decode center are the residual-ft C04 ones.
K stays exactly current INT4 signed [-7,7], group32 FP16 scale, FP32
reconstruction followed by the existing FP32 NeoX RoPE and BF16 rounding.

For V, C04 defines:

| Candidate | Legal integers | Unused signed pattern | Scale group |
|---|---|---|---|
| K4/V2 G32 | -1, 0, 1 | binary 10 = -2 | 32 channels |
| K4/V2 G16 | -1, 0, 1 | binary 10 = -2 | 16 channels |
| K4/V3 G32 | -3 through 3 | binary 100 = -4 | 32 channels |

For each group, `error = FP32(x) - FP32(BF16(parent))`;
`scale = max(FP16(max(abs(error))/qmax), FP16.tiny)`, with the maximum
evaluated after conversion to FP16 as in C04/current INT4. Then round
`error/FP32(scale)` to nearest-even, clamp to the legal integer interval and
encode two's-complement low bits. Reject nonfinite input or nonfinite scale.
V reconstructs `BF16(FP32(center) + FP32(scale)*integer)` before FP32 PV.
Use the exact current FP32 reconstruction FMA where appropriate: finite FP16
scale times these small integers is exactly representable in FP32, preserving
the separate multiply/add result. Do not use FP16 multiplication.

Keep HP prefix8/recent64 and the extra recent page unchanged. HP values bypass
residual decoding exactly as now. No dynamic format bit or per-token mode
switch is needed: each bundle/rank uses one explicit V format and group size.
C04 also screens K3/V3; that candidate requires a new QK decoder and is outside
this PV-only first prototype.

## Exact byte accounting

Per coded token/head/loop at D128. "Stored" amortizes each K/V 32-byte parent
index row over four loops; "read" counts that full row for the current loop.
These are unique logical stream bytes, excluding HP, pointer metadata,
codebook gathers, cache-sector amplification and redundant instruction loads.

| Format | K stored | V stored | K+V stored | K+V current-loop read | Read change vs K4/V4 |
|---|---:|---:|---:|---:|---:|
| Original VQ | 8 B | 8 B | 16 B | 64 B | -69.23% |
| K4/V4 G32 | 80 B | 80 B | 160 B | 208 B | baseline |
| K4/V2 G32 | 80 B | 48 B | 128 B | 176 B | -15.38% |
| K4/V2 G16 | 80 B | 56 B | 136 B | 184 B | -11.54% |
| K4/V3 G32 | 80 B | 64 B | 144 B | 192 B | -7.69% |

K is always `8 shared-parent + 64 residual + 8 scale` stored bytes. V2 G32
is `8+32+8`, V2 G16 `8+32+16`, V3 G32 `8+48+8`. The corresponding V-only
current-loop streams are 72, 80 and 88 B, versus current V's104 B. K4/V2 G32
still reads 2.75 times the original VQ K/V index stream; this does not imply
2.75 times the total memory traffic or latency.

Per page8/head/slot, V residual/scales occupy 256+64 B for V2 G32,
256+128 B for V2 G16 and 384+64 B for V3 G32, versus current512+64 B.
K remains512+64 B. Each K/V parent page is256 B per base layer, shared by four
slots; combined amortized page storage is1280 B for current K4/V4,1024 B for
V2 G32,1088 B for V2 G16 and1152 B for V3 G32.

Across192 slots and8 local heads, savings per logical coded token/rank are
49,152 B,36,864 B and24,576 B respectively. The192 MiB/rank BF16 decode tables
remain unchanged; there is no expanded table or added LUT. Actual allocation
also includes reserved pages, HP capacity, encoder tables and allocator
rounding. Service memory accounting must use independent K and V sizes.

## Page8/head-major layout and PV16 decoding

The existing page-head physical row formula is retained:

```text
row = ((loc >> 3) * H + head) * 8 + (loc & 7)
parent byte = VI[row * 32 + channel / 4]
slot is selected by the wrapper before passing VR and VS pointers
```

Conceptually a per-slot buffer is `[page,H,token8,payload]`, though the
existing Python allocation exposes an equivalent flattened shape. Do not
apply token-major addressing to a buffer already packed into this layout.
Base-layer parent buffers and loop/layer residual buffers retain their
different slot mappings.

### V2, both scale-group choices

Allocate `VR[slot,page,H,token8,32]` uint8. For channel `d`, set its two low
two's-complement bits at byte`d/4`, shift`2*(d%4)`; all four codes in a byte
belong to the same token. For PV16 lane group `g16 in [0,7]`, read one naturally
aligned uint32 at `VR + row*32 + g16*4`.

```cpp
unsigned packed = __ldg((const unsigned*)(VR + row*32 + g16*4));
unsigned parent4 = __ldg((const unsigned*)(VI + row*32 + g16*4));
float scale = __half2float(__ldg(VS + row*scale_count + scale_group));
// scale_count=4, scale_group=g16/2 for G32
// scale_count=8, scale_group=g16   for G16
for (int g=0; g<4; ++g) {                 // unrolled, existing order
    int parent = (parent4 >> (8*g)) & 255;
    // Existing aligned uint2 gather of four BF16 parent components.
    for (int j=0; j<4; ++j) {
        int i = 4*g+j;
        int r = (int)(packed << (30-2*i)) >> 30;
        float value = fmaf(scale, (float)r, center[j]);
        acc[i] = fmaf(p, bf(value), acc[i]);
    }
}
```

This uses one residual load per PV16 lane instead of current uint2; scale,
parent gathers, per-element conversion/FMA/BF16 rounding and PV operations
remain. Compiler output may choose different bit instructions; inspect the
actual SASS rather than declaring fewer instructions from source spelling.
Decode reserved -2 consistently for a complete bit-pattern test, but require
the encoder never emits it on valid data. Dummy pages use code0 and tiny scale.

### V3, equivalent two-plane pack

Allocate `VR[...,48]` uint8, preserving48 B/token. Store all low two bits in
the first32 B exactly as V2; store all sign bits in the next16 B, one bit per
channel. This changes only serialization of C04's signed3-bit codes.

For a PV16 lane, load:

```cpp
unsigned low = __ldg((const unsigned*)(VR + row*48 + g16*4));
unsigned high = __ldg((const uint16_t*)(VR + row*48 + 32 + g16*2));
int r = ((low >> (2*i)) & 3) - 4*((high >> i) & 1);  // i=0..15
```

The32-bit load is4-byte aligned and the16-bit load2-byte aligned for every
row and lane. A naive six-byte AoS tile with a32-bit load at`row*48+g16*6`
would be misaligned for odd`g16`; do not use it. A uint64 load at that address
would additionally overread a row at the last tile.

Both planes remain in the same page/head/token block. Four adjacent token
rows occupy192 B, but two load instructions can request overlapping cache
sectors;6 B/logical lane does not guarantee six-eighths of current PV load
cost. The sign extraction/additional arithmetic may cost more than ordinary
3-bit sign extension. Native tests compare this pack with C04's continuous
3-bit serializer, then compare decoded values and final native attention.
Do not silently change C04 scale selection or quantized codes.

## Encoder, readers and eventual integration scope

The first task-local prototype should consume frozen C04 codes/scales, use an
independent packer and make the new layout inspectable. Native PyTorch decode
is an oracle/setup action, not part of timed fused attention. Later implement
the production-style encoder directly into its final page layout; runtime
repacking would add an unaccounted kernel and buffer.

The existing Triton encoder in
`python/sglang/kernels/ops/loopvq/residual_encode.py` owns one
token/head/scale-group/loop per program. Generalize only the V specialization:
G32 still has four groups, G16 has eight. Each program loads the same BF16
centers, applies the frozen scale formula and writes disjoint output bytes.
For V3 G32, one group emits8 low-plane bytes and4 high-plane bytes; G16 V2
emits4 bytes and one scale. Keep finite checks, nearest-even division/rounding,
write ordering and HP-flush validity masks. Root should measure both prefill
encoding and each eight-token decode flush, not only reader replay.

For an eventual service patch, the necessary sites include:

- `loopvq_pool.py` allocation, dummy initialization, both prefill and flush
  encoder calls, and `get_kv_size_bytes`. It currently clones K residual/scales
  for V and adds the K extra size to both reported sides; these assumptions
  must be removed for asymmetric formats.
- The memory planner (`srt/model_executor/pool_configurator.py`),
  `srt/mem_cache/kv_cache_configurator.py`, `srt/arg_groups/kv_cache_hook.py`
  and `srt/arg_groups/fields/model.py` currently interpret one
  `residual_bits=4` flag as both K and V. Introduce an explicit versioned
  K/V codec contract; do not pretend a V2 buffer is the current INT4 format.
- `ResidualAttention`, the payload source and **all reachable fallback
  readers** must recognize the new V layout. B1, B2 and B32/64 can take generic
  or grouped readers with hardcoded V row64/scale4 addressing. Merely swapping
  `payload.prepare` while retaining those paths is wrong and may read out of
  bounds. The initial isolated prototype must explicitly reject unsupported
  dispatch; a full-service candidate cannot bypass this work.
- Training's residual reconstruction and exported metadata need the same V
  codec if later fine-tuning is performed. An offline frozen-parent quality
  screen requires no retraining; claiming trained model quality would require
  the complete independent model evaluation.

Do not change external baseline evaluators, the original VQ bundle, prompt
selection, HP budget or total-token limits to obtain a passing comparison.

## Combining with F02 and F05

Use F02 consume256 as the attribution parent:256 physical threads,512 logical
reduction lanes, the same floating-point summation tree, policy capacity324,
actual occupancy reported independently. Replace only `pv16` V residual load,
unpack and scale addressing; leave `pair8_dot` K logic intact. For K4 candidates,
QK scores, softmax and partial LSE must be bitwise equal to F02 current INT4
on identical input K and Q. PV partials and final output naturally differ from
INT4; compare them to an independent oracle for the **same new codec**.

After this passes, derive the same PV change from F05 `loc_only` to determine
whether its shared location prepass gain composes. Keep both paired controls:
F02 INT4 versus F02 new codec, and F05 LOC-only INT4 versus F05 new codec.
Do not select F05 `combined` or `qk_unroll2`, which regressed. Give every codec,
layout and parent variant a distinct extension key/module name. Do not reuse
the old hook's fixed name/capacity receipt as proof of a different codec.

## Measurement, SASS review and decision

Before GPU use, exhaustively verify signed2-bit byte patterns, signed3-bit
code-to-plane roundtrips, group/row/page offsets, natural alignment and no
overread. Verify old K packed bytes/scales and K reconstruction unchanged.
Use mixed HP/coded, empty, short, uneven, page-boundary,32K/40K, int32/int64 LOC
and graph-padding cases supported by the new reader. Full service additionally
needs the lifecycle, wide-batch and memory-safety checks for the new fallback
paths. Match native and fused output under the existing oracle tolerance;
retain exactness checks where the reduction contract permits them.

Report actual compiled registers, stack/local memory, resident capacity and
SASS load widths, I2F/bit operations and spills. In particular, check whether
V3's extra load and sign assembly increases registers, whether G16 scale
addresses spill or lengthen live ranges, and whether F05 scratch reduces
occupancy. These static observations cannot identify dynamic bandwidth or
stall fractions. NCU counter access has failed with`ERR_NVGPUCTRPERM`; no
hardware-counter result is assumed. F07's perturbed CTA residence intervals
can guide where to look, but they are not additive device latency or a speed
prediction for this codec.

The timed comparison uses the same GPU and isolated frozen source, captured
requests, book hashes, B/N/loop/LOC variants, graph warmup and rotating/reversed
paired order. Preserve raw samples and repeat the winning result independently.
Quantization/packing and JIT are excluded only from isolated reader timing;
full service must include the actual encoder/flush path. At B16/N2K, recent
HP still contributes unchanged work, and codebook gathers/parent metadata,
QK/RoPE/softmax/merge remain unchanged, limiting the end-to-end benefit.

For latency the target is`T_new/T_original - 1 <= 0.03`; for throughput it is
`1 - tokens_s_new/tokens_s_original <= 0.03`. They are separate measurements.
No automatic promotion follows A alone, B alone, or byte savings. If A passes
and B fails, report both exact quality ratios alongside measured speed. If
speed misses3%, report an incomplete target and retain the evidence instead
of presenting the format as a guaranteed solution.

Local design validation: a standard-library script checked all256 packed INT2
byte patterns, all8 signed3-bit patterns at each of128 channel positions
against the two-plane decode, page/head/row alignment and bounds, G16/G32 scale
indices, and every byte total above. These are arithmetic/layout checks, not
a CUDA implementation, runtime correctness result or performance measurement.
