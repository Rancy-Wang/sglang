# C05 kernel-only prototype: fixed K4 and lower-bit V

Pre-edit plan, 2026-11-30. Root authorized this isolated prototype after C04.
C04's candidates all pass A (closer to BF16 than actual original VQ output)
and fail B (retain current INT4 quality). K4/V2 G32 has 4.13–6.10 times current
INT4 output error; K4/V3 G32 has 1.56–1.87 times. Neither has measured speed.

1. **Purpose:** measure whether reduced V bytes improve the fused reader while
   retaining exactly current K4, QK, softmax and the reduction topology. Report
   the quality tradeoff without treating A as retention of INT4 accuracy.
2. **Steps:** add `lowbit_source.py`, deriving from F05 LOC-only by default
   (an explicit F02 consume256 parent is also available). Predeclare v2g32,
   v2g16 and v3g32. V2 PV16 reads one aligned uint32, sign-extends16 two-bit
   codes and uses scale index row*4+group16/2 or row*8+group16. V3 preserves
   C04's continuous little-endian3-bit stream: three aligned uint16 loads per
   six-byte PV16 tile, assembled into four12-bit groups with32-bit arithmetic.
   No bit-plane transformation, new quantizer or residual LUT is introduced.
3. **Scope:** only the two new task-local files `lowbit_source.py` and
   `lowbit_kernel_probe.py`, plus this plan. The probe uses current snapshot,
   original/residual bundles, independent C04 quantize/pack and explicit
   page8 conversion. A direct extension launch and existing split reducer
   avoid presenting mixed K4/V2 or K4/V3 as production `residual_bits=4` support.
   Only B16/N2048/H8/D128/four loops are integrated. No production encoder,
   fallback, serving configuration or baseline evaluator changes.
4. **Success:** packed V roundtrip and page-layout roundtrip; unchanged K
   inputs; independent new-V materialized oracle within current tolerances;
   LSE bitwise equal to K4 controls; INT4 controls output/partial/LSE bitwise
   equal. Paired new-codec reader latency must beat its same fixed-format
   parent; the final <=3% versus actual original VQ target is reported
   separately. No quality or full-service acceptance follows reader speed.
5. **Risks:** V3 adds loads/bit assembly, G16 adds scales, generated registers
   may remove traffic benefits. Wider serving shapes still need new-codec
   fallback readers and a real encoder; setup quantization/packing is excluded
   from reader replay and cannot be claimed as free in deployment. Single-layer
   hot graph replay may overstate service gains.
6. **Validation:** source inverse audit proves only PV codec recovery and
   experimental entry guards change; exhaustive2-bit byte and3-bit group
   unpack checks; page8 bounds/alignment. Root runs the frozen A100 snapshot,
   all four loops, int64 LOC by default,30 rotating/reversed graph samples
   with32 launches per graph. Compare current, F02, F05 LOC-only, actual original
   VQ and all three codecs, recording raw timings, actual capacities, source
   hashes, setup cost and oracle diagnostics. Preserve failures. Root owns
   commit/sync/GPU execution; independent review precedes launch.
