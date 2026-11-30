# C08: measured reader for C06 precomposed parent/child tables

Pre-edit six-part plan. Root explicitly authorized implementation after C05's
lower-bit V reader gave no useful speed improvement. C06 passes the original-
VQ output-error proxy A and fails current-INT4 retention B; C08 does not retrain
or reinterpret that codec. No production integration is authorized here.

1. **Purpose.** Determine whether replacing residual extraction, scale loads
   and FP32 reconstruction with one precomposed BF16 vector lookup per group4
   gives a measured precision/speed tradeoff under A. Compare both hot-slot and
   four-loop rotating replay against actual original VQ, current INT4 and F12.
2. **Steps.** Reuse the hash-verified completed C06 `.tables.pt` artifact and
   its quality JSON, exact original/residual books and snapshot. Do not fit new
   tables. Encode all16 real requests with C06's fixed K16x16 served selector
   and V16 selector; independently pack/reconstruct children. Check that held-
   out requests8–15 reproduce C06 child-byte hashes. Derive two task readers
   from F02consume256 and F05LOC-only: parent remains shared UINT8, child stores
   two group codes/byte, combined index is `(parent<<4)|child`. Use BF16x4
   global table loads, table stride32*4096*4 per head. K retains FP32 RoPE then
   BF16 and the original ordered dot; V is already BF16. Preserve HP, logical
   partitions, softmax and final reduction. Retain the16-tensor experimental
   ABI with unused scale inputs explicitly documented.
3. **Scope.** New `conditional_source.py` and `conditional_kernel_probe.py`
   only, plus this plan/analysis. B16/N2048/H8/D128/page2 is explicitly guarded.
   Direct extension calls avoid presenting the child codec as INT4 production
   pool support. Reuse C06 helpers and C05 partition/oracle helpers read-only.
   No production reader, encoder, fallback, memory planner, model or evaluator
   changes. Root owns commit/sync and GPU execution.
4. **Success/decision.** Require artifact/input/book/helper hashes, exact
   nibble/combined lookup/page-layout checks, unchanged HP, reproduced C06 held-
   out bytes, and independent materialized output/partition/LSE oracle checks
   at the established tolerances. Current/F02/F05/F12 INT4 controls remain
   bit-exact to current. New-format correctness uses its own codec oracle,
   never current INT4 output equality. Pair all arms on the same GPU and
   report overhead versus actual original VQ separately from parent speedup.
   A reader result within3% is not full-service or B acceptance.
5. **Risks.** Tables occupy16MiB per active slot and64MiB for all four loops;
   full deployment would allocate3GiB/rank. The actual touched working set can
   be much smaller because parents are concentrated. Record observed unique
   BF16x4 entries and32-byte sectors; these are address-footprint counts, not
   NCU traffic or miss rates. Child-code selection/packing is untimed setup,
   and its cost must be included before service deployment. Global table
   dependent loads may be slower despite fewer arithmetic instructions.
   Original VQ arithmetic is distinct; no bitwise cross-codec claim is made.
6. **Validation.** Local syntax, generated-source inverse audit, nibble/index
   address proofs and independent review precede a free A100 launch. For each
   of four loops run correctness and30 paired rotating/reversed graph samples
   with32 launches per graph. Then replay each arm's fixed loop0→1→2→3 sequence
   as a separate paired experiment, normalizing sequence time by4 and retaining
   raw sequence samples. All four distinct table allocations stay resident;
   no artificial random parents or cache-flush time is inserted. Record source
   hashes, actual capacities, table footprints, encoding/setup cost, peak
   memory, raw timings and failures. CLI includes `--snapshot`, `--book`,
   `--original-book`, `--tables`, `--quality-json`, `--output`, `--layer`,
   `--repeats`, `--loc-bits`; the selected layer/inputs must match C06.

Root may continue fixed-format service work independently. Failure or a quality
tradeoff is retained as evidence; no automatic production promotion follows.

## Pre-GPU checks and execution interface

Both new Python files pass syntax compilation. With CUDA modules mocked only
for source generation, reversing the declared replacements restores each
F02/F05 parent byte-for-byte, including unchanged HP, split and reduction code.
Both32K and40K sources generate successfully, although only N2048 is accepted
by this task reader. Exhaustive local checks cover131072 group/parent/child
combined addresses, all256 child bytes and parities, and all65536 PV child
words. These are source/bit checks, not a CUDA compilation or GPU result.

The current C06 helper SHA256 matches its completed quality JSON:
`a2e7b9b280d1a896f05aa68109ec44df689dea04b53dfc698a897548566ca0f2`.
The table artifact is required to match
`94df6794bd791c6606b99540aada5fb55fe7677933eda1ccce6094880cb612df`.
The CLI additionally checks exact input/book provenance and reproduces the
eight held-out child-code hashes before recording timing.

From the root-managed frozen SGLang checkout and activated existing GPU env:

```sh
CUDA_VISIBLE_DEVICES=<free GPU> python \
  research/loopspec/experiments/2026-11-30-vqplus-3pct/conditional_kernel_probe.py \
  --snapshot /homes/ruoxi07/experiments/loopvq/2026-11-26-vqpage/a12-inputs-2k \
  --book /homes/ruoxi07/experiments/loopvq/2026-11-26-residual/artifacts/residual-ft \
  --original-book /homes/ruoxi07/experiments/loopvq/2026-11-23-reproduction/artifacts/ouro_2p6b_think_loopvq8b_g16_lvgqe2e \
  --tables /homes/ruoxi07/experiments/loopvq/2026-11-30-vqplus-3pct/c06-conditional-layer23.tables.pt \
  --quality-json /homes/ruoxi07/experiments/loopvq/2026-11-30-vqplus-3pct/c06-conditional-layer23.json \
  --output /homes/ruoxi07/experiments/loopvq/2026-11-30-vqplus-3pct/c08-conditional-kernel.json \
  --layer 23 --repeats 30 --loc-bits 64 --wall-seconds 1800
```

The two extension parents are always measured together. Exports are
`conditional_source.source_for(parent)` and
`prepare(device, parent, max_context_len=32768) -> (extension, actual_capacity)`.
The reader retains logical policy capacity324; the actual capacity is reported
separately. The script fails rather than overwrite existing evidence.

Independent read-only review by `codesign_kernel` passed with no blocker:
table/head strides, child addresses/alignment, unchanged HP, closure lifetime,
all-four-loop table residency, C06 provenance/held-out byte reproduction and
teacher arithmetic were checked. No CUDA compilation or GPU run has been
performed by this subagent; root executes the reviewed version.
