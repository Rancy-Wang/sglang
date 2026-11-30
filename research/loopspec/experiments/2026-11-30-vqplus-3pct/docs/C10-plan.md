# C10: table-address working-set stress

Status: root authorized implementation before editing. Codesign round C10/20;
this does not consume fixed-format round F20. No C10 GPU measurement yet.

## 1. Purpose and evidence

C08 monitored repeat2 measured 102.0736us/attention for four-loop consume256
versus 102.3856us for actual original VQ. Its selected 32-byte table-address
sectors total only about 5.4MiB, despite 64MiB of allocated four-loop tables.
That warm result cannot establish performance across the model's 48 core
layers. Test this uncertainty without changing tables, encoding, kernels or
quality criteria. Address-sector counts are not hardware cache counters.

## 2. Concrete method

Clone the exact layer23 K/V tables into 48 independent CUDA allocations per
loop, for every arm: current INT4, actual original VQ, C08 consume256 and
optional C09 compact uint16. Keep every allocation alive simultaneously.
Verify bit identity and unique, nonoverlapping byte-address ranges. Execute
loop0/core0..47, then loop1/core0..47, through loop3, matching `OuroModel`
`forward`/`advance_loop` order in `srt/models/ouro.py`. Reuse each loop's Q,
KV/HP payload, pointers and scratch across core replicas. Thus this is
**table-only 48-layer address pressure**, not 48-layer data or model accuracy.

Warm control calls core0 for loop0..3. Stress calls all192 addresses in model
order. Both use unchanged `diagnose_paged.paired(..., repeats, inner=1)`;
its ten timed graph replays and rotating/reversed arm order are retained.
Report raw sequence samples and medians, normalized by4 or192 respectively.
No eviction kernel is used, and every attention in each sequence is timed.

## 3. Scope

Only add `cache_stress_probe.py` and this plan. Import the existing C06
selection, C08/C09 conversion/footprint, independent materialization oracle
and paired evaluator without edits. C09 is opt-in with `--include-c09`; a
requested C09 failure aborts rather than silently dropping that arm.

The original-VQ direct wrapper copies the existing `OfficialAttention.forward`
quant/HP/reduce sequence with FP16 tables and all60 partial slots. Refresh
metadata once before both protocols and bind slot23+48*loop payloads without
triggering slot0's refresh. Validate its output and valid partial/LSE cells
against the existing official wrapper. This retains C08's explicit exclusion
of once-per-model-forward metadata refresh; it is not service timing.

## 4. Success and interpretation

All4 loops must pass existing oracle tolerances; C08/C09 must reproduce C06
held-out packed hashes. C09 must be bit-exact to C08 output/partial/LSE.
Each arm's core0 and core47 reader must be bit-exact, with original unused
partial cells compared only where finite LSE makes them semantically live.
All cloned table words must match, including signed zeros. Report unchanged
held-out quality A (closer to BF16 than original VQ) and B (no worse than
current INT4) separately; no retraining or revised acceptance threshold.

The ≤3% reader target is assessed separately in warm and stress data. A warm
pass with a stress failure rejects a general full-table-working-set speed
claim. Even both passing would require actual full-model quality, encoder,
memory planner and service integration before deployment claims.

## 5. Resources and risks

48 replicas allocate C08 3GiB, current and original 192MiB each, and optional
C09 396MiB. Record actual table bytes, all table addresses, allocator peak and
process GPU-memory samples; hard-fail above16GiB. Cap the PyTorch allocator at
14GiB to leave space for CUDA modules/context/graphs. Reused KV/HP and absence
of MLP/weights underestimate full-model cache pressure. Repeated identical
table values preserve the layer23 quality fixture but do not simulate real
layer-specific centroid distributions. Decode-only table replicas omit the
encoder remapping memory cost. Source/cubin compiler caching is untimed setup.

## 6. Validation and command

CPU: AST/compile check, static wrapper/argument review,192-entry execution
order and normalization checks. Cross-review closure lifetimes, pointer
uniqueness, table head/group shape, original metadata scope and memory cap.
Root runs GPU after normal ownership checks in the existing frozen environment:

```sh
python "$TASK/cache_stress_probe.py" --snapshot "$SNAPSHOT" \
  --book "$BOOK" --original-book "$ORIGINAL_BOOK" \
  --tables "$C06_TABLES" --quality-json "$C06_JSON" \
  --include-c09 --repeats 30 --wall-seconds 2400 \
  --output "$RUN/c10-table-address-stress.json"
```

The variables are existing task artifact paths resolved by root, not new
artifacts or guessed host paths. Persist provenance and partial failures; do
not overwrite an existing output. GPU success/latency remain unmeasured until
the JSON completes and ownership monitoring confirms uncontested execution.

Local pre-GPU checks completed: Python AST/bytecode compilation; all768
arm/loop/core closures executed against recording stubs retain the intended
Q, K/V table and payload identities; loop-boundary order and192-entry count;
the sole evaluator call has literal `inner=1`; independent byte totals match
3GiB/192MiB/192MiB/396MiB. Read-only cross-review found no blocking issue in
the official wrapper, invalid-partial mask, C09 mapping, clone lifetime,
memory controls or normalization. No CUDA execution was performed locally.
