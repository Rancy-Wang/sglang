# F15: guarded F12 PV service validation

The opt-in `combined_pv_b16` candidate prepares F12 `combined_source.prepare`
with `variant="pv"` and the original payload extension. A task-local proxy
chooses F12 only when the query tensor's static batch dimension is 16; all
other payload calls use the original 512-thread extension. Production dispatch
outside the payload path is unchanged. A padded B16 CUDA graph may contain
9–15 actual requests; this condition deliberately uses the captured tensor
shape rather than copying device lengths to the host.

This is an **N2048 service experiment**, not an approved general B16 default.
F14 measured a short-context regression at B16/N1024: current payload about
75.2 us, consume512 71.9 us, consume256 111 us and F12 PV 97.3 us. B4/B8 also
favored the original 512-thread topology over the 256-thread candidates.
The B16-only condition does not distinguish N1024 from N2048; a B16 call at
short context still uses F12 in this experiment. Receipts explicitly state
`qualified_workload="B16/N2048 measured; short-context performance regression observed"`,
and the service verifier requires this qualification. Do not read device
lengths or add host synchronization to conceal this limitation. Current
validation covers the N2048 service target and numerical gates; any wider
performance policy requires a separately planned experiment.

The hook returns the original **policy capacity 324**, while preparation
receipts report the candidate's measured resident capacity separately. The
service verifier requires candidate capacity 648, `optimized_batches=[16]`,
the `original512` fallback and fallback capacity 324 on the selected A10 GPU
pair. The fallback calls the original `prepare` captured before wrapping, so
it cannot recurse into the hook. Both extensions receive the requested maximum
context length. Candidate imports remain deferred until normal preparation.

Activate boundary/Graph checks with
`VQ3_FIXED_CANDIDATE=combined_pv_b16` and
`PYTHONPATH=<task>/hooks:<task>:<repo>/python`. For the service harness select
`--candidate combined_pv_b16`; the established `consume256` option remains
available. The other service arms receive no candidate environment variable.
The F15 source receipt hashes the hook, combined, metadata, BF16-rounding,
consume, topology, payload and context modules. Missing hashes, mismatches or
fewer than two distinct TP preparation PIDs reject the candidate service run.
Preparation receipts prove installation and preparation, not kernel execution
counts or correctness.

Use the existing boundary/40K/Graph checks and memcheck with the actual
`combined_stage1` kernel filter. Then compare full same-format lifecycle and
wide-greedy token IDs against frozen current-VQ+ references before paired
service timings. Retain the existing model/books, GPU pair, graph sizes,
scheduler limits, lifecycle evaluator, wide evaluator and timing evaluator.
Run at least three matched timing samples against original VQ; the service
criterion is throughput at least 0.97 times original VQ. The kernel-level 3%
criterion remains a separate gate. A preparation-only pass cannot promote
this candidate to production.

Local validation uses only the Python standard library and temporary fake
payload/candidate modules: disabled startup, deferred imports, original
prepare closure, B16/B8 dispatch, 32K/40K forwarding, repeated preparation,
module reload, source hashes and dual-TP receipt rejection. CUDA compilation,
GPU correctness and service performance must be recorded separately after
remote execution.

Local checks completed on macOS with `python3`: both changed Python files
compile, and `service_baselines.py --help` exposes both candidate choices.
Four isolated fake-import subprocesses covered disabled, unknown, consume256
and combined_pv_b16 selection without importing torch. Batches
1/4/8/15/16/17/32 routed correctly at both 32K and 40K; positional/keyword
launch arguments and maximum-context arguments were retained. Repeated
preparation, idempotent patching and module reload passed. Hook and service
hash dictionaries agreed (five entries for consume256, eight for F15).
Valid two-PID receipts passed; nine cases with missing TP receipts, changed
hashes, wrong candidate, wrong capacity, wider optimized batches or wrong
fallback were rejected. A non-324 fallback capacity was also rejected by the
hook. `git diff --check` passed. These are import/dispatch checks only; no
CUDA compilation, GPU execution, token comparison or service timing ran here.
