# F02 extended validation through an opt-in import hook

This extends validation of the already measured consume256 candidate. It adds
no kernel optimization and does not consume a new optimization round.

1. **Purpose.** Exercise the unchanged F02 extension through production
   dispatch, boundary/Graph checks and full service while retaining a clean
   production source tree and comparable original-VQ/current-VQ+ baselines.
2. **Steps.** Add a task-local `hooks/sitecustomize.py` that activates only for
   `VQ3_FIXED_CANDIDATE=consume256`. Use a standard-library import finder/loader
   to wrap `residual_attention_payload_cuda.prepare` only after that module
   finishes importing. The wrapper calls task-local `consume_source.prepare`
   with256 physical threads, records actual capacity, and returns logical
   capacity324 to preserve the existing R13 policy and guarded dispatch. Do
   not eagerly import torch or SGLang at Python startup. Add optional candidate
   and frozen-reference controls to the existing service launcher.
3. **Scope.** New hook and this plan; extend only task-local
   `service_baselines.py` with `--candidate consume256`, `--reference`,
   `--wide-reference`, and `--wide-greedy`. No production/evaluator/kernel
   edits. Candidate PYTHONPATH/environment applies only to the VQ+ arm and its
   subprocesses. Original VQ/BF16 retain the clean baseline environment.
4. **Success/decision.** Verify the source hashes and explicit hook preparation
   receipts for both TP processes before accepting any candidate service
   results. Preserve all existing model, server, scheduler, graph, token-budget
   and timing flags. Compare lifecycle token IDs to the supplied current-VQ+
   reference using unchanged `check_serving.py`; optional wide tests use
   unchanged `wide_greedy.py` and its supplied reference. Missing/mismatched
   hook receipts fail the candidate run rather than silently benchmarking the
   original implementation. Passing preparation receipts does not replace
   kernel correctness or prove execution counts.
5. **Risks.** Python-spawn children must inherit PYTHONPATH; early imports or
   hook failures could leave the old implementation active. Import recursion
   must be avoided by obtaining the underlying spec from `PathFinder` and
   deferring consume-source imports until `prepare` is called. Actual capacity
   can differ from324; the returned324 is explicitly logical policy capacity,
   never reported as occupancy. Current production guards still restrict
   payload dispatch to its supported SM/head/batch cases. No wider portability
   claim is introduced.
6. **Validation.** Local syntax/AST review and a standard-library synthetic
   import test with fake payload/consume modules verify disabled behavior,
   deferred imports, wrapping, actual/logical-capacity receipts and repeated
   calls without loading torch. Root then runs existing boundary/Graph checks
   before service; lifecycle and optional wide greedy precede timing. Root owns
   commit/sync/GPU execution. Identity JSON records candidate name, hook and
   source hashes, reference paths, hook receipts and which comparison gates
   actually ran. Preserve failures and stop only the launcher's own server.

Boundary harness activation uses `PYTHONPATH=<task>/hooks:<task>:<repo>/python`
and `VQ3_FIXED_CANDIDATE=consume256`; no behavior changes when the variable is
absent. The server launcher supplies these automatically for its selected VQ+
candidate arm. Reference paths are existing artifact directories, not assumed
or generated pass results.

Local validation completed: both Python files compile; launcher `--help`
exposes the four requested options. A temporary fake package verified disabled
behavior, enabled wrapping, module reload and repeated prepare calls. It
confirmed torch was never imported, actual fake capacity648 was logged while
policy capacity324 was returned, and only one preparation receipt was emitted
for repeated identical calls. This checks import mechanics only; no CUDA
extension, production server or GPU correctness test ran locally.
