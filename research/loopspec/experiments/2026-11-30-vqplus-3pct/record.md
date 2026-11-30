# Experiment ledger

New user-authorized budgets: F01–F20 fixed-format implementation/validation; C01–C20 codesign reasoning. Prior task used R1–R20 and is not reset or concealed.

## F01/20 — preserve logical topology on256physical threads (pre-edit plan)

1. Purpose: test whether smaller physical CTA reduces scheduling/resource cost without changing the numerics that rejected R19/R20.
2. Steps: derive task-local candidate from current accepted payload; preserve split policy and512logical softmax/PV topology; pair with current control and independent materialized FP32 oracle; inspect resources and timing.
3. Scope: new task-local topology_source.py and fixed_probe.py only. No encoder/storage/production default change.
4. Success: output/LSE independent checks pass; bitwise control partials/LSE/output match for same geometry policy; representative kernel gain exceeds paired noise. Ultimate3% goal remains three-arm kernel/service validation.
5. Risks: virtual warp loops may serialize too much, query registers remain expensive, compiler may reorder exact math, shared-memory lifetime or synchronization bugs. Preserve __fmad=false and explicit reconstructionFMA.
6. Validation: local syntax/source-transformation checks, then A10SM80 matched CUDA13 environment, snapshot hashes, fourloops B16/N2048, expanded B/N/int32/int64 if positive. Thirty paired graph samples of32launches, no profiler in timing. Follow boundary/memcheck/fullservice only after screening. Actual commands/results will be appended.

Status: planned, GPU not run.

F01 execution: source4967d1970 (contains unrelated, disabled SpecVQ commits preceding this task; residual reader/encoder unchanged from e53118d1c). Remote frozen worktree `/homes/ruoxi07/repo/sglang-vq3-f01` avoids concurrent main-checkout updates. Initial snapshot/original-book pairing rejected by hash assertion before compilation; actual manifest book is `/homes/ruoxi07/experiments/loopvq/2026-11-26-residual/artifacts/residual-ft`. Wrong-input log retained. GPU0/1 became occupied by another task; selectedGPU2 after resource check. Command: `CUDA_VISIBLE_DEVICES=2 "$LOOPVQ_PYTHON" -u "$VQ3_TASK/fixed_probe.py" --snapshot "$VQ3_SNAPSHOT" --book "$VQ3_BOOK" --output "$VQ3_RUN/f01-b16-2k.json" --batches16` (actual shell used separate `--batches 16 --loops 0 1 2 3 --threads 256 128`). RUN `/homes/ruoxi07/experiments/loopvq/2026-11-30-vqplus-3pct`, task-owned extension cache; background wrapper3520484. Compilation pending, no performance result yet.

## F02/20 — immediate pair reconstruction/consumption and complete baseline measurement (pre-edit)

1. Purpose: remove unnecessary live low/high arrays without changing reconstruction/RoPE/dot expression, and establish the user-requested originalVQ comparator.
2. Steps: independent task-local pair8_dot helper consumes each j immediately; test512physical and, ifF01 qualifies,256physical preserving512logical topology. Extend replay harness to select candidates and time originalVQ separately from native dense controls. Add a service runner that sequentially runs unchanged baseline VQ+, originalVQ andBF16 on the same GPU pair, with full existing evaluator semantics.
3. Scope: new consume_source.py, service_baselines.py; extend task-local fixed_probe.py only. No production default/encoder/storage changes. Six-partC01 plan and offline codec script belong to independent codesign budget.
4. Success: existing oracle and exact-control gates for fixed codec; paired latency gain beyond noise. Three-arm baseline includes exactbook identities, same resource limits and raw SSE/Graph evidence; no claim that different codebooks yield identical outputs.
5. Risks: compiler may already fuse lifetimes; earlier rope loading may increase registers; originalVQ has a distinct rounding contract, so use existing official verification and distinguish quality from speed. Service startup may expose environment issues; do not bypass version checks.
6. Validation: syntax/source audit then A10GPU2 same replay asF01; service on an independently verified freeGPU pair, sequential arms and at least3unprofiled timings, N2048/B16/O128 first plus lifecycle. Do not time while other task-owned profiling/measurement jobs run on those GPUs; record all PIDs, commands and cleanup. Frozen candidate worktree for execution.
