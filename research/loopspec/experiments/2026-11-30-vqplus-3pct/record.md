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
