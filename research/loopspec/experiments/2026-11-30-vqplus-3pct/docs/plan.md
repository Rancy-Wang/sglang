# Executable plan

## Goal / contract

Implementation is authorized. Fixed-format budget F01–F20; codesign C01–C20. Stop early on verified success or after the relevant limit. Current baseline e53118d1c; historical R13 remains a separate provenance anchor. Task workspace is this directory; target files are under `python/sglang/kernels/ops/loopvq/` and serving backend/pool callers. Initial selected machine A10 (A100-SXM4-80GB, SM80), reached through the persistent X5 connection; recheck resources before running. Do not extrapolate historical A800 timing to A100.

The user explicitly confirmed original VQ (without residuals) as the acceptance comparator. Collect BF16 as a second comparator because it is the source of the historical 11.4%. Report both latency ratio and throughput deficit; do not treat them as identical. Proposed stringent kernel acceptance: candidate/original-VQ median latency <=1.03 on matched representative shapes. Service acceptance: candidate throughput >=0.97*comparator on B16/N2048/O128, with B1/4/16/32/64 short/long/uneven checks reported, no concealment of regressions. BF16 remains an auxiliary reference, not a replacement success criterion.

Preserve API, supported lengths through40960, page layout, encoder, residual storage/recovery, checkpoint, R4, TP2, graph behavior and existing correctness tolerances. Independent output atol .002/rtol .01 and LSE atol/rtol2e-5; full-model same-format greedy/lifecycle is mandatory. Codesign has a separate trained-format contract and cannot be passed off as fixed-format optimization.

## Ordered experiments

1. Freeze source identity, instructions, actual GPU/environment, snapshot and codebook hashes. Inspect original VQ caller/dispatch and existing benchmark. Reproduce current payload/BF16 and codebook-only VQ using the same inputs, GPU, timing method, warmup and replay scope. Keep compression quality separate from kernel correctness. Artifacts: environment and three-arm raw timing JSON.
2. F01: new task-local `topology_source.py` plus `fixed_probe.py`; derive source from accepted payload, use256 physical threads and16 logical warps. Preserve per-thread softmax token stride512, per-logical-warp PV token stride64, warp shuffle and w0..15 final sum; QK per-token dot tree unchanged. Existing production files remain controls. Test all four loops, B16/N2048 first; then B4/8/16, N1024/4096/8192, int32/int64, tails/empty/uneven/Graph as applicable. Bitwise compare output, partials and LSE to control; additionally compare unchanged FP32 oracle. Paired CUDA graph timing, 30 repetitions x32 launches, compilation excluded. Artifacts: raw JSON, compiler resources, source SHA. Reject any oracle failure; investigate any bitwise mismatch before integration; reject non-improvement.
3. If evidence supports it, F02+: immediate decode/RoPE/dot consumption, then shallow metadata prefetch, then only justified geometry/launch specializations. Write a six-part plan and advance the counter **before** every modified candidate/harness validation. Do not repeat failed historical shared-table, broad unroll or bit-construction changes without new evidence.
4. Promote only an independently correct winner to an explicit experimental dispatch; run existing page/boundary tests, memcheck, full-service lifecycle and wide greedy against frozen current baseline. Preserve existing fallback for unvalidated regimes. Reproduce matched unprofiled service timing with >=3 samples, same GPU/model/codebook/flags/token budget, and inspect noise. Do not derive accepted speed from profiler timings.
5. Codesign: two reviewers inspect training codec and kernel together, exchange falsifiable objections, compare conditional residual codebooks/RVQ, scalar low-bit variants, sparse corrections and pre/post-RoPE alternatives. Specify exact K/V layout, effective bits including metadata and tables, training loss, online encoding, kernel path, backward compatibility, held-out accuracy criteria and speed tests. Up to20 reasoning rounds, record which are source analysis versus real experiments. No unmeasured candidate is labeled faster or guaranteed more accurate.
6. Retain only validated changes. Save complete results with unknowns, failed candidates and reproducible commands. No formal `loopspec` promotion. Experimental source sync follows target repository's already-authorized local commit -> loopspec-test push -> remote pull workflow; preserve unrelated files and concurrent work.

## Commands and evidence

Existing root: `/Users/x.puppet/Desktop/Undergraduate/Project/LoopSpec/sglang`; remote `/homes/ruoxi07/repo/sglang-vqplus-kernel`. Existing environment loader: `research/loopspec/experiments/2026-11-23-loopvq-reproduction/a10_target_env.sh`, with CC/CXX gcc-13/g++-13. Existing frozen-format oracle/harness: `2026-11-26-vqplus-residual/diagnose_paged.py`, `check_paged.py`; isolation/bootstrap: `2026-11-27-residualquant-profile/run_isolated.py`. Snapshot root `/homes/ruoxi07/experiments/loopvq/2026-11-26-vqpage/a12-inputs-2k` is visible on shared storage; validate manifests before use. New task script CLI and full run commands will be recorded in record.md before execution; no uncreated command is claimed run.

## Acceptance / rejection

Correctness precedes performance. Preserve trained format and original supported cases. A favorable isolated kernel is not service success. Same candidate must pass full-model greedy, supported boundary/Graph and memory checks. Report variation and all workload ratios, including failures. Stop fixed-format modifications at F20 if unmet and report failure; do not relax correctness or relabel the comparator to reach3%. Codesign deliverable may be a concrete provisional recommendation with exact validation blockers; data-free reasoning cannot certify BF16-like model accuracy.

## Execution closure

F01–F20 and C01–C11 are complete. Fixed-format qualified service meets3%; principal attention operator does not. C08 is the measured new-format recommendation for a subsequent complete-model experiment, with INT4-fidelity and deployment limits explicit. See [final report](report.md) and [final summary](../evidence/final-summary.json) for all completed outcomes, failed hypotheses, validation and the recommended first follow-up. No fixed-format round21 or production-default promotion was performed.

## Newly authorized continuation

The user now authorizes F21–F30, target1%; [continuation-1pct-plan.md](continuation-1pct-plan.md) is the active executable plan. Prior results and scope stay historical. Continue fixed-format work first, then explain C08 in detail.
