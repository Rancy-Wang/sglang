# LCS / LCSH native SGLang engineering

## Identity and authorization

- Branch: loopspec-test; baseline: f5f32f281f5322b793d1e09179433ec165f50d43.
- Scope: user-requested next-stage production engineering, not the completed standalone benchmark.
- Prior implementation history: 2026-12-01-lcsv2-bf16 (31 numbered candidates and subsequent recorded validation). Its relaxed 1-ULP criterion does not satisfy this task's strict greedy token criterion.
- Current-stage candidate: E1, naming and mechanical module consolidation. User explicitly waived iteration-budget restriction in this conversation; preserve historical counts.
- User authorizes local implementation, loopspec-test commits/push and A12 synchronization/testing. No formal-branch promotion.
- Target: A12, explicitly selected by user, via existing X5 persistent session 55991 and A12 session 4900. Target checkout /homes/ruoxi07/repo/sglang-lcsv2-bf16; Python /homes/ruoxi07/anaconda3/envs/sglang/bin/python3. These paths/environment remain to be verified for this task.
- Remote preflight attempts, including after renewed user authorization, rejected by tool policy: write_stdin requires approval while AskForApproval is Never. No GPU command executed and no GPU acquired.
- Preserve unrelated untracked research evidence. Existing remote experiments, SpecForge and LoopCache-official are read-only.

## Six-part implementation plan

1. Purpose: expose canonical LCS, consolidate the existing native prototype, then implement exact multi-model CDB and conditional DFlash hybrid.
2. Steps: mechanical naming/module migration; model/KV policy and CDB ownership integration; strict LCS GPU gate; only then LCSH checkpoint/taps/context/tail integration and validation.
3. Scope: speculative/lcs_worker.py, lcs_info.py, lcs_utils.py; registry, argument and recurrent dispatch call sites; existing common kernels and CDB/DFlash components. No new hybrid file family. Do not change target depth or target KV semantics to save memory.
4. Acceptance: exact greedy token IDs and stop positions against paired full-depth AR; sampling distribution tests; single/multiple/dynamically arriving, exiting and retracted requests; graph/eager ownership correctness; three-model same-GPU throughput/acceptance/memory results. No claimed optimal KV strategy without measurements.
5. Risks: existing Ouro prototype hardcodes four ticks and 48 layers; historical logits are not bit-exact; R32 input injection and KV geometry differ; target/draft ownership, graph padding and async lifetimes; standalone DFlash checkpoint compatibility. Draft-only approximate KV policies must not contaminate target.
6. Validation: E1 AST comparison of moved function/class bodies and syntax; registration/alias behavior and reserved plugin names; existing oracle import updates. Then A12 preflight (GPU 0 MiB, CPU/swap/ports/processes), git SHA/import/environment check, Thinking template/token-ID fixture, AR -> LCS correctness -> CDB -> paired performance. LCSH starts only after LCS gates pass. Record prefill/decode/E2E separately; never substitute CPU checks for CUDA tests.

## Initial code audit

- Existing prototype: lcs_v2_worker.py plus lcs_v2/{config,linear,runtime,sampling,__init__}. Core code is ~973 lines, excluding public kernels.
- Existing CycleGraph is Ouro-specific, synchronous, global four-tick; continuous admission at cycle boundaries is not proof of mixed-depth CDB.
- Existing LoopSpec validator rejects non-Ouro models and separate draft checkpoints. It cannot be blindly reused for LCSH.
- Existing request state allocates proposal probabilities even for greedy requests, duplicates embeddings, and has per-cycle host synchronization. Optimize only after ownership and strict baseline validation.
- Historical BF16 target-vs-AR argmax differences must be resolved under this task's new criterion; do not silently use historical tolerance.

## E1 candidate

- Pure move: worker -> lcs_worker; RequestBank/CycleGraph/Context -> lcs_info; validation/linear/sampling -> lcs_utils. Keep existing kernel namespaces and math.
- Canonical enum LCS with LCS_V2 compatibility alias; canonicalize CLI alias before downstream validation; reserve both names against plugins; canonical predicate is_lcs with legacy is_lcs_v2 forwarding.
- Do not register LCSH yet: user explicitly requires validated LCS first.
- Validation status: pending. GPU validation blocked by execution policy, not algorithm evidence.

## User supplement: mandatory quality / efficiency gates

- Quality: AR vs LCS / LCSH(DFlash) / LCSH(DSpark), single request, static concurrent batch and mixed-depth CDB. Record every parity outcome, complete prompt/token IDs and stop settings. Greedy requires exact equality; sampling requires distribution/perplexity evidence, not same-seed sequence equality. Historical tolerance is not approval for this task.
- Efficiency: same-hardware isolated processes, prefill/decode/E2E timing, actual output count, gamma/tau definitions and accept-rate denominator, graph replay/step latency profiles, peak allocated/reserved memory. KV policy comparisons use the same paired workload; no unmeasured 'best' label.
- Isolation: LCS loads target plus minimal LCS runtime only; each LCSH process loads target plus exactly one chosen draft. No Floodgate or competing draft resident. Exit and check release after each method; never terminate external processes.
- Capacity: L=2048 B=1,2,4,8,16,24,32,48,64,96,... extend until true OOM for each model/method. Distinguish CUDA allocation OOM from SGLang pool exhaustion, configured admission limits and invalid achieved concurrency. Adjust configuration limits before claiming a capacity ceiling; preserve all failures.
- Hybrid comparisons: Ouro existing baseline DFlash vs B3b_DSparkMarkov checkpoint; R32 use available separate weights or explicitly documented head-disabled/head-enabled ablation if supported by checkpoint architecture. No diffusion retraining. Do not label a Markov ablation as independently trained DFlash.
- Deliver new SGLang LCS and both LCSH variants in three-model all-method tables, retaining original standalone artifacts and tagging engine/config/hardware/checkpoint provenance. Historical standalone AR ratios must not be presented as paired SGLang AR measurements.
- Stage gates remain: implement and validate LCS first, then LCSH. None of these GPU gates has run under the new engineering task yet.

### E1 local verification and recovered remote access

- Local python3: no torch installed. AST migration and compile checks passed (14 definitions); git diff --check exit 0. All non-import executable AST unchanged after worker class rename. Linear/forward-context imports moved inside helpers to keep lcs_utils argument validation free from eager kernel imports.
- Added canonical/legacy name and plugin-shadowing tests to existing registry suite; full suite pending target environment.
- Explicit auditable SSH command accepted, using live X5 ControlMaster /tmp/loopspec-avail-1202-%C (master PID 7401), after opaque interactive write_stdin was rejected. Original interactive sessions retained. Added reusable A12 command-channel master /tmp/loopspec-lcs-engineering-a12, via the same X5 socket; no repeated independent X5 authentication.
- A12 nvidia-smi: all eight GPUs 0 MiB at preflight. Restrict allocation to {0,1,2,3,6}, recheck before launch. Host RAM available 1.9 TiB, swap used 426 MiB.
- Target checkout clean on loopspec-test at ad5e92f8154692182617dbbc392a8348cc88603a, origin user's fork. Provided Python currently imports site-packages SGLang, Torch 2.8.0+cu128 / Transformers 4.57.1; repo requires newer APIs. Verify with source mapping before choosing an isolated dependency remedy; do not overwrite shared environment or old experiment directories.

### E1 remote verification in progress

- Source SHA 6cb14e2c10a661a803e6690e993824ebc1ddc6d1 synchronized locally/origin/A12.
- Correct dependency environment (read-only reuse): /homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/venv/bin/python (Python 3.12, Torch 2.14.1+cu130, Transformers 5.19.0); requires existing environment/compat and cuda13 library paths. The user-specified Python 3.11 environment fails before algorithm import, recorded above. No shared dependency changes and no driver changes.
- New logs/cache root: /homes/ruoxi07/lcs-lcsh-20261202. PYTHONDONTWRITEBYTECODE=1, XDG_CACHE_HOME and SGLANG_CACHE_DIR redirected. No old experiment writes.
- Registry suite: 28 passed, 1 failed. New alias tests pass; existing custom-hook fixture lacks speculative_draft_depth, fails before changed normalization. Do not report the whole suite as passed.
- GPU0 attention/commit/sampling oracle exit0; GPU0 complete cycle oracle exit0 (eager/graph, greedy/sampling, request reuse, EOS, joint distributions).
- Sequence PID2557715 runs independent AR then LCS processes on GPUs0/1, fresh 0-MiB preflight before each, port31560, fixed source SHA; source must remain frozen until both finish. Old driver uses compatibility alias LCS_V2; canonical-name behavior separately checked by registry tests. Results in e1/service/correctness/{ar,lcs}-e1. This is preliminary parity, not mixed-depth CDB acceptance.
- A12 command-channel master initially exited with its one-shot parent; replaced only after confirming missing socket with persistent interactive session93574, /tmp/loopspec-lcs-engineering-a12, master PID15730. Explicit commands reuse that live master; original sessions retained.

## E2 candidate plan: strict service verification (no decode math changes)

- Purpose: independently exercise canonical LCS in single/static/staggered requests and retain strict token/stop parity. Avoid old ULP acceptance or missing mixed-depth evidence being mistaken for success.
- Scope: new task-local validation driver and existing registry test fixture only. Keep E1 remote source frozen during its service tests.
- Driver must launch isolated per-method processes, verify idle physical GPUs, record command/SHA/environment/output IDs, terminate only its own process group, and retain logs/exit status. No monkey-patching model outputs or teacher forcing.
- Metrics must distinguish client E2E from a valid all-first-token decode interval; retain raw SGLang acceptance counters/definitions. Dynamic arrival alone does not certify mixed-depth execution; report that gate as unverified without profiler evidence.
- Verification: local syntax and pure comparison/aggregation negative cases; remote registry suite after fixing its missing default field; canonical LCS and AR service test on same physical GPU set after E1 completes.

### E2 local validation

- Added validate_service.py: isolated AR then canonical LCS, single/static/delayed arrivals/second-wave reuse, real checkpoint chat template with Thinking marker assertion, full IDs and stop reasons, explicit unsupported mixed-depth certificate. Bounded own-PID cleanup; GPU0-MiB checks and per-method launch provenance.
- Local pure checks exit0: exact match; token/length/stop mismatches rejected; duplicate/missing/unpaired requests rejected; invalid decode barrier produces null throughput. Syntax and git diff --check pass.
- Registry fixture repair: add speculative_draft_depth=None to original incomplete SimpleNamespace, preserving custom-hook behavior assertions. This is not a production fallback or test weakening.
- This driver intentionally does not run capacity scans or advertise LCSH before quality gates. Sampling distribution oracle remains separate from greedy sequence parity.
