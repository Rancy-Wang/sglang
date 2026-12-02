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
