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

### E1 strict quality result

- Independent AR/LCS TP2 services both exit0, GPUs0/1 released to0MiB.
- Exact free-running parity:13/18 requests pass; BS1 2/2, BS8 11/16. First differing positions include25,65,69,81. Full evidence remote e1/strict-parity.json. This is a FAILED strict quality gate; historical ULP acceptance is not applied.

## E3 candidate plan: target attention arithmetic alignment

- Evidence: native optimized AR uses fixed8 splits,32-token split alignment,64-token reduction tiles and sequential split merge over the complete per-query context. LCS uses shared-prefix splits, triple-BF16 PV dot and separate tail merge. These are distinct floating-point reduction trees even after QK product rounding alignment.
- Purpose: target verify reads committed prefix plus its causal verify suffix as one logical sequence, matching AR partition/reduction. Draft retains current fast attention; target depth and KV precision unchanged.
- Scope: existing kernels/ops/attention/lcs_v2.py and SRT attention wrapper; lcs_info.py passes actual native split count. Add task-local direct native-AR-vs-verify oracle. No alternate target model or argmax heuristic.
- Success: same Q/K/V and lengths give bitwise native-AR outputs across prefix/tail boundaries, graph/eager and padding; then strict service parity. Performance impact must be measured; no assumed speed improvement.
- Risks: masked invalid tails, numerical codegen/FMA differences, per-query prefix read overhead, stride/index errors. Compare against actual production AR kernel, not an oracle reimplementing the candidate formula.
- Validation order: local syntax -> GPU arithmetic/graph oracle -> lifecycle checks -> unchanged-input independent services. Keep current E2 remote checkout frozen until its jobs finish.

### E2 remote result / E3 implementation

- Registry suite after fixture correction: exit0 (29 tests). New short-prompt AR service completed; launching the subsequent LCS service hit TCP TIME_WAIT because the port probe omitted SO_REUSEADDR. This is a driver failure, not model parity. E3 adds reuse to the bind probe; a live listener still prevents launch.
- E1 repeatability: AR BS8 repeats match8/8; LCS matches6/8, consistent with batch-dependent LCS split selection. This does not alone prove causality.
- E3 adds a native-AR-order target attention operator, registered in the existing attention kernel namespace. Target uses native fixed split count, complete per-query prefix+causal suffix length and sequential merge; transient target tails remain separate from committed KV. Draft uses existing MQ1 path. Public old attention wrapper defaults remain for historical diagnostics; production CycleGraph explicitly selects aligned target arithmetic.
- Extended existing test/manual/kernels/lcs_v2_ar_parity.py --strict: actual native AR operator is the oracle, FP32 equality before BF16 cast, CUDA Graph replay, randomized page layout and NaNs in masked rejected suffixes. Sixteen batch/length/scale cases. No baseline implementation edits.
- E3 local changed-source compile and diff checks passed. GPU arithmetic and service validation pending; do not claim target preservation from source inspection alone.

### E3 verification

- SHA68774f9b17d2682b24c4a54221255fe4d9286958: GPU arithmetic oracle16/16 cases bitwise FP32 equal to native AR for target rows; graph replay equal; masked NaN tails safe. Draft deliberately not required to match target arithmetic.
- Cycle lifecycle/joint-distribution oracle exit0. Strict native services21/21 exact token+stop parity across single/static8/staggered8/reuse4, exit0. All GPUs returned0MiB. Mixed-depth gate remains explicitly false.
- Repeating original2K AR/LCS service fixture under frozen E3 source, independent sequential processes on0/1, port31563, logs e3/long. Do not update remote source until complete.

## E4 candidate plan: loop-boundary CDB state ownership

- Purpose: admission between recurrent steps, per-request phase retained across scheduler dispatches; current full four-tick dispatch only admits at cycle boundaries.
- Scope: lcs_info persistent per-request pipeline state and one-step graph mode; lcs_worker groups pending native requests by phase, reuses loopspec.utils.split_batch, and publishes only completed full-depth spans. Existing full-cycle mode stays as an independent oracle/reference, not a second implementation family.
- Ownership: bank indexed by native request slot, never ephemeral packed row; saved hidden/verify/draft state follows slot through batch reorder. Reserve commit slots only on final phase. Partial phases perform no token D2H; bounded host mapping copies have event protection. Cancellation/reuse must reinitialize phase0 state.
- Success: graph/eager synthetic interleaving, row reorder, mixed greedy/sampling, EOS and slot reuse pass; real strict AR parity plus profiler evidence of simultaneous different request phases. Dynamic arrivals alone are insufficient.
- Risk: stale phase state, padding writes, mutable pinned control buffers, graph scratch ownership and extra state memory. Initial implementation groups same-phase rows for core execution; does not claim one shared GEMM across phases or optimal performance until profiling/optimization.
- Verify local syntax then interleaving lifecycle oracle, independent native AR/LCS service parity, trace audit and paired latency. Full LCSH/R32 support remains a later gate.

### E4 local implementation / planned GPU checks

- Added phase-indexed CUDA Graphs and request-owned pipeline state to existing lcs_info.py; full-cycle reference still uses the same tick bodies. Native recurrent scheduler dispatches one step; worker reuses LoopSpec split_batch and retains request phases, final-phase-only KV reservations/readback. Per-graph pinned owner buffers use copy-completion events before reuse.
- Added cdb_oracle.py: two staggered live requests, phase-group snapshots, row reordering through dummy positions, exact outputs and committed lengths in eager/graph and greedy/sampling. Extended existing cycle oracle --step-mode to exercise nontrivial3/5-token/top-p joint laws through production step graphs; publication oracle updated for per-graph owner packets.
- Strict service driver --profile-cdb records actual lcs.cdb_step spans and phase sets, marking mixed-depth verified only when a multi-phase dispatch has a GPU stream interval. Same-phase groups share GEMMs; different phases currently run separate groups, explicitly reported. Profile timing is diagnostic, not throughput acceptance data.
- Local syntax/diff checks passed. GPU validation pending. No R32 or LCSH support is advertised by this candidate.

### E4 verification

- SHA9aefc6d82: cdb/publication/cycle-step oracles all exit0; real independent AR/LCS services exit0,21/21 strict token+stop parity. Trace records338 mixed-phase dispatches across two TP ranks; same-phase groups share work, different-phase GEMMs remain separate. GPUs0/1 released0MiB.
- Short-prompt static8 diagnostic decode LCS358.77tok/s vs AR163.02; not a2K benchmark. Profile-enabled dynamic timing is excluded from performance comparisons. Full logs /homes/ruoxi07/lcs-lcsh-20261202/e4.
- E3 original2K repeat finished18/18 strict parity, e3/long-parity.json. Decode LCS~223–229tok/s atB8, down from numerically non-equivalent E1~493. Keep failed E1 numbers out of accepted performance tables.

## E5 candidate plan: paired-query exact target KV reads

- Purpose: reduce repeated target KV reads without changing frozen AR arithmetic. Two adjacent verify queries share paged loads when native split boundaries agree; uncommon split-boundary differences use the existing exact row routine.
- Scope: kernels/ops/attention/lcs_v2.py plus direct actual-native-AR oracle/graph microtiming. No target model, proposal law or service baseline changes.
- Success: bitwise FP32 equality to native AR, including per-request lengths, causal widths and split boundaries; graph replay equal. Compare both target implementations on identical tensors with CUDA event timing and then strict service parity before selecting.
- Risks: Triton layout/codegen/FMA changes, masked NaN suffixes, increased registers and reduced occupancy. A slower candidate is not reported as an optimization; preserve explicit reference timing.
- Validation: local syntax/diff, A12 clean GPU arithmetic+latency oracle, then independent target-only AR/LCS services under identical2K fixture. Budget remains waived by user; iteration history retained.

### E5 arithmetic validation

- SHAd1fd7d546: native-AR FP32 bitwise equality28/28 cases including graph, varying row lengths and63/255/256/2K/4K boundaries. Paired target attentionB8 near2K:173–227us versus reference286–289us, near4K341–489us versus597–633us. Microkernel only; not end-to-end speedup.
- Independent2K AR then LCS services running under frozen E5 source, PID2610632, e5/long. No source sync until complete.

## E6 candidate plan: lean request state and phase transfer

- Purpose: remove greedy-only unused vocabulary probability storage and redundant transfer of untouched verify-depth buffers; reduce graph scratch reservation through a worker-owned shared pool.
- Scope: lcs_info.py, lcs_worker.py, cdb_oracle.py. Keep sampling laws/target math and committed KV layout unchanged.
- Implementation: lazy probability allocation before first sampling graph, persisted thereafter; phase1/2 load depth0 for shallow draft, phase3 loads all prior depths for commit, save only just-produced depth. Graphs replay serially and all state crossing graphs is separately allocated in RequestBank.
- Success: production synthetic oracle verifies per-owner/per-position/per-depth KV values through reorder, graph/eager and greedy/sampling; sampling joint laws unchanged; strict native services/CDB pass; record graph+runtime memory. No unverified memory-saving claim.
- Risks: shared graph pool aliasing, stale depth data at commit, lazy allocation captured accidentally. Every sampling buffer allocated outside capture, cross-graph bank remains outside shared pool; test alternate graph orders and owner reuse.
- Validation: compile/diff, GPU CDB and joint-law oracles, then strict services and memory logs. E5 source stays frozen remotely until its process exits.

### E6 first validation / E7 oracle correction plan

- E6 cdb oracle exit1 at(owner1,phase3,layer1) before any service launch. Expected synthetic key was computed in integer arithmetic then cast, but production fixture computes two BF16 additions separately. Near300, tie rounding differs (e.g.301 rounds300 before+10, versus311 rounding312). This must be corrected in the independent expected-value construction, not by accepting approximate KV values.
- E7 scope: fixture expected expression only, match defined BF16 operations and include actual/expected tensor values on failure. Re-run unchanged E6 runtime CDB and distribution tests, then independent services. Success remains exact KV equality and exact token/stop parity. No tolerance or gate reduction.
- E5 full services both exit0;2K B1 LCS98.3–98.5tok/s, B8~151–153tok/s. Mixed-phase grouping overhead prevents realizing the kernel improvement. Need single shared core pass across phases; numerical gate still needs aggregation from recorded IDs.

## E8 candidate plan: one shared core pass across mixed phases

- Purpose: eliminate per-phase core/GEMM launches when native CDB dispatch contains multiple depths. Ouro shares physical weights; phase controls KV addresses and pipeline transitions, not target hidden-state ownership.
- Scope: lcs_info mixed-phase graph using existing refinement/publication methods, lcs_worker shared dispatch, attention kernel per-request depth-map offsets, CDB oracle and profiler evidence. No new production files.
- Implementation: device phase per request;5 rows per request (4 verify plus one masked draft), one core pass, row-specific depth KV and shallow draft policy. Store all cross-dispatch state by request slot. Commit/count/readback only final-phase requests; preserve partial requests in scheduler.
- Success: exact phase-specific KV through interleaved/reordered owners, graph/eager greedy/sampling; joint sampling laws; native services exact tokens/stops. Profile must show a single core forward for a mixed-phase worker dispatch; paired2K performance must demonstrate whether fusion helps.
- Risks: accidental target/draft depth mixing, phase0 padding affecting arithmetic, publication of incomplete rows, wrong RNG conditioning and masked state transitions. Existing single-phase/full-cycle paths remain test references; no quality tolerance changes.
- Validation: compile/diff, direct attention depth selection and actual AR equality, synthetic mixed-phase KV/probability tests, native strict service/profile and independent2K AR/LCS. E7 remote checkout frozen until its sequence exits.

### E8 verification

- SHA7368fcd62: per-request depth-map native-AR attention28/28 bitwise; synthetic single/shared core lifecycle8/8 exact outputs and per-depth KV; mixed-core3/5-token/top-p joint-law oracle exit0.
- TP2 strict services21/21 exact, mixed-depth verified. Short static8 decode512.53tok/s vs pairedAR162.89. TP1 onGPU3 also21/21 exact and mixed-depth verified; short static8 decode338.90tok/s vs pairedAR104.51. These are short prompts, not the final2K table.
- TP2 original2K AR/LCS independent repeat active under E8 source, PID2641955, e8/long. No sync while running. Raven nativeAR diagnostic under same source also activeGPU2, not a numerical gate.
- Raven probe1 was stdin/spawn failure; probe2 direct AutoTokenizer imported incompatible checkpoint Transformers4 config; native SGLang get_tokenizer resolves it. Probe3 correctly refused nonzero GPU because importing SGLang in the controller created a4MiB CUDA context; probe4 uses saved prompt IDs and CPU-only controller. None of these are model-quality failures or OOMs.

## E9 candidate plan: isolated service throughput/capacity driver

- Purpose: measure true SGLang TP1/TP2 throughput and capacity with fresh per-point processes, shared recorded inputs and actual acceptance denominators. Preserve old results as historical data.
- Scope: extend task validate_service command/lifecycle with optional capacity settings and workload callback; add task-local sweep_service.py reusing lifecycle and batch-stream reader. Production algorithms unchanged.
- Workload: recorded checkpoint-template2K/4K prompt IDs, batch envelope and colocated admission,128 generated tokens, warmup then repetitions. Each method/point creates a new engine; target-onlyLCS. Explicitly refuse unimplemented Hybrid modes.
- Success: strict token equality against pairedAR per point when available, complete streams/stops, valid decode interval, throughput/acceptance/peak GPU memory/launchSHA persisted. Continue2K sizes through real CUDA OOM while separately labeling pool/admission limits; never count throttled concurrency as successful full-B capacity.
- Risks: reserved KV versus physical limits, graph capture OOM before decode, server retracting requests, asynchronous streams and initial-token barrier. Keep raw server logs, classify failure phase, retain invalid cells rather than invent numbers. No altered allocator or forced target-depth reduction to manufacture OOM.
- Validation: local pure aggregation/failure classification checks, one clean A12 small point, then full planned sweep after E8 jobs end. GPU preflight and own-process-only cleanup remain mandatory.

### E9 local validation and frozen measurement checkout

- Pure failure classification distinguishes real CUDA OOM, managed KV-pool exhaustion and unrelated CUDA errors. Acceptance ledger excludes the prefill token: gamma=(generated-B)/verify_cycles; rate uses SGLang's nominal proposal-slot denominator, explicitly labeled. Invalid/full-B-unreachable cells are not throughput data.
- Use a separate A12 Git clone of loopspec-test pinned at E9 under /homes/ruoxi07/lcs-lcsh-20261202/measure-repo-e9, so a long measurement sequence cannot mix future source revisions between child engine launches. This is Git-based source synchronization; original designated checkout remains the development/test checkout. No old experiment directory modified.

## E10 candidate plan: Raven graph-safe checkpoint-compatible initialization

- Evidence: native Raven AR graph capture fails at torch2.14 nn.init.trunc_normal_, whose rejection loop evaluates GPU mask.any() on CPU. Model checkpoint initializer calls randn_like then trunc_normal_ with3-sigma bounds. Historical compatible Torch2.8 uses inverse-CDF initialization.
- Purpose: retain nonzero truncated-normal latent distribution and original RNG-consumption protocol while removing data-dependent host synchronization during capture. Never zero latent state or reduce32 target loops.
- Scope: native models/raven.py initializer helper and focused task oracle; keep all weights, block math, KV layout and model files unchanged.
- Implementation: explicit legacy inverse-CDF uniform/erfinv/scale/clamp sequence, including original preliminary randn_like draw. Document Torch-version-dependent initialization algorithm, not an assertion that Torch2.14 rejection sampling yields same seeded samples.
- Success: compare BF16 state tensors to actual Torch2.8 initialization with same seed/shape; finite bounded samples and moments; CUDA Graph capture/replay with progressing random state; then native Raven AR service starts/generates. Full HF output gate and request-stable random latent ownership for future LCS remain separate required checks.
- Risks: dtype rounding, altered RNG consumption, scale application and dependency imports causing idle-GPU controller checks to fail. Keep CPU controller CUDA visibility empty and model process explicitly bound to a freshly idle GPU.
- Validation: source/compile checks, old-env reference generation then current-env exact initializer/graph oracle onGPU1, fresh nativeRaven AR service onGPU2. E9 measurement clone remains frozen.

### E10 initializer validation / E11 accounting correction plan

- E10 Torch2.8 actual-reference generation exit0; current-env native initializer exact5/5 BF16/FP32/zero/embedding-scale cases, graph replay and progressing RNG checks pass. e10/{torch28-states.pt,initial-state.json}; large tensor stays remote. NativeRaven fullAR service still pending.
- E9 smoke streams complete, but broad text regex incorrectly marks server_args.retraction_policy as a real retraction. Measurements and raw request metadata are intact. Keep the frozen E9 sequence running; correct derived classifications from request num_retractions without mutating original artifacts.
- E11 purpose/scope: change only task sweep classifier to actual per-request num_retractions, preserve token and failure gates; add pure negative regression for server argument text. No runtime kernel or measurement scheduling changes. Revalidate accounting locally; use saved raw rows to audit E9 cells. Any genuine nonzero retraction still invalidates full-B throughput.

## E12 candidate plan: faithful Huginn native AR foundation

1. Purpose: fix the existing native Raven family's unsupported Huginn checkpoint layout before claiming any Huginn LCS quality or speed. Huginn has four sandwich norms, Q/K bias, adjacent-pair FP32 complex RoPE, and final norm both before and after coda; the current Llama fallback omits these operations.
2. Steps: implement explicit layout selection and Huginn block arithmetic using existing SGLang projections/attention; map all checkpoint weights strictly; compare to actual checkpoint HF forward with supplied nonzero latent states, then exercise a clean native AR service.
3. Scope: models/raven.py and task-local native-model oracle/record. No checkpoint/reference modifications, no new production file, no depth change; Ouro and Raven layout behavior remain separately gated.
4. Success: all weights accounted for, full32-loop greedy predictions match HF on prefill plus cached decode; record logit errors and stage diagnostics. Separate model-math SDPA gate from actual paged service gate. No LCS performance claim until subsequent exact AR/LCS service gates pass.
5. Risks: BF16 cast order in RMSNorm/SwiGLU, complex RoPE, tied weights and pre-coda normalization. Preserve the checkpoint's arithmetic initially; optimize only after independent numerical evidence. Graph capture must avoid tensor-dependent host control flow.
6. Validation: syntax/diff; actual Torch2.8 checkpoint reference artifacts in a clean GPU process; current-env native model math with identical supplied latent tensors and logical KV timelines; then fresh Huginn AR server with complete outputs. Existing E9 GPU0 sweep stays on its frozen clone and is never interrupted. Iteration budget waiver retained.

### E8/E10 follow-up evidence

- E8 original2K TP2 strict parity18/18; batch8 decode267.23–269.61tok/s vs pairedAR131.94–132.30. This asynchronous fixture is distinct from the E9 batch-envelope sweep.
- E8 profiler audit: TP2 356 worker spans (314 mixed-phase), TP1 184 (176 mixed-phase), exactly one cudaGraphLaunch per worker span. Instrumented step p50/p95 TP2 10.21/13.00ms and TP1 14.69/17.13ms; diagnostic only.
- E10 Raven nativeAR service completed21 requests, exit0;8 identical static prompts produced one unique output. This establishes readiness/repeatability, not HF numerical equivalence or Raven LCS parity.

## E13 candidate plan: native oracle launcher rank registration

- E12 reference generation completed for Huginn and Raven (3 prompts ×8 predictions, actual32 loops). Native oracle exited before constructing embeddings: legacy publish shim omitted the mandatory SpawnRanks bundle. This is a harness startup failure, not a numerical result.
- Purpose/steps/scope: replace the oracle's legacy context shim with runtime_context.publish(role=test, ranks=SpawnRanks(world_rank=0,gpu_id=0)); model source unchanged.
- Success/risks: real TP1 process groups and model construction agree on rank; do not mock projections, weights or target arithmetic. No changes to logits/token thresholds.
- Validation: compile/diff, same saved actual HF latent inputs and outputs, full native numerical oracle for each model, then service only after math gate. Preserve E12 failed log, write new E13 artifacts.

## E14 candidate plan: checkpoint buffers and Raven BF16 arithmetic

- E13 Huginn stopped at strict loader: released persistent freqs_cis is a real FP32[1,4096,1,48,2] checkpoint buffer, previously unhandled. Load and validate it into the rotary modules; do not silently discard it.
- E13 Raven completed24 predictions but failed logit gate (observed max errors around0.1–0.2). Per-depth diagnostics show divergence already in prelude. Released RMSNorm casts before weight multiplication, SwiGLU materializes BF16 SiLU, and HF RoPE casts frequencies before BF16 products; generic fused layers use different rounding.
- Purpose/steps/scope: share checkpoint RMSNorm and unfused checkpoint-ordered MLP arithmetic between Raven/Huginn in models/raven.py; reuse SGLang native RoPE expression for Raven; preserve layout-specific residual order and every original weight. Handle Huginn frequency buffer with shape/dtype checks and strict missing/duplicate accounting.
- Success: unchanged <1e-3 max-logit and exact-token HF/native math gate on same saved nonzero states, then actual paged AR services. No performance claim from an SDPA oracle.
- Risks: cross-Torch attention implementation can remain a source of difference; diagnose separately without relaxing quality requirements. Reference operation order is correctness-first; later fusion must preserve these roundings and pass the same gate.
- Validation: local compile/diff, full24-step native gates with E12 reference artifacts, saved per-core errors and exit status. E9 frozen performance checkout remains untouched.

## E15 candidate plan: remove cross-Torch confounding from HF math gate

- E14 Huginn strict weight load passes;24/24 predicted tokens match but logits fail. Raven prompt0 all8 predictions and all32 core tensors match bitwise; other prompts diverge after several initially exact recurrences. Threshold remains unchanged. Reference Torch2.8 and native Torch2.14 use different backend libraries, so this test mixes port correctness with backend migration.
- Purpose: pair original checkpoint HF code and native model on the same Torch2.14 runtime, while supplying the actual saved Torch2.8 nonzero latent states to both. Preserve the original cross-version failures.
- Scope/steps: task oracle accepts --initial-states; actual HF forward receives those tensors without modifying checkpoint code. Build a task-private read-only import overlay for Transformers4.57.1/tokenizers0.22.2/hub0.36.2 from existing Conda packages, using current Python3.12/Torch2.14; verify imports/ABI before GPU launch. No shared environment or protected directory changes.
- Success: same unchanged strict logits/token gate; recorded Torch and Transformers versions; distinguish mathematical port evidence from service/paged-CDB validation.
- Risks: Python ABI or optional dependency incompatibility; stop at import failure rather than silently patching checkpoint or replacing target law. Each reference/native process runs alone on its freshly idle assigned GPU.
- Verification: local syntax, CPU overlay imports, HF reference regeneration using saved states, then native oracle; stage errors retained. Any remaining error requires localization, not a larger tolerance.

## E16 candidate plan: isolate optional HF Hub kernels in reference process

- E15 CPU package imports passed, but PreTrainedModel lazy import reached the current environment's optional kernels package, which requires newer hub dataclasses. The old reference environment has no kernels package; checkpoint models use their own torch operators. Both attempts exited before loading model weights.
- Purpose/steps/scope: in the task reference process only, mark optional kernels unavailable before Transformers import; no model forward, SDPA, weight or math modification. This reproduces the absence of optional Hub replacement in the original environment.
- Success/risk: actual checkpoint class loads with common Torch2.14 plus compatible HF4; assert same numerical gates. Optional integration removal must not replace any checkpoint operator; source uses ordinary torch attention/linear exclusively.
- Verify compile/diff, rerun CPU PreTrainedModel lazy import and complete same-runtime HF/native gates. Retain E15 failures and use E16 artifact directory.

### E16 same-runtime mathematical gate

- Actual checkpoint HF code and native models both on Torch2.14.1, with original saved Torch2.8 nonzero latent states: Huginn24/24 and Raven24/24 predictions pass; every saved prelude tensor, every one of32 core endpoints and final logits are bitwise equal (maximum error0). Reference HF4 import overlay excludes optional Hub kernels, while native uses normal HF5 environment. No checkpoint forward was edited.
- Native paged AR readiness services now running separately onGPU2(Huginn)/GPU1(Raven),21-request single/static/dynamic/reuse workload. This gate does not yet establish R32 LCS quality, CDB support, or performance.

## E17 capacity configuration candidate: refine Ouro pool limit and increase usable memory

1. Purpose: distinguish largest usable full-B cohort from SGLang's configured KV reserve and remote initialization OOM. Frozen E9 .85 pool reports42220 full-depth token capacity: B24 needs52320 and is not a throughput cell.
2. Steps: refine .85 at B17,18,19,20 onGPU3; independently pair AR/LCS at .95 fraction and B20,21,22,23,24 onGPU6. Both use frozen E9 code/driver and original2K prompt IDs,128 output tokens, two repeats; E11 derived-ledger audit still required for old driver classification.
3. Scope: launch configuration only, recorded here; no model/kernel edits or source changes to measurement clone. Existing GPU0 sweep continues through its planned real initialization OOM and4K sequence.
4. Success: exact paired outputs, no request retractions, every requested cohort admitted in full, valid decode interval, largest successful tested integer B with adjacent failing admission cell; report whether .95 improves capacity and throughput.
5. Risks: larger static reserve can leave insufficient graph scratch and cause real initialization/runtime OOM. Own isolated process only; no forced allocator bypass, unrelated weights or target-depth changes. Do not equate a giant empty-graph OOM with capacity for full2K requests.
6. Verify fresh0MiB preflight, host memory/ports, per-point own-process lifecycle; retain launchSHA/config, raw streams, peak memory, admission/OOM phase and exit statuses. Same GPU pairs within each profile; no mixed-profile speedup ratio.

## E18 candidate plan: use explicit checkpoint context limits in service driver

- Huginn service E16 refused the driver's fixed8192 context before model loading; checkpoint declares4096. This is an argument mismatch, not OOM or model math failure. Raven service is still running and must finish before syncing its checkout.
- Purpose/steps/scope: make task validate_service.command accept an explicit context_length (default8192 preserves existing Ouro runs); run Huginn short-prompt readiness with4096. Production model/attention code unchanged.
- Success: Huginn native AR loads/captures/generates the21-request workload within checkpoint limits. Longer4K+128 benchmark will require an explicitly recorded context extension and separate correctness validation, not a silent global bypass.
- Risks: requested context versus fixture token budget; keep max context and token counts in launch.json. No inference depth or weight changes.
- Validation: compile, generated-command check, freshGPU2 AR readiness after Raven's current service completes. Existing E9/E17 clones stay frozen.

## E19 candidate plan: role-aware R32 KV capacity without unused coda planes

1. Purpose: native full-depth Raven/Huginn AR currently allocates32 coda KV copies although only final coda executes. This inflates logical attention layers324→200(Raven),194→132(Huginn) when corrected, without merging any recurrent-core depths.
2. Steps: describe role(layer_count,depth_count) in RavenConfig; default target-only coda plane with explicit full-depth-plane compatibility option. Model's post attention IDs and timeline pool capacities derive from the same description. Normalize a role's depth to0 only when its declared plane count is1.
3. Scope: configs/raven.py, models/raven.py, mem_cache/timeline_pool.py and task native oracle. No production file added. Full target core retains32 distinct planes; no draft-state/target-state aliasing is enabled implicitly. Raven LCS/LoopSpec remain rejected until their independent gates.
4. Success: identical native/HF math and exact pre/post service token+stop outputs; memory capacity accounting equals actual allocated role sizes. Explicit legacy32-coda-plane mode stays available for diagnostics. Ordinary AR first, CDB opt-in remains a separate later candidate.
5. Risks: role-depth translation, old timeline users, zero-role Ouro config, hidden-state-independent logical IDs. Preserve default constructor behavior for existing slot-map tests and Ouro; all sharing must come from explicit role plane counts.
6. Verify local syntax/config dimensions and CPU slot mapping tests, same-runtime native/HF oracle, then independent AR services with same fixture/seed on same GPUs. Current E9/E17 measurement clones remain frozen and untouched.

## E20 candidate plan: parameterize verify width and pipeline stage count

1. Purpose: remove hard-coded4-wide/4-phase assumptions before R32's8-stage verify pipe and later8-wide Hybrid. Preserve existing Ouro4×4 production behavior and reject unsupported model registrations until full integration gates pass.
2. Steps: RequestBank/CycleGraph carry explicit block_width and stages; generic refinement/archive/verification sampling and worker publication; tail attention and commit kernels accept4/8 widths. Width and number of recurrent stages are distinct dimensions (e.g.8-wide4-stage).
3. Scope: existing lcs_info.py/lcs_utils.py/lcs_worker.py, existing LCS attention/commit kernels and focused oracles. No production file additions, new model registration, checkpoint loading or target math changes.
4. Success: unchanged Ouro exact native-AR attention and real-service parity;4×4,8×4 and8×8 graph/eager interleaved lifecycle tests verify every per-request per-depth committed KV; nontrivial joint-law sampling tests pass. Tail width never implies target depth truncation.
5. Risks: width versus stage off-by-one, archive counts, RNG uniform indexing, graph padding/partial publication and commit compaction. Keep target causal masks, AR split arithmetic, EOS clipping and ownership checks exact; no tolerance changes.
6. Validation: syntax/diff, targeted attention width4/8 actualAR parity, lifecycle and probability oracles, then isolated real Ouro service. Current E19 services retain frozen source until completion; E9/E17 measurement clones untouched.

### E19 service and capacity job completion

- E19 Huginn and Raven real AR service each completed21 requests with exact token/stop equality to their pre-compaction service output (wrapper exit0). Both E19 mathematical gates also exit0.
- E9 full4K sweep and E17 .85/.95 capacity sweeps completed exit0; all allowed GPUs0/1/2/3/6 observed0MiB afterward. Raw E9 classifier still requires derived per-request retraction audit before final reporting.
- E20 local compile and diff checks exit0; candidate now enters planned GPU attention/lifecycle/joint-law/publication gates.

## E21 candidate plan: private-slot native attention for R32

1. Purpose: enable exact Raven GQA/head64 and Huginn MHA/head96 verification without replicating full-depth tail KV in both request banks and graph scratch. E20 attention56/56, CDB24/24 and Ouro21/21 service parity pass; stochastic gates still running. R32 registration remains closed.
2. Steps: build graph-resident causal CSR views from committed prefix plus owner-private tail slots; write current QKV into reserved private locations; invoke existing native decode normal/grouped operators unchanged; publish only accepted logical mappings after full verification. Actual allocator integration/model execution follows a separate gate.
3. Scope: existing lcs_utils.py and recurrent_tail.py, focused task private-tail oracle; fix legacy publication fixture to explicitly mark final-phase contexts. No new production files or changes to running remote source until jobs finish.
4. Success: bitwise equality to independently constructed native AR indices for both checkpoint head layouts, eager/captured replay with depth/owner changes; committed prefix unchanged; accepted-only mapping publication. Existing Ouro production paths unchanged.
5. Risks: CSR compaction, mixed-depth addressing, stale/dummy rows, private write aliasing and head96 padding. Native operators retain split/math policy; no new tolerance or shared-depth target approximation.
6. Validation: compile/diff, fresh idleGPU synthetic native-index oracle across widths4/8 and roles1/32, publication ownership oracle, then exact model integration in a later candidate. API requires caller-owned, disjoint, reserved private slots; it never allocates or frees scheduler state internally.

### E20 result

- Commit83901dd91: attention56/56 nativeAR target FP32 bitwise gates, CDB24/24 owner/depth/graph lifecycle cases, real Ouro service21/21 exact tokens/stops with mixed-depth dispatch all pass (exit0). All three4×4/8×4/8×8 nontrivial Markov joint-law runs pass3-token,5-token andtop-p gates (131072 samples each), exit0. Raw artifacts remote e20/.
- E9/E17 audited ledgers retain raw classification, source/output SHA256 and actual zero retraction counts; all completed paired sweep outputs strictly match. Full2K cohort capacity is19 at.85 and21 at.95; larger managed admission limits and graph-initialization OOM remain separate statuses.

### E21 result / E22 R32 integration plan

- Commitd4629dda9 private-tail32/32 native operator/index/owner/depth/replay gates passed; both native publication/future-map ownership cases pass, exit0. No R32 service claim follows from this synthetic addressing test.
1. Purpose: integrate the full32-loop Raven/Huginn target into the native CDB scheduler and LCS verify pipe using E21 private slots, with no extra model weights.
2. Steps: central model policy selects Ouro4×1 or R32 8×4; enable native recurrent interface onR32; reuse common LCS proposal transitions while carrying input injection/latent hidden across stages; target pre/core/post use private causal mappings, shallow drafts use their own private slots. Reserve/release all uncommitted slots per request, publish only accepted slots.
3. Scope: existing lcs three-file core, models/raven.py attention callback/capability, common loopspec argument validator's explicit allowed model parameter; no extra production file. Generalize constructor hooks to avoid allocating unused copied KV forR32.
4. Success: real full-depth AR versus LCS exact tokens/stops for both models in single/static/dynamic/reused-slot services, mixed-depth trace and allocator checks; unchanged Ouro parity. Native HF mathematical gate is already established but does not replace this service test.
5. Risks: random latent initialization across batch shapes, checkpoint norm/linear rounding, per-role depth addressing, extra reservations on cancellation/retraction and scheduler fairness. Preserve nonzero latent distribution and32 loops, diagnose failures without loosening parity. R32 TP remains1.
6. Validation: local compile/diff, focused lifecycle/publication and E21 backend gates as warranted, then separate clean native AR/LCS services on fresh idle GPUs1/2. Use context4096 for Huginn short tests;4K extension remains a separate requirement. All source synchronized byGit after existing jobs complete.

## E23 candidate: fixture compatibility and synchronous R32 diagnostics

- E22 commit91c6df1bc: Ouro21/21 service parity passes; Huginn full-depth CDB AR completes21 requests. Huginn LCS loads/captures but first verification cycle reports illegal memory access at final synchronization; no quality/performance pass. Raven fixture failed in checkpoint remote config underHF5 before model execution. All own processes exited and allowed GPUs are0MiB.
1. Purpose: localize R32 illegal access and allow native Raven fixtures without changing weights, recurrence, or output gate.
2. Steps: tokenizer fixture uses SGLang native get_config/get_tokenizer; record explicit Question/Answer formatting only when checkpoint supplies no chat template (as in existing HF reference). Add diagnostic --eager switch to task driver; run CUDA_LAUNCH_BLOCKING=1 in isolated test process. Explicitly type native attention softmax scratchFP32.
3. Scope: task validate_service.py, native private attention scratch dtype inlcs_utils.py; runtime default remains graph-enabled. No model or KV mathematics changes.
4. Success: fixture CPU construction and precise eager traceback or full exact parity; graph mode must subsequently pass separately. No throughput reported from diagnostic execution.
5. Risks: tokenizer fixes may change prompt IDs; preserve and compare fixture hashes, retain old artifacts. Eager success cannot establish graph safety; no tests are weakened.
6. Validate compile/diff, freshGPU Huginn eager paired test with synchronous errors; Raven normal graph paired test after fixture fix. Record all exits and exact failure location.

## E24 diagnostic candidate: validate real-pool private CSR bounds

- E23 Huginn synchronous eager run localizes illegal access to the native core attention stage1, after successful prelude. FP32 scratch typing does not resolve it. Raven native fixture now builds with explicitly recorded Question/Answer formatting and its AR workload completed; LCS portion remains running and source will stay frozen until it exits.
- Purpose/scope: add opt-in private-CSR bounds diagnostics in lcs_utils.py and a real pipeline lifecycle regression fixture. Debug mode is eager-only; production graph path retains no CPU readbacks from it.
- Steps/success: compare generated CSR indices and write locations with the actual role/layer buffer capacity immediately before native attention; report offending row/ids and source metadata, then correct the proven cause in the next candidate. Preserve native operator and all quality gates.
- Risks: diagnostic synchronization invalidates performance measurement, so results are correctness/debug evidence only. No tolerance adjustment, reset of iteration history, external process interruption or target-depth reduction.
- Validation: compile/diff; freshGPU2 isolated single-request LCS with CUDA_LAUNCH_BLOCKING=1 and diagnostics. Stop on first concrete invalid bound or retain exact operator traceback if bounds pass.

## E25 candidate: 64-bit private KV addressing

- E24 real diagnostic shows valid Huginn physical slot412160 within694113 slots, but element offset412160×55×96=2176204800 exceeds signed32-bit. Native decode kernel preserves kv_indices integer dtype during slot×stride arithmetic; ordinary Triton backend allocatesint64 indices, private path mistakenly usedint32. Small E21 pools never crossed this boundary. Both R32 layouts can exceed it at full memory allocation.
- E24 synthetic pipe completed its tokens but KV oracle expected integer-add-then-cast, while generated tags used BF16 scalar rounding before addition (depth11 tag1100 rounds1104). Correct the independent expected BF16 operation order; no model tolerance changes.
1. Purpose/steps: useint64 CSR physical indices, retainint32 CSR offsets; add real buffers with physical element offsets>2^31 for both GQA64 andMHA96; correct oracle tag arithmetic.
2. Scope: lcs_utils.py index allocation, private_tail_oracle.py large-pool cases, r32_pipeline_oracle.py expected BF16 tags. No target math or model checkpoint changes.
3. Success: large-pool native reference bitwise parity and32-depth private lifecycle eager/capture gates; then real Raven/Huginn services complete strict output/stop and mixed-depth checks.
4. Risks: larger index scratch modestly increases graph memory; no changes to attention reduction or accepted-token decisions. Preserve E22–E24 failures and diagnostic logs.
5. Validation: compile/diff; freshGPU3 large/private-pipeline gates; freshGPU1/2 independent paired AR/LCS services with diagnostics disabled and normal CUDA Graphs.

## E26 candidate: batch-independent native R32 attention split policy

- E25 (745b3ad8f + pre-validation fixture correction4d78880a9): private attention36/36 including>2^31 offsets and full32-depth pipeline2/2 eager/capture pass. Both real services complete without access errors and mixed-depth traces are present; strict parity fails Raven17/21 andHuginn18/21. HuginnAR itself changes output for the same prompt between single/static/dynamic scenarios (65 versus89 tokens), so numerical/RNG scheduling invariance must be established before reporting speed.
1. Purpose: align target attention reduction policy between ordinary AR and private verify rows independent of packed batch composition.
2. Steps: native recurrent model config declares static split-K; generic Triton backend reads that descriptor and uses configured max split count, as the existing optimized Ouro profile already does. Private path already uses that same count.
3. Scope: configs/raven.py model descriptor and triton_backend.py policy resolution; no checkpoint operators, latent initializer or target depth changes.
4. Success: identical token+stop outputs for all21 requests and stable repeated-prompt AR outputs; if not, isolate latent RNG ownership next. Native mathematical gate remains separate from batching numerical stability.
5. Risks: fixed reduction can affect performance relative to dynamic heuristic; measure pairedAR under the same policy and preserve prior failed results. It cannot mask differing model computations or allow approximate target KV.
6. Validation: compile/diff, freshGPU1/2 paired real services with full outputs and graph/CDB traces. Need an additional full-depth-single-graph AR baseline before final speedup reporting: current AR uses one recurrent graph per depth and may include substantial dispatcher overhead.

## E27 candidate: position-keyed nonzero recurrent latent initialization

- E26 commitd605d99fa: real services finish, strict Raven18/21 andHuginn20/21, so still fail. Static split policy reduces failures but does not establish scheduling-independent output. Stateful CUDA RNG is consumed by different query shapes, warmups and speculative work; full32 target tokens currently receive different initial latent tensors across algorithms.
1. Purpose: define one deterministic conditional target for a given serving seed/token/position while preserving the checkpoint's nonzero truncated-normal marginal. No zero-state substitution, target-depth change or greedy tolerance.
2. Steps: add position-keyed Philox uniform generation followed by the released BF16 inverse-CDF/scale/clamp sequence. Match PyTorch CUDA uniform's dtype-rounded bounds/range and endpoint reversal. Native config declares position mode by default; explicit stream mode retains previous initializer for diagnostics. BothAR andLCS consume identical seeds/positions/token IDs, including packed prefill and mixed CDB; R32 private batch passes actual input IDs.
3. Scope: existing models/raven.py and configs/raven.py; lcs_info.py real input-ID binding; task latent oracle/record. No new production file or checkpoint edits.
4. Success: exact state equality under row reorder, padding, independent chunking, graph/eager and changed batch widths; changed position/seed changes state; distribution/quantization agrees statistically with legacy initializer. Then both real services21/21 exact token/stop and repeated-prompt consistency.
5. Risks: this intentionally changes seeded stream consumption from the old global CUDA RNG, so old seeded output sequences are not claimed unchanged. Marginal noise law and checkpoint math remain separately gated. Same seed/token/position uses common randomness across requests by design; output token sampling remains separate. Keep explicit stream compatibility and document protocol in artifacts.
6. Validation: compile/diff; freshGPU3 initializer law/invariance plus existing actualTorch2.8 legacy gate; freshGPU1/2 paired graph services. Native HF math oracle uses supplied original states and remains independent of this serving RNG protocol. Performance follows correctness, with full-depth AR graph baseline still pending.

## E28 candidate plan: full-depth CUDA Graph AR comparator

1. Purpose: measure LCS against a full-target AR graph, avoiding the extra per-depth scheduler dispatch of the current CDB AR comparator. Retain prior CDB AR measurements and their provenance.
2. Steps: add an explicit AR-only environment selector that bypasses recurrent scheduling and its timeline storage, using the already implemented ordinary full-depth model.forward and standard CUDA Graph runner. Add task-driver flag, launch metadata and optional AR graph profiling. LCS keeps native CDB unchanged.
3. Scope: recurrent_runner.py capability selection; existing validate_service.py and sweep_service.py measurement controls. No target depth, checkpoint math, draft weights or formal branch changes.
4. Success: exact token/stop parity of full-graph AR versus LCS and prior CDB AR under identical fixtures/seed/latent protocol; actual trace confirms one full-depth graph launch per AR step; separate clean paired performance cells.
5. Risks: ordinary and timeline KV layouts may expose addressing or graph-capture errors; larger full-depth graph scratch changes capacity. Retain failures, never count a faster incorrect path, and do not combine hardware/protocol denominators.
6. Validation: compile/diff; synchronize only after E27 processes finish. Fresh idleGPU services for Ouro first, then Raven/Huginn. Compare saved E27 CDB AR outputs in addition to paired LCS; profile diagnostic runs separately from throughput sweeps.

- E28 also records read-only operator diagnostics in the existing initializer oracle: compare checkpoint RMSNorm/FP32 mean across row chunk sizes for H2048/H5280. This diagnoses residual batch-dependent numeric differences without changing norms or relaxing service parity.

### E27 result

- Commit515ccb2a1: initializer legacy5/5 exact actualTorch2.8 states; position-mode5/5 reorder/chunk/padding/eager/graph cases pass, 1048576 samples/case and empirical CDF distance<=.001421. Initializer process exit0.
- Real services still fail strict parity: Raven17/21 (single0@126, static0@126, static7@87, dynamic0@69), Huginn18/21 (single0/dynamic0/reuse0@17). Both complete all21 requests and mixed-depth traces pass; controllerexit1. Raven repeated-promptAR becomes invariant; HuginnstaticAR remains89tokens versus65single/dynamic. RNG invariance is necessary but not sufficient; retain numerical diagnostics. No R32 speed claim. All allowed GPUs returned0MiB.

## E29 diagnostic plan: actual-checkpoint operator shape audit

1. Purpose: isolate remaining R32 service divergence using saved actual HF core states and loaded checkpoint weights; random RMS inputs in E28 show changed FP32 means but no BF16 differences, which is not a root-cause proof.
2. Steps: extend the existing native model oracle with a diagnostic mode comparing each checkpoint norm, QKV projection, MLP and injection adapter across chunks1/9/32 using identical real input rows and the same invariant GEMM setup as services.
3. Scope: task native_r32_oracle.py only; production math unchanged. Reuse E16 actual-HF saved states without rewriting them.
4. Success: complete component-wise exact/difference counts and maximum errors; this is diagnostic evidence, not a relaxed correctness gate. If all components are invariant, trace attention/prefill ownership next.
5. Risks: synthetic rearrangement of real states does not reproduce entire service state; no claim of end-to-end quality or performance follows. Preserve all failures and full-depth execution.
6. Validation: compile/diff, Git sync only after E28 services finish; fresh idleGPU3 load one model at a time. Save numeric diagnostics in e29 and retain source SHA/env.

### E28 result

- Commit09e1b6569: full-depth AR graph services all complete. Ouro21/21 strict tokens/stops pass (exit0); Raven17/21 andHuginn19/21 fail (exit1). Raven full-graphAR equals E27CDB-AR21/21; Huginn20/21, still batch-dependent. All allowed GPUs released0MiB.
- OuroAR dynamic trace has127 cudaGraphLaunch calls; each belongs to a distinct scheduler.forward span with exactly1launch. Other137 scheduler spans contain0launches. Short-prompt static8 (not2K): AR106.7509tok/s,LCS337.6861tok/s. Full matrix must be remeasured with this explicitly labeled comparator.
- E28 initializer/regression process exit0. Random RMS diagnostic has FP32 mean changes across chunks, but final BF16 equality for all18cases. This does not prove actual checkpoint activations are invariant; E29 audits those.

### E29 result / E30 packed-target diagnostic plan

- Commit80ebabb56: both actual-weight shape audits exit0; every tested norm/QKV/MLP/adapter is bitwise invariant across chunks1/9/32 using E16 HF core states. This excludes those tested inputs, not every possible service activation.
1. Purpose: find the earliest numeric divergence between sequential target evaluation and packed verification on identical token IDs and causal KV prefixes.
2. Steps: existing native oracle adds a native Triton decode backend with independently built causal CSR per token; replay one saved prompt plus continuation as chunks1 and8. Compare prelude, all32 target core outputs, final logits and each attention Q/K/V/output by layer/token.
3. Scope: native_r32_oracle.py diagnostic only. No production algorithms, tolerance, model depth or weights changed.
4. Success: retain complete exact/error counts and first differing layer/token/operator; all-exact means investigate scheduler/private-slot behavior next. This is a diagnostic and cannot stand in for service parity.
5. Risks: isolated backend lacks production allocator/CDB; its sequential and packed paths share the native attention operator, so this tests packing/numeric behavior rather than independently proving attention mathematics.
6. Validation: compile/diff, Git sync, fresh idleGPU3 one model at a time; immutable E16 fixture, invariant GEMM env, sourceSHA and output JSON retained under e30.

### E30 result / E31 focused arithmetic trace plan

- Commit596339770: isolated native target packing reproduces differences without CDB scheduler/private allocator: Raven first affected token4, after core recurrence5; Huginn token10, after recurrence7. Earliest chronological attention discrepancy is already in Q/K/V (Raven coreblock4 atdepth5; Huginn coreblock2 atdepth7); preceding attention outputs match. Therefore focus on arithmetic between those attention calls rather than changing KV ownership speculatively. Diagnostic processes exit0; all GPUs released.
1. Purpose: identify the first exact operator that diverges on the reproduced actual model trajectory.
2. Steps: attach diagnostic forward hooks to norm/linear modules in the immediately preceding and first affected core blocks, at the exact recurrence. Capture identical-position input/output for sequential versus packed execution.
3. Scope: existing native_r32_oracle.py only; no production changes.
4. Success: component input/output error counts identify whether a norm, projection, activation-adjacent input or other transition first changes. No tolerance or gate changes.
5. Risks: hooks add synchronization/memory and are diagnostic-only; do not report timing. Hooks copy tensors and return no replacement values.
6. Validation: compile/diff, Git sync, freshGPU3 run both existing packed audits, inspect focused records before proposing a production correction.

### E31 result / E32 reproducible norm trace plan

- E31 diagnostics complete but first divergence moves (Raven becomes exact in that run). Audit identified a diagnostic reproducibility bug: ServerArgs chose a fresh unspecified serving random_seed, overriding the earlier torch.manual_seed for the position-keyed initializer. Production service drivers already explicitly use seed0. Do not attribute changed E30/E31 locations to hooks or claim a fixed root cause.
1. Purpose: pin diagnostic serving seed to0 and capture all norm boundaries, avoiding a stale focused location from a different seeded trajectory.
2. Steps: native oracle explicitly publishes random_seed=0; diagnostic hooks record input/output of every checkpoint norm at every recurrence. Report rows where the norm input is bitwise identical but its output differs across packing.
3. Scope: native_r32_oracle.py only; no production or quality criterion changes.
4. Success: reproducible first divergence and a concrete causal operator observation. Preserve E30/E31 evidence with their unspecified-seed limitation.
5. Risks: extra diagnostic buffers are not benchmark memory; per-row exact comparisons require retaining full tensors until both paths finish. No hooks replace values.
6. Validation: compile/diff, Git sync, freshGPU3 sequential models; repeat fixed-seed diagnostic if needed, record seed explicitly in output.

## User correction / E33 performance restoration

- User explicitly stops E28/E29 and subsequent operator-shape/zero-ULP audit branch. Stopped own E32 wrapper2869849 and child2870445 only, after identity check. No external job touched. No further operator audit iterations.
- New acceptance: rare greedy differences may pass only with recorded low-margin BF16 1-ULP evidence. Preserve raw mismatches; do not simply relabel all differences. No invariant GEMM in quality or performance runs. E9/E17/E28 invariant throughput is withdrawn from official comparisons.
1. Purpose: restore fused native BF16 execution and default full-depth AR graphs, then optimize LCS traffic and finish LCSH promptly.
2. Steps: fused Raven norms/MLP/RoPE; fused Huginn complex RoPE+bias while preserving architecture; stream latent default and adaptive split-K; AR CDB opt-in. Default MQ fast path, model-specific dec2/dec0, current-depth R32 draft KV. Remove obsolete audit extensions and stop invalid capacity doubling.
3. Scope: existing raven config/model, triton backend, recurrent selector, LCS policy/worker/info, MQ wrapper, existing validation/sweep drivers. Retain E10/E12/E19/E25 correctness fixes and historical artifacts. No new production file family.
4. Success: native cuBLAS/Tensor Core execution verified by clean environment; service correctness with explicit 1-ULP adjudication; A12 AR and LCS key points meet user targets. No claim before measured. Follow with direct bank KV addressing/MQ9/CDB common-runtime optimization, then LCSH.
5. Risks: fused BF16 arithmetic may differ at near-ties; stream RNG behavior retained. MQ shared-prefix reductions require numerical validation, no target-depth approximation. Capacity limits remain distinct from CUDA OOM.
6. Validation: compile/diff, Git sync, fresh idle allowed GPU; separate clean processes. Start AR Ouro2K B1/16, RavenB1/32, HuginnB1/8 and LCS OuroB1/8/16; no invariant flags or hook environment. Full scan only after throughput/quality gates.

## E34 compact plan: remove pipeline KV traffic and CDB staging overhead

1. Purpose: meet the requested throughput targets without abandoning mixed-depth ownership or fused Tensor Core math.
2. Steps: Ouro MQ reads/writes request-bank KV in place via owner/depth strides; one fused current-phase KV store and accepted-only commit, no full-bank gathers. Reuse target embedding onTP1. Replace CDB whole-row tensor expression with one length-masked mapping kernel; capture prelude and fuse replay metadata/state staging.
3. Scope: existing LCS files, attention/commit kernels, timeline_pool.py/recurrent_runner.py; no new production files. E33 calibration source remains frozen remotely until own jobs finish.
4. Success: no per-tick full ver/spec KV copies; clean native throughput at user thresholds, dynamic ownership/stop checks and BF16 low-margin adjudication. Keep debug exact path optional only.
5. Risks: bank row/depth strides and stale ownership; accepted-only publication must stay intact. Captured injection lifetime must survive subsequent graph replay. Do not remove necessary ownership copies.
6. Validation: compile/diff and focused ownership tests appropriate to changed addressing; actual native GPU calibration and CDB service runs without invariant. Stop redundant audits; proceed to MQ9 and LCSH after key gates.

### E33 calibration result

- Commits4473cdaad+812880c09, native BF16/no invariant:2K B1 AR Ouro36.8183,Raven33.4892,Huginn12.6231tok/s. Single-request restoration meets user thresholds.
- Large-B cells invalid: all-but-last requests completed before final admission; no full-B decode figure claimed. Remove the task driver's artificial max_total_tokens cap and retain normal memory-fraction pool sizing for remeasurement. Do not change production admission to hide this.
- Ouro LCS init failed due a leftover `rounded_score` line after removing the old SIMT correction; fixed in E34 before GPU validation. No LCS performance claimed from E33. All own jobs completed and allowed GPUs0MiB.

### E34 results / E35 compact execution plan

- Commit f8b23be3a: direct-bank CDB ownership oracle 24/24 passed. Native Ouro 2K LCS B1/B8/B16 = 110.9361/443.7353/569.8032 tok/s, gamma 3.0976/2.9364/2.9195. Below requested thresholds; no completion claim.
- Ouro quality strict 15/21, mixed-depth verified. All six first divergences have the AR token within one BF16 ULP of the candidate top logit (gap .009726.. .088285, ULP .125). Raw strict results remain intact. Subsequent tokens have different conditioning prefixes and are not independently adjudicated.
- Large-B AR remains invalid after removing artificial KV cap. No full-B throughput reported. Test one spare request slot while preserving actual client concurrency and barrier validity.
1. Purpose: close the remaining scheduling/attention overhead, with native fused BF16 and the corrected quality gate.
2. Steps: reserve one benchmark admission slot; persist separate first-divergence ULP evidence; specialize homogeneous phase graphs to skip irrelevant transitions/publication; R32 shared-prefix MQ9 and draft-only prelude/readout where target output is unused.
3. Scope: existing lcs_worker/info/utils, existing attention kernel file, existing validation/sweep scripts. No new production file family or shape-audit code.
4. Success: valid full-B AR intervals; LCS throughput targets and mixed-depth ownership intact; strict and adjudicated quality recorded separately.
5. Risks: private KV addressing, phase-specific graph state and sampling proposal lifetime. Mixed phases retain generic safe path; no verifier depth approximation. Unexplained or non-low-margin mismatches remain failures.
6. Validation: local syntax/diff; Git sync; idle A12 GPUs only. Focused actual GPU shared-prefix numerical check and service quality, then native isolated throughput. Profile only if the remaining measured overhead requires it. LCSH is next after these gates.

### E35 observed results / E36 bounded optimization plan

- Native AR admission with B+1 service slots and B actual clients fixes complete-batch measurement: Ouro2K B16=257.5743, RavenB32=641.3344/B64=847.8928, HuginnB8=70.2784tok/s. No retractions; decode intervals valid. Earlier B-slot intervals remain invalid, not overwritten.
- Commit38a4b1f46: MQ9 12/12 GQA64/MHA96 eager/graph cases, including >2**31 addressing, passed against independent causal CSR; max absolute BF16 error .0078125. R32 pipeline eager/graph ownership checks passed. Ouro B1=115.6917, B8=442.2181; higher-B and R32 sweeps still running. Ouro corrected BF16 quality gate exit0, raw strict parity retained.
1. Purpose: close remaining large-batch throughput gap without new numerical audits.
2. Steps: use64-wide KV tiles for shared MQ; coalesce full-depth CDB AR when all work starts at depth0 with no queued/chunked prefill; add explicit position-initializer option only to paired R32 quality tests (production/performance default stays stream).
3. Scope: existing attention kernel wrapper, recurrent runner/scheduler, existing validation driver.
4. Success: key Ouro throughput thresholds, dynamic CDB continues when interleaving is required; quality records keep raw and boundary outcomes separate.
5. Risks: full-cycle graph changes injection/output lifetimes and scheduler depth advancement; preserve existing staged path for mixed depths/prefill. Tile reduction can change BF16 near-ties, handled by the authorized evidence gate.
6. Validation: syntax/diff, Git sync only after current sweeps finish; isolated native Ouro2K B8/B16 and4KB8, R32 quality with explicit initializer override, CDB AR smoke. No invariant hooks or operator-shape audits.

### E36 result / E37 final native-head calibration

- Commit50c6e2146: all three quality services pass the explicitly authorized BF16 first-divergence gate (Ouro5/1768,Raven6/1768,Huginn2/1349 first divergences); strict ledgers remain unchanged. R32 tests explicitly use position initialization; production/performance default is stream. Ouro explicit CDB-AR smoke also passes the boundary gate.
- Ouro whole-cohort2K B8/B16=449.1667/579.8685tok/s. Fixed-B live interval=485.5292/674.8241;4K B8 fixed-B=392.1873. These definitions are not interchangeable. Standalone reference loops until sum(committed)>=B*128, continuing fast requests; service stops each request at128 and includes declining concurrency.
1. Purpose: finish native serving defaults and report both fixed-cohort and whole-request throughput honestly.
2. Steps: remove benchmark-only forced FP32 LM-head output; use ordinary BF16 target output in AR/LCS, optional FP32 diagnostic flag only. Add explicit full-B live-window throughput alongside existing decode/E2E measures; retain all raw events.
3. Scope: existing validation/sweep drivers only; no model/operator rewrites.
4. Success: paired BF16 quality remains within accepted boundary criterion; native2K/4K key-point throughput, with both definitions visible. This is the last head-format calibration, not a zero-ULP pursuit.
5. Risks: BF16 output quantization can change argmax at ties; record raw strict differences and first-divergence margins. Do not silently promote fixed-B throughput to whole-cohort throughput.
6. Validation: syntax/diff; Git sync; separate clean engines at key Ouro points and all-model quality; no invariant environment. Preserve prior FP32-output records as explicitly labeled configurations.

### E37 result / E38 paired-reference correction

- Native BF16-output calibration: Ouro2K B1 whole/live=115.824;B8=452.009/495.753;B16=612.165/679.654.4K B8=351.934/393.256tok/s. Preserve both windows. The short shared-MQ performance scan found only small tile/split differences; do not start another operator tuning branch.
- BF16 boundary evidence exposed a script bug: topk order among tied maxima is not argmax's lowest-ID order. Ouro static-3 has AR549/LCS506 both22.375;static-7 AR8927/LCS8443 both16.75;Raven dynamic-7 AR1789/LCS362 both20.5. Raw strict mismatches are real, but these three adjudication failures are tied maxima, not missing evidence.
- Reference-input mismatch identified: original Ouro uses four saved CoT trajectories (concatenated pairs, then truncated); R32 uses p10 build_prompts_len (two LongBench prompts plus two retokenized Ouro trajectories). Earlier SGLang calibration uses independently constructed AIME prompts. It is invalid to infer a kernel regression from acceptance/throughput differences between those workloads.
1. Purpose: use exact reference token IDs for the requested original-table comparison and fix tied-max evidence handling.
2. Steps: accept a candidate present in topk at the maximum value, regardless of topk order; regenerate original benchmark fixture data using the read-only original builder and original tokenizer environment. No target/operator changes.
3. Scope: validation driver and task data/record only. Existing benchmark directories remain read-only; generated fixtures/results live under the task artifact directory.
4. Success: original-reference token inputs recorded with source/data hashes; native clean AR/LCS key-point comparison meets quality and performance criteria on paired inputs. Keep the new AIME service workload as separate quality/CDB coverage.
5. Risks: do not apply a second chat template to already-tokenized trajectory prefixes; record provenance and preserve their exact IDs. Distinguish fixed-B live windows from per-request128-token completion.
6. Validation: syntax/diff, Git sync after own jobs finish; replay adjudication from unchanged E37 raw logs; isolated reference-matrix key points. No new numerical diagnostics or invariant modes.

### E38 result / E39 LCSH implementation plan

- Exact reference fixture hashes: Ouro47df8be5bd52db10f68483980e22019a989fe32a9d260bc726e05ef790c0ec40;Raven0d0aa5c01f31e75a7eb9b3a452cbdc1a56cee82b2493a7434a9f7520931a2f23;Huginn7965fb761fb145599d382e98f928be435a9ce87409db632df389d38af3e1f18a. Original tokenizer environment and builder/data hashes saved in each fixture.
- Three-repeat Ouro fixed-B medians:2K B1=127.91,B8=518.20,B16=677.92;4K B8=460.05tok/s. All requested fixed-B thresholds met. Whole-cohort medians separately:127.91,458.16,610.32,454.77. B16 first whole-cohort repeat290.69 is retained as a tail-latency outlier (possible lazy graph capture; not yet proven); do not hide it. Native quality E37 tied-max-corrected ledgers all pass, strict failures retained. GPU task slots released0MiB.
1. Purpose: implement canonical LCSH immediately, preserving LCS performance and clean single-draft residency.
2. Steps: register LCSH; load exactly Base_10k or one override checkpoint using existing DFlashDraftModel/GatedMarkovHead; budget draft KV with target pool; capture final target hidden taps, publish only accepted context KV; Q_VER8 with LCS head reuse and DFlash/DSpark prefix-conditioned tail, skip full heads, batch only requests needing tail. Reuse existing graph pools and owner staging.
3. Scope: lcs_worker.py/lcs_info.py/lcs_utils.py for Hybrid logic; minimal registry/args and generic model/recurrent hidden-feature hooks, existing KV kernel file for masked context stores. No new production file family.
4. Success: Ouro independent Base_10k/B3b service quality (single/static/dynamic/reuse), native clean throughput and graph replay evidence; target-only LCS remains free of draft modules/weights. Extend checkpoint/model policy to R32 after Ouro path validates.
5. Risks: rejected context publication, borrowed feature lifetime across graph replays, head conditioning positions, sampling proposal law and draft memory accounting. Reuse full target verify; no target approximation or mixed draft checkpoints.
6. Validation: syntax/registration/strict checkpoint loading; isolated A12 idleGPU; quality first with raw and1-ULP ledgers, then reference-matrix performance in separate clean engines; full-B and whole-cohort/E2E retained. R32 extension follows with matching checkpoint architecture, no retraining.

### E39 result / E40 draft initialization fix

- Both Hybrid services fail before serving: draft Module.to(BF16) casts the RoPE table, while native fused RoPE requires FP32. No quality/performance result exists for E39 Hybrid. LCS direct-bank and R32 ownership regressions both exit0.
1. Purpose: satisfy the native fused RoPE buffer contract.
2. Steps: preserve original FP32 tables across draft weight conversion; no recomputation or BF16-to-FP32 roundtrip.
3. Scope: HybridDraft initialization in lcs_utils.py only.
4. Success: both independent Hybrid services initialize and complete the existing quality matrix.
5. Risks: shared rotary modules may alias tables; preserve original references consistently. Target weights and pure LCS remain unaffected.
6. Validation: syntax/diff, commit/push/pull after E39 exits; repeat Base_10k/B3b service quality with raw parity, BF16 boundary evidence and CDB profiling. Native kernels only.

### E41 R32 Hybrid adapter plan (E40 quality running independently)

1. Purpose: extend the same LCSH path to the existing Raven/Huginn trained drafts, without retraining or loading a second draft.
2. Steps: strict checkpoint mapping into native DFlash layers, learned mask/slot embeddings and Huginn width projections; per-request prelude/depth8/16/24/32 features; accepted-only context publication; GQA prefix/tail addressing. R32 reference conditions on known token embeddings, without Ouro shallow hidden context.
3. Scope: existing lcs_* trio, one scheduler feature callback, existing MQ kernel. No target model changes or new file family.
4. Success: both models initialize with matching weights and pass single/static/dynamic/reuse quality; dflash/dspark ablation explicitly disables/enables the same checkpoint's Markov head.
5. Risks: mixed-depth feature ownership, GQA head indexing, draft normalization/embedding scale and context lifetime. Preserve target full-depth verification and default stream RNG; quality initializer override remains explicit.
6. Validation: syntax/diff, strict weight key/shape load, GQA numerical/ownership check, clean idle A12 GPU quality for both variants before throughput. Do not synchronize source while E40 model processes are active.

- E40 commit5624500b7: Ouro Base_10k and B3b services both exit0. Each passes21/21 authorized boundary decisions, raw strict14/21, seven first divergences over1768 reference tokens; all <=1BF16ULP with unchanged stop reasons. Later divergent-prefix tokens are not independently adjudicated. Both GPUs released0MiB. Proceed to clean reference throughput; E41 adapter retains native target math.

- E41 native GQA/MHA Hybrid MQ eager/graph4cases passed (maxabs .006952). Initial Raven quality did not launch: strict GPU guard observed1MiB; later snapshot0MiB, retry on same GPU. Initial Huginn AR rejected8192 context beyond checkpoint4096 before model load; retry quality explicitly4096, as prior E37. No source change or weakening GPU guard. All original failure logs retained; retries use separate directories. Ouro performance continues untouched.

### E42 startup graph preparation plan

1. Purpose: remove request-time lazy capture for configured greedy batch/phase combinations; first-repeat whole-cohort tails must not pay graph construction.
2. Steps: capture all fixed-phase greedy graphs alongside the generic mixed-phase graph during initialization. Keep sampling/on-demand unconfigured buckets explicit.
3. Scope: lcs_worker.py graph initialization and argument help text only; no model/math changes.
4. Success: configured greedy serving creates no new phase graphs; first/repeated whole-cohort throughput becomes stable without harming full-B throughput.
5. Risks: increased startup time and persistent graph scratch; report graph memory and preserve independent clean capacity measurement.
6. Validation: syntax/diff and A12 isolated Ouro Base/B3b B16 repeats, R32 DFlash quality and DSpark regression after E41 completes. Native BF16 only; no new numerical audit.

- E41 DSpark: Raven boundary21/21, raw strict15/21,191 mixed dispatches; Huginn same-stop boundary20/21, raw strict16/21,268 mixed dispatches. Huginn single-0 first divergence index17 is exactly1ULP (19.375 vs19.25), then candidate ends89tokens vs AR budget128. Candidate last token65505 equals checkpointEOS, full-target top1=24.125 vs next17.625, emitted at final verified span generated85/count3. This is a valid different branch termination, not strict stop parity.
- E42 validation addition: preserve original strict and boundary-plus-same-stop gates unchanged; add a separately named branch-aware gate for the authorized near-tie allowance. Different termination requires no earlier legal EOS and evidence of exact request budget or a legal EOS that is top1 in the full-target trace on the candidate's own branch. Unknown divergence remains failure. Report all gates independently; never claim subsequent different-prefix tokens match AR.

### E42 result / E43 final matrix configuration

- Startup phase capture removes Ouro B16 first-repeat whole-cohort cliff: Base554.19/556.91tok/s, DSpark559.12/556.49; fixed-B Base606.21/609.96, DSpark644.43/641.18. PeakGPU73.74/73.79GiB. Hybrid remains slower than LCS at this point; do not claim universal Hybrid benefit.
- R32 DFlash quality: Raven same-stop and branch-aware pass (5 first differences); Huginn branch-aware pass (3 first differences), same-stop remains false. Preserve raw ledgers and checkpoint ablation labels.
1. Purpose: complete exact-reference matrix and safely test Huginn4K+128 beyond its4096-position checkpoint table.
2. Steps: add explicit runtime max-position override to existing drivers; checkpoint frequencies0..4095 remain copied exactly and additional positions use the same RoPE base. Add reference-fixture/length and concurrency options to existing quality driver for long-context paired tests.
3. Scope: validation/sweep drivers and task artifacts only; no target model/source math changes or checkpoint edits.
4. Success: paired long-context quality before extended Huginn4K throughput; all methods remain separate processes, immutable reference token IDs recorded, capacity failure classified accurately.
5. Risks: extended positions are extrapolation beyond checkpoint context, reported as a distinct runtime setting; do not conflate KV admission limit with CUDAOOM. Limit quality concurrency to an actually admissible full batch.
6. Validation: syntax/diff and command serialization; Git sync after running E42 jobs finish. Huginn4K B1/static4/dynamic4 with explicit8192 position table and paired position initializer, then native-stream performance. No invariant modes or retraining.

- E43 runtime source frozen at8874324d4 (production code unchanged from4d4005e15). Driver-only E43 pull occurred while the E42 Ouro AR controller continued with its already-imported E42 command builder; arguments/model/runtime code are unchanged for its cells. Per-engine launch manifests retain actual launch HEAD; controller provenance remainsE42. No running server was stopped for synchronization.
- E43 Huginn4K DSpark quality exit0: same-stop and branch-aware gates pass,5 first divergences. Runtime max_position_embeddings/context_length8192; checkpoint freq buffer shape[1,4096,1,48,2] verified read-only, first4096 entries preserved by native loader; positions beyond4095 use the same RoPE base. This is explicit context extrapolation, not a claim about original4096-only support.
- Initial capacity brackets2K: OuroLCS B16 succeeds/B24 admission-limit, configured full-depth44908tokens (approxB20); DFlash43337 andDSpark43285tokens (approxB19). Refine between last measured successful B and this bound after broad sweeps; never relabel admission limits as CUDAOOM.

### E43 capacity refinement and report plan (runtime frozen)

1. Purpose: close the measured maximum full-batch capacity and publish the complete multi-method comparison.
2. Steps: after each existing queue exits, read its configured token capacity; measure the largest predicted admissible 2K batch and the next integer batch in fresh independent engines. Fill Ouro AR B2 and its capacity endpoint. If the predicted endpoint fails allocation, narrow downward from the last successful point. Preserve all failures.
3. Scope: existing sweep driver arguments and task evidence/report only; no production implementation or operator changes.
4. Success: each model/method has a measured last-success boundary, peak observed throughput, raw repeats, and a separately classified admission/CUDAOOM/KV failure. All original matrix points are retained or explicitly marked unavailable.
5. Risks: graph scratch and private verification slots may lower practical capacity relative to the token-pool bound; admission rejection is not CUDAOOM. Whole-cohort, live-B and standalone timing/acceptance definitions must remain separate.
6. Validation: fresh0MiB allowed GPU before every engine, native BF16, identical reference fixtures and128 generation tokens, two repeats; audit launch manifests, completion statuses and final GPU release. Aggregate raw quality/CDB profiles and results without changing pass criteria.

- E43 real Raven LCS/Hybrid B48 CUDAOOM occurs during phase graph startup with mem-fraction0.90; e.g. LCS attempted188MiB with50MiB free and6.01GiB private graph pools. This is distinct from configured token admission. Supplemental capacity plan: after current capacity queue finishes, use the unchanged driver/runtime with mem-fraction0.80 on Raven B48/64/80 to reserve graph headroom. Scope is launch configuration only; retain0.90 results unchanged and label both budgets. Success is measured usable larger B or a recorded failure, not an assumed maximum. Validate fresh0MiB, native BF16, separate engines/two repeats/exact fixtures. No new implementation branch.

- GPU6 becomes0MiB after exact AR bounds (Ouro20/21, Raven82/83, configured KV limits). Use this otherwise idle slot for the existing long-context quality plan on Huginn LCS and DFlash, complementing the completed DSpark case: exact4K reference fixture,position initializer,context/RoPE8192,1+4+4+4 requests, same BF16 boundary/branch-stop gates and CDB profile. No new scripts or runtime changes; independent engines on GPU6 while performance queues continue on other allowed cards.

- Huginn4K LCS quality exit0, boundary/branch-stop both pass,3 first divergences; DFlash quality exit0, both pass,5 first divergences. GPU6 returned0MiB. Reassigned only the idle CPU capacity dispatcher3127615 after verifying its command, zero children and pending DSpark completion flag; no model/evaluation process was signalled. New GPU6 dispatcher3206226 handles Huginn AR/LCS/DFlash bounds, GPU3 dispatcher3206227 waits for existing DSpark sweep then handles its bound. Runtime unchanged.

### E43 final closure (native BF16 runtime frozen)

- All planned broad matrices, exact0.90 capacity refinements, Raven0.80 graph-headroom sweeps and Huginn4K quality extensions completed. Final snapshot185cells:137ok,27configured_kv_capacity_limit,21cuda_oom. Original23(L,B) points×4SGLang methods=92/92successful. No invariant flags, every launch recorded0MiB, target-only AR/LCS, noFloodgate, exactly2×128-token repeats, valid decode intervals and acceptance ledger identities audited.
- Quality12cases/228requests:166strictly identical,62first divergences over17553reference output tokens, all first gaps<=1BF16ULP. This normalized first-divergence count is not whole-sequence token accuracy. Huginn short Hybrid same-stop gate failures remain visible; separate legal-target-branch EOS/budget proofs pass. All three Huginn4K variants pass same-stop/boundary gates. Kernel/ownership24+2+4cases passed.
- Main0.90 2K exact boundaries:Ouro AR/LCS20success,21KVlimit;bothHybrid19/20. RavenAR82/83KVlimit;LCS/bothHybrid32success,33startupCUDAOOM. Huginnall4methods11/12KVlimit. Raven0.80 all3spec methodsB64success/B80CUDAOOM;intermediate65..79notexhaustivelytested. AtB64whole-cohortLCS1118.17,DFlash1015.86,DSpark1034.61tok/s. These budgets are reported separately.
- Ouro2KB16nativeARwhole269.58/live274.97;LCSwhole604.55/live671.00. Do not claim whole-cohort650target passed. OuroLCS2KB20whole675.58/live737.62;HuginnLCS2KB11whole166.43/live188.42. Hybrid not universally faster thanLCS.
- Final GPU release check2026-12-02T17:39:18.872325Z:allowed0,1,2,3,6all0MiB;4,5,7neverassigned. No active model/evaluation was interrupted. ExistingSSH masters retained. Runtime tested at8874324d4 (production unchanged from4d4005e15);final evidence-only commit does not alter runtime.
- Deliverables:RESULTS.md full original+SGLang tables,sglang-results.csv,evidence/native-hybrid matrix/quality/kernel/audit/completion files,changed-files.txt. Strict/parity limits, sampling/multiTP restrictions, Huginncontext extrapolation, R32stream-vs-position initialization, different acceptance/timing denominators are explicit. No production-branch promotion or newdiffusion training.

### E44 supervision-4: one-shot cycle profile before targeted fixes

Budget: user explicitly waived the iteration cap; preserve E44 numbering. User requests no invariant or operator-shape audits. Existing source7b96988fc and native E43 results are retained.
1. Purpose: attribute Ouro Hybrid B16 cycle cost, then repair the three identified throughput defects without restructuring the runtime.
2. Steps: E44 opt-in CUDA Event scopes for tail/phase replay, feature snapshots/projection and append_context; one2K B16 profile. Next candidate implements phase0 pivot and position-aligned greedy head/context reuse, fixed-phase feature/logit narrowing, short known-context KV, R32 coalesced K and out-of-loop tail masks, no padded vocab laws.
3. Scope: existing lcs_info/worker/utils, Ouro feature capture interface and existing attention kernel. Existing validation drivers/oracles may receive focused regressions; no new production family.
4. Success: correct token/context ownership under early pivots and request reordering; three-model quality/CDB under existing BF16 boundary policy; both Ouro Hybrids consistently above paired LCS at2K B1/8/16 and4K B8. Only then full matrix/capacity sweep.
5. Risks: archive features must match token position and branch; exact target KV remains isolated; generic mixed-phase and fixed-phase graphs must agree; instrumentation must be disabled for throughput.
6. Validation: local AST/diff; authorized Git push/pull to A12 via existing live X5/A12 masters; fresh0MiB allowed GPU only; one Event profile, kernel/ownership regressions, service quality/CDB, key-point paired repeats, then complete clean-process sweeps. Sampling reuse remains conservative unless separately proven. A12 remains the user-designated paired hardware.

### E45 targeted implementation (E44 profile runs on unchanged remote source)

Apply the supervision-4 plan as one candidate: Ouro greedy phase0 mismatch pivot; complete greedy suffix/archive/chain reuse with aligned feature provenance and validity masks; fixed-phase feature capture and draft-only middle logits; onlythree shallow known-context slots projected in Ouro tail; R32 coalesced K load and separate tail block, no padded vocabulary tensors. Exact target verification/commit stays full depth; sampling reuse remains conservative. Add focused reuse/feature ownership cases to the existing oracle. Validate AST/diff, kernel/ownership, three-model service quality/CDB, then key points before any full sweep. Missing feature slots are explicitly masked, never filled with unrelated stale context.

E44 result: optional events on A12 source9574250f9 show real B16 workload primarily MixedCycleGraph phase=None, median18.1673ms/replay (276 captured-B16 samples; active rows not separately logged). Tail groups mostlyB4 median1.6968ms. Five feature clone scopes total~0.037ms; shallowproject~0.0553ms,committedproject~0.0604ms,append_context~0.1546ms. Do not manufacture four homogeneous B16 phase timings from mixed dispatch. Evidence:supervision4/profile-before.json; full server log remains remote e44/ouro-dflash-profile.

E45 source4462035fb: local AST/diff passed; Git push/pull complete. A12 kernel/ownership results all passed:27ownership (including2Hybrid mixed/capture early-pivot cases and1aligned-reuse case),12privateMQ (including64-bit offsets),4HybridMQ with physical3-slotheadbuffers,2R32pipeline. Evidence:supervision4/kernel-ownership-e45.json. GPUs0,1,2,3were0MiBbeforetestsandreturned0MiB. Service quality queues launched on1/2/3, sequential independent AR/candidate engines for each method. Huginn initial8192context invocation failed in pre-load configvalidation (checkpointnative4096); preserved logs and restarted short-prompt quality with explicitcontext4096 after originalqueueexitandGPU3idle. This is a launch-configuration correction, no source/modelchange. No invariant, no training interruption, no protecteddirectorywrite.

### E46 preserve the CDB prefill capture contract
Purpose: E45 Ouro Hybrid captured all graphs but first prefill failed with `LCSH prefill did not preserve final target hidden taps`; recurrent_runner.advance relays features only when capture_current_loop is enabled. Steps: restore HybridDraft's prefill flag and save/restore that flag around phase-specific decode capture. Scope:lcs_utils.py,lcs_info.py,existingcdb_oracle. Expected:prefill still receives final full-depth taps while fixedphase0 performs no feature clones; noR32/pureLCSchange. Risk:global model flag must not leak across graph capture or later prefill; oracle explicitly checks restoration. Validation:AST/diff,existingownershiporacle,rerunOuroHybrid servicequality then keypoints. Existing R32 quality and pureLCS measurements continue without interruption; their runtime unaffected. E45 threepureLCSqualitycasespassedboundary/branchstopandmixeddepthgates(Ouro6,Raven4,Huginn3firstdivergences). PreservefailedOuroHybridandHuginnlaunchlogs.

E46 validation/status:27ownershipcasespassedincludingprefillflagrestoration. All9shortservicecasespassedbranch-aware1ULPqualityandmixed-depthgates. HuginnDSparksame-stopgatefailedafteranallowedlow-marginbranchchange;retainbothoutcomes,neverlabelstrictparitypassed. OuroDSparkfirstinvocationomittedrequiredBase_10karchitectureconfigdirectory;failedbeforeload,candidateunchanged;rerunwithdraft-model(config)+draft-checkpoint(singleweightbundle)passed. Originalfailedlogsretained.

E46 measuredkeypoints:OuroLCS2KB1/8/16whole128.18/458.65/603.51,live128.18/519.06/668.49;4KB8whole453.17/live457.89. OuroDFlash2KB1/8/16whole182.35/476.91/602.23,live182.35/571.03/675.84;B16gamma4.1639versusE43=3.7560. ThereforegammafixworksbutB16significantly-faster-thanLCSaspirationNOTmet. RavenLCS2KB32whole1069.88versus992.02(~7.8%);HuginnLCS2KB1/8whole37.28/130.26roughlyunchanged. OptionalEventprofile66c280111reportsactiveB16mixedphasereplay18.7976ms;fixedphase0hasnofeatureevents,3-slotcontextKVverified. Fullprofilelogremotee46/ouro-dflash-profile;compactevidenceprofile-after.json. ExistinghosttimingflagoneB16runseparateshostcostwithoutnewdiagnosticscript/operatoraudit;excludeitfromperformancetable.

Validation-plan update based on evidence: keep unmet performance aspirations explicit rather than claiming the fixes prove them. As requested, after the three source fixes and three-model quality/CDB regression, freeze66c280111 and execute the remaining original matrix plus clean-process2Kcapacitypoints. Reuse completedE45/E46keycellswithsamealgorithm/sourcebehavior;donotrerununchangedcells. Eachenginechecks0MiB;AR/LCSloadsnotdraft,Hybridonlyitsselectedbundle. GPU0OuroAR/LCS/DFlashremaining,GPU2OuroDSpark+RavenAR,GPU3RavenDFlashandcapacity,GPU6RavenLCS/DSpark,GPU1Huginnremainingafterall3longcontextqualitycases. Alljobsretainoriginal128generation,2repeats,0.90KVbudget;Raven0.80capacityextensionseparatelylabeled. Stopadmissionlimitsinstead ofunboundedbatchdoubling;onlyactualCUDAallocationfailuresareOOM. Do notforceallocationerrorsbyhidingadmissionfailures. Noadditionalruntimecandidateorformalbranchpromotion.

E46 quality closure:12cases228requests169strictmatches,59firstdivergencesover17514referenceoutputtokens;all12branch-aware1ULP/CDBgatespassed. HuginnshortDSparksame-stopgatefalseisretained;all3Huginn4Ksame-stopgatespassed. Qualitydetailsandphaseprofiles:supervision4/quality-complete.json. HostB16diagnostic62samplesmediancontrol0.3233ms,wait20.3262ms,total20.6457ms;nojustificationforanotherCPU-schedulerrewrite. Freeze66c280111.

Capacity refinement plan (existingdrivercommands,no production source change):E46RavenLCSB33nowpasses,soE43B32boundarycannotbereused. After each assigned GPU's current matrix finishes, use onlythatidleGPUtoextendandbinary-refineRavenLCS/Hybrid0.90and0.80boundstoanadjacentsuccess/failurepair. Scope:benchmark orchestration and evidence only; same128tokens/tworepeats/currentSHA/checkpoints. Success:largestmeasuredsuccessandB+1classifiedbyactualevidence;realCUDAOOMdistinctfromKVadmissionlimit. Risk:transientNVML1MiBmustnotbypassguard;waitfor0andpreservefailedlaunchattempts. A12GPU6one4Klaunchwasblockedat1MiBbeforemodelstartup;originalqueueexited,andonlyremainingjobswererestartedafter0MiBwithunique retry directory. Preservethatrowaslaunch_guard_attempt,notinferenceerror/OOM. No active evaluation was interrupted.

Capacity queue assignment update (runtime66frozen): original92matrixcells now complete and GPU1 released. Purpose: shorten final capacity tail; steps: use newly idleGPU1 for DFlash0.80 predicted maximum and adjacent batch from its actual admission-limit.json, while GPU3 finishes0.90. Scope: existing sweep driver commands/evidence only. Success: two measured neighbors reused by the existing refinement controller via its known-results lookup. Risk: avoid duplicate/in-flight same-point writes; unique directories, only0.80 while currentGPU3 is0.90. Validation: fresh0MiB, frozenSHA, nativeBF16/singlebundle/128tokens/tworepeats, record exit flags and preserve all failures. No active process interrupted or runtime change.

GPU1 assist continuation: DFlash0.80 B69success/B70KVlimit completed, GPU1 returns0MiB. Same purpose/scope/risk/validation as prior assignment; measure DSpark0.80 B70 next using its observed152255token capacity (70x2180 exceeds it). This adjacent failure candidate completes before GPU2 finishes its current0.90 boundary, allowing its existing0.80 refinement to reuse it and avoid unnecessary above-limit midpoints. Separate output/exit flag, no process interruption.

Final capacity assist plan: purpose is to shorten DFlash0.90 boundary closure using now-released GPUs, with no algorithm change. GPU6 (matrix exit0/0MiB) measures B63; GPU0 waits its own refine exit0 then measures B62. Existing GPU3 is stillB56 and must measureB64/B60 before reaching these cells, so results are available for known-results reuse. Scope: existing driver only; success: independent2x128-token cells plus exit flags. Risk: preserve sequential ownership and avoid duplicate writers; check current point/absence before launch, all helpers recheck existing results and0MiB. Validation remains frozen66/nativeBF16/singlebundle, exact fixtures, recordedlaunch and final release. No active process signalled.

### E46 supervision-4 final closure

Runtime frozen66c280111; all matrix, refinement and capacity-assist exit flags0.167validcells:142ok,17configuredKVlimits,8realCUDAOOM; one transient1MiBpre-launchguard retained separately. Original92SGLangcells allsuccessful. Eachsuccessfulpoint2x128generationtokens; allowedGPU/0MiB/noinvariant/target-onlyLCS/singleHybridbundle/decodewindows/acceptanceledgers audited, exit0.
Quality12cases/228requests:169strictmatches,59firstdivergencesover17514referenceoutputtokens; all12authorized1ULP/branch-stopandCDBgatespass. HuginnshortDSparksame-stopfailure remains explicit; no claim ofstrictfullparity/samplingvalidation. E45kernel45casespass; E46ownership27casespass. Report/CSV consistency checks:167cells,138standalonerows,92SGLangoriginalrows; localdiffcheckexit0.
Exact2K0.90boundaries:OuroAR/LCS20success/21KVlimit,Hybrid19/20;RavenAR82/83KVlimit,LCS64/65CUDAOOM,bothHybrid62/63CUDAOOM;Huginnall11/12KVlimit. Raven0.80:LCS72/73KVlimit,Hybrid69/70KVlimit. Capacityandwhole/live-Bpeaks are separatelytabulated.
Ouro2KB16gammaDFlash4.164/DSpark4.113 restored; wholethroughput602.2/579.0vsLCS603.5 stillnotstableHybridwin. RavenLCSB32whole1069.9(~7.8%overE43),HuginnLCSB1whole37.3remainsbelow50–57target. Keepunmetaspirationsexplicit; noadditionaloperatorrewrite.
Finalrelease 2026-12-02T19:43:11.159367+00:00:GPUs0,1,2,3,6all0MiB,noactivetaskprocess;4,5,7neverassigned. ExistingSSHmastersretained. Finalcommitisevidence/docs-only;runtimeSHAabove remains measuredsource. No protecteddirectorywrite, diffusionretraining, processinterruptionorformalbranchpromotion.
Deliverables:RESULTS.md,sglang-results.csv,evidence/supervision4/{matrix-progress,quality-complete,audit,completion-state,profile-after,host-after,kernel-ownership-e46}.json andchanged-files.txt. Exactremotecommands/paths/checkpoints/sourcehashes retained per launch; audit andreportgeneration/check commands exited0.
