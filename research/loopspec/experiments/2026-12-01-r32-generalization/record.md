# R32 KV correlation and LCS-v2 generalization

## Identity and budget

- User requests both Huginn-3.5B and Raven-Llama-3.2, R=32, exact forward gate, Part A and Part B, full JSON/report and release of task GPU allocations.
- Status: in progress; Part A complete, candidate 5/10 Part B short greedy/sampling tests passed, full d/K sweep running. No promotion authorized.
- Local branch: loopspec-test; starting SHA: 1fd5341571b1c5b092a3f9b62ed21cd1e8b6ac7d.
- Official LoopSpec reference: 41aa710ed7c9ce908cffa03597be5d1df19d7b56.
- Official LoopCache reference: e8bb649c260dce7ece85958ce1288b131596c74e (read-only /tmp/loopspec-r32-reference/LoopCache).
- Ouro source: A10 /homes/ruoxi07/experiments/loopspec-codesign-20261201/{scripts,results}; exp1_relaxed_kv_acceptance.py and exp1c_lcs_v2_and_quant_sim.py. Local read-only copies in /tmp/loopspec-r32-reference/{ouro_scripts,ouro_results}.

## Six-part plan (presented before code edits)

1. Purpose: test, rather than assume, transfer of shallow/early-recurrence sensitivity and LCS-v2 acceptance/gamma.
2. Steps: complete weight manifest; native/custom 64-token gate for both models; 4–6 real reasoning prompts with 256 generated tokens and 256–384 probes; all core-layer 32x32 K/V cosines and depth/protection scans; 4x128-token greedy and sampling closed loops for LoopSpec, LoopCache and LCS-v2; report and cleanup.
3. Scope: files under this experiment directory (engine.py, gate.py, part_a.py, closed_loop.py, analysis/report and evidence). Official repositories/model files remain unchanged. Code sync only via local commit/push origin loopspec-test and remote Git fetch/pull.
4. Success: gate 64/64 exact greedy and max absolute logit difference <1e-3; complete requested matrices; exact greedy closed-loop output/stop alignment; actual normalized proposals and residual rejection distributions; all requested gamma/KV/FFN/acceptance metrics, even when results are negative.
5. Risks: random initial latent and blockwise versus sequential rounding; Huginn complex RoPE and double final norm versus Raven Llama RoPE/GQA and single final norm; coda readout overhead; branch causal ownership, stale draft pruning; unsupported claims of physically fused traffic from logical simulation counters.
6. Validation: py_compile locally; GPU runs on highest-priority available server with explicit Python, git SHA/model source hashes/template/full token IDs/seed/stops/backend. Gamma=32*committed_tokens/all_core_ticks, including warmup/refill/rollback/drain. Logical ideal-shared KV bytes and actual executed reads are separate; no inferred hardware bandwidth speedup. Count prelude/coda/readout rows and adapter work. K=16 plus one/two draft rows exceeds BM=16. All failed attempts retained. Stop code changes at 10/10 without new authorization.

## Host discovery 2026-12-01

- X5 session 99215, socket /tmp/ls-r32-x5.sock; ruoxi@x5; shell PID 2881729. Both model metadata present; weights still downloading at first inspection.
- A10 session 66551, socket /tmp/ls-r32-a10.sock through X5; ruoxi07@a10.mit.edu; PID 1742769. Eight A100-80GB GPUs at 100% utilization: skip for isolated experiments. Existing ~/repo/sglang is ddtree at 398fc2c7261af88b93b772ab1c9d6c4dba612745; preserve it.
- A11 session 11330, socket /tmp/ls-r32-a11.sock through X5; PID 1892168. All GPUs occupied 71–79 GiB, swap full: skip.
- A12 session 98353, socket /tmp/ls-r32-a12.sock through X5; ruoxi07@a12.mit.edu; PID 882063. GPUs 0–6 idle/0 MiB; GPU7 occupied (not ours). Select A12 GPU0, GPU UUID 5a664f81-ad65-8947-c6c2-cbb7b4b50d4e. Host memory available 1.9 TiB, swap used 427 MiB.
- Verified A12 /homes mount: s1-ib:/data_raid5/NFS/home. Both /homes/ruoxi07/models/{Huginn-3.5B,Raven-Llama-3.2} visible; validate shards before loading.
- Python supplied by user: /homes/ruoxi07/experiments/loopvq/2026-11-23-reproduction/envs/sglang-loopvq-test/bin/python. Compatibility library directory: /homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/compat.
- Inputs supplied by user: /homes/ruoxi07/experiments/loopvq/2026-11-30-specvq/aime25-inputs.json. Retokenize source problem text independently with each checkpoint's template; never reuse Ouro IDs as another model's input.
- Model configs: Huginn 2+4x32+2, n_embd=5280, KV heads=55, dim=96; Raven 4+6x32+4, n_embd=2048, KV heads=8, dim=64. Both initialize random latent using truncated normal; control and record it without silently zeroing it.

## Candidate 1/10

- Scope: independently orchestrated prelude/core tick/coda using checkpoint block primitives and replaceable cache lookup by (recurrence, core_layer); native HF reference keeps its own cache.
- Gate: pair RNG state before native and custom calls, preserving checkpoint initialization; compare all vocabulary logits for every one of 64 sequential predictions and every generated token. Additional explicit-state and block/cache tests precede downstream experiments.
- Local py_compile and diff check exit 0; code commit 2c160c96aa. Actual synchronized local/remote SHA a5f2b435d9d73d53ab95b84f6c8c402046af140a includes another ongoing task's later commit; this task's files unchanged.
- A12 r1-raven-gate.log / .exit: exit 1 before model loading because Raven tokenizer has no chat template. Gate not passed; no Part A/B run.
- Environment: dedicated env under /homes/ruoxi07/experiments/loopspec/2026-12-01-r32-generalization/env, Transformers 4.53.1, Torch 2.14.1+cu130 from supplied base env via base_torch.pth. SGLang source resolves to task clone python/sglang, but importing current SGLang in Transformers4 fails (__class_validators__): this is a standalone HF experiment, not SGLang runtime validation.
- Remote clean clone /homes/ruoxi07/repo/sglang-r32-generalization on loopspec-test; original ddtree checkout unchanged. A12 GPU0 became occupied before launch, so selected idle GPU1 (c078abcf-b59b-9999-9e5f-1c89b8ae654c). Wrapper PID 889441 finished; did not load GPU model.
- Model shards: all four Huginn and both Raven files match safetensors header-derived length. Shared NFS confirmed.

## Candidate 2/10

- Fix missing Raven chat template by explicitly labeled Question/Answer completion with native tokenizer special tokens. Huginn retains checkpoint chat template. No invented chat tokens; model input identities identical across native/custom.
- Scope: engine.load_prompts only. Repeat unchanged 4x64 gate for both models, thresholds unchanged.
- First environment attempt r2 failed during optional `kernels` import (new inherited package incompatible with huggingface_hub 0.36); no model forward ran. Removed broad base_torch.pth and linked only torch/torchgen/functorch/triton/nvidia/sympy/mpmath/networkx/jinja2/markupsafe/accelerate/psutil and metadata into dedicated env. No shared environment modified, no source changes; retry r2e2.
- r2e2 wrappers: Raven PID 893580 GPU1, Huginn PID 893582 GPU2, both A12. SHA 499e817d737109c2618af558549f8e32653fd2b1. Both completed first real prompt 64/64 with max_logit_diff=0; additional 3 prompts running at this entry.
- Final r2e2: BOTH models all FOUR prompts 64/64, max_logit_diff=0.0 for every step; both exit 0. Native HF cache and independent custom cache, own token trajectories. Gate JSON copied to evidence/. All gate model processes finished.

## Candidate 3/10

- Add Part A only, reuse unchanged independently validated engine. Four AIME25 problems x256 generated tokens, 64 uniformly spaced probes/problem (256 total). Full layer x32x32 post-RoPE K and V cosine matrices, per-prompt data, native shallow-prefix coda and target-prefix coda distinguished.
- Scan depths 1,2,4,8; native core aligned baseline plus source15,23,31 and cyclic phase16; dec0/L0/L01/early_r1/early_r2/L0+early_r1. Store per-probe top1, exact filtered overlap alpha, raw KL(p32||qd), and aggregate by prompt. Cyclic phase16 explicitly means src=(16+r)%32; phase0 control equals aligned and is redundant. Part B exercises all actual phases.
- Batch different policies at the same probe position; a depth32 check against stored sequential AR logits must pass 64/64 and maxdiff<1e-3 for batched mode. If batch numerical differences fail, run same candidate with --batch-size 1, without relaxing gate or accepting a biased baseline.
- Per-position initial states drawn with native initializer, frozen and passed to native HF via input_states for an additional first64 check. No zero latent, no carried verifier state. Prelude/coda include all physical layers; no fake recurrence dimension for nonrecurrent layers.
- Output artifacts: per-prompt .pt caches stay remote; JSON records full matrices, prompt IDs, trajectories, measurements, time and source/config identity. Abort if prior gate is not passed.
- Result: pending.

### Candidate 3 outcome

- Code commit e0fb111ffaced5aa84b355c9e868f16235adc28c, A12 wrappers Raven 899970 GPU1 / Huginn 899972 GPU2. Logs r3-raven-a.log and r3-huginn-a.log in remote task directory; both exit 1 at first batched probe numeric gate (batch=8, prompt0, probe0, maxdiff=0.125).
- Both first-prompt 256-token native AR trajectories saved to raven-a/trajectory-0.pt and huginn-a/trajectory-0.pt. Explicit initial-state first64 HF gate passed before scan. No substitution results accepted from failed batch run.

## Candidate 4/10

- Planned fallback changes execution behavior to --batch-size 1; counted conservatively as a new candidate. No numerical threshold, prompt, probe, or substitution scope reduced. Existing trajectory reused after prompt identity check. Engine/source unchanged from candidate3.
- Scope: run command behavior only; remaining Part A on same GPUs, followed by Part B implementation in a later candidate.
- Exact remote command pattern: CUDA_VISIBLE_DEVICES={1,2} <task>/env/bin/python -u research/loopspec/experiments/2026-12-01-r32-generalization/part_a.py --model /homes/ruoxi07/models/{Raven-Llama-3.2,Huginn-3.5B} --inputs /homes/ruoxi07/experiments/loopvq/2026-11-30-specvq/aime25-inputs.json --gate <task>/r2e2-{raven,huginn}-gate.json --outdir <task>/{raven,huginn}-a --batch-size 1. Logs r4-{raven,huginn}-a.log/.exit.
- Result: pending.

## Candidate 5/10 preparation (Part B; do not run before Part A completion)

- Scope: new closed_loop.py, sampling.py. Reuse unchanged scalar engine to avoid batch-shape rounding. Real generated branches, strict depth32 verification, immutable canonical prefix and private speculative KV, rejection crop/branch discard.
- LCS: d in 1,2,4,8; K in 4,8,12,16; one serial draft row (two-row scheduling is optional), deterministic intermediate readout cadence d; handoff refinement and earliest interior pivot. Sampling handoff always stores the actual newly drawn proposal, even when its token equals the previous one. Coda head work explicitly counted; no free-readout claim.
- LoopSpec: single d=2,4,8 and gated residual (2,8), official Raven paper best dual=(2,8); original LoopSpec paper has no Huginn experiment, so Huginn configurations are transferred baselines, not claimed paper optima.
- LoopCache: R32 cyclic exact/spec paths, paper confidence margin .125 and first-two-layer protection with loop gap1; d4 and official per-family active widths (Huginn16, Raven8). Sampling is an explicitly labeled extension because official public CLI is greedy.
- Verification: small-distribution exact rejection-law test; paired 4x128 AR greedy, all candidate outputs exact, sampling closed-loop gamma and residual accounting. Use same per-position native initial-state table as Part A. Keep gamma legacy (N outputs including prefill's first token) and decode-only (N-1) separately; AR normalized ratios use paired decode counts. Track ideal unique-prefix reads and physically executed scalar read estimates separately; include prelude/coda/readout and tile row counts.
- Pending implementation/testing; round4 Part A continues unchanged, wrappers 904743/904745 on A12 GPUs1/2, synchronized SHA 071f5d8cc7d67c91b36fda7c848df64b86f2dd03.

### Candidate 4 completion

- Both Part A processes exited 0. Each model: 4x256 true generated tokens; 256 probes; all full-depth scalar probe comparisons have max_logit_diff=0.0, all native explicit-state 64-token checks pass. No EOS in the 256-token trajectories.
- Remote full JSON: /homes/ruoxi07/experiments/loopspec/2026-12-01-r32-generalization/{raven-a,huginn-a}/part-a.json. Local full data and plots: workspace reports/r32-generalization-20261201/ (19–20 MiB JSON each, kept outside Git).
- Mean L0 K(0,31): Raven .9517774582, Huginn .7970539331; V(0,31): .6241016984 and .3236998618. All mean core K/V matrix entries positive (Raven min K .94781 / V .61734; Huginn min K .76766 / V .32343). Ouro L0 anticorrelation does not reproduce on these prompts.
- Source31/d4/target-coda: Raven dec0 alpha .9915 vs native-core .9718; Huginn dec0 .9479 vs native-core .8248. Protecting L0/L01 lowers Huginn alpha. Full distributions and coda-native control retained; no conclusion inferred from cosine alone.
- Verified HF revisions from local download metadata: Huginn bb6621b65e90b6a4b9b29ef88dc83866d450470c; Raven a5f6f126e9d9302445346844f1d7d29d111a06eb.

### Candidate 5 validation in progress

- Source 46d11c5b23360263b3ee75b0cc96b3f99cdba6f1, native engine unchanged. Local py_compile exit0; a trailing blank line warning in record.md was subsequently removed (documentation only).
- Analytic rejection-law errors all0; 100000 Monte Carlo draws each for overlap/disjoint/identical supports pass. Remote r5-sampling-law.json, exit0.
- Smoke: BOTH models, prompt0 x32, AR / LoopSpec d4 / LoopSpec(2,8) / LoopCache / LCS d4 K8 L0 / LCS d2 K16 early_r1, both greedy and sampling, all 12 runs/model completed, exit0; every greedy output exactly matches AR. Smoke wrappers Raven921674/Huginn921676 ended.
- Raven sweep wrapper925245 GPU1; Huginn sweep wrapper recorded in live session98353 GPU2. Commands closed_loop.py --model <model> --part-a-dir <task>/{raven,huginn}-a --out <task>/r5-{raven,huginn}-sweep.json --stage sweep. Sixteen d/K configurations, each four prompts x128, greedy; AR paired per prompt. After passing, run --stage full --selection <sweep.json> to execute all baselines and selected LCS in both modes, four prompts x128.
- GPUs4/5/7 belong to others; never terminate or clear them. Keep X5/A12 SSH sessions alive. Only this task's model processes release allocations on exit.

## Candidate 6/10: LoopCache reference audit correction

1. Purpose: match official confidence source selection before the final paired comparison. The prior smoke is a numerical/scheduling smoke, not a validated official-policy baseline.
2. Steps: use top1-minus-top2 confidence to choose verifier versus speculative logits; preserve verifier tie breaking; exclude stale speculative readout after the speculative lane stops advancing at depth32; rerun both-model smoke then full comparison.
3. Scope: closed_loop.py loopcache() only. Native engine, LCS, LoopSpec, sampling law and ongoing candidate5 sweep unchanged. Candidate5 d/K sweep remains valid for selection.
4. Success: same public uniform method3 policy at the audited decision point, both-model smoke greedy exact, all full 4x128 greedy exact, both sampling closures finish.
5. Risks: confidence-source choice changes LoopCache gamma/acceptance, so candidate5 smoke baseline numbers must not be reported as final. This remains a scalar schedule reproduction, not execution of the official fused runtime. Sampling extension remains explicitly labeled.
6. Validation: local py_compile/diff inspection; remote A12 same GPUs and isolated environment, --stage smoke after sweep releases each GPU; --stage full --selection <candidate5 sweep>. Keep per-run SHA, output, exit code, exactness and resource ledger. No changed native forward thresholds.

Reference audited: LoopCache e8bb649c260dce7ece85958ce1288b131596c74e, loopcache/cyclic.py lines286–292 (top2 confidence, verifier tie) and sdue predicate requiring specvalid. Update margin still uses top1-minus-old-child, as in the official transition; it is distinct from source-selection confidence. Sampling uses old proposal mode for the update decision to keep the proposal law independent of the sampled child.

- Candidate6 source 2adbd4fea4 (full SHA in git); local py_compile/diff check exit0; synced by git pull --ff-only to clean remote clone. Existing candidate5 processes already loaded unchanged LCS code and retain their recorded SHA. Smoke temporarily uses idle A12 GPUs3/6 (Raven wrapper942089, Huginn942091), paired within each device; these correctness-only smoke measurements will not replace final GPU1/2 paired results. Prelaunch GPU3/6 memory0, host 1.3TiB free, other users' GPUs4/5/7 untouched.

- Candidate6 smoke: both exit0, complete=true, 12 runs/model, every greedy run exact. Temporary GPU3/6 model processes ended. Full-stage waiters Raven946591 / Huginn946592 wait for candidate5 sweep exit0 and candidate6 smoke exit0, then verify selected GPU1/2 has no compute process, save GPU/memory snapshot, and run --stage full --selection r5-<model>-sweep.json. Logs/results r6-<model>-full.{log,json,exit}. Queueing is shell orchestration only; experiment source remains committed candidate6.

## Candidate 7/10: LoopSpec depth-specific coda caches

1. Purpose: reproduce official native-depth coda prefixes for LoopSpec; shared/latest coda slots preserve target exactness but change draft distributions and are not the paper baseline.
2. Steps: add a coda-only bank view keyed by proposal depth; materialize d1/d2 coda prefixes during prefill; keep each branch's readouts separately; commit all accepted depths, discard rejected private branches; retain native depth32 slots.
3. Scope: closed_loop.py setup optional readout depths, Row.logits optional depth-specific view, and LoopSpec calls only. Engine block math, target verifier, LCS and LoopCache unchanged; candidate5 sweep remains valid.
4. Success: two-model smoke greedy exact, archived native-depth coda keys available on committed ancestors, full four-prompt greedy equality and completed sampling; no use of Part A future caches in sampling.
5. Risks: LoopSpec acceptance/gamma may change; prior smoke was not a validated paper-faithful baseline. Shallow coda prefill costs must be included in prefill timing while decode ledger remains paired. Never reuse rejected branch coda in target.
6. Validation: inspect diff, py_compile, rerun --stage smoke on idle A12 GPUs3/6; after sweep and smoke pass, --stage full on original GPUs1/2. Final files r7-<model>-full.*, previous attempts retained. Candidate6 full waiters cancelled before any full job started.

Evidence: LoopSpec paper Appendix implementation paragraph explicitly maintains separate C caches at each proposal depth. Independent review found prior Row.logits overwrote the common coda slot, so full comparison must use this corrected candidate. This is separate from LCS/LoopCache intentional target-coda sharing.

- Added an independent candidate7 audit before smoke: prefill plus eight real AR input tokens, d2/d4/d8 coda KV compared elementwise with Part A native-depth reference caches; full-depth logits compared simultaneously. These references are consumed only by the audit and removed before all decoder runs. Require all maxima<1e-3. Candidate6 waiters were confirmed sleeping, no full JSON existed, and only PIDs946591/946592 were terminated; running sweep processes untouched.

- Candidate7 source c3f7319e6e (full SHA retained in result metadata). Smoke A12 GPUs3/6 wrappers958084/958086: both completed, every greedy exact; d2/d4/d8 coda KV maxdiff0.0 and target logit maxdiff0.0 against independent Part A banks. Full waiters958520/958521 replace the cancelled r6 waiters, with same strict success/empty-GPU prerequisites. Raven sweep finished68/68 exit0, all exact; full started on GPU1. Huginn sweep continues unchanged on GPU2.
- Raven sweep selection: macro decode-only gamma max d2/K16/dec0 (7.83785173), pooled gamma7.15492958; alternative d4/K8 gamma macro6.56938151 and pooled6.51282051, acceptance.99193548, KV normalized mean.35294337, FFN normalized mean1.31759843. Selected d2/K16 acceptance.94959677, KV mean.61210437, FFN mean2.02972441, peak17 rows; report both the gamma optimum and resource tradeoff, no single-tile claim for K16.

## Candidate 7 outcome / candidate 8/10 plan

- Raven full stopped exit1 on prompt1 sampling LoopSpec(2,8); completed greedy trajectories remained exact. r7-raven-full.json is incomplete and excluded from final aggregates. Huginn full had not started; sleeping waiter958521 was inspected and cancelled before any full JSON existed. Candidate5 Huginn sweep remains unchanged.
- Same-input diagnostic on idle GPU1 (PID976154, exited1) reproduced zero-positive-mass residual in second-proposal gating: p sum in double=.9999999403953552, q sum in double=1.0000000596046448, both support size2, min delta=-5.960464477539063e-8, max delta=0. Diagnostic log r7-residual-diagnostic.log. This is FP32 top-p normalization error, not a greedy/model-forward failure.
1. Purpose: restore normalized proposal/target probabilities for residual sampling without dropping the failing configuration or weakening exactness.
2. Steps: compute top-p membership in FP64; recompute softmax directly over retained logits so discarded-tail normalization cancels analytically; keep residuals and acceptance uniforms FP64; add identical-head/different-tail regression; rerun full sampling and greedy comparisons.
3. Scope: sampling.py probability arithmetic and closed_loop.py result metadata only; model engine, greedy one-hot distributions, LCS scheduling and candidate5 sweep unchanged.
4. Success: deterministic identical-head regression equality; analytic/Monte Carlo laws pass; both-model smoke and all full 4x128 runs complete; all greedy remain exact.
5. Risks: FP64 sampling changes RNG use and trajectories (same-seed equality is not required). Part A alpha used FP32 conventional probability calculations; Part B now uses stricter FP64 arithmetic, explicitly documented. Runtime cost is scalar simulation, not fused speed.
6. Validation: py_compile; CPU regression/law test; A12 GPUs3/6 smoke; original GPUs1/2 full with candidate5 selection after sweep passes. Preserve failed r7 evidence and use new r8 result paths. No probability-mass epsilon fallback and no silent skip of residual failures.

- Candidate8 source f8e9566d1b, py_compile and diff check exit0. CPU100 retained-head/different-tail regressions exactly equal, max mass error0.0; analytic errors all0, three100000-draw Monte Carlo cases passed (r8-sampling-law.json). GPU3 replay of failing prompt1 LoopSpec(2,8), sampling seed72, completed128 tokens, decode-only gamma12.02366864; no fallback or skipped residual. Replay PID983072 finished.
- Both candidate5 sweeps complete68/68 each, every greedy exact. Huginn selected d4/K8/dec0 (same result as K12/16; choose smallest K), macro gamma4.03399188, pooled4.0, acceptance.93181818, KV macro.44662121, FFN macro1.67200549, peak9 rows.
- Candidate8 smoke on original A12 GPU1/2 wrappers983068/983069; full waiters985214/985215 start r8-<model>-full after own smoke exit0 and sweep exit0 and empty GPU. Full comparison reruns both modes entirely; incomplete r7 sampling excluded. Source modifications did not change native forward, greedy schedule or the completed sweep.

- Candidate8 both smoke exit0, complete12/12 each; all six greedy smoke outputs and tick/FFN/prefix-read counters exactly match candidate7. Full runs active on GPU1/2. Raven full advanced past the previous failing prompt1 sampling dual case.
- Reference audit (no source edits): original Ouro Exp1C lines368–374 retain old q when the handoff redraw has the same token. Exact two-token enumeration yields [.38,.62] for target[.5,.5], old q[.8,.2], new q[.2,.8]; always updating q yields[.5,.5]. Recorded Ouro sampling gamma remains historical statistics, not a validated lossless reference; actual recorded-run bias size unknown. Evidence ouro-sampling-audit.json. R32 code already updated q on every redraw from initial candidate5. Original Ouro greedy/cosine references unaffected.

- Raven final r8 exit0, complete56/56, all24 accelerated greedy trajectories3072/3072 token IDs exact. GPU1 returned0MiB. Data and aggregate integrity checked against Part A reference tokens, row/tick/tile/FFN ledgers, native gate hash, and selected greedy sweep counters. raven-complete.json now local (26,621,150 bytes).
- Raven selected d2/K16/dec0: pooled gamma greedy7.15492958 / sampling5.02970297; acceptance0.94959677/0.93762575; pooled ideal-core-shared KV/AR0.65670447/0.78077867; reduction vs LoopSpec2+8 1.93292571x/1.88937754x; gamma fractions.58186620/.44801980. Literal scalar reads are separate and larger. Remaining Huginn full still active.

## Final completion (8/10 rounds)

- Both r8 full runs exited0, complete56/56 each. Per model: four prompts x128, all24 accelerated greedy runs /3072 tokens exactly match AR; all28 sampling runs (including4 AR) completed. Both final outputs and aggregate ledgers audited; all final token streams contain no tokenizer EOS within the fixed128 budget.
- Huginn final: d4/K8/dec0; pooled gamma greedy4.00000000 / sampling3.96875000; KV reduction against LoopSpec(2,8)6.13400074x /7.10058589x, gamma fractions.64566929/.65673828. Sampling and greedy are distinct trajectories; no same-seed sequence-equality criterion.
- Final artifacts: workspace reports/r32-generalization-20261201/{raven-complete.json,huginn-complete.json,comparison.json,manifest.json}, plus all raw Part A, grid/full JSON and plots. Main report in this task directory report.md. Small comparison and audit JSON in evidence/. Runtime SHA f8e9566d1b44dbe45083fde2daa7c0be340d074a; native engine unchanged since gate candidate2.
- Resource verification: A12 GPUs1/2/3/6 all0MiB, all this task's model processes exited; others on GPUs4/5/7 remain active. gpu-after.txt retained locally and remote. X5/A-series persistent SSH sessions intentionally retained.
- Scope limits: real logits/branches and logical work counters, no fused R32 CUDA kernel or measured HBM speedup. LoopCache-M3 paper shallow profile, not its auto/tuned family optimum. Original Ouro sampling has a stale-q issue; historical sampling figures not certified lossless. No code promoted to formal loopspec branch.
