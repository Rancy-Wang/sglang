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

F01 result: exit0, fourloops atB16/N2048, all output/partial/LSE bitwise identical to control, independent output/LSE oracle pass. Capacities256=648 and128=1296CTA. Median across loop medians: control128.584us, topology256128.362us (~0.17%gain), topology128236.755us (~84%regression). Reject128;256gain insufficient to promote. Evidence evidence/f01-b16-2k.json. No production change.

C01 sourcef1961285c, A10GPU3, frozenworktree /dev/shm/ruoxi07-vq3-c01, exit0 in19.19s, peak3,438,642,176bytes. Independent INT4 packedcodes/scales bitexact, all hashes/splits checked. RVQ8/G2 lowers aggregate QK RMSE yet worsens BF16 attention-output RMSE versusINT4 by2.5–3.7x; RVQ4/G4 worsens7.5–11.7x. Both improve on same residual-ft parent-only control, which is not original-trained VQ. No fullmodel or speed claim. Evidence evidence/c01-rvq-layer23.json, dictionaries remain remote.

F02 screen exit0: consume256 approximately118.3us versus control128.7us and originalVQ101.2–101.6us, allfourloops output/partial/LSE bitexact; consume512 approximately123.4us. Kernel gain about8.1%, not3%target. Broader validation pending. First service baseline sameA10GPU0/1/65536KV/32768context/B16/N2048/O128: currentVQ+ median371.680262 token/s, originalVQ413.989022; ~10.22%throughput deficit. BF16 and reverse-order repeat pending. No production change.

## F03/20 — register budget and no-alias ablations on F02 (pre-edit)

1. Purpose: determine whether F02's shorter value lifetimes permit better compiler scheduling with different register budgets while retaining exact arithmetic.
2. Steps: derive only from consume256. Predeclare launch-bound variants minblocks4,5,7,8 versus6control; add one restrict-pointer variant at6 as a separate attribution ablation. Keep actual512logical groups, splits, expressions and storage byte-identical. Measure all alongside current and F02 in the existing rotating graph harness.
3. Scope: new task-local resource_source.py; extend fixed_probe.py candidate selection only. No serving default or encoding changes.
4. Success: bitwise partial/LSE/output and independent oracle pass, B16/N2K latency improvement over F02 larger than noise, no spills/resource explosion. Bound values are experimental ablations, not final GPU-name tuning policy.
5. Risks: tight bounds may spill, loose bounds reduce resident warps, restrict qualifiers need outputs disjoint from read inputs (existing reader allocates distinct partial/LSE arrays). Source syntax does not guarantee resource use; record actual compiler/SASS data if available.
6. Validation: local source/AST checks, sameA10GPU2/hashedinputs/allloops int64,30paired samples; after screening extend lengths/batches and boundary/Graph/fullservice for the eventual winner. PreserveF02control. Reject any correctness failure or worse measured latency. ncu2026.3.1 probe onA10 returnedERR_NVGPUCTRPERM; no hardwarecounter claim.

## F04/20 — exact packed-byte to FP16-pair lookup (pre-edit)

1. Purpose: test a different instruction/dataflow balance for existing INT4 recovery, and independently determine whether codesignC03's small residual LUT has an efficient reader.
2. Steps: fromF02consume256 replace signed nibble extraction/I2F with a256entryFP16x2 table mapping every byte to the exact two signed integers (including-8). Predeclare global-read-only and1KiBshared-table variants. Keep current packed bytes and all reconstructed FP32 values, RoPE, BF16 rounding, logical reduction topology and split policy unchanged. The31refinement entries are **not** enabled inF04.
3. Scope: task-local lut_source.py and candidate selection in fixed_probe.py. No production/storage/encoder/default changes. C03 learns separate new-format entries under its own budget.
4. Success: complete256byte decode proof, bitexact output/partials/LSE and independent oracle; meaningful latency improvement overF02. Actual resource usage and timing decide; lower instruction count is not acceptance.
5. Risks: LUT adds dependent memory operations and possible shared bank conflicts; may cost more than integer extraction. Shared initialization costs1KiB/CTA and synchronization already present after query/table initialization. No claim of being bandwidth-bound without counters.
6. Validation: local allbyte exact mapping/source checks, samehashed fourloopB16/N2K replay onA10GPU2,30paired samples; reject failures/slower variants. If promising, expand shape/Graph/memcheck/fullservice with the eventual winner, preservingF02 and acceptedproductioncontrols.

## F05/20 — stage location metadata and shallow QK unroll (pre-edit)

1. Purpose: shorten globalLOC→payload dependency and expose independent QK work without changing cache representation or FP32 sums.
2. Steps: derive fromF02consume256. Predeclare loc_only, qk_unroll2, and combined ablations. LOC variant appendsCAP*4bytes to dynamicshared, preloads each location once with the same int64→int cast, then reuses the existing pre-QK barrier; replace only two QK/PV location loads. QK variant sets only its token loop's unroll to2; leave PV and all logical reduction loops unchanged.
3. Scope: new task-local metadata_source.py and fixed_probe.py candidate dispatch; no production/default/encoder edits.
4. Success: independent output/LSE oracle and bitwise frozen-control checks; paired gain overF02 on B16/N2K beyond noise, no register/stack or occupancy regression that negates it. Fullservice remains final gate.
5. Risks/evidence: sharedLOC was removed in11-26candidate3 under a64KiBshared-codebook/512thread regime, jointly with other changes; there was no isolatedLOC ablation on the newglobal-codebook12.6KiBsource. Here additional4KiB still fits6CTA shared-memory budget, to verify via actualoccupancy. No24xHBM claim: repeated lane loads coalesce/cache. Unroll may lengthen live ranges/spill; shared access adds instructions.
6. Validation: AST transformation/40KCAPlayout checks, samehashed snapshot/oracle/30pairedgraph protocol; query actualcapacity/resources; reject numerical failure or slowdown. Positive candidates must later pass tails, int32/int64, dynamicGraph and fullmodelgreedy.

## F06/20 — exact packed-half INT4 conversion (pre-edit)

1. Purpose: replace repeated signed extraction/I2F with an exact arithmetic conversion that does not add a LUT memory dependency.
2. Steps: derive F02consume256 and predeclare QK-only, PV-only and both variants. Expand adjacent nibbles into two FP16 mantissas, xor the signed bit, OR exponent1024, subtract1032 in half2, then convert the exact integers toFP32. Preserve every byte including-8; all later FP32 reconstruction, RoPE, rounding, dot/PV trees and splits remain unchanged.
3. Scope: task-local halfdecode_source.py and fixed_probe.py selection. No encoder/storage/default changes.
4. Success: exhaustive all65536packed16bit input conversion proof, exact-control output/partial/LSE and independent oracle; paired gain overF02 beyond noise. Half2 conversion only operates on exactly representable integers; it does not multiply residual scales in FP16.
5. Risks: extra mask/shift/half conversion may be slower than I2F, live vectors may raise registers; compiler scheduling/occupancy must be measured. No performance claim from instruction counts alone.
6. Validation: local scalar-bit exhaustive proof and source audit, CUDA compile and allfourloopB16/N2K paired30sample replay, later boundaries/Graph/fullservice for any winner. Reject any numerical or latency regression.

## F07/20 — bounded stage-clock diagnosis of F02 (pre-edit)

1. Purpose: identify which F02 stage merits the remaining optimization budget when NCU counters are unavailable.
2. Steps: adapt the historical stage_profile.py clock64 instrumentation to unchanged F02consume256; compare uninstrumented production/F02 and instrumentedF02 at identical splits. Record QK, softmax and PV/store CTA residence cycles over30samples, actual capacity/resources and instrumentation latency overhead.
3. Scope: task-local phase_probe.py only, instrumented module has a distinct name. No production/default or timing-evaluator edits.
4. Success: exact-control partial/LSE/output, independent oracle and nonnegative activeCTA intervals; report diagnostic cycles separately from unprofiled latency. This round itself does not claim a faster candidate.
5. Risks: clock stores perturb compilation, registers and scheduling; CTA cycles are not additive device time or hardware-counter evidence. Do not infer HBM bandwidth from residence cycles.
6. Validation: source-transform/AST audit; same frozen snapshot/book, B16/N2048/loop0/int64 on a freeA100,30paired graph samples plus30clock samples. Preserve raw clocks and overhead so later hypotheses are auditable.

## F08/20 — compact physical grid, unchanged logical partitions (pre-edit)

1. Purpose: test whether scheduling32physical CTAs per head when only a few partitions are active causes avoidable overhead. This is a launch hypothesis, not an NCU finding.
2. Steps: deriveF02consume256, launch6/8/16physical CTAs per head as separate ablations; each CTA visits logical splits blockIdx.z,blockIdx.z+gridDim.z,... below32. Keep original R13active/per/length math and all logicalpartial identities. Empty logicalsplits still write exactlyzero/-inf. Add a uniform CTA barrier after each nonempty logicalsplit before shared storage is reused. Empty handling becomes uniform continue, not threaddivergent return. All FP32 operations within each partition remain unchanged.
3. Scope: new compact_grid_source.py and fixed_probe.py dispatch only. No residual storage/recovery/production default changes, and no new split policy.
4. Success: all output/partial/LSE bitexact and oracle pass; paired reduction in latency overF02. Any winner needs tails/32K40K/memcheck/Graph/fullmodel checks, as serializing active partitions at long contexts can regress.
5. Risks: more serial work at longN, extra synchronization, unbalanced requests and compiler changes. Do not conflate logicalsplit count with physicalCTA count. Prior R19 changed reduction topology and failedwidegreedy; this experiment explicitly preserves it.
6. Validation: source inverseaudit, prove each32logicalsplit visitedonce, uniform barrier/controlflow audit, samefourloopB16/N2K replay/30samples and actualresources. Reject any correctnessfailure or latencyregression.

F08 historical audit: R14 previously tried compact physicalgrid on the512thread R13 parent and encountered spills. The new test is explicitly justified by F02's256thread/shorterlifetime resource regime; it is not a claim that compaction is novel.

F03 exit0, allvariantsbitexact; b4~158us,b5~172us,b7/b8~183us vsF02/b6~118.1us, restrictb6indistinguishable. Reject otherbounds/restrict. F04 exit0GPU3, allbitexact; F02~117.8us,globalLUT127.3–128.0us,sharedLUT118.6–119.8us. Reject LUTforspeed. F05 exit0GPU2, allbitexact; LOC-only115.66–115.86us vsF02118.17–118.39us; QKunroll120.30–120.39us,combined119.63–119.75us. RetainLOC-onlyforbroadercheck, rejectunroll.

C03 exit0GPU0 in10.13s,peak2295599616bytes; everyservedK/Vlocalpairerrornonincreasing, legacyfallbackbitexact. Yetboth-LUT attentionoutputBF16RMSE/INT4=1.32743,.99595,.76098,.88224 andloop0KL1.07759; rejectfullK/Vqualityclaim. V-onlyratios=.99411,.98548,.97617,.90327, promisinglimitedqualitybenefitbutnotfullmodel/speedvalidated. Source0e47ffe04; JSON evidence/c03-lut-layer23.json. OriginaltrainedVQqualitycontrol remains tobeaddedinC04.

## F09/20 — packed BF16 rounding with original FP32 math (pre-edit)

1. Purpose: reduce conversion instruction cost in F02 QK/PV while preserving each scalar BF16 rounding result. F07's perturbed residence cycles showQK~84361,softmax~4862,PV/store~50241; these guide stage focus but are not additive device latency.
2. Steps: deriveF02consume256; predeclareqk/pv/both variants. QK computes the same two FP32RoPE expressions, rounds them together withcvt.rn.bf16x2.f32, then expands to the same two FP32 values before unchangeddot. PV groups adjacentj only for conversion, retaining eachj's original independent FMA/accumulator order. HP unchangedunlesspairrounding is explicitly exact. No BF16 arithmetic.
3. Scope: new bfround_source.py and fixed_probe dispatch. No residualformat, encoder, partition, productiondefault changes.
4. Success: CUDA microcheck of scalar-vs-packed rounding for signedzero/subnormal/ties/largefinite plus realvalues; bitexact output/partial/LSE, independentoracle and pairedgainoverF02. Any winner stillneedsbroaderchecks.
5. Risks: compiler may already packscalarconversions; pairingmayraise liveness; packedoperandorder matters. NVIDIA PTX specifies firstoperand upperhalf, secondlowerhalf; useexplicitorder and test. No unmeasuredspeedclaim.
6. Validation: sourceauditand32K40Kchecks; SM80CUDA13compile, dedicatedroundingcheck andfourloopB16/N2K30pairedsamples. Rejectmismatch/regression. Source: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html (cvt, bf16x2), verified2026-11-30; targetcompiler remainsactualCUDA13.

## F10/20 — guarded 32-bit payload address arithmetic (pre-edit)

1. Purpose: test whether narrower address intermediates reduce integer instruction/register costs in the unchanged payload reader.
2. Steps: deriveF02consume256, predeclare row32/rope32/both. Only pair8_dot/pv16 page-row and HP-row expressions change long→int; all element offsets remain exact under an explicithost bound on relevanttensor.numel<=INT_MAX. Ropeoffset(start+n)*128+g*4 is bounded by40960*128 and can useint independently. Pointervalues remain64bit; codeindices/residual/scale data and math unchanged.
3. Scope: task-local address_source.py and fixed_probe.py. Candidate C++entry rejects oversized KI/VI/KR/VR/KS/VS/HK/HV tensors. It is experimental; promotion would require a transparent retained64bitfallback for oversizedpools, never a narrowed publiccontract.
4. Success: static bounds/sourceaudit, bitexactoutput/partial/LSE and independentoracle; pairedgain overF02. Actual SASS/resources should determine whether thecompiler changed instructions.
5. Risks: compiler may already lower efficientwideMAD; signedoverflow must be excluded, includingHP andallstrideproducts. Sourcepreconditions do not prove speed. Negative invalidlocations remainoutsideexistingcontract.
6. Validation: generatedsource andboundschecks at32K40K, CUDA13sameSM80/int64locations/fourloopsB16/N2K30pairedsamples, explicitoversizeguard audit. Broaderchecks andfallback requiredbeforeanypromotion.

## F11/20 — one warp per QK token with an exact ordered dot (pre-edit)

1. Purpose: test a narrower per-thread QK working set after F07 identifies QK as the largest perturbed phase interval.
2. Steps: deriveF02; map one32lane warp to one token. Lanes0..15 compute originaltermsj0/1, lanes16..31 computej2/3 for the samegroup. Load exactly2coordinates/half using32bitBF16centers andfloat2RoPE/query, avoiding dynamic array indices. Transfer the two raw high-lane dotterms with width32 shuffles, then lower16lanes accumulate 0+t0+t1+t2+t3 in the original order and perform the unchanged width16 tree. Preserve PV, logical512softmax, all splits and finalmerge. Predeclare256and512physicalthread variants.
3. Scope: qk_warp_source.py plus fixed_probe.py; no codec/production changes. No changed floating-point sum association is authorized by this experiment.
4. Success: staticper-token mapping/orderproof, bitexact partial/LSE/output againstproduction and oracle; meaningfulpairedgain. Sourceassert must catch all accidental global QK variable/PV changes.
5. Risks: twiceas manytokeniterationsperwarp, twoextrashuffles, lowerSIMDtokencount andcompile/resource shifts may outweigh shorterregisterlifetimes. Upperhalf results areignored onlyafter allwidth32shuffles execute; no partialmaskdeadlocks.
6. Validation:32K40Ksourceaudit, generatedCUDAcompile onSM80, allfourloopsB16/N2K30pairedsamples. Expandedtails/empty/Graph/fullservice remainrequired foranywinner; rejectanybitmismatch.

## F12/20 — combine measured LOC staging and BF16 pair rounding (pre-edit)

1. Purpose: determine whether the separately measured F05LOC and F09rounding improvements compose; gains are not assumed additive.
2. Steps: deriveF05loc_only and applyF09qk/pv/both transformations as threepredeclared variants. RetainF02 andF05loc_only controls. Sourceorder, splitpolicy, logicaltopology, recovery andHP remainunchanged; F09roundingchecker remainsavailable andrunsbeforetiming.
3. Scope: task-local combined_source.py and fixed_probe dispatch. No productiondefault change.
4. Success: bitexactpartial/LSE/output and independentoracle, pairedgainoverF05. Bestcandidate moves towidekernelshape/Graph/memory/fullservice checks; unsuccessfulcombinations arediscarded.
5. Risks: compiler scheduling/registerinteractions can erase standalonegains (F09both already notbest); sharedLOC adds16/19KiBtotalshared androundingmaychange live ranges. Reportactualresources.
6. Validation: sourcecompositionauditand32K40Kchecks; exhaustiveGPUroundingcheck; samefourloopB16/N2K30samples. Noclaimof3%targetuntilmatchedoriginalVQkernelandservice gatespass.

## F13/20 — bounded QK software prefetch (pre-edit)

1. Purpose: test a latency-hiding hypothesis for the centroid/payload dependency chain without increasing unroll or changing arithmetic. NCU counters remain unavailable; no assertion of cache bottleneck.
2. Steps: deriveF02consume256. At each QK token iteration prefetch the next physicalwarp-stride token only when nnext<count. Predeclarecenters_L1,centers_L2,all_L2. Load nextlocation/codeindices, issue PTXprefetch for two nextcenters; all_L2 additionally hints residual/scales/RoPE addresses. HP nextlocations hint their existingtwoHPgroups. Do not keep prefetched values in registers or change currenttoken loads. No PV change.
3. Scope: tasklocal prefetch_source.py and fixed_probe selection; no encoder/format/default changes.
4. Success: exact-control partial/LSE/output, oracle and meaningfulpairedgain. Allhints mustreference validallocations and respect currentHP/codebounds.
5. Risks: extraindexreads/addressinstructions and cachepollution can outweigh overlap; prefetchbeforecurrentwork maystall onindices. Compiler/live-range effects mustbemeasured, notclaimedaway.
6. Validation: source/mapping/bounds and32K40Kaudit; SM80CUDA13compile,fourloopsB16/N2K30pairedsamples andactualresources. Rejectnegativevariants; anywinnerneedsbroadergates.

## F14/20 — cross-shape validation and dispatch selection (pre-execution)

1. Purpose: prevent promoting the B16 winner into underfilled small-batch regimes, and test longer contexts before serving integration.
2. Steps: reuseunmodifiedfixed_probe on the independently captured1024/2048/4096/8192 snapshots (all16unique requests/layers0,23,47 andsamebookhashes). Compare currentcontrol,consume256/512,F05loc andF12combinations/originalVQ atB4/8/16, loops0and3,int64; confirm selectedvariants withint32 andlayers0/47. Runexistingboundary/Graph/40K checks for the eventualcandidate andmemcheck withmatchingreference.
3. Scope: evidence and task-localdispatch selection only, no newcodec or silently broadenedproductiondefault. Any newdispatch implementation belongs to a subsequent numberedround.
4. Success: alloracle/exactgates, no unexplainedcontext/index/layer failures; identify measuredsafeB/Nregimes andrejectregressingones. Fullservice remainsseparate.
5. Risks: B16's256threads mayunderfill atB4, phasebalance shifts atlongN, andposthocpercasebest timings overfit. Prefer a smallstaticdispatch supported by multiplecontexts, do not fit lookupsto individualinputvalues.
6. Validation:30rotatingpairedgraphs, samecardperrun, hashverified distinctcapturedrequests (no duplicationneeded). Saveallcases/rawsamples, reportregressions; preservefrozencontrols. AtleasttargetB16/allfourloopsalreadycovered separately.

## F15/20 — guarded F12 service integration (pre-edit)

1. Purpose: measure the best currently verified composition in the fullservice without extending its measured performance regime.
2. Steps: addtaskhookcandidate combined_pv_b16. PrepareF12PV andfrozenoriginalpayload, return aproxy selecting F12onlywhenq.shape[0]==16; allotherpayloadbatchesuseoriginal. ExistingB1/B2/outsidepayloadproductiondispatch unchanged. Keep policycapacity324 andrecordactualcandidatecapacity/optimizedbatches/fallback explicitly. Extendserviceharnesscandidate/sourcehashreceiptvalidation.
3. Scope: hooks/sitecustomize.py, service_baselines.py andvalidationdocs only; no productiondefault yet. This is experimentaldispatch, notfinalpromotion. Noencoder/storage/model/evaluator changes.
4. Success: existingboundary/40K/Graph/memcheck, fullsame-formatlifecycle/widegreedytokenIDagreement, andpairedservice≥.97originalVQ. Report failureifoutside3%; kernelgate remainsseparate. No claimfrompreparealone thatalltokensusedcandidate.
5. Risks: paddedB16graphsinclude9–15actualrequests, additionalextensionload, capture-staticdispatch mustnotreaddevicevalues. Hookmustfailclosedonmissingsourcehash/dualTP receipts. Keepknownoldcandidate usableforcomparison.
6. Validation: localdeferredimport/fakewrappermechanics; freshfrozenworktree onA10,sameGPU0/1 model/books/limits; comparecurrentreference then≥3timings andoriginalVQ arm. Atmostonehookchoiceperrun; rawidentity/PIDs preserved. Memcheckfiltersactualkernelname aftercheckingtoolcapabilities.

## Completed measurements F12–F14 and C06

F12 all four loops passed oracle and bitwise output/partial/LSE. Combined PV medians114.74–114.96us versus128.50–128.72us current and100.87–101.06us original VQ; the3% kernel gate is not met. Combined QK is similar, combined both regresses to126.9us. F13 prefetch variants are exact but194.6–252.5us versus118.0–118.2us F02; reject.

F14 completed24 B/N/loop cases with all oracle and bitwise gates passed. B4 favors consume512 at all four lengths; B8 favors512 at1K/2K/4K andcombinedPV at8K; B16 favors512 at1K andcombinedPV at2K/4K/8K. B16/N1K combinedPV97.3us is slower than current75.2us. B16/N8K combinedPV388.4–388.6us remains5.2–5.3% slower than original369.1us. No global256-thread promotion. Followupint32/layers0,47 is running.

C06 completed22.67s with2.177GB peakallocated. Parent-conditionalchild4 is closer to BF16 than actual original VQ in allfourloops (outputRMSEratios.2085,.0988,.1494,.2464), but worse than currentINT4 by12.55,11.19,12.11,14.38times. Its no-local-SSE-regression guarantee is against sameparent only, not INT4 and not attention. Packedroundtrip and jointKchoice checks passed. These are singlelayer teacherhistory proxies, not fullmodelaccuracy. Table artifact SHA25694df6794bd791c6606b99540aada5fb55fe7677933eda1ccce6094880cb612df.


## F17/F18 continuation measurements

F17 repeat on BUS2 (original book omitted) passed all18 exact/oracle cases. At B16/N2K, gated122.55–122.57us versus F12PV114.54–114.78us; at B8/N1K38.46–38.49us versus consume51234.57us. Extra launch cost outweighs the proposed universal dispatch; reject this implementation. Retain earlier A13 results as contaminated, not performance evidence.

F18 BUS2 scale-vector112.21–112.28us versus F12PV114.73–114.82us and current127.87–128.05us, allfourloops bitexact partial/LSE/output and oracle. Broadcast119.91–120.07us regresses. Actualcapacity648; policy324. F18servicehook4ed900cdc remains opt-in B16/N2048. Independent40K oracle60cases plus changinglength/padding CUDAgraph passed; both32K/40K readers in that test used the hook, so old-range exactness is cross-capacity equivalence, not an unhooked control comparison. Fourloop fixed_probe supplies the separate unhooked exact control.

F15 fullservice BUS2/GPU6,7 currentmedian371.966455666 and candidatemedian400.607324719tokens/s (+7.700%). BothTP source receipts verified, lifecycle and B32/B64/uneven tokenIDs match the same-machine currentreference. No complete original-VQ bundle on BUS2 yet; no cross-machine3% conclusion.

## Final closure: F20/20 and C11/20

F18 is the fixed-format winner; F19 fusion is exact but slower and rejected. Principal layer23/B16/N2048 overhead remains10.20–10.48% against actual originalVQ. F20 complete INT32 layer0/47 matrix passes all16 numeric/exact cases; 4K/8K all meet3%,2K2/4,1K0/4, with original slot0 metadata scope disclosed. General B16 dispatch is not promoted.

A13 sameGPU2/3 first service medians F18/original/BF16=404.98002127/413.46744518/412.38398412tokens/s, deficit2.05274297%. Extension-link-corrected reverse-order repeat=404.86595069/413.65952027/412.37578711, deficit2.12579891%; worst observed2.16391479%. Nine raw rates per run recomputed, dualTP hook/source/book/input identities and lifecycle/wide references pass. Final182probe monitor covers startup logs and timing, no foreign/unknown. Root observed wrapper+monitorDone and GPUs2/3 empty. Environments remain separate.

Task-private CUDA13 linker alias plus fresh extension cache resolves the tested full F18 default memcheck failure: exit0/0errors,60contextcases+Graph,257cleanprobes. Strict-all not rerun; old failures retained. F18 service taskDSOs NEEDED13, but old shared SGLang JIT libraries still load12; do not claim pure13service.

C09 exact compact uint16 reader passes output/partial/LSE and has same C06quality. C10 corrected-link table stress completes393.43s/199cleanprobes, all192calls included: C08/C09/original=101.425068/101.213336/101.939201us. C11 completes61.97s/33cleanprobes, all12 A pass and0 B pass across frozen1K/4K/8K. Precision remains a correlated layer23 teacher-history attention proxy, not fullmodelaccuracy. Both codesign reviewers recommend C08 for the first fullmodelnewcodec experiment at mainworkload because C09's0.2088%stressgain costs substantially moreKVstorage and its encoder still retains expandedtables.

The authoritative complete outcomes, source references, artifacts, assumptions and next experiment are in [docs/report.md](docs/report.md) and [evidence/final-summary.json](evidence/final-summary.json). All20fixedrounds are exhausted; no further fixed candidate started. Codesign closes at11within20. Productiondefaults unchanged.

## F21/30 (new1/10): exact PV shared-scratch swizzle

1. Purpose: reduce the observed scalar shared-store bank conflict pattern in F18 without changing any residual storage/recovery or arithmetic. The existing corrected-link F18 SASS has16scalar STS writes here, not vector stores; bank impact is a hypothesis, not measured speed.
2. Steps: derive F18vector source; map per-logical-warp channel c to s(c)=c^(c>>5) for both PV partial writes and ordered final reads. Keep all16logical warp rows, QK, softmax, split policy, final official reduction and context support unchanged.
3. Scope: new task-local bank_source.py and docs/F21-plan.md; fixed_probe.py adds only bank mode alongside unchanged controls/oracle/timer. No production/default/model/codec edit.
4. Success: all source-index invariants, packed-rounding guard, independent oracle and output/partial/LSE bitwise control pass; then candidate improves matched F18 and advances toward <=1.01original. No unmeasured speed claim.
5. Risks: extra XOR/address arithmetic or register pressure may outweigh bank-conflict reduction; physical shared transactions must be checked against emitted SASS. Preserve empty/tail/dummy behavior; an internal scratch permutation cannot change logical sum order.
6. Validation: CPU128-channel permutation/bank-index check; source/AST review; commit/push then frozenA12GPU2 monitored replay with --modes scale bank --batches16 --loops0 1 2 3 --layer23 --loc-bits64, existing2Kreal16requests and both actualbooks,30pairedsamples×32graphcalls. Broaden1K/index/layer/context/Graph if a winner; reject numerical errors or regression.

## F21 result; next candidates F22–F24

F21 frozen13e6530b4 completed on A12 GPU2: all8 B16/N2048/layer23/four-loop/INT32+INT64 cases pass independent oracle and bitwise output/partial/LSE. Candidate119.470–119.635us vs F18 111.459–112.005us and originalVQ100.891–101.286us. Reject measurable regression; no service integration. Monitor78probes, exit0, no foreign/unknown contamination. Both candidate and F18 have40registers/actualcapacity648; candidate stack0, F18 stack8, both LOCAL0. This does not establish the causal reason for the regression. See evidence/f21-a12-audit.json and unchanged raw samples.

F22 (new2/10) query-RoPE/raw-HP fusion, F23 (new3/10) producer max and F24 (new4/10) shared64-bit row metadata are independently planned in docs/F22-plan.md, F23-plan.md and F24-plan.md before edits. Each contains purpose, concrete file/step scope, measurable success, risks and validation. The fixed_probe selectors for F23/F24 preserve existing controls/oracle/timer and policy324. F22 has its own actual two-operation baseline; it cannot be used to claim core attention speed. Cross-review precedes commit/GPU. No production edits.

F22 standalone3dd6b09e0/A12GPU6 exit0 passes384 exact cases,28 changing-input graph phases,2 independent stream pairs and F18 downstream output/partial/LSE. Prelude baseline5.248us versus fused3.040us,30 paired samples; both arms show a common clock/phase shift late in the run, and both sample segments favor the candidate. This is not core or service speed. Monitor16probes clean. F23 max semantics85,306 raw-bit cases pass across CAP1024/1280; F23 andF24 all8 attention cases exact but regress versus F18, so both are rejected. Exact medians are in evidence/f23-f24-a12-audit.json. No combination of these rejected cores is promoted.

F22 default full memcheck (ComputeSanitizer2026.3.0.0/build38855100, no kernel/report filters) passes384exact+graph/streams/downstream: ERROR SUMMARY0, monitored childexit0. Sanitized timings are diagnostic only, not performance evidence. Its opt-in service hook and parent runner pass independent review; actual service remains unrun. F25(new5/10) exact static FP32 centroid cache and F26(new6/10) H8 constant specialization pass CPU source/address/adapter cross-review; six-item plans are docs/F25-plan.md and F26-plan.md. They remain independent F18 descendants and change neither residual bytes nor recovery arithmetic.

F25/F26 frozen9d2ac32b4 completes A12GPU2,8cases pervariant all exact/oracle;178cleanmonitorprobes,exit0. F25 qk119.76–120.04us,pv143.24–143.63us,both147.62–148.00us vsF18111.39–111.93us;reject all. Staticcache8MiB/per4loop,65280finiteBF16patterns pass and9pre/posthash checks perLOC run. F26 H8 111.82–111.92us: INT64 roughly neutral, INT32 slower thanF18;no promotion.

F27(new7/10) QKcooperativeU32, F28(new8/10) explicitPVbankbase, F29(new9/10) head_fast/head_outerCTAorder are implemented after six-item plans and independentCLEAR. All are F18 descendants; rootfixed_probe only adds named modes with unchanged controls/timing. F27 prepare mandates actual GPU word/mask semantics gate; F28 attention may run only after real SASS address-instruction reduction is confirmed. F29 preserves allB*H*32CTAs and policyBaxis. No newcandidate beyondF29 is yet authorized within the remainingF30 slot. F22 sameA12F18 service control starts at source9d2ac32b4, PID3686440/observer3686441, alloriginal lifecycle/wide references retained. Sourcecheckout must remain frozen during this service.

F27 standalone source9f08bac20 passes6218+7741word/mask/nibble cases at32K/40K and inherited BF16 rounding; monitor3698492 exit0/71cleanprobes. F28 prepare-only passesbothcontexts, and F26H4/H16 actualhostguard rejects beforelaunch; monitor3699646 exit0/63cleanprobes. F28 actualSASS gate fails: PVstoreaddress work remains92instructions asF21, noattentiontiming isauthorized. F27/F29 all8exact/oracle cases pass onA12GPU2(source9f08bac20,monitor3702609 exit0/118cleanprobes), but F27119.15–119.28us, F29head_fast115.53–116.09us/head_outer135.37–135.96us regress againstF18111.42–111.95us; reject.

F30(new10/10) is the final authorized fixed-format candidate: independentF18, move existing dst and return proven-emptyCTAs before dynamic perdivision, retain32slots/fullgrid/split/math. Six-item plan docs/F30-plan.md; rootfixed_probe adds only namedemptydispatch, existingcontrols/oracle/timing unchanged. Source/CPUproofs pass32K40Kinverse and fullsupportedlength/policycoverage. Compile-only and actualSASSdivision-bypass gate precede anyattentionrun. NoF31/newformat/productionpromotion isauthorized.

F30 frozen0f57ffca1 actualSASSgatePASS at32K40K/bothLOC (branchskipsperdivision); preparemonitor3709913 exit0/62cleanprobes. Full pairedB16N2Kfourloops/bothLOC passes8exact/oracle cases, monitor3720868 exit0/49cleanprobes. F30114.165–114.626us vsF18111.434–111.998us, +2.336–2.471%; reject. FinalsamecaseF18/originaloverhead10.302–10.861%, so core1%targetfails. F21–F30budgetexhausted; nonewcodecandidate. F18pair02service root3714256/observer3714257 completesmedian404.5154415275tok/s/114cleanprobes, lifecycle+wideexact. F22fusedthree-armservice nowruns0/2 at0f57ffca1, root3724782/observer3724783, RUN/f22-service-a12-pair02-fused; sourcefrozenwhilelive.

F22 finalservice source0f57ffca1: firstorderF18+F22/original/BF16 medians409.1594442041/413.7408692873/412.9930366479tok/s, deficit1.1073175079%; reverseoriginal/F18+F22 medians413.6631838211/409.2504830800, deficit1.0667376053%. Root3724782/observer3724783(290probes) androot3739745/observer3739746(200probes) completeclean. Bothfullservice/lifecycle/widegreedyexact, each18512tokens, all15rates/raw30720SSEevents independentlyrecomputed; allsamplesretained. 1%servicegatefails,3%passes. FinalGPU0/2empty/port30667free/remotetreeclean0f57ffca1; persistentSSHSessionsretained. AuthorizedF21–F30stagefinished, targetnotachieved, noF31/default/formalpromotion. Finaldocscontinuation-1pct-results.md, continuation-1pct-summary.json and C08-explained.md containfullresult/limits.
