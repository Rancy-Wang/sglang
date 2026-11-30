# Continuation context — authorized search finished, 1% target unmet

## Contract and disposition

User authorized F01–F20 initially, then ten additional unchanged-format rounds F21–F30 with a1%target. All30are exhausted; noF31 or further source candidate is authorized. Codesign C01–C11 is historical and complete as a provisional investigation; the user requested a detailed C08 explanation after this fixed-format stage. Do not restart or renumber either history.

Actual original-trained VQ without residual is the comparator. Keep INT4[-7,7], FP16 group32 scales, shared parents, pre-RoPE K, exact FP32 recovery/RoPE and BF16 boundaries, fourloops, policy324/full32split slots unchanged for the F series. Operator latency<=1.01×original and service throughput>=.99×original are separate gates; **both failed**. Do not mark the performance objective achieved merely because the bounded search is finished. No production/default or formal`loopspec`promotion was made.

## Authoritative results

Best qualified core remains F18`scale_vector`: finalA12B16/N2048/layer23/fourloops/LOC32+64 medians111.433601–111.998397us versus original100.899196–101.299202us; same-case overhead10.302341–10.861403%. F21/F23/F24/F25/F27/F29/F30 regress, F26 has no repeatable gain, F28 fails its mandatory SASS reduction gate without attention timing. F30 does skip the division but regresses2.336–2.471%; eight exact/oracle cases pass and49monitorprobes are clean.

F22 fuses Q RoPE and raw HP K/V writes; F18 core is unchanged. Standalone5.248→3.040us,384exactcases, graph/streams and defaultunfilteredComputeSanitizer2026.3 zeroerrors. SameA12GPU0/2 TP2/R4/B16/input2048/output128 service:
- Fresh F18 median404.5154415275tokens/s,114cleanobserverprobes.
- First order F18+F22=409.1594442041, original=413.7408692873, BF16=412.9930366479; original deficit1.1073175079%,290cleanprobes.
- Reverse original=413.6631838211, F18+F22=409.2504830800; deficit1.0667376053%,200cleanprobes.
- Every run passed lifecycle/wide/abort/reuse; each fused order matches18512outputtokenIDs/stops against freshF18. All15two-order rates independently recomputed; source/hash/dualTPcapture/liveCUDA maps checked. Every sample retained. Descriptive extrema are not confidence intervals. Wider service contains CUDA13and12.8.90, consistently acrosscontrols.
- Both service orders pass3%but fail1%. BF16 is auxiliary and must not replace originalVQ to declare1%success. F18stillhasB16/1Kregression and noNguard; keep experimental hooks opt-in.

C08 recommended local new-format prototype: conditional child4/G4 with precomposedBF16tables,1residualbit/value and1.5totalamortizedpayloadbits/value. It lowers measured single-layer attention RMSE to9.88–24.64%oforiginalVQ, but error is11.19–14.38×currentINT4. C10table-addressstress101.425068us vsoriginal101.939201us; not full-model inference. C11 frozen1/4/8K: quality gate A passes12/12; gate B passes0/12. Full48layertraining, position-awareonlineflush, modelquality/rollouts, totalmemory and servicethroughput remain unvalidated. Detailed explanation is docs/C08-explained.md; do not describe currentINT4fidelity as preserved.

## Evidence and source

Local target `/Users/x.puppet/Desktop/Undergraduate/Project/LoopSpec/sglang`, branch`loopspec-test`. Tested final F30 and servicesource`0f57ffca1a9d80230a2e559996efd381faf77909`; documentation commits after it do not relabel measured source. Preserve all unrelated SpecVQ changes/untracked directories. Source synchronization remains localcommit/push→remoteGitfetch; no sourceSCP or reset/clean.

- Final continuation report: [continuation-1pct-results.md](continuation-1pct-results.md).
- Machine summary: [continuation-1pct-summary.json](../evidence/continuation-1pct-summary.json).
- Executable plan: [continuation-1pct-plan.md](continuation-1pct-plan.md).
- Full ledger: [record.md](../record.md); historical F01–F20/C01–C11: [report.md](report.md) and [final-summary.json](../evidence/final-summary.json), retained unchanged.
- Final independent audits: f30-a12-audit.json; f22-service-a12-pair02-{f18,fused,reverse,combined}-audit.json under evidence/.
- F28/F30 raw disassembly JSON bundles stay local, uncommitted; compact SASS gate receipts contain hashes/PCs/resources/regeneration paths. Large raw server/SSE logs and actualELFs remain remote. Small result/identity/token/monitor evidence is committed separately.

## Remote state and next action

A12 frozen cleancheckout `/dev/shm/ruoxi07-vq1-f21-a12` at0f57ffca1. RUN `/homes/ruoxi07/experiments/loopvq/2026-11-30-vqplus-3pct`. Persistent A12 session33119/socket`/tmp/vq1-20261130-a12-live.sock`, via X5master`/tmp/vq3-20261130-x5-thin2.sock`; Git forward39446→local39443. Retain sessions. A10/A11wereoccupied at selection; A12GPU6laterbecameforeignoccupied, so final matched services moved toGPU0/2 (NV12). AllownGPUjobs finished; finalGPU0/2 nvidia-smi had no apps, port30667free, remotegitstatusclean. Do not touch foreignjobs or assume this snapshot grants future availability.

Python `/homes/ruoxi07/experiments/loopvq/2026-11-23-reproduction/envs/sglang-loopvq-test/bin/python`, Torch2.14.1+cu130/Triton3.8/CUDA13.0, SM80/108SM, driver570.195.03, GCC13. Corrected CUDA_HOME=RUN/cuda13-link-corrected and TORCH_EXTENSIONS_DIR=RUN/extensions-cuda13-corrected. Re-sourcing oldenvloader erases these overrides. Use installedComputeSanitizer2026.3 underRUN/tools/compute-sanitizer-cuda13.4, not system2025.1. NCUcounterswereunavailable; no measured cache/bandwidth causal claim.

No further GPU experiment is needed to report this authorized bounded investigation. Next action is deliver the exact failure result plus detailed C08 explanation. Further fixed-format source changes need a new explicit round budget. A subsequent C08 implementation should first fit actual48-layer tables and account for position-awareonline8-tokenflush, then test complete compressed-historymodelquality/service/memory; this follow-up is not started by the current explanation.
