# Active continuation: F21–F30, target1%

User authorized ten additional fixed-format rounds on2026-11-30; old stop-at20 below is historical and superseded only by this explicit extension. Actual originalVQ remains comparator; preserve both separately measured kernel<=1.01 and service>=.99 gates. Code base53ea03e7e/task clean at resume. Current phase: F21 source/static cross-review CLEAR; paired four-loop INT64/INT32 probe completed on A12 GPU2, all8 exact/oracle cases pass but latency119.47–119.64us regresses versus F18 111.46–112.01us; F21 rejected. F22 standalone passes384 exact cases, graph/streams/downstream and improves prelude5.248→3.040us; service hook is in review, no service claim. F23 andF24 completed8 exact/oracle cases each but regress at115.6–116.0us and114.4–114.6us; both rejected. F25 allvariants regress despite all8 exactcases; F26 neutral/slower and not promoted. F27/F28/F29 sources are reviewed locally, pending compilation/measurement; F30 remains reserved. Active plan: [continuation-1pct-plan.md](continuation-1pct-plan.md). C08 detailed explanation is requested after this fixed-format stage.

## Active execution receipt

Current local/remote source9f08bac20; push verified against origin. A12 F18 service control source9d2ac32b4 completed: median405.2164775349tokens/s, all18,512lifecycle/wide output tokens match references,118cleanobserver samples. See f22-service-a12-f18-audit.json. GPU6 was subsequently occupied by a foreign job; do not reuse its old idle snapshot. F27 standalone onGPU2 passes13,959word/mask cases over32K/40K, exit0/71cleanprobes. F28 prepare-only onGPU0 passes both contexts and F26H4/H16 host guards; actualSASS gate pending. F27/F29 paired screen is running source9f08bac20 onGPU2, monitor3702609, RUN/f27-f29-a12*. Source checkout stays frozen until this run ends. F30 final-slot early-empty CTA candidate is in local planning/implementation; noF31 is authorized. F22 fused service still pending; if GPU0/2 is used, remeasure the F18 speed control on that same pair. C08-explained.md is ready for delivery after this fixed-format stage.

F22/F23/F24 frozen3dd6b09e0324377980bd6f855518c17ee23c39bb. F22 monitor3662083/A12GPU6 completed exit0/16cleanprobes; F23/F24 monitor3662082/A12GPU2 completed exit0/154cleanprobes. Max semantics85306cases pass; exact raw paired timings are in evidence/f23-f24-a12-audit.json. Both own GPU jobs are finished. F22 source hook and service runner changes are local, unrun, pending cross-review; F25/F26 source work has no measured result.

F21 frozen source `13e6530b455e8dcccbf56aa7e1d6c287ba3fade7`, checkout `/dev/shm/ruoxi07-vq1-f21-a12`; A12 persistent session33119, socket `/tmp/vq1-20261130-a12-live.sock`, through existing X5 thin2 master. A10/A11 occupied; A12 GPU2/6 free at selection. F21 GPU2 monitor PID3652176, child3652191, started2026-11-30T05:50:19Z; artifacts `RUN/f21-a12-{ownership.json,2k-i64.json,2k-i32.json}`. Monitor completed exit0 with78probes and no foreign/unknown contamination. Python2.14.1+cu130/CUDA13.0; task-private corrected CUDA_HOME and extension cache retained. GPU2 UUID `GPU-70859fd0-1839-71a2-2ad4-76f495f0d055`, A100-SXM4-80GB, driver570.195.03. New candidate source only through local commit/push and Git fetch. No new codec work.

# Continuation context — completed bounded investigation

## Scope and outcome

The user explicitly selected original trained VQ without residuals as the comparator. The separate budgets were F01–F20 for unchanged residual storage/reconstruction and C01–C20 for codesign. F20 is complete; do not start a 21st fixed-format candidate without new authorization. Codesign concludes at C11 with a measured provisional recommendation. See [final report](report.md), [machine-readable summary](../evidence/final-summary.json), [initial executable plan](plan.md) and [F20 plan](F20-final-validation.md).

Fixed-format winner: F18 `scale_vector_b16`, preserving current INT4/scales/parent storage and reconstruction, with immediate consume, location staging, exact paired BF16 rounding and vectorized QK scale loads. Principal B16/N2048/layer23 latency 111.894–111.970 us versus original 101.338–101.606 us: **10.20–10.48% slower, kernel target not met**. No production default promotion; the hook checks B16, not runtime length, and regresses at 1K.

Same A13 GPU2/3 TP2/R4 service, B16/input2048/output128: first medians F18 404.98002127, original 413.46744518, BF16 412.38398412 tokens/s; deficit 2.05274297%. Extension-link-corrected reverse-order repeat: F18 404.86595069, original 413.65952027, BF16 412.37578711; deficit **2.12579891%**, worst observed min-candidate/max-original combination 2.16391479%. Every raw rate recomputed, identities/hook/lifecycle/wide references pass. Do not pool the two environments or treat observed extremes as confidence intervals.

F20 INT32 LOC matrix: all 16 B16 cases at layers0/47, loops0/3, N1/2/4/8K pass oracle and exact output/partial/LSE. 4K/8K all meet +3%; 2K 2/4, 1K 0/4. Original layer0/loop0 includes metadata update; do not average differing slot scopes into a universal success.

C08 is the recommended next full-model codec experiment: shared parent8 + parent-conditioned child4/G4, one residual bit/value and 1.5 total amortized payload bits/value; precomposed BF16 tables. C09 exact compact tables/direct uint16 IDs use four total bits/value and slightly reduce reader latency, but have higher per-token storage. C10 48-core table-address stress: C08 101.425068 us, C09 101.213336 us, original 101.939201 us (respectively -0.5044%/-0.7121%); all192 calls included. C09 is only 0.2088% faster than C08 here. It still uses expanded C08 tables in its current offline encoder: compact decode-table size is not complete serving memory.

C06/C08/C09 main 2K output RMSE is 9.88–24.64% of actual original VQ's BF16 error, but 11.19–14.38 times current INT4's. C11 frozen1K/4K/8K validates all12 A cases, none of B (A = improve original-VQ output proxy; B = preserve current INT4 output/KL). These correlated final queries on BF16 teacher histories do not establish full-model task accuracy or compressed rollouts. Next deployment evidence: real48-layer fitting, online8-token flush cost, total live memory/planner/dispatch integration and matched full-service accuracy/speed. No guaranteed BF16 model accuracy is claimed.

## Validation and runtime

Full F18 default Compute Sanitizer2026.3.0.0 build38855100, unfiltered: exit0, ERROR SUMMARY0, 60 cases through40960 and dynamic/padding Graph pass; monitor257probes clean. Earlier F15/F18 mixed-link failures and strict-all pair initialization errors remain evidence, not passes. Strict-all was not rerun after correction.

The task-private shadow CUDA_HOME supplies missing `libcudart.so` -> actual13; fresh extensions all NEEDED13. Pair actual maps contain only runtime13. Full service F18/BF16 schedulers still map12+13 due wider shared JIT modules; BF16 ELF audit identifies eight old SGLang JIT modules NEEDED12. The original service arm's live maps were missed and are explicitly missing. This does not invalidate the internally matched comparison. Exact repair and limits: [sanitizer-isolation.md](sanitizer-isolation.md).

NCU hardware counters were unavailable. No cache/bandwidth causal bottleneck is claimed from elapsed or CTA residence timing alone. C10 is table-address pressure with reused layer23 Q/KV/HP, not actual48-layer inference.

## Source and artifacts

Local target `/Users/x.puppet/Desktop/Undergraduate/Project/LoopSpec/sglang`, branch `loopspec-test`, baseline `e53118d1c5bbce57f1f1c3c3a8a74641c1df0774`. Shared with SpecVQ work: preserve all unrelated changes/commits; no reset/clean. All candidates are task-local. Important revisions: F18source5e30828d5, servicehook4ed900cdc, F19=26935d2a0, C09=22e4a782c, C11=39a0924e9, C10/final-run frozen source=bb841ead6. Final documentation commit does not relabel these measured revisions.

A13 frozen checkout `/dev/shm/ruoxi07-vq3-c10c11-a13` @bb841ead6. RUN `/homes/ruoxi07/experiments/loopvq/2026-11-30-vqplus-3pct`. Complete local small evidence is under `../evidence/`; full tensor artifacts stay remote. Main tables: C06 SHA94df6794bd791c6606b99540aada5fb55fe7677933eda1ccce6094880cb612df; C09 SHAa2502bf7083466d4d2a672cd94f8d3c52964550518fcb37abc4133dbe11ca90e. Model SHA c506a79247dc51fc0400d789365c3d43932f718abce9810f3606ace47d0a3080; config ad4b51dffae60bebeeac5e1d5055e78d01fc01b1a29cd89cd2e50edb848f645a. Book identities are in report/provenance JSON.

Final runs: `f20-service-a13-first/`, `f20-service-a13-linked13/`, `f20-a13-*-l*-i32.json`, `sanitizer-linked13/`, `c10-a13-cache-stress.json`, `c11-frozen-context-quality.json`; matching ownership and independent audits are local. All own GPU jobs finished; final nvidia-smi GPU2/3 returned no applications. Foreign jobs were not terminated. Persistent SSH sessions remain for reuse as project instructions require.

## Remote continuation, only if requested

Thin-only healthy chain: BUS1 session15386/socket `/tmp/vq3-20261130-bus1.sock`; X5 session74271/socket `/tmp/vq3-20261130-x5-thin2.sock`; A13 session53929/socket `/tmp/vq3-20261130-a13-thin.sock`. Reuse existing masters and verify liveness before another task. A10–A13 access remains through X5. Large book transfers stalled multiple routes; the duplex helper's CPU tests did not prove that network issue solved. Do not restart bulk transfers unnecessarily.

A13 shell cwd is the frozen checkout. Python `/homes/ruoxi07/experiments/loopvq/2026-11-23-reproduction/envs/sglang-loopvq-test/bin/python`; CC/CXX gcc13/g++13; CUDA_HOME=RUN/cuda13-link-corrected; TORCH_EXTENSIONS_DIR=RUN/extensions-cuda13-corrected; existing compat/cu13 LD_LIBRARY_PATH preserved. Resourcing the old environment loader can erase these overrides. BUS2 remains a historical A800 comparator; its original-VQ book transfer is incomplete and must not be used.

No further experiment is required to close this bounded request. If the user requests deployment or more optimization, use the report's explicit remaining limits and new authorization; do not represent current production readiness or reset F20's exhausted budget.
