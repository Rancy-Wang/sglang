> Historical research notes. The completed measured verdict and current recommendation are maintained in [report.md](report.md).

# Residual/attention codesign: accuracy review

Date: 2026-11-30. Reviewer: `codesign_accuracy`, with cross-review by
`codesign_kernel`. This report contains initial source analysis followed by
measured one-layer codec screens. It supplies no full-model accuracy or new
codec speed claim. Initial SGLang source was read at
`e53118d1c5bbce57f1f1c3c3a8a74641c1df0774`; LoopVQ at
`7397aef8072ff3e61044c1bead66849e07963252`.

## C01 measured update

Root executed the prepared harness on A10/A100-SXM4-80GB, SGLang source
`f1961285c2066f6428cd83c21cfd333160b9826b`, Torch2.14.1+cu130. It completed
in19.19seconds with peak3.2025GiB allocated memory. Production INT4 packed codes
and FP16 scales matched the independent Torch formula bit-exact for both K/V,
four loops and all16 requests. The eight fit requests and eight evaluation
requests had disjoint token-ID hashes. Source data and full metrics are in
`../evidence/c01-rvq-layer23.json`.

| Loop | INT4 output RMSE | RVQ4/G4 output RMSE | RVQ8/G2 output RMSE | RVQ8 / INT4 softmax KL |
|---|---:|---:|---:|---:|
| 0 | 0.0002640 | 0.0030776 | 0.0009757 | 10.86 |
| 1 | 0.0001848 | 0.0013931 | 0.0005111 | 5.58 |
| 2 | 0.0003075 | 0.0027815 | 0.0008497 | 3.99 |
| 3 | 0.0003027 | 0.0030293 | 0.0007652 | 3.70 |

Output RMSE is against BF16 materialized attention output, with the one captured
last-token query per request, layer23 and HP8+64. These are not full-model
accuracy scores. Both candidates fail the stricter requirement to retain
current INT4 attention fidelity. They should not advance to a serving kernel
on the basis of C01.

RVQ8 has lower aggregate QK RMSE than INT4 in all four loops, but larger
softmax KL and output error. Its maximum served-K error is1.44–2.13 versus
INT4's0.31–0.38; served-V maxima are0.75–1.05 versus0.10–0.15. Therefore lower
uniform error is accompanied by substantially worse tails. Whether the largest
errors overlap the most attended tokens has not been measured. The static
dictionary's range coverage and the mismatch between uniform MSE and
probability-weighted score error are hypotheses to test, not proven causes.

The book matching these snapshots is residual-aware `residual-ft`. Parent-only
controls use that same book; they do not establish quality versus a separately
trained original-VQ book. Root confirmed the user's speed denominator is
original VQ without residuals; BF16 remains the quality and auxiliary speed
reference. The proposed next experiment is the unchanged-harness coverage and
convergence control in `C2-plan.md`, before adding another kernel or claiming
an adequate low-bit format.

## C02 measured update and current decision

The unchanged harness with all15808 training positions/group and32 Lloyd
iterations completed in32.41seconds. Its source evidence is
`../evidence/c02-rvq-layer23.json`. RVQ8/G2 attention-output RMSE remained
7.61/5.36/2.58/1.89 times INT4 for loops0/1/2/3; RVQ4/G4 remained
10.92/7.88/7.28/9.91 times. Neither passes. Increasing this unweighted fitting
budget is stopped. The seed and procedure stayed fixed, but increasing sample
count also changes which actual samples initialize the centroids; this result
does not isolate the causal effect of iteration count alone.

The next screen was the **scale-preserving fixed-grid
refinement LUT** in `C3-plan.md`, implemented separately in
`../offline_lut_screen.py`: keep all225 legacy INT4 pair codes and the current
group32 FP16 scales; use only31 reserved bytes for learned FP16 pair refinements.
The candidate includes an exact original-INT4 fallback and selects under actual
served-K/V reconstruction loss. This gives a stronger local-error property
than the two scale-free candidates.

## C03 measured update

`../evidence/c03-lut-layer23.json` records a complete10.13second GPU run with
2.296GB peak allocated memory. All225 legacy entries, production bytes/scales,
and old-byte reconstruction were bit-exact. The independent checker confirmed
served-K four-coordinate RoPE-pair and served-V two-coordinate squared error
never increased relative to current INT4 on the held-out inputs. Extra entries
were selected for21.7–25.1% of K bytes and16.1–17.1% of V bytes.

| Loop | Both K/V LUT output RMSE / INT4 | Both LUT softmax KL / INT4 | Only V LUT output RMSE / INT4 |
|---|---:|---:|---:|
| 0 | 1.3274 | 1.0776 | 0.9941 |
| 1 | 0.9959 | 0.7437 | 0.9855 |
| 2 | 0.7610 | 0.7151 | 0.9762 |
| 3 | 0.8822 | 0.7991 | 0.9033 |

The both-K/V candidate fails the strict INT4 quality-preservation screen in
loop0 despite its verified reconstruction guarantee. K-only refinement also
worsens loop0 output error (1.2935×), while V-only produces modest improvements
in all four loops. This local test does not establish model-quality improvement
for V-only. The parent separately reports that the F04 shared-LUT decoder
ablation is approximately1–2% slower than F02; its exact performance evidence
belongs to the fixed-format experiment record. C03 therefore supplies no
validated format satisfying both quality preservation and the user's speed
target.

Next, a quality screen must add the **actual original-trained VQ book and its
official production reader**. The user-facing criteria should be shown
separately: (A) closer to BF16 than original VQ, and (B) the stronger condition
of retaining current INT4 fidelity. A lower-bit residual may satisfy A while
failing B; that is an explicit quality/performance tradeoff, not preservation
of current INT4. Neither condition is established by comparison only to the
parent table of the residual-trained book.

## C04 measured update: actual original VQ and low-bit residuals

`../evidence/c04-lowbit-layer23.json` completed on A10/A100 in12.58seconds with
2.583GB peak allocated memory, source`b3bad9eed041147818e4a34a5ac8821cd1492365`.
Every2/3/4-bit packed-buffer roundtrip passed, including independent Python-
integer packing checks. Current INT4 bytes, FP16 scales and materialized
reconstruction matched the established oracle exactly. No fitting uses the
eight held-out requests. Original VQ was run through unchanged production
`OfficialAttention`, with its separately trained FP16 parent book. Its observed
BF16 output is compared against exactly the same teacher target as candidates;
its internal QK/KL and pre-cast output remain unobserved.

The original K/V book SHA256 values are
`01082911f0f352058aaffa8589f2a641e8bd6fd257ace7082beb7236653277f0` and
`49641d553b891cc87ac571134111a3629891d8f8bdb7f54e0fb4a51d0cfdcfd4`.
Root matched these to the original-VQ fixed-kernel control; final service-arm
identity verification is tracked by root. Original VQ's absolute output RMSE
was0.015896/0.020920/0.024925/0.017662 for loops0/1/2/3.

| Candidate | Output RMSE / actual original VQ, loops0/1/2/3 | Output RMSE / current INT4, loops0/1/2/3 | KV payload read bytes |
| --- | --- | --- | ---: |
| K4/V2, group32 | 0.1013 /0.0445 /0.0510 /0.0781 | 6.101 /5.040 /4.133 /4.555 | 176 |
| K4/V3, group32 | 0.0310 /0.0157 /0.0200 /0.0268 | 1.868 /1.779 /1.622 /1.564 | 192 |
| K4g32/V2g16 | 0.0851 /0.0404 /0.0453 /0.0649 | 5.125 /4.578 /3.675 /3.784 | 184 |
| K3/V3, group32 | 0.0907 /0.0224 /0.0228 /0.0421 | 5.461 /2.539 /1.847 /2.455 | 176 |

Current INT4 reads208 payload bytes under the same accounting; original VQ
reads64. These count K/V index/residual/scale bytes for one D128 token/head/loop,
excluding tables, HP, metadata and memory transactions. Reduced bytes are not
a speed result.

All four lower-bit formats pass **A on this output-error screen** in every
loop; none passes **B**. Every one of the64 request/head output errors per
loop/candidate is also below its original-VQ counterpart; the largest ratio
across these comparisons is0.1650. For the three K4 variants, QK and softmax KL are exactly
the current INT4 values because K is unchanged. Their larger output error
therefore reflects the changed V representation in this fixed-query test.
Almost all individual request/head outputs also worsen versus INT4:63–64 of64
per loop/candidate, so the failure is not only a single aggregate outlier.
K3/V3 additionally raises softmax KL4.58–8.36times and regresses every
request/head's KL. Keeping K4 is the better supported design choice here.

For an explicit tradeoff that only requires A, K4/V2g32 is the simplest lower-
traffic next reader prototype; K4/V3g32 is the closest measured low-bit format
to current INT4 fidelity, at smaller payload savings. The V2g16 option lies
between them. No candidate can be called quality-preserving relative to current
INT4, and no full-model guarantee follows from the one-layer final-query test.
The implementation/dispatch requirements are in`C5-kernel-proposal.md`.

An independent next quality route is the parent-conditioned child4/G4 table
in`C6-plan.md`. Unlike C01's factorized residual dictionary, it learns separate
children for each fixed parent. Its larger conditional capacity remains
unmeasured; sparse support and3GiB/rank tables are explicit costs. Planning
does not establish that it will retain INT4 quality or improve kernel speed.

## C06 measured update: parent-conditioned children

`../evidence/c06-conditional-layer23.json` completed with all exact controls and
local served-error checks passing. Final persisted wall time is23.18seconds
and peak allocation2.177GB. Conditional child4/G4 output RMSE is
0.2085/0.0988/0.1494/0.2464 times actual original VQ across loops0/1/2/3, so it
passes A. It is12.55/11.19/12.11/14.38 times current INT4, with softmax KL
89.00/53.47/47.44/56.74 times INT4, and fails B.

The fitted parents cover97.26% of held-out K assignments and96.73% of V,
despite only roughly4% of parent slots qualifying. Duplicated exported children
mostly represent intentionally unsupported parents, not collapsed learned
clusters. Fallback does not dominate token counts, but its error contribution
has not been separated and could still be substantial. Served-K/V error tails
remain much larger than INT4. Detailed evidence and the two bounded next
choices are recorded in`C7-analysis.md`.

Root authorized C08 to measure this **same fitted codec's** precomposed-table
reader under A, retaining the failed-B result explicitly. A hot-slot and
four-loop rotating reader test will determine whether the one-gather route
has a useful measured tradeoff. No speed or service result is implied yet.

## Initial choices and their disposition

The most relevant format family is **a learned residual vector code, with no
per-token scale, trained for the exact attention reconstruction arithmetic**.
Its aggressive first screening point is **RVQ4/G4**: a 4-bit residual index per
four channels, separately for each loop, alongside the existing shared 8-bit
base index. Train a small additive residual dictionary shared across base
centroids; optionally precompose base and residual into one lookup table at
export. Keep one residual entry exactly zero.

This is the best first *experiment* for approaching the original VQ dataflow.
It is not yet a replacement for current INT4. There is no evidence that its
1 residual bit/value retains current INT4's 4.5 residual bits/value fidelity.
If the requirement is to be at least as accurate as current INT4, the paired
quality-oriented control is **RVQ8/G2**: one UINT8 code per two-channel residual
vector, using separate base and residual tables, no token scale. Neither option
can honestly be declared both faster and more accurate before fitting and
evaluating it on Ouro.

The acceptance report now separates the user's original-VQ comparison A from
the stronger current-INT4 preservation comparison B. Do not silently substitute
one for the other, or call the existing one-layer output metric a model-quality
result.

## What the current code establishes

1. `python/sglang/kernels/ops/loopvq/residual_encode.py:40-73` indexes one shared
   parent code per four channels, selects a slot-specific BF16 center, computes
   a separate residual for each loop, then stores signed INT4 and one FP16 scale
   per 32 channels. Scale is rounded to FP16 and clamped to its minimum normal;
   residual codes use nearest-even rounding and clamp to [-7,7].
2. `LoopVQ/calibration/residual_codec.py` uses the same group32 formula. Residual
   encoding is detached. `calibration/finetune_codebook.py:99-121,235-280` retains
   nearest parent assignment, BF16 center gathers, FP32 residual addition and
   pre-RoPE K reconstruction, followed by BF16 served-cache conversion. This
   study optimized final-output KL; reconstruction MSE alone is not its quality
   objective.
3. `residual_attention_payload_cuda.py:14-68` still loads the parent, residual
   nibbles and scales; the scalar residual decode sits before K RoPE/BF16
   conversion and V BF16 conversion. It is already fused inside attention.
   Merely selecting INT2 does not remove those dependencies.
4. `official_quant_cuda.py:184-195` instead uses a Q/RoPE algebraic rearrangement.
   Substituting this into the current residual model changes rounding. A new
   codec may train for new arithmetic, but it must not be described as bitwise
   equivalent to the retained R13/current INT4 contract.
5. The previous residual accuracy study was explicitly canceled and its
   evaluation outputs deleted (`LoopVQ/experiments/residual_ablation/record.md`,
   final section). Its training artifacts are useful provenance; there is no
   completed retained five-benchmark accuracy table to cite as proof. New
   validation for this task must have a new manifest and results directory.

## Exact storage calculation, not a bandwidth measurement

The table is for one K **or** V, D128, one token/head/loop. Base indices are
shared across four loops: 32 bytes allocated per core-layer token/head, or
8 bytes when amortized per loop. Each attention invocation still reads those
32 bytes, because it needs every parent index in that loop.

| Format | Extra residual bytes per loop | Amortized stored bytes / 128 values | Total stored bits/value | Minimum index/residual bytes read in one loop |
|---|---:|---:|---:|---:|
| Original VQ | 0 | 8 | 0.5 | 32 |
| Current INT4 group32 | 64 codes + 8 scales | 80 | 5.0 | 104 |
| RVQ4/G4 | 16 | 24 | 1.5 | 48 |
| RVQ4/G2 | 32 | 40 | 2.5 | 64 |
| RVQ8/G2 | 64 | 72 | 4.5 | 96 |

These omit centroid loads, location lists, RoPE, HP prefix/recent tokens,
padding, allocation alignment and transaction duplication. Current history
storage is 10 times the base-only payload, but its per-loop compulsory
index/residual read volume is 3.25 times, **not 10 times**. Neither ratio predicts
kernel latency by itself.

Precomposition also has a large cost. For D128/H8/192 slots and both K+V,
current BF16 decode tables occupy 192 MiB per TP rank. Combining 256 parents
with 16 children grows them to 3 GiB per rank. One active slot's K+V tables grow
from 1 MiB to 16 MiB. Cache residency cannot be assumed just because the active
tables fit nominally within L2.

For RVQ4/G4, the extra 2.8125 GiB of tables is offset by payload savings only
after approximately 17,554 total coded tokens across requests, excluding HP.
For batch16, this is about 1,097 coded tokens/request. The estimate follows
directly from 56 saved bytes per token/head/slot/kind, not GPU measurement. At
batch1/context2K, precomposition can increase total memory despite reducing
per-token history. Fixed-KV-capacity and fixed-total-memory comparisons answer
different questions and both should be reported.

## Concrete codec proposals

### A. RVQ4/G4, the latency-oriented candidate

Retain parent assignment `i` and base center `C[slot,head,group,i,4]`. Learn
`R[slot,head,group,16,4]`; fix `R[...,0,:]=0`. Encode each loop's four-channel
residual with a 4-bit child `j`. Do not share `j` across loops initially: doing
so would reduce residual rate to 0.25 bit/value and is an untested, much stronger
accuracy constraint.

Use the exported served reconstruction as the assignment target. A possible
new codec contract is `T[i,j]=BF16(C[i]+R[j])`, with `T` the stored BF16 combined
table. This introduces a pre-RoPE rounding boundary for K and therefore is a
new numerical contract. It must be present during fitting, KL finetuning and
the independent reference; it cannot be slipped into direction 1. An alternative
FP32 combined table preserves an FP32 pre-RoPE sum but doubles the expanded
table memory. The initial test must make this choice explicit.

Lay children out as contiguous packed nibbles in the existing page8/token/head
order. Read parent and child together; form `(i << 4) | j`; gather the already
composed center. It removes the dynamic scale load, integer-to-float residual
conversion and per-channel residual FMA. It adds a child-index read and a
larger centroid working set. Keep the existing explicit K RoPE/rounding first;
changing Q/RoPE order is a separate quality candidate.

Train `R` shared over parents before trying a fully parent-specific table.
The historical 12×2048 calibration tokens give roughly 96 samples per parent
on average and only six per child if split uniformly into 256×16 clusters.
Actual occupancy is skewed; a free refined table can overfit badly. A shared
16-vector additive dictionary has 1/16 the parameter count of the existing
256-vector dictionary while its exported combined table is still 16 times
larger. Parent-cluster conditioning can be a later measured alternative.

### B. RVQ8/G2, the accuracy-oriented control

Learn 256 two-channel residual vectors for each slot/head/group. Store a UINT8
residual index per two values. Decode base and residual in parallel and combine
them under an explicitly specified arithmetic contract. This has 4 residual
bits/value rather than current 4.5 including scales; its residual dictionary
has the same size as the base decode table, so factorized tables are about
384 MiB/rank in total. Do not form the 256×256 Cartesian-product table.

The possible benefit is nonuniform, vector-aware residual resolution without
per-token scale traffic or INT4 unpacking. The costs are another random gather
and base/residual combination; its 96-byte per-loop payload is only slightly
smaller than current 104 bytes. It is a quality comparator, not an assumed
route to a 3% latency gap. Distribution shifts and rare residual magnitudes
can make a static dictionary worse than a token-adaptive INT4 scale.

### C. Conditional follow-ups, not defaults

- If K dominates distortion, test K RVQ4/G2 and V RVQ4/G4, rather than reducing
  both equally. Choose from measured attention/logit sensitivity, not from
  another model's bit allocation.
- Fixed power-of-two scales or INT2/INT3 keep simple unpacking, but tightening
  the range can increase clipping and does not remove pre-RoPE reconstruction.
  They are not an accuracy improvement by construction.
- A sparse BF16 exception path can guarantee small **local reconstruction**
  errors by escaping outliers, but exception metadata, irregular reads and
  worst-case fallback rate must be charged. No constant low-bit worst-case
  storage or latency guarantee follows.
- RoPE-commutative additive coding is a coherent larger redesign, with primary
  precedent in CommVQ. It changes base representation and floating-point
  grouping, needs new Ouro training and a new correctness reference, and is
  not an inexpensive residual-format patch.

## What can and cannot be guaranteed

If a codebook includes a zero correction and encoding chooses the minimum of
an explicitly evaluated loss over candidates, then the selected loss cannot
exceed the loss of the zero correction on that same input. This is a finite
candidate-set property, not a learned generalization claim.

The parent dtype also matters: the residual pool uses BF16 decode centers,
whereas the official VQ reader takes FP16 centers. The zero-correction statement
is relative to the same BF16 parent reference, not automatically the original
official VQ output. A materialized FP16-parent control with matched attention
arithmetic is useful for quantization screening but is not a bit-exact replay
of the official Q/RoPE-reordered kernel.

For K, a guarantee about served K requires evaluating the actual RoPE and BF16
rounding, including paired low/high channels. Independent pre-RoPE group MSE
does not automatically imply that guarantee after rounding. For final-output
KL, autoregressive generations, or benchmark accuracy, this local property
does not supply a guarantee at all. Keeping current INT4 as an encode-time
fallback can preserve a specified local error bound, but sacrifices a fixed
storage/latency bound and still does not prove global model-quality dominance.

Therefore “closer to BF16 and within 3% of VQ” is a joint experimental
acceptance condition, not a theorem of any low-bit residual format listed here.

## Exact first experiment and promotion rules

1. Use real captured Ouro inputs and the frozen original/residual-aware books.
   `2026-11-27-residualquant-profile/integration_probe.py` documents the existing
   manifest, tensor hashes and book import path. Separate training prompts from
   validation prompts; never fit on the timing/evaluation inputs.
2. The new task-local `offline_rvq_screen.py` implements the initial A/B screen
   under `C1-plan.md`; it awaits parent-managed GPU execution. It emits codebook SHA, split prompt
   hashes, shape, arithmetic contract, raw and attention-weighted K/V error,
   per-layer/loop outliers, and actual byte counts. Include original VQ and
   current INT4 as unchanged controls. Examine layers0/23/47 initially, all
   four loops, and short/2K/8K/long contexts; use new held-out data for domain
   shift and long-context claims.
3. Evaluate raw reconstruction, QK error, attention output and final logits
   against BF16. K weighting can use held-out query covariance or Fisher
   sensitivity; V weighting can use attention probabilities. These are
   screening proxies. Use final-output KL with the exact exported codec and
   repeated cache-compounding forward passes for promotion to a kernel trial.
4. Candidate A passes the strict quality screen only if held-out final-output
   KL is no worse than current INT4, and it improves original VQ, under matched
   data/model/HP8+64/R4/arithmetic settings. Report uncertainty across prompts;
   do not accept a tiny aggregate win with severe layer/loop/tail failures.
   This is a proposed conservative screening criterion, not an already
   measured result. If only the weaker VQ comparison passes, label it a
   quality/performance tradeoff rather than the requested replacement.
5. Only then implement the selected layout in a new opt-in codec/backend.
   Independent reference-vs-kernel output/LSE checks, finite/boundary/HP/page
   lifecycle/graph tests remain mandatory. New codec outputs are not expected
   to match R13 token-for-token; kernel implementation must match its own
   reference, while quality must be compared independently to BF16/current
   INT4. Do not relax direction 1's strict R13 tests.
6. Time original VQ, current INT4 and the candidate on the same GPU and matched
   workloads. Report attention latency, encode cost, decode service throughput,
   prefill and full request latency separately. The user’s 3% requirement needs
   its named denominator; `1.03×` latency and `0.97×` throughput differ slightly.
   Include expanded-table memory and warm/cold working-set behavior. Reject
   failures before reporting accepted performance.
7. Full-model quality comparison must use a new evaluation manifest and
   sample-level paired results. Historical canceled accuracy outputs must not
   be recreated or reused as if they were current results. A short logits/KL
   screen is not a completed benchmark suite.

Proposed file boundaries: `LoopVQ/calibration/residual_codec.py` and
`finetune_codebook.py` for an opt-in new codec and its trained/exported contract;
SGLang `python/sglang/kernels/ops/loopvq/residual_encode.py`, a **new** attention
module and explicit dispatch/config for the new format; cache-pool allocation
and page publication need distinct layout/version metadata. Preserve existing
format compatibility and reject mismatched books/payload versions. These are
proposals, not edits performed by this review.

## Research references and their limits

- [KIVI](https://arxiv.org/abs/2402.02750) reports different useful quantization
  axes for K and V. It supports testing asymmetric residual treatment, but did
  not evaluate Ouro loop-coupled residuals.
- [KVQuant](https://arxiv.org/abs/2401.18079) motivates pre-RoPE keys,
  sensitivity-weighted nonuniform levels and explicit outlier handling.
  Its reported model/quality/speed results do not establish ours.
- [CommVQ, section4.2](https://arxiv.org/html/2506.18879v1#S4.SS2) designs
  RoPE-commutative codebooks to move reusable work outside per-token decoding.
  Its approach is relevant to a larger redesign; it neither proves current
  INT4 rounding can be reordered nor guarantees performance on this kernel.

No GPU training, GPU correctness test, or timing was performed by this
accuracy-review subtask before handoff. Source inspection, primary-source
review, explicit byte/table arithmetic, C01 harness implementation and local
syntax validation were completed. Any subsequent C01 result must be read from
its actual output artifact and execution receipt, not inferred from this plan.
