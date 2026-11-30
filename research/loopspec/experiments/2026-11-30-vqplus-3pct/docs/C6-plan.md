# C06: parent-conditioned child4/G4 feasibility and proposed screen

Status: **root authorized offline implementation** after reviewing this plan.
Root requested an independent design after C01/C02's
factorized dictionaries failed to retain current INT4 attention fidelity. No
C06 trained table, production reader or GPU result exists yet. Reviewed
source revision: `b3bad9eed041147818e4a34a5ac8821cd1492365`; concurrent changes
outside this proposal are preserved. C06 does not block fixed-format service
validation.

## 1. Purpose and decision

Test a genuinely different source of modeling capacity: condition each
16-entry, four-dimensional residual dictionary on the already selected
parent, instead of sharing residual entries across all 256 parents as C01 did.
The current residual-ft book and production shared parent assignment remain
frozen. The primary candidate uses a **BF16 precomposed table** and preserves
the current materialized-K arithmetic. FP16 export and official Q/RoPE
reordering are separate possible experiments, not implicit optimizations of
this candidate.

The experiment answers whether this extra conditional capacity improves held-
out attention enough to justify the table and reader cost. Criterion A is
lower BF16 attention-output error than the actual original-trained VQ
production output; criterion B is no worse output error and softmax KL than
current INT4, separately in every loop. Passing A while failing B is a stated
quality tradeoff. Neither criterion proves full-model accuracy or speed.

## 2. Exact codec and training steps

Use the same hash-verified layer23 snapshot, requests0–7 for fitting,
requests8–15 for evaluation, all four loops, and only token positions
`[8, N-64)` for fitting/codec error. Keep HP8+64 unchanged. Assert request-ID
and input-token-hash separation. Import the unchanged production parent and
INT4 encoders, and recheck INT4 bytes/scales exactly.

For each `(kind, loop, head, group4, parent)` fit 15 residual vectors plus
immutable residual zero. Export

```
T[kind, loop, h, g, parent, child, d4]
    = BF16(FP32(parent_bf16[h,g,parent,d4]) + residual_fp32[child,d4])
T[..., child=0, :] = parent_bf16
```

Children are independent across loops. Parent indices remain shared across
four loops. The stored child is four bits per group4 per loop: **one residual
bit per element**, or **1.5 total payload bits per element** after amortizing
the shared parent. This excludes the enlarged table and HP storage.

Before fitting, emit a support census for every `(head, group4, parent)` using
training data only: token counts, number of distinct training requests,
quantiles, empty fraction, and histograms. The parent assignment is shared
across loops, so support is identical across loops within each kind. Freeze
eligibility at **at least64 coded training tokens from at least4 distinct
training requests**. An ineligible parent has all16 children equal to the
original BF16 parent; held-out observations never enable or train a parent.
Report both the fraction of eligible dictionaries and the train/held-out token
mass that they cover, distinguishing unseen and low-support parents. This
minimum is a screening choice, not a statistical guarantee.

For eligible parents, initialize 15 nonzero children by deterministic seeded
sampling without replacement from that parent's training residuals. Use
seed20261130 with recorded kind/loop/group offsets, and 16 Lloyd iterations.
Assignments enumerate all16 **exported BF16** candidates and use direct
four-dimensional squared differences, avoiding norm-expansion cancellation.
Update nonzero residual centroids from assigned FP32 residual means; preserve
empty clusters and reset child0 exactly to zero after every update. Keep all
15 slots even when duplicate exported centroids result, and report duplicate
counts. Do not tune eligibility, iterations or seed against held-out results.

V encoding selects the least-error of16 actually exported BF16 vectors for
each parent/group, with child0 first in ties. For K, independently pair group
`g` with `g+16`, which supplies its four RoPE partners at offset64. Enumerate
all16x16 child pairs in bounded chunks, apply the actual FP32 RoPE coefficients
and final BF16 rounding, and select the least-error **served eight-dimensional
vector**. The target is the BF16 teacher K after the identical RoPE path.
Including `(0,0)` proves local served-K SSE cannot exceed this same BF16-parent
control. It does not prove dominance over current INT4, actual original VQ,
softmax error, or attention output. The exhaustive selector is an offline
quality screen; its encoder cost must be measured before serving deployment.

Pack two child nibbles per byte in group order; independently unpack and
reconstruct through combined index `(parent << 4) | child`. Compare the
result against direct table selection, check child0/fallback bit-exact, and
verify every evaluated K RoPE-pair/V-group local error against its zero-child
control. Report child0 selection rates and full child-usage histograms. All HP
tokens use their original BF16 values. If fallback dominates, a negative result
rejects this data/fit procedure, not every possible conditioned child codec.

## 3. Scope and implementation outline

Add task-local `offline_conditional_screen.py`
and update this plan with the exact command and source hashes. Reuse the
input/provenance, production INT4 and metric helpers already independently
reviewed in `offline_rvq_screen.py`, `offline_lut_screen.py` and
`offline_lowbit_screen.py`; do not modify these established evidence scripts.
Reuse C04's actual `OfficialAttention` original-book assembly, with the same
teacher-output arithmetic as the candidate metrics. The original-book hashes
must match the original-VQ service identity. Do not invent unobserved original
VQ QK, softmax KL or pre-cast FP32 output.

Store fitted tables and support masks as a separate task evidence artifact,
with input/book hashes, explicit dimensions/dtype, fitting settings, and
training-request IDs. No production source, model, evaluator, dispatch,
training corpus or service flags change. Root owns Git synchronization and
the single-GPU execution.

## 4. Feasibility, costs and success checks

At N2048 there are `8*(2048-72)=15808` coded training tokens per head/group.
Across256 parents the arithmetic mean support is only **61.75 samples per
parent**, or about4.12 samples per learned centroid if all15 were fitted.
The actual distribution and eligible fraction are unmeasured. A parent-
conditioned model may capture residual shapes missed by C01, but sparse
parents, correlated tokens, and limited prompt diversity can make a large
table overfit. There is no evidence yet that this one-bit residual can match
the four-bit, token-scaled current INT4 codec. B is a demanding empirical gate,
not an expectation or a theorem.

| Quantity | Exact accounting for this workload |
| --- | --- |
| One kind/loop/head table | 32 groups *256 parents *16 children *4 dims *2B =1MiB |
| One kind/loop/rank table | 8 heads *1MiB =8MiB |
| One active K+V loop/layer slot | 16MiB, versus1MiB of current parent tables |
| One core layer, K+V and four loops | 64MiB |
| Full48-layer TP-rank decode tables | 3GiB, versus192MiB current tables |
| New KV stored bytes per token/head/loop | 16B amortized shared parents +32B children =48B |
| New KV index bytes read per token/head/loop | 64B parents +32B children =96B |
| Current INT4 KV stored/read payload | 160B /208B respectively |

The byte totals exclude HP, table gathers, page metadata, queries, RoPE,
cache-line effects and write cost. The proposed table reads one BF16x4 vector
using the combined12-bit code, eliminating separate parent/residual/scales
and residual multiply-add. However, a1MiB per-head table exceeds SM80's164KiB
shared-memory capacity, so the original whole-head shared-table strategy
cannot simply be enlarged. A task-local global-table reader would first
retain the F02/F05 K RoPE/reduction contract. The16MiB active-slot tables may
nominally fit in A100 L2, but this does not establish their cache residency or
speed, especially while multiple slots and model weights compete.
The offline table uses parent-major storage for clarity. A later reader may
permute the same values to child-major `(child << 8) | parent` order: that
keeps frequent-child entries across parents closer, whereas parent-major
keeps children of one parent together. Such a permutation must be proven
elementwise equivalent; choose and measure it using recorded child usage,
without assuming either order is faster.

Require hash/split/pack checks, exact INT4 equivalence, exact zero fallback,
and independent local served-SSE checks before interpreting quality. Report
served reconstruction, QK RMSE/tails, teacher-to-candidate softmax KL, and
FP32/BF16 attention-output error by request/head/loop. Compare the conditioned
candidate against current INT4, its BF16 parent, the BF16 teacher, actual
original VQ output, and the already measured C01/C02 factorized results with
their differing fit settings stated. Do not attribute differences solely to
conditioning when initialization, supported-parent policy and selection also
change. Report request/head regressions as well as aggregate A/B gates.

## 5. Risks and stopping rules

- Fixed zero only protects the stated same-parent local reconstruction loss;
  C03 already demonstrated that such a guarantee can worsen attention output.
- Precomposition changes the K rounding boundary. Keeping current K RoPE
  means the official Q/RoPE rearrangement is not bitwise interchangeable.
- A two-byte FP16 table is not automatically the same codec as this BF16
  table. It changes pre-RoPE values, may fail to represent extreme BF16 parents,
  and V still needs its specified BF16 conversion. Evaluate it independently
  before using its results.
- Conditional tables increase overfitting risk and resident weight memory.
  Unsupported parents must not be trained using held-out data or silently use
  factorized centroids, which would introduce an unplanned third model.
- The teacher snapshot has one query per request and no compressed rollout.
  Neither passing A nor passing B validates task benchmarks or generation.
- If A fails on any loop, stop this small-data candidate; do not build its
  production reader. If A passes but B fails, offer only a documented quality
  tradeoff for a later speed prototype. If both pass, next test other captured
  layers and independent prompts before any whole-model claim.
- A timeout, OOM or failed exactness check produces incomplete evidence, not
  an algorithmic pass. Changes to fit policy after observation require the
  next codesign round and must retain this result.

## 6. Bounded validation and proposed command

The first action after implementation authorization is the training support
census, then the fixed procedure above. Root may run one free A100 with the
existing environment, a30-minute wall cap, and an8GiB allocation budget.
These are resource budgets, not measured elapsed time or memory.

Chunk fitting by at most8 `(head,group4)` groups. With all15808 training tokens,
the main FP32 candidate tensor is `8*15808*16*4*4 =32374784B` (about30.9MiB).
The entire current kind/loop's BF16 table is8MiB and its FP32 centroids16MiB.
Sort/group parent memberships once, keep per-parent counts/offsets, and avoid
launching one Python/CUDA fit per parent. Vectorized gather/assignment and
flattened `(group,parent,child)` scatter reductions process each8-group chunk.
The worst-case arithmetic count across K/V, four loops and16 iterations is
about8.29billion four-dimensional candidate distances before support filtering;
this is not a runtime prediction. Persist progress after each chunk.

For K selection, at most8 RoPE group-pairs and256 tokens per chunk produce
`8*256*256*8*4 =16777216B` (16MiB) per FP32 candidate tensor; release rotated
and loss temporaries between chunks. Stream kind/loop evaluation and move
completed tables to CPU so the full-model3GiB table is never allocated for
this one-layer experiment. The saved one-layer BF16 artifact is64MiB before
metadata. Keep progress, errors, peak allocation and elapsed time in JSON.

Proposed CLI, after source and independent review:

```sh
CUDA_VISIBLE_DEVICES=<free GPU> <existing env>/bin/python \
  research/loopspec/experiments/2026-11-30-vqplus-3pct/offline_conditional_screen.py \
  --snapshot <verified a12-inputs-2k> --book <manifest-matched residual-ft> \
  --original-book <verified original-VQ service book> \
  --output <new evidence>/c06-child-layer23.json --layer 23 \
  --train-requests 0 1 2 3 4 5 6 7 --eval-requests 8 9 10 11 12 13 14 15 \
  --min-parent-tokens 64 --min-parent-requests 4 --lloyd-iters 16 \
  --seed 20261130 --wall-seconds 1800
```

Root owns execution after script completion and independent review.

Local pre-GPU validation: Python syntax compilation passed. A separate NumPy
shape/arithmetic check with explicit BF16 rounding covered128 RoPE group-pairs,
six token rows and256 joint candidates; reconstruction followed by full RoPE
confirmed the local-SSE guarantee. Nibble inversion and combined-index lookup
were exact in that check. This is not execution of the Torch/CUDA script and
does not replace its runtime assertions.
