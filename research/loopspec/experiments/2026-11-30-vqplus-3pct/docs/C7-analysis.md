# C07: measured diagnosis and two next choices

Analysis only. No new codec implementation or GPU experiment belongs to C07.
The user's A criterion (closer to BF16 than original VQ) and the stronger B
criterion (retain current INT4 fidelity) remain separate. The measured quality
evidence is one captured layer and its final query, not task accuracy.

## What C06 establishes

`../evidence/c06-conditional-layer23.json` completed at source
`566e5dbfdae91706353ef9b3a84159a12bba6a19`. Final persisted wall time is23.18s
including artifact completion (root's earlier progress read was22.67s), peak
allocated memory2.177GB. All exact pack/control and local-error gates passed.

| Loop | Output RMSE / original VQ | Output RMSE / INT4 | Softmax KL / INT4 |
| --- | ---: | ---: | ---: |
| 0 | 0.2085 | 12.5508 | 89.0000 |
| 1 | 0.0988 | 11.1872 | 53.4718 |
| 2 | 0.1494 | 12.1061 | 47.4387 |
| 3 | 0.2464 | 14.3757 | 56.7393 |

This candidate passes A in all loops and fails B. It materially improves the
same-parent control, but conditional capacity did not close the INT4 gap.
No full-model or speed result follows from that statement.

Only2585/65536 K parent slots and2543/65536 V slots qualify for fitting, yet
they cover97.26% and96.73% of held-out token/group assignments respectively.
Eligible entries select zero only0.06–1.46% of the time. Thus fallback does
not dominate **token count**. It could still dominate **error or attention**:
the present JSON does not split error by support or attention weight. It would
be incorrect to diagnose the failure as insufficient coverage alone, or rule
out the effect of a small unsupported tail.

About944000 duplicated child slots per table mostly arise from deliberately
duplicating the parent in unsupported slots: for example K loop0 has944304
duplicates, of which `(65536-2585)*15=944265` are required fallback duplicates.
This is not evidence that almost all learned children collapsed. Among
eligible slots the learned children are used broadly.

Served-K aggregate RMSE is1.64–2.39 times INT4, while maximum absolute errors
are3.91–4.43 versus0.31–0.38. Served-V RMSE is2.49–4.15 times INT4, with maxima
1.41–2.09 versus0.10–0.15. QK RMSE is2.29–3.15 times INT4 but KL rises much
more. These observations support concerns about static one-bit residual range
and probability-sensitive errors. They do not identify which tokens cause the
output error; no per-support or probability-weighted causal attribution was
measured.

C05's root-reported paired reader result is also decisive for prioritization:
V2g32/g16 is approximately115.3–115.9us, effectively the same as F05 INT4 at
approximately115.6us; V3g32 is approximately118.1us, slower. Original VQ is
approximately100.6us. Root retains the exact C05 raw timings. Reduced V bytes
alone did not produce a useful speed gain; its scale loads, parent gathers,
conversion and FP32 reconstruction remain. These are observations on this
reader/workload, not a universal bandwidth diagnosis.

## Choice 1: measure the already fitted combined-table codec under A

Root has authorized C08 to answer the remaining specific speed question:
replace the scalar residual recovery with a combined parent/child BF16 table
lookup using the **existing C06 table artifact**, without retraining. Keep
materialized K RoPE/BF16 and HP arithmetic. Measure both a hot16MiB slot and
four rotating slots totaling64MiB against original VQ, F12 and current INT4.
Check an independent new-codec oracle. This is justified because C06 passes
A, not because it retains INT4 precision. It is a bounded prototype, not an
endorsement of a3GiB/rank production deployment.

Promote this point as an experimental precision/speed tradeoff only if the
paired reader improvement is real and the rotating working set remains
acceptable. If no gain exists, stop the table-reader route for this format.
If the <=3% reader target passes, still report full-service integration,
encoding cost, other layers and task accuracy as unverified. The final answer
must not join quality from one codec with timing from a different codec.

## Choice 2: fixed K4 with statically selected V3/V4 groups

This is a possible **quality/storage** follow-up, not a currently supported
speed win. C04 establishes K4/V3 output error1.56–1.87 times INT4, with exactly
unchanged QK/KL; K3 hurts KL strongly. Keep K4. Let a fixed calibration-only
mask choose V3 or V4 by `(layer, loop, head, group32)`, or first use coarser
per-head choices so every CTA has one uniform decode mode. V2 should be an
explicit more aggressive A tradeoff, not the first attempt to approach B.

For fixed K4 probabilities, each output coordinate depends only on its own V
coordinate. Squared output error therefore adds across disjoint V groups,
including final per-coordinate BF16 rounding. Use training requests0–7 to
measure the actual group output losses under K4 and the same BF16 teacher;
allocate the fixed bit budget by those measured losses, keeping an all-V4
control. Freeze masks and budgets before evaluating requests8–15. This uses
the available training final queries, so it does not prove generalization to
other queries, histories or layers. B remains an empirical held-out gate.
If every lower-bit group increases the relevant loss, a strict zero-regression
allocation can reduce to all-V4; useful compression is not guaranteed.

Avoid per-token format headers and variable-length token streams initially.
A per-head mode permits a static page/head offset table and uniform CTA
branch; groupwise modes may introduce divergence and less aligned loads.
All new dispatch/fallback paths and the cache memory planner still need a
versioned format. Because C05's V3 reader is slower, even an excellent quality
result would not justify claiming acceleration without a separate paired
kernel result. Do not launch this implementation while C08 can answer the
more direct one-gather hypothesis.

## Why nonuniform or scale folding is not an additional recommendation yet

An eight-level nonuniform V3 scalar code, with unchanged token-adaptive FP16
scale, could reduce average error relative to uniform V3. However eight levels
cannot contain all15 legacy INT4 levels, so an exact INT4 fallback requires an
additional format choice. A tiny learned LUT still adds dependent lookup work;
C03's V-only refinement gave modest quality improvement and F04's LUT recovery
did not improve speed. Those results do not rule out every scalar LUT, but do
not support prioritizing another LUT now.

Exact full precomposition of the current residual codec must condition on the
parent, residual code **and the token's FP16 scale**. A small static table
cannot silently discard that scale dimension. Precomputing only `scale*code`
is possible because FP16 times a small integer is exactly representable in
FP32, but the parent add remains and the new lookup competes with very cheap
arithmetic. Storing per-token product tables increases payload. The C08
precomposition avoids those costs by changing the codec to C06, whose measured
quality tradeoff is explicitly reported.

At this point no new format has a measured joint result satisfying the user's
speed target. Current INT4 remains the precision reference; C04/C05 and C06
are measured tradeoff candidates. The next concrete action is C08, followed by
an evidence-based decision rather than assuming B is mandatory or A is enough
to infer speed.
