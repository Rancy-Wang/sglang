> Historical research notes. The completed measured verdict and current recommendation are maintained in [report.md](report.md).

# Codesign verdict draft: monitored C08 reader and completed C09 CPU census

Local evidence review,2026-11-30. This document does not modify the shared
report or task context. It uses C01–C06, analysis-only C07, completed C08
reader JSON and the completed C09 CPU bit census. The first C08 monitor ended
prematurely during a connection failure. Its repeat now completes with
**exit0,44 ownership probes and no foreign/unknown GPU processes**; the repeat
is the selected operator measurement below. This is not a service result.

**Current recommendation:** keep current INT4/group32 FP16-scale for the
validated serving path. For codesign evaluation, **C06/C08's BF16 precomposed
parent-conditioned vectors with the consume256 reader are the first measured
A-only precision/speed point within3% of original VQ on this operator fixture**.
Hot-slot overhead is0.119–0.477%; four-loop rotation is0.305% faster. Actual
held-out output error is9.88–24.64% of original VQ's, but11.19–14.38x current
INT4's. Recommend cross-layer table-address stress and broader evaluation of this explicit
tradeoff, not immediate production promotion or an INT4-quality guarantee.
C09 now has a verified8.25MiB compact-table layout, but no GPU speed result.

## 1. Two quality comparisons and three validation levels

**A, the original-VQ comparison:** a candidate's BF16 attention-output RMSE
against the BF16 teacher is lower than the output RMSE of the actual original-
trained VQ production reader. This is the measured proxy for the user's goal
of being closer to BF16 than original VQ. It does not require preserving the
current INT4 residual codec's accuracy.

**B, an additional stricter comparison:** in every tested loop, the candidate's
aggregate BF16 attention-output RMSE and teacher-to-candidate softmax KL are
no worse than current INT4. B is not silently added to the user's requirement;
passing A while failing B is a legitimate, explicitly reported tradeoff.

These comparisons currently measure **one layer23, four loops, eight held-out
requests and one final-token query per request**, all on teacher histories.
They are not perplexity, task scores, generation equivalence or compressed
autoregressive rollouts. Original-VQ internal QK/KL were not observed; its A
control is its actual production BF16 output. Do not invent an original-VQ KL
comparison from a different materialized implementation.

Keep three different validation claims separate:

- Codec checks establish exact packing, decoding, fallback or local
  reconstruction properties under a stated arithmetic contract.
- Attention proxies A/B evaluate the captured-query numerical effect. Local
  reconstruction guarantees do not imply either proxy; C03 supplies a direct
  counterexample.
- Full-model accuracy and end-to-end service performance require additional
  matching evaluations. No C01–C06 new-codec experiment establishes them.

Training dictionaries used requests0–7; requests8–15 were disjoint by request
and input-token hash. C04 fitted no dictionary. Normal encoding selects codes
using each token's actual KV, which is not fitting on held-out requests.
Disjoint IDs do not establish broad prompt diversity or statistical independence.

## 2. Completed evidence and its exact disposition

| Evidence | Observed quality result | Speed evidence for that exact codec | Supported decision |
| --- | --- | --- | --- |
| C01 factorized RVQ4/G4 | Output RMSE7.54–11.66x INT4; B fails | None | Reject as INT4-preserving replacement |
| C01 factorized RVQ8/G2 | Output RMSE2.53–3.70x INT4; KL3.70–10.86x; B fails | None | Lower average QK error does not establish useful attention fidelity |
| C02 larger unweighted fits | RVQ4 output7.28–10.92x INT4; RVQ8 output1.89–7.61x; B fails | None | Stop merely enlarging this fitting budget |
| C03 K+V refinement LUT | Verified local served SSE nonincrease, but loop0 output1.3274x and KL1.0776x INT4 | No matching learned-codec reader timing | Local error guarantee is insufficient; B fails |
| C03 **V-only** refinement LUT | Output0.9941/0.9855/0.9762/0.9033x INT4; unchanged K means identical KL | No matching learned V-only reader timing | **B passes on this limited proxy**; no acceleration or model-quality claim |
| C04/C05 K4/V2g32 | A passes; output4.13–6.10x INT4, B fails | 115.62–115.85us;14.77–15.11% slower than original VQ | Lower storage, no useful speed improvement over same INT4 kernel parent |
| C04/C05 K4/V2g16 | A passes; output3.68–5.12x INT4, B fails | 115.33–115.46us;14.39–14.65% slower than original VQ | At most0.27% below F05 latency here; far from the3% original-VQ gate |
| C04/C05 K4/V3g32 | A passes; output1.56–1.87x INT4, B fails | 118.01–118.09us;17.01–17.38% slower than original VQ | Closest tested lower-bit format to INT4 quality, but2.02–2.16% slower than F05 |
| C04 K3/V3g32 | A passes; output1.85–5.46x INT4, KL4.58–8.36x; B fails | Not included in C05 reader tests | Keep K4 for the better-supported mixed K/V direction |
| C06 parent-conditioned child4/G4 | A passes; output11.19–14.38x INT4 and KL47.44–89.00x; B fails | C08 consume256 monitored101.10–101.38us;0.12–0.48% slower than original; rotation0.30% faster | Measured A-only operator point; cross-layer table stress and broader validation required |
| C07 | Analysis only | No new timing | Does not create an additional measured candidate |

Sources: [C01](../evidence/c01-rvq-layer23.json),
[C02](../evidence/c02-rvq-layer23.json),
[C03](../evidence/c03-lut-layer23.json),
[C04](../evidence/c04-lowbit-layer23.json),
[C05](../evidence/c05-lowbit-kernel.json),
[C06](../evidence/c06-conditional-layer23.json),
[C07 analysis](C7-analysis.md),
[C08 monitored reader](../evidence/c08-a13-repeat2.json),
[C08 ownership monitor](../evidence/c08-a13-repeat2-ownership.json),
[C09 CPU census](../evidence/c09-table-census.json).

C01–C03 parent-only controls use the residual-trained book, not the actual
original-trained VQ bundle. Their A comparison was not directly tested in
those runs. Do not label that parent-only control as original VQ. C04 and C06
restore the actual original book/production-reader control with explicit
hashes; the final service comparison must verify its matching bundle identity.

C04's A result is not only an aggregate accident: every tested request/head
output error is below its original-VQ counterpart. K4/V3's aggregate output
RMSE is1.57–3.10% of original VQ's, while K4/V2g32 is4.45–10.13%. These are
**ratios of attention-output error**, not percentage improvements in task
accuracy. C06's ratio is9.88–24.64% of original VQ's.

C05 uses all16 real requests for kernel timing/correctness and the same codec
as C04; its held-out quality evidence remains C04. The C05 INT4 parent is
F05LOC-only,115.56–115.67us; original VQ is100.61–100.85us. The reduced-bit
candidate must be compared with this same optimized parent, not only with
the approximately128us unoptimized current reader, to attribute a gain to the
format change.

## 3. What the evidence says about storage choices

For current serving, keep shared UINT8 parent/group4 over four loops, INT4
residuals in[-7,7], FP16 group32 scales, and the existing pre-RoPE K/BF16
boundaries. This preserves the existing residual codec while validated
fixed-format operator changes pursue speed. It is not a new proof of the
model's task accuracy, but avoids accepting a new measured precision loss.

If reduced payload is the main objective and the explicit B tradeoff is
acceptable, **K4/V3g32 is the best measured lower-bit precision point** among
these scalar candidates. K stays unchanged; V error is larger, and latency
is worse. It should be described as a memory/precision option requiring
production integration, not as the solution to the user's speed target.
K4/V2g16 uses fewer payload bytes but loses more precision and offers only a
tiny measured latency change. No choice here justifies a general accuracy
guarantee relative to BF16.

If the objective includes improving current INT4 proxy precision, **C03's
V-only learned refinement is a real positive local result**. It uses the same
bit rate plus a1KiB learned table. It is not a compression win and has no
matching learned-reader speed result. F04 times an exact original signed-
INT4 grid LUT applied to both K and V; its source explicitly contains no
learned refinement. F04's slower result is a useful mechanism warning, but
must not be pasted alongside C03 V-only quality as though one deployed codec
produced both measurements.

The scalar low-bit experiments preserve token-adaptive scales; the scale-free
vector experiments remove them. The latter's much larger error tails make
range coverage a plausible concern. The available metrics do not prove that
outliers, dictionary fitting, RoPE rounding or attention-weight alignment is
the sole cause. In particular C06 eligible parents cover97.26% of held-out K
assignments and96.73% of V. Fallback is not dominant by token count, but its
contribution to attention error was not isolated.

## 4. C08 monitored matching reader result

C08 reuses C06's exact fitted tables and selectors, with hash-bound held-out
child-byte reproduction. It removes residual scale/dequantization arithmetic
through a precomposed BF16x4 lookup and retains K RoPE and HP semantics. Its
single active slot allocates16MiB of K/V tables; all four loop slots allocate
64MiB. Observed unique entry/sector footprints are reported separately from
allocated bytes and cache behavior.

The completed A13 A100-SXM4-80GB repeat passes independent oracle checks,
exact consume256/loc-only output/partial/LSE comparison, and C06 held-out byte
reproduction. Hot consume256 medians for loops0–3 are101.2016/101.0992/
101.1440/101.3824us versus100.7216/100.9792/101.0048/101.0592us for actual
original VQ. The four-loop sequence is408.2944us versus409.5424us, or
**102.0736 versus102.3856us per attention**. The loc-only reader remains slower:
108.52–109.83us hot and439.7248us per four-loop sequence. Select consume256.
The monitor finishes normally with44 probes, exit0, no signals, no foreign or
unknown GPU processes, and no monitor errors. The initial incomplete-monitor
run gave similar timings; it is retained as historical evidence, not needed
for this selected result.

The observed32-byte address-sector footprint over all loops is5,671,168bytes
(5.40845MiB), much smaller than64MiB allocated. These are addressed sectors,
not measured cache misses or traffic. A compact table cannot assume that all
64MiB of the old table were streaming through HBM on each replay.

Actual reader A passes in every loop; B-output fails, consistent with C06's
larger output and KL errors. C10 is authorized to repeat the layer23 table
contents at48 distinct per-layer addresses in actual loop-outer/core-inner
execution order. It tests table-address working-set pressure, not real48-layer
model accuracy. That stress, full-model accuracy, all-layer/context behavior,
actual encoding cost, cache planning and same-card full-service throughput
remain unresolved. No production promotion follows
from this operator result.

## 5. How C09 can change the decision

C09 is planned as raw-bit exact deduplication within each kind/loop/head/group
and a direct uint16 centroid ID. It may preserve C08 output exactly while
removing separate parent/child loads and reducing decode-table size. It cannot
improve C06's numerical fidelity merely by reindexing. An exact C09 result
inherits the same A/B distinction as C08.

The CPU census completed on the original recovered channel, without a
duplicate launch or GPU work. Exact raw-bit first-occurrence canonicalization
verified all8,388,608 source vectors, including the signed-zero distinction
in an independent synthetic check. The eight tight vector tables total
6.34539MiB plus8224bytes of optional group offsets. Measured K maximum541
and V maximum511 allow uniform K544/V512 pitches: **8.25MiB across four loops,
2.0625MiB active K/V slot**. Uniform512 is invalid for seven K groups/loop.
These pitches are measured for layer23 only, not a whole-model guarantee.
The new reader implementation is authorized; no C09 GPU result exists yet.

Direct uint16/group4 costs **4 total bits/value**, with KV128B stored/read per
token/head/loop. This is smaller than current INT4's160B stored/208B read, but
larger than C08's48B stored/96B read. At B16/N2048 with31616 coded tokens, the
payload increase over C08 is77.1875MiB. With the chosen8.25MiB compact table,
cache plus decode tables are21.4375MiB larger per core layer than C08, before
any encoder map; C09 is not a total-memory improvement over C08 here. A retained naive
encoder remap adds16MiB/core layer, or768MiB/rank over48 layers. Compact table
size alone is not complete model resident memory.

Uniform-pitch and variable-offset layouts should be selected from actual
per-group maxima and exact byte counts. A correct, faster C09 could become
the preferred implementation of the C06 A-only codec. A slower C09 or one
whose larger payload outweighs the smaller table should be rejected. Neither
outcome establishes current-INT4 quality preservation or full-model accuracy.

## 6. Report integration checks and safe final wording

The local shared report's fixed-format F15 service status is now stale:
BUS2/GPU6,7 files both record passing runs, with median371.966tokens/s for
current and400.607tokens/s for F15, a7.70% relative throughput increase.
However these two files contain only VQ+ arms. Until a matching BUS2 original-
VQ arm is available, do not divide by an A10 original-VQ result to infer the
3% deficit. This observation does not alter any codesign quality conclusion.
Sources: [BUS2 current](../evidence/service-current-bus2-g67-2k.json),
[BUS2 F15](../evidence/service-f15-bus2-g67-2k.json).

Also avoid the blanket statement that all new codecs failed B: C03 V-only
passes the defined four-loop local proxy. The defensible broader conclusion
is that **C08 provides a monitored A-only operator precision/speed point,
while no new codec has established production service speed and full-model
accuracy**. C03 V-only has local B evidence but no matching reader timing.

Suggested concise user-facing conclusion at this evidence stage:

> 当前服务建议保留 INT4/group32 FP16-scale。联合设计已有一个可复测的候选：
> 预合成条件子码本的 consume256 算子监控复测只比原 VQ 慢0.12–0.48%，四个 loop
> 轮转快约0.30%；在已测查询上，它相对 BF16 的输出误差为原 VQ 的9.88–24.64%。
> 代价是误差仍为当前 INT4 的11.19–14.38倍，且需要额外表和编码工作。
> 这只是单层固定查询和算子结果，跨层表缓存压力、完整任务准确率与服务速度尚待验证。

Pending work, expected instruction savings and paper results are not measured
task results. C09's exact remap can preserve C08 quality but cannot repair its
failed current-INT4 fidelity criterion.
