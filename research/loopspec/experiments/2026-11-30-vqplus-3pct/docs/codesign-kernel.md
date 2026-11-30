# Residual / attention codesign: kernel-side review

2026-11-30. Analyst: `codesign_kernel`; source inspected at `e53118d1c5bbce57f1f1c3c3a8a74641c1df0774`, branch `loopspec-test`. This is source analysis and a proposed experiment, not a measured speedup or a completed replacement. No production file, trained bundle, benchmark, or acceptance threshold was changed. Cross-review partner: `codesign_accuracy`.

## Decision

There is no evidence that any new residual representation currently meets both the accuracy and ≤3% performance requirement. Two different accuracy requirements imply different first experiments:

1. **Preserve or improve current INT4 residual fidelity:** test a scale-free learned residual vector codebook with an 8-bit index per two channels (`RVQ8/G2`, 4 residual bits/element). It preserves the existing representation's rate approximately, removes runtime scale loads and integer-to-float reconstruction, and avoids an enormous combined table. Accuracy and latency are hypotheses.
2. **Improve upon original VQ, with speed as the main objective:** test a 4-bit refinement index per four channels (`child4/G4`, 1 residual bit/element), keeping the parent index shared across four loop steps. A zero correction gives an input-reconstruction fallback. This is not evidence of matching the current INT4 codec's quality. Factorized and precomposed table readers must be measured separately.

If only one experiment can run before deciding whether to invest in training, choose **RVQ8/G2 on held-out reconstruction data first**, because the existing INT4 accuracy is the conservative quality reference. If its accuracy fails, do not spend kernel optimization rounds on it. If it passes, run a paired kernel prototype; retaining four residual bits does not imply retaining INT4's decoding cost.

## Source evidence and arithmetic contract

- `python/sglang/kernels/ops/loopvq/residual_encode.py:20–73`: one scale per token/head/loop/group32, FP16 absmax/7 with a finite floor; signed codes −7…7; pre-RoPE key residuals. The child code is presently independent across loops, whereas the parent byte is shared across four loops.
- `python/sglang/kernels/ops/loopvq/residual_attention_payload_cuda.py:14–68`: `pair8` gathers parent, packed residual, FP16 scale and two BF16 center vectors; `pv16` groups the payload load, then reconstructs each element. Production source replaces only the reconstruction multiply-add with the proven exact FP32 FMA at lines 104–110.
- `python/sglang/kernels/ops/loopvq/residual_attention.py`: key reconstruction and RoPE precede the BF16 rounding point; values round to BF16 before FP32 PV accumulation. Split/LSE and graph-padding semantics also belong to the contract.
- `python/sglang/kernels/ops/loopvq/official_quant_cuda.py::vqg_stage1`: original VQ uses query-side RoPE algebra. Reusing that rearrangement for current VQ+ changes the location of rounding and is not a bit-preserving optimization.
- `python/sglang/srt/mem_cache/loopvq_pool.py:79–105`: BF16 decode tables; parent arrays indexed by 48 base layers; residual arrays indexed by 192 loop/layer slots.
- `../LoopVQ/calibration/finetune_codebook.py:232–276`: encoder, reconstruction, RoPE and BF16 serving cache are represented in training. Changing the residual format requires updating this reference and exporting a new versioned bundle; changing only the serving reader is insufficient.

Historical measurements in `../../2026-11-27-residualquant-profile/docs/continuation-review.md` show why instruction counting is not a substitute for timing. Exact INT4 bit construction reduced static I2F instructions but slowed the R19 reader by about 4.6–4.8%. Moving tables to shared memory and reducing live accumulator count also failed in prior rounds. None of these observations measures a new format.

## Capacity, stream bytes, and table bytes are different quantities

For one K **or** V, D128, one token/head/loop; parent is 32 bytes shared by four loops. The last two columns count the reader's current-loop stream and the BF16 decode tables, excluding HP pages, page pointers, cache sectors, padding and repeated loads.

| Representation | Amortized cache bytes | Bits/element | Current-loop stream bytes | Table bytes/head/slot |
|---|---:|---:|---:|---:|
| Original VQ | 8 | 0.5 | 32 | 64 KiB |
| Current INT4/group32 + FP16 scales | 8+64+8=80 | 5.0 | 32+64+8=104 | 64 KiB |
| RVQ8/G2, factorized | 8+64=72 | 4.5 | 32+64=96 | 64+64=128 KiB |
| RVQ8/G4, factorized | 8+32=40 | 2.5 | 32+32=64 | 64+64=128 KiB |
| child4/G4, factorized | 8+16=24 | 1.5 | 32+16=48 | 64+4=68 KiB |
| child4/G4, fully precomposed | 24 | 1.5 | 48 | 1 MiB |

Multiply stream bytes by two for K+V. Current VQ+ is **10× original VQ in amortized index/residual capacity**, but **3.25× in the single-loop K/V stream**. RVQ8/G2 only removes 7.69% of the current stream bytes; its main hoped-for benefit is instruction/dependency reduction, not a claimed bandwidth gain.

The precomposed child4 table is 16× the base table: 32 groups ×256 parents ×16 children ×4 channels ×2 bytes. For H8, K+V, one active slot it is 16 MiB; across 192 slots it is 3 GiB per TP rank. Even if one active slot fits nominal L2 capacity, this does not guarantee useful cache residency while layers, heads, requests and splits run. The final serving memory accounting must include this table, encoder tables and HP memory. Do not silently allocate it outside the memory budget.

The 16× table costs an additional 2.8125 GiB/rank relative to the 192 MiB base table. The child payload saves 56 bytes per 128-element K/V vector, or 172,032 bytes per logical coded token across all 192 slots, eight local heads and both K/V. Ignoring padding, HP and encoder tables, it needs about **17,554 total coded tokens across the batch** to amortize the table expansion versus current INT4. B16/N2K can clear that threshold; B1/N2K does not. This is a capacity calculation, not measured latency.

## Concrete first candidate: RVQ8/G2

### Layout

Retain base index and page8/head mapping. Replace the two arrays `RES[...,64]` and `SCALE[...,4]` with one `RID[slot,page,head,token_in_page,64]` uint8 array, aligned to 16 bytes. Thus each page/head/slot has 512 residual-index bytes. Two adjacent channels form one residual vector; for K an additional **RoPE-pair** grouping `(d,d+64)` is an explicitly separate ablation rather than an unrecorded change.

Residual tables are `R[kind,slot,head,pair,code,2]` BF16, with 256 entries per pair. `R[...,0,:]` is exactly zero. Tables have no token-local scale or norm. For adjacent-channel pairs, each 4-channel parent gather consumes two residual indices and two aligned 32-bit residual-table gathers. The full parent/refinement cross-product must not be materialized: 256×256 combinations would multiply table capacity by 256.

### Encoding and training

First freeze the existing parent tables and parent assignments. Fit residual entries against captured `x - BF16(parent)` with independent calibration and held-out prompts. Assignment minimizes the error of the **deployed reconstruction**, including addition/RoPE/BF16 rounding, rather than the unrounded residual alone. Start with Euclidean distortion, report query-weighted K error and PV/output error separately, then consider attention-aware fine-tuning if necessary. The zero entry prevents the nearest-neighbor search space from excluding the parent-only reconstruction; it does not guarantee a model-level quality improvement.

The initial model has no extra per-token scale. This can underfit amplitude variation or outliers; the benefit of current per-token FP16 scales is real. If held-out quality fails, reject or explicitly add a bounded separate mode. Do not introduce an unlimited BF16 escape path and still call the result a fixed-rate, constant-cost codec.

The zero-entry statement is only relative to the **same BF16-parent reconstruction** and the explicitly minimized distortion. The original official VQ reader uses FP16 centers, while enabling residuals converts decode centers to BF16 in `loopvq_pool.py`. It therefore does not prove noninferiority to the original official kernel's output, current INT4, post-RoPE rounded errors, or model accuracy.

### Reader order

1. Read parent byte and two residual bytes together with the page address.
2. Issue parent and residual gathers independently; neither address depends on the other result.
3. Convert BF16 entries to FP32 and add componentwise.
4. Keep existing K RoPE and BF16 rounding; keep existing V BF16 rounding.
5. Run the same QK, softmax, PV and merge logic initially. Preserve split topology for attribution.

This removes signed-nibble extraction, residual I2F conversion, token-scale load/conversion and per-component multiply. It adds residual table gathers, BF16 conversions and table capacity. It still has a decode dependency and is not original VQ's cost. No tensor-core speedup is presumed: this model uses single-token MHA (H8 locally, D128), so a matrix instruction with many query rows can waste work unless there is an independently verified reuse opportunity.

### Files to modify after the experiment is authorized by the root plan

Use new opt-in task-local codec/oracle first; do not overwrite the accepted INT4 artifacts. Production integration, if both gates pass, touches `residual_encode.py`, `residual_attention_payload_cuda.py` (or a separate reader), `loopvq_pool.py`, `loopvq_codebook.py`, and the training `calibration/residual_codec.py` / `finetune_codebook.py` plus bundle metadata. Existing INT4 dispatch and checkpoints remain valid fallbacks.

## Speed-focused candidate: child4/G4

Represent each four-channel residual with one of 16 learned vectors, independently for each loop/slot. Store two group indices per byte in `CHILD[slot,page,head,token_in_page,16]`. With `R[slot,head,group,16,4]` BF16 and zero child, training has few parameters and shares the residual dictionary across parents. This is preferable initially to fitting 4096 unconstrained centroids per group: the historical small calibration set would leave very few samples per parent/child cell.

Two readers are distinct candidates:

- **Factorized:** independently gather `C[parent]` and `R[child]`, add FP32, then preserve the current rounding locations. It adds one gather and an add compared with VQ; the residual table is only 4 KiB/head/slot.
- **Precomposed:** export `T[parent,child] = BF16(C[parent]+R[child])`, then one aligned four-value gather per group using `(parent<<4)|child`. It removes runtime addition but introduces BF16 rounding **before** RoPE. Training must simulate that new contract, and the kernel must not claim R13 equivalence. A FP32 combined table could preserve the pre-RoPE sum for BF16 additive components but doubles the 1 MiB table and the gather bytes; this is an additional tradeoff, not a free fix.

The precomposed route is the most structurally similar to original VQ decoding. It is also exactly where a tempting speed claim becomes unsafe: the table is 16× larger and the stream is still 1.5× original VQ. Test child2/G4 (4-entry correction, 4× expanded table) as a rate-distortion alternative only after recording it as a separate candidate. Never describe child4/group4 as “INT4 residual” without the group dimension: it is **one residual bit per scalar**, not four.

## Alternatives considered and rejected as first action

| Alternative | Reason not first |
|---|---|
| INT2/group32 alone | Saves stream bytes, retains nibble extraction, conversion, scales, reconstruction, RoPE and rounding; less representational capacity. |
| Hardware FP4 on A800 | The [Ampere tuning guide's tensor-core format table](https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html#improved-tensor-core-operations) lists INT4, BF16/FP16, TF32 and FP64, not FP4. Native FP4 support on other GPUs cannot be transferred to SM80. |
| Scalar nonuniform LUT plus per-token scales | LUT replaces one conversion but keeps scale dependency and adds a gather. |
| Larger residual tables precombined with parent | Cross-product capacity grows multiplicatively; RVQ8/G2 combined tables are unacceptable as a default. |
| BF16 decompressed historical cache | Can reuse dense attention but spends full history memory/bandwidth and changes the compression objective. Tile-local decode is possible, but is a kernel experiment, not a storage guarantee. |
| Sparse outlier exceptions | Quality may improve, but random reads, mode divergence, variable capacity and worst-case latency need an explicit budget. |
| Cross-layer predictors | More residual correlation may reduce bits; dependent historical reads/predictor compute conflict with the immediate latency objective. |
| Move current RoPE to q | Changes the current rounding contract. Direction 2 could retrain for that change, but it must be recorded and revalidated. |

The official [CommVQ paper, §4.2](https://arxiv.org/html/2506.18879v1#S4.SS2) supports a more ambitious direction: constrained additive codebooks commute with RoPE, permitting precomputation outside the token loop. Its efficiency comparison is against its own naive decoder; it does not establish a ≤3% result against this LoopVQ kernel. Its representations and numerical contract differ, so it is a longer-term redesign, not a drop-in residual format.

The [KIVI paper](https://arxiv.org/abs/2402.02750) motivates measuring K and V separately because their quantization sensitivity can differ. Its raw-K/V conclusions do not establish the distribution of residuals after this loop-coupled codebook. [Residual VQ for KV caches](https://proceedings.mlr.press/v262/kumar24a.html) supports studying learned residual codebooks, but supplies no performance result for this deployed implementation.

## Exact falsification sequence and acceptance

1. **Data gate, before training/kernel changes.** Use existing captures referenced by `integration_probe.py` and verify manifest/model/book hashes. Confirm independent prompts exist for calibration and held-out evaluation; repeated requests are not new quality samples. Capture all 48 base layers ×4 loops for K/V before making a model-wide quality claim.
2. **Rate-distortion screen.** New task-local prototype must report current INT4, parent-only VQ, RVQ8/G2, and child4/G4 from the same raw inputs. Report pre-RoPE K MSE, post-RoPE/BF16 K MSE, query-logit error, V MSE, attention-output error, and error tails per layer/loop/head. The conservative RVQ8/G2 gate is no worse than INT4 on the declared aggregate **and** tail/sensitive-layer gates; fitting the calibration set is not acceptance.
3. **Kernel gate.** New independent oracle decodes the new bundle, including the chosen rounding. Adapt the existing kernel case matrix, short/tail/uneven/empty/HP/page8/32-bit and 64-bit LOC/graph-padding cases. Preserve current tolerances against the new oracle; memcheck must pass. Changing the codec naturally changes model outputs, so matching R13 greedy output is not a valid quality oracle for direction 2; instead compare native and fused implementations of the *same new codec*.
4. **Performance gate.** Pair original VQ, accepted INT4 and candidate on the same GPU, software, prompts, graph regime, split policy and live batch. Warm up/JIT separately; alternate order, collect at least three independent runs, and record raw samples. For kernel latency require `T_candidate/T_original_VQ - 1 <= 0.03` over the agreed workload aggregation, plus the separately declared per-shape gate. For service throughput require `1 - throughput_candidate/throughput_original_VQ <= 0.03`. These are not algebraically identical conditions. Include encode/flush costs and table memory in the serving report.
5. **Model quality gate.** Freeze calibration and evaluation sets; compare BF16, original VQ, current INT4, and the new codec on the existing long-context/accuracy suite with the same prompt IDs and output budgets. Nearer BF16 cache MSE does not prove nearer task accuracy. Any quality noninferiority margin must be declared before looking at results, not chosen after a candidate loses.
6. **Stop/reject.** Reject on correctness failure, inadequate quality, excessive table memory, or failure of paired timing. Record a failed attempt honestly; do not label a low-bit candidate faster without timing. Stop after the root's bounded design budget; there is no obligation to consume all 20 analytical iterations.

Existing verified harness interfaces are `integration_probe.py --snapshot ... --book ... --output ... --batches ... --loops ...`, and `wide_greedy.py --url ... --model ... --out ... --reference ...` in the 2026-11-27 experiment. They currently implement the INT4 contract; a new-codec runner is **proposed, not implemented**, so invoking them unchanged cannot validate RVQ8/G2. Remote paths, data availability, compiler/resources and the three-way VQ baseline must be rechecked by the root before execution.

## Review outcome

Cross-review corrected the initial temptation to recommend low-bit child codes solely from table lookup simplicity: their bits/element are far below current INT4, while a fully precomposed table expands 16×. We also separated shared storage savings from per-loop read traffic, and required a different model-quality gate for direction 2. The actionable result is an explicit two-gate RVQ8/G2 experiment, with child4/G4 as the speed-first alternative. Neither has measured evidence yet.
