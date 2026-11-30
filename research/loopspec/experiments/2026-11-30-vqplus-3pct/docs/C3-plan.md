# C03: one shared FP16 residual-refinement LUT

Status: authorized offline screening round; implementation follows this plan.
No production reader/cache format is changed by this round.

1. **Purpose.** Preserve current INT4's adaptive group32 FP16 scale and exact
   fallback while spending its31 unused packed-byte patterns on refinement.
   C01/C02 scale-free residual dictionaries failed to retain INT4 attention
   fidelity; this tests a different codec family at the same payload rate.
2. **Steps.** Use the same manifest-matching residual-ft book and production
   shared-index/INT4 encoders. Keep requests0–7 for training and8–15 for
   evaluation. Fit one shared256×2 FP16 LUT across K/V, loops, heads and groups:
   keep225 valid signed-INT4 pair entries immutable and fit only31 entries
   containing nibble0x8. Sample at most65536 normalized residual pairs,
   stratified equally over kind/loop and only coded training positions. Use
   scale-squared weights, seeded initialization and32 Lloyd iterations over
   the full fixed+learned union. For held-out V choose original+31 entries
   under actual BF16 reconstruction loss. For held-out K use the two-step
   low/high RoPE-pair coordinate choice under actual FP32/RoPE/BF16 loss.
   Keep the original byte on ties and all old scales/page-adjacent layout.
3. **Scope.** Add `offline_lut_screen.py`; import shared read-only helpers from
   `offline_rvq_screen.py` without editing that file. Add only this plan and
   task-local artifacts. Root owns source review, commit/sync and remote GPU
   execution. The new codec artifact declares an explicit version because old
   readers would interpret refinement nibble0x8 as−8.
4. **Success/decision.** All source/data hashes and train/eval split checks must
   pass. Production INT4 bytes/scales must exactly match the independent
   reference. Verify all225 old entries and actual fallback reconstruction
   bit-exact. Assert each held-out served-V pair and served-K four-coordinate
   RoPE pair has squared error no larger than INT4. Report extra-entry hit rate,
   error gains, QK/softmax KL/attention output metrics and K-only/V-only/full
   ablations. Passing local MSE guarantees does not guarantee attention output;
   require no worsening of each tested loop's KL/output error to advance under
   the strict quality goal. Do not report model accuracy or kernel speed.
5. **Risks.** Only31 extra points may offer a small gain, one global LUT may
   miss group-specific structure, and heavier encoding may hurt service time.
   A LUT gather may be slower than nibble unpacking. Shared training can shift
   weight toward large-scale groups. The held-out set contains related prompt
   templates and only final-token queries. Preserve these limitations. FP16
   LUT entries allow exact finite FP16×FP16 products in FP32, but RoPE and
   reduction order must remain explicit and unchanged.
6. **Validation/resources.** Local `py_compile`, source diff review and an
   independent review by `codesign_kernel`; then root launches one free A100
   using the C01 environment and exact verified snapshot/book paths. The new
   CLI accepts `--snapshot`, `--book`, `--output`, `--layer`, train/eval request
   lists, `--max-train-pairs 65536`, `--lloyd-iters 32`, `--seed 20261130`, and
   `--wall-seconds 1800`. Candidate evaluation is chunked. Budget less than
   8GiB allocated GPU memory and30minutes; preserve partial JSON and the LUT
   on failure. Report actual peak memory/runtime and each assertion outcome.

The format specification and proof details remain in
`C3-grid-refinement-proposal.md`; this execution plan overrides that proposal's
two-LUT initial suggestion with the authorized **one shared1KiB LUT**.
