# C03 proposal: preserve adaptive INT4 range and refine its unused byte codes

Status: design proposal only; no implementation or GPU launch. Reviewed jointly
by `codesign_accuracy` and `codesign_kernel`. C02 remains the preceding fitting
control. This proposal does not claim kernel speed or full-model accuracy.

## Format and guarantees

The current encoder emits two signed INT4 values in each byte, with both values
in[-7,7]. Thus225 of256 byte patterns are used. The31 patterns containing nibble
`0x8` are available for new refinement entries. Retain the current group32 FP16
scale, parent indices and adjacent-channel packing. A new256×2 lookup table
maps every old valid byte to exactly its two integer values and the31 unused
bytes to learned, normalized residual pairs. This needs an explicit format
version: an old reader interprets a refinement nibble as−8 and is incompatible.

Prefer **FP16×2 table entries**, not BF16×2. Both occupy1KiB per table, but FP16
provides greater precision around the bounded normalized residual range and
an especially simple reconstruction proof: the product of two finite FP16
numbers has at most22 significant bits and a nonzero magnitude range that fits
normally in FP32. Consequently FP16-scale × FP16-LUT-entry is exactly
representable in FP32. Explicit reconstruction FMA therefore has the same
finite result as the separate FP32 product and addition. A BF16 table has
enough significand precision for the product too, but its much wider exponent
range needs extra restrictions to exclude FP32 underflow. Neither choice
permits changing the existing RoPE/rounding operations.

This preserves the current4 residual bits/value plus0.5 scale bits/value. The
old byte is always an exact candidate, so no outlier range protection is lost.
Only31 refinement points supplement225 fixed grid points; improvement is
limited to inputs for which those points beat the original code. A global LUT
cannot be assumed to provide the improvements of a much larger per-head/group
learned dictionary.

For V, compare the original byte and31 extra entries using the actual
`BF16(FP32(parent + scale * LUT))` reconstruction error against captured BF16 V.
Choose the original byte on exact ties. This guarantees that each reconstructed
two-channel V error is no greater than the old INT4 error under that loss.

For K, preserve adjacent byte storage but coordinate two bytes paired by RoPE:
channels`(d,d+1)` and`(d+64,d+65)`, for even`d<64`. First vary the low-half byte
over its original byte plus31 refinement entries while keeping the high-half
byte original. Evaluate actual FP32 composition, FP32 RoPE and BF16 rounding
for all four served-K components; select the lowest squared error, original on
ties. Then vary the high-half byte while holding the selected low byte fixed.
The current state is available at both steps, so the actual served-K four-value
loss cannot increase. This is64 candidate evaluations rather than1024 joint
combinations. All groups are disjoint, so the guarantee also holds when summed
over the K vector. Encoding costs rise; decoding layout is unchanged.

These are guarantees about reconstruction error relative to current INT4,
not about QK, softmax, attention output, final logits, or benchmark accuracy.
Lower K/V MSE can still increase model error, as C01 demonstrated.

## Six-part experimental plan

1. **Purpose.** Determine whether retaining INT4's per-token adaptive range
   removes C01's tail problem while adding useful nonuniform refinement at
   exactly the same index/scale rate. Inspect attention consequences before
   implementing a production decoder.
2. **Steps.** Freeze the C01/C02 snapshot, manifest-matching book, train/eval
   requests, layer23 and four loops. Train one shared normalized residual LUT
   for K and one for V initially; pool only training requests and coded tokens.
   Keep225 integer grid entries immutable. Fit only31 extra FP16 points with
   assignments to the full union of grid and refinement points. Weight the
   centroid update by the existing FP16 scale squared to optimize unnormalized
   reconstruction error. Use seeded initialization, finite bounded points,
   at most65536 training pairs/kind and32 iterations; final encoding uses the
   actual deployed-loss selection described above. No held-out query or token
   enters fitting. Compare old INT4, new K-only, new V-only, and both new against
   BF16 using held-out final-token queries.
3. **Scope.** A new task-local offline screen or an explicit new mode of the
   C01 harness, plus this experiment record. Production encoders, cache format,
   default dispatch and readers remain unchanged during the screen. Persist
   two LUTs, split/data/source hashes, selected-byte distribution and output
   metrics. A production decoder is a separate candidate after this decision.
4. **Success/decision.** Assert that all225 legacy byte patterns decode to
   their exact integer pairs and unchanged INT4 bytes reproduce old values
   bit-for-bit. Assert finite scales/refinements and, on every held-out
   token/head/RoPE-pair, deployed K/V reconstruction squared error no larger
   than INT4. Report refinement selection frequency and the size/distribution
   of the gain. Require no degradation of each loop's softmax KL and attention
   output error to advance under the strict quality goal; reconstruction
   guarantees alone do not pass. A failure is evidence for changing the
   objective or rejecting the format, not permission to weaken the test.
5. **Risks.** Extra31 points may provide only small benefit; an extra decoder
   lookup may cost more than nibble extraction and integer conversion. Shared
   tables can miss group-specific distributions. More expensive encoding can
   erase decode savings in service. FP16 table training must use the exported
   values, preserve original scale computation and reject nonfinite points.
   Keeping an old byte does not make a new-format page readable by old code.
   Single-query teacher-history evidence is insufficient for full-model
   quality or independent-domain generalization.
6. **Validation/resources.** Parent reviews the new code and records the C03
   commit before launching a single free A100. Use the same strict source/data
   identity and production INT4 assertions as C01. Chunk candidate evaluation
   so token×head×pair×candidate×coordinate arrays stay bounded. Budget less
   than8GiB allocated memory and30minutes, preserving partial results; runtime
   is unmeasured. Output fixed-query QK, softmax KL and BF16/FP32 output error,
   maximum/tail reconstruction errors, probability-weighted centered QK error,
   K-only/V-only/full ablations, and chosen refinement rates. No test command
   is presented as existing until the new harness is implemented.

## Kernel decision that follows, if justified

The reader would load one byte and its unchanged scale, fetch a packed FP16×2
entry, convert to FP32 and perform the same reconstruction FMA. It replaces two
nibble sign extractions/integer conversions with a table lookup/conversion; it
does not remove scale traffic or reconstruction arithmetic. Whether that is
faster is unknown. First measure a225-grid-only lookup decoder under the old
contract: it can isolate lookup cost from any numerical or training change.
If that loses, the refined format needs a different decode strategy before any
claim of approaching the original VQ speed is credible. The actual acceptance
denominator remains original VQ without residuals, not current VQ+ or BF16.
