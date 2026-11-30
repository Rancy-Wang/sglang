# F17/20: two device-gated stage1 kernels, one existing merge

1. **Purpose.** Test whether runtime device-length dispatch retains F12 PV's
   long-context benefit while avoiding its measured short-context regression,
   without GPU-to-CPU synchronization or a new CUDA Graph key.
2. **Steps.** Add task-local `gated_source.py`. Build original512 or F02
   consume512 as the baseline and F12 combined PV as the fast branch. Insert
   complementary CTA-uniform early returns after existing length/dummy
   normalization: fast for B16/N>=2048 or B8/N>=8192. Both branches retain
   all 32 original partial slots and policy capacity 324. A single exported
   CUDA launcher calls baseline then fast on the current stream; other
   batches launch baseline alone. The existing caller performs one merge.
3. **Scope.** Only the new source module and this plan; the preceding
   `docs/F17-dispatch-audit.md` contains read-only evidence and alternatives.
   Root owns hook/harness integration and commits. Use distinct C++
   namespaces, literal branch thread counts, global includes, distinct CUDA
   kernel names and separate occupancy queries to prevent macro/ABI clashes.
4. **Success.** Bitwise equality of output/partial/LSE to frozen residual
   control, independent oracle/LSE tolerances unchanged, every logical slot
   written by exactly one branch, and an improvement in complete paired
   attention timing including both launches and the single merge. Short,
   mixed and padded regressions reject broad promotion. Original-VQ 3% and
   full-service gates remain separate and unchanged.
5. **Risks.** Both grids still schedule inactive CTAs; extra launch and
   predicate cost can erase the ~13 us B16/N2K saving. Mixed-length batches
   can underfill either kernel. Thresholds are unverified between sampled
   lengths and beyond8K. Compiler resource changes from the gate or combined
   translation unit require actual GPU compilation/occupancy validation.
6. **Validation.** Locally check generated-source inverse transformations,
   namespace/include/macro structure, the complete16-tensor ABI, 32K/40K
   capacity transforms, and exhaustive length/padding branch ownership.
   Reuse the F09 exhaustive packed-BF16 checker on the compiled fast branch
   during prepare. Root runs paired F14 shapes, threshold neighbors,
   mixed/empty/padded dynamic Graph replay, INT32/INT64 and32K/40K checks,
   current-tool memcheck and full-model correctness before performance
   acceptance. No GPU result is claimed by local source checks.

API: `source_for(baseline="consume512", max_context_len=32768)` and
`prepare(device, baseline="consume512", max_context_len=32768)`.
Allowed baselines: `consume512`, `original512`. Prepare returns the extension
and fast-branch resident capacity for compatibility with fixed_probe's
diagnostic tuple. The extension additionally exports `baseline_capacity()`;
neither number changes the caller's fixed policy capacity324 or represents
a combined-kernel occupancy.

Local implementation validation passed: 8 combinations of baseline, branch
and context length reverse exactly to their parent source after removing only
the gate, literal thread count and kernel rename. The16-tensor/3-scalar ABI,
argument order, barriers, CAP transforms and32-slot declarations were checked.
Clang's preprocessor, using empty header stubs rather than CUDA libraries,
verified all4 combined translation-unit variants retain distinct512/256
thread constants and correctly expanded INT32/INT64 launch macros. This is
not CUDA compilation. Exhaustive ownership checks covered819,220 combinations
of B1/2/3/4/8/15/16/17/32/64, N0..40960 and dummy/non-dummy state; exactly one
branch owns each request, with empty/dummy requests always owned by baseline.
`git diff --check` passed. No GPU compile, occupancy, bitwise execution,
sanitizer or performance result is claimed here.
