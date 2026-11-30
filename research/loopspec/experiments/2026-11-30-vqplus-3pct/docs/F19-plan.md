# F19: exact merge port followed by a bounded last-CTA prototype

Root authorized implementation after this six-part plan. This is one fixed-
format experiment with two sequential correctness gates, not a production
promotion. F20 remains available for validation/integration or rejection.

1. **Purpose.** Test whether retaining F18 vector-scale stage1 and folding the
   existing32-slot merge into its last contributing CTA saves useful replay
   time. F18 currently measures112.21–112.28us versus F12PV114.73–114.82us;
   this does not establish that eliminating a merge launch closes the gap to
   original VQ. Measure the merge alone first; reject a nonexact port before
   running the fused stage1.
2. **Steps.** Port the actual SM80/Triton3.8 32-slot reducer arithmetic into
   task-local CUDA, expose an independent merge entry, and compare both BF16
   output and an FP32-output diagnostic invocation of the unchanged Triton
   source. The observed PTX uses xor16/8/4/2/1 for LSE max/sum, multiplication
   by FP32 bits0x3fb8aa3b followed by `ex2.approx.f32`, paired FMA within each
   split-mod4 subgroup, subgroup tree `(p0+p2)+(p1+p3)`, and `div.full.f32`.
   Do not substitute `__expf`, sequential sums, or IEEE division. Only after
   this gate, test last-CTA publication with unchanged stage1 expressions,
   logical partitions,32-slot scratch and256 physical threads. Both F18vector
   and F12PV parents are selectable; F18vector is the default.
3. **Scope.** New `merge_source.py`, `merge_kernel_probe.py`, and this plan;
   no edits to production, fixed_probe, hooks, codec, or evaluators. First
   integration is B16/H8/D128/page2 with the actual N2048/four-loop fixture.
   Direct calls own separate partial/LSE/output/counter allocations. The
   final output is contiguous BF16. The standalone merge has fixed32 slots.
   Broader service dispatch and fallback are explicitly unimplemented.
4. **Success/stop rules.** Require exact standalone BF16 and FP32 outputs,
   exact stage1 partial/LSE and final BF16 versus current/F12/F18, independent
   materialized attention checks, repeated Graph replay with zero counters
   after every completed invocation, and two concurrent streams with distinct
   workspaces. Any mismatch stops before timing/promotion. Pair current,
   F12PV,F18vector,new fused and actual original VQ; include original books
   and retained metadata convention. A speed result requires no counter-reset
   launch hidden outside the timer. Report all raw samples and residual gap.
5. **Risks and protocol.** A device fence from thread0 alone does not publish
   other threads' stores. Every partial-output writer fences, then all threads
   synchronize before the leader increments the per-(batch,head) counter.
   Volatile partial/LSE publication and reads avoid stale read-only caching.
   Only nonempty logical partitions participate; the merge substitutes
   -inf/zero for the remaining logical slots without changing the32-item
   arithmetic tree. Empty requests use split0 as a single publisher. Empty
   CTAs still write the original zero/-inf scratch, so final scratch remains
   exact after kernel completion. The last CTA completes output writes,
   fences/barriers, then resets its counter. Initial counters are zeroed once
   before capture, with no reset kernel per replay. Sharing the same workspace
   across concurrent invocations is unsupported, just as sharing the existing
   partial scratch is unsafe; concurrent streams receive distinct workspaces.
   Aborted kernels may poison counters and require destroying that workspace.
   No spinning, grid-wide barrier, cooperative launch or scheduling-order
   assumption is used. Extra fences/atomics/registers may exceed launch savings.
6. **Validation.** CPU syntax, source inverse audit and symbolic32-split tree
   coverage precede root-owned GPU execution. A single CLI runs synthetic
   standalone merge cases (all-invalid, one/five/all32 valid, noncontiguous
   invalid positions, signed zeros, extreme finite scales and invalid-slot
   NaN poison), then real four-loop oracle/exact checks, Graph repetition and
   independent-stream stress, then30 paired32-launch graph samples. Archive
   generated-source hashes, parent/counter/partition details, actual resident
   capacity and the reference reducer's compiled PTX fingerprint. Memory and
   synchronization sanitizer plus full lifecycle/wide-greedy and same-card
   service remain mandatory before any production proposal; they are not
   inferred from this prototype.

The inspected32-slot PTX is from the current BUS2 service cache, read without
launching GPU work:
`$RUN/triton/FQNYEH5F2NBA6BA42ZDXBU363HWLZ34EQL33CHFASFIBB3FNZP2A/_official_reduce_kernel.ptx`,
SHA256 `16f676bcddd81539f986ac7ceef8a4e36a76b08a3a2f2f8a83a0c5887470fdb2`.
The live compiled arithmetic is revalidated by the standalone gate; this
fingerprint alone is not an executable proof on another toolchain.

NVIDIA documents last-block publication using a fence plus memory visibility,
not a fence alone: [CUDA memory fence example](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html).
The PTX definition distinguishes full-range approximate division from IEEE
division: [PTX floating-point divide](https://docs.nvidia.com/cuda/parallel-thread-execution/#floating-point-instructions-div).
