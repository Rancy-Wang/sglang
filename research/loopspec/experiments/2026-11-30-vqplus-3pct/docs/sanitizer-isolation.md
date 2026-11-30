# Sanitizer API-handle isolation

**Current status:** after correcting the task-private CUDA linker path and
rebuilding in a fresh cache, the isolated checker and the full F18 40K
context test both pass **unfiltered default memcheck with zero errors and
exit zero**. The owner confirmed completion before final evidence review.
Strict `all` has not been rerun in the corrected environment. Earlier F15
handle failures and the older strict initialization reports remain below as
historical evidence; they are not overwritten or reclassified as passes.

## Final corrected-environment validation

Completed evidence was collected under `evidence/sanitizer-linked13/`.
The paired wrapper finished at approximately 2026-11-30 04:49:52 UTC.
`completed-bundle.json` preserves remote SHA256 values, encoded originals,
ownership receipt provenance and ELF dependencies; the decoded original
files are also saved alongside it. No new GPU run was started by the
reviewer.

| Completed run | Tool result | Process exit | Application result |
| --- | --- | --- | --- |
| Corrected `pair-default` | `ERROR SUMMARY: 0 errors` | 0 | Both 13-element calls passed |
| F18 `scale_vector_b16`, full 40K context | `ERROR SUMMARY: 0 errors` | 0 | 60 cases passed; graph boundary/padding passed |

The saved wrapper command confirms no `--kernel-name` filter and no
`--report-api-errors` override. These are default `extended` results, not
strict `all` results. The context uses the pre-existing
`f02-context40k-reference.pt` oracle cache. It covers batches
1, 2, 3, 4, 8, 16 and lengths 0, 79, 1024, 2080, 8192, 32768, 32769,
32775, 36864, 40960; maximum recorded oracle absolute error is
0.0009765625. All 36 cases within the old 32K range have the retained-reader
bit-exact comparison. The other 24 cases encode
`old_range_bit_exact=false` because `check_context.py` sets that field from
`n <= 32768`, not because an equality assertion failed. Both exhaustive
917,504-input BF16 preparation checks report zero mismatches and pass their
odd-tail tests. Policy capacity remains 324.

The 32K and 40K hook receipts identify the F18 vector extensions and original
512-thread fallback, with nine source hashes each. All nine hashes in both
receipts match the reviewed local source. This is validation of the
task-local guarded F18 candidate; it does not promote it to a general
short-context default or change earlier performance qualification.

Ownership receipt `ownership.json` comes from remote
`f20-linked13-memcheck-ownership.json`: GPU 2, exact matching
`CUDA_VISIBLE_DEVICES=2`, child PID 3945423, child exit 0,
`completed=true`, `contaminated=false`, `identity_unknown=false`, no errors
or signals. Its 257 probes span 513.94 seconds, with no foreign or unknown
GPU PID. The observed GPU PIDs 3945605 (pair) and 3947712 (context) are
owned descendants; preflight and final compute-app lists are empty. This
means no contamination was observed by sampling, not an exclusive GPU
reservation.

The corrected pair JSON records the shadow CUDA_HOME and fresh extension
cache. Its extension has `NEEDED: libcudart.so.13`, and every recorded
runtime-map phase contains at most Torch's
`nvidia/cu13/lib/libcudart.so.13`; no CUDA 12 runtime appears. The post-run
ELF audit of 13 files in that fresh cache also finds `NEEDED:
libcudart.so.13` and no CUDA 12 dependency, including the F18 vector 32K/40K
and fallback modules. Other files in that cache are not thereby claimed as
covered by this context test.

**Live context maps were not captured:** the context process had already
exited when the reviewer's snapshot ran. `runtime-during-context.json`
records that missed window and the completed exit, rather than fabricating
a library map. Thus the direct mapped-library evidence belongs to the pair
process; the context library evidence is its new-cache ELF dependencies.

The chronological result is: old F15/default error 400; old isolated
default pass and strict error 201; dependency-selection cause identified;
`LIBRARY_PATH` attempt rejected; private CUDA_HOME host-link check passed;
corrected pair/default and F18 full/default both passed. F12 itself was not
rerun under the corrected cache, strict `all` was not rerun, and these runs
do not establish that every historical error has a proven single cause.

## Completed 2026.3 run

`evidence/f15-a13-memcheck-2026-tool.log` contains exactly two
`CUDA_ERROR_INVALID_HANDLE` reports from `cuKernelGetFunction` and ends
with `ERROR SUMMARY: 2 errors`. The saved exit status is **99**. The host
frames identify `rounding_check(at::Tensor)` in the 32K
`vq3_f12_combined_t256_pv.so` and 40K
`vq3_f12_combined_t256_pv_ctx40k.so` extensions. The second report still
contains `libcudart.so.12` and `cudaLaunchKernel` frames. The first report's
short backtrace starts directly in `rounding_check`; missing runtime frames
there are not evidence of a different runtime.

Separately, the application JSON has `passed=true`, 60 cases and
`graph_boundary_and_padding=true`. Both preparation checkers report 917,504
inputs with zero finite-bit or NaN-class mismatches, including the odd tail.
These numerical results do not resolve the sanitizer failure. The logs
localize the errors to checker launch paths, but do not prove why a handle
is rejected or that the checker is unsafe/benign. These F15 logs do not record
the actual loaded library paths. The later isolated experiment below does
record runtime coexistence, but does not establish the cause of the F15
handle error.

The initially proposed next diagnostic was the isolated `pair` mode in new
default and strict-report processes; its completed results follow. The
execution owner identifies the F15 run as 2026.3; the sanitizer log banner
itself does not encode the version, so retain the installed executable's
version receipt alongside it.

## Completed isolated pair experiment

Evidence is under `evidence/sanitizer-isolation-pair/`; the execution owner
confirmed the transfer exited zero before review. `version.txt` records
Compute Sanitizer **2026.3.0.0, build 38855100**. Its saved help explicitly
identifies `extended` as the default API-reporting policy and `all` as also
reporting implicitly invoked CUDA APIs. Neither run used `explicit` or `no`.

| Run | Tool error summary | Exit | Application result |
| --- | --- | --- | --- |
| `pair-default` | 0 errors | 0 | Both 13-element checker calls passed |
| `pair-all` | 7 errors | 99 | Both 13-element checker calls passed |

Both runs record the same checker file hash
`2547186607315815a47dcdb16b196fcd7c63309f6f1b99e1a6ddccfc5bf3616d`
and generated source hash
`15eed043d05873981eb82b86242cf329c9b1eea19d6a0584d96f59287489c0c3`.
Both use Torch `2.14.1+cu130`, `torch.version.cuda=13.0`, and `nvcc`
`13.0.88` on A100/SM80. The default run takes about 60 seconds in
extension loading/building; the strict run reuses the same named extension
in another process. A cache rebuild difference is therefore preserved in
the phase records, rather than hidden as an identical compilation history.

### The seven strict reports occur before the checker launch

Every report is **`CUDA_ERROR_INVALID_CONTEXT` (201) from
`cuCtxGetDevice_v2`**, reached through `cudaGetDevice` in `libcudart.so.13`.
The full Python/C++ backtraces locate them as follows:

| Reports | Python operation | C++ call path | Phase interval |
| --- | --- | --- | --- |
| 1–3 | `torch.cuda.init()` at script line 133 | CUDA generator construction, `seed`, `set_current_seed` through `c10::cuda::GetDevice` | `before_cuda_init` → `before_extension_load` |
| 4 | `cpu.cuda()` at line 161 | `at::native::to` / device guard / `GetDevice` | `after_extension_load` → `before_call_0` |
| 5–6 | `cpu.cuda()` at line 161 | `empty_strided` / device guard / `ExchangeDevice` | Same interval, before the first checker call |
| 7 | `cpu.cuda()` at line 161 | CUDA caching allocator / `GetDevice` | Same interval, before the first checker call |

The tool log contains **no `cuKernelGetFunction`, no error 400, and no
`rounding_check` or kernel-launch failure report**. There is no reported
device memory-access violation. Both calls at script line 165 complete and
pass their output checks. These observations locate the strict errors in
framework/runtime initialization and first CUDA tensor allocation, without
asserting that all such reports can be ignored. The strict run remains a
nonzero diagnostic result and must be retained.

### Actual runtime and extension provenance

In both processes, `/proc/self/maps` shows this sequence:

1. Before Torch import, the CUDA compatibility driver is already mapped at
   `/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/compat/libcuda.so.580.126.20`.
2. After Torch import and before loading the checker extension, the mapped
   runtime is
   `/homes/ruoxi07/experiments/loopvq/2026-11-23-reproduction/envs/sglang-loopvq-test/lib/python3.12/site-packages/nvidia/cu13/lib/libcudart.so.13`.
   Torch's CUDA libraries and its CUDA 13 NVRTC libraries are also present.
3. Only after loading `vq3_sanitizer_pair_api2026.so`, the maps additionally
   contain `/usr/lib/x86_64-linux-gnu/libcudart.so.12.8.90`. Both runtimes stay
   mapped through the first and second checker calls.

`readelf -d` on the checker extension explicitly records
**`NEEDED: libcudart.so.12`**, alongside `libc10.so`, `libc10_cuda.so`,
`libtorch_cpu.so`, `libtorch_python.so` and the standard C/C++ runtime
libraries. Thus this experiment establishes actual CUDA 12/13 runtime
coexistence despite its CUDA 13 compiler/runtime labels. It does not reveal
which linker search path selected CUDA 12 or prove runtime incompatibility.
The first three strict errors occur before CUDA 12 appears in the maps, so
that coexistence cannot be a prerequisite for those three reports.

### Relationship to F15 and next action

**This is not a reproduction of the F15/F12 error.** F15 reported error 400
at `cuKernelGetFunction` during `rounding_check` launch, including a CUDA 12
runtime launch frame. The isolated strict reports are error 201 at
`cuCtxGetDevice_v2`, via CUDA 13, before the checker launches. The isolated
default pass does not clear the earlier F15 failure, and runtime coexistence
alone is insufficient to explain it: the isolated default run also has
both runtimes but no reported error 400.

The execution owner is already running the separate F18 full 40K,
unfiltered default memcheck on GPU 2. Do not start a duplicate run. Review
that complete result independently; it may qualify the F18 candidate but
does not retroactively change the F15 result. If the launch-handle problem
persists, the next narrow read-only evidence collection is the failing
extension's `readelf -d` plus its cached `build.ninja` linker command and
CUDA library search paths. Compare these with the isolated extension before
changing compiler/runtime selection. A matched pure-Torch strict run could
test whether the seven initialization reports recur without an extension,
but it is not a substitute for reproducing error 400. No code, environment,
reporting-policy or GPU-execution change was made in this analysis.

## Read-only A13 linker investigation

The execution owner authorized small CPU-only reads through the existing
`/tmp/vq3-20261130-a13-thin.sock` master. Its local master check reported
PID 15956; no new connection, compilation or GPU launch was used for this
investigation. Both the isolated pair extension and the existing 32K/40K
F12 extensions have the following relevant `build.ninja` structure:

```text
nvcc = <CUDA_HOME>/bin/nvcc
cxx = /usr/bin/g++-13
ldflags = -shared -L<Torch>/lib ... -L<CUDA_HOME>/lib64 -lcudart
rule link
  command = $cxx $in $ldflags -o $out
```

Here `CUDA_HOME` is
`/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/cuda13/nvidia/cu13`.
Its `lib64` is a symlink to `lib`. Both paths contain `libcudart.so.13` and
`libcudart_static.a`, but **no unversioned `libcudart.so`**. The explicitly
searched Torch library directory contains no `libcudart*`. The system linker
name is `/usr/lib/x86_64-linux-gnu/libcudart.so`, a symlink through
`libcudart.so.12` to `libcudart.so.12.8.90`; GCC's read-only
`-print-file-name=libcudart.so` query resolves to that system file.

The installed `torch/utils/cpp_extension.py` lines 1803–1811 select the
existing CUDA `lib64` directory; they do not verify that the linker name
exists there. Thus compiling with NVCC 13 does not select the final runtime:
the separate G++ `-lcudart` link falls through the explicit directories to
the system's CUDA 12 linker name. `readelf -d` confirms `NEEDED:
libcudart.so.12` in **both F12 extensions**, as well as the isolated pair
extension. This establishes the dependency-selection cause, independently
of the still-unresolved cause of error 400.

The observed runtime files have distinct hashes:

| Runtime file | SONAME | SHA256 |
| --- | --- | --- |
| Toolkit `CUDA_HOME/lib/libcudart.so.13` | `libcudart.so.13` | `468a02b712c80445c88abbc9538d660926e68a8ce92835f87c857000d5dfb50e` |
| Torch wheel `nvidia/cu13/lib/libcudart.so.13` | `libcudart.so.13` | `96c42e418cec19054186b9429c321603cc190bf26a18104e19408117a2a817b0` |
| System `libcudart.so.12.8.90` | `libcudart.so.12` | `c3a75b33af334a3486d197dbd1584a2985183ba4688d237a2be5f2f679329920` |

Therefore a CUDA-13-only dependency is not proof that toolkit and Torch
runtime builds are identical. The current service's recorded environment
has no `LIBRARY_PATH` or `LDFLAGS`; this is evidence for PID 3920597, not a
reconstruction of all environment variables in the already exited pair
process. Its environment was only read and was not modified.

## Six-part private linker correction plan

1. **Purpose.** Test the smallest task-local correction for `-lcudart`
   selecting system CUDA 12 despite the explicit CUDA 13 toolkit path.
   This is an environment diagnostic, not a kernel candidate or a claimed
   remedy for the sanitizer handle error.
2. **Steps.** Under
   `/homes/ruoxi07/experiments/loopvq/2026-11-30-vqplus-3pct/link-cuda13`,
   create only `libcudart.so` pointing at the existing toolkit's
   `CUDA_HOME/lib/libcudart.so.13`. Prepend that private directory to
   `LIBRARY_PATH` for a child compiler process. Compile a tiny host-only
   shared object with the same two explicit library search directories and
   `-lcudart`. Its exported function references `cudaGetDeviceCount` only to
   retain the dynamic dependency; never load or execute the object. Inspect
   it with `readelf -d` and save the command, resolved paths and versions.
3. **Scope.** Only the task-private symlink and tiny diagnostic source,
   shared object and receipt. No GPU launch, extension/JIT compilation,
   service changes, parent-shell environment changes, shared toolkit edits
   or global symlinks. Preserve an existing matching link; reject a
   conflicting path rather than overwrite it.
4. **Success.** The host-only object records `NEEDED: libcudart.so.13`
   without `libcudart.so.12`, while compiler and explicit `-L` directories
   remain the same. This demonstrates that the private `LIBRARY_PATH`
   correction controls linker resolution. It does not establish GPU
   correctness, performance or sanitizer acceptance.
5. **Risks.** JIT caches may not hash environment variables. Any subsequent
   owner-authorized GPU test must use a **fresh `TORCH_EXTENSIONS_DIR` and
   new Python process**, retaining the previous cache and evidence. Actual
   mapped runtime paths still need checking because both CUDA 13 files have
   the same SONAME but different hashes. Do not silently switch to a shadow
   CUDA_HOME if this minimal route fails; report and let the owner decide.
6. **Validation.** Check the existing master before reuse; run only the
   small CPU host build and ELF inspection. Save the successful/failed
   result before the owner schedules default pair and F18 full-context
   runs after current service work. No change is applied to running jobs.

## CPU result: LIBRARY_PATH-only correction rejected

The owner-authorized host-only test completed at
`2026-11-30T04:34:13.644949+00:00`. The private symlink was created as planned
and resolves to the CUDA 13 toolkit runtime. The compiler was
`g++-13 (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0`. No object was loaded or
executed and no GPU operation occurred. The link command itself exited
zero, but `readelf -d` reported **`NEEDED: libcudart.so.12`**, so the
validation assertion failed and the receipt correctly has `passed=false`.

The complete command, environment subset, dependency output and object hash
are saved remotely at:

```text
/homes/ruoxi07/experiments/loopvq/2026-11-30-vqplus-3pct/link-cuda13/host-check-20261130/receipt.json
```

The failing host-only object hash is
`9f50adcca7774e4a17f136bb99b5ebd3aaac6fdf06592f36be7d15cdd2204b42`.
The original child environment had no `LIBRARY_PATH`; the test set it only
for the compiler subprocess to the private `link-cuda13` directory.

A subsequent **dry-run-only** `g++-13 -###` command explains the failure.
This GCC installation expands its link search order approximately as:

```text
-L<Torch>/lib
-L<CUDA_HOME>/lib64
-L/usr/lib/gcc/x86_64-linux-gnu/13
-L/usr/lib/gcc/x86_64-linux-gnu/13/../../../x86_64-linux-gnu
... other built-in multiarch library directories ...
-L<task>/link-cuda13
... remaining directories ...
```

Thus the environment-supplied directory comes **after** directories that
already contain the system CUDA 12 linker name. Prepending `LIBRARY_PATH`
does not precede those built-in paths here. Do not use this failed route for
the pending GPU validation or report it as an environment fix.

The owner was notified before any alternative was attempted. A follow-up
would need an **explicit** early `-L<task>/link-cuda13` or a task-private
CUDA_HOME whose `lib64` contains that linker name, plus a fresh extension
cache and new process. No CXX wrapper, shadow CUDA_HOME, shared-toolkit edit,
environment change to the running service, or second link experiment was
performed without that decision. The failed object and receipt are retained.

## Six-part task-private CUDA_HOME correction plan

1. **Purpose.** After the measured failure of `LIBRARY_PATH` alone, place
   the CUDA 13 linker name in the explicit CUDA library directory generated
   by Torch. Correct dependency selection without altering the shared
   toolkit, compiler wrapper or running service.
2. **Steps.** Create
   `/homes/ruoxi07/experiments/loopvq/2026-11-30-vqplus-3pct/cuda13-link-corrected`.
   Its non-library top-level entries (`bin`, `include`, `nvvm` and any
   existing metadata entry) point to their original CUDA_HOME counterparts.
   Its private `lib64` contains individual symlinks to the real toolkit's
   library entries plus `libcudart.so -> <real>/lib/libcudart.so.13`; `lib`
   points to the private `lib64`. Refuse conflicting existing paths.
3. **Scope.** Only this task-private tree and a separate host-check
   source/object/receipt directory. Do not edit the real toolkit or any
   current shell/service environment. Do not load the host object, compile
   CUDA, initialize a GPU or run a GPU workload. Leave
   `extensions-cuda13-corrected` unused for the execution owner to select
   as a fresh JIT cache in a later new process.
4. **Success.** A host-only shared object linked with the original Torch
   path, explicit `-L<shadow>/lib64` and `-lcudart` records
   `NEEDED: libcudart.so.13` and no CUDA 12 dependency. The shadow
   `bin/nvcc --version` output must equal the real compiler's output.
5. **Risks.** This fixes link selection only, not proof of a remedy for
   error 400. Toolkit and Torch CUDA 13 runtime files have different hashes;
   later GPU runs must capture actual mapped libraries. An old JIT artifact
   can retain CUDA 12, so use a fresh cache and new process. If this test
   fails, retain the receipt and stop without another implicit alternative.
6. **Validation.** Check and reuse the existing A13 master, validate all
   symlink targets, perform one small host-only build with
   `LIBRARY_PATH` absent, inspect the output with `readelf`, compare NVCC
   version output and record compiler/link commands, runtime hashes and
   resolved paths. Give the owner job-local environment exports only after
   this check succeeds; do not apply them to active jobs.

## CPU result: private CUDA_HOME correction passed

The authorized shadow tree was created with **11 validated symlinks**.
`lib64` is a private directory, `lib` points to it, and the unversioned
linker name resolves to the original toolkit's `libcudart.so.13`. All other
toolkit entries remain pointers to the unchanged shared installation.

The host-only test used the same `/usr/bin/g++-13`, explicit Torch library
directory and `-lcudart`, replacing only the explicit toolkit library path
with `-L<shadow>/lib64`. `LIBRARY_PATH` was absent. The compiler exited zero;
`readelf -d` reports **only `libcudart.so.13` in NEEDED**, with no CUDA 12
runtime dependency. The real and shadow `nvcc --version` outputs are
identical: CUDA compilation tools 13.0, V13.0.88. Neither NVCC nor the host
object compiled/executed a CUDA kernel; the shared object was never loaded
or called.

Remote receipt:

```text
/homes/ruoxi07/experiments/loopvq/2026-11-30-vqplus-3pct/cuda13-link-corrected-check-20261130/receipt.json
```

The receipt has `passed=true`, `gpu_execution=false`,
`cuda_compilation=false`, `object_loaded_or_executed=false`, and
`nvcc_version_equal=true`. The host-object SHA256 is
`f5a3a07ddfb8eee2364435f4414161176513d88e8b72e5d2dac4dfd77860fc86`;
the selected toolkit runtime hash remains
`468a02b712c80445c88abbc9538d660926e68a8ce92835f87c857000d5dfb50e`.
The designated fresh JIT directory did not yet exist at the end of this
check. No existing extension cache was modified or removed.

Exact tree construction for reproducing the correction in a **new** target
directory is below. It deliberately refuses an existing shadow tree; the
already validated tree on A13 should be reused, not overwritten. This
script creates symlinks only and does not alter the original toolkit.

```bash
python3 - <<'PY'
from pathlib import Path
real = Path('/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/cuda13/nvidia/cu13')
shadow = Path('/homes/ruoxi07/experiments/loopvq/2026-11-30-vqplus-3pct/cuda13-link-corrected')
assert (real / 'lib/libcudart.so.13').is_file()
shadow.mkdir(exist_ok=False)
for entry in sorted(real.iterdir()):
    if entry.name not in ('lib', 'lib64'):
        (shadow / entry.name).symlink_to(entry)
(shadow / 'lib64').mkdir()
for entry in sorted((real / 'lib64').iterdir()):
    (shadow / 'lib64' / entry.name).symlink_to(entry)
(shadow / 'lib64/libcudart.so').symlink_to(real / 'lib/libcudart.so.13')
(shadow / 'lib').symlink_to('lib64')
assert (shadow / 'lib64/libcudart.so').resolve() == (real / 'lib/libcudart.so.13').resolve()
PY
```

The exact host-only proof source and compiler argument vector are preserved
in `cuda13-link-corrected-check-20261130/receipt.json`; reproducing that
proof requires a new output directory and `LIBRARY_PATH` absent. Its
exported function merely creates a link-time reference to
`cudaGetDeviceCount`; do not execute or load the proof object.

For **new owner-scheduled jobs only**, set these within the new job's
environment (not an active service or shared parent shell):

```bash
export CUDA_HOME=/homes/ruoxi07/experiments/loopvq/2026-11-30-vqplus-3pct/cuda13-link-corrected
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_EXTENSIONS_DIR=/homes/ruoxi07/experiments/loopvq/2026-11-30-vqplus-3pct/extensions-cuda13-corrected
```

Keep the existing compatibility-driver/runtime `LD_LIBRARY_PATH` and GCC
selection unchanged for this diagnostic comparison. No `LIBRARY_PATH`
override is needed. The local `worker.serving_env` implementation inherits
`CUDA_HOME` and `TORCH_EXTENSIONS_DIR`; its compiler `which` assignments do
not replace those variables. Confirm the resulting new-process environment
and generated `build.ninja` anyway, and inspect each new extension's NEEDED
and actual mapped runtime paths. A default isolated-pair and full F18
context rerun remain the owner's next GPU steps. This CPU result proves
link selection only; error 400 and full sanitizer acceptance must be
evaluated from those new completed runs.

## Six-part diagnostic plan

1. **Purpose.** Identify whether the reported `cuKernelGetFunction` invalid
   handle originates in general CUDA/runtime initialization, loading a
   minimal extension, or the existing BF16 checker. This is diagnostic
   infrastructure, not an attention optimization candidate.
2. **Steps.** Add a small isolated script with three modes: a pure PyTorch
   CUDA operation, a minimal CUDA copy kernel, and the exact `_PAIR`/`_CHECK`
   strings AST-extracted from `bfround_source.py`. Mark import/build/first
   launch/repeated launch phases and preserve output checks. Record actual
   mapped CUDA libraries, Torch/toolkit versions and extension dependencies.
3. **Scope.** Only `sanitizer_isolation.py` and this document. No changes to
   the real checker, attention kernel, graph, service hook or sanitizer
   reporting policy. Root owns all GPU execution and source synchronization.
4. **Success.** Obtain an attributable, repeatable minimal report with its
   process exit, complete tool log and application JSON. A diagnostic
   numerical pass does not override a nonzero sanitizer result or establish
   full attention memory safety.
5. **Risks.** Removing other kernels can change module initialization, so a
   non-reproduction is inconclusive. Compiler/runtime/library provenance
   matters: an older complete log contains `libcudart.so.12` frames despite
   the CUDA 13 environment label; record actual paths before calling this a
   mixed-runtime problem. Default-report suppression may differ by tool
   version; do not switch to `explicit` or `no` to manufacture a pass.
6. **Validation.** Locally check syntax, AST extraction and source structure
   without importing Torch or executing GPU work. Root compares the latest
   tool's default run with `--report-api-errors all --show-backtrace yes
   --backtrace-short no`, preserving errors and original logs. Run each
   minimal mode separately, then repeat the full unchanged context test.

NVIDIA documents that `all` includes implicit runtime API errors, whereas
the current default is `extended`. Full backtraces require
`--backtrace-short no`; an API report may allow the application to continue,
so application correctness alone is not a sanitizer pass.
[Compute Sanitizer documentation](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/).
The release notes describe general non-actionable API-report fixes in 2026.1.1
and 2026.2, but do not identify this exact call as a fixed bug.
[Release notes](https://docs.nvidia.com/compute-sanitizer/ReleaseNotes/index.html).
`cuKernelGetFunction` resolves a kernel to a function in the current context;
an invalid handle report is not itself an out-of-bounds-access report.
[CUDA Driver API](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__LIBRARY.html).

## CPU validation completed

`py_compile` passed. Importing the diagnostic module did not import Torch.
The emitted pair source is exactly the common headers plus the existing
AST-extracted `_PAIR` and `_CHECK` constants (2,182 bytes); the copy source is
983 bytes. All three `--emit-source` modes passed, and invalid module tags or
nonpositive call counts were rejected. This is source/CLI validation only:
neither CUDA compilation nor GPU execution was performed locally.

## Commands for the execution owner

Keep the same frozen source revision and established compiler/runtime
environment used by the failing context run. Set `vq_san` to the already
installed **2026.3** executable, `vq_python` to that run's Python, `vq_task`
to this task directory, and `vq_gpu` to a verified idle physical GPU. Set
`vq_diag` to a new evidence directory. Save the installed help before using
the flags below; if its options differ, stop and record the difference.

```bash
mkdir -p "$vq_diag"
"$vq_san" --version > "$vq_diag/version.txt" 2>&1
"$vq_san" --tool memcheck --help > "$vq_diag/help.txt" 2>&1
```

Run each mode as a separate process, initially `vq_mode=pair`, followed by
`copy` and `torch`. The 13-value input includes an odd tail, signed zero,
BF16 midpoint neighbors, a subnormal, finite limits, infinity and NaN. Each
mode executes twice; phase markers isolate import, extension load, first
launch and repeated launch. This small reproducer does not replace the real
917,504-value numerical checker. Disable the attention hook and remove its
`hooks` directory from `PYTHONPATH` for these isolated processes.

Default-report run (no reporting override):

```bash
vq_mode=pair
env -u VQ3_FIXED_CANDIDATE CUDA_VISIBLE_DEVICES="$vq_gpu" \
  PYTHONPATH="$vq_task" \
  "$vq_san" --tool memcheck --error-exitcode 99 \
  --show-backtrace yes --backtrace-short no --print-limit 0 \
  --log-file "$vq_diag/$vq_mode-default-tool.log" \
  "$vq_python" -u "$vq_task/sanitizer_isolation.py" \
  --mode "$vq_mode" --module-tag api2026 --calls 2 \
  --output "$vq_diag/$vq_mode-default.json" \
  > "$vq_diag/$vq_mode-default.log" 2>&1
vq_rc=$?
printf '%s\n' "$vq_rc" > "$vq_diag/$vq_mode-default.exit"
```

Strict-report run, in another new process, using the same extension source
and module tag:

```bash
env -u VQ3_FIXED_CANDIDATE CUDA_VISIBLE_DEVICES="$vq_gpu" \
  PYTHONPATH="$vq_task" \
  "$vq_san" --tool memcheck --error-exitcode 99 \
  --report-api-errors all --show-backtrace yes --backtrace-short no \
  --print-limit 0 --log-file "$vq_diag/$vq_mode-all-tool.log" \
  "$vq_python" -u "$vq_task/sanitizer_isolation.py" \
  --mode "$vq_mode" --module-tag api2026 --calls 2 \
  --output "$vq_diag/$vq_mode-all.json" \
  > "$vq_diag/$vq_mode-all.log" 2>&1
vq_rc=$?
printf '%s\n' "$vq_rc" > "$vq_diag/$vq_mode-all.exit"
```

Use the normal non-errexit status-capture wrapper so a failing process still
writes its exit receipt. The JSON refuses an existing output path; retain
the corresponding tool/application logs as well. Do not run a second copy
against the same filenames. There is deliberately no kernel-name filter,
no API-report suppression, no forced blocking-launch option and no change
to module-loading policy. Preserve `CUDA_MODULE_LOADING` if already set.
The source records actual loaded CUDA library paths at each phase, toolkit
and Torch versions, and `readelf -d` output for its extension when available.

For the full unchanged F15 context test, retain the exact reference-cache
and bootstrap setup from [F17 dispatch audit](F17-dispatch-audit.md#exact-f15-contextreference-and-memcheck-procedure).
Run an unfiltered strict-report diagnostic by replacing only the sanitizer
invocation with:

```bash
env CUDA_VISIBLE_DEVICES="$vq_gpu" VQ3_FIXED_CANDIDATE=combined_pv_b16 \
  PYTHONPATH="$vq_task/hooks:$vq_task:$vq_profile:$vq_repo/python" \
  "$vq_san" --tool memcheck --error-exitcode 99 \
  --report-api-errors all --show-backtrace yes --backtrace-short no \
  --print-limit 0 --log-file "$vq_diag/context-all-tool.log" \
  "$vq_python" -u -c \
  'import runpy,sys; from run_isolated import bootstrap; bootstrap(); p=sys.argv.pop(1); runpy.run_path(p,run_name="__main__")' \
  "$vq_check" --read-reference "$vq_out/context-oracle.pt" \
  --output "$vq_diag/context-all.json" \
  > "$vq_diag/context-all.log" 2>&1
vq_rc=$?
printf '%s\n' "$vq_rc" > "$vq_diag/context-all.exit"
```

The full context command still needs its original
`CUDA_VISIBLE_DEVICES`, `VQ3_FIXED_CANDIDATE=combined_pv_b16` and hook-first
`PYTHONPATH` environment. The `--read-reference` path must be the already
validated cache for that frozen context source, not a newly generated
candidate result. An unfiltered run includes framework and oracle-helper
kernels and may need more time than the earlier stage1-filtered run.

## Interpreting the diagnostic

- A default zero-error result and a strict `all` failure are different
  observations. Report both; this only localizes reporting-policy behavior.
- Failure in the pure Torch or copy mode supports investigating shared
  initialization/runtime/toolchain behavior before BF16 checker code.
- Failure only in the pair mode narrows the reproducer, but is not proof
  that BF16 conversion caused a handle fault: module contents and loading
  also differ. Use full backtrace and mapped-library provenance together.
- An error only at the first call in each freshly loaded module supports a
  lazy registration/initialization hypothesis. It does not establish that
  the error is benign. Do not silently remove the checker or suppress it.
- No minimal reproduction is inconclusive. Repeat the full unchanged
  context test, retain the nonzero exit, and leave sanitizer acceptance
  unresolved until the reported errors are explained or corrected.
