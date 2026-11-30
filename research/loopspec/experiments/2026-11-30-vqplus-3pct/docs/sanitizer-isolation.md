# Sanitizer API-handle isolation

New 2026.3 logs are pending a completed-transfer notification. Do not read a
partially copied log or infer a 2026.3 result from the earlier reports.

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
