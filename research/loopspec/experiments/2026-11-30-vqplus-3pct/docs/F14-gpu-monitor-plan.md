# F14 validation tooling: single-GPU occupancy monitor

This is measurement-integrity tooling, not a new kernel candidate. It does
not retry work, alter benchmark timing, reserve a GPU or manage a service.

1. **Purpose.** Reject microprobe measurements contaminated by another GPU
   process, including ownership changes after the initial idle check.
2. **Steps.** Add `monitored_gpu.py --gpu PHYSICAL_INDEX --receipt PATH --
   COMMAND ...`. Require an empty selected-card compute-app list before
   launch. Run the command in a new session, inherit its stdout/stderr, and
   sample GPU/process information every2 seconds. Determine owned processes
   from the child PID, its process group and process ancestry. On a foreign
   GPU PID, immediately SIGTERM only the owned child's process group and
   retain the evidence. Escalate only that same group after a10-second grace
   period if it does not exit. No signal is sent to a foreign PID.
3. **Scope.** New task-local standard-library tool and this plan only. No
   benchmark, kernel, timer, hook, service or scheduler edits. Reject an
   existing receipt path to preserve prior evidence; never auto-retry.
4. **Success.** Receipts retain pre/post snapshots, time-stamped probes,
   GPU information, ownership/foreign PID lists, child return code, signals,
   completion and contamination state. Busy preflight starts no child.
   Query failures fail closed and terminate only our child group.
5. **Risks.** Two-second sampling cannot detect every shorter-lived foreign
   process and is not an exclusive reservation. Process ancestry may vanish
   when descendants exit/reparent; uncertain ownership must not be accepted
   as clean. This tool is for single-process microprobes with ordinary child
   processes, not detached workers/services. GPU monitoring itself adds host
   activity, so apply the same wrapper to compared measurements.
6. **Validation.** CPU fixtures substitute an executable `nvidia-smi` on
   PATH and exercise idle success, busy preflight, owned descendants, foreign
   arrival/termination, child failure, query failure, receipt preservation
   and interruption. Confirm a foreign process remains alive. No GPU result
   is inferred from these fixtures. Root will rerun contaminated F17 cases
   only after an available GPU passes the new preflight.

`completed=true` means the child exited zero, monitoring succeeded, and no
sampled foreign PID was observed, including the final snapshot. It does not
guarantee absence of activity between samples. Wrapper exit97 marks observed
contamination (including busy preflight),98 marks monitoring/launch failure,
and otherwise preserves the command status (128+signal for signal exits).

PID attribution is supported directly on the A100 host where NVML PIDs and
OS PIDs share an identity space. A BUS container may receive host PIDs from
`nvidia-smi` while `ps` and `/proc` expose namespace PIDs; `[Not Found]` is a
warning sign, not proof of another user's process. Before container use,
independently run a tiny GPU process and compare its `os.getpid()` and
`/proc/self/status` NSpid values against the concurrent NVML PID. If identity
does not agree, do not enable this tool or guess a PID mapping. A single
NSpid value or a visible `/proc/1` does not establish that the namespace is
the host namespace.

Receipts record monitor/child PID namespace metadata. An NVML PID absent
from both surrounding process-table snapshots is `ownership="unknown"`,
sets `identity_unknown=true`, and stops the measurement with exit98. It is
not added to `foreign_pids` and does not itself set `contaminated=true`.
This can also occur when a process exits between queries; the tool fails
closed rather than presenting uncertain attribution as competition evidence.
If a measurement has started, only its own known child process group is
stopped; the unresolved PID is never signaled. Unknown identity at preflight
prevents launch. The tool does not change `CUDA_VISIBLE_DEVICES`; the caller
must select the matching physical GPU in the inherited child environment.

Example, after the normal environment/host preflight:

```bash
CUDA_VISIBLE_DEVICES=4 "$VQ_PYTHON" "$VQ_TASK/monitored_gpu.py" \
  --gpu 4 --receipt "$VQ_OUT/f17-2k-occupancy.json" -- \
  "$VQ_PYTHON" "$VQ_TASK/fixed_probe.py" <existing unchanged arguments>
```

Keep the caller's normal stdout/stderr redirection and preserve the probe's
own result JSON. Read both that result and the occupancy receipt before
acceptance; successful probe JSON alone does not overrule contamination or
unknown PID identity. The wrapper's completed flag does not prove that a
very short command used the monitored GPU, so retain the probe's GPU identity.

CPU validation passed using a temporary fake `nvidia-smi` executable and real
subprocess/process-group ownership. Covered clean completion with inherited
log output, busy preflight without launch, an owned descendant, mid-run
foreign arrival with SIGTERM, child exit7, query and launch failures,
SIGTERM interruption,10-second grace followed by SIGKILL of a deliberately
uncooperative owned child, and refusal to overwrite a prior receipt. A
separate outside process remained alive throughout the foreign-PID tests.
After namespace handling was added, clean/descendant/foreign/error paths
were rechecked, and missing NVML PIDs at preflight or mid-run plus a visible
`[Not Found]` PID all produced exit98/identity_unknown with no contamination
attribution. Python syntax and `git diff --check` passed. No real GPU was
used by these tests.
