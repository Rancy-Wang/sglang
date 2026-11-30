# F14 validation tooling: single-GPU occupancy monitor

This is measurement-integrity tooling, not a new kernel candidate. It does
not retry work, alter benchmark timing, reserve a GPU or manage a service.

## Device-selection guard amendment

1. **Purpose.** Prevent an omitted or mismatched `CUDA_VISIBLE_DEVICES` from
   launching a child on a different GPU from the monitored physical index.
2. **Steps.** Before the first GPU query or any child launch, require the
   inherited `CUDA_VISIBLE_DEVICES` to equal `str(--gpu)` exactly. Reject
   missing, empty, multi-device, UUID, whitespace-padded or different-index
   values. Record the actual device-selection environment and validation
   result in the receipt. Do not modify the environment automatically.
3. **Scope.** Only `monitored_gpu.py` and this document. Preserve existing
   sampling, ownership logic, timers and process-group cleanup. Do not add a
   new mandatory `CUDA_DEVICE_ORDER=PCI_BUS_ID` condition to existing valid
   launches; record its value for provenance.
4. **Success.** An invalid mapping returns 98 with
   `state="invalid_device_mapping"`, no child PID, no GPU queries, no
   contamination claim and the exact rejection reason in the receipt.
5. **Risks.** This guard verifies the inherited selector, not the host's
   CUDA/NVML enumeration equivalence. Existing environment validation and
   the probe's actual GPU identity still matter. Child commands must not
   override the inherited selector or spawn detached GPU workers.
6. **Validation.** CPU-only fixtures cover missing/empty/wrong/multiple and
   noncanonical values, and exact matching values with CUDA device order
   absent or set. Assert rejected launches call neither `probe` nor `Popen`;
   confirm matching selectors reach ordinary idle preflight and completion.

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
The guard now rejects a missing or nonmatching selector before any GPU
query or child launch. Receipts retain `CUDA_VISIBLE_DEVICES`,
`CUDA_DEVICE_ORDER` and `NVIDIA_VISIBLE_DEVICES`, including absent values.
`CUDA_DEVICE_ORDER` is recorded, not forced; retain the established host
enumeration check and probe GPU identity.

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

The device-selection amendment passed ten invalid-selector fixtures
(missing, empty, different GPU, multiple GPUs, leading zero, leading or
trailing whitespace, GPU UUID, MIG UUID and negative value), all before
`probe` or `Popen` could run. Three exact-match fixtures launched harmless
CPU children with device order absent, `PCI_BUS_ID`, or `FASTEST_FIRST` and
completed normally using a mocked GPU probe. A separate actual CLI process
with the selector missing returned 98, preserved its rejection receipt and
never launched its marker-writing child. Syntax and scoped diff checks
passed. No GPU queries or GPU workloads were performed.
