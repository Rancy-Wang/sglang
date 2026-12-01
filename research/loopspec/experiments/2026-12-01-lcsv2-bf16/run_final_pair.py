"""Wait for the original A12 pair, then run the frozen BF16 acceptance suite.

Never stops foreign processes. Each service also performs its own immediate
occupancy preflight. Source revision and physical GPU UUIDs are pinned.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from run_service import save

EXPECTED_UUIDS = [
    "GPU-25a02b46-4353-43fa-acf3-62bedbd98cb6",
    "GPU-77884f42-7b1e-cd9f-5040-d63776da5190",
]
HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--attempt", default="final-r30")
    parser.add_argument("--port", type=int, default=31544)
    args = parser.parse_args()
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=args.repo, text=True
    ).strip()
    status = args.root / (args.attempt + "-status.json")
    completed = []

    def record(state, **fields):
        save(
            status,
            dict(
                state=state,
                timestamp=time.time(),
                sha=revision,
                completed=completed,
                **fields,
            ),
        )

    def wait_pair(phase, system):
        while True:
            current = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=args.repo, text=True
            ).strip()
            assert current == revision, (revision, current, "source changed")
            subprocess.run(
                ["git", "diff", "--quiet", "HEAD"], cwd=args.repo, check=True
            )
            gpu = subprocess.check_output(
                [
                    "nvidia-smi",
                    "-i",
                    "4,5",
                    "--query-gpu=uuid,memory.used",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
            )
            rows = [row.split(",") for row in gpu.strip().splitlines()]
            assert [row[0].strip() for row in rows] == EXPECTED_UUIDS, gpu
            processes = subprocess.check_output(
                [
                    "nvidia-smi",
                    "-i",
                    "4,5",
                    "--query-compute-apps=pid,process_name",
                    "--format=csv,noheader",
                ],
                text=True,
            )
            if not processes.strip() and all(int(row[1]) < 16 for row in rows):
                record("starting", phase=phase, system=system, gpu=gpu)
                return
            record(
                "waiting_for_original_gpu_pair",
                phase=phase,
                system=system,
                gpu=gpu,
                foreign_processes=processes,
            )
            time.sleep(15)

    def run(phase, system="lcs", extra=()):
        wait_pair(phase, system)
        env = dict(os.environ)
        for name in (
            "SGLANG_LCS_HOST_TIMING",
            "SGLANG_LCS_TRACE_LOGITS",
            "SGLANG_LCS_AUDIT_REFERENCE",
            "LCS_AUDIT_TENSORS",
        ):
            env.pop(name, None)
        if phase == "correctness":
            env["SGLANG_LCS_HOST_TIMING"] = "1"
        command = [
            sys.executable,
            str(HERE / "run_service.py"),
            "--root",
            str(args.root),
            "--repo",
            str(args.repo),
            "--model",
            str(args.model),
            "--gpus",
            "4,5",
            "--port",
            str(args.port),
            "--math-profile",
            "invariant",
            "--lcs-decoupled-layers",
            "4",
            "--attempt",
            args.attempt,
            "--phase",
            phase,
            "--system",
            system,
            *extra,
        ]
        print(
            f"Starting {system} {phase} on pinned A12 GPU 4/5 at {revision}", flush=True
        )
        result = subprocess.run(command, env=env)
        directory = args.root / phase / (system + "-" + args.attempt)
        if result.returncode:
            # The final BF16 capacity point may terminate the server. Preserve
            # all successful cells and the original failure; never label it a
            # valid throughput measurement or swallow an unrelated exception.
            results = directory / "results.json"
            log = (directory / "server.log").read_text()
            cells = json.loads(results.read_text()) if results.exists() else []
            expected = {
                (length, bs) for length in (2048, 4096) for bs in (1, 2, 4, 8, 16, 32)
            } - {(4096, 32)}
            observed = {(cell["length"], cell["bs"]) for cell in cells}
            pool_oom = (
                "Out of memory. Try to lower your batch size." in log
                and "Available full tokens:" in log
            )
            if (
                phase == "matrix"
                and observed == expected
                and all(c["status"] == "ok" for c in cells)
                and pool_oom
            ):
                cells.append(
                    dict(
                        length=4096,
                        bs=32,
                        status="kv_pool_oom",
                        evidence="server.log",
                        server_exit_code=result.returncode,
                    )
                )
                save(directory / "capacity-results.json", cells)
            else:
                record(
                    "failed", phase=phase, system=system, returncode=result.returncode
                )
                raise subprocess.CalledProcessError(result.returncode, command)
        completed.append(
            dict(
                system=system,
                phase=phase,
                directory=str(directory),
                returncode=result.returncode,
            )
        )
        record("phase_complete", phase=phase, system=system)
        return directory

    # Prioritize the user's requested paired throughput sweep. Numerical and
    # Host diagnostics run separately, with diagnostic flags absent in matrix.
    run("matrix")
    run("correctness")
    run("sampling")
    ar = run("audit", "ar")
    fixture = json.loads((args.root / "inputs.json").read_text())
    outputs = [row["output_ids"] for row in json.loads((ar / "b8-r0.json").read_text())]
    for bs in (1, 8):
        for repeat in (0, 1):
            rows = json.loads((ar / f"b{bs}-r{repeat}.json").read_text())
            assert [row["output_ids"] for row in rows] == outputs[:bs]
    reference = args.root / ("ar-reference-" + args.attempt + ".json")
    save(
        reference, dict(input_ids=fixture["input_ids"]["2048"][:8], output_ids=outputs)
    )
    run("audit", extra=("--audit-reference", str(reference)))
    subprocess.run(
        [
            sys.executable,
            str(HERE / "compare_raw_audit.py"),
            "--root",
            str(args.root),
            "--attempt",
            args.attempt,
            "--output",
            str(args.root / ("target-audit-" + args.attempt + ".json")),
        ],
        check=True,
    )
    run("profile")
    record("measurements_complete_pending_report")


if __name__ == "__main__":
    main()
