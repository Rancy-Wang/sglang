"""Read-only dual-GPU service ownership receipts; never signal any process."""
import argparse
import json
from pathlib import Path
import time
from types import SimpleNamespace

from monitored_gpu import probe, save, utc_now


def process_identity(pid):
    try:
        # Fields after the final ')' begin with state (field3); starttime is22.
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return None if fields[0] == "Z" else fields[19]
    except (OSError, IndexError):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root-pid", type=int, required=True)
    parser.add_argument("--gpus", required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    gpus = [int(x) for x in args.gpus.split(",")]
    if len(gpus) != 2 or len(set(gpus)) != 2 or args.root_pid <= 1:
        parser.error("Require two distinct physical GPUs and a service root PID")
    identity = process_identity(args.root_pid)
    if identity is None:
        raise RuntimeError("Service root is not alive; no ownership claim")
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    result = {"root_pid": args.root_pid, "root_start_ticks": identity,
              "gpus": gpus, "read_only": True, "started_at": utc_now(),
              "probes": [], "foreign_pids": [], "unknown_pids": [],
              "completed": False, "errors": [],
              "limit": "sampled ownership; not a reservation or execution trace"}
    with args.receipt.open("x") as stream:
        json.dump(result, stream)
    started = time.monotonic()
    root = SimpleNamespace(pid=args.root_pid)
    try:
        while process_identity(args.root_pid) == identity:
            for gpu in gpus:
                item = probe(gpu, started, root, started)
                result["probes"].append(item)
                for key in ("foreign_pids", "unknown_pids"):
                    result[key] = sorted(set(result[key]) | set(item[key]))
            save(args.receipt, result)
            time.sleep(3)
        result["completed"] = True
        result["finished_at"] = utc_now()
    except Exception as exc:
        result["errors"].append(repr(exc))
        raise
    finally:
        save(args.receipt, result)


if __name__ == "__main__":
    main()
