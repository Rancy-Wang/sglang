"""Single-host torchrun admission and live monitoring for Raven/Huginn DFlash2."""

from contextlib import ExitStack
import csv
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from common import DORY_UTILS, HERE, ROOT, save

sys.path.insert(0, str(DORY_UTILS))
from devices import command, inventory, lease, preflight


def training(model_key, output, stage, gpus, data, batch, chunk, args):
    import psutil

    n = len(gpus)
    assert socket.gethostname().split(".")[0] == {"raven": "a10", "huginn": "a11"}[model_key]
    assert gpus == list(range(8))
    if "--stop-after" not in args:
        from cache import verify, verify_stage1
        if stage == 1:
            verify_stage1(data, model_key)
        else:
            verify(data)
    assert n and len(set(gpus)) == n and 64 % (n * batch) == 0
    output = Path(output)
    assert output.resolve().is_relative_to(ROOT.resolve())
    output.mkdir(parents=True, exist_ok=False)
    uuids = []
    with ExitStack() as stack:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        for rank, i in enumerate(gpus):
            folder = output / f"admit-{i}"
            folder.mkdir()
            dev = preflight(folder, i, 27560 + 20 * rank)
            uuid = dev["uuid"]
            stack.enter_context(lease(ROOT / "locks" / uuid))
            uuids.append(uuid)
        assert [inventory(i)["uuid"] for i in gpus] == uuids
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "torch.distributed.run",
            "--nnodes=1",
            "--nproc-per-node",
            str(n),
            "--master-addr=127.0.0.1",
            "--master-port",
            str(port),
            str(HERE / "train_anneal.py"),
            "--model-key",
            model_key,
            "--stage",
            str(stage),
            "--output",
            str(output),
            "--data",
            str(data),
            "--batch-size",
            str(batch),
            "--accumulation",
            str(64 // (n * batch)),
            "--chunk-size",
            str(chunk),
            *map(str, args),
        ]
        save(output / "command.json", dict(cmd=cmd, uuids=uuids))
        print("Launching", model_key, f"stage{stage}", output, uuids, flush=True)
        log = stack.enter_context((output / "torchrun.log").open("x"))
        monitor = stack.enter_context((output / "gpu.jsonl").open("x"))
        env = dict(
            os.environ, CUDA_VISIBLE_DEVICES=",".join(uuids), PYTHONUNBUFFERED="1"
        )
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        leader = psutil.Process(proc.pid)
        peak = {u: 0 for u in uuids}
        try:
            while proc.poll() is None:
                active = command(
                    "nvidia-smi",
                    "--query-compute-apps=gpu_uuid,pid",
                    "--format=csv,noheader,nounits",
                )
                if proc.poll() is not None:
                    break
                owned = {proc.pid, *[p.pid for p in leader.children(recursive=True)]}
                for u, p in csv.reader(active.splitlines(), skipinitialspace=True):
                    if u in peak and int(p) not in owned and psutil.pid_exists(int(p)):
                        raise BlockingIOError(
                            ("Foreign compute, stopping own job", u, p)
                        )
                mem = command(
                    "nvidia-smi",
                    "--query-gpu=uuid,memory.used,memory.total,utilization.gpu",
                    "--format=csv,noheader,nounits",
                )
                current = {
                    u: list(map(int, row))
                    for u, *row in csv.reader(mem.splitlines(), skipinitialspace=True)
                    if u in peak
                }
                assert set(current) == set(peak)
                for u, (used, total, util) in current.items():
                    peak[u] = max(peak[u], used)
                print(json.dumps([time.time(), current]), file=monitor, flush=True)
                time.sleep(2)
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait()
            save(
                output / "exit.json",
                dict(rc=proc.returncode, peak_mib=peak, uuids=uuids),
            )
        if proc.returncode:
            raise RuntimeError((output, proc.returncode))
        print("Finished", output, peak, flush=True)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--model-key", choices=["raven", "huginn"], required=True)
    p.add_argument("--stage", type=int, choices=[1, 2], required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--gpus", type=int, nargs="+", required=True)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--chunk", type=int, default=256)
    a, rest = p.parse_known_args()
    training(a.model_key, a.output, a.stage, a.gpus, a.data, a.batch, a.chunk, rest)
