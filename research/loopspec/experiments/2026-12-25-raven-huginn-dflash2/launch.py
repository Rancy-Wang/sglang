"""Exclusive torchrun admission on one node or the A10 + A11 Huginn pair."""

from contextlib import ExitStack
import csv
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from common import DORY_UTILS, HERE, ROOT, read, save

sys.path.insert(0, str(DORY_UTILS))
from devices import command, inventory, lease, preflight  # noqa: E402


HOSTS = ("a10", "a11")
IB = dict(
    NCCL_SOCKET_IFNAME="ibp169s0f1",
    GLOO_SOCKET_IFNAME="ibp169s0f1",
    NCCL_IB_HCA="mlx5_0,mlx5_1",
    NCCL_IB_DISABLE="0",
)
COORD = ROOT / "evidence/huginn-s2-r10"


def await_file(path, seconds=1800):
    """NFS notifications do not cross hosts. Observe only closed, renamed files."""
    deadline = time.monotonic() + seconds
    while not path.is_file():
        for host in HOSTS:
            if (COORD / f"failed-{host}.json").exists():
                raise RuntimeError(f"{host} failed, waiting for {path}")
        if time.monotonic() >= deadline:
            raise TimeoutError(path)
        time.sleep(3)
    return path


def training(
    model_key, output, stage, gpus, data, batch, chunk, args, *, nodes=1, probe=False
):
    import psutil

    n = len(gpus)
    host = socket.gethostname().split(".")[0]
    assert nodes in (1, 2) and (not probe or nodes == 2)
    if nodes == 2:
        assert (model_key, stage, batch) == ("huginn", 2, 1) and host in HOSTS
    else:
        assert host == {"raven": "a10", "huginn": "a11"}[model_key]
    node = HOSTS.index(host) if nodes == 2 else 0
    suffix = f"-node{node}" if nodes == 2 else ""
    master = "10.0.1.170" if nodes == 2 else "127.0.0.1"
    assert gpus == list(range(8))
    if not probe and "--stop-after" not in args:
        from cache import verify, verify_stage1

        if stage == 1:
            verify_stage1(data, model_key)
        else:
            verify(data)
    assert n and len(set(gpus)) == n and 64 % (nodes * n * batch) == 0
    output = Path(output)
    assert output.resolve().is_relative_to(ROOT.resolve())
    output.mkdir(parents=True, exist_ok=nodes == 2)
    uuids = []
    with ExitStack() as stack:
        for rank, i in enumerate(gpus):
            folder = output / f"admit{suffix}-{i}"
            folder.mkdir()
            dev = preflight(folder, i, 27560 + 20 * rank)
            uuid = dev["uuid"]
            stack.enter_context(lease(ROOT / "locks" / uuid))
            uuids.append(uuid)
        assert [inventory(i)["uuid"] for i in gpus] == uuids
        if not node:
            with socket.socket() as s:
                s.bind((master, 0))
                port = s.getsockname()[1]
            if nodes == 2:
                save(output / "rendezvous.json", dict(port=port))
        else:
            port = read(await_file(output / "rendezvous.json"))["port"]
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "torch.distributed.run",
            f"--nnodes={nodes}",
            f"--node-rank={node}",
            "--nproc-per-node",
            str(n),
            f"--master-addr={master}",
            "--master-port",
            str(port),
        ]
        cmd += (
            [str(HERE / "huginn_stage2.py"), "ib-worker"]
            if probe
            else [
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
                str(64 // (nodes * n * batch)),
                "--chunk-size",
                str(chunk),
                *map(str, args),
            ]
        )
        save(output / f"command{suffix}.json", dict(cmd=cmd, uuids=uuids, host=host))
        if nodes == 2:
            peer = read(await_file(output / f"command-node{1 - node}.json"))
            assert peer["host"] == HOSTS[1 - node] and set(uuids).isdisjoint(
                peer["uuids"]
            )
            assert [c for c in cmd if not c.startswith("--node-rank=")] == [
                c for c in peer["cmd"] if not c.startswith("--node-rank=")
            ]
            assert [inventory(i)["uuid"] for i in gpus] == uuids
        print("Launching", model_key, f"stage{stage}", output, uuids, flush=True)
        log = stack.enter_context((output / f"torchrun{suffix}.log").open("x"))
        monitor = stack.enter_context((output / f"gpu{suffix}.jsonl").open("x"))
        env = dict(
            os.environ, CUDA_VISIBLE_DEVICES=",".join(uuids), PYTHONUNBUFFERED="1"
        )
        if nodes == 2:
            env.update(
                IB,
                NCCL_DEBUG="INFO",
                NCCL_DEBUG_SUBSYS="INIT,NET",
                NCCL_DEBUG_FILE=str(output / f"nccl{suffix}-%p.log"),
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
        deadline = time.monotonic() + 600 if probe else None
        transport_timeout = False
        try:
            while proc.poll() is None:
                if deadline and time.monotonic() > deadline:
                    transport_timeout = True
                    break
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
                proc.wait(timeout=120 if probe else None)
            save(
                output / f"exit{suffix}.json",
                dict(
                    rc=proc.returncode,
                    peak_mib=peak,
                    uuids=uuids,
                    transport_timeout=transport_timeout,
                ),
            )
        if proc.returncode and not probe:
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
    p.add_argument("--nnodes", type=int, choices=(1, 2), default=1)
    a, rest = p.parse_known_args()
    training(
        a.model_key,
        a.output,
        a.stage,
        a.gpus,
        a.data,
        a.batch,
        a.chunk,
        rest,
        nodes=a.nnodes,
    )
