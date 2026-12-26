"""Independent SGLang captures. TP members share exactly one fresh prefill at a time."""

import argparse
import hashlib
import json
import os
import secrets
import subprocess
import sys
import time
from array import array
from multiprocessing.connection import Client, Listener
from pathlib import Path

from common import BOS, DEPTHS, MAX_LEN, ROOT, VOCAB, provenance, read, save, taps
from service import HOST, IPS, admit, base_args, check_devices, free_port, released

WIDTH = 4 * 2304


def layout(mode):
    if mode == "split":
        return [(0, i // 2) for i in range(8)]
    if mode == "colocated":
        return [(i // 8, i % 8) for i in range(16)]
    raise ValueError(mode)


def wire(ids, depth):
    taps(depth)
    assert (
        1 <= len(ids) <= MAX_LEN and ids[0] == BOS and 0 <= min(ids) <= max(ids) < VOCAB
    )
    return json.dumps([depth, ids], separators=(",", ":")).encode()


def fetch(endpoint, key, ids, depth):
    import torch

    request = wire(ids, depth)
    with Client(tuple(endpoint), authkey=key) as conn:
        conn.send_bytes(request)
        if not conn.poll(900):
            raise TimeoutError(endpoint)
        expected = conn.recv_bytes(32)
        nbytes = len(ids) * WIDTH * 2
        raw = bytearray(conn.recv_bytes(nbytes))
    assert len(raw) == nbytes and hashlib.sha256(request + raw).digest() == expected
    return torch.frombuffer(raw, dtype=torch.bfloat16).view(len(ids), WIDTH)


class Capture:
    def __init__(self, folder, rank):
        manifest = read(folder / "ready.json")
        self.provenance = manifest["source"]
        self.endpoint = manifest["endpoints"][rank]
        self.key = (folder / "auth").read_bytes()

    def __call__(self, depths, ids, mask):
        assert len(depths) == len(ids) == len(mask) == 1 and mask.all()
        return fetch(self.endpoint, self.key, ids[0].tolist(), depths[0]).unsqueeze(0)

    def close(self):
        pass


def load(rank, tp, storage, stage, port, nccl, *, probe=False):
    from sglang.benchmark import one_batch as b
    from sglang.srt.server_args import prepare_server_args

    args = base_args(3 if stage == 1 else 5, tp, storage) + [
        "--port",
        str(port),
        "--nccl-port",
        str(nccl),
        "--max-running-requests",
        "1",
        "--disable-overlap-schedule",
        "--disable-radix-cache",
        "--chunked-prefill-size",
        "-1",
        "--cuda-graph-backend-decode",
        "disabled",
        "--cuda-graph-backend-prefill",
        "disabled",
        "--context-length",
        str(MAX_LEN + 64),
        "--max-total-tokens",
        str(MAX_LEN + 64),
        # one_batch allocates the complete prefill without a scheduler eviction pass.
        "--swa-full-tokens-ratio",
        "1.0",
        "--mem-fraction-static",
        "0.87" if tp == 2 or probe else "0.47",
    ]
    opts = prepare_server_args(args)
    opts.resolve_once()
    b._set_envs_and_config(opts)
    ports = b.PortArgs.init_new(opts)
    assert ports.nccl_port == nccl
    b.publish(
        opts,
        role="scheduler",
        ranks=b.SpawnRanks(
            world_rank=b.spawn_world_rank(opts, tp_rank=rank, pp_rank=0), gpu_id=rank
        ),
    )
    b._init_process_global_configs()
    bench, _ = b.load_model(opts, ports, rank, rank)
    model = bench.torch_runner.model
    assert model.text_config.vocab_size == VOCAB
    return bench, model


def run(bench, model, ids, depth, capture=True):
    import torch
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.sampling.sampling_params import SamplingParams

    bench.clear()
    req = Req(
        rid="capture",
        origin_input_text="",
        origin_input_ids=array("q", ids),
        sampling_params=SamplingParams(temperature=0, max_new_tokens=1),
    )
    req.full_untruncated_fill_ids = req.origin_input_ids
    req.logprob_start_len = -1
    req.extend_end = len(ids)

    def pre(_mod, args, kw):
        return args, dict(kw, num_passes=depth, taps=taps(depth) if capture else ())

    result = []

    def after(_mod, _args, output):
        final, aux = output
        if capture:
            assert aux.shape == (len(ids), WIDTH) and aux.dtype == torch.bfloat16
            assert torch.equal(aux[:, -2304:], final) and torch.isfinite(aux).all()
            result.append(aux.detach().cpu().contiguous())
        else:
            assert aux is None

    with (
        model.llm.register_forward_pre_hook(pre, with_kwargs=True),
        model.llm.register_forward_hook(after),
        torch.inference_mode(),
    ):
        logits = bench.extend([req])[1].detach().cpu().clone()
    assert logits.shape[-1] == VOCAB and torch.isfinite(logits).all()
    return logits, result[0] if capture else None


def worker(rank, folder, group, tp, port, nccl, addr):
    import torch
    import torch.distributed as dist

    released()
    source = provenance()
    spec = read(folder / "plan.json")
    assert source == spec["source"]
    bench, model = load(rank, tp, spec["storage"], spec["stage"], port, nccl)
    depths = (3,) if spec["stage"] == 1 else DEPTHS
    checks = {}
    for r in depths:
        ids = [BOS] + list(range(1, 31))
        no, _ = run(bench, model, ids, r, False)
        logits, aux = run(bench, model, ids, r)
        repeat, again = run(bench, model, ids, r)
        assert (
            torch.equal(logits, no)
            and torch.equal(logits, repeat)
            and torch.equal(aux, again)
        )
        checks[r] = {
            "taps": taps(r),
            "top1": int(logits.argmax()),
            "digest": hashlib.sha256(aux.view(torch.uint8).numpy()).hexdigest(),
        }
    dist.barrier()
    listener = None
    if rank == 0:
        listener = Listener(addr, backlog=8, authkey=(folder / "auth").read_bytes())
        save(
            folder / f"{HOST}-group{group}.json",
            {
                "endpoint": addr,
                "source": source,
                "pid": os.getpid(),
                "invariant": checks,
            },
        )
    while True:
        conn = listener.accept() if rank == 0 else None
        try:
            buf = [conn.recv_bytes(128 * 1024) if conn else None]
            if tp > 1:
                dist.broadcast_object_list(buf, src=0)
            if buf[0] == b"close":
                break
            depth, ids = json.loads(buf[0])
            assert depth in depths and wire(ids, depth) == buf[0]
            _, aux = run(bench, model, ids, depth)
            if conn:
                raw = aux.view(torch.uint8).numpy().tobytes()
                conn.send_bytes(hashlib.sha256(buf[0] + raw).digest())
                conn.send_bytes(raw)
        finally:
            if conn:
                conn.close()
    if listener:
        listener.close()
    dist.destroy_process_group()


def cluster_create(folder, stage, mode, storage):
    assert mode == "split" or storage == "w4a16"
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "auth").write_bytes(secrets.token_bytes(32))
    (folder / "auth").chmod(0o600)
    save(
        folder / "plan.json",
        {"source": provenance(), "stage": stage, "mode": mode, "storage": storage},
    )


def node(folder):
    released()
    spec = read(folder / "plan.json")
    assert spec["source"] == provenance()
    split = spec["mode"] == "split"
    if split and HOST == "a11":
        with admit(folder / "a11", list(range(8)), free_port()) as ids:
            save(
                folder / "a11-node.json",
                {"uuids": ids, "owners": [], "source": spec["source"]},
            )
        return
    tp = 2 if split else 1
    children = []
    with admit(folder / HOST, list(range(8)), free_port()) as ids:
        try:
            ports = set()

            def port(address="127.0.0.1"):
                p = free_port(address)
                while p in ports:
                    p = free_port(address)
                ports.add(p)
                return p

            addr = IPS[HOST] if split else "127.0.0.1"
            for i in range(8 // tp):
                env = dict(
                    os.environ,
                    CUDA_VISIBLE_DEVICES=",".join(ids[i * tp : (i + 1) * tp]),
                )
                args = [
                    sys.executable,
                    "-u",
                    __file__,
                    "worker",
                    str(folder),
                    "--params",
                    *map(str, (i, tp, port(), port(), port(addr))),
                ]
                with (folder / f"{HOST}-group{i}.log").open("x") as log:
                    children.append(
                        subprocess.Popen(
                            args, env=env, stdout=log, stderr=subprocess.STDOUT
                        )
                    )
            owners = [p.pid for p in children]
            deadline = time.monotonic() + 2700
            while not all(
                (folder / f"{HOST}-group{i}.json").exists()
                for i in range(len(children))
            ):
                if time.monotonic() > deadline or any(
                    p.poll() is not None for p in children
                ):
                    raise RuntimeError("Capture failed before startup")
                time.sleep(1)
            check_devices(ids, owners)
            save(
                folder / f"{HOST}-node.json",
                {"uuids": ids, "source": spec["source"], "owners": owners},
            )
            with (folder / f"{HOST}-memory.jsonl").open("x") as log:
                while (
                    all(p.poll() is None for p in children)
                    and not (folder / f"{HOST}-closing.json").exists()
                ):
                    active = owners[:]
                    if not split:
                        for job in (folder / "running").glob(f"{HOST}-*.json"):
                            active.append(read(job)["pid"])
                    stats = check_devices(ids, active)
                    print(json.dumps(stats), file=log, flush=True)
                    time.sleep(2)
            for child in children:
                if child.wait(timeout=120):
                    raise RuntimeError("Capture exited abnormally")
        finally:
            for p in children:
                if p.poll() is None:
                    p.terminate()


def ready(folder):
    released()
    assert HOST == "a11"
    plan = read(folder / "plan.json")
    source = provenance()
    nodes = [read(folder / f"{h}-node.json") for h in IPS]
    assert all(n["source"] == source == plan["source"] for n in nodes)
    assert len({i for n in nodes for i in n["uuids"]}) == 16
    endpoints = []
    draft = []
    key = (folder / "auth").read_bytes()
    for rank, (node_index, group) in enumerate(layout(plan["mode"])):
        host = list(IPS)[node_index]
        data = read(folder / f"{host}-group{group}.json")
        assert data["source"] == source and data["invariant"]
        endpoint = data["endpoint"]
        if plan["mode"] == "split":
            tensor = fetch(endpoint, key, [BOS] + list(range(1, 31)), 3)
            import torch

            assert (
                hashlib.sha256(tensor.view(torch.uint8).numpy()).hexdigest()
                == data["invariant"]["3"]["digest"]
            )
        endpoints.append(endpoint)
        draft.append(
            nodes[1 if plan["mode"] == "split" else node_index]["uuids"][rank % 8]
        )
    assert not (folder / "ready.json").exists()
    save(
        folder / "ready.json",
        dict(
            **plan,
            passed=True,
            transport_check=True,
            draft=draft,
            endpoints=endpoints,
            nodes=nodes,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["create", "node", "worker", "ready", "close"])
    p.add_argument("folder", type=Path)
    p.add_argument("--mode", choices=["split", "colocated"], default="split")
    p.add_argument("--stage", type=int, choices=[1, 2], default=1)
    p.add_argument("--storage", choices=["bf16", "w4a16"], default="bf16")
    p.add_argument("--params", type=int, nargs=5)
    args = p.parse_args()
    folder = args.folder.resolve()
    assert folder.parent == ROOT / "clusters"
    if args.action == "create":
        cluster_create(folder, args.stage, args.mode, args.storage)
    elif args.action == "node":
        node(folder)
    elif args.action == "worker":
        import torch.multiprocessing as mp

        i, tp, port, nccl, listen = args.params
        addr = (IPS[HOST] if tp == 2 else "127.0.0.1", listen)
        mp.spawn(worker, args=(folder, i, tp, port, nccl, addr), nprocs=tp)
    elif args.action == "ready":
        ready(folder)
    else:
        released()
        assert not list((folder / "running").glob("*.json"))
        save(folder / f"{HOST}-closing.json", {"close": True})
        for path in sorted(folder.glob(f"{HOST}-group*.json")):
            with Client(
                tuple(read(path)["endpoint"]), authkey=(folder / "auth").read_bytes()
            ) as conn:
                conn.send_bytes(b"close")
