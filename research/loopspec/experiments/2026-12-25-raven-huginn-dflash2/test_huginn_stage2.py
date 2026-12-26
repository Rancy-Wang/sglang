"""CPU contracts for the last Huginn candidate. No model or SSH needed."""

from concurrent.futures import ThreadPoolExecutor
import io
import json
import os
import sys
from types import SimpleNamespace

import pytest

os.environ.setdefault("D2_ROOT", "/tmp/rh-dflash2-cpu-test")
import huginn_eval as evaluation  # noqa: E402
import huginn_prompts as prompts  # noqa: E402
import huginn_rollout as rollout  # noqa: E402
import huginn_stage2 as stage  # noqa: E402
from common import read, save, sha  # noqa: E402
from prepare_data import BenchmarkLeakIndex  # noqa: E402
from train_anneal import local_slice, windows  # noqa: E402


def test_coverage():
    for split, n in prompts.COUNTS.items():
        assert (
            sum(v for k, v in prompts.SHARDS.items() if k.startswith(split + "-")) == n
        )
    assert prompts.family_id({"id": "xx_ab_0"}) == prompts.family_id({"id": "xx_ab_12"})
    assert prompts.SPEC["stops"] == rollout.SAMPLING["stop_token_ids"] == [65505, 65508]
    assert rollout.LIMIT == 1024 and rollout.SAMPLING["temperature"] == 0.7
    assert rollout.SAMPLING["top_p"] == 0.9 and not rollout.SAMPLING["ignore_eos"]
    order = list(range(100000))
    for world in (8, 16):
        sched = windows(len(order), world, 1, 64 // world)
        assert len(sched) * 3 == 4689 and len(sched[-1]) * world == 32
        assert [
            j
            for w in sched
            for b in w
            for i in range(world)
            for j in local_slice(order, b, i, world, 1)
        ] == order


def test_generation_quality():
    tok = SimpleNamespace(decode=lambda *_args, **_kwargs: "output")
    idx = BenchmarkLeakIndex(["held out"])
    ids = list(range(32))
    for stop in (65505, 65508):
        assert rollout.quality(ids + [stop], "stop", tok, idx) == "ok"
    assert rollout.quality(ids + [65516, 65505], "stop", tok, idx) == "mask"
    assert rollout.quality([7] * 1024, "length", tok, idx) == "loop"
    assert rollout.quality(list(range(1024)), "length", tok, idx) == "ok"
    assert (
        rollout.quality(ids + [65505], "stop", tok, BenchmarkLeakIndex(["Output"]))
        == "eval"
    )
    for out, why in [
        (ids + [7], "stop"),
        (ids + [65508], "length"),
        (ids + [65505, 65508], "stop"),
    ]:
        with pytest.raises(AssertionError):
            rollout.quality(out, why, tok, idx)
    item = dict(prompt_ids=[65504] * 3072, output_ids=list(range(1024)))
    tokens, mask = rollout.supervised_tokens(item)
    assert len(tokens) == 4096 and mask == [0] * 3072 + [1] * 1024
    with pytest.raises(AssertionError):
        rollout.supervised_tokens(dict(item, prompt_ids=item["prompt_ids"] + [0]))


def test_claim_and_release(tmp_path, monkeypatch):
    monkeypatch.setattr(rollout, "OUT", tmp_path)
    monkeypatch.setattr(rollout, "SHARDS", {"val-000": 1, "train-000": 2})
    a, b = rollout.jobs(), rollout.jobs()
    assert next(a) == "val-000" and next(b) == "train-000"
    save(tmp_path / "val-000.json", {"rows": 1})
    a.close()
    b.close()
    assert list(rollout.jobs()) == ["train-000"]


def test_target_only_generate_build(tmp_path, monkeypatch):
    # Real claim files, HTTP shape, generation mask and cache round trip.
    from raven_prompts import dump, lines
    from cache import verify
    from common import TokenCache

    parts = {"val-000": 1, "train-000": 3}
    for name, value in dict(
        OUT=tmp_path,
        POOL=tmp_path,
        DATA=tmp_path / "data",
        HOST="a10",
        SHARDS=parts,
        COUNTS={"val": 1, "train": 3},
    ).items():
        monkeypatch.setattr(rollout, name, value)
    index = BenchmarkLeakIndex(["held out"])
    tok = SimpleNamespace(decode=lambda *_args, **_kwargs: "clean")
    monkeypatch.setattr(rollout, "ready", lambda: {})
    monkeypatch.setattr(rollout, "contract", lambda source: {"source": source})
    monkeypatch.setattr(rollout, "split_for", lambda family: family)
    monkeypatch.setattr(rollout, "render", lambda t, x: [65504, int(x), 65508, 65506])
    monkeypatch.setattr(rollout, "tokenizer", lambda k: tok)
    monkeypatch.setattr(rollout, "leaks", lambda: index)
    monkeypatch.setattr(rollout, "SPEC", dict(prompts.SPEC, target=tmp_path))
    save(tmp_path / "tokenizer.json", {})
    save(tmp_path / "contract.json", {"source": {}})
    rows = [
        dict(id=i, key=str(i), text=str(i), family="val" if i == 0 else "train")
        for i in range(3)
    ]
    monkeypatch.setattr(rollout, "candidates", lambda: iter(rows))

    def http(url, route, payload):
        assert route == "/generate" and payload["sampling_params"] == rollout.SAMPLING
        attempt = int(payload["rid"].split("-")[-1])
        out = list(range(32)) + [200 + attempt, 65505]
        meta = dict(
            prompt_tokens=4, completion_tokens=len(out), finish_reason={"type": "stop"}
        )
        return io.StringIO(json.dumps(dict(meta_info=meta, output_ids=out)))

    monkeypatch.setitem(
        sys.modules, "service", SimpleNamespace(bench=SimpleNamespace(http=http))
    )
    files = {}
    folder = tmp_path / "gpu"
    folder.mkdir()
    for part in parts:
        f = tmp_path / f"{part}.jsonl"
        with f.open("x") as stream:
            for r in rows:
                if part.startswith(r["family"]):
                    dump(stream, r)
        files[part] = sha(f)
    save(tmp_path / "manifest.json", dict(files=files))
    with ThreadPoolExecutor(2) as clients:
        for part in parts:
            rollout.generate(part, folder, "GPU-test", tok, index, clients, "local")
    save(
        tmp_path / "complete.json",
        dict(
            contract=sha(tmp_path / "contract.json"),
            shards={k: sha(tmp_path / f"{k}.json") for k in parts},
        ),
    )
    assert len(list(lines(folder / "train-000.jsonl"))) == 3
    rollout.build()
    assert verify(rollout.DATA)["train"]["rows"] == 3
    assert TokenCache(rollout.DATA, "train").manifest["metadata"]["unique"] == {
        "val": 1,
        "train": 2,
    }
    assert read(rollout.DATA / "manifest.json")["metadata"]["stage1_overlap"] == 0
    (folder / "train-000.jsonl").write_text("corrupt")
    with pytest.raises(AssertionError):
        rollout.build()


def test_ib_proof_and_aggregation(tmp_path):
    assert stage.ib_used("NCCL INFO Using network IB")
    assert not stage.ib_used("Using network Socket")
    assert not stage.ib_used("Using network IB\nUsing network Socket")
    assert stage.transport_failure("NCCL WARN NET/IB : error")
    assert not stage.transport_failure("AssertionError: Connection refused")
    assert not stage.transport_failure("CUDA out of memory")
    ids = [stage.GPU0] + [f"GPU-{i}" for i in range(1, 16)]
    for node in (0, 1):
        gpus = ids[8 * node : 8 * node + 8]
        save(
            tmp_path / f"exit-node{node}.json",
            dict(rc=0, uuids=gpus, peak_mib=dict.fromkeys(gpus, 4096)),
        )
    result = stage.aggregate(tmp_path)
    assert result["uuids"] == ids and len(result["peak_mib"]) == 16
    save(tmp_path / "exit-node1.json", read(tmp_path / "exit-node0.json"))
    with pytest.raises(AssertionError):
        stage.aggregate(tmp_path)


def test_paired_limits(monkeypatch):
    bank = {str(i): [str(i * 100 + j) for j in range(60)] for i in range(7)}
    monkeypatch.setattr(evaluation, "load_eval_texts", lambda: bank)
    monkeypatch.setattr(
        evaluation,
        "render",
        lambda tok, text: [65504] + [int(text)] * (2032 if int(text) % 3 == 0 else 18),
    )
    batches = evaluation.plan(None)
    assert batches == evaluation.plan(None) and list(batches) == [
        "1",
        "2",
        "4",
        "8",
        "16",
    ]
    for b, groups in batches.items():
        assert len(groups) == (56 if b == "1" else 8)
        for group in groups:
            assert len(group) == int(b)
            assert all(len(q["ids"]) + 2048 + 16 <= 4096 for q in group)


@pytest.mark.parametrize(
    "host,node,nodes", [("a10", 0, 2), ("a11", 1, 2), ("a11", 0, 1)]
)
def test_launcher_layout(tmp_path, monkeypatch, host, node, nodes):
    from contextlib import nullcontext
    import launch
    import psutil

    path = tmp_path / "smoke"
    suffix = f"-node{node}" if nodes == 2 else ""
    if node:
        save(path / "rendezvous.json", dict(port=32990))
    monkeypatch.setattr(launch, "ROOT", tmp_path)
    monkeypatch.setattr(
        launch,
        "socket",
        SimpleNamespace(
            gethostname=lambda: host,
            socket=lambda: nullcontext(
                SimpleNamespace(bind=lambda x: None, getsockname=lambda: ("x", 32990))
            ),
        ),
    )
    monkeypatch.setattr(launch, "lease", lambda _: nullcontext())
    monkeypatch.setattr(launch, "inventory", lambda i: dict(uuid=f"GPU-{host}-{i}"))
    monkeypatch.setattr(launch, "preflight", lambda _, i, port: launch.inventory(i))
    monkeypatch.setattr(psutil, "Process", lambda pid: None)

    def sync(f, d):
        save(f, d)
        if nodes == 2 and f.name.startswith("command"):
            peer = launch.HOSTS[1 - node]
            cmd = [
                f"--node-rank={1 - node}" if x.startswith("--node-rank=") else x
                for x in d["cmd"]
            ]
            save(
                path / f"command-node{1 - node}.json",
                dict(cmd=cmd, host=peer, uuids=[f"GPU-{peer}-{i}" for i in range(8)]),
            )

    monkeypatch.setattr(launch, "save", sync)

    def popen(cmd, env, **kwargs):
        if nodes == 2:
            assert all(env[k] == v for k, v in launch.IB.items())
        assert f"--nnodes={nodes}" in cmd and f"--node-rank={node}" in cmd
        assert int(cmd[cmd.index("--accumulation") + 1]) * 8 * nodes == 64
        return SimpleNamespace(pid=1, returncode=0, poll=lambda: 0)

    monkeypatch.setattr(
        launch, "subprocess", SimpleNamespace(Popen=popen, DEVNULL=None, STDOUT=None)
    )
    launch.training(
        "huginn",
        path,
        2,
        list(range(8)),
        tmp_path,
        1,
        256,
        ["--stop-after", 2],
        nodes=nodes,
    )
    for kind, ext in [
        ("command", "json"),
        ("gpu", "jsonl"),
        ("torchrun", "log"),
        ("exit", "json"),
    ]:
        assert (path / f"{kind}{suffix}.{ext}").exists()
    assert all((path / f"admit{suffix}-{i}").is_dir() for i in range(8))
