"""A10-only paired Raven prompt probe and resumable, disjoint AR rollout."""

import argparse
from collections import Counter
from concurrent.futures import (
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    FIRST_COMPLETED,
    wait,
)
from contextlib import contextmanager
import json
import multiprocessing as mp
import os
import socket
import time

from common import (
    OVERRIDES,
    ROOT,
    hashes,
    provenance,
    read,
    require_environment,
    save,
    sha,
    tokenizer,
)
from raven_prompts import (
    LEGACY,
    OUT,
    POOL,
    PROBE,
    QUOTAS,
    S1,
    S1_SHA,
    SPEC,
    dump,
    leaks,
    lines,
    prepare,
    render,
)

BATCH = 48
SAMPLING = dict(
    temperature=0.7,
    top_p=0.9,
    top_k=-1,
    max_new_tokens=1024,
    stop_token_ids=[128001, 128009],
    ignore_eos=False,
    no_stop_trim=True,
)
STYLES = ("raw", "chat")
REPORT = OUT / "probe.json"
GATE = ROOT / "evidence/gate-target-raven/gate-target.json"


def tail_loop(ids):
    tail = ids[-256:]
    for n in range(1, 33):
        repeats = max(8, (63 + n) // n)
        if len(tail) >= repeats * n and tail[-repeats * n :] == tail[-n:] * repeats:
            return True
    return False


def quality(ids, finish, tok, index):
    # Refuse accidental Huginn EOS, internal stops, truncation pretending to be EOS.
    stops = SPEC["stops"]
    assert ids and 0 <= min(ids) and max(ids) < SPEC["vocab_size"]
    assert not set(stops).intersection(ids[:-1])
    if finish == "stop":
        assert ids[-1] in stops
    else:
        assert (
            finish == "length"
            and ids[-1] not in stops
            and len(ids) == SAMPLING["max_new_tokens"]
        )
    if SPEC["mask_token_id"] in ids:
        return "mask"
    if len(ids) < 32:
        return "short"
    if tail_loop(ids[:-1] if finish == "stop" else ids):
        return "loop"
    text = tok.decode(ids, skip_special_tokens=True)
    if not text.strip():
        return "empty"
    if index.matches(text):
        return "eval"
    return "ok"


def choose(records):
    by_style = {}
    users = {}
    for style in STYLES:
        rows = [r for r in records if r["style"] == style]
        assert Counter(r["domain"] for r in rows) == PROBE
        users[style] = {r["id"] for r in rows}
        assert len(users[style]) == len(rows) == 200
        valid = [r for r in rows if r["quality"] == "ok"]
        by_style[style] = dict(
            total=len(rows),
            valid=len(valid),
            clean_stops=sum(r["finish"] == "stop" for r in valid),
            stopped=sum(r["finish"] == "stop" for r in rows),
            truncated=sum(r["finish"] == "length" for r in rows),
            stops=dict(
                Counter(str(r["output_ids"][-1]) for r in rows if r["finish"] == "stop")
            ),
            reasons=dict(Counter(r["quality"] for r in rows)),
            tokens=sum(len(r["output_ids"]) for r in rows),
            valid_by_domain=dict(Counter(r["domain"] for r in valid)),
        )
    assert users["raw"] == users["chat"]

    def score(style):
        v = by_style[style]
        return (
            v["clean_stops"],
            v["valid"],
            -v["reasons"].get("loop", 0),
            -v["truncated"],
        )

    return max(STYLES, key=score), by_style


def assert_ready():
    if not __debug__ or socket.gethostname().split(".")[0] != "a10":
        raise RuntimeError("Requires A10 with assertions enabled")
    require_environment()
    assert sha(S1) == S1_SHA and hashes(SPEC["stage1_export"]) == read(S1)["published"]
    assert SAMPLING["stop_token_ids"] == SPEC["stops"] and read(GATE)["passed"]


@contextmanager
def generator(folder, gpu, expected):
    from service import server, bench

    tok = tokenizer("raven")
    index = leaks()
    with server(
        "raven",
        folder,
        gpu,
        "ar",
        bs=BATCH,
        capacity=114688,
        context=4096,
        expected=expected,
    ) as (_, dev):
        info = read(folder / "server.json")["info"]
        url = f"http://127.0.0.1:{info['port']}"

        def request(r, style):
            ids = render(tok, r["messages"], style)
            assert (
                ids[0] == 128000
                and 1 <= len(ids) <= 1280
                and SPEC["mask_token_id"] not in ids
            )
            payload = dict(
                rid=f"raven-{style}-{r['id']}",
                input_ids=ids,
                sampling_params=SAMPLING,
                return_output_ids=True,
            )
            with bench.http(url, "/generate", payload) as response:
                obj = json.load(response)
            meta = obj["meta_info"]
            out = obj["output_ids"]
            assert meta["prompt_tokens"] == len(ids) and meta[
                "completion_tokens"
            ] == len(out)
            assert not meta.get("num_retractions", 0)
            finish = meta["finish_reason"]["type"]
            return dict(
                id=r["id"],
                domain=r["domain"],
                style=style,
                prompt_ids=ids,
                output_ids=out,
                finish=finish,
                quality=quality(out, finish, tok, index),
                uuid=dev["uuid"],
            )

        yield request


def probe():
    assert_ready()
    probe_ids = read(POOL / "probe.json")
    tasks = [
        (row, s)
        for j, row in enumerate(probe_ids)
        for s in STYLES[:: (-1 if j % 2 else 1)]
    ]
    folder = OUT / f"probe-{time.time_ns()}"
    folder.mkdir(parents=True)
    path = folder / "responses.jsonl"
    uuid = read(GATE)["uuid"]
    counts = Counter()
    with (
        generator(folder / "http", 0, uuid) as request,
        ThreadPoolExecutor(BATCH) as clients,
        path.open("x") as stream,
    ):
        pending = {clients.submit(request, *t) for t in tasks}
        while pending:
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            for job in finished:
                record = job.result()
                dump(stream, record)
                counts[record["style"], record["finish"], record["quality"]] += 1
            if len(pending) // 25 != (len(pending) + len(finished)) // 25:
                print("probe", 400 - len(pending), counts, flush=True)
    best, details = choose(list(lines(path)))
    print("probe results", best, details, flush=True)
    save(
        REPORT,
        dict(
            source=provenance(),
            uuid=uuid,
            probe=sha(POOL / "probe.json"),
            responses=str(path),
            sha256=sha(path),
            style=best,
            stats=details,
            sampling=SAMPLING,
            overrides=OVERRIDES,
        ),
    )


def selected():
    from pathlib import Path

    report = read(REPORT)
    assert report["source"] == provenance() and report["uuid"] == read(GATE)["uuid"]
    path = Path(report["responses"])
    assert sha(path) == report["sha256"] and report["probe"] == sha(POOL / "probe.json")
    assert report["sampling"] == SAMPLING and report["overrides"] == OVERRIDES
    best, details = choose(list(lines(path)))
    assert best == report["style"] and details == report["stats"]
    if min(details[best]["valid_by_domain"].get(d, 0) for d in PROBE) < 30:
        raise ValueError(("Insufficient clean generations in probe", details))
    manifest = read(POOL / "manifest.json")
    assert manifest["passed"] and manifest["probe"] == report["probe"]
    assert manifest["legacy"] == sha(LEGACY / "manifest.json")
    assert all(sha(POOL / f) == h for f, h in manifest["files"].items())
    return best


def quota(total, i, n):
    return len(range(i, total, n))


def buckets(split, d):
    return POOL / f"{split}-{d}.jsonl"


def saved(root):
    return sorted(root.glob("part-*/responses.jsonl"))


def shard(i, gpu, uuid, n, style):
    from service import supervised  # noqa: F401
    from devices import lease

    root = OUT / f"shard-{i}"
    root.mkdir(exist_ok=True)
    with lease(root / "working"):
        if (root / "complete.json").exists():
            assert read(root / "complete.json")["files"] == {
                str(p.relative_to(root)): sha(p) for p in saved(root)
            }
            return
        previous = {}
        for path in saved(root):
            for row in lines(path):
                assert row["id"] not in previous
                previous[row["id"]] = row["quality"]
        folder = root / f"part-{time.time_ns()}"
        folder.mkdir()
        count, tokens, start = 0, 0, time.monotonic()
        with (
            generator(folder / "http", gpu, uuid) as request,
            ThreadPoolExecutor(BATCH) as clients,
            (folder / "responses.jsonl").open("x") as stream,
        ):
            for split, domains in QUOTAS.items():
                for d, total in domains.items():
                    goal = quota(total, i, n)
                    rows = [
                        r for k, r in enumerate(lines(buckets(split, d))) if k % n == i
                    ]
                    good = sum(previous.get(r["id"]) == "ok" for r in rows)
                    todo = iter(r for r in rows if r["id"] not in previous)
                    pending = set()
                    while True:
                        while len(pending) < min(BATCH, goal - good):
                            r = next(todo, None)
                            if r is None:
                                break
                            pending.add(clients.submit(request, r, style))
                        if not pending:
                            break
                        completed, pending = wait(pending, return_when=FIRST_COMPLETED)
                        for job in completed:
                            rec = dict(job.result(), split=split)
                            dump(stream, rec)
                            good += int(rec["quality"] == "ok")
                            count += 1
                            tokens += len(rec["output_ids"])
                            if count in (1, 8, 32) or count % 100 == 0 or good == goal:
                                print(
                                    "shard",
                                    i,
                                    split,
                                    d,
                                    good,
                                    "/",
                                    goal,
                                    "attempts",
                                    count,
                                    "tok/s",
                                    round(tokens / (time.monotonic() - start), 2),
                                    flush=True,
                                )
                    assert good == goal, (split, d, i, good, goal)
                    os.fsync(stream.fileno())
        save(
            root / "complete.json",
            dict(
                done=True,
                uuid=uuid,
                files={str(p.relative_to(root)): sha(p) for p in saved(root)},
            ),
        )


def rollout():
    from service import supervised  # noqa: F401
    from devices import inventory

    assert_ready()
    style = selected()
    contract = OUT / "contract.json"
    available = {}
    for g in range(8):
        try:
            available[g] = inventory(g)["uuid"]
        except BlockingIOError as exc:
            print("skipping occupied GPU", g, str(exc), flush=True)
    assert available
    cards = read(contract)["gpus"] if contract.exists() else list(available)
    assert all(g in available for g in cards)
    plan = dict(
        source=provenance(),
        stage1=S1_SHA,
        pool=sha(POOL / "manifest.json"),
        probe=sha(REPORT),
        gpus=cards,
        uuids=[available[g] for g in cards],
        style=style,
        sampling=SAMPLING,
        overrides=OVERRIDES,
    )
    if contract.exists():
        assert read(contract) == plan
    else:
        save(contract, plan)
    print("starting", plan, flush=True)
    with ProcessPoolExecutor(len(cards), mp_context=mp.get_context("spawn")) as pool:
        jobs = [
            pool.submit(shard, i, g, available[g], len(cards), style)
            for i, g in enumerate(cards)
        ]
        for job in jobs:
            job.result()
    assert provenance() == plan["source"]
    save(
        OUT / "complete.json",
        dict(
            contract=sha(contract),
            shards=[sha(OUT / f"shard-{i}/complete.json") for i in range(len(cards))],
        ),
    )
    print("Rollout complete", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("prepare-probe", "probe", "rollout"))
    args = p.parse_args()
    assert_ready()
    if args.phase == "prepare-probe":
        with ProcessPoolExecutor(1, mp_context=mp.get_context("spawn")) as executor:
            jobs = []
            prepare(lambda: jobs.append(executor.submit(probe)))
            jobs[0].result()
    elif args.phase == "probe":
        assert not REPORT.exists()
        probe()
    else:
        rollout()


if __name__ == "__main__":
    main()
