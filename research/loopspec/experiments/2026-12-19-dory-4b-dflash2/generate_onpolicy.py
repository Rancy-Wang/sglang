"""Resume sharded full-depth Dory AR rollouts from frozen, disjoint prompt pools."""

import argparse
import json
import math
import os
import multiprocessing as mp
from concurrent.futures import (
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    as_completed,
    FIRST_COMPLETED,
    wait,
)
import time

from common import OVERRIDES, read, save, sha, provenance, tokenizer
from build_onpolicy_cache import (
    POOLS,
    TRAJECTORIES,
    QUOTAS,
    PARAMS,
    leak_index,
    pool,
    lines,
    quality,
)
from export_dory import protected, STAGE1_REPORT
from service import server, bench
from devices import lease


def shard(index, gpu, count):
    tok = tokenizer()
    leaks = leak_index()
    root = TRAJECTORIES / str(index)
    root.mkdir(parents=True, exist_ok=True)
    with lease(root / "lease"):
        if (root / "complete.json").is_file():
            assert read(root / "complete.json")["done"]
            return
        done = {}
        for f in sorted(root.glob("run-*/responses.jsonl")):
            for r in lines(f):
                assert r["prompt_id"] not in done
                done[r["prompt_id"]] = r["quality"]
        work = root / f"run-{time.time_ns()}"
        work.mkdir()
        batch = 16
        with (
            server(
                work / "http", gpu, "ar", bs=batch, capacity=114688, context=8192
            ) as (_, device),
            ThreadPoolExecutor(max_workers=batch) as clients,
            (work / "responses.jsonl").open("x") as out,
        ):
            port = read(work / "http/server.json")["info"]["port"]
            url = f"http://127.0.0.1:{port}"

            def generate(row):
                payload = dict(
                    rid=f"dory-{index}-{row['prompt_id']}",
                    input_ids=row["prompt_ids"],
                    sampling_params=PARAMS,
                    return_output_ids=True,
                )
                with bench.http(url, "/generate", payload) as resp:
                    data = json.load(resp)
                meta = data["meta_info"]
                ids = data["output_ids"]
                assert len(ids) == meta["completion_tokens"] and not meta.get(
                    "num_retractions", 0
                )
                record = dict(
                    row,
                    output_ids=ids,
                    finish=meta["finish_reason"]["type"],
                    uuid=device["uuid"],
                )
                record["quality"] = quality(record, tok, leaks)
                return record

            for split, quotas in QUOTAS.items():
                for d, n in quotas.items():
                    entries = [
                        r for i, r in enumerate(pool(split, d)) if i % count == index
                    ]
                    quota = math.ceil(n / count)
                    goal = min(len(entries), math.ceil(quota * 1.02))
                    valid = sum(done.get(r["prompt_id"]) == "ok" for r in entries)
                    jobs = iter(r for r in entries if r["prompt_id"] not in done)
                    pending = set()
                    while True:
                        while len(pending) < batch and valid + len(pending) < goal:
                            r = next(jobs, None)
                            if r is None:
                                break
                            pending.add(clients.submit(generate, r))
                        if not pending:
                            break
                        finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                        for fut in finished:
                            r = fut.result()
                            print(
                                json.dumps(r, ensure_ascii=False), file=out, flush=True
                            )
                            done[r["prompt_id"]] = r["quality"]
                            valid += int(r["quality"] == "ok")
                            if len(done) % 100 == 0:
                                print(
                                    index,
                                    split,
                                    d,
                                    valid,
                                    "/",
                                    goal,
                                    len(done),
                                    flush=True,
                                )
                    if valid < quota:
                        raise ValueError((index, split, d, valid, quota))
                    os.fsync(out.fileno())
        save(
            root / "complete.json", dict(done=True, rows=len(done), uuid=device["uuid"])
        )


def main(gpus):
    assert gpus and len(gpus) == len(set(gpus))
    protected()
    TRAJECTORIES.mkdir(exist_ok=True)
    settings = dict(
        source=provenance(),
        reserved=sha(POOLS / "reserved.json"),
        stage1=sha(STAGE1_REPORT),
        overrides=OVERRIDES,
        sampling=PARAMS,
        shards=len(gpus),
    )
    path = TRAJECTORIES / "contract.json"
    if path.exists():
        assert read(path) == settings
    else:
        save(path, settings)
    with ProcessPoolExecutor(
        max_workers=len(gpus), mp_context=mp.get_context("spawn")
    ) as workers:
        for job in as_completed(
            [workers.submit(shard, k, g, len(gpus)) for k, g in enumerate(gpus)]
        ):
            job.result()
    protected()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gpus", type=int, nargs="+", required=True)
    main(p.parse_args().gpus)
