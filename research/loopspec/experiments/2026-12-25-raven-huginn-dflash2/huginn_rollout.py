"""R32 target-only workers. Atomic NFS work claims allow late GPUs to join."""

import argparse
from collections import Counter
from concurrent.futures import (
    FIRST_COMPLETED,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    wait,
)
import json
import multiprocessing as mp
import random
import time

from common import OVERRIDES, TokenCache, read, save, sha, tokenizer
from huginn_prompts import (
    COUNTS,
    DATA,
    GPU0,
    HOST,
    LEGACY_SHA,
    OUT,
    POOL,
    SHARDS,
    SPEC,
    candidates,
    prepare,
    ready,
    render,
    split_for,
    verify_pool,
)
from raven_prompts import dump, leaks, lines
from raven_rollout import tail_loop

SAMPLING = dict(
    temperature=0.7,
    top_p=0.9,
    top_k=-1,
    max_new_tokens=1024,
    stop_token_ids=[65505, 65508],
    ignore_eos=False,
    no_stop_trim=True,
)
LIMIT = SAMPLING["max_new_tokens"]
CAPACITY = 19456
BATCH = 16


def quality(ids, finish, tok, index):
    assert 0 < len(ids) <= LIMIT and 0 <= min(ids) <= max(ids) < 65536
    stops = SPEC["stops"]
    assert not set(stops).intersection(ids[:-1])
    if finish == "stop":
        assert ids[-1] in stops
    else:
        assert finish == "length" and len(ids) == LIMIT and ids[-1] not in stops
    if 65516 in ids:
        return "mask"
    body = ids[:-1] if finish == "stop" else ids
    if len(body) < 32:
        return "short"
    if tail_loop(body):
        return "loop"
    text = tok.decode(ids, skip_special_tokens=True)
    if not text.strip():
        return "empty"
    return "eval" if index.matches(text) else "ok"


def contract(source):
    return dict(
        source=source,
        pool=verify_pool(source),
        overrides=OVERRIDES,
        sampling=SAMPLING,
        max_length=4096,
        shards=SHARDS,
        model=str(SPEC["target"]),
    )


def jobs():
    for part in SHARDS:
        if (OUT / f"{part}.json").exists():
            continue
        lock = OUT / f"{part}.claim"
        try:
            lock.mkdir()
        except FileExistsError:
            continue
        try:
            if not (OUT / f"{part}.json").exists():
                yield part
        finally:
            lock.rmdir()


def classify(r, accepted, tok, index):
    status = quality(r["output_ids"], r["finish"], tok, index)
    if status == "ok" and r["output_ids"] in accepted.get(r["id"], ()):
        return "duplicate"
    return status


def generate(part, folder, uuid, tok, index, clients, url):
    from service import bench

    def request(item, attempt):
        i, ids = item
        assert ids[0] == 65504 and 65516 not in ids and len(ids) + LIMIT <= 4096
        payload = dict(
            rid=f"h-{part}-{i}-{attempt}",
            input_ids=ids,
            sampling_params=SAMPLING,
            return_output_ids=True,
        )
        with bench.http(url, "/generate", payload) as response:
            obj = json.load(response)
        meta, out = obj["meta_info"], obj["output_ids"]
        assert meta["prompt_tokens"] == len(ids) and meta["completion_tokens"] == len(
            out
        )
        assert not meta.get("num_retractions", 0)
        finish = meta["finish_reason"]["type"]
        return dict(
            id=i,
            prompt_ids=ids,
            output_ids=out,
            finish=finish,
            attempt=attempt,
            uuid=uuid,
        )

    pool = POOL / f"{part}.jsonl"
    assert sha(pool) == read(POOL / "manifest.json")["files"][part]
    todo = []
    for r in lines(pool):
        ids = render(tok, r["text"])
        if len(ids) + LIMIT <= 4096:
            todo.append((r["id"], ids))
    quota = SHARDS[part]
    path = folder / f"{part}.jsonl"
    reasons, accepted = Counter(), {}
    limit = 2 if part.startswith("train-") else 1
    originals = todo
    with path.open("x") as stream:
        # One full pass over fresh prompts before trying a second sample.
        # Retry failed draws once before revisiting successful prompts.
        attempts = Counter()
        for turn in range(6):
            todo = [
                x
                for x in originals
                if len(accepted.get(x[0], [])) < min(limit, 1 + turn // 2)
            ]
            pending = {}
            pos = 0
            while pos < len(todo) or pending:
                while (
                    pos < len(todo)
                    and len(pending) < BATCH
                    and reasons["ok"] + len(pending) < quota
                ):
                    item = todo[pos]
                    if (
                        sum(len(p[1]) + LIMIT for p in pending.values())
                        + len(item[1])
                        + LIMIT
                        > CAPACITY - 256
                    ):
                        break
                    pending[clients.submit(request, item, attempts[item[0]])] = item
                    attempts[item[0]] += 1
                    pos += 1
                if not pending:
                    break
                for job in wait(pending, return_when=FIRST_COMPLETED).done:
                    pending.pop(job)
                    r = job.result()
                    r["quality"] = classify(r, accepted, tok, index)
                    dump(stream, r)
                    reasons[r["quality"]] += 1
                    if r["quality"] == "ok":
                        accepted.setdefault(r["id"], []).append(r["output_ids"])
                        if reasons["ok"] % 100 == 0:
                            print(HOST, uuid, part, len(accepted), reasons, flush=True)
            if reasons["ok"] == quota:
                break
        assert reasons["ok"] == quota, (part, reasons)
    save(
        OUT / f"{part}.json",
        dict(
            contract=sha(OUT / "contract.json"),
            uuid=uuid,
            host=HOST,
            file=str(path.relative_to(OUT)),
            sha256=sha(path),
            reasons=reasons,
            rows=quota,
            unique=len(accepted),
        ),
    )


def worker(gpu):
    from service import server
    from devices import inventory

    parts = jobs()
    first = next(parts, None)
    if first is None:
        return
    try:
        uuid = inventory(gpu)["uuid"]
        if HOST == "a10" and gpu == 0:
            assert uuid == GPU0
        folder = OUT / f"{HOST}-{gpu}-{time.time_ns()}"
        folder.mkdir()
        with (
            server(
                "huginn",
                folder / "ar",
                gpu,
                "ar",
                bs=BATCH,
                capacity=CAPACITY,
                context=4096,
                expected=uuid,
            ),
            ThreadPoolExecutor(BATCH) as clients,
        ):
            info = read(folder / "ar/server.json")["info"]
            url = f"http://127.0.0.1:{info['port']}"
            tok, index = tokenizer("huginn"), leaks()
            part = first
            while part:
                generate(part, folder, uuid, tok, index, clients, url)
                part = next(parts, None)
    finally:
        parts.close()


def rollout(gpus, join=False):
    source = ready()
    assert gpus and len(gpus) == len(set(gpus)) and set(gpus) <= set(range(8))
    if not join:
        assert HOST == "a10" and 0 not in gpus
        prepare()
        OUT.mkdir(parents=True, exist_ok=True)
        if not (OUT / "contract.json").exists():
            save(OUT / "contract.json", contract(source))
    assert read(OUT / "contract.json") == contract(source)
    if (OUT / "complete.json").exists():
        return
    with ProcessPoolExecutor(len(gpus), mp_context=mp.get_context("spawn")) as workers:
        list(workers.map(worker, gpus))
    if not join:
        # The last work units can be owned by a different host.
        deadline = time.monotonic() + 7200
        for part in SHARDS:
            while not (OUT / f"{part}.json").exists():
                if time.monotonic() >= deadline:
                    raise TimeoutError(part)
                time.sleep(5)
        save(
            OUT / "complete.json",
            dict(
                contract=sha(OUT / "contract.json"),
                shards={p: sha(OUT / f"{p}.json") for p in SHARDS},
            ),
        )
        print("Generated", COUNTS, flush=True)


def supervised_tokens(r):
    prompt, out = r["prompt_ids"], r["output_ids"]
    assert prompt[0] == 65504 and len(prompt) + len(out) <= 4096 and len(out) >= 32
    assert 65516 not in prompt and 65516 not in out
    return prompt + out, [0] * len(prompt) + [1] * len(out)


def build():
    import numpy as np
    from cache import Writer

    source = ready()
    assert HOST == "a10" and read(OUT / "contract.json") == contract(source)
    complete = read(OUT / "complete.json")
    assert complete["contract"] == sha(OUT / "contract.json")
    assert set(complete["shards"]) == set(SHARDS)
    # Independently replay exclusion, grouping, raw provenance and tokenization.
    originals = {p["id"]: p for p in candidates()}
    tok, index = tokenizer("huginn"), leaks()
    picked = {s: [] for s in COUNTS}
    groups = {s: set() for s in COUNTS}
    users, finishes, unique = set(), Counter(), Counter()
    for part, count in SHARDS.items():
        split = part.split("-")[0]
        pool = {}
        for p in lines(POOL / f"{part}.jsonl"):
            assert originals.pop(p["id"]) == p and split_for(p["family"]) == split
            assert p["key"] not in users
            users.add(p["key"])
            groups[split].add(p["family"])
            pool[p["id"]] = p
        proof = OUT / f"{part}.json"
        assert complete["shards"][part] == sha(proof)
        m = read(proof)
        path = OUT / m["file"]
        assert m["contract"] == complete["contract"] and sha(path) == m["sha256"]
        assert m["host"] in ("a10", "a11") and m["uuid"].startswith("GPU-")
        attempts, reasons, accepted = Counter(), Counter(), {}
        for r in lines(path):
            i = r["id"]
            assert r["uuid"] == m["uuid"] and attempts[i] == r["attempt"] < 6
            attempts[i] += 1
            assert render(tok, pool[i]["text"]) == r["prompt_ids"]
            assert len(r["prompt_ids"]) + LIMIT <= 4096
            status = classify(r, accepted, tok, index)
            assert status == r["quality"]
            reasons[status] += 1
            if status == "ok":
                draws = accepted.setdefault(i, [])
                assert len(draws) < (2 if split == "train" else 1)
                r["sample_id"] = i * 2 + len(draws)
                draws.append(r["output_ids"])
                picked[split].append(r)
                finishes[split + "/" + r["finish"]] += 1
        assert reasons == m["reasons"] and reasons["ok"] == count == m["rows"]
        assert len(accepted) == m["unique"]
        unique[split] += len(accepted)
    assert not originals and groups["val"].isdisjoint(groups["train"])
    assert {s: len(v) for s, v in picked.items()} == COUNTS
    tmp = DATA.with_name(f".{DATA.name}-{time.time_ns()}")
    w = Writer(
        tmp,
        vocab_size=65536,
        max_length=4096,
        mask_token_id=65516,
        tokenizer_sha=sha(SPEC["target"] / "tokenizer.json"),
    )
    for split, rows in picked.items():
        random.Random(42).shuffle(rows)
        for r in rows:
            w.add(split, r["sample_id"], *supervised_tokens(r))
    sizes = w.publish(
        model_key="huginn",
        stage=2,
        counts=COUNTS,
        finish=finishes,
        unique=unique,
        contract=complete["contract"],
        rollout=sha(OUT / "complete.json"),
        legacy=LEGACY_SHA,
        shared_users=0,
        stage1_overlap=0,
        eval_hits=0,
    )
    for split, rows in picked.items():
        c = TokenCache(tmp, split)
        for (pos, n, i), r in zip(c.index, rows, strict=True):
            tokens, mask = supervised_tokens(r)
            sl = slice(pos, pos + n)
            assert i == r["sample_id"] and np.array_equal(c.tokens[sl], tokens)
            assert np.array_equal(c.mask[sl], mask)
    assert not DATA.exists() and not DATA.is_symlink()
    tmp.rename(DATA)
    print("Cache", sizes, finishes, sha(DATA / "manifest.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["prepare", "rollout", "join", "build"])
    p.add_argument("--gpus", type=int, nargs="+")
    args = p.parse_args()
    if args.phase == "prepare":
        prepare()
    elif args.phase == "build":
        build()
    else:
        rollout(args.gpus, args.phase == "join")
