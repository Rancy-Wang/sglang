"""Generate only from frozen Dory prompts. Audit both splits before publication."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import (
    FIRST_COMPLETED,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    wait,
)
from contextlib import ExitStack
import itertools
import json
import multiprocessing
import os
import random
import time

from build_onpolicy_cache import QUOTAS, has_tail_repetition, leak_index, pool, quality
from cache import Writer, verify
from common import (
    MASK,
    OVERRIDES,
    ROOT,
    STOPS,
    TokenCache,
    prompt,
    read,
    save,
    sha,
    tokenizer,
)
from recipe import DATA, LEGACY, OUT_DIR, POOLS, V1, protected, sources

RAW = ROOT / "trajectories"
PROBE = OUT_DIR / "probe8192"
MODES = {
    "greedy_t0": dict(temperature=0.0, top_k=1, top_p=1.0),
    "sample_t06_p09": dict(temperature=0.6, top_k=-1, top_p=0.9),
}


def choose(report):
    greedy, sample = [report[k]["overall"] for k in MODES]
    if greedy["strict_ok_rate"] >= 0.7 and greedy["tail_rep_rate"] <= 0.05:
        return "greedy_t0"
    if (
        sample["strict_ok_rate"] > greedy["strict_ok_rate"]
        and sample["tail_rep_rate"] <= greedy["tail_rep_rate"]
        and sample["trunc_4096_rate"] < greedy["trunc_4096_rate"]
    ):
        return "sample_t06_p09"
    return None


def params(mode, ids):
    return dict(
        MODES[mode],
        max_new_tokens=8191 - len(ids),
        stop_token_ids=STOPS,
        ignore_eos=False,
        no_stop_trim=True,
    )


def strict(row, tok, leaks):
    y = row["output_ids"]
    if row["finish"] != "stop":
        return "truncated" if row["finish"] == "length" else "invalid_finish"
    status = quality(row, tok, leaks)
    if status != "ok":
        return status
    if has_tail_repetition(y[:-1]) or has_tail_repetition(y[: y.index(13)]):
        return "tail_loop"
    if any(leaks.matches(m["content"]) for m in row["messages"]):
        return "prompt_leak"
    return "ok"


def records(path):
    with path.open("rb") as f:
        while True:
            offset = f.tell()
            line = f.readline()
            if not line.endswith(b"\n"):
                return
            yield offset, json.loads(line)


def frozen(split, domain, index, probe):
    rows = pool(split, domain, POOLS)
    return itertools.islice(rows, index, 50 if probe else None, 8)


def worker(index, base, modes, probe):
    from service import server, bench
    from devices import lease

    root = base / str(index)
    root.mkdir(exist_ok=True)
    marker = root / "complete.json"
    with lease(root / "lease"):
        if marker.exists():
            return read(marker)
        tok, leaks = tokenizer(), leak_index()
        done = {}
        for f in sorted(root.glob("run-*/responses.jsonl")):
            for _, r in records(f):
                key = r["mode"], r["prompt_id"]
                assert key not in done
                done[key] = r["quality"]
        work = root / f"run-{time.time_ns()}"
        work.mkdir()
        with (
            server(
                work / "http", index, "ar", bs=16, capacity=131072, context=8192
            ) as (_, device),
            ThreadPoolExecutor(max_workers=16) as clients,
            (work / "responses.jsonl").open("x") as out,
        ):
            url = "http://127.0.0.1:" + str(
                read(work / "http/server.json")["info"]["port"]
            )

            def generate(row):
                p = params(mode, row["prompt_ids"])
                body = dict(
                    input_ids=row["prompt_ids"],
                    return_output_ids=True,
                    sampling_params=p,
                    rid=f"v2-{mode}-{index}-{row['prompt_id']}",
                )
                with bench.http(url, "/generate", body) as resp:
                    data = json.load(resp)
                meta = data["meta_info"]
                ids = data["output_ids"]
                assert len(ids) == meta["completion_tokens"] and not meta.get(
                    "num_retractions", 0
                )
                record = dict(
                    row,
                    mode=mode,
                    output_ids=ids,
                    finish=meta["finish_reason"]["type"],
                    sampling=p,
                    uuid=device["uuid"],
                )
                record["quality"] = strict(record, tok, leaks)
                return record

            def collect(rows, goal, label):
                valid = sum(done.get((mode, r["prompt_id"])) == "ok" for r in rows)
                jobs = iter(r for r in rows if (mode, r["prompt_id"]) not in done)
                pending = set()
                while True:
                    while len(pending) < 16 and valid + len(pending) < goal:
                        r = next(jobs, None)
                        if r is None:
                            break
                        pending.add(clients.submit(generate, r))
                    if not pending:
                        break
                    finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for task in finished:
                        r = task.result()
                        print(
                            json.dumps(r, ensure_ascii=False, separators=(",", ":")),
                            file=out,
                            flush=True,
                        )
                        done[mode, r["prompt_id"]] = r["quality"]
                        valid += int(r["quality"] == "ok")
                        if len(done) % 50 == 0:
                            print(
                                time.time(),
                                index,
                                label,
                                valid,
                                goal,
                                len(done),
                                flush=True,
                            )
                os.fsync(out.fileno())
                print("finished", index, label, valid, goal, len(done), flush=True)

            for mode in modes:
                if probe:
                    rows = [
                        r
                        for d in QUOTAS["train"]
                        for r in frozen("train", d, index, True)
                    ]
                    collect(rows, len(rows), mode)
                    continue
                for split, targets in QUOTAS.items():
                    for d, n in targets.items():
                        assert n % 8 == 0
                        collect(
                            list(frozen(split, d, index, False)), n // 8, f"{split}/{d}"
                        )
        result = dict(rows=len(done), uuid=device["uuid"])
        save(marker, result)
        return result


def probe_summary():
    summary = {}
    for mode in MODES:
        rows = [
            r
            for f in PROBE.glob("*/run-*/responses.jsonl")
            for _, r in records(f)
            if r["mode"] == mode
        ]
        assert len(rows) == len({r["prompt_id"] for r in rows}) == 200

        def stats(sub):
            n = len(sub)
            return dict(
                n=n,
                mean_len=sum(len(r["output_ids"]) for r in sub) / n,
                strict_ok_rate=sum(r["quality"] == "ok" for r in sub) / n,
                tail_rep_rate=sum(has_tail_repetition(r["output_ids"]) for r in sub)
                / n,
                close_think_rate=sum(13 in r["output_ids"] for r in sub) / n,
                trunc_rate=sum(r["finish"] == "length" for r in sub) / n,
            )

        summary[mode] = dict(
            overall=stats(rows),
            by_domain={
                d: stats([r for r in rows if r["domain"] == d]) for d in QUOTAS["train"]
            },
        )
    save(PROBE / "summary.json", summary)
    print(summary, flush=True)


def phase0(q8):
    proof = {}
    for name in ["verify-audit", "gen-probe", "eval-topp"]:
        assert int((ROOT / "logs" / f"{name}.rc").read_text()) == 0
        f = OUT_DIR / f"{name}.json"
        assert read(f)["host"] == "a10"
        proof[name] = sha(f)
    assert (OUT_DIR / q8).parent == OUT_DIR
    assert read(OUT_DIR / q8 / "exit.json")["rc"] == 0
    checks = read(OUT_DIR / q8 / "result.json")
    assert len(checks) == 2 and all(r["verify_q8"]["ok"] for r in checks.values())
    for r in checks.values():
        assert r["verify_q8"]["logits"]["argmax"] == r["prefill_full"]["argmax"]
    proof["q8"] = sha(OUT_DIR / q8 / "result.json")
    return proof


def selected():
    report = read(OUT_DIR / "gen-probe.json")["results"]
    assert all(report[k]["overall"]["n"] == 200 for k in MODES)
    mode = choose(report)
    if mode:
        return mode
    long = read(PROBE / "summary.json")
    for r in long.values():
        v = r["overall"]
        v["trunc_4096_rate"] = v["trunc_rate"]
    mode = choose(long)
    if not mode:
        raise ValueError("Neither generation setting qualified")
    return mode


def audit_data():
    from formal import audit

    # Recheck the common frozen catalogue, including every group's user hashes,
    # both historical caches and their validation partitions.
    old = audit(2, POOLS, LEGACY, V1)
    meta = read(DATA / "manifest.json")["metadata"]
    assert old["frozen"] == meta["reservations"] == meta["contract"]["reserved"]
    assert meta["contract"]["modes"] == [selected()] and not meta["prefill_supervised"]
    assert not meta["smoke"]
    for f, h in meta["files"].items():
        assert sha(f) == h
    sizes = verify(DATA)
    counts = Counter()
    for split, quotas in QUOTAS.items():
        data = TokenCache(DATA, split)
        lookup = {int(k): i for i, k in enumerate(data.index[:, 2])}
        assert len(lookup) == len(data) == sum(quotas.values())
        for d, n in quotas.items():
            for r in pool(split, d, POOLS):
                i = lookup.pop(r["prompt_id"], None)
                if i is None:
                    continue
                start, length, _ = map(int, data.index[i])
                x = r["prompt_ids"]
                ids = data.tokens[start : start + length].tolist()
                y = ids[len(x) :]
                assert (
                    ids[: len(x)] == x
                    and 13 in y
                    and y[-1] in STOPS
                    and MASK not in ids
                )
                assert data.mask[start : start + length].tolist() == [0] * len(x) + [
                    1
                ] * len(y)
                counts[f"{split}/{d}"] += 1
            assert counts[f"{split}/{d}"] == n
        assert not lookup
    return dict(
        historical=old,
        v2=sizes,
        selected=counts,
        manifest=sha(DATA / "manifest.json"),
        heldout_users_in_training=0,
        heldout_groups_in_training=0,
    )


def build():
    contract = read(RAW / "contract.json")
    mode = selected()
    assert contract["reserved"] == sha(POOLS / "reserved.json") and contract[
        "modes"
    ] == [mode]
    tok, leaks = tokenizer(), leak_index()
    counts, files, candidates = Counter(), {}, defaultdict(list)
    for index in range(8):
        ledger = {
            r["prompt_id"]: r
            for s in QUOTAS
            for d in QUOTAS[s]
            for r in frozen(s, d, index, False)
        }
        folder = RAW / str(index)
        complete = read(folder / "complete.json")
        total = 0
        for f in sorted(folder.glob("run-*/responses.jsonl")):
            files[str(f)] = sha(f)
            for pos, r in records(f):
                k = r["prompt_id"]
                gold = ledger.pop(k)
                assert all(r[a] == v for a, v in gold.items()) and r["mode"] == mode
                assert r["prompt_ids"] == prompt(tok, r["messages"])
                assert r["sampling"] == params(mode, r["prompt_ids"])
                assert len(r["output_ids"]) <= r["sampling"]["max_new_tokens"]
                status = strict(r, tok, leaks)
                assert r["quality"] == status
                key = r["split"], r["domain"]
                counts["/".join((*key, status))] += 1
                total += 1
                if status == "ok":
                    candidates[key].append((k, f, pos))
        assert total == complete["rows"]
        print("audited", index, total, counts, flush=True)
    rng = random.Random(20261223)
    assert all(
        len(candidates[s, d]) >= n for s in QUOTAS for d, n in QUOTAS[s].items()
    ), counts
    w = Writer(DATA)
    with ExitStack() as stack:
        handles = {}
        for s in QUOTAS:
            rows = [
                v
                for d, n in QUOTAS[s].items()
                for v in rng.sample(sorted(candidates[s, d]), n)
            ]
            rng.shuffle(rows)
            for k, f, pos in rows:
                if f not in handles:
                    handles[f] = stack.enter_context(f.open("rb"))
                handles[f].seek(pos)
                r = json.loads(handles[f].readline())
                assert r["prompt_id"] == k and r["quality"] == "ok"
                x, y = r["prompt_ids"], r["output_ids"]
                w.add(s, k, x + y, [0] * len(x) + [1] * len(y))
    w.publish(
        contract=contract,
        counts=counts,
        files=files,
        reservations=contract["reserved"],
        prefill_supervised=False,
        smoke=False,
    )
    return counts


def main(action, q8):
    source = sources()
    gates = phase0(q8)
    check = protected()
    if action in ("probe", "generate"):
        probe = action == "probe"
        base = PROBE if probe else RAW
        base.mkdir(exist_ok=True)
        modes = list(MODES) if probe else [selected()]
        contract = dict(
            source=source,
            overrides=OVERRIDES,
            modes=modes,
            params=MODES,
            context=8192,
            max_total=8191,
            stops=STOPS,
            phase0=gates,
            inputs=check,
            reserved=sha(POOLS / "reserved.json"),
            shards=8,
        )
        path = base / "contract.json"
        if path.exists():
            assert read(path) == contract
        else:
            save(path, contract)
        print(contract, flush=True)
        with ProcessPoolExecutor(
            8, mp_context=multiprocessing.get_context("spawn")
        ) as workers:
            jobs = [workers.submit(worker, i, base, modes, probe) for i in range(8)]
            devices = [job.result()["uuid"] for job in jobs]
        assert len(set(devices)) == 8
        if probe:
            probe_summary()
        assert check == protected()
    if action in ("cache", "audit"):
        if action == "cache":
            build()
        report = audit_data()
        assert check == protected()
        save(ROOT / "evidence/data-audit.json", report)
        print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["probe", "generate", "cache", "audit"])
    parser.add_argument("--q8", required=True)
    a = parser.parse_args()
    main(a.action, a.q8)
