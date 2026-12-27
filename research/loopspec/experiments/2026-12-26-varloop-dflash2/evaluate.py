"""Native service probes, staged reload checks, and paired on-host evaluation."""

import argparse
import csv
import json
import random
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

from common import (
    BOS,
    DEPTHS,
    EXPORT,
    MAX_LEN,
    MINI,
    ROOT,
    STOPS,
    TARGET,
    VOCAB,
    hashes,
    provenance,
    read,
    save,
    serialize_prompt,
    tokenizer,
)
from service import HOST, MINI_TARGET, command, http, post, released, server, stream

METHODS = {"ar": None, "zero": MINI, "epoch1": EXPORT[1], "onpolicy": EXPORT[2]}
WIDTHS = (1, 2, 4, 8, 16)
LENGTH = 2048
BOUNDARIES = (1023, 1024, 1025, 2047, 2048, 2049)


def sampling(sample, limit, *, seed=None):
    opts = {
        "temperature": 1.0 if sample else 0.0,
        "top_p": 0.95 if sample else 1.0,
        "top_k": -1 if sample else 1,
        "max_new_tokens": limit,
        "stop_token_ids": STOPS,
        "ignore_eos": False,
        "no_stop_trim": True,
        "skip_special_tokens": False,
    }
    if sample:
        if seed is None:
            raise ValueError("Deterministic serving otherwise replays seed 42")
        opts["sampling_seed"] = seed
    return opts


def measure(url, prompts, params, draft):
    barrier = Barrier(len(prompts))

    def one(item):
        index, ids = item
        opts = params
        if params["temperature"]:
            opts = dict(params, sampling_seed=params["sampling_seed"] + index)
        barrier.wait(timeout=45)
        return stream(url, ids, opts)

    with ThreadPoolExecutor(len(prompts)) as pool:
        records = list(pool.map(one, enumerate(prompts)))
    verifies = accepted = slots = 0
    for row, ids in zip(records, prompts, strict=True):
        m = row["meta"]
        out = row["output_ids"]
        assert m["prompt_tokens"] == len(ids) and m["completion_tokens"] == len(out)
        assert (
            not set(out[:-1]).intersection(STOPS) and min(out) >= 0 and max(out) < VOCAB
        )
        if m["finish_reason"]["type"] == "stop":
            assert out[-1] in STOPS
        else:
            assert len(out) == params["max_new_tokens"]
        if draft and len(out) > 1:
            cycles = m["spec_verify_ct"]
            correct = m["spec_num_correct_drafts"]
            proposed = m["spec_num_proposed_drafts"]
            assert cycles > 0 and 0 <= correct <= proposed == 7 * cycles
            verifies += cycles
            accepted += correct
            slots += proposed
    start = min(r["sent"] for r in records)
    first = max(r["events"][0][0] for r in records)
    end = max(r["events"][-1][0] for r in records)
    # Synchronized batch window after the last TTFT, excluding all earlier emissions.
    tokens = sum(len(r["output_ids"]) for r in records)
    decoded = tokens - sum(
        max((n for t, n in r["events"] if t <= first), default=0) for r in records
    )
    return {
        "prompts": prompts,
        "sampling": params,
        "outputs": [r["output_ids"] for r in records],
        "stops": [r["meta"]["finish_reason"] for r in records],
        "ttft_s": first - start,
        "decode_s": end - first,
        "e2e_s": end - start,
        "tokens": tokens,
        "decoded": decoded,
        "cycles": verifies,
        "accepted": accepted,
        "slots": slots,
    }


def fixture(n):
    return [BOS] + [100 + (i % 991) for i in range(n - 1)]


def probe(url, depth, draft):
    records = []
    for n in (31, 1025, 2049):
        for sample in (False, True):
            opts = sampling(sample, 32, seed=n)
            row = post(url, fixture(n), opts)
            meta = row["meta_info"]
            assert 0 < len(row["output_ids"]) <= 32 and max(row["output_ids"]) < VOCAB
            if draft:
                assert meta["spec_verify_ct"] > 0
            records.append(
                {
                    "n": n,
                    "r": depth,
                    "params": opts,
                    "ids": row["output_ids"],
                    "finish": meta["finish_reason"],
                    "verify": meta.get("spec_verify_ct", 0),
                }
            )
    return records


def reload_model(folder, draft, stage, gpus, storage):
    devices = None
    evidence = []
    for r in (3,) if stage == 1 else DEPTHS:
        dest = folder / f"r{r}"
        with server(
            dest, gpus, r, draft=draft, storage=storage, expected=devices
        ) as url:
            devices = read(dest / "hardware.json")["uuids"]
            evidence += probe(url, r, True)
    report = {
        "passed": True,
        "source": provenance(),
        "devices": devices,
        "cases": evidence,
    }
    save(folder / "reload.json", report)
    return report


def flush(url):
    with http(url, "/flush_cache?timeout=30") as reply:
        assert reply.status == 200 and reply.read().startswith(b"Cache flushed.")


def share_prefix_check(url, dest):
    """Compare one cold input with the same input at two nonzero radix depths."""
    results = []
    for length in (0, 513, 961):
        flush(url)
        if length:
            post(url, fixture(length), sampling(False, 1))
        row = post(url, fixture(1023), sampling(False, 16))
        results.append(row)
        save(dest / f"prefix-{length}.json", row)
    hits = [r["meta_info"]["cached_tokens"] for r in results]
    assert hits[0] == 0 and 0 < hits[1] < hits[2] < 1023, hits
    for row in results[1:]:
        assert row["output_ids"] == results[0]["output_ids"]
        assert (
            row["meta_info"]["finish_reason"]
            == results[0]["meta_info"]["finish_reason"]
        )
    return hits


def boundary_rows(url, dest, draft):
    """Repeat the original ordered sequence first, then force each cold prefill."""
    rows = []
    for cold in (False, True):
        for n in BOUNDARIES:
            if cold:
                flush(url)
            for i in range(1 if cold else 2):
                v = post(url, fixture(n), sampling(False, 16))
                m = v["meta_info"]
                name = f"{n}-{'cold' if cold else i}"
                save(dest / f"{name}.json", v)
                ids = v["output_ids"]
                assert 0 < len(ids) <= 16 and 0 <= min(ids) <= max(ids) < VOCAB
                assert (len(ids) == 16 or ids[-1] in STOPS) and not set(
                    ids[:-1]
                ).intersection(STOPS)
                if draft:
                    assert m["spec_verify_ct"] > 0
                rows.append(
                    {
                        "name": name,
                        "ids": ids,
                        "finish": m["finish_reason"],
                        "cached": m["cached_tokens"],
                        "verify": m.get("spec_verify_ct", 0),
                    }
                )
    return rows


def boundary_diffs(ar, zero):
    """Never let two equally wrong cached results stand in for a cold reference."""
    failures = []
    for label, rows in (("ar", ar), ("zero", zero)):
        assert len(rows) == 3 * len(BOUNDARIES)
        keyed = {row["name"]: row for row in rows}
        for n in BOUNDARIES:
            ref = next(v for v in ar if v["name"] == f"{n}-cold")
            for tag in ("0", "1", "cold"):
                row = keyed[f"{n}-{tag}"]
                hit = row["cached"]
                if (
                    not 0 <= hit < n
                    or (tag == "cold" and hit)
                    or (tag == "1" and not hit)
                ):
                    failures.append([label, row["name"], "cache", hit])
                a, b = ref["ids"], row["ids"]
                if a != b or ref["finish"] != row["finish"]:
                    j = next(
                        (
                            i
                            for i, (x, y) in enumerate(zip(a, b, strict=False))
                            if x != y
                        ),
                        min(len(a), len(b)),
                    )
                    failures.append(
                        [
                            label,
                            row["name"],
                            j,
                            a[j : j + 1],
                            b[j : j + 1],
                            ref["finish"],
                            row["finish"],
                        ]
                    )
    return failures


def boundary(folder, gpus, storage):
    assert len(gpus) == 1 and storage == "bf16"
    folder.mkdir(parents=True, exist_ok=False)
    uuids = None
    results = {}
    for name in ("ar", "zero"):
        dest = folder / name
        with server(
            dest,
            gpus,
            3,
            expected=uuids,
            storage=storage,
            chunk=512,
            draft=METHODS[name],
        ) as url:
            uuids = read(dest / "hardware.json")["uuids"]
            results[name] = boundary_rows(url, dest, name == "zero")
    failures = boundary_diffs(**results)
    save(
        folder / "report.json",
        {
            "passed": not failures,
            "source": provenance(),
            "devices": uuids,
            "storage": storage,
            "results": results,
            "failures": failures,
        },
    )
    if failures:
        raise ValueError(f"Cold, cached or speculative mismatch: {failures}")


def native(folder, gpus, storage):
    """Compare chunk boundaries, prefix reuse, graph mode, depth, and explicit KV sharing."""
    expected = None
    reports = {}
    assert not folder.exists()
    for target, depths in ((TARGET, DEPTHS), (MINI_TARGET, (3,))):
        for r in depths:
            baseline = None
            for mode in (
                ("eager", "graph", "share") if target == TARGET else ("eager", "graph")
            ):
                key = f"{target.name}-r{r}-{mode}"
                dest = folder / key
                with server(
                    dest,
                    gpus,
                    r,
                    storage=storage,
                    expected=expected,
                    target=target,
                    share=mode == "share",
                    graph=mode != "eager",
                    chunk=512 if mode != "eager" else -1,
                    radix=mode != "eager",
                ) as url:
                    expected = read(dest / "hardware.json")["uuids"]
                    rows = probe(url, r, False)
                    greedy = [
                        (x["ids"], x["finish"])
                        for x in rows
                        if x["params"]["temperature"] == 0
                    ]
                    if mode == "eager":
                        baseline = greedy
                    for n in BOUNDARIES:
                        opts = sampling(False, 16)
                        a = post(url, fixture(n), opts)
                        b = post(url, fixture(n), opts)
                        save(dest / f"{n}.json", [a, b])
                        assert a["output_ids"] == b["output_ids"]
                        assert (
                            a["meta_info"]["finish_reason"]
                            == b["meta_info"]["finish_reason"]
                        )
                        if mode != "eager":
                            assert b["meta_info"]["cached_tokens"] > 0
                    with http(
                        url,
                        "/v1/chat/completions",
                        {
                            "model": str(target),
                            "messages": [
                                {
                                    "role": "user",
                                    "content": "Give the weather in Paris using the weather tool.",
                                }
                            ],
                            "reasoning_effort": "low",
                            "tools": [
                                {
                                    "type": "function",
                                    "function": {
                                        "name": "weather",
                                        "description": "Get weather",
                                        "parameters": {
                                            "type": "object",
                                            "properties": {"city": {"type": "string"}},
                                        },
                                    },
                                }
                            ],
                            "max_tokens": 64,
                            "temperature": 0,
                        },
                    ) as reply:
                        chat = json.load(reply)
                        assert chat["choices"][0]["message"]["role"] == "assistant"
                    reports[key] = {
                        "cases": rows,
                        "share_hits": share_prefix_check(url, dest)
                        if mode == "share"
                        else None,
                        "same_greedy": baseline == greedy,
                        "chat": chat["choices"][0],
                        "memory": command(
                            "nvidia-smi",
                            "--query-gpu=uuid,memory.used",
                            "--format=csv,noheader",
                        ),
                    }
                    save(dest / "check.json", reports[key])
                    # Sharing KV is a change of target semantics, not an AR speedup.
                    if mode == "graph" and baseline != greedy:
                        raise ValueError(f"AR graph/chunk disagreement: {key}")
    save(
        folder / "report.json",
        {
            "passed": True,
            "source": provenance(),
            "storage": storage,
            "checks": reports,
            "devices": expected,
        },
    )


def suite(tok):
    from prepare_data import load_eval_texts

    pools = load_eval_texts()
    rng = random.Random(20261226)
    for v in pools.values():
        rng.shuffle(v)
    selected = []
    while len(selected) < 128:
        for d, items in pools.items():
            while items:
                text = items.pop()
                if "<|" in text:
                    continue
                ids = serialize_prompt(tok, [{"role": "user", "content": text}])
                if len(ids) + LENGTH + 16 <= MAX_LEN:
                    selected.append({"dataset": d, "ids": ids})
                    break
            else:
                raise ValueError(f"Insufficient evaluation prompts for {d}")
    return selected[:128]


def parity(baseline, other):
    assert (
        baseline["prompts"] == other["prompts"]
        and baseline["sampling"] == other["sampling"]
    )
    diffs = []
    for i, (a, b) in enumerate(zip(baseline["outputs"], other["outputs"], strict=True)):
        if a != b or baseline["stops"][i] != other["stops"][i]:
            pos = next(
                (j for j, (x, y) in enumerate(zip(a, b, strict=False)) if x != y),
                min(len(a), len(b)),
            )
            diffs.append([i, pos, a[pos : pos + 1], b[pos : pos + 1]])
    return diffs


def summarize(base, rows):
    import numpy as np

    def vector(data, k):
        return np.array([x[k] for x in data], dtype=np.float64)

    samples = np.random.default_rng(20261226).integers(
        len(rows), size=(10000, len(rows))
    )
    assert len(base) == len(rows) > 1
    stats = {}
    for rate, t, secs in (
        ("decode", "decoded", "decode_s"),
        ("e2e", "tokens", "e2e_s"),
    ):

        def throughput(data, t=t, secs=secs):
            tokens, elapsed = vector(data, t), vector(data, secs)
            assert (elapsed > 0).all() and (tokens > 0).all()
            return tokens.sum() / elapsed.sum(), tokens[samples].sum(1) / elapsed[
                samples
            ].sum(1)

        ar, ar_samples = throughput(base)
        value, replicas = throughput(rows)
        low, high = np.quantile(replicas / ar_samples, [0.025, 0.975])
        stats.update(
            {
                rate + "_tok_s": value,
                rate + "_ratio": value / ar,
                rate + "_lo": low,
                rate + "_hi": high,
            }
        )
    cycles = sum(r["cycles"] for r in rows)
    accepted = sum(r["accepted"] for r in rows)
    stats.update(
        accept_rate=accepted / (7 * cycles) if cycles else None,
        accepted_draft_tokens=accepted / cycles if cycles else None,
        committed_per_verify=1 + accepted / cycles if cycles else None,
        mean_ttft=vector(rows, "ttft_s").mean(),
        mean_decode=vector(rows, "decode_s").mean(),
        mean_e2e=vector(rows, "e2e_s").mean(),
    )
    return stats


def distribution_seed(depth, method):
    # Disjoint streams for the two-sample test, including across depths.
    return 20261226 + 1024 * (depth * len(METHODS) + tuple(METHODS).index(method))


def distribution(url, first_seed):
    """Empirical joint first-two-token law, not seed-wise token equality."""
    plans = []
    for i in range(8):
        ids = fixture(32 + i)
        start = first_seed + 128 * i

        def draw(j, ids=ids, start=start):
            opts = sampling(True, 2, seed=start + j)
            return tuple(post(url, ids, opts)["output_ids"])

        with ThreadPoolExecutor(16) as pool:
            plans.append(list(pool.map(draw, range(128))))
    if all(len(set(group)) == 1 for group in plans):
        raise ValueError("All sampling groups replayed a single output")
    return plans


def randomization(a, b):
    def distance(x, y):
        ca, cb = Counter(x), Counter(y)
        return sum(abs(ca[k] - cb[k]) for k in ca.keys() | cb.keys()) / (2 * len(x))

    groups = [
        ([tuple(x) for x in l], [tuple(x) for x in r])
        for l, r in zip(a, b, strict=True)
    ]
    raw = sum(distance(l, r) for l, r in groups)
    rng = random.Random(42)
    extreme = 0
    for _ in range(999):
        stat = 0
        for l, r in groups:
            v = l + r
            rng.shuffle(v)
            stat += distance(v[: len(l)], v[len(l) :])
        extreme += stat >= raw
    return {"mean_tv": raw / len(groups), "p": (1 + extreme) / 1000}


def paired(folder, gpu, storage):
    assert HOST == "a10" and len(gpu) == 1
    for stage, path in EXPORT.items():
        report = read(ROOT / f"evidence/varloop-stage{stage}-export.json")
        assert report["reload"]["passed"] and hashes(path) == report["files"]
    source = provenance()
    items = suite(tokenizer())
    folder.mkdir(exist_ok=False, parents=True)
    save(folder / "suite.json", items)
    devices = None
    summary = []
    passed = True
    for r in DEPTHS:
        baseline = {}
        for name in METHODS if r == 3 else ("ar", "onpolicy"):
            dest = folder / f"r{r}-{name}"
            draft = METHODS[name]
            with server(
                dest,
                gpu,
                r,
                expected=devices,
                storage=storage,
                bs=16,
                draft=draft,
                radix=False,
            ) as url:
                devices = read(dest / "hardware.json")["uuids"]
                probe(url, r, bool(draft))
                first_seed = distribution_seed(r, name)
                save(
                    dest / "distribution-seeds.json",
                    {"first": first_seed, "shape": [8, 128]},
                )
                samples = distribution(url, first_seed)
                save(dest / "distribution.json", samples)
                if name == "ar":
                    ref_samples = samples
                consistency = (
                    randomization(ref_samples, samples)
                    if draft
                    else {"mean_tv": 0.0, "p": 1.0}
                )
                passed &= consistency["p"] > 0.05 / 5
                with (dest / "service.log").open(errors="replace") as log:
                    for sample in (False, True):
                        for width in WIDTHS:
                            # Pair methods at the same depth and width, with room
                            # for eight full batches and a separate warmup.
                            start = 30000000 + r * 10000 + width * 256
                            measure(
                                url,
                                [x["ids"] for x in items[:width]],
                                sampling(sample, 32, seed=start + 128),
                                draft,
                            )
                            log.seek(0, 2)
                            rows = []
                            for i in range(8):
                                prompts = [
                                    x["ids"] for x in items[i * width : (i + 1) * width]
                                ]
                                opts = sampling(sample, LENGTH, seed=start + i * width)
                                rows.append(measure(url, prompts, opts, draft))
                            key = f"B{width}-" + ("sampling" if sample else "greedy")
                            save(dest / f"{key}.json", rows)
                            graph = bool(
                                re.search(
                                    rf"Decode batch[^\n]*#running-req: {width},[^\n]*cuda graph: True",
                                    log.read(),
                                )
                            )
                            if not draft:
                                baseline[key] = rows
                            ar = baseline[key]
                            diffs = (
                                {}
                                if sample
                                else {
                                    i: p
                                    for i, (a, b) in enumerate(
                                        zip(ar, rows, strict=True)
                                    )
                                    if (p := parity(a, b))
                                }
                            )
                            save(dest / f"{key}-diff.json", diffs)
                            passed &= graph and not diffs
                            summary.append(
                                dict(
                                    depth=r,
                                    method=name,
                                    group=key,
                                    uuid=devices[0],
                                    graph=graph,
                                    exact=None
                                    if sample
                                    else 1
                                    - sum(map(len, diffs.values())) / (8 * width),
                                    **consistency,
                                    **summarize(ar, rows),
                                )
                            )
    with (folder / "paired-metrics.csv").open("x") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    save(
        folder / "report.json",
        {
            "source": source,
            "storage": storage,
            "passed": bool(passed),
            "devices": devices,
            "rows": summary,
        },
    )
    if not passed:
        raise RuntimeError(
            "No speed claim: parity, distribution, or full-width replay gate failed"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    actions = {"native": native, "paired": paired, "boundary": boundary}
    p.add_argument("action", choices=actions)
    p.add_argument("folder", type=Path)
    p.add_argument("--gpus", nargs="+", type=int, default=[0])
    p.add_argument("--storage", choices=["bf16", "w4a16"], default="bf16")
    a = p.parse_args()
    released()
    assert a.folder.resolve().is_relative_to(ROOT)
    actions[a.action](a.folder, a.gpus, a.storage)
