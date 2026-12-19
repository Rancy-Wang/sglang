"""Quota sampling after quality and contamination checks, with immutable IDs."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random

from common import ROOT, MASK, STOPS, TokenCache, prompt, read, sha, tokenizer
from prepare_prompts import (
    BenchmarkLeakIndex,
    load_eval_texts,
    TRAIN_TARGETS,
    VAL_TARGETS,
)
from cache import Writer, verify

POOLS = ROOT / "prompts" / "pools"
ONPOLICY = ROOT / "datasets" / "onpolicy100k"
TRAJECTORIES = ROOT / "trajectories"
QUOTAS = {"train": TRAIN_TARGETS, "val": VAL_TARGETS}
PARAMS = dict(
    temperature=1.0,
    top_k=-1,
    top_p=0.95,
    max_new_tokens=4096,
    stop_token_ids=STOPS,
    ignore_eos=False,
    no_stop_trim=True,
)


def has_tail_repetition(
    ids: list[int],
    window: int = 256,
    min_period: int = 1,
    max_period: int = 32,
    min_repeats: int = 8,
) -> bool:
    """Detect degenerate constant-period loop at the end of an assistant generation."""
    if len(ids) < 64:
        return False
    tail = ids[-window:]
    n = len(tail)
    for p in range(min_period, min(max_period, n // min_repeats) + 1):
        unit = tail[n - p :]
        k = 1
        while (k + 1) * p <= n and tail[n - (k + 1) * p : n - k * p] == unit:
            k += 1
        if k >= min_repeats and k * p >= 64:
            return True
    return False


def leak_index():
    return BenchmarkLeakIndex(
        [t for texts in load_eval_texts().values() for t in texts]
    )


def quality(row, tok, leaks):
    out = row["output_ids"]
    full = row["prompt_ids"] + out
    if MASK in full:
        return "mask"
    if len(out) < 32:
        return "short"
    if len(full) > 8192 or has_tail_repetition(out):
        return "length_or_loop"
    if row["finish"] == "stop":
        if out[-1] not in STOPS or any(t in STOPS for t in out[:-1]):
            return "bad_stop"
        if 13 not in out:
            return "unclosed"
    elif (
        row["finish"] != "length"
        or len(out) != PARAMS["max_new_tokens"]
        or any(t in STOPS for t in out)
    ):
        return "invalid_finish"
    if leaks.matches(tok.decode(out, skip_special_tokens=True)):
        return "eval_match"
    return "ok"


def lines(path):
    with path.open() as f:
        for line in f:
            if line.endswith("\n"):
                yield json.loads(line)


def pool(split, d, pools=POOLS):
    path = pools / f"{split}-{d}.jsonl"
    assert sha(path) == read(pools / "reserved.json")["files"][path.name]
    return lines(path)


def build(source, dest, pools):
    from export_dory import protected

    protected()
    tok = tokenizer()
    leaks = leak_index()
    candidates = defaultdict(list)
    counts = Counter()
    seen = set()
    ledger = {}
    files = {}
    contract = read(source / "contract.json")
    assert contract["sampling"] == PARAMS and contract["reserved"] == sha(
        pools / "reserved.json"
    )
    for split, quotas in QUOTAS.items():
        for d in quotas:
            for r in pool(split, d, pools):
                ledger[r["prompt_id"]] = r
    for k in range(contract["shards"]):
        root = source / str(k)
        assert read(root / "complete.json")["done"]
        for f in sorted(root.glob("run-*/responses.jsonl")):
            files[str(f)] = sha(f)
            with f.open("rb") as stream:
                while True:
                    offset = stream.tell()
                    line = stream.readline()
                    if not line.endswith(b"\n"):
                        break
                    row = json.loads(line)
                    i = row["prompt_id"]
                    assert i not in seen
                    seen.add(i)
                    gold = ledger[i]
                    assert all(row[key] == gold[key] for key in gold)
                    assert row["prompt_ids"] == prompt(tok, row["messages"])
                    status = quality(row, tok, leaks)
                    assert status == row["quality"]
                    key = row["split"], row["domain"]
                    counts["/".join((*key, status))] += 1
                    if status == "ok":
                        candidates[key].append((i, f, offset))
        print("audited shards", k + 1, "rows", len(seen), flush=True)
    rng = random.Random(20261219)
    w = Writer(dest)
    stats = Counter()
    from contextlib import ExitStack

    with ExitStack() as stack:
        handles = {}
        for split, quotas in QUOTAS.items():
            selected = []
            for d, n in quotas.items():
                valid = sorted(candidates[split, d])
                if len(valid) < n:
                    raise ValueError((split, d, len(valid), n))
                selected.extend(rng.sample(valid, n))
            rng.shuffle(selected)
            for i, f, offset in selected:
                if f not in handles:
                    handles[f] = stack.enter_context(f.open("rb"))
                handles[f].seek(offset)
                row = json.loads(handles[f].readline())
                assert row["prompt_id"] == i
                x, y = row["prompt_ids"], row["output_ids"]
                w.add(split, i, x + y, [0] * len(x) + [1] * len(y))
                stats[split + "/" + row["domain"]] += 1
                stats[split + "/close_think"] += int(13 in y)
                stats[split + "/eos"] += int(y[-1] in STOPS)
    report = w.publish(
        reservations=sha(pools / "reserved.json"),
        contract=contract,
        files=files,
        counts=counts,
        selected=stats,
        prefill_supervised=False,
        smoke=False,
    )
    assert [len(TokenCache(dest, s)) for s in ("train", "val")] == [100000, 1024]
    assert verify(dest) == report
    print(report, stats, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, default=TRAJECTORIES)
    p.add_argument("--dest", type=Path, default=ONPOLICY)
    p.add_argument("--pools", type=Path, default=POOLS)
    args = p.parse_args()
    build(args.source, args.dest, args.pools)
