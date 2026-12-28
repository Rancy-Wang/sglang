"""Build independent prompt pools, then regenerate *tokens* with a pinned R."""

import argparse
import ast
import hashlib
import json
import random
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from common import (
    DATA,
    DEPTHS,
    EFFORT,
    END,
    EOM,
    MASK,
    MAX_LEN,
    MODEL_ROLE,
    ROOT,
    SOURCE_JSONL_PATH,
    SOURCE_ROWS,
    SOURCE_SHA,
    STOPS,
    TARGET,
    TEXT,
    THINK,
    TOOL_REPO,
    VOCAB,
    TokenCache,
    hashes,
    provenance,
    read,
    require_environment,
    revision,
    rollout_scope,
    save,
    serialize_prompt,
    sha,
    tokenizer,
)

POOL = ROOT / "prompts/varloop"
OUT = ROOT / "trajectories"
LEGACY = DATA[1]
SHARDS = 16
LIMIT = 2048
SEED_BASE = 10000000
SAMPLING = {
    "temperature": 0.7,
    "top_p": 0.9,
    "top_k": -1,
    "stop_token_ids": STOPS,
    "no_stop_trim": True,
    "skip_special_tokens": False,
    "ignore_eos": False,
}
PARQUET = Path(
    "/homes/ruoxi07/.cache/huggingface/hub/datasets--mlabonne--open-perfectblend/"
    "snapshots/af60f3c18201652a83a93f46fcfee1b646ba3df7/data"
)
DOMAINS = {
    "meta-math/MetaMathQA": "math",
    "HuggingFaceH4/orca-math-word-problems-200k": "math",
    "theblackcat102/evol-codealpaca-v1": "code",
    "openbmb/UltraInteract_sft": "reasoning",
    "Post-training-Data-Flywheel/AutoIF-instruct-61k": "reasoning",
    "mlabonne/ultrachat_200k_sft": "chat",
    "HuggingFaceH4/ultrafeedback_binarized": "chat",
    "mlabonne/lmsys-arena-human-preference-55k-sharegpt": "chat",
}
TRAIN = {"math": 30000, "code": 20000, "reasoning": 25000, "chat": 25000}
QUOTAS = {"val": {d: 256 for d in TRAIN}, "train": TRAIN}

# isort: split
# Utilities from the same checkout are located by common.
from cache import Writer, verify
from prepare_data import BenchmarkLeakIndex, load_eval_texts, messages, normalized


def lines(path):
    with path.open() as stream:
        for line in stream:
            assert line.endswith("\n"), path
            yield json.loads(line)


def dump(f, item):
    print(
        json.dumps(item, ensure_ascii=False, separators=(",", ":")), file=f, flush=True
    )


def leaks():
    return BenchmarkLeakIndex(t for group in load_eval_texts().values() for t in group)


def users(msgs):
    return {
        hashlib.sha256(normalized(m["content"]).casefold().encode()).digest()
        for m in msgs
        if m["role"] == "user"
    }


def prompt(msgs):
    user = next((m for m in msgs if m["role"] == "user"), None)
    if not user or not user["content"].strip():
        return None
    p = ([msgs[0]] if msgs[0]["role"] == "system" else []) + [user]
    if any("<|" in m["content"] or not m["content"].strip() for m in p):
        return None
    return p


def counts(split, domain):
    if split == "train":
        n = TRAIN[domain] // 5
        return {3: 3 * n, 4: n, 5: n}
    assert split == "val"
    extra = domain in ("reasoning", "chat")
    return {
        3: 154 - int(extra),
        4: 51 + int(domain == "reasoning"),
        5: 51 + int(domain == "chat"),
    }


def shard_size(n, shard):
    return len(range(shard, n, SHARDS))


def verify_data(stage):
    path = DATA[stage]
    manifest = read(path / "manifest.json")
    meta = manifest["metadata"]
    assert (
        meta["stage"],
        meta["model_key"],
        meta["reasoning_effort"],
        meta["shared_users"],
    ) == (stage, "varloop", EFFORT, 0)
    assert meta["template_sha256"] == sha(TARGET / "chat_template.jinja")
    assert manifest["tokenizer"] == sha(TARGET / "tokenizer.json")
    assert (
        manifest["max_length"],
        manifest["vocab_size"],
        manifest["mask_token_id"],
    ) == (MAX_LEN, VOCAB, MASK)
    sizes = verify(path)
    if stage == 1:
        assert meta["depth"] == 3 and meta["source_sha256"] == SOURCE_SHA == sha(
            SOURCE_JSONL_PATH
        )
        assert (
            meta["source_rows"] == sum(meta["counts"].values()) == SOURCE_ROWS
            and len(meta["eval_counts"]) == 7
        )
        assert all(meta["counts"][s] == sizes[s]["rows"] for s in QUOTAS)
    else:
        assert (
            meta["pool"] == verify_pool()
            and meta["sampling"] == SAMPLING
            and meta["seed_base"] == SEED_BASE
            and meta["limit"] == LIMIT
        )
        for split in QUOTAS:
            mix = Counter(int(r) % 10 for r in TokenCache(path, split).index[:, 2])
            assert mix == Counter(
                {r: sum(counts(split, d)[r] for d in TRAIN) for r in DEPTHS}
            )
            assert meta["counts"][split] == {
                d: {str(r): n for r, n in counts(split, d).items()} for d in TRAIN
            }
    return sizes


def prepare():
    """Use one conversation per isolated component, even across the Stage 1 split."""
    import pyarrow.parquet as pq
    from common import DEMO_PATH
    from prepare_data import content_hash

    sizes = verify_data(1)
    print("Stage 1 inputs verified", sizes, flush=True)
    legacy = {s: set(map(int, TokenCache(LEGACY, s).index[:, 2])) for s in QUOTAS}
    assert legacy["train"].isdisjoint(legacy["val"])
    demo = set()
    for r in lines(DEMO_PATH):
        demo.update(users(messages(r)))
    paths = sorted(PARQUET.glob("*.parquet"))
    assert len(paths) == 6
    sources = [
        s
        for p in paths
        for s in pq.read_table(p, columns=["source"]).column(0).to_pylist()
    ]
    assert len(sources) == SOURCE_ROWS
    boundaries = {}
    offset = 0
    for path in paths:
        table = pq.ParquetFile(path)
        first = next(
            table.iter_batches(batch_size=1, columns=["conversations"])
        ).to_pylist()[0]
        boundaries[offset] = content_hash(messages(first))
        offset += table.metadata.num_rows
    assert offset == SOURCE_ROWS
    by_domain = defaultdict(list)
    population = Counter()
    for i, r in enumerate(lines(SOURCE_JSONL_PATH)):
        assert r["id"] == i
        msgs = messages(r)
        if i in boundaries:
            assert content_hash(msgs) == boundaries[i], i
        keys = users(msgs)
        population.update(keys)
        if not keys or i in legacy["val"] or not keys.isdisjoint(demo):
            continue
        p = prompt(msgs)
        if not p:
            continue
        split = "train" if i in legacy["train"] else "val"
        by_domain[split, DOMAINS[sources[i]]].append((i, p, keys))
    assert i + 1 == SOURCE_ROWS
    print(
        "candidate counts", {str(k): len(v) for k, v in by_domain.items()}, flush=True
    )

    tok, index = tokenizer(), leaks()
    rng = random.Random(20261226)
    POOL.mkdir(parents=True, exist_ok=False)
    # A user occurring twice (including transitive, multi-turn links) is never eligible.
    for split, domains in QUOTAS.items():
        for d, need in domains.items():
            pool = by_domain[split, d]
            rng.shuffle(pool)
            n = 0
            with (POOL / f"{split}-{d}.jsonl").open("x") as out:
                for i, p, keys in pool:
                    if any(population[k] != 1 for k in keys) or any(
                        index.matches(m["content"]) for m in p
                    ):
                        continue
                    ids = serialize_prompt(tok, p)
                    if not 16 <= len(ids) <= MAX_LEN - LIMIT:
                        continue
                    dump(
                        out,
                        {
                            "id": i,
                            "messages": p,
                            "group": sorted(k.hex() for k in keys),
                        },
                    )
                    n += 1
                    if n == need * 3:
                        break
            assert n >= need, (split, d, n, need)
    save(
        POOL / "manifest.json",
        {
            "source": provenance(),
            "legacy": sha(LEGACY / "manifest.json"),
            "files": hashes(POOL),
            "demo": sha(DEMO_PATH),
            "template": sha(TARGET / "chat_template.jinja"),
            "parquet": {p.name: sha(p) for p in paths},
            "seed": 20261226,
        },
    )


def verify_pool():
    m = read(POOL / "manifest.json")
    assert m["source"] == provenance() and m["legacy"] == sha(LEGACY / "manifest.json")
    assert m["template"] == sha(TARGET / "chat_template.jinja")
    assert m["files"] == {
        f"{s}-{d}.jsonl": sha(POOL / f"{s}-{d}.jsonl") for s in QUOTAS for d in TRAIN
    }
    return sha(POOL / "manifest.json")


def tail_loop(ids):
    tail = ids[-256:]
    for n in range(1, 33):
        repeats = max(8, (63 + n) // n)
        if len(tail) >= repeats * n and tail[-repeats * n :] == tail[-n:] * repeats:
            return True
    return False


def response(call, ids, *, seed):
    """Resume after the native thinking-message delimiter. Never synthesize EOS."""
    out = []
    for _ in range(2):
        # Sampling is keyed by seed and absolute position. Continuing a
        # thinking message keeps the seed and extends the same prefix.
        opts = dict(SAMPLING, sampling_seed=seed, max_new_tokens=LIMIT - len(out))
        obj = call(ids + out, opts)
        chunk = obj["output_ids"]
        reason = obj["meta_info"]["finish_reason"]["type"]
        assert chunk and len(chunk) + len(out) <= LIMIT and reason in ("stop", "length")
        assert not set(STOPS).intersection(chunk[:-1])
        out.extend(chunk)
        if not (
            reason == "stop"
            and out[-1] == EOM
            and THINK in out
            and TEXT not in out
            and len(out) < LIMIT
        ):
            break
    return out, reason


def quality(out, reason, tok, index):
    if not 32 <= len(out) <= LIMIT or reason != "stop" or out[-1] not in STOPS:
        return "short_or_truncated"
    if MASK in out or min(out) < 0 or max(out) >= VOCAB or END in out[:-1]:
        return "invalid"
    if tail_loop(out[:-1]):
        return "loop"
    if out[:2] == [MODEL_ROLE, THINK] and EOM in out:
        answer = out[out.index(EOM) + 1 :]
    else:
        answer = out
    if (
        answer[:2] != [MODEL_ROLE, TEXT]
        or len(answer) <= 3
        or any(i >= 200000 for i in answer[2:-1])
    ):
        return "no_answer"
    if THINK in out and (out[:2] != [MODEL_ROLE, THINK] or out.count(THINK) != 1):
        return "bad_thinking"
    if not tok.decode(answer[2:-1], skip_special_tokens=True).strip():
        return "empty"
    if index.matches(tok.decode(out, skip_special_tokens=True)):
        return "eval"
    return "ok"


def job(split, d, r, shard):
    return f"{split}-{d}-r{r}-{shard:02}"


def assignments(split, d):
    """The original cyclic depth and primary ownership never change."""
    cursors = Counter()
    for i, p in enumerate(lines(POOL / f"{split}-{d}.jsonl")):
        r = (3, 3, 3, 4, 5)[i % 5]
        yield p, r, cursors[r] % SHARDS
        cursors[r] += 1


def candidates(split, d, r, shard):
    for p, depth, owner in assignments(split, d):
        if depth == r and owner == shard:
            yield p


def closed_entry(split, d, r, shard):
    """A growing JSONL, or a log alone, is never proof of completion."""
    folder = OUT / f"r{r}-{shard:02}"
    name = job(split, d, r, shard)
    meta = folder / f"{name}.meta.json"
    if meta.is_file():
        entry = read(meta)
        assert "primary_consumed" in entry
        return entry
    done = folder / "complete.json"
    if done.is_file():
        report = read(done)
        assert (report["depth"], report["shard"]) == (r, shard)
        assert report["pool"] == sha(POOL / "manifest.json")
        return report["files"][name]

    # R17 closed each stream and printed its digest before opening its successor.
    order = [job(s, domain, r, shard) for s in QUOTAS for domain in TRAIN]
    pos = order.index(name) + 1
    if pos == len(order) or not (folder / f"{order[pos]}.jsonl").is_file():
        return None
    host = "a10" if shard < 8 else "a11"
    log = ROOT / "logs" / f"vl-{host}-s2-rollout-{shard}-r17.log"
    prefix = name + " "
    with log.open() as f:
        (entry,) = [
            ast.literal_eval(line[len(prefix) :])
            for line in f
            if line.startswith(prefix) and line.endswith("\n")
        ]
    assert set(entry) == {"sha", "rows", "rejects"}
    return entry


def verify_block(split, d, r, shard, entry, primary):
    """Prove the consumed prefix, including rejected attempts, from closed evidence."""
    path = OUT / f"r{r}-{shard:02}" / (job(split, d, r, shard) + ".jsonl")
    assert entry["sha"] == sha(path)
    ids = []
    for row in lines(path):
        assert row["depth"] == r and row["sampling_seed"] == SEED_BASE + row["id"]
        ids.append(row["id"])
    n = shard_size(counts(split, d)[r], shard)
    assert len(set(ids)) == len(ids) == entry["rows"] == n
    assert all(type(v) is int and v > 0 for v in entry["rejects"].values())
    tried = n + sum(entry["rejects"].values())
    if "primary_consumed" not in entry:
        assert set(entry) == {"sha", "rows", "rejects"}
        used = tried
        local = ids
    else:
        used = entry["primary_consumed"]
        assert type(used) is int and entry["primary_total"] == len(primary)
        assert entry["primary_exhausted"] is (used == len(primary))
        accepted = entry["spillover"]
        rejected = entry["spillover_rejected"]
        assert used + len(accepted) + len(rejected) == tried
        assert not rejected or accepted
        assert not accepted or entry["primary_exhausted"] is True
        assert Counter(item["reason"] for item in rejected) <= Counter(entry["rejects"])
        local = ids[: n - len(accepted)]
        assert ids[len(local) :] == [item["id"] for item in accepted]
        skipped = entry["primary_rejected"]
        assert len(skipped) == len(set(skipped)) == used - len(local)
        assert set(skipped).isdisjoint(local)
        assert set(skipped).union(local) == set(primary[:used])
    assert 0 <= used <= len(primary)
    # Batches never exceed the remaining quota, so a full primary block ends
    # exactly at its last successful candidate, including on old workers.
    if len(local) == n and n:
        assert used and primary[used - 1] == local[-1]
    selected = set(local)
    assert local == [i for i in primary[:used] if i in selected]
    return used


def claim_dir(split, d, r):
    return OUT / "spillover-claims" / f"{split}-{d}-r{r}"


def spill_candidates(split, d, r, shard, *, timeout=1800):
    """Claim once per candidate on shared storage. Rejections retain their claim."""
    directory = claim_dir(split, d, r)
    directory.mkdir(parents=True, exist_ok=True)
    pending = set(range(SHARDS)) - {shard}
    deadline = time.monotonic() + timeout
    while pending:
        for donor in sorted(pending):
            key = job(split, d, r, donor)
            folder = OUT / f"r{r}-{donor:02}"
            if (folder / f"{key}.exhausted.json").is_file():
                pending.remove(donor)
                continue
            entry = closed_entry(split, d, r, donor)
            if entry is None:
                continue
            pending.remove(donor)
            pool = list(candidates(split, d, r, donor))
            used = verify_block(split, d, r, donor, entry, [p["id"] for p in pool])
            for p in pool[used:]:
                item = {"id": p["id"], "donor": donor}
                try:
                    with (directory / f"{p['id']}.json").open("x") as stream:
                        dump(stream, dict(item, shard=shard, donor_sha=entry["sha"]))
                except FileExistsError:
                    continue
                yield p, item
        if pending and time.monotonic() < deadline:
            time.sleep(5)
        else:
            break
    raise RuntimeError(
        f"Exhausted {job(split, d, r, shard)} including spillover, pending={sorted(pending)}"
    )


def generate_block(split, d, r, shard, sample_batch, check):
    folder = OUT / f"r{r}-{shard:02}"
    name = job(split, d, r, shard)
    n = shard_size(counts(split, d)[r], shard)
    primary = list(candidates(split, d, r, shard))
    used = 0
    rejects = Counter()
    skipped, spill, rejected = [], [], []
    path = folder / f"{name}.jsonl"
    with path.open("x") as stream:
        left = n
        while left and used < len(primary):
            group = primary[used : used + min(16, left)]
            for p, row in zip(group, sample_batch(group), strict=True):
                assert row["id"] == p["id"]
                used += 1
                reason = check(row)
                if reason != "ok":
                    rejects[reason] += 1
                    skipped.append(row["id"])
                    continue
                dump(stream, row)
                left -= 1
        if left:
            assert used == len(primary)
            save(folder / f"{name}.exhausted.json", {"used": used, "missing": left})
            for p, item in spill_candidates(split, d, r, shard):
                (row,) = sample_batch([p])
                assert row["id"] == item["id"]
                reason = check(row)
                if reason != "ok":
                    rejects[reason] += 1
                    rejected.append(dict(item, reason=reason))
                    continue
                dump(stream, row)
                spill.append(item)
                left -= 1
                if not left:
                    break
    assert not left
    entry = {
        "sha": sha(path),
        "rows": n,
        "rejects": dict(rejects),
        "primary_total": len(primary),
        "primary_consumed": used,
        "primary_exhausted": used == len(primary),
        "primary_rejected": skipped,
        "spillover": spill,
        "spillover_rejected": rejected,
    }
    verify_block(split, d, r, shard, entry, [p["id"] for p in primary])
    save(folder / f"{name}.meta.json", entry)
    return entry


def generate(depth, shard, gpus, storage):
    from service import post, server

    assert depth in DEPTHS and 0 <= shard < SHARDS
    pool = verify_pool()
    tok, index = tokenizer(), leaks()
    dest = OUT / f"r{depth}-{shard:02}"
    dest.mkdir(parents=True, exist_ok=False)
    files = {}
    with (
        server(dest / "server", gpus, depth, storage=storage, bs=16) as url,
        ThreadPoolExecutor(16) as workers,
    ):

        def sample(p):
            ids = serialize_prompt(tok, p["messages"])
            seed = SEED_BASE + p["id"]
            out, reason = response(
                lambda tokens, opts: post(url, tokens, opts), ids, seed=seed
            )
            return {
                "id": p["id"],
                "sampling_seed": seed,
                "depth": depth,
                "prompt_ids": ids,
                "output_ids": out,
                "finish": reason,
            }

        def check(row):
            return quality(row["output_ids"], row["finish"], tok, index)

        for split in QUOTAS:
            for d in TRAIN:
                name = job(split, d, depth, shard)
                files[name] = generate_block(
                    split,
                    d,
                    depth,
                    shard,
                    lambda group: workers.map(sample, group),
                    check,
                )
                print(name, files[name], flush=True)
    save(
        dest / "complete.json",
        {
            "files": files,
            "pool": pool,
            "depth": depth,
            "shard": shard,
            "sampling": SAMPLING,
            "seed_base": SEED_BASE,
            "limit": LIMIT,
            "source": provenance(),
            "rollout_tool_sha": revision(TOOL_REPO),
            "storage": storage,
        },
    )


def audit_family(split, d, r, primary, complete):
    """Recompute each donor's unused tail before admitting any exception."""
    directory = claim_dir(split, d, r)
    entries = {}
    tails = {}
    claimed = set()
    allowed = set()
    for shard in range(SHARDS):
        key = job(split, d, r, shard)
        report = complete[r, shard]
        entry = report["files"][key]
        if "rollout_tool_sha" in report:
            assert "primary_consumed" in entry
            assert entry == read(OUT / f"r{r}-{shard:02}" / f"{key}.meta.json")
        else:
            assert set(entry) == {"sha", "rows", "rejects"}
        entries[shard] = entry
        ids = primary[r, shard]
        used = verify_block(split, d, r, shard, entry, ids)
        tails[shard] = set(ids[used:])
    for shard, entry in entries.items():
        for field in ("spillover", "spillover_rejected"):
            for item in entry.get(field, []):
                cid, donor = item["id"], item["donor"]
                assert entry["primary_exhausted"] is True and donor != shard
                assert type(donor) is int and donor in tails and cid in tails[donor]
                claim = directory / f"{cid}.json"
                assert claim not in claimed and read(claim) == {
                    "id": cid,
                    "shard": shard,
                    "donor": donor,
                    "donor_sha": entries[donor]["sha"],
                }
                claimed.add(claim)
                if field == "spillover":
                    allowed.add((cid, donor, shard))
    assert claimed == set(directory.glob("*.json"))
    return allowed


def build():
    """Repeat grouping, leakage, rendering, sampling and cardinality checks before publish."""
    pool = verify_pool()
    source = provenance()
    tool_sha = revision(TOOL_REPO)
    verify_data(1)
    legacy = {s: set(map(int, TokenCache(LEGACY, s).index[:, 2])) for s in QUOTAS}
    tok, index = tokenizer(), leaks()
    writer = Writer(
        DATA[2],
        vocab_size=VOCAB,
        max_length=MAX_LEN,
        mask_token_id=MASK,
        tokenizer_sha=sha(TARGET / "tokenizer.json"),
    )
    complete = {}
    for r in DEPTHS:
        for shard in range(SHARDS):
            path = OUT / f"r{r}-{shard:02}" / "complete.json"
            m = read(path)
            assert (m["depth"], m["shard"], m["limit"]) == (r, shard, LIMIT)
            if "rollout_tool_sha" in m:
                assert m["rollout_tool_sha"] == tool_sha
            assert (
                m["pool"] == pool
                and m["sampling"] == SAMPLING
                and m["seed_base"] == SEED_BASE
                and m["source"] == source
            )
            complete[r, shard] = m
    storage = {m["storage"] for m in complete.values()}
    assert len(storage) == 1
    groups, seen = set(), set()
    hist = {}
    for split in QUOTAS:
        hist[split] = {}
        for d in TRAIN:
            candidates_by_id = {}
            primary = defaultdict(list)
            for p, r, owner in assignments(split, d):
                assert p["id"] not in candidates_by_id
                candidates_by_id[p["id"]] = (p, r, owner)
                primary[r, owner].append(p["id"])
            hist[split][d] = {}
            for r, n in counts(split, d).items():
                allowed = audit_family(split, d, r, primary, complete)
                total = 0
                for shard in range(SHARDS):
                    key = job(split, d, r, shard)
                    path = OUT / f"r{r}-{shard:02}" / f"{key}.jsonl"
                    entry = complete[r, shard]["files"][key]
                    assert entry["sha"] == sha(path)
                    rows = 0
                    for row in lines(path):
                        i = row["id"]
                        assert row["sampling_seed"] == SEED_BASE + i
                        p, expected, part = candidates_by_id[i]
                        assert (
                            i not in seen
                            and i not in legacy["val"]
                            and (i in legacy["train"]) == (split == "train")
                        )
                        assert groups.isdisjoint(p["group"]) and p["group"]
                        seen.add(i)
                        groups.update(p["group"])
                        assert row["depth"] == r == expected
                        assert shard == part or (i, part, shard) in allowed
                        assert not any(
                            index.matches(m["content"]) for m in p["messages"]
                        )
                        ids = serialize_prompt(tok, p["messages"])
                        assert ids == row["prompt_ids"]
                        out = row["output_ids"]
                        assert quality(out, row["finish"], tok, index) == "ok"
                        writer.add(
                            split,
                            i * 10 + r,
                            ids + out,
                            [0] * len(ids) + [1] * len(out),
                        )
                        rows += 1
                    assert rows == entry["rows"] == shard_size(n, shard)
                    total += rows
                assert total == n
                hist[split][d][r] = total
    assert len(seen) == 101024
    assert provenance() == source and revision(TOOL_REPO) == tool_sha
    writer.publish(
        stage=2,
        model_key="varloop",
        reasoning_effort=EFFORT,
        shared_users=0,
        template_sha256=sha(TARGET / "chat_template.jinja"),
        pool=pool,
        limit=LIMIT,
        sampling=SAMPLING,
        seed_base=SEED_BASE,
        storage=storage.pop(),
        counts=hist,
        source=source,
        rollout_tool_sha=tool_sha,
        evidence={f"{r}-{k}": v["files"] for (r, k), v in complete.items()},
    )
    print(verify_data(2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "generate", "build"])
    parser.add_argument("--depth", type=int, choices=DEPTHS)
    parser.add_argument("--shard", type=int, choices=range(SHARDS))
    parser.add_argument("--gpus", type=int, nargs="+")
    parser.add_argument("--storage", choices=["bf16", "w4a16"], default="bf16")
    args = parser.parse_args()
    with rollout_scope(args.action):
        require_environment()
        if args.action == "prepare":
            prepare()
        elif args.action == "generate":
            generate(args.depth, args.shard, args.gpus, args.storage)
        else:
            build()
