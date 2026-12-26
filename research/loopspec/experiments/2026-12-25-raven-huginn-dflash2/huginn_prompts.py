"""Huginn R32 prompts. Never import a teacher answer or a Stage 1 user turn."""

from collections import Counter, defaultdict
import hashlib
import random
import socket
import time

from common import (
    ROOT,
    OVERRIDES,
    SOURCE_JSONL_PATH,
    SOURCE_SHA,
    TokenCache,
    get_spec,
    provenance,
    read,
    require_environment,
    save,
    serialize_prompt,
    sha,
)
from prepare_data import messages, normalized
from raven_prompts import dump, leaks, lines, users

SPEC = get_spec("huginn")
LEGACY = ROOT / "datasets/huginn-stage1-4096"
LEGACY_SHA = "8961219147c0922177a86c1222ad97a11148fcb8a919d8a72261fb5d18ef68e5"
SOURCE = SOURCE_JSONL_PATH.with_name("sharegpt_train.jsonl")
DIGEST = "5ddf3517c76b0b4d33be21363e5aeb2f20f723a69666ee84a38e85ab5e4bbdc0"
POOL = ROOT / "prompts/huginn-r32"
OUT = ROOT / "trajectories/huginn-r32"
DATA = ROOT / "datasets/huginn-onpolicy100k"
GPU0 = "GPU-28724466-676c-013c-747a-ae88ed3f11ec"
HOST = socket.gethostname().split(".")[0]
COUNTS = {"val": 1024, "train": 100000}
PARTS = {"val": 8, "train": 200}
SHARDS = {
    f"{s}-{i:03}": n // PARTS[s] for s, n in COUNTS.items() for i in range(PARTS[s])
}


def ready():
    if not __debug__ or HOST not in ("a10", "a11"):
        raise RuntimeError("Requires A10/A11 and assertions")
    require_environment()
    assert SPEC["stops"] == [65505, 65508] and SPEC["mask_token_id"] == 65516
    assert SPEC["max_length"] == 4096 and OVERRIDES["mean_recurrence"] == 32
    assert sha(LEGACY / "manifest.json") == LEGACY_SHA
    return provenance()


def render(tok, text):
    ids = serialize_prompt("huginn", tok, [dict(role="user", content=text)])
    assert ids[0] == 65504 and 65516 not in ids and ids.count(65504) == 1
    return ids


def split_for(family):
    # Chat fragments foo_0, foo_1, ... cannot straddle the split.
    return (
        "val"
        if int(hashlib.sha256(family.encode()).hexdigest(), 16) % 50 == 0
        else "train"
    )


def family_id(r):
    return str(r["id"]).rsplit("_", 1)[0]


def candidates():
    # Rebuild the exclusion set from the complete upstream corpus, including
    # both legacy splits, dropped examples, and all members of legacy groups.
    assert sha(SOURCE) == DIGEST and sha(SOURCE_JSONL_PATH) == SOURCE_SHA
    legacy = {int(i) for s in COUNTS for i in TokenCache(LEGACY, s).index[:, 2]}
    assert len(legacy) == 882334
    seen, training = set(), set()
    for i, r in enumerate(lines(SOURCE_JSONL_PATH)):
        keys = users(messages(r))
        seen.update(keys)
        if i in legacy:
            training.update(keys)
    blocked = {
        family_id(r)
        for r in lines(SOURCE)
        if not training.isdisjoint(users(messages(r)))
    }
    print(
        "Excluded PerfectBlend keys / Stage 1 keys / families",
        len(seen),
        len(training),
        len(blocked),
        flush=True,
    )
    index = leaks()
    for i, r in enumerate(lines(SOURCE)):
        family = family_id(r)
        if family in blocked:
            continue
        for j, m in enumerate(messages(r)):
            if m["role"] != "user":
                continue
            text = m["content"].strip()
            if "<|" in text or not 16 <= len(normalized(text)) <= 8192:
                continue
            (key,) = users([m])
            if key in seen or index.matches(text):
                continue
            seen.add(key)
            assert j < 100000
            yield dict(
                id=i * 100000 + j, text=text, key=key.hex(), family=family, first=j == 0
            )


def prepare():
    from cache import verify_stage1

    source = ready()
    assert HOST == "a10"
    if (POOL / "manifest.json").exists():
        return verify_pool(source)
    verify_stage1(LEGACY, "huginn")
    rows = defaultdict(list)
    for r in candidates():
        rows[split_for(r["family"])].append(r)
    tmp = POOL.with_name(f".{POOL.name}-{time.time_ns()}")
    tmp.mkdir()
    files = {}
    counts = Counter()
    for split, n in PARTS.items():
        group = rows[split]
        random.Random(20261225).shuffle(group)
        # Prefer initial questions and long standalone turns to short follow-ups.
        group.sort(key=lambda r: (not r["first"], len(r["text"]) < 48))
        for i in range(n):
            part = f"{split}-{i:03}"
            path = tmp / f"{part}.jsonl"
            batch = group[i::n]
            assert len(batch) * (2 if split == "train" else 1) >= SHARDS[part], (
                part,
                len(batch),
            )
            with path.open("x") as f:
                for r in batch:
                    dump(f, r)
            files[part] = sha(path)
            counts[split] += len(batch)
    save(
        tmp / "manifest.json",
        dict(
            source=source,
            files=files,
            counts=counts,
            input=DIGEST,
            legacy=LEGACY_SHA,
            excluded=SOURCE_SHA,
            tokenizer=sha(SPEC["target"] / "tokenizer.json"),
        ),
    )
    assert not POOL.exists()
    tmp.rename(POOL)
    print("Prompt pool", counts, flush=True)
    return verify_pool(source)


def verify_pool(source):
    manifest = read(POOL / "manifest.json")
    assert manifest["source"] == source and manifest["legacy"] == LEGACY_SHA
    assert manifest["input"] == DIGEST and manifest["excluded"] == SOURCE_SHA
    assert manifest["tokenizer"] == sha(SPEC["target"] / "tokenizer.json")
    assert set(manifest["files"]) == set(SHARDS)
    for part, digest in manifest["files"].items():
        assert sha(POOL / f"{part}.jsonl") == digest
    return sha(POOL / "manifest.json")


if __name__ == "__main__":
    prepare()
