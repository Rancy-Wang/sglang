"""Stratified PerfectBlend prompt pool builder with 7-benchmark + Epoch-1 val de-leaking."""

import argparse
import multiprocessing as mp
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from common import (
    DEMO_PATH,
    EVAL_DATASETS,
    SOURCE_JSONL_PATH,
    MASK,
    LEGACY_DATA_DIR,
    RAW,
    tokenizer,
    read,
    prompt,
    PERFECTBLEND_PARQUET_DIR,
    ROOT,
    require_environment,
    save,
    sha,
)

SOURCE_TO_DOMAIN = {
    "meta-math/MetaMathQA": "math",
    "HuggingFaceH4/orca-math-word-problems-200k": "math",
    "theblackcat102/evol-codealpaca-v1": "code",
    "openbmb/UltraInteract_sft": "reasoning",
    "Post-training-Data-Flywheel/AutoIF-instruct-61k": "reasoning",
    "mlabonne/ultrachat_200k_sft": "chat",
    "HuggingFaceH4/ultrafeedback_binarized": "chat",
    "mlabonne/lmsys-arena-human-preference-55k-sharegpt": "chat",
}

TRAIN_TARGETS = {"math": 30000, "code": 20000, "reasoning": 25000, "chat": 25000}
VAL_TARGETS = {"math": 256, "code": 256, "reasoning": 256, "chat": 256}


def normalized(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip()


def match_norm(text: str) -> str:
    return normalized(text).lower()


def msg_list(convs) -> list[dict]:
    return [
        {
            "role": {"human": "user", "gpt": "assistant"}.get(
                m.get("role", m.get("from")), m.get("role", m.get("from"))
            ),
            "content": m.get("content", m.get("value", "")),
        }
        for m in convs
    ]


def content_hash(msgs: list[dict]) -> str:
    payload = [(m["role"], normalized(m["content"])) for m in msgs]
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode()).hexdigest()


def user_keys(msgs: list[dict]) -> list[str]:
    return [
        hashlib.sha256(normalized(m["content"]).encode()).hexdigest()
        for m in msgs
        if m["role"] == "user"
    ]


def extract_prompt_messages(msgs: list[dict]) -> list[dict] | None:
    """Keep optional first system turn plus first user turn for single-turn <think> rollout."""
    out = []
    if (
        msgs
        and msgs[0]["role"] == "system"
        and isinstance(msgs[0]["content"], str)
        and msgs[0]["content"].strip()
    ):
        out.append({"role": "system", "content": msgs[0]["content"]})
    for m in msgs:
        if m["role"] == "user":
            content = m.get("content", "")
            if not isinstance(content, str) or not content.strip():
                return None
            out.append({"role": "user", "content": content})
            return out
    return None


class BenchmarkLeakIndex:
    """NFKC + casefolded exact, eight consecutive words or 64 characters. Stride one."""

    def __init__(self, texts):
        self.exact = {match_norm(t) for t in texts}
        self.words = set()
        self.chars = set()
        for t in self.exact:
            w = t.split()
            self.words.update(" ".join(w[i : i + 8]) for i in range(len(w) - 7))
            self.chars.update(t[i : i + 64] for i in range(len(t) - 63))

    def matches(self, text):
        t = match_norm(text)
        if t in self.exact:
            return "exact"
        w = t.split()
        if any(" ".join(w[i : i + 8]) in self.words for i in range(len(w) - 7)):
            return "word8"
        if any(t[i : i + 64] in self.chars for i in range(len(t) - 63)):
            return "char64"
        return None


def load_eval_texts() -> dict[str, list[str]]:
    import pyarrow.parquet as pq

    out = {}
    for name, (path, key, expected) in EVAL_DATASETS.items():
        files = sorted(path.glob("*/test-*.parquet")) if name == "BBH" else [path]
        texts = []
        for f in files:
            if f.suffix == ".jsonl":
                with f.open(encoding="utf-8") as handle:
                    for line in handle:
                        if not line.strip():
                            continue
                        val = json.loads(line)[key]
                        texts.extend(val if isinstance(val, list) else [val])
            else:
                texts.extend(pq.read_table(f, columns=[key]).column(key).to_pylist())
        expected_texts = expected * 2 if name == "MT-Bench" else expected
        if len(texts) != expected_texts:
            raise ValueError((name, len(texts), expected_texts))
        out[name] = texts
    return out


SOURCE_SHA = "0aa633c56ccbe3262c33d4c864443bdf83eb405ecaf5b1bdd4eab573b9436771"
EXCLUDED = set()
DEMO_IDS = set()
EVAL = None
TOK = None


def users(msgs):
    return [
        hashlib.sha256(match_norm(m["content"]).encode()).hexdigest()
        for m in msgs
        if m["role"] == "user"
    ]


def catalogue(item):
    i, line = item
    row = json.loads(line)
    assert row["id"] == i
    msgs = msg_list(row["conversations"])
    keys = users(msgs)
    ch = content_hash(msgs)
    if not keys or not all(m["content"].strip() for m in msgs):
        reason = "empty"
    elif i in DEMO_IDS or ch in EXCLUDED:
        reason = "demo"
    elif int(ch[:16], 16) % 1024 == 0:
        reason = "legacy"
    elif any(EVAL.matches(m["content"]) for m in msgs):
        reason = "eval"
    elif any(int(k[:16], 16) % 1024 == 0 for k in user_keys(msgs)):
        reason = "val1"
    else:
        reason = "eligible"
    return i, ch, keys, reason


class Groups:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        p = self.parent
        p.setdefault(x, x)
        while x != p[x]:
            p[x] = p[p[x]]
            x = p[x]
        return x

    def union(self, keys):
        for x in keys[1:]:
            self.parent[self.find(x)] = self.find(keys[0])


def reserve(dest, workers):
    global EVAL, TOK
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    dest.mkdir(parents=True, exist_ok=False)
    assert sha(SOURCE_JSONL_PATH) == SOURCE_SHA
    texts = load_eval_texts()
    EVAL = BenchmarkLeakIndex([t for group in texts.values() for t in group])
    demo = set()
    with DEMO_PATH.open() as f:
        for line in f:
            obj = json.loads(line)
            msgs = msg_list(obj["conversations"])
            DEMO_IDS.add(obj["id"])
            EXCLUDED.add(content_hash(msgs))
            demo.update(users(msgs))
    groups = Groups()
    rows = []
    reasons = Counter()
    with SOURCE_JSONL_PATH.open() as f, mp.get_context("fork").Pool(workers) as pool:
        for i, ch, keys, reason in pool.imap(catalogue, enumerate(f), chunksize=128):
            groups.union(keys)
            reasons[reason] += 1
            rows.append((ch, keys, reason))
            if i % 50000 == 0:
                print("catalogue", i, reasons, flush=True)
    blocked = {groups.find(k) for k in demo}
    blocked.update(
        groups.find(keys[0])
        for ch, keys, reason in rows
        if keys and reason not in ("val1", "eligible")
    )
    legacy = {
        groups.find(keys[0]) for ch, keys, reason in rows if reason == "val1"
    } - blocked
    roots = [groups.find(keys[0]) if keys else None for ch, keys, reason in rows]
    eligible = {k for k in roots if k and k not in blocked and k not in legacy}
    print("eligible groups", len(eligible), "legacy val", len(legacy), flush=True)
    by_domain = defaultdict(list)
    paths = sorted(PERFECTBLEND_PARQUET_DIR.glob("*.parquet"))
    assert len(paths) == 6
    count = 0
    for f in paths:
        for batch in pq.ParquetFile(f).iter_batches(
            columns=["conversations", "source"], batch_size=2048
        ):
            for obj in batch.to_pylist():
                i = count
                count += 1
                d = SOURCE_TO_DOMAIN.get(obj["source"])
                if not d or roots[i] not in eligible:
                    continue
                msgs = msg_list(obj["conversations"])
                assert rows[i][0] == content_hash(msgs), ("source mismatch", i)
                m = extract_prompt_messages(msgs)
                if m:
                    by_domain[d].append((i, m))
        print("linked", count, flush=True)
    assert count == len(rows)
    rng = random.Random(20261219)
    tok = tokenizer()
    raw = Tokenizer.from_file(str(RAW / "tokenizer.json"))
    reserved = set()
    seen = set()
    counts = {}
    for split, targets in [("val", VAL_TARGETS), ("train", TRAIN_TARGETS)]:
        for domain, n in targets.items():
            items = by_domain[domain]
            if split == "val":
                rng.shuffle(items)
            have = 0
            with (dest / f"{split}-{domain}.jsonl").open("x") as out:
                for i, m in items:
                    key = roots[i]
                    if key in seen:
                        continue
                    text = tok.apply_chat_template(
                        m,
                        tokenize=False,
                        enable_thinking=True,
                        add_generation_prompt=True,
                    )
                    ids = tok.encode(text, add_special_tokens=False)
                    if (
                        not 16 <= len(ids) <= 2048
                        or MASK in ids
                        or not text.endswith("<think>\n")
                    ):
                        continue
                    if have < 128:
                        assert (
                            ids
                            == raw.encode(text, add_special_tokens=False).ids
                            == prompt(tok, m)
                        )
                    seen.add(key)
                    if split == "val":
                        reserved.add(key)
                    row = dict(
                        prompt_id=i,
                        domain=domain,
                        group=key,
                        split=split,
                        messages=m,
                        prompt_ids=ids,
                    )
                    print(json.dumps(row, ensure_ascii=False), file=out)
                    have += 1
                    if have >= n * (3 if split == "val" else 2):
                        break
            print("reserved", split, domain, have, flush=True)
            assert have >= n, (split, domain, have)
            counts[f"{split}-{domain}"] = have
    # All turns in a connected component inherit one partition, including reserves.
    assert reserved.isdisjoint(legacy | blocked)
    with (dest / "groups.jsonl").open("x") as out:
        for i, (ch, keys, reason) in enumerate(rows):
            key = roots[i]
            part = (
                "excluded"
                if not key or key in blocked
                else "val1"
                if key in legacy
                else "val2"
                if key in reserved
                else "train"
            )
            print(json.dumps([i, key, part, keys]), file=out)
    save(
        dest / "reserved.json",
        dict(
            source=SOURCE_SHA,
            demo=sha(DEMO_PATH),
            counts=counts,
            raw=reasons,
            files={p.name: sha(p) for p in dest.glob("*.jsonl")},
            eval={n: len(v) for n, v in texts.items()},
        ),
    )


def encode(item):
    i, part, line = item
    msgs = msg_list(json.loads(line)["conversations"])
    out = TOK.apply_chat_template(
        msgs,
        tokenize=True,
        enable_thinking=True,
        add_generation_prompt=False,
        return_assistant_tokens_mask=True,
        return_dict=True,
        tokenizer_kwargs={"return_offsets_mapping": True},
    )
    ids = out["input_ids"]
    mask = out["assistant_masks"]
    assert len(ids) == len(mask) == len(out["offset_mapping"])
    if MASK in ids:
        return "conflict", None
    for j, (a, b) in enumerate(out["offset_mapping"]):
        if mask[j]:
            assert b > a
    ids, mask = ids[:8192], mask[:8192]
    if sum(mask) < 32 or sum(mask[:-7]) < 2:
        return "short", None
    return part, (i, ids, mask)


def epoch1(dest, path, workers):
    global TOK
    from cache import Writer

    TOK = tokenizer()
    test = [
        dict(role="user", content="Count."),
        dict(role="assistant", content="<think>\nOne.\n</think>\n1"),
    ]
    out = TOK.apply_chat_template(
        test,
        tokenize=True,
        enable_thinking=True,
        add_generation_prompt=False,
        return_assistant_tokens_mask=True,
        return_dict=True,
    )
    prefix = prompt(TOK, test[:1])
    ids, mask = out["input_ids"], out["assistant_masks"]
    assert (
        ids[: len(prefix)] == prefix
        and not any(mask[: len(prefix)])
        and mask[ids.index(13)]
        and mask[len(ids) - 1 - ids[::-1].index(11)]
    )
    frozen = read(dest / "reserved.json")
    assert (
        sha(SOURCE_JSONL_PATH) == frozen["source"] == SOURCE_SHA
        and sha(dest / "groups.jsonl") == frozen["files"]["groups.jsonl"]
    )

    def inputs():
        with (
            (dest / "groups.jsonl").open() as ledger,
            SOURCE_JSONL_PATH.open() as source,
        ):
            for row, line in zip(ledger, source, strict=True):
                i, _, part, _ = json.loads(row)
                if part in ("train", "val1"):
                    yield i, part, line

    w = Writer(path)
    stats = Counter()
    with mp.get_context("fork").Pool(workers) as pool:
        for j, (part, sample) in enumerate(pool.imap(encode, inputs(), chunksize=32)):
            stats[part] += 1
            if sample:
                w.add("train" if part == "train" else "val", *sample)
            if j % 25000 == 0:
                print("tokenized", j, stats, flush=True)
    report = w.publish(
        source=SOURCE_SHA,
        reservations=sha(dest / "reserved.json"),
        counts=stats,
        prefill_supervised=False,
        template=sha(RAW / "chat_template.jinja"),
        smoke=False,
    )
    print("epoch1", report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dest", type=Path, default=ROOT / "prompts" / "pools")
    p.add_argument("--data", type=Path, default=LEGACY_DATA_DIR)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--from-reserved", action="store_true")
    a = p.parse_args()
    require_environment()
    if not a.from_reserved:
        reserve(a.dest, a.workers)
    epoch1(a.dest, a.data, a.workers)
