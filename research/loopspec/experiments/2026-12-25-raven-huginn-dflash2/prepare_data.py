"""Strict de-leaked Stage 1 Open-PerfectBlend TokenCache builder for Raven & Huginn.

Combines:
- 7-benchmark NFKC/casefolded exact + 8-word + 64-char leakage filter
- DEMO_PATH & held-out user-group isolation (matching Ouro/Dory Stage 1)
- Cross-model reference fixture interior-anchor filtering before truncation
- Zero mask_token_id conflicts and assistant-only loss supervision
"""

import argparse
from collections import Counter
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import re
import unicodedata

import numpy as np
from cache import Writer
from common import (
    DEMO_PATH,
    EVAL_DATASETS,
    FIXTURES_DIR,
    INKLING_FIXTURE,
    SOURCE_JSONL_PATH,
    SOURCE_ROWS,
    SOURCE_SHA,
    SPECS,
    get_spec,
    save,
    serialize_conversation,
    sha,
    tokenizer,
)


def normalized(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip()


def match_norm(text: str) -> str:
    return normalized(text).lower()


def messages(row):
    return [
        {
            "role": {"human": "user", "gpt": "assistant"}.get(
                m.get("role", m.get("from")), m.get("role", m.get("from"))
            ),
            "content": m.get("content", m.get("value", "")),
        }
        for m in row["conversations"]
    ]


def content_hash(msgs):
    value = [(m["role"], normalized(m["content"])) for m in msgs]
    return hashlib.sha256(json.dumps(value, ensure_ascii=False).encode()).hexdigest()


def user_keys(msgs):
    return [
        hashlib.sha256(normalized(m["content"]).encode()).hexdigest()
        for m in msgs
        if m["role"] == "user"
    ]


class BenchmarkLeakIndex:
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


def load_eval_texts():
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


_STATE = {}


def _encode_row(item):
    line_index, line = item
    st = _STATE["settings"]
    tok = _STATE["tok"]
    row = json.loads(line)
    msgs = messages(row)
    if not msgs or not any(m["role"] == "user" for m in msgs) or not any(m["role"] == "assistant" for m in msgs):
        return line_index, "no_user_or_assistant", None, None, ""
    if not all(isinstance(m["content"], str) and m["content"].strip() for m in msgs):
        return line_index, "empty_turn", None, None, ""
    key = content_hash(msgs)
    if row.get("id") in st["demo_ids"] or key in st["demo_hashes"]:
        return line_index, "demo_or_shared_prompt", None, None, key
    if any(k in st["demo_users"] for k in user_keys(msgs)):
        return line_index, "demo_or_shared_prompt", None, None, key
    plain = match_norm(" ".join(m["content"] for m in msgs))
    if any(anchor in plain for anchor in st["text_anchors"]):
        return line_index, "fixture_text", None, None, key
    if any(_STATE["eval"].matches(m["content"]) for m in msgs):
        return line_index, "eval_match", None, None, key
    ids, mask = serialize_conversation(st["model_key"], tok, msgs)
    by_first = st["token_anchors"]
    for i, t in enumerate(ids):
        for anchor in by_first.get(t, ()):
            if ids[i : i + len(anchor)] == anchor:
                return line_index, "fixture_tokens", None, None, key
    if st["mask_token_id"] in ids:
        return line_index, "mask_token_conflict", None, None, key
    ids = ids[: st["max_length"]]
    mask = mask[: len(ids)]
    if len(ids) < 8 or sum(mask) < 32 or sum(mask[: max(len(ids) - 7, 0)]) < 2:
        return line_index, "insufficient_assistant_tokens", None, None, key
    if max(ids) >= st["vocab_size"] or min(ids) < 0:
        return line_index, "vocab_out_of_range", None, None, key
    split = "val" if int(key[:16], 16) % 1024 == 0 else "train"
    return line_index, split, np.asarray(ids, dtype=np.uint32), np.asarray(mask, dtype=np.uint8), key


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-key", choices=["raven", "huginn"], required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--max-length", type=int, default=None)
    a = p.parse_args()
    spec = get_spec(a.model_key)
    max_len = a.max_length or spec["max_length"]
    if a.model_key == "huginn" and max_len > 4096:
        raise ValueError("Huginn max_length cannot exceed 4096")
    if a.output.exists():
        raise FileExistsError(a.output)

    source_hash = sha(SOURCE_JSONL_PATH)
    assert source_hash == SOURCE_SHA, (source_hash, SOURCE_SHA)

    demo_ids, demo_hashes, demo_users = set(), set(), set()
    with DEMO_PATH.open() as f:
        for line in f:
            obj = json.loads(line)
            msgs = messages(obj)
            demo_ids.add(obj["id"])
            demo_hashes.add(content_hash(msgs))
            demo_users.update(user_keys(msgs))

    eval_by_name = load_eval_texts()
    eval_texts = [t for group in eval_by_name.values() for t in group]

    text_anchors, token_anchors = set(), {}
    fixture_manifest = {}
    for mk, sp in SPECS.items():
        fpath = FIXTURES_DIR / sp["fixture_name"]
        if fpath.exists():
            digest = sha(fpath)
            assert digest == sp["fixture_sha256"]
            obj = json.loads(fpath.read_text())
            seqs = [s for g in obj["input_ids"].values() for s in g]
            tk = tokenizer(mk)
            for seq in seqs:
                mid = len(seq) // 2
                anc = seq[mid : mid + min(64, len(seq) // 4)]
                if mk == a.model_key and anc:
                    token_anchors.setdefault(anc[0], []).append(anc)
                txt = match_norm(tk.decode(anc, skip_special_tokens=True))
                if len(txt) >= 64:
                    text_anchors.add(txt)
            fixture_manifest[mk] = dict(path=str(fpath), sha256=digest, sequences=len(seqs))
    if INKLING_FIXTURE.exists():
        obj = json.loads(INKLING_FIXTURE.read_text())
        fixture_manifest["inkling"] = dict(path=str(INKLING_FIXTURE), sha256=sha(INKLING_FIXTURE), sequences=len(obj.get("prompts_2k", [])))

    settings = dict(
        model_key=a.model_key,
        max_length=max_len,
        vocab_size=spec["vocab_size"],
        mask_token_id=spec["mask_token_id"],
        demo_ids=demo_ids,
        demo_hashes=demo_hashes,
        demo_users=demo_users,
        eval_texts=eval_texts,
        text_anchors=sorted(text_anchors),
        token_anchors=token_anchors,
    )
    tok_sha = sha(spec["target"] / "tokenizer.json")
    writer = Writer(
        a.output,
        vocab_size=spec["vocab_size"],
        max_length=max_len,
        mask_token_id=spec["mask_token_id"],
        tokenizer_sha=tok_sha,
    )
    counts = Counter()
    val_users = set()
    train_user_rows = []
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    _STATE["settings"] = settings
    _STATE["tok"] = tokenizer(a.model_key)
    _STATE["eval"] = BenchmarkLeakIndex(eval_texts)
    # Build leak index once before fork; copy-on-write avoids 24x memory/CPU rebuild.
    with SOURCE_JSONL_PATH.open() as src, mp.get_context("fork").Pool(a.workers) as pool:
        for line_index, status, ids, mask, key in pool.imap(
            _encode_row, enumerate(src), chunksize=128
        ):
            counts[status] += 1
            if status in ("train", "val"):
                writer.add(status, line_index, ids.tolist(), mask.tolist())
            if sum(counts.values()) % 100000 == 0:
                print(json.dumps({"rows": sum(counts.values()), "counts": dict(counts)}), flush=True)
    assert sum(counts.values()) == SOURCE_ROWS, (sum(counts.values()), SOURCE_ROWS)
    sizes = writer.publish(
        model_key=a.model_key,
        source=str(SOURCE_JSONL_PATH),
        source_sha256=source_hash,
        source_rows=SOURCE_ROWS,
        counts=dict(counts),
        fixtures=fixture_manifest,
        eval_counts={k: len(v) for k, v in eval_by_name.items()},
        max_length=max_len,
        mask_token_id=spec["mask_token_id"],
        validation_split="normalized full conversation SHA256 first64bits % 1024 == 0",
    )
    print(json.dumps({"complete": True, "sizes": sizes, "counts": dict(counts)}), flush=True)


if __name__ == "__main__":
    main()
