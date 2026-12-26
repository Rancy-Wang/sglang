"""Create the full, decontaminated R3 training and held-out token caches."""

import argparse
import json
import multiprocessing as mp
import os
from collections import Counter
from pathlib import Path

from common import (
    DATA,
    DEMO_PATH,
    EFFORT,
    SOURCE_JSONL_PATH,
    SOURCE_ROWS,
    SOURCE_SHA,
    get_spec,
    require_environment,
    sha,
    tokenizer,
)

# isort: split
# Utilities from the same checkout are located by common.
from cache import Writer
from prepare_data import (
    _STATE,
    BenchmarkLeakIndex,
    _encode_row,
    content_hash,
    load_eval_texts,
    messages,
    regroup,
    user_keys,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-key", choices=["varloop"], default="varloop")
    p.add_argument("--output", type=Path, default=DATA[1])
    p.add_argument("--workers", type=int, default=24)
    a = p.parse_args()
    require_environment()
    assert a.output == DATA[1]
    spec = get_spec(a.model_key)
    max_len = spec["max_length"]
    if a.output.exists():
        raise FileExistsError(a.output)
    raw = a.output.with_name(a.output.name + "-raw")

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
    settings = {
        "model_key": a.model_key,
        "max_length": max_len,
        "vocab_size": spec["vocab_size"],
        "mask_token_id": spec["mask_token_id"],
        "demo_ids": demo_ids,
        "demo_hashes": demo_hashes,
        "demo_users": demo_users,
        "eval_texts": eval_texts,
        "text_anchors": sorted(text_anchors),
        "token_anchors": token_anchors,
    }
    tok_sha = sha(spec["target"] / "tokenizer.json")
    writer = Writer(
        raw,
        vocab_size=spec["vocab_size"],
        max_length=max_len,
        mask_token_id=spec["mask_token_id"],
        tokenizer_sha=tok_sha,
    )
    counts = Counter()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    _STATE["settings"] = settings
    _STATE["tok"] = tokenizer(a.model_key)
    _STATE["eval"] = BenchmarkLeakIndex(eval_texts)
    # Build leak index once before fork; copy-on-write avoids 24x memory/CPU rebuild.
    with (
        SOURCE_JSONL_PATH.open() as src,
        mp.get_context("fork").Pool(a.workers) as pool,
    ):
        for line_index, status, ids, mask, _key in pool.imap(
            _encode_row, enumerate(src), chunksize=128
        ):
            counts[status] += 1
            if status in ("train", "val"):
                writer.add(status, line_index, ids.tolist(), mask.tolist())
            if sum(counts.values()) % 100000 == 0:
                print(
                    json.dumps({"rows": sum(counts.values()), "counts": dict(counts)}),
                    flush=True,
                )
    assert sum(counts.values()) == SOURCE_ROWS, (sum(counts.values()), SOURCE_ROWS)
    sizes = writer.publish(
        model_key=a.model_key,
        source=str(SOURCE_JSONL_PATH),
        source_sha256=source_hash,
        source_rows=SOURCE_ROWS,
        counts=dict(counts),
        stage=1,
        depth=3,
        reasoning_effort=EFFORT,
        template_sha256=sha(spec["target"] / "chat_template.jinja"),
        eval_counts={k: len(v) for k, v in eval_by_name.items()},
        max_length=max_len,
        mask_token_id=spec["mask_token_id"],
        validation_split="normalized full conversation SHA256 first64bits % 1024 == 0",
    )
    print(
        json.dumps({"complete": True, "sizes": sizes, "counts": dict(counts)}),
        flush=True,
    )
    regroup(a.model_key, raw, a.output)


if __name__ == "__main__":
    main()
