"""Parameterized TokenCache writer. Verify published bytes and every row before use."""

from contextlib import ExitStack
from pathlib import Path
import numpy as np
from common import SOURCE_ROWS, SOURCE_SHA, TokenCache, get_spec, hashes, read, save, sha


class Writer:
    def __init__(self, path, *, vocab_size, max_length, mask_token_id, tokenizer_sha):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=False)
        self.vocab_size = int(vocab_size)
        self.max_length = int(max_length)
        self.mask_token_id = int(mask_token_id)
        self.tokenizer_sha = tokenizer_sha
        self.stack = ExitStack()
        self.index = {"train": [], "val": []}
        self.files = {}
        for split in self.index:
            self.files[split] = [
                self.stack.enter_context((self.path / f"{split}.{kind}.bin").open("xb"))
                for kind in ("tokens", "mask")
            ]

    def add(self, split, row, ids, mask):
        assert (
            len(ids) == len(mask)
            and 8 <= len(ids) <= self.max_length
            and 0 <= min(ids) <= max(ids) < self.vocab_size
        )
        assert self.mask_token_id not in ids and sum(mask) > 0 and set(mask) <= {0, 1}
        tokens, labels = self.files[split]
        self.index[split].append((tokens.tell() // 4, len(ids), row))
        tokens.write(np.asarray(ids, dtype=np.uint32).tobytes())
        labels.write(np.asarray(mask, dtype=np.uint8).tobytes())

    def publish(self, **metadata):
        self.stack.close()
        for name, rows in self.index.items():
            assert rows
            np.save(self.path / f"{name}.index.npy", np.asarray(rows, dtype=np.int64))
        save(
            self.path / "manifest.json",
            dict(
                complete=True,
                files=hashes(self.path),
                tokenizer=self.tokenizer_sha,
                vocab_size=self.vocab_size,
                max_length=self.max_length,
                mask_token_id=self.mask_token_id,
                metadata=metadata,
            ),
        )
        return verify(self.path)


def verify(path):
    path = Path(path)
    manifest = read(path / "manifest.json")
    assert manifest["complete"] and set(manifest["files"]) == {
        f"{split}.{part}" for split in ("train", "val")
        for part in ("index.npy", "tokens.bin", "mask.bin")
    }
    vocab_size = int(manifest["vocab_size"])
    max_length = int(manifest["max_length"])
    mask_id = int(manifest["mask_token_id"])
    for k, v in manifest["files"].items():
        assert sha(path / k) == v, k
    sizes = {}
    for split in ("train", "val"):
        c = TokenCache(path, split)
        start, length, row = c.index.T
        assert (
            len(set(row)) == len(c)
            and start[0] == 0
            and length.min() >= 8
            and length.max() <= max_length
        )
        assert (start[1:] == (start + length)[:-1]).all() and len(c.tokens) == len(
            c.mask
        ) == int(length.sum())
        assert np.logical_or.reduceat(c.mask, start).all()
        for i in range(0, len(c.tokens), 1 << 24):
            t = c.tokens[i : i + (1 << 24)]
            assert (
                t.max() < vocab_size
                and not (t == mask_id).any()
                and c.mask[i : i + (1 << 24)].max() <= 1
            )
        sizes[split] = dict(
            rows=len(c),
            tokens=len(c.tokens),
            longest=int(length.max()),
            mask_conflicts=0,
        )
    return sizes


def verify_stage1(path, model_key):
    spec = get_spec(model_key)
    manifest = read(Path(path) / "manifest.json")
    meta = manifest["metadata"]
    assert meta["shared_users"] == 0 and meta["model_key"] == model_key
    assert meta["source_rows"] == SOURCE_ROWS and meta["source_sha256"] == SOURCE_SHA
    assert manifest["tokenizer"] == sha(spec["target"] / "tokenizer.json")
    assert all(manifest[k] == spec[k] for k in ("vocab_size", "mask_token_id", "max_length"))
    sizes = verify(path)
    assert all(sizes[s]["rows"] == meta["counts"][s] for s in sizes)
    assert sizes["train"]["longest"] == spec["max_length"]
    assert (sizes["train"]["rows"], sizes["val"]["rows"]) == {
        "raven": (881041, 878), "huginn": (881458, 876)
    }[model_key]
    return sizes
