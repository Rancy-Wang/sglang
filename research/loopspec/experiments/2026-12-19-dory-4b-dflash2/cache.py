"""TokenCache writer. Verify published bytes and every row before use."""

from pathlib import Path
from contextlib import ExitStack
import numpy as np
from common import MASK, TOKENIZER_JSON_SHA, TokenCache, save, hashes, read, sha


class Writer:
    def __init__(self, path):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=False)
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
            and 8 <= len(ids) <= 8192
            and 0 <= min(ids) <= max(ids) < 131072
        )
        assert MASK not in ids and sum(mask) > 0 and set(mask) <= {0, 1}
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
                tokenizer=TOKENIZER_JSON_SHA,
                metadata=metadata,
            ),
        )
        return verify(self.path)


def verify(path):
    manifest = read(path / "manifest.json")
    assert manifest["tokenizer"] == TOKENIZER_JSON_SHA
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
            and length.max() <= 8192
        )
        assert (start[1:] == (start + length)[:-1]).all() and len(c.tokens) == len(
            c.mask
        ) == int(length.sum())
        assert np.logical_or.reduceat(c.mask, start).all()
        for i in range(0, len(c.tokens), 1 << 24):
            t = c.tokens[i : i + (1 << 24)]
            assert (
                t.max() < 131072
                and not (t == MASK).any()
                and c.mask[i : i + (1 << 24)].max() <= 1
            )
        sizes[split] = dict(
            rows=len(c),
            tokens=len(c.tokens),
            longest=int(length.max()),
            mask_conflicts=0,
        )
    return sizes
