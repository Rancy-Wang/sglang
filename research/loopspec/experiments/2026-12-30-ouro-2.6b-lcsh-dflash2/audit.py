"""One CPU, read-only inputs. Never deserialize optimizer or RNG into training."""

import hashlib
import json
import os
import re
import shutil
import unicodedata
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

HOME = Path("/homes/ruoxi07")
X = HOME / "experiments/loopspec"
ROOT = X / Path(__file__).resolve().parent.name
OLD = X / "2026-12-04-ouro-dflash2-b8-full"
GEN = X / "2026-12-14-ouro-dflash2-onpolicy100k-anneal"
SEED = ROOT / "seed-checkpoints/step-0013961"
SOURCE = OLD / "checkpoints/full-epoch1-plan-a-wandb-02/step-0013961"
LEGACY = OLD / "datasets/ouro-full-8192"
THINK = GEN / "datasets/ouro-2.6b-onpolicy100k"
TARGET = HOME / "models/Ouro-2.6B-Thinking"
MANIFEST = {
    LEGACY: "7dda36715b42792f8255c2fb85073e63bbecf93f2b7bbfa81aedd5b1c472f399",
    THINK: "6ba79fdccf0fc7223be4d9fdd30165045543918d2eb34ec09e4f53c9e3e0abe2",
}
MODEL_SHA = "36a485c67e889312d5c0ae849b3531617708f9511836dc896cf26d1b17abc20c"


def read(p):
    return json.loads(p.read_bytes())


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".partial.{os.getpid()}")
    with tmp.open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
    os.link(tmp, path)
    tmp.unlink()


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def keys(path, split):
    index = np.load(path / f"{split}.index.npy", allow_pickle=False)
    return (
        index,
        np.memmap(path / f"{split}.tokens.bin", mode="r", dtype=np.uint32),
        np.memmap(path / f"{split}.mask.bin", mode="r", dtype=np.uint8),
    )


def caches():
    for path, sizes in [(LEGACY, (893469, 1232)), (THINK, (100000, 1024))]:
        m = read(path / "manifest.json")
        assert m["complete"] and sha(path / "manifest.json") == MANIFEST[path]
        assert m["mask_token_id"] == 16 and m["max_length"] == 8192
        required = {
            f"{s}.{f}"
            for s in ("train", "val")
            for f in ("index.npy", "tokens.bin", "mask.bin")
        }
        assert required <= m["artifacts"].keys()
        for name, dig in m["artifacts"].items():
            assert Path(name).name == name and sha(path / name) == dig, name
        sets = []
        for split, n in zip(("train", "val"), sizes, strict=True):
            ix, tok, mask = keys(path, split)
            assert ix.shape == (n, 3) and len(tok) == len(mask)
            assert (
                (ix[:, 0] >= 0).all()
                and (ix[:, 1] >= 32).all()
                and (ix[:, 1] <= 8192).all()
            )
            ends = ix[:, 0] + ix[:, 1]
            assert (ends[:-1] <= ix[1:, 0]).all() and ends[-1] <= len(tok)
            for a in range(0, len(tok), 2**22):
                sl = slice(a, a + 2**22)
                assert not np.any(tok[sl] == 16) and mask[sl].max() <= 1
            sums = np.add.reduceat(mask, ix[:, 0])
            assert sums.min() >= 1
            sets.append(set(ix[:, 2].tolist()))
            assert len(sets[-1]) == n
            print(path.name, split, n, int(ix[:, 1].sum()), "mask_conflicts=0")
        assert sets[0].isdisjoint(sets[1])


def norm(x):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", x)).strip()


def overlap():
    src = read(LEGACY / "manifest.json")
    prompts = GEN / "prompts"
    p = read(prompts / "prompt_manifest.json")
    assert sha(prompts / "val_1200.jsonl") == p["artifacts"]["val_1200.jsonl"]
    ix, tok, mask = keys(THINK, "val")
    table = {int(i): (o, n) for o, n, i in ix}
    users = {}
    prefixes = {}
    with (prompts / "val_1200.jsonl").open() as f:
        for line in f:
            z = json.loads(line)
            i = z["prompt_id"]
            if i not in table:
                continue
            o, n = table[i]
            ids = np.array(z["prompt_ids"], dtype=np.uint32)
            assert np.array_equal(tok[o : o + len(ids)], ids)
            assert (
                ids[-2:].tolist() == [3, 198]
                and not mask[o : o + len(ids) - 2].any()
                and mask[o + len(ids) - 2 : o + n].all()
            )
            u = norm(z["messages"][-1]["content"])
            assert (
                hashlib.sha256(u.encode()).hexdigest() == z["user_key"]
                and u not in users
            )
            users[u] = i
            prefixes[ids[:-2].tobytes()] = i
    assert len(users) == len(prefixes) == 1024
    train, t, m = keys(LEGACY, "train")
    exact = set()
    for start, n, _ in train:
        j = int(m[start : start + n].argmax())
        k = prefixes.get(t[start : start + j].tobytes())
        if k is not None:
            exact.add(k)
    seen = set(train[:, 2].tolist())
    val = set(np.load(LEGACY / "val.index.npy")[:, 2].tolist())
    any_user = set()
    first = set()
    prior = set()
    matched = 0
    aligned = 0
    source = Path(src["source"])
    assert sha(source) == src["source_sha256"]
    with source.open("rb") as f:
        for i, line in enumerate(f):
            if i not in seen and i not in val and i not in table:
                continue
            conv = json.loads(line)["conversations"]
            us = [
                norm(x.get("content", x.get("value", "")))
                for x in conv
                if x.get("role", x.get("from")) in ("user", "human")
            ]
            if i in table:
                assert users[us[0]] == i
                aligned += 1
            hits = [users[u] for u in us if u in users]
            if i in val:
                prior.update(hits)
            if i in seen and hits:
                matched += 1
                any_user.update(hits)
                if us[0] in users:
                    first.add(users[us[0]])
    assert aligned == 1024 and not prior and i + 1 == src["source_rows"]
    dirty = any_user | exact
    return {
        "val": 1024,
        "source_line": len(seen & table.keys()),
        "first_user": len(first),
        "any_user": len(any_user),
        "legacy_matching_rows": matched,
        "token_prefix": len(exact),
        "legacy_val_users": len(prior),
        "contaminated": len(dirty),
        "clean_ids": sorted(table.keys() - dirty),
    }


def generation():
    report = {}
    for split in ("train", "val"):
        base = GEN / "gen/ouro-2.6b/r4-full" / split
        ix, tok, _mask = keys(THINK, split)
        selected = {int(i): (o, n) for o, n, i in ix}
        hist = Counter()
        for shard in range(8):
            s = read(base / f"status_shard_{shard:02}.json")
            assert s["complete"]
            with (base / f"shard_{shard:02}.jsonl").open() as f:
                for line in f:
                    row = json.loads(line)
                    pair = selected.pop(row["prompt_id"], None)
                    if pair is None:
                        continue
                    start, n = pair
                    result = row["output_ids"]
                    assert np.array_equal(
                        tok[start : start + n], (row["prompt_ids"] + result)[:8192]
                    )
                    if row["finish_reason"] == "length":
                        hist[len(result)] += 1
        assert not selected
        report[split] = dict(hist)
    return {
        "length_finish": report,
        "manifest_sampling": {
            k: v
            for k, v in read(THINK / "manifest.json").items()
            if k in ("temperature", "top_p", "max_new_tokens")
        },
    }


def state_hash(state):
    import torch

    h = hashlib.sha256()
    for name, t in sorted(state.items()):
        t = t.detach().cpu().contiguous()
        h.update(name.encode())
        h.update(str((tuple(t.shape), t.dtype)).encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def checkpoint():
    import torch
    from safetensors import safe_open

    meta = read(SOURCE / "complete.json")
    assert (
        meta["step"],
        meta["consumed_samples"],
        meta["epoch_cursor"],
        meta["step_in_epoch"],
    ) == (13961, 893469, 1, 0)
    assert (
        meta["recipe"]["data_manifest_sha256"] == MANIFEST[LEGACY]
        and not meta["recipe"]["smoke"]
    )
    cfg = read(TARGET / "config.json")
    assert cfg["num_hidden_layers"] == 48 and cfg["total_ut_steps"] == 4
    c = read(SOURCE / "canonical/config.json")
    spec = c["spec_config"]
    assert spec["target_features"] == {
        "hidden_size": 2048,
        "mask_token_id": 16,
        "target_layer_ids": [1, 12, 23, 34, 45],
    }
    assert (
        spec["block"]["block_size"],
        spec["selector_rank"],
        spec["selector_top_k"],
    ) == (8, 256, 16)
    assert c["conv_configs"]["default"] == {
        "type": "grouped_causal",
        "kernel_size": 2,
        "group_size": 16,
    }
    assert c["attention_configs"]["sliding_attention"]["sliding_window"] == 2048
    files = {
        "canonical/config.json",
        "canonical/model.safetensors",
        "model.pt",
        "complete.json",
        *(f"rank{i}.pt" for i in range(8)),
    }
    assert files == {
        str(p.relative_to(SOURCE)) for p in SOURCE.rglob("*") if p.is_file()
    }
    hashes = {}
    for name in sorted(files):
        p = SOURCE / name
        assert p.is_file() and not p.is_symlink() and p.stat().st_size > 0
        hashes[name] = sha(p)
        if name.endswith(".pt"):
            with zipfile.ZipFile(p) as f:
                assert f.testzip() is None
    assert hashes["model.pt"] == MODEL_SHA == meta["model_file_sha256"]
    state = torch.load(SOURCE / "model.pt", map_location="cpu", weights_only=True)
    assert state_hash(state) == meta["weight_tensor_sha256"]
    with safe_open(
        SOURCE / "canonical/model.safetensors", framework="pt", device="cpu"
    ) as f:
        assert len(f.keys()) > 0
        for name in sorted(f.keys()):
            assert torch.isfinite(f.get_tensor(name)).all()
    print("checkpoint verified", hashes, meta["weight_tensor_sha256"])
    if not SEED.exists():
        SEED.mkdir(parents=True)
        for name in (
            "complete.json",
            "model.pt",
            "canonical/config.json",
            "canonical/model.safetensors",
        ):
            dst = SEED / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            with (SOURCE / name).open("rb") as a, dst.open("xb") as b:
                shutil.copyfileobj(a, b, 2**20)
            dst.chmod(0o400)
        (SEED / "canonical").chmod(0o500)
        SEED.chmod(0o500)
    for name in (
        "complete.json",
        "model.pt",
        "canonical/config.json",
        "canonical/model.safetensors",
    ):
        assert (
            sha(SEED / name) == hashes[name]
            and (SEED / name).stat().st_mode & 0o777 == 0o400
        )
    return hashes


if __name__ == "__main__":
    assert __debug__ and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    out = ROOT / "evidence"
    report = {"inputs": {p.name: h for p, h in MANIFEST.items()}}
    caches()
    report["checkpoint"] = checkpoint()
    for name, check in (("generation", generation), ("overlap", overlap)):
        report[name] = check()
        print(name, {k: v for k, v in report[name].items() if k != "clean_ids"})
    save(out / "gate0.json", report)
    print("Gate 0 integrity checked. Use only clean_ids for independent validation.")
