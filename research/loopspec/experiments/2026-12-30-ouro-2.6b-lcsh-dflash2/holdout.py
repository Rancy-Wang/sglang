"""Audit the original two caches. Keep whole connected components out of model selection."""

import hashlib
import json
import os
from array import array
from collections import defaultdict
from pathlib import Path

from audit import GEN, LEGACY, ROOT, SEED, TARGET, THINK, keys, norm, read, save, sha
from contract import load_draft, provenance


def split_groups(source, n, train, legacy, policy, users):
    # Include even discarded conversations as bridges. No raw content in evidence.
    parent = array("I", range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first = {}
    skipped = set()
    matched = 0
    with source.open("rb") as f:
        for i, line in enumerate(f):
            conv = json.loads(line)["conversations"]
            turns = [
                norm(x.get("content", x.get("value", "")))
                for x in conv
                if x.get("role", x.get("from")) in ("human", "user")
            ]
            if i in users:
                assert hashlib.sha256(turns[0].encode()).hexdigest() == users[i]
                matched += 1
            if not turns or not turns[0]:
                skipped.add(i)
            for u in turns:
                if u:
                    key = hashlib.sha256(u.casefold().encode()).digest()
                    a, b = find(i), find(first.setdefault(key, i))
                    parent[max(a, b)] = min(a, b)
    assert i + 1 == n and matched == len(users)
    excluded = {find(i) for i in train}
    members = defaultdict(list)
    policy_roots = {find(i) for i in policy}
    eligible_policy = [
        i for i in policy if find(i) not in excluded and i not in skipped
    ]
    for idx, i in enumerate(legacy):
        k = find(i)
        if k not in excluded and k not in policy_roots and i not in skipped:
            members[k].append(idx)
    # Deterministic partition before any labels or scores are looked at.
    groups = {"pilot": [], "blind": []}
    for k, rows in sorted(members.items()):
        side = (
            "pilot"
            if hashlib.sha256(f"ouro30:{k}".encode()).digest()[0] < 128
            else "blind"
        )
        groups[side].append({"group": k, "rows": rows})
    return {
        "groups": groups,
        "eligible_policy_ids": eligible_policy,
        "counts": {s: sum(len(x["rows"]) for x in g) for s, g in groups.items()},
    }


def partition():
    prior = read(LEGACY / "manifest.json")
    source = Path(prior["source"])
    assert sha(source) == prior["source_sha256"]

    def ids(path, split):
        return [int(x) for x in keys(path, split)[0][:, 2]]

    val, op = ids(LEGACY, "val"), ids(THINK, "val")
    legacy_train = set(ids(LEGACY, "train"))
    ontrain = set(ids(THINK, "train"))
    prompts = GEN / "prompts"
    art = read(prompts / "prompt_manifest.json")["artifacts"]
    users = {}
    for name, selected in [("train_105k.jsonl", ontrain), ("val_1200.jsonl", set(op))]:
        assert sha(prompts / name) == art[name]
        with (prompts / name).open() as f:
            for line in f:
                z = json.loads(line)
                if z["prompt_id"] in selected:
                    users[z["prompt_id"]] = z["user_key"]
    assert len(users) == 101024
    out = split_groups(
        source, prior["source_rows"], legacy_train | ontrain, val, op, users
    )
    print(
        "group split",
        out["counts"],
        "onpolicy eligible",
        len(out["eligible_policy_ids"]),
        flush=True,
    )
    assert min(len(x) for x in out["groups"].values()) >= 128
    return out


def check_seed():
    import torch
    from safetensors import safe_open
    from specforge.checkpoint.target import TargetWeights

    draft, obj = load_draft()
    state = draft.state_dict()
    evidence = read(ROOT / "evidence/gate0.json")["checkpoint"]
    p = SEED / "canonical/model.safetensors"
    assert sha(p) == evidence["canonical/model.safetensors"]
    with safe_open(p, framework="pt", device="cpu") as f:
        assert set(state) == set(f.keys())
        for k in state:
            x = f.get_tensor(k)
            assert x.dtype == state[k].dtype and torch.equal(x, state[k]), k
    store = TargetWeights(str(TARGET))
    for key, layer in (
        ("model.embed_tokens.weight", draft.embed_tokens),
        ("lm_head.weight", draft.lm_head),
    ):
        assert torch.equal(store.read(key).to(layer.weight.dtype), layer.weight)
    assert obj.anchor_sampling == "device" and len(state) == 81
    print("strict warm start + canonical + target OK", len(state), flush=True)
    return {
        "strict_keys": len(state),
        "model": evidence["model.pt"],
        "bindings": ["embed_tokens", "lm_head"],
    }


if __name__ == "__main__":
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    src = provenance()
    evidence = ROOT / "evidence"
    save(evidence / "holdout.json", {"source": src, **partition()})
    save(evidence / "warm-start.json", {"source": src, **check_seed()})
