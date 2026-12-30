"""Pinned execution contract. No launcher from an earlier experiment is sourced."""

import importlib
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

from audit import HOME, MODEL_SHA, ROOT, SEED, read, sha, state_hash

HERE = Path(__file__).resolve().parent
S = HOME / "repo/sglang-20261230-ouro-lcsh"
F = HOME / "repo/SpecForge-ouro-lcsh-test"
SPEC_SHA = "5188ce7764ae6d26e5ac4074e4e19b3d1428424c"
GATE0_SHA = "8c877d0192430724c067378c9e466ac25b2970cba52a23a3fb668018d71a78da"
OLD = HERE.parent / "2026-12-14-ouro-dflash2-onpolicy100k-anneal"
TAPS = (1, 12, 23, 34, 45)
EXPORT = HOME / "models/Ouro-2.6B-Thinking-LCSH-DFlash2"
FINAL = EXPORT.with_name(EXPORT.name + "-onpolicy100k")


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def provenance():
    if not __debug__ or HERE != S / "research/loopspec/experiments" / ROOT.name:
        raise RuntimeError("requires dedicated checkout and enabled assertions")
    assert os.environ["PYTHONPATH"] == f"{F}:{S}/python"
    for root, branch in ((F, "test"), (S, "loopspec-test")):
        assert (
            root == root.resolve() and git(root, "branch", "--show-current") == branch
        )
        assert not git(root, "status", "--porcelain")
    assert git(F, "rev-parse", "HEAD") == SPEC_SHA
    for name, home in [("specforge", F), ("sglang", S / "python")]:
        assert (
            Path(importlib.util.find_spec(name).origin).resolve().is_relative_to(home)
        )
    assert sha(ROOT / "evidence/gate0.json") == GATE0_SHA
    return {
        "sglang": git(S, "rev-parse", "HEAD"),
        "specforge": SPEC_SHA,
        "audit": GATE0_SHA,
    }


def legacy():
    sys.path.insert(0, str(OLD))
    try:
        module = importlib.import_module("common")
        assert Path(module.__file__).resolve() == OLD / "common.py"
        return module
    finally:
        sys.path.pop(0)


def load_draft(seed=SEED, backend="eager", device="cpu"):
    """Read only model.pt, never rank*.pt or saved scheduler, RNG or optimizer."""
    import torch

    src = read(seed / "complete.json")
    want = (
        MODEL_SHA
        if seed == SEED
        else read(ROOT / "evidence/3A-export.json")["seed_sha"]
    )
    assert seed in (SEED, ROOT / "seed-checkpoints/3A")
    weights = seed / "model.pt"
    assert weights.stat().st_mode & 0o777 == 0o400 and not weights.is_symlink()
    assert sha(weights) == want == src["model_file_sha256"]
    state = torch.load(weights, map_location="cpu", weights_only=True)
    assert state_hash(state) == src["weight_tensor_sha256"]
    base = legacy()
    draft = base.make_draft("ouro-2.6b", device=device, backend=backend)
    objective = base.make_objective(draft)
    assert objective.anchor_sampling == "device"
    params = objective.draft_state(state)
    assert len(state) == len(params) and set(params) == set(draft.state_dict())
    assert {"embed_tokens.weight", "lm_head.weight"}.isdisjoint(params)
    assert (
        not draft.embed_tokens.weight.requires_grad
        and not draft.lm_head.weight.requires_grad
    )
    draft.load_state_dict(params, strict=True)
    return draft, objective
