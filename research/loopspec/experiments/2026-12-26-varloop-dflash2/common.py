"""Experiment contracts. Import this module before the shared data and metric helpers."""

import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

HERE = Path(__file__).resolve().parent

BASE = HERE.parent / "2026-12-25-raven-huginn-dflash2"
# Reuse the pure token-cache, decontamination and asynchronous W&B helpers
# in this same git tree. No files in the old task root are opened.
sys.path.insert(1, str(BASE))
HOME = Path("/homes/ruoxi07")
RUNTIME_REPO = HOME / "repo/sglang-20261226-varloop-d2"
PUBLISH_REPO = HOME / "repo/sglang-20261226-varloop-publish-r17"
ROLLOUT_REPO = HOME / "repo/sglang-20261226-varloop-rollout-r18"
STAGE1_SHA = "27449088c830976e328e4af2352e2be7f5e793a0"
STAGE2_POOL_SHA = "489690548da6fdadf3912bc08e9acc640fffc9de"
TOOL_REPO = HERE.parents[3]
_publisher = ContextVar("varloop_publisher", default=None)
_rollout = ContextVar("varloop_rollout", default=None)
ROOT = HOME / "experiments/loopspec" / HERE.name
MODELS = HOME / "models"
MODEL = "TML-d24-varloop-research"
TARGET = MODELS / MODEL
MINI = MODELS / "Inkling-2-Mini-DFlash2"
EXPORT = {
    i: MODELS / (MODEL + "-DFlash2" + suffix)
    for i, suffix in [(1, ""), (2, "-onpolicy100k")]
}
SEED = ROOT / "seed-checkpoints/varloop-epoch1"
DATA = {
    1: ROOT / "datasets/varloop-stage1-8192",
    2: ROOT / "datasets/varloop-onpolicy100k",
}
SPEC_SHA = "80b4ffba152e52a64443240e8a666548e28dffb5"
PRESET = (
    HOME
    / "repo/SpecForge-varloop-test/specforge/config/draft/presets/varloop-dflash2.yaml"
)
BOS, MODEL_ROLE, TEXT, END, THINK, EOM, MASK = (
    200028,
    200001,
    200004,
    200006,
    200008,
    200010,
    200056,
)
STOPS = [END, EOM]
VOCAB, MAX_LEN, EFFORT = 200058, 8192, 0.9
DEPTHS = (3, 4, 5)


def taps(r):
    if type(r) is not int or r not in DEPTHS:
        raise ValueError(f"Unsupported loop depth {r}")
    return [5, 5 + 6 * r, 5 + 12 * r, 12 + 12 * r]


SPECS = {
    "varloop": {
        "model_key": "varloop",
        "model_name": MODEL,
        "config_file": PRESET,
        "target": TARGET,
        "wandb_project": "varloop-dflash2",
        "max_length": MAX_LEN,
        "mask_token_id": MASK,
        "vocab_size": VOCAB,
        "bos_token_id": BOS,
        "stops": STOPS,
        "hidden_size": 2304,
        "physical_layers": 24,
    }
}

SOURCE_JSONL_PATH = Path(
    "/homes/ruoxi07/repo/SpecForge/cache/dataset/perfectblend_train.jsonl"
)
SOURCE_SHA = "0aa633c56ccbe3262c33d4c864443bdf83eb405ecaf5b1bdd4eab573b9436771"
SOURCE_ROWS = 1420909
DEMO_PATH = Path(
    "/homes/ruoxi07/repo/SpecForge/cache/dataset/perfectblend_demo_175k_seed42.jsonl"
)
FIXTURES_DIR = Path("/homes/ruoxi07/lcs-lcsh-20261202/e38")
INKLING_FIXTURE = Path(
    "/homes/ruoxi07/experiments/loopspec/2026-12-03-specforge-full-dflash-2k/fixtures/inkling-reference-fixture.json"
)
BENCH_ROOT = Path(
    "/homes/ruoxi07/experiments/loopspec/2026-12-13-floodgates-lcsh-matrix"
)
BENCH_DATA_DIR = BENCH_ROOT / "assets/datasets"
LOOPVQ_HUB = Path(
    "/homes/ruoxi07/experiments/loopvq/2026-11-23-reproduction/cache/huggingface/hub"
)
EVAL_DATASETS = {
    "GSM8K": (
        LOOPVQ_HUB
        / "datasets--openai--gsm8k/snapshots/740312add88f781978c0658806c59bc2815b9866/main/test-00000-of-00001.parquet",
        "question",
        1319,
    ),
    "MATH-500": (
        LOOPVQ_HUB
        / "datasets--HuggingFaceH4--MATH-500/snapshots/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be/test.jsonl",
        "problem",
        500,
    ),
    "AIME25": (
        Path(
            "/homes/ruoxi07/.cache/huggingface/hub/datasets--math-ai--aime25/snapshots/563bb8404243c5f09de6ec262f2db674fe5bce9b/test.jsonl"
        ),
        "problem",
        30,
    ),
    "HumanEval": (
        BENCH_DATA_DIR / "humaneval/openai_humaneval/test-00000-of-00001.parquet",
        "prompt",
        164,
    ),
    "MBPP": (
        BENCH_DATA_DIR / "mbpp/full/test-00000-of-00001.parquet",
        "text",
        500,
    ),
    "BBH": (
        BENCH_DATA_DIR / "bbh",
        "input",
        6511,
    ),
    "MT-Bench": (
        BENCH_DATA_DIR / "mt-bench.jsonl",
        "turns",
        80,
    ),
}


def get_spec(model_key: str) -> dict:
    if model_key not in SPECS:
        raise ValueError(f"Unknown model_key={model_key!r}; expected {list(SPECS)}")
    return dict(SPECS[model_key])


def read(path):
    return json.loads(Path(path).read_text())


def sha(path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def hashes(folder):
    return {
        str(p.relative_to(folder)): sha(p)
        for p in sorted(Path(folder).rglob("*"))
        if p.is_file()
    }


def save(path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".partial.{os.getpid()}")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def cluster_digest(cluster):
    """Fresh capture ports and PIDs may change between reload and the formal run."""
    stable = {
        key: cluster[key] for key in ("source", "draft", "stage", "storage", "mode")
    }
    stable["devices"] = [node["uuids"] for node in cluster["nodes"]]
    return hashlib.sha256(json.dumps(stable, sort_keys=True).encode()).hexdigest()


def revision(repo):
    return subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()


def checked_revision(repo, branch):
    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(repo), *args], text=True
        ).strip()

    assert Path(git("rev-parse", "--show-toplevel")).resolve() == repo
    assert git("branch", "--show-current") == branch
    assert not git("status", "--porcelain", "--untracked-files=all")
    return revision(repo)


@contextmanager
def pipeline_scope(action):
    """Allow the separate publisher only for the lifetime of its publish command."""
    if TOOL_REPO == RUNTIME_REPO:
        yield
        return
    if action != "publish" or TOOL_REPO != PUBLISH_REPO:
        raise PermissionError("Separate checkout is reserved for Stage 1 publish")
    token = _publisher.set(checked_revision(TOOL_REPO, "loopspec-test"))
    try:
        yield
    finally:
        _publisher.reset(token)


@contextmanager
def rollout_scope(action):
    """Keep the pool/runtime identity separate from the generation tool."""
    if TOOL_REPO == RUNTIME_REPO:
        yield
        return
    if TOOL_REPO != ROLLOUT_REPO or action not in ("generate", "build"):
        raise PermissionError("Separate rollout checkout may only generate or build")
    token = _rollout.set(checked_revision(TOOL_REPO, "loopspec-test"))
    try:
        yield
    finally:
        _rollout.reset(token)


def provenance():
    require_environment()
    import sglang
    import specforge

    sf, sg = (Path(os.environ[n]).resolve() for n in ("D2_SPEC", "D2_REPO"))
    assert Path(specforge.__file__).resolve() == sf / "specforge/__init__.py"
    assert Path(sglang.__file__).resolve() == sg / "python/sglang/__init__.py"
    assert checked_revision(sf, "test") == SPEC_SHA
    runtime_sha = checked_revision(sg, "loopspec-test")
    if TOOL_REPO != sg:
        if TOOL_REPO == ROLLOUT_REPO:
            assert runtime_sha == STAGE2_POOL_SHA
            tool_sha = _rollout.get()
        else:
            assert TOOL_REPO == PUBLISH_REPO and runtime_sha == STAGE1_SHA
            tool_sha = _publisher.get()
        assert tool_sha == checked_revision(TOOL_REPO, "loopspec-test")
        # All server subprocesses use python -m from the training checkout.
        assert os.environ["PYTHONPATH"].split(os.pathsep) == [
            str(sf),
            str(sg / "python"),
        ]
    else:
        assert HERE.is_relative_to(sg)
    return {
        "specforge": specforge.__file__,
        "sglang": sglang.__file__,
        "specforge_sha": SPEC_SHA,
        "sglang_sha": runtime_sha,
        "python": sys.executable,
        "versions": {
            n: importlib.metadata.version(n)
            for n in (
                "torch",
                "triton",
                "transformers",
                "flashinfer-python",
                "liger-kernel",
                "wandb",
            )
        },
    }


def require_environment() -> None:
    if (
        not __debug__
        or Path(os.environ["D2_ROOT"]).resolve() != ROOT
        or Path.cwd() != RUNTIME_REPO
        or Path(os.environ["D2_REPO"]).resolve() != RUNTIME_REPO
        or (
            TOOL_REPO != RUNTIME_REPO
            and _publisher.get() is None
            and _rollout.get() is None
        )
        or Path(os.environ["D2_SPEC"]).resolve() != HOME / "repo/SpecForge-varloop-test"
    ):
        raise RuntimeError("Wrong root, checkout, or Python optimization mode")
    for key in (
        "TMPDIR",
        "TORCHINDUCTOR_CACHE_DIR",
        "TRITON_CACHE_DIR",
        "HF_HOME",
        "HF_DATASETS_CACHE",
    ):
        if not Path(os.environ.get(key, "/missing")).is_relative_to(ROOT):
            raise RuntimeError(f"{key} must be within {ROOT}")


def tokenizer(model_key="varloop"):
    from transformers import PreTrainedTokenizerFast

    get_spec(model_key)
    tok = PreTrainedTokenizerFast.from_pretrained(str(TARGET), local_files_only=True)
    tok.chat_template = (TARGET / "chat_template.jinja").read_text()
    for name, i in zip(
        (
            "begin_of_text",
            "message_model",
            "content_text",
            "content_model_end_sampling",
            "content_thinking",
            "end_message",
            "unused_200056",
        ),
        (BOS, MODEL_ROLE, TEXT, END, THINK, EOM, MASK),
        strict=True,
    ):
        assert tok.encode("<|" + name + "|>", add_special_tokens=False) == [i], name
    return tok


def render(tok, msgs):
    ids = tok.apply_chat_template(
        msgs,
        reasoning_effort=EFFORT,
        tokenize=True,
        add_generation_prompt=False,
        return_dict=False,
    )
    if not ids or ids[0] != BOS:
        ids = [BOS, *ids]
    assert ids.count(BOS) == 1
    return ids


def serialize_conversation(model_key, tok, msgs):
    """Mark full native generation spans, including the assistant role and EOS."""
    get_spec(model_key)
    if any(
        m["role"] not in {"user", "system", "assistant"} or "<|" in m["content"]
        for m in msgs
    ):
        return [], []
    ids = render(tok, msgs)
    labels = []
    active = False
    for t in ids:
        if t == MODEL_ROLE:
            active = True
        labels.append(int(active))
        if t == END:
            assert active
            active = False
    assert not active and ids.count(END) == sum(m["role"] == "assistant" for m in msgs)
    return ids, labels


def serialize_prompt(tok, msgs):
    assert msgs[-1]["role"] == "user" and all("<|" not in m["content"] for m in msgs)
    ids = render(tok, msgs)
    assert ids[-1] == EOM and MASK not in ids and max(ids) < VOCAB
    return ids


class TokenCache:
    def __init__(self, path, split="train"):
        import numpy as np

        self.path = Path(path)
        self.manifest = json.loads((self.path / "manifest.json").read_text())
        if not self.manifest["complete"]:
            raise ValueError("Incomplete token cache")
        self.index = np.load(self.path / f"{split}.index.npy", mmap_mode="r")
        self.tokens = np.memmap(
            self.path / f"{split}.tokens.bin", mode="r", dtype=np.uint32
        )
        self.mask = np.memmap(self.path / f"{split}.mask.bin", mode="r", dtype=np.uint8)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        import numpy as np
        import torch

        start, length, source_line = self.index[i]
        depth = int(source_line) % 10 if self.manifest["metadata"]["stage"] == 2 else 3
        if depth not in DEPTHS:
            raise ValueError("Invalid depth in cache")
        return {
            "depth": depth,
            "input_ids": torch.from_numpy(
                self.tokens[start : start + length].astype(np.int64)
            ),
            "loss_mask": torch.from_numpy(
                self.mask[start : start + length].astype(np.float32)
            ),
            "sample_id": int(source_line),
        }


def collate(rows):
    import torch

    length = max(len(r["input_ids"]) for r in rows)
    ids = torch.zeros((len(rows), length), dtype=torch.long)
    attention = torch.zeros_like(ids)
    mask = torch.zeros_like(ids, dtype=torch.float32)
    for i, row in enumerate(rows):
        n = len(row["input_ids"])
        ids[i, :n] = row["input_ids"]
        attention[i, :n] = 1
        mask[i, :n] = row["loss_mask"]
    return {
        "input_ids": ids,
        "attention_mask": attention,
        "loss_mask": mask,
        "depths": [r["depth"] for r in rows],
        "sample_ids": [r["sample_id"] for r in rows],
    }


def make_draft(model_key: str, device="cpu", dtype=None, backend="eager"):
    import torch
    from specforge.checkpoint.target import TargetWeights
    from specforge.config.draft.codec import parse_draft
    from specforge.loading import initialize_draft

    spec = get_spec(model_key)
    import yaml

    target = TargetWeights(spec["target"])
    config = parse_draft(
        yaml.safe_load(PRESET.read_text()), target_config=target.config
    )
    return initialize_draft(
        config,
        target=target,
        device=device,
        dtype=dtype or torch.bfloat16,
        backend=backend,
    )


def make_objective(draft, anchors=512, chunk=64, gamma=7.0):
    from specforge.algorithms.objectives import build_objective_model

    return build_objective_model(
        draft,
        name="dflash2",
        options={"num_anchors": anchors, "selector_stop_gradient": False},
        loss={
            "execution": {"chunk_size": chunk, "checkpoint": True},
            "terms": {"selector": {"coefficient": 1.0}},
        },
        weighting={"kind": "exponential", "gamma": gamma},
        frozen_modules=(draft.embed_tokens, draft.lm_head),
        attention_backend="flex_attention",
    )
