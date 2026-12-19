"""Shared Dory recipe, frozen target view and cache readers."""

import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ["D2_ROOT"])
DORY = HERE.parent / "2026-12-19-dory-loop4"
RAW = Path(os.environ["M"])
VIEW = ROOT / "target-r4"
LEGACY_DATA_DIR = ROOT / "datasets/epoch1"
MODEL = "dory-4b"
TAPS = [7, 47, 67, 87, 94]
MASK = 18
STOPS = [2, 11]
OVERRIDES = dict(
    n_recurrent_loops=4, recurrent_kv_cache_mode="per_loop", post_kv_repeats=1
)
SPECFORGE_BASE_SHA = "f13a31bf0f0209c0c06a7b8928b3d126ae879156"
SPEC_SHA = "74ba268618455eeee36bdbfee3d99aea989c2bef"
TOKENIZER_JSON_SHA = "623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7"
CONFIG = HERE / "dory-4b-dflash2.json"
PROJECT = "dory-1.0-4b-dflash2"
STAGE1 = RAW.with_name("NVIDIA-Nemotron-Labs-Dory1.0-4B-DFlash2")
STAGE2 = STAGE1.with_name(STAGE1.name + "-onpolicy100k")


def get_spec(model_key=MODEL):
    assert model_key == MODEL
    return dict(
        target=str(VIEW),
        model_name=RAW.name,
        total_ut_steps=4,
        physical_layers=72,
        taps=TAPS,
        config_file=CONFIG.name,
        wandb_project=PROJECT,
        epoch1_model=STAGE1,
        export_dir=STAGE2,
    )


def read(path):
    return json.loads(Path(path).read_text())


def hashes(folder):
    return {
        str(p.relative_to(folder)): sha(p)
        for p in sorted(folder.rglob("*"))
        if p.is_file()
    }


def revision(repo):
    return subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()


def provenance():
    import specforge, sglang

    sf, sg = (Path(os.environ[n]).resolve() for n in ("D2_SPEC", "D2_REPO"))
    assert Path(specforge.__file__).resolve() == sf / "specforge/__init__.py"
    assert Path(sglang.__file__).resolve() == sg / "python/sglang/__init__.py"
    assert revision(sf) == SPEC_SHA and HERE.is_relative_to(sg)
    for repo, branch in [(sf, "test"), (sg, "loopspec-test")]:
        assert (
            subprocess.check_output(
                ["git", "-C", str(repo), "branch", "--show-current"], text=True
            ).strip()
            == branch
        )
        assert not subprocess.check_output(
            ["git", "-C", str(repo), "status", "--porcelain"]
        )
    return dict(
        specforge=specforge.__file__,
        sglang=sglang.__file__,
        specforge_sha=SPEC_SHA,
        sglang_sha=revision(sg),
        python=sys.executable,
        versions={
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
    )


def tokenizer():
    from sglang.srt.utils.hf_transformers import get_tokenizer

    tok = get_tokenizer(str(RAW))
    assert tok.chat_template == (RAW / "chat_template.jinja").read_text()
    vocab = tok.get_vocab()
    assert [vocab[k] for k in ("<think>", "</think>", "<|im_end|>")] == [12, 13, 11]
    assert vocab.get("<|MASK|>", vocab.get("<SPECIAL_18>")) == MASK
    return tok


def prompt(tok, msgs):
    text = tok.apply_chat_template(
        msgs, tokenize=False, enable_thinking=True, add_generation_prompt=True
    )
    ids = tok.encode(text, add_special_tokens=False)
    assert text.endswith("<think>\n") and 12 in ids and MASK not in ids
    return ids


PERFECTBLEND_PARQUET_DIR = Path(
    "/homes/ruoxi07/.cache/huggingface/hub/datasets--mlabonne--open-perfectblend/snapshots/"
    "af60f3c18201652a83a93f46fcfee1b646ba3df7/data"
)
DEMO_PATH = Path(
    "/homes/ruoxi07/repo/SpecForge/cache/dataset/perfectblend_demo_175k_seed42.jsonl"
)
SOURCE_JSONL_PATH = Path(
    "/homes/ruoxi07/repo/SpecForge/cache/dataset/perfectblend_train.jsonl"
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


def sha(path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def save(path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".partial.{os.getpid()}")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def require_environment() -> None:
    for key in (
        "TMPDIR",
        "TORCHINDUCTOR_CACHE_DIR",
        "TRITON_CACHE_DIR",
        "HF_HOME",
        "HF_DATASETS_CACHE",
    ):
        if not Path(os.environ.get(key, "/missing")).is_relative_to(ROOT):
            raise RuntimeError(f"{key} must be within {ROOT}")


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
        return {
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
        "sample_ids": [r["sample_id"] for r in rows],
    }


def make_draft(model_key: str, device="cpu", dtype=None, backend="eager"):
    import torch
    from specforge.config.draft.codec import parse_draft
    from specforge.loading import initialize_draft
    from specforge.checkpoint.target import TargetWeights

    spec = get_spec(model_key)
    config = parse_draft(
        json.loads(Path(__file__).with_name(spec["config_file"]).read_text()),
        target_config=None,
    )
    return initialize_draft(
        config,
        target=TargetWeights(
            spec["target"],
            keys={
                "embed_tokens": "backbone.embeddings.weight",
                "lm_head": "lm_head.weight",
            },
        ),
        device=device,
        dtype=dtype or torch.bfloat16,
        backend=backend,
    )


def make_objective(draft, anchors=512, chunk=256):
    from specforge.algorithms.objectives import build_objective_model

    return build_objective_model(
        draft,
        name="dflash2",
        options={"num_anchors": anchors, "selector_stop_gradient": False},
        loss={
            "execution": {"chunk_size": chunk, "checkpoint": False},
            "terms": {"selector": {"coefficient": 1.0}},
        },
        weighting={"kind": "exponential", "gamma": 7.0},
        frozen_modules=(draft.embed_tokens, draft.lm_head),
        attention_backend="flex_attention",
    )
