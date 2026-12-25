"""Shared Raven-Llama-3.2 & Huginn-3.5B DFlash2 (block_size=8) registry and helpers."""

import hashlib
import importlib.metadata
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ["D2_ROOT"])
MODELS = Path(os.environ.get("D2_MODELS", str(Path.home() / "models")))
DORY_UTILS = HERE.parent / "2026-12-19-dory-loop4"

SPECFORGE_BASE_SHA = "74ba268618455eeee36bdbfee3d99aea989c2bef"
SPEC_SHA = "cc387c98feab6bc7a8b06d48213d519be604d528"

OVERRIDES = dict(
    mean_recurrence=32,
    post_kv_repeats=1,
    recurrent_init_mode="position",
)

SPECS = {
    "raven": dict(
        model_key="raven",
        model_name="Raven-Llama-3.2",
        target=MODELS / "Raven-Llama-3.2",
        legacy_dflash=MODELS / "Raven-Llama-3.2-DFlash",
        stage1_export=MODELS / "Raven-Llama-3.2-DFlash2",
        stage2_export=MODELS / "Raven-Llama-3.2-DFlash2-onpolicy100k",
        preset_yaml="raven-llama-3.2-dflash2.yaml",
        config_file="raven-llama-3.2-dflash2.json",
        wandb_project="raven-llama-3.2-dflash2",
        total_ut_steps=32,
        physical_layers=14,
        logical_layers=200,
        hidden_size=2048,
        vocab_size=128256,
        embed_scale=1.0,
        tied_embeddings=False,
        taps=[1, 50, 99, 148, 197],
        mask_token_id=128002,
        bos_token_id=128000,
        stops=[128001, 128009],
        selector_top_k=32,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=64,
        max_length=8192,
        capture_context=8256,
        capture_mem_fraction=0.15,
        fixture_name="raven-reference-fixture.json",
        fixture_sha256="0d0aa5c01f31e75a7eb9b3a452cbdc1a56cee82b2493a7434a9f7520931a2f23",
    ),
    "huginn": dict(
        model_key="huginn",
        model_name="Huginn-3.5B",
        target=MODELS / "Huginn-3.5B",
        legacy_dflash=MODELS / "Huginn-3.5B-DFlash",
        stage1_export=MODELS / "Huginn-3.5B-DFlash2",
        stage2_export=MODELS / "Huginn-3.5B-DFlash2-onpolicy100k",
        preset_yaml="huginn-3.5b-dflash2.yaml",
        config_file="huginn-3.5b-dflash2.json",
        wandb_project="huginn-3.5b-dflash2",
        total_ut_steps=32,
        physical_layers=8,
        logical_layers=132,
        hidden_size=5280,
        vocab_size=65536,
        embed_scale=72.6636084983398,
        tied_embeddings=True,
        taps=[1, 33, 65, 97, 129],
        mask_token_id=65516,
        bos_token_id=65504,
        stops=[65505, 65508],
        selector_top_k=16,
        num_attention_heads=40,
        num_key_value_heads=8,
        head_dim=128,
        max_length=4096,
        capture_context=4096,
        capture_mem_fraction=0.30,
        fixture_name="huginn-reference-fixture.json",
        fixture_sha256="7965fb761fb145599d382e98f928be435a9ce87409db632df389d38af3e1f18a",
    ),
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


def runtime_target(spec, *, prepare=False):
    """SGLang unions config and generation_config EOS. Raven shipped both with Huginn IDs."""
    target = spec["target"]
    if spec["model_key"] != "raven":
        return target
    view = ROOT / "runtime-targets" / target.name
    corrected = dict(bos_token_id=128000, eos_token_id=spec["stops"], pad_token_id=128004)
    configs = {name: {**read(target / name), **corrected}
               for name in ("config.json", "generation_config.json")}
    if prepare and not view.exists():
        tmp = view.with_name(f"{target.name}.partial.{os.getpid()}")
        tmp.mkdir(parents=True)
        for path in target.iterdir():
            if path.is_file() and path.name not in configs:
                (tmp / path.name).symlink_to(path)
        for name, config in configs.items():
            save(tmp / name, config)
        tmp.rename(view)
    for name, config in configs.items():
        assert read(view / name) == config
    for path in target.iterdir():
        if path.is_file() and path.name not in configs:
            assert (view / path.name).samefile(path)
    return view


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


def tokenizer(model_key: str):
    """Always use PreTrainedTokenizerFast to avoid Raven rope_scaling AutoConfig failure."""
    from transformers import PreTrainedTokenizerFast

    spec = get_spec(model_key)
    tok = PreTrainedTokenizerFast.from_pretrained(
        str(spec["target"]), local_files_only=True
    )
    if model_key == "raven":
        assert len(tok) == 128256
        assert tok.convert_ids_to_tokens(128000) == "<|begin_of_text|>"
        assert tok.convert_ids_to_tokens(128001) == "<|end_of_text|>"
        assert tok.convert_ids_to_tokens(128002) == "<|reserved_special_token_0|>"
        assert tok.convert_ids_to_tokens(128004) == "<|finetune_right_pad_id|>"
        assert tok.convert_ids_to_tokens(128009) == "<|eot_id|>"
    else:
        assert len(tok) == 65536
        assert tok.convert_ids_to_tokens(65504) == "<|begin_text|>"
        assert tok.convert_ids_to_tokens(65505) == "<|end_text|>"
        assert tok.convert_ids_to_tokens(65508) == "<|end_turn|>"
        assert tok.convert_ids_to_tokens(65516) == "<|c_0|>"
    return tok


def serialize_conversation(model_key: str, tok, msgs: list[dict]):
    """Serialize a full conversation into (ids, loss_mask) with assistant-only supervision."""
    if model_key == "raven":
        text = tok.bos_token + "".join(
            "<|start_header_id|>"
            + m["role"]
            + "<|end_header_id|>\n\n"
            + m["content"]
            + "<|eot_id|>"
            for m in msgs
        )
        header = "<|start_header_id|>assistant<|end_header_id|>\n\n"
        end = "<|eot_id|>"
    elif model_key == "huginn":
        text = tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=False, reasoning_effort=0.0
        )
        header = "<|begin_header|>Huginn<|end_header|>\n\n"
        end = "<|end_turn|>"
    else:
        raise ValueError(model_key)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    mask = [0] * len(ids)
    spans = [
        (m.start(1), m.end(1))
        for m in re.finditer(re.escape(header) + "(.*?" + re.escape(end) + ")", text, re.S)
    ]
    for i, (start, stop) in enumerate(enc["offset_mapping"]):
        mask[i] = int(stop > start and any(start >= a and stop <= b for a, b in spans))
    return ids, mask


def serialize_prompt(model_key: str, tok, msgs: list[dict]) -> list[int]:
    """Serialize a prompt ending at the generation turn boundary."""
    if model_key == "raven":
        text = (
            tok.bos_token
            + "".join(
                "<|start_header_id|>"
                + m["role"]
                + "<|end_header_id|>\n\n"
                + m["content"]
                + "<|eot_id|>"
                for m in msgs
            )
            + "<|start_header_id|>assistant<|end_header_id|>\n\n"
        )
    elif model_key == "huginn":
        text = tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, reasoning_effort=0.0
        )
    else:
        raise ValueError(model_key)
    ids = tok.encode(text, add_special_tokens=False)
    mask_id = SPECS[model_key]["mask_token_id"]
    assert mask_id not in ids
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
        json.loads((HERE / spec["config_file"]).read_text()),
        target_config=None,
    )
    return initialize_draft(
        config,
        target=TargetWeights(spec["target"]),
        device=device,
        dtype=dtype or torch.bfloat16,
        backend=backend,
    )


def make_objective(draft, anchors=512, chunk=256, gamma=7.0):
    from specforge.algorithms.objectives import build_objective_model

    return build_objective_model(
        draft,
        name="dflash2",
        options={"num_anchors": anchors, "selector_stop_gradient": False},
        loss={
            "execution": {"chunk_size": chunk, "checkpoint": False},
            "terms": {"selector": {"coefficient": 1.0}},
        },
        weighting={"kind": "exponential", "gamma": gamma},
        frozen_modules=(draft.embed_tokens, draft.lm_head),
        attention_backend="flex_attention",
    )
