"""CPU checkpoint identity, template, BF16 precision and smoke artifact checks."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import shutil

from common import (
    CONFIG,
    MASK,
    RAW,
    MODEL,
    OVERRIDES,
    TAPS,
    TOKENIZER_JSON_SHA,
    VIEW,
    hashes,
    make_draft,
    prompt,
    provenance,
    read,
    save,
    sha,
    tokenizer,
)

EXPECTED = {
    "config.json": "d2d086f5949598a043a00d70e2c28c45305bca7703682de3e4f990a7fd3279a4",
    "generation_config.json": "55535fcf0e43be7b7968d51a4223182316000b2799c46d75037c23dcca2e467d",
    "chat_template.jinja": "a0d00f1c12035773c95fe370ef27da2f29da3f8210be3cea5e9d19dcdd56a302",
    "model.safetensors": "207483664dfef54c4c4438863260d3ba423bf3d6009b43fe84264b281e9fda23",
    "tokenizer.json": TOKENIZER_JSON_SHA,
}


def target_view():
    source = read(RAW / "config.json")
    assert source["n_recurrent_loops"] == 2 and source["num_hidden_layers"] == 72
    assert {key: sha(RAW / key) for key in EXPECTED} == EXPECTED
    assert read(RAW / "generation_config.json")["eos_token_id"] == [2, 11]
    expected = dict(source, **OVERRIDES)
    links = [
        "generation_config.json",
        "model.safetensors",
        "chat_template.jinja",
        "tokenizer_config.json",
        "tokenizer.json",
        "special_tokens_map.json",
    ]
    if not VIEW.exists():
        tmp = VIEW.with_name(f"{VIEW.name}-{os.getpid()}")
        tmp.mkdir()
        save(tmp / "config.json", expected)
        (tmp / "config.json").chmod(0o444)
        for name in links:
            (tmp / name).symlink_to(RAW / name)
        tmp.chmod(0o555)
        tmp.rename(VIEW)
    assert VIEW.resolve() != RAW.resolve() and read(VIEW / "config.json") == expected
    for name in links:
        assert (VIEW / name).samefile(RAW / name)


def export(directory, output):
    """Standalone conversion never copies target tables or mask_embedding.pt."""
    from safetensors import safe_open

    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("convert.py")),
            "export",
            "--converter",
            "sglang",
            "--checkpoint",
            str(directory),
            "--target-model",
            str(VIEW),
            "--output-dir",
            str(output),
        ],
        check=True,
    )
    meta = read(output / "config.json")
    d = meta["dflash_config"]
    assert (
        meta["architectures"] == ["DFlash2DraftModel"]
        and meta["num_hidden_layers"] == 5
    )
    assert (
        d["target_layer_ids"] == TAPS
        and d["mask_token_id"] == MASK
        and d["block_size"] == 8
    )
    assert (d["selector_rank"], d["selector_top_k"], d["output_multiplier"]) == (
        256,
        32,
        1,
    )
    assert (
        meta["num_attention_heads"],
        meta["num_key_value_heads"],
        meta["head_dim"],
    ) == (20, 5, 128)
    assert meta["sliding_window"] == 2048 and meta["is_causal"] is False
    assert not (output / "mask_embedding.pt").exists()
    weights = list(output.glob("*.safetensors"))
    assert weights
    for path in weights:
        with safe_open(path, framework="pt", device="cpu") as f:
            assert not any(
                k.endswith(("embed_tokens.weight", "lm_head.weight")) for k in f.keys()
            )
    for name in [
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
    ]:
        shutil.copyfile(RAW / name, output / name)
        assert sha(output / name) == sha(RAW / name)
    return hashes(output)


def inputs(tok):
    from tokenizers import Tokenizer

    raw = Tokenizer.from_file(str(RAW / "tokenizer.json"))

    def make(text):
        messages = [dict(role="user", content=text)]
        ids = prompt(tok, messages)
        rendered = tok.apply_chat_template(
            messages, tokenize=False, enable_thinking=True, add_generation_prompt=True
        )
        assert raw.encode(rendered, add_special_tokens=False).ids == ids
        return ids

    out = {"short": make("What is 17 + 25? Return only the number.")}
    for n in (1020, 1023, 1024, 1025, 2044, 2047, 2048, 2049):
        # Use the real template. A space-delimited repeated word adds one token.
        q = "\nWhat is the word in the list? Reply with the word."
        count = n - len(make(" apple" * 8 + q)) + 8
        ids = make(" apple" * count + q)
        assert len(ids) == n, (n, len(ids))
        out[str(n)] = ids
    return out


def prepare(dest):
    import torch
    import yaml
    from specforge.checkpoint import save_draft
    from specforge.checkpoint.target import TargetWeights
    from specforge.loading import load_draft

    info = provenance()
    print(info, flush=True)
    target_view()
    assert yaml.safe_load(
        (
            Path(os.environ["D2_SPEC"])
            / "specforge/config/draft/presets/dory-1.0-4b-dflash2.yaml"
        ).read_text()
    ) == read(CONFIG)
    save(dest / "inputs.json", inputs(tokenizer()))
    store = TargetWeights(VIEW)
    assert len(store.metadata) == 507
    s = store.read("lm_head.logit_scale").float()
    assert s.shape == (131072,) and (s > 0).all() and s.isfinite().all()
    err = norm = 0.0
    for name in ("embed_tokens", "lm_head"):
        ref = store.resolve(name)
        assert ref.info.shape == (131072, 2560)
        for start in range(0, len(s), 4096):
            rows = slice(start, start + 4096)
            region = (rows, slice(None))
            src = store.read(ref.key, region).float()
            expected = (
                src * 2560**0.5
                if name == "embed_tokens"
                else src * (s[rows, None] / (0.0177 * 2560**0.5))
            )
            actual = ref.read(region)
            assert torch.equal(expected.bfloat16(), actual) and actual.isfinite().all()
            if name == "lm_head":
                err += (actual.float() - expected).square().sum().item()
                norm += expected.square().sum().item()
    rel = (err / norm) ** 0.5
    assert (
        rel < 0.004
        and store.read(
            "backbone.embeddings.weight", (slice(MASK, MASK + 1), slice(None))
        )
        .float()
        .norm()
        > 0
    )
    torch.manual_seed(42)
    model = make_draft(MODEL)
    canonical = dest / "canonical"
    save_draft(model, canonical)
    restored = load_draft(canonical, target=VIEW, dtype=torch.bfloat16)
    for name, weight in model.named_parameters():
        assert torch.equal(weight, restored.get_parameter(name)), name
    del model, restored
    checks = export(canonical, dest / "smoke")
    save(
        dest / "cpu.json",
        dict(
            **info,
            checkpoint=EXPECTED,
            relative_l2=rel,
            mask=MASK,
            canonical=hashes(canonical),
            smoke=checks,
        ),
    )
    print("CPU preflight OK", rel, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    a.dest.mkdir(parents=True, exist_ok=False)
    prepare(a.dest)
