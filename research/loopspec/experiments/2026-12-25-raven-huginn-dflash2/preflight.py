"""CPU checkpoint identity, binding accuracy, and standalone SGLang export checks."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

from common import (
    HERE,
    OVERRIDES,
    SPEC_SHA,
    get_spec,
    hashes,
    make_draft,
    provenance,
    read,
    runtime_target,
    save,
    serialize_prompt,
    sha,
    tokenizer,
)


def export(model_key, directory, output):
    """Standalone conversion never copies target tables or mask_embedding.pt."""
    from safetensors import safe_open

    spec = get_spec(model_key)
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    subprocess.run(
        [
            sys.executable,
            str(HERE / "convert.py"),
            "export",
            "--converter",
            "sglang",
            "--checkpoint",
            str(directory),
            "--target-model",
            str(spec["target"]),
            "--output-dir",
            str(output),
        ],
        check=True,
    )
    meta = read(output / "config.json")
    d = meta["dflash_config"]
    assert meta["architectures"] == ["DFlash2DraftModel"]
    assert meta["num_hidden_layers"] == 5
    assert d["target_layer_ids"] == spec["taps"]
    assert d["mask_token_id"] == spec["mask_token_id"]
    assert d["block_size"] == 8
    assert d["selector_rank"] == 256
    assert d["selector_top_k"] == spec["selector_top_k"]
    assert d["output_multiplier"] == 1
    assert (
        meta["num_attention_heads"],
        meta["num_key_value_heads"],
        meta["head_dim"],
    ) == (
        spec["num_attention_heads"],
        spec["num_key_value_heads"],
        spec["head_dim"],
    )
    assert meta["sliding_window"] == 2048 and meta["is_causal"] is False
    if model_key == "huginn":
        assert meta["max_position_embeddings"] == 4096
    else:
        assert meta["rope_scaling"]["rope_type"] == "llama3"
    assert not (output / "mask_embedding.pt").exists()
    weights = list(output.glob("*.safetensors"))
    assert weights
    for path in weights:
        with safe_open(path, framework="pt", device="cpu") as f:
            assert not any(
                k.endswith(("embed_tokens.weight", "lm_head.weight")) for k in f.keys()
            )
    for name in (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
    ):
        src = spec["target"] / name
        if src.exists():
            shutil.copyfile(src, output / name)
            assert sha(output / name) == sha(src)
    return hashes(output)


def make_inputs(model_key, tok):
    def make(text):
        return serialize_prompt(model_key, tok, [dict(role="user", content=text)])

    out = {"short": make("What is 17 + 25? Reply with only the number.")}
    for n in (1025, 2049):
        q = "\nWhat word repeats above? Reply with that single word."
        base_len = len(make(" apple" * 8 + q))
        count = max(8, 8 + (n - base_len))
        ids = make(" apple" * count + q)
        # Adjust iteratively if BPE merges shift length by a few tokens.
        for _ in range(16):
            if len(ids) == n:
                break
            count += n - len(ids)
            ids = make(" apple" * max(1, count) + q)
        if len(ids) != n:
            # Trim/pad inside body before final question to exact token length.
            head = ids[:16]
            tail = tok.encode(q, add_special_tokens=False)
            filler = tok.encode(" apple", add_special_tokens=False)
            body = (filler * n)[: n - len(head) - len(tail)]
            ids = head + body + tail
        assert len(ids) == n and get_spec(model_key)["mask_token_id"] not in ids
        out[str(n)] = ids
    return out


def prepare(model_key, dest):
    import torch
    import yaml
    from specforge.checkpoint import save_draft
    from specforge.checkpoint.target import TargetWeights
    from specforge.loading import load_draft

    spec = get_spec(model_key)
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    info = provenance()
    assert info["specforge_sha"] == SPEC_SHA
    print("preflight", model_key, info, flush=True)
    runtime = runtime_target(spec, prepare=True)

    preset_path = Path(os.environ["D2_SPEC"]) / "specforge/config/draft/presets" / spec["preset_yaml"]
    assert yaml.safe_load(preset_path.read_text()) == read(HERE / spec["config_file"])

    tok = tokenizer(model_key)
    inputs = make_inputs(model_key, tok)
    save(dest / "inputs.json", inputs)

    store = TargetWeights(spec["target"])
    shape = (spec["vocab_size"], spec["hidden_size"])
    scale = float(spec["embed_scale"])
    for name in ("embed_tokens", "lm_head"):
        ref = store.resolve(name)
        assert ref.info.shape == shape, (name, ref.info.shape, shape)
        for start in range(0, spec["vocab_size"], 8192):
            rows = slice(start, min(start + 8192, spec["vocab_size"]))
            region = (rows, slice(None))
            src = store.read(ref.key, region).float()
            expected = (src * scale).to(ref.info.dtype) if (name == "embed_tokens" and scale != 1.0) else store.read(ref.key, region)
            actual = ref.read(region)
            assert torch.equal(expected, actual) and actual.isfinite().all()
        if name == "embed_tokens":
            mask_vec = ref.read((slice(spec["mask_token_id"], spec["mask_token_id"] + 1), slice(None))).float()
            assert torch.isfinite(mask_vec).all() and mask_vec.norm().item() > 0

    wte_tied_equal = None
    if model_key == "huginn":
        wte = store.read("transformer.wte.weight")
        head = store.read("lm_head.weight")
        wte_tied_equal = bool(torch.equal(wte, head))
        assert wte_tied_equal, "Huginn transformer.wte.weight != lm_head.weight"
        freqs = store.read("freqs_cis")
        assert tuple(freqs.shape) == (1, 4096, 1, 48, 2) and freqs.dtype == torch.float32
        del wte, head, freqs

    # Verify initialize -> save -> load -> standalone SGLang export on CPU.
    draft_dir = dest / "tmp-draft"
    export_dir = dest / "tmp-export"
    if draft_dir.exists():
        shutil.rmtree(draft_dir)
    if export_dir.exists():
        shutil.rmtree(export_dir)
    draft = make_draft(model_key, "cpu")
    save_draft(draft, draft_dir)
    restored = load_draft(draft_dir, target=spec["target"], dtype=torch.bfloat16)
    params = sum(p.numel() for p in restored.parameters())
    trainable = sum(p.numel() for p in restored.parameters() if p.requires_grad)
    assert restored.config.draft.spec_config.target_features.target_layer_ids == tuple(spec["taps"])
    exported = export(model_key, draft_dir, export_dir)
    report = dict(
        model_key=model_key,
        source=info,
        overrides=OVERRIDES,
        target=str(spec["target"]),
        runtime_target=str(runtime),
        stops=spec["stops"],
        freqs_cis=[1, 4096, 1, 48, 2] if model_key == "huginn" else None,
        taps=spec["taps"],
        embed_scale=scale,
        wte_tied_equal=wte_tied_equal,
        mask_token_id=spec["mask_token_id"],
        total_params=params,
        trainable_params=trainable,
        export_dir=str(export_dir),
        export_hashes=exported,
        passed=True,
    )
    save(dest / "preflight.json", report)
    print("preflight PASSED", model_key, "trainable_params=", trainable, flush=True)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model-key", choices=["raven", "huginn"], required=True)
    p.add_argument("--dest", type=Path, required=True)
    a = p.parse_args()
    prepare(a.model_key, a.dest)
