"""Experiment-only CLI alias. DFlash2DraftModel uses SGLang's DFLASH worker."""

import hashlib
import json
from pathlib import Path

DRAFT = Path.home() / "models/Ouro-2.6B-Thinking-DFlash2-onpolicy100k"
CONFIG = "defe0d97b7648b5c6440fa4e48816f2e391e86cfaeebfb6c2eadcc5759f35ba0"
WEIGHT = "a93330778835c7962924a322a62b5f57e3a8fc0d513c5d31e4f027b9a2ca5a6c"


def resolve(speculative_algorithm, speculative_draft_model_path, *args, **kwargs):
    if speculative_algorithm != "DFLASH2":
        return None
    if speculative_draft_model_path != str(DRAFT) or DRAFT.resolve() != DRAFT:
        raise ValueError("DFLASH2 requires the reviewed onpolicy100k export")
    raw = (DRAFT / "config.json").read_bytes()
    manifest = json.loads((DRAFT / "export-manifest.json").read_bytes())
    if (
        hashlib.sha256(raw).hexdigest() != CONFIG
        or json.loads(raw)["architectures"] != ["DFlash2DraftModel"]
        or manifest["global_step"] != 4689
        or manifest["artifacts"]["model.safetensors"] != WEIGHT
    ):
        raise ValueError("Wrong DFlash2 architecture or export")
    # The controller verifies the actual weight bytes before every launch.
    return ("DFLASH", speculative_draft_model_path, *args), kwargs


def register():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.arg_groups.speculative_hook._resolve_speculative_algorithm_alias",
        resolve,
        HookType.BEFORE,
    )
