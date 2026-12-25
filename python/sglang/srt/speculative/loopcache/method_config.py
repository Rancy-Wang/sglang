# LoopCache method configuration from upstream loopcache/config.py (MIT).

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Checkpoint:
    repo_id: str
    family: str
    depth: int
    draft_depth: int
    core_layers: int


MODELS = {
    "dory-4b": Checkpoint(
        "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16", "dory", 4, 1, 20
    ),
    "ouro-1.4b": Checkpoint("ByteDance/Ouro-1.4B", "ouro", 4, 1, 24),
    "ouro-1.4b-thinking": Checkpoint("ByteDance/Ouro-1.4B-Thinking", "ouro", 4, 1, 24),
    "ouro-2.6b": Checkpoint("ByteDance/Ouro-2.6B", "ouro", 4, 1, 48),
    "ouro-2.6b-thinking": Checkpoint("ByteDance/Ouro-2.6B-Thinking", "ouro", 4, 1, 48),
    "huginn-3.5b": Checkpoint("tomg-group-umd/huginn-0125", "huginn", 32, 4, 4),
    "raven-llama-3.2": Checkpoint(
        "smcleish/Recurrent-Llama-3.2-train-recurrence-32", "raven", 32, 4, 6
    ),
    "raven-olmo-2": Checkpoint(
        "smcleish/Recurrent-OLMo-2-0425-train-recurrence-32", "raven", 32, 4, 6
    ),
    "raven-tinyllama": Checkpoint(
        "smcleish/Recurrent-TinyLlama-3T-train-recurrence-32", "raven", 32, 4, 8
    ),
}


def auto_method(
    name,
    prompt_tokens,
    batch=1,
    kv_tokens=0,
    *,
    min_tokens=None,
    min_batch=None,
    min_kv_tokens=None,
):
    """The TP=1 upstream prompt rule, plus a cohort-wide load trigger."""
    for key, value in (
        ("tokens", min_tokens),
        ("batch", min_batch),
        ("kv_tokens", min_kv_tokens),
    ):
        if value is not None and (type(value) is not int or value <= 0):
            raise ValueError(f"loopcache_cyclic_min_{key} must be a positive integer")
    if min_tokens is None:
        min_tokens = 16384 if name.startswith("ouro-1.4b") else 8192
    if prompt_tokens >= min_tokens:
        return 3
    if batch <= 1:
        return 1
    if min_batch is not None or min_kv_tokens is not None:
        return (
            3 if batch >= (min_batch or 2) and kv_tokens >= (min_kv_tokens or 1) else 1
        )
    # A100 TP=1 paired crossover (128/512/2048 prompt tokens). At two
    # requests only long prefixes amortize the periodic verification work.
    if batch >= 8 or kv_tokens >= 4096:
        return 3
    if batch >= 4 and (name.startswith("ouro-1.4b") or kv_tokens >= 2048):
        return 3
    return 1


def resolve_config(
    name,
    method="auto",
    length=1,
    profile="tuned",
    *,
    confidence_margin=None,
    shallow_layers=None,
    loop_gap=None,
    min_tokens=None,
    min_batch=None,
    min_kv_tokens=None,
    batch=1,
    kv_tokens=0,
):
    if name not in MODELS:
        raise ValueError(f"Unknown model {name!r}")
    if profile not in ("tuned", "uniform"):
        raise ValueError("profile must be tuned or uniform")
    if length < 1:
        raise ValueError("Expected a nonempty prompt")
    model = MODELS[name]
    ouro = model.family == "ouro"
    raven = model.family == "raven"
    dory = model.family == "dory"
    use_shallow_kv = ouro or profile == "uniform"
    confidence = use_shallow_kv
    if confidence_margin is not None:
        if (
            type(confidence_margin) not in (float, int)
            or not isfinite(confidence_margin)
            or confidence_margin < 0
        ):
            raise ValueError("confidence_margin must be finite and nonnegative")
        confidence = True
    if shallow_layers is not None and (
        type(shallow_layers) is not int or not 0 <= shallow_layers <= model.core_layers
    ):
        raise ValueError(
            f"shallow_layers must be an integer from 0 to {model.core_layers}"
        )
    if loop_gap is not None and (
        type(loop_gap) is not int or not 1 <= loop_gap < model.depth
    ):
        raise ValueError(f"loop_gap must be an integer from 1 to {model.depth - 1}")
    if method == "auto":
        if ouro:
            method = auto_method(
                name,
                length,
                batch,
                kv_tokens,
                min_tokens=min_tokens,
                min_batch=min_batch,
                min_kv_tokens=min_kv_tokens,
            )
        else:
            for limit in (min_tokens, min_batch, min_kv_tokens):
                if limit is not None and (type(limit) is not int or limit < 1):
                    raise ValueError(
                        "LoopCache load thresholds must be positive integers"
                    )
            # TP1 A100 calibration, 2048 generated tokens. Huginn already
            # amortizes periodic verification at B1. For Raven and Dory no
            # crossing was observed through B16. Keep the long-prefix rule.
            cutoff = {"huginn": 1, "raven": 17, "dory": 17}[model.family]
            loaded = batch >= (min_batch or cutoff) and kv_tokens >= (
                min_kv_tokens or 0
            )
            method = 2 if loaded or length >= (min_tokens or 8192) else 1
    if str(method) not in ("1", "2", "3"):
        raise ValueError("method must be auto, 1, 2 or 3")
    method = int(method)
    if method != 3 and (shallow_layers is not None or loop_gap is not None):
        raise ValueError("shallow_layers and loop_gap require method 3")
    if shallow_layers == 0:
        if loop_gap is not None:
            raise ValueError("loop_gap requires at least one shallow layer")
        method = 2
    if method == 1:
        options = {
            "draft_depth": 1 if raven else model.draft_depth,
            "policy": "margin" if confidence else ("patience" if raven else "always"),
            "margin": confidence_margin
            if confidence_margin is not None
            else (0.125 if confidence else 0.0),
            "patience": 2,
            "poll_interval": 4,
        }
        if raven:
            options["readout_width"] = 16 if name == "raven-llama-3.2" else 8
        return {"method": 1, "backend": "dynamic", "options": options}
    options = {
        "draft_depth": model.draft_depth,
        "max_active": 5 if ouro or dory else (8 if raven else 16),
        "cyclic_policy": "confidence" if confidence else "cost",
        "margin": confidence_margin
        if confidence_margin is not None
        else (0.125 if profile == "uniform" else 0.0),
        "work_penalty": 0.0 if confidence else 0.1,
        "readout_interval": 1
        if ouro or dory
        else (8 if name in ("raven-llama-3.2", "raven-olmo-2") else 4),
        "split_size": 1024
        if ouro
        else (2048 if name in ("raven-llama-3.2", "raven-tinyllama") else 512),
        "draft_full_layers": 0,
        "draft_full_gate": None,
        "sparse_prelude": not ouro,
        "poll_interval": 1,
    }
    if method == 3:
        options["draft_full_layers"] = (
            shallow_layers
            if shallow_layers is not None
            else (2 if use_shallow_kv else 1)
        )
        gate = (0, 1) if ouro and profile == "tuned" else (1, 1)
        if ouro and model.core_layers == 48 and profile == "tuned":
            gate = [(0, 1), (0, 2)] + [(0, 0)] * (model.core_layers - 2)
        if loop_gap is not None:
            gate = (loop_gap, loop_gap)
        elif (
            shallow_layers is not None
            and profile == "tuned"
            and ouro
            and isinstance(gate, list)
        ):
            gate = gate[:2] + [(0, 1)] * (model.core_layers - 2)
        options["draft_full_gate"] = gate
    if name in ("raven-llama-3.2", "raven-tinyllama"):
        options["gqa_query_block"] = 8 if name == "raven-llama-3.2" else 4
    return {"method": method, "backend": "cyclic", "options": options}
