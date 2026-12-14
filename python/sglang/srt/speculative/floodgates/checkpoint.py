"""Validate the released one-pass Floodgates checkpoints before allocating KV."""

import json
from pathlib import Path
from types import SimpleNamespace

import torch

from .drafter import LoopFlowDrafter, RavenSelfDrafter

TARGETS = {
    "Ouro-1.4B-Thinking": ("ByteDance/Ouro-1.4B-Thinking", 24),
    "Ouro-2.6B-Thinking": ("ByteDance/Ouro-2.6B-Thinking", 48),
    "Huginn-3.5B": ("tomg-group-umd/huginn-0125", 65536),
    "Raven-Llama-3.2": ("smcleish/Recurrent-Llama-3.2-train-recurrence-32", 128256),
}


def validate(model_path, draft_path):
    path = Path(model_path)
    cfg = json.loads((path / "config.json").read_text())
    args = json.loads((Path(draft_path) / "args.json").read_text())
    expected, size = TARGETS[path.name]
    ouro = expected.startswith("ByteDance/")
    if args["model"] != expected:
        raise ValueError(f"Expected {expected}, got {args['model']}")
    if args.get("rounds_max") != 1 or args.get("feedback") or args["rank"] != 64:
        raise ValueError("Unsupported Floodgates drafter")
    if ouro:
        if (cfg["total_ut_steps"], cfg["num_hidden_layers"], cfg["hidden_size"]) != (
            4,
            size,
            2048,
        ):
            raise ValueError("Expected full-depth Ouro Thinking")
        if (
            not (args["no_noise"] and args["no_state"] and args["k"] == 8)
            or any(args.get(key) for key in ("flowmap", "shift", "markov_rank"))
            or args.get("ctx_loop") is not None
        ):
            raise ValueError("Expected final-loop mask drafter")
    else:
        if cfg["mean_recurrence"] != 32 or cfg["vocab_size"] != size:
            raise ValueError("Expected the R32 target paired with this Raven drafter")
        if (
            args["iters"] != 1
            or not args["shift"]
            or args["k"] != 12
            or args["carry"]
            or args["causal"]
        ):
            raise ValueError("Expected a shifted bidirectional Raven draft")
    return ouro, args


def load_adapter(target, model_path, draft_path):
    """The adapter has no nn.Module reference to the target or writable target state."""
    ouro, args = validate(model_path, draft_path)
    config = json.loads((Path(model_path) / "config.json").read_text())
    embedding = target.get_input_embeddings()
    # Build and check on CPU. load_state_dict is strict even for unused parameters.
    view = SimpleNamespace(c=config, device="cpu")
    if ouro:
        view.L = len(target.model.layers)
        view.embed_tokens = embedding
        draft = LoopFlowDrafter(
            view,
            k=args["k"],
            rank=args["rank"],
            kappa=args["kappa"],
            use_state=False,
            use_noise=False,
        )
    else:
        view.prelude, view.core, view.coda = target.pre, target.core, target.post
        view.emb_scale = float(target.config.init_values["embed_scale"])
        view.wte = embedding
        draft = RavenSelfDrafter(view, k=args["k"], rank=args["rank"], shift=True)
    state = torch.load(
        Path(draft_path) / "drafter.pt",
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    draft.load_state_dict(state, strict=True)
    return (
        draft.eval()
        .requires_grad_(False)
        .to(device=embedding.weight.device, dtype=torch.float32)
    )
