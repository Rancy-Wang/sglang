"""Validate the released one-pass Floodgates checkpoints before allocating KV."""

import json
from pathlib import Path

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


def load_stack(model_path, draft_path, batch, capacity, seed):
    ouro, args = validate(model_path, draft_path)
    if ouro:
        from .ouro import OuroStack
        from .ouro_weights import OuroMin

        model = OuroMin(model_path)
        draft = LoopFlowDrafter(
            model,
            k=args["k"],
            rank=args["rank"],
            kappa=args["kappa"],
            use_state=False,
            use_noise=False,
        )
        prefix = "ouro."
    else:
        from .raven import RavenStack
        from .raven_weights import RavenMin

        model = RavenMin(model_path)
        draft = RavenSelfDrafter(model, k=args["k"], rank=args["rank"], shift=True)
        prefix = "m."
    state = torch.load(
        Path(draft_path) / "drafter.pt", map_location="cpu", weights_only=True
    )
    # Never allow a draft file to overwrite a single shared target weight.
    if any(name.startswith(prefix) for name in state):
        raise ValueError("Unexpected target tensors in draft checkpoint")
    missing, extra = draft.load_state_dict(state, strict=False)
    missing = [
        name for name in missing if not name.startswith(prefix) and name != "draft_emb"
    ]
    if missing or extra:
        raise ValueError((missing, extra))
    draft.eval().requires_grad_(False)
    if ouro:
        return OuroStack(model, draft, batch, capacity)
    return RavenStack(model, draft, batch, capacity, seed)
