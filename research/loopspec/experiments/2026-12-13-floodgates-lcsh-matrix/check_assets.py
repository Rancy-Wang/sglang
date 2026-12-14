"""No GPU needed. Check target and adapter keys and shapes against real files."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open
from sglang.srt.speculative.floodgates.checkpoint import TARGETS, validate
from sglang.srt.speculative.floodgates.drafter import LoopFlowDrafter, RavenSelfDrafter


def paths(name):
    home = Path.home()
    assets = Path(os.environ["ROOT"]) / "assets"
    if name == "Ouro-1.4B-Thinking":
        return assets / name, assets / "floodgates" / ("floodgates-" + name)
    return home / "models" / name, home / "repo/floodgates-official/runs" / (
        "floodgates-" + TARGETS[name][0].split("/")[-1]
    )


def check(name):
    target, draft = paths(name)
    ouro, args = validate(target, draft)
    cfg = json.loads((target / "config.json").read_text())
    with torch.device("meta"):
        if ouro:
            model = SimpleNamespace(L=cfg["num_hidden_layers"], c=cfg, device="meta")
            d = LoopFlowDrafter(
                model, k=args["k"], rank=args["rank"], use_noise=False, use_state=False
            )
        else:
            model = SimpleNamespace(
                c=cfg,
                device="meta",
                prelude=range(cfg["n_layers_in_prelude"]),
                core=range(cfg["n_layers_in_recurrent_block"]),
                coda=range(cfg["n_layers_in_coda"]),
            )
            d = RavenSelfDrafter(model, k=args["k"], rank=args["rank"], shift=True)
    state = torch.load(
        draft / "drafter.pt", weights_only=True, map_location="meta", mmap=True
    )
    d.load_state_dict(state, strict=True)
    keys = {}
    for file in target.glob("*.safetensors"):
        with safe_open(file, framework="pt", device="cpu") as f:
            for key in f.keys():
                keys[key] = f.get_slice(key).get_shape()
    emb = "model.embed_tokens.weight" if ouro else "transformer.wte.weight"
    assert keys[emb] == [cfg["vocab_size"], d.d], (keys[emb], d.d)
    print(name, len(state), len(keys), keys[emb], flush=True)


if __name__ == "__main__":
    from sglang.srt.speculative.floodgates import worker, attention
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
    from sglang.srt.speculative.base_spec_worker import BaseSpecWorker
    from sglang.srt.server_args import ServerArgs

    assert issubclass(worker.FloodgatesWorker, BaseSpecWorker)
    assert SpeculativeAlgorithm.from_string("FLOODGATES").is_floodgates()
    assert "floodgates_schedule" in ServerArgs.__struct_fields__

    print(worker.__file__, attention.__file__)
    for target in TARGETS:
        check(target)
