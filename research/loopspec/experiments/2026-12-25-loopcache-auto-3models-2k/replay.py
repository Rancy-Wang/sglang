"""Differential CPU test of the upstream scheduling state machines.

Feed identical hidden states to both schedulers. No model or kernel parity
is implied here. Reference weights and KV behavior have separate GPU gates.
"""

import importlib
import sys
from dataclasses import fields
from pathlib import Path
from types import ModuleType, SimpleNamespace

import torch

sys.path.insert(
    0, str(Path(__file__).resolve().parents[4] / "python/sglang/srt/speculative")
)
from loopcache.dynamic import DynamicState, readout_indices, update_dynamic
from loopcache.method_config import resolve_config
from loopcache.pipeline import CyclicState, plan_cyclic, slide_cyclic, update_cyclic


def reference(repo):
    # Load the unmodified scheduling files without the CUDA-only model package.
    # The fake layers never access attention or routed KV.
    pkg = ModuleType("_lc_upstream")
    pkg.__path__ = [str(repo / "loopcache")]
    sys.modules[pkg.__name__] = pkg
    batch = ModuleType("_lc_upstream.batching")
    batch.__path__ = [str(repo / "loopcache/batching")]
    sys.modules[batch.__name__] = batch

    def forbidden(*args, **kwargs):
        raise AssertionError("Unexpected call to GPU operation during CPU replay")

    for part, names in (
        ("attention", ("indexed_batch_attention", "periodic_attention")),
        ("routing", ("RoutedKV",)),
    ):
        stub = ModuleType(batch.__name__ + "." + part)
        for fn in names:
            setattr(stub, fn, forbidden)
        sys.modules[stub.__name__] = stub
    return (
        importlib.import_module("_lc_upstream.config").resolve_config,
        importlib.import_module("_lc_upstream.batching.dynamic").DynamicDecoder,
        importlib.import_module("_lc_upstream.batching.decoder").CyclicDecoder,
    )


def simulate(name, method, upstream, nticks=512):
    b, h, cap = 3, 8, 2048
    options = resolve_config(name, method)["options"]
    assert options == upstream[0](name, method)["options"]
    identity = torch.nn.Identity()
    g = torch.Generator().manual_seed(37)
    model = SimpleNamespace(
        family=name.split("-")[0],
        total_depth=32,
        config=SimpleNamespace(hidden_size=h),
        device="cpu",
        dtype=torch.float32,
        batch_size=b,
        state_bank=torch.zeros(1, cap, h),
        model=SimpleNamespace(lm_head=identity, emb_scale=1),
        inner=SimpleNamespace(
            prelude=[],
            core_block=[],
            coda=[],
            wte=lambda t: torch.zeros(*t.shape, h),
            ln_f=identity,
            adapter=lambda x: model.hidden,
        ),
        batch_freqs=lambda *args: None,
        initialize_rows=lambda t, *_: (None, torch.zeros(*t.shape, h)),
        advance_rows=lambda *args: model.hidden,
        finish_rows=lambda x, *_: x,
    )
    prepared = SimpleNamespace(
        cache=SimpleNamespace(capacity=cap),
        capacity=cap,
        logits=torch.randn(b, h, generator=g),
        lengths=torch.tensor([49, 75, 117]),
    )
    oracle = upstream[method](model, prepared, 1024, options, ())
    kind = DynamicState if method == 1 else CyclicState
    state = kind(*(getattr(oracle, f.name).clone() for f in fields(kind)))
    lanes = torch.arange(oracle.width)
    count = oracle.count.clone()
    widths = torch.full_like(count, oracle.width)
    anchor = oracle.anchor.clone() if method == 1 else None
    output = oracle.output.clone()
    for tick in range(nticks):
        # One stable row with long accepts, one changing suffix and one all-noise row.
        x = torch.randn(b, oracle.width * method, h, generator=g)
        x[0, :, 2] += 10
        x[1, :, (tick // 24) % h] += 3
        model.hidden = x
        if method == 1:
            oracle.cycle()
            indices = None
            if "readout_width" in options:
                depths = state.depths + state.valid.long()
                indices = readout_indices(
                    x,
                    anchor,
                    state.valid & (depths >= options["draft_depth"]),
                    depths,
                    state.valid.roll(-1, 1) & (lanes < oracle.width - 1),
                    32,
                    options,
                )
            logits = (
                x
                if indices is None
                else x.gather(1, indices[..., None].expand(-1, -1, h))
            )
            carry = [torch.zeros_like(x), anchor]
            state, pred, commits = update_dynamic(
                state,
                x,
                logits,
                lanes,
                1024 - count,
                widths,
                32,
                options,
                indices=indices,
                carry=carry,
            )
            anchor = carry[1]
            assert torch.equal(oracle.anchor, anchor)
            pred = pred[:, None]
        else:
            phase = tick % 32
            oracle.tick(phase)
            plan = plan_cyclic(state, prepared.lengths + count - 1, lanes, phase, 32)
            if (phase + 1) % options["readout_interval"]:
                assert torch.equal(
                    plan.mask, oracle.mask[:, oracle.width :, oracle.width :]
                )
                assert torch.equal(plan.ends, oracle.ends[:, oracle.width :])
            state, _, pred, commits = update_cyclic(
                state, plan, x, x, lanes, 1024 - count, phase, 32, options
            )
            if commits is not None:
                state = slide_cyclic(state, lanes, pred, commits)
        if commits is not None:
            for i, n in enumerate(commits.long().tolist()):
                output[i, count[i] : count[i] + n] = pred[i, :n]
            count += commits
        assert torch.equal(oracle.count, count)
        assert torch.equal(oracle.output[:, :-1], output[:, :-1])
        for f in fields(kind):
            assert torch.equal(getattr(state, f.name), getattr(oracle, f.name)), (
                name,
                method,
                tick,
                f.name,
            )
    return {
        "name": name,
        "method": method,
        "ticks": nticks,
        "emitted": (count - 1).tolist(),
    }


def replay(repo):
    torch.set_num_threads(1)
    ref = reference(repo)
    return [
        simulate(n, i, ref) for n in ("huginn-3.5b", "raven-llama-3.2") for i in (1, 2)
    ]


if __name__ == "__main__":
    print(replay(Path(sys.argv[1])))
