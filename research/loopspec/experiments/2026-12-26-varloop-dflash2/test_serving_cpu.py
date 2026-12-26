"""Local CPU tests for SGLang config and tensor math, without CUDA imports."""

import ast
import importlib.util
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from torch import nn

SRT = Path(__file__).resolve().parents[4] / "python/sglang/srt"


def module(name, file):
    spec = importlib.util.spec_from_file_location(name, SRT / file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def config_types():
    @dataclass(kw_only=True, frozen=True)
    class StateParams:
        layers: list

    ctx = SimpleNamespace(
        get_parallel=lambda: SimpleNamespace(attn_tp_size=2),
        get_exec=lambda: SimpleNamespace(
            comm=SimpleNamespace(enable_scattered_sconv=False)
        ),
    )
    with patch.dict(
        sys.modules,
        {
            "sglang.srt.runtime_context": ctx,
            "sglang.srt.configs.mamba_utils": SimpleNamespace(
                BaseLinearStateParams=StateParams
            ),
        },
    ):
        module("sglang.srt.configs.inkling", "configs/inkling.py")
        yield module("sglang.srt.configs.inkling2", "configs/inkling2.py")


def geometry(variable):
    return dict(
        model_type="inkling2_loop",
        architectures=["Inkling2LoopForConditionalGeneration"],
        quantization_config={"quant_method": "modelopt"},
        text_config=dict(
            model_type="inkling2_loop_text",
            num_hidden_layers=24,
            hidden_size=2304,
            vocab_size=201024,
            unpadded_vocab_size=200058,
            num_attention_heads=24,
            num_key_value_heads=8,
            head_dim=128,
            sliding_window_size=1024,
            swa_num_attention_heads=24,
            swa_num_key_value_heads=8,
            local_layer_ids=[i for i in range(24) if i % 6 != 5],
            n_routed_experts=128,
            intermediate_size=1152,
            log_scaling_n_floor=8192,
            loop_config=dict(
                core_start=6,
                core_end=18,
                num_passes=3,
                gate_rank=64,
                is_varloop=variable,
            ),
        ),
    )


def functions(path, names, **env):
    """Import pure Python parts verbatim, excluding GPU imports and jit wrappers."""
    tree = ast.parse((SRT / path).read_text())
    tree.body = [n for n in tree.body if getattr(n, "name", None) in names]
    assert set(names) == {n.name for n in tree.body}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            node.decorator_list = []
    scope = dict(torch=torch, F=F, nn=nn, logger=logging.getLogger(__name__), **env)
    exec(
        compile(
            "from __future__ import annotations\n" + ast.unparse(tree), path, "exec"
        ),
        scope,
    )
    return SimpleNamespace(**scope)


@pytest.mark.parametrize(
    "passes, expected",
    [(3, [5, 23, 41, 48]), (4, [5, 29, 53, 60]), (5, [5, 35, 65, 72])],
)
@pytest.mark.parametrize("share", [False, True])
def test_geometry(config_types, passes, expected, share):
    cfg = config_types.Inkling2LoopMMConfig(**geometry(True))
    cfg.configure_loop(num_passes=passes, share_cache=share)
    t = cfg.get_text_config()
    assert (t.vocab_size, t.padded_vocab_size) == (200058, 201024)
    assert not hasattr(cfg, "quantization_config")
    assert t.resolve_dflash_capture_layers([5, 23, 41, 48]) == expected
    assert t.resolve_dflash_capture_layers(expected) == expected
    for bad in ([], [5, 6, 41, 48], [5, 23, 41, 47], [5, 5, 41, 48], [5, 23, 41, 72]):
        with pytest.raises(ValueError):
            t.resolve_dflash_capture_layers(bad)
    assert t.num_layer_visits == expected[-1]
    assert t.num_attention_layers == (24 if share else t.num_layer_visits)
    assert t.mamba2_cache_params.layers == list(range(t.num_layer_visits))
    assert t.mamba2_cache_params.shape.conv[0] == (3, 512)
    assert len({t.conv_layer_id(6, i) for i in range(passes)}) == passes
    assert len({t.cache_layer_id(6, i) for i in range(passes)}) == (
        1 if share else passes
    )
    resolver = functions(
        "configs/model_config.py",
        ["get_hybrid_layer_ids"],
        INKLING2_ARCHS=config_types.INKLING2_ARCHS,
        SWA_SINK_ARCHS=(),
        MIMO_V2_MODEL_ARCHS=(),
    )
    swa, full = resolver.get_hybrid_layer_ids(cfg.architectures, t)
    assert full == list(range(5, t.num_attention_layers, 6))
    assert set(swa) == set(range(t.num_attention_layers)) - set(full)


def test_fixed_mini_and_ar(config_types):
    mini = config_types.inkling2_config_from_dict(geometry(False))
    assert mini.text_config.num_layer_visits == 48
    for r, share in [(4, False), (None, True)]:
        with pytest.raises(ValueError):
            mini.configure_loop(num_passes=r, share_cache=share)
    ar = config_types.inkling2_config_from_dict(geometry(True))
    ar.configure_loop(num_passes=6, share_cache=False)
    assert ar.text_config.num_layer_visits == 84
    with pytest.raises(ValueError):
        ar.text_config.resolve_dflash_capture_layers([5, 23, 41, 48])


def selector_ops(world, gather=None):
    return functions(
        "models/dflash.py",
        [
            "_radix_topk",
            "_project_candidate_logits",
            "candidate_topk",
            "_score_edges",
            "CandidateSelector",
        ],
        get_parallel=lambda: SimpleNamespace(tp_size=world),
        _flashinfer_top_k=None,
        tensor_model_parallel_all_gather=gather,
        should_apply_lm_head_quant_method=lambda *_: False,
        is_dense_head_weight=lambda w: w.dtype == torch.float32,
    )


def test_padded_tail_and_tp():
    weight = torch.arange(16, dtype=torch.float32)[:, None]
    hidden = torch.ones(2, 1)
    head = SimpleNamespace(weight=weight, org_vocab_size=16)
    ref = selector_ops(1).candidate_topk(hidden, head, 4, valid_vocab_size=10)
    assert ref[0][0].tolist() == [9, 8, 7, 6]
    for start in (0, 8):
        local = SimpleNamespace(
            weight=weight[start : start + 8],
            org_vocab_size=16,
            shard_indices=SimpleNamespace(
                org_vocab_start_index=start, num_org_elements=8
            ),
        )
        peer = 8 - start

        def gather(t, dim):
            vals = torch.arange(peer, peer + 8).expand(2, -1)
            v, i = vals.float().masked_fill(vals >= 10, -torch.inf).topk(4)
            return torch.cat((t, v if t.is_floating_point() else i + peer), dim)

        result = selector_ops(2, gather).candidate_topk(
            hidden, local, 4, valid_vocab_size=10
        )
        for a, b in zip(ref[:2], result[:2]):
            assert torch.equal(a, b)


def test_post_correction():
    sel = selector_ops(1).CandidateSelector(
        hidden_size=2, vocab_size=8, state_rank=2, top_k=2
    )
    with torch.no_grad():
        sel.hidden_projection.weight.copy_(torch.eye(2))
        sel.predecessor_codebook.fill_(1)
        sel.successor_codebook.fill_(2)
    inputs = dict(
        candidate_ids=torch.tensor([[[2, 4], [1, 7]]]),
        unary_logits=torch.tensor([[[65.0, -78.0], [3.0, 5.0]]]),
        hidden_states=torch.ones(1, 2, 2),
        anchor_token_ids=torch.tensor([1]),
    )
    raw = sel.build_lattice(**inputs)
    torch.testing.assert_close(
        raw, (inputs["unary_logits"][:, :, None] + 4).expand_as(raw)
    )
    sel.post_softcap = 30.0
    torch.testing.assert_close(sel.build_lattice(**inputs), 30 * torch.tanh(raw / 30))
