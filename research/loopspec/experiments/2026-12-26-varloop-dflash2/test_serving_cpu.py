"""Local CPU tests for SGLang config and tensor math, without CUDA imports."""

import argparse
import ast
import importlib.util
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

SRT = Path(__file__).resolve().parents[4] / "python/sglang/srt"


def module(mp, name, file):
    spec = importlib.util.spec_from_file_location(name, SRT / file)
    mod = importlib.util.module_from_spec(spec)
    mp.setitem(sys.modules, name, mod)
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
    # Restore only the stubs. Torch lazily imports modules with global registrations.
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(sys.modules, "sglang.srt.runtime_context", ctx)
        mp.setitem(
            sys.modules,
            "sglang.srt.configs.mamba_utils",
            SimpleNamespace(BaseLinearStateParams=StateParams),
        )
        module(mp, "sglang.srt.configs.inkling", "configs/inkling.py")
        yield module(mp, "sglang.srt.configs.inkling2", "configs/inkling2.py")


def geometry(variable):
    return {
        "model_type": "inkling2_loop",
        "architectures": ["Inkling2LoopForConditionalGeneration"],
        "quantization_config": {"quant_method": "modelopt"},
        "text_config": {
            "model_type": "inkling2_loop_text",
            "num_hidden_layers": 24,
            "hidden_size": 2304,
            "vocab_size": 201024,
            "unpadded_vocab_size": 200058,
            "num_attention_heads": 24,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "sliding_window_size": 1024,
            "swa_num_attention_heads": 24,
            "swa_num_key_value_heads": 8,
            "local_layer_ids": [i for i in range(24) if i % 6 != 5],
            "n_routed_experts": 128,
            "intermediate_size": 1152,
            "log_scaling_n_floor": 8192,
            "loop_config": {
                "core_start": 6,
                "core_end": 18,
                "num_passes": 3,
                "gate_rank": 64,
                "is_varloop": variable,
            },
        },
    }


def functions(path, names, *, cls=None, **env):
    """Import pure Python parts verbatim, excluding GPU imports and jit wrappers."""
    tree = ast.parse((SRT / path).read_text())
    if cls is not None:
        tree.body = next(
            c.body for c in tree.body if isinstance(c, ast.ClassDef) and c.name == cls
        )
    tree.body = [n for n in tree.body if getattr(n, "name", None) in names]
    assert set(names) == {n.name for n in tree.body}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            node.decorator_list = []
    scope = dict(torch=torch, F=F, nn=nn, logger=logging.getLogger(__name__), **env)
    exec(  # noqa: S102 - compile only the named functions from this checkout
        compile(
            "from __future__ import annotations\n" + ast.unparse(tree), path, "exec"
        ),
        scope,
    )
    return SimpleNamespace(**scope)


def method(path, cls, name, **env):
    return getattr(functions(path, [name], cls=cls, **env), name)


def test_decode_window_padding():
    fn = method(
        "layers/attention/triton_backend.py", "TritonAttnBackend", "_aligned_window"
    )
    lengths = torch.tensor([1, 1023, 1024, 1025, 2047, 2048, 2049])

    def ptr(lens):
        return torch.cat([torch.zeros(1, dtype=lens.dtype), lens.cumsum(0)])

    win = lengths.clamp_max(1024)
    meta = SimpleNamespace(
        kv_indptr=ptr(lengths), window_kv_indptr=ptr(win), window_kv_indices=None
    )

    def align(indptr, indices, start, bs):
        assert bs == len(lengths)
        return ptr(indptr.diff() + start % 128), indices

    state = SimpleNamespace(forward_metadata=meta, align_window_kv_to_tiles=align)
    indptr, _, start = fn(state, len(lengths))
    assert not (start % 128).any()
    assert torch.equal(start + indptr.diff(), lengths)
    assert torch.equal((indptr.diff() - 1).clamp_max(1023) + 1, win)


@pytest.mark.parametrize("share,limit", [(False, 512), (True, 64)])
def test_shared_tile_alignment(share, limit):
    schedule = SimpleNamespace(
        chunked_prefill_size=512, prefill_decode_interval=0, enable_mixed_chunk=False
    )
    fn = method(
        "managers/scheduler.py",
        "Scheduler",
        "init_chunked_prefill",
        get_schedule=lambda: schedule,
        get_resolved_model_impl=lambda _: "sglang",
        ModelImpl=SimpleNamespace(TRANSFORMERS="transformers"),
        mamba_checkpoint_grid=lambda _: 64,
    )
    config = SimpleNamespace(
        is_multimodal=False, hf_text_config=SimpleNamespace(loop_share_cache=share)
    )
    instance = SimpleNamespace(
        model_config=config, tree_cache=SimpleNamespace(page_size=1)
    )
    fn(instance)
    assert instance.chunked_prefill_size == limit


def test_inkling_parser_declarations(monkeypatch):
    # Use the real publish whitelist, which is empty on untyped fixtures.
    with monkeypatch.context() as mp:
        mp.setitem(
            sys.modules, "sglang.srt.utils.common", SimpleNamespace(json_list_type=str)
        )
        args = module(mp, "sglang.srt.arg_groups.arg_utils", "arg_groups/arg_utils.py")
        serving = module(mp, "varloop_serving", "arg_groups/fields/serving.py").Serving
        names = {"reasoning_parser", "tool_call_parser"}
        assert names <= args.resolvable_fields(serving)
        parser = argparse.ArgumentParser()
        args.add_cli_args_from_dataclass(parser, serving, fields=sorted(names))
        # ServerArgs registers these manually with dynamic choices.
        assert not vars(parser.parse_args([]))

    resolve = functions(
        "arg_groups/model_overrides/inkling.py",
        ["_inkling_overrides"],
        resolving_view=lambda x: x,
        is_attention_backend_not_set=lambda _: False,
    )._inkling_overrides
    cfg = SimpleNamespace(
        reasoning_parser=None,
        tool_call_parser=None,
        swa_full_tokens_ratio=0.5,
        mamba_full_memory_ratio=0.1,
        mamba_radix_cache_strategy="extra_buffer",
        disable_radix_cache=True,
    )
    for model_type in ("inkling2", "inkling2_loop"):
        hf = SimpleNamespace(model_type=model_type)
        assert resolve(cfg, hf) == {
            "reasoning_parser": "inkling",
            "tool_call_parser": "inkling2",
        }
        explicit = SimpleNamespace(**(vars(cfg) | dict.fromkeys(names, "auto")))
        assert resolve(explicit, hf) == {}


@pytest.mark.parametrize(
    "arch,default",
    [
        ("Inkling2ForConditionalGeneration", "disabled"),
        ("Inkling2LoopForConditionalGeneration", "disabled"),
        ("InklingForConditionalGeneration", "full"),
        ("InklingForConditionalGenerationMTP", "full"),
        ("OtherForCausalLM", None),
    ],
)
def test_prefill_defaults(arch, default):
    hf = SimpleNamespace(architectures=[arch])
    declarations = {}
    hook = functions(
        "arg_groups/cuda_graph_hook.py",
        ["apply_inkling_prefill_cuda_graph_default"],
        Backend=SimpleNamespace(FULL="full", DISABLED="disabled"),
        ConnectorType=SimpleNamespace(INSTANCE="instance"),
        parse_connector_type=lambda _: None,
        resolving_view=lambda x: x,
        model_config_of=lambda _: SimpleNamespace(hf_config=hf),
        declare_resolution=lambda _args, _source, **kw: declarations.update(kw),
    ).apply_inkling_prefill_cuda_graph_default
    cfg = SimpleNamespace(
        model_path="local",
        cuda_graph_backend_prefill=None,
        disable_prefill_cuda_graph=False,
    )
    hook(cfg)
    assert declarations == (
        {} if default is None else {"cuda_graph_backend_prefill": default}
    )
    declarations.clear()
    cfg.cuda_graph_backend_prefill = "full"
    hook(cfg)
    assert not declarations
    cfg.cuda_graph_backend_prefill = None
    cfg.disable_prefill_cuda_graph = True
    hook(cfg)
    assert not declarations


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

        def gather(t, dim, peer=peer):
            vals = torch.arange(peer, peer + 8).expand(2, -1)
            v, i = vals.float().masked_fill(vals >= 10, -torch.inf).topk(4)
            return torch.cat((t, v if t.is_floating_point() else i + peer), dim)

        result = selector_ops(2, gather).candidate_topk(
            hidden, local, 4, valid_vocab_size=10
        )
        for a, b in zip(ref[:2], result[:2], strict=True):
            assert torch.equal(a, b)


def test_post_correction():
    sel = selector_ops(1).CandidateSelector(
        hidden_size=2, vocab_size=8, state_rank=2, top_k=2
    )
    with torch.no_grad():
        sel.hidden_projection.weight.copy_(torch.eye(2))
        sel.predecessor_codebook.fill_(1)
        sel.successor_codebook.fill_(2)
    inputs = {
        "candidate_ids": torch.tensor([[[2, 4], [1, 7]]]),
        "unary_logits": torch.tensor([[[65.0, -78.0], [3.0, 5.0]]]),
        "hidden_states": torch.ones(1, 2, 2),
        "anchor_token_ids": torch.tensor([1]),
    }
    raw = sel.build_lattice(**inputs)
    torch.testing.assert_close(
        raw, (inputs["unary_logits"][:, :, None] + 4).expand_as(raw)
    )
    sel.post_softcap = 30.0
    torch.testing.assert_close(sel.build_lattice(**inputs), 30 * torch.tanh(raw / 30))


def runtime_modules(monkeypatch):
    """Use native parameter declarations and forward order with CPU-only operators."""
    para = SimpleNamespace(
        tp_size=1,
        tp_rank=0,
        pp_size=1,
        attn_tp_size=1,
        attn_tp_rank=0,
        attn_dp_enabled=False,
    )
    root = "sglang.srt."
    common = root + "models.inkling_common."

    def fake(name, **kwargs):
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**kwargs))

    class Conv(nn.Module):
        def __init__(self, h, k, kind, layer_id, tp_rank=None):
            super().__init__()
            self.layer_id = layer_id
            self.weight = nn.Parameter(torch.empty(h, 1, k))

    class Attn(nn.Module):
        def __init__(self, n, d, scale, kv, slot, **kw):
            super().__init__()
            self.layer_id = slot
            self.sliding_window_size = kw["sliding_window_size"]

    fake(
        root + "runtime_context",
        get_parallel=lambda: para,
        get_exec=lambda: SimpleNamespace(
            comm=SimpleNamespace(enable_scattered_sconv=False)
        ),
    )
    fake(root + "distributed", tensor_model_parallel_all_reduce=lambda x: x)
    fake(root + "layers.radix_attention", RadixAttention=Attn)
    fake(
        root + "layers.vocab_parallel_embedding",
        ParallelLMHead=nn.Embedding,
        VocabParallelEmbedding=nn.Embedding,
    )
    fake(root + "layers.logits_processor", LogitsProcessor=lambda c: None)
    fake(
        root + "model_loader.weight_utils",
        default_weight_loader=lambda p, w: p.data.copy_(w),
    )
    fake(
        root + "layers.moe.moe_runner.triton_utils.moe_align_block_size",
        moe_align_block_size=None,
    )
    fake(root + "utils", set_weight_attrs=lambda p, attrs: vars(p).update(attrs))
    fake(
        common + "kernels.inkling2",
        expert_linear=None,
        inkling2_score=None,
        short_convolution=None,
    )
    fake(common + "kernels.sconv", update_sconv_cache=None)
    fake(
        common + "sconv",
        ShortConvolution=Conv,
        SconvType=SimpleNamespace(
            K_LOCAL=0, K_FULL=1, V_LOCAL=2, V_FULL=3, ATTN=4, MLP=5
        ),
    )
    module(
        monkeypatch, root + "layers.aux_hidden_states", "layers/aux_hidden_states.py"
    )
    module(
        monkeypatch,
        common + "inkling2_sconv",
        "models/inkling_common/inkling2_sconv.py",
    )
    moe = module(
        monkeypatch, common + "inkling2_moe", "models/inkling_common/inkling2_moe.py"
    )
    model = module(monkeypatch, root + "models.inkling2", "models/inkling2.py")
    return model, moe, para


def test_real_header_if_supplied(config_types, monkeypatch):
    """Optional data-only fixture [config, {key: [shape, dtype]}] from safetensors headers."""
    import json
    import os

    if "VARLOOP_HEADER_JSON" not in os.environ:
        pytest.skip("no local header snapshot")
    c, header = json.loads(Path(os.environ["VARLOOP_HEADER_JSON"]).read_text())
    mod, moe, para = runtime_modules(monkeypatch)
    for tp in (1, 2, 4, 8):
        cfg = config_types.inkling2_config_from_dict(c)
        para.tp_size = para.attn_tp_size = tp
        with torch.device("meta"):
            model = mod.Inkling2LoopForConditionalGeneration(cfg)
        params = dict(model.named_parameters())
        seen = set()
        for key, (shape, dtype) in header.items():
            name = (
                key.removeprefix("model.")
                .replace(".unembed.", ".lm_head.")
                .replace(".embed.", ".embed_tokens.")
            )
            if ".experts." in name:
                suffix = name.rsplit(".", 1)[-1]
                sh = moe.expert_shard(
                    suffix,
                    torch.empty(
                        shape,
                        device="meta",
                        dtype={
                            "U8": torch.uint8,
                            "F8_E4M3": torch.float8_e4m3fn,
                            "F32": torch.float32,
                        }[dtype],
                    ),
                    tp - 1,
                    tp,
                )
                if suffix.endswith("_weight"):
                    n, k = (
                        (2304 // tp, 2304)
                        if suffix.startswith("w13")
                        else (2304, 1152 // tp)
                    )
                    assert tuple(sh.shape) == (128, n, k // (2 if dtype == "U8" else 1))
                    seen.add(name.replace(".experts.", "."))
                continue
            shape = tuple(shape)
            if shape != tuple(params[name].shape):
                assert ".attn." in name
                dim = 1 if name.endswith((".static_w", "wo_ud.weight")) else 0
                shape = tuple(s // tp if j == dim else s for j, s in enumerate(shape))
            assert tuple(params[name].shape) == shape, name
            seen.add(name)
        assert seen == set(params)


def test_expert_decode(config_types, monkeypatch):
    _, m, _ = runtime_modules(monkeypatch)
    lut = m.codebook("cpu")
    parts = {
        "w": torch.tensor(
            [[[0x21, 0x43, 0x65, 0x87, 0xA9, 0xCB, 0xED, 0x0F]]], dtype=torch.uint8
        ),
        "w_amax": torch.tensor([3.0]),
        "w_outer_scale_denominator": torch.tensor([2.0]),
        "w_scale": torch.ones((1, 1, 1), dtype=torch.float8_e4m3fn),
    }
    w, sc = m.decode_expert(parts.copy(), "w", (1, 1, 16), "w4a16", "cpu", lut)
    bf, _ = m.decode_expert(parts, "w", (1, 1, 16), "bf16", "cpu", lut)
    assert torch.equal(bf, m.unpack_nvfp4(w, sc, lut))
    assert torch.equal(
        bf.flatten(),
        torch.tensor([0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6, 0])
        * 1.5,
    )
    x = torch.ones(1, 2, 1152, dtype=torch.float8_e4m3fn)
    scales = torch.arange(36, dtype=torch.uint8)[None, None].expand(1, 2, -1) + 110
    for tp in (1, 2, 4, 8):
        rows = []
        for r in range(tp):
            parts = {
                k: m.expert_shard(k, v, r, tp)
                for k, v in [("w2_weight", x), ("w2_weight_scale", scales)]
            }
            rows.append(
                m.decode_expert(
                    parts, "w2_weight", (1, 2, 1152 // tp), "w4a16", "cpu", lut
                )[0]
            )
        assert torch.equal(
            torch.cat(rows, -1), (scales.float() - 127).exp2().repeat_interleave(32, -1)
        )


def test_loop_resets_and_final_norm(config_types, monkeypatch):
    mod, _, _ = runtime_modules(monkeypatch)
    shape = geometry(True)
    shape["text_config"].update(
        hidden_size=8,
        vocab_size=64,
        unpadded_vocab_size=60,
        num_attention_heads=2,
        num_key_value_heads=1,
        swa_num_attention_heads=2,
        swa_num_key_value_heads=1,
        head_dim=4,
        swa_head_dim=4,
        intermediate_size=8,
        d_rel=2,
        rel_extent=8,
        n_routed_experts=8,
    )
    cfg = config_types.inkling2_config_from_dict(shape)
    cfg.configure_loop(num_passes=5, share_cache=False)
    model = mod.Inkling2LoopForConditionalGeneration(cfg)
    llm = model.llm
    assert model.get_attention_sliding_window_size() == 1024
    for layer in llm.layers:
        for attn in layer.attn.attn:
            assert attn.unified_deterministic_decode
            assert attn.sliding_window_size == (1023 if layer.attn.local else -1)
    llm.norm.weight.data.fill_(2)
    llm.embed_norm.weight.data.fill_(1)
    llm.attn_res.output_query.data.zero_()
    calls = []

    def layer_forward(layer, state, pos, batch, p, bank, res):
        blocks, h = state
        calls.append((layer.i, p, bank is not None, h))
        if layer.i % 6 == 0:
            blocks = (*blocks, h)
        return blocks, h + (p + 1)

    monkeypatch.setattr(mod.Inkling2Layer, "forward", layer_forward)
    batch = SimpleNamespace(aux_hidden_states_buffer=None)
    for depth in (3, 4, 5):
        calls.clear()
        taps = (5, 5 + depth * 6, 5 + depth * 12, 12 + depth * 12)
        final, packed = llm(
            None, None, batch, torch.ones(1, 8), num_passes=depth, taps=taps
        )
        assert len(calls) == taps[-1]
        for j in range(depth):
            i, p, has_bank, h = calls[6 + 12 * j]
            assert (i, p, has_bank) == (6, j, j > 0)
            assert torch.equal(h, calls[6][-1])
        for i, observed in zip(taps[:-1], packed.split(8, -1)[:3], strict=True):
            assert torch.equal(observed, calls[i][-1])
        assert torch.equal(final, packed[:, -8:]) and (final == 2).all()
    model.set_dflash_layers_to_capture([5, 23, 41, 48])
    assert llm.layers_to_capture == (5, 35, 65, 72)
    model.set_eagle3_layers_to_capture([1, 10, 20])
    assert llm.layers_to_capture == (2, 11, 21)


def test_relative_sink_shift():
    # Nonlocal keys beyond rel_extent still include the per-token shift.
    torch.manual_seed(2)
    qk = torch.randn(5, 24, 1030)
    sink = torch.randn(5, 24, 1)
    bias = F.pad(torch.randn(5, 24, 1024), (0, 6))
    reference = torch.cat((qk + bias, sink), -1).softmax(-1)
    shifted = F.pad(qk + bias - sink, (0, 1)).softmax(-1)
    torch.testing.assert_close(shifted, reference)
