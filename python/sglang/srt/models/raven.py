"""Fixed-depth Raven, with persistent input injection and separate post timelines.

Checkpoint conventions follow kaist-flexml-lab/loopspec at 41aa710e,
modeling/raven.py and modeling/components.py. No external runtime is imported.
"""

from contextlib import nullcontext
from copy import deepcopy
import math

import torch
import triton
import triton.language as tl
from torch import nn

from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import ColumnParallelLinear
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.llama import LlamaDecoderLayer
from sglang.srt.models.olmo2 import Olmo2DecoderLayer
from sglang.srt.runtime_context import get_device, get_parallel, get_spec
from sglang.srt.utils import add_prefix


@triton.jit
def _position_uniform(Out, Positions, Tokens, SEED: tl.constexpr,
                      HIDDEN: tl.constexpr, STRIDE: tl.constexpr,
                      LOW: tl.constexpr, HIGH: tl.constexpr, BLOCK: tl.constexpr):
    row, tile = tl.program_id(0), tl.program_id(1)
    column = tile * BLOCK + tl.arange(0, BLOCK)
    position = tl.load(Positions + row).to(tl.uint64)
    token = tl.load(Tokens + row).to(tl.uint32)
    # Independent domain from token sampling; invariant to launch shape/packing.
    key = (SEED ^ 0x51A7E9D3) ^ (token * 0x9E3779B9)
    uniform = tl.rand(key, position * HIDDEN + column)
    dtype = Out.dtype.element_ty
    low = tl.full((), LOW, tl.float32).to(dtype).to(tl.float32)
    high = tl.full((), HIGH, tl.float32).to(dtype).to(tl.float32)
    span = (high - low).to(dtype).to(tl.float32)
    value = (uniform * span + low).to(dtype)
    # PyTorch's CUDA uniform kernel rounds bounds to the output dtype and
    # redirects a rounded upper endpoint to the lower endpoint.
    value = tl.where(value.to(tl.float32) == high, low.to(dtype), value)
    tl.store(Out + row * STRIDE + column, value, column < HIDDEN)


def initialize_recurrent_state(injected, std, scale, *, positions=None, tokens=None, seed=0):
    """Checkpoint's Torch2.8 inverse-CDF initializer, safe inside CUDA Graphs.

    Newer torch.nn.init.trunc_normal_ uses a data-dependent rejection loop.
    Preserve the released checkpoint's preliminary normal draw and BF16
    operation order rather than silently using zero or an untruncated latent.
    With positions/tokens, a counter-based stream defines the same marginal
    distribution independently of batching. It intentionally does not reproduce
    the old global generator's seeded sequence or discarded preliminary draw.
    """
    positional = positions is not None
    if positional and (tokens is None or positions.shape != tokens.shape or len(tokens) != len(injected)):
        raise ValueError("Position-keyed latent state requires one token and position per row")
    hidden = torch.empty_like(injected) if positional else torch.randn_like(injected)
    if std > 0:
        lower = (1.0 + math.erf(-3.0 / math.sqrt(2.0))) / 2.0
        upper = (1.0 + math.erf(3.0 / math.sqrt(2.0))) / 2.0
        if positional:
            _position_uniform[(len(hidden), triton.cdiv(hidden.shape[-1], 256))](
                hidden, positions, tokens, int(seed), hidden.shape[-1], hidden.stride(0),
                2.0 * lower - 1.0, 2.0 * upper - 1.0, 256,
            )
        else:
            hidden.uniform_(2.0 * lower - 1.0, 2.0 * upper - 1.0)
        hidden.erfinv_().mul_(std * math.sqrt(2.0)).add_(0.0)
        hidden.clamp_(min=-3.0 * std, max=3.0 * std)
        if scale != 1:
            hidden = hidden * scale
    else:
        hidden.zero_()
    return hidden


@triton.jit
def _huginn_rope(Q, K, Bias, Positions, Freq, OQ, OK,
                 QS: tl.constexpr, KS: tl.constexpr, OQS: tl.constexpr, OKS: tl.constexpr,
                 HEADS: tl.constexpr, DIM: tl.constexpr, BLOCK: tl.constexpr):
    row, head = tl.program_id(0).to(tl.int64), tl.program_id(1)
    pair = tl.arange(0, BLOCK)
    valid = pair < DIM // 2
    pos = tl.load(Positions + row).to(tl.int64)
    real, imag = 2 * pair, 2 * pair + 1
    cosine = tl.load(Freq + pos * DIM + real, valid, 0)
    sine = tl.load(Freq + pos * DIM + imag, valid, 0)
    for kind in tl.static_range(2):
        source = Q if kind == 0 else K
        stride = QS if kind == 0 else KS
        target = OQ if kind == 0 else OK
        out_stride = OQS if kind == 0 else OKS
        a = tl.load(source + row * stride + head * DIM + real, valid, 0).to(tl.float32)
        b = tl.load(source + row * stride + head * DIM + imag, valid, 0).to(tl.float32)
        ba = tl.load(Bias + (kind * HEADS + head) * DIM + real, valid, 0).to(tl.float32)
        bb = tl.load(Bias + (kind * HEADS + head) * DIM + imag, valid, 0).to(tl.float32)
        a = (a + ba).to(source.dtype.element_ty).to(tl.float32)
        b = (b + bb).to(source.dtype.element_ty).to(tl.float32)
        tl.store(target + row * out_stride + head * DIM + real, a * cosine - b * sine, valid)
        tl.store(target + row * out_stride + head * DIM + imag, a * sine + b * cosine, valid)


class HuginnRotary(nn.Module):
    """Adjacent complex pairs with FP32 frequencies and arithmetic."""

    def __init__(self, dim, maximum, base):
        super().__init__()
        inverse = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        angles = torch.outer(torch.arange(maximum, dtype=torch.float32), inverse)
        self.register_buffer("frequencies", torch.stack((angles.cos(), angles.sin()), -1), persistent=False)

    def _apply(self, fn, recurse=True):
        # Model-wide dtype conversion must not quantize checkpoint frequencies.
        original = self.frequencies
        super()._apply(fn, recurse=recurse)
        self.frequencies = original.to(device=self.frequencies.device)
        return self

    def forward(self, positions, query, key, bias):
        output_q, output_k = torch.empty_like(query), torch.empty_like(key)
        dim, heads = bias.shape[-1], bias.shape[-2]
        _huginn_rope[(len(positions), heads)](
            query, key, bias, positions, self.frequencies, output_q, output_k,
            query.stride(0), key.stride(0), output_q.stride(0), output_k.stride(0),
            heads, dim, triton.next_power_of_2(dim // 2),
            num_warps=4, enable_fp_fusion=False,
        )
        return output_q, output_k


class RavenDecoderLayer(LlamaDecoderLayer):
    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        self.input_layernorm = RMSNorm(config.hidden_size, config.norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.norm_eps)

    def prepare_attention(self, positions, hidden):
        attn = self.self_attn
        packed, _ = attn.qkv_proj(self.input_layernorm(hidden))
        query, key, value = packed.split([attn.q_size, attn.kv_size, attn.kv_size], -1)
        query, key = attn.rotary_emb(positions, query, key)
        return query, key, value

    def finish_attention(self, hidden, output):
        hidden = output + hidden
        return self.mlp(self.post_attention_layernorm(hidden)) + hidden


class HuginnDecoderLayer(RavenDecoderLayer):
    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        self.input_layernorm = RMSNorm(config.hidden_size, config.norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.norm_eps)
        self.pre_feedforward_layernorm = RMSNorm(config.hidden_size, config.norm_eps)
        self.post_feedforward_layernorm = RMSNorm(config.hidden_size, config.norm_eps)
        attn = self.self_attn
        if attn.num_heads != attn.num_kv_heads:
            raise ValueError("Huginn Q/K bias layout requires equal Q and KV head counts")
        attn.qk_bias = nn.Parameter(torch.zeros(2, 1, attn.num_heads, attn.head_dim))
        attn.rotary_emb = HuginnRotary(attn.head_dim, config.max_position_embeddings, config.rope_theta)

    def prepare_attention(self, positions, hidden):
        attn = self.self_attn
        packed, _ = attn.qkv_proj(self.input_layernorm(hidden))
        query, key, value = packed.split([attn.q_size, attn.kv_size, attn.kv_size], -1)
        query, key = attn.rotary_emb(positions, query, key, attn.qk_bias)
        return query, key, value

    def finish_attention(self, hidden, output):
        hidden = self.post_attention_layernorm(output + hidden)
        output = self.mlp(self.pre_feedforward_layernorm(hidden))
        return self.post_feedforward_layernorm(output + hidden)


class RavenForCausalLM(nn.Module):
    has_injection = True
    supports_recurrent_execution = True

    def __init__(self, config, quant_config=None, prefix=""):
        super().__init__()
        if (
            get_parallel().tp_size != 1
            or get_parallel().pp_size != 1
            or quant_config is not None
        ):
            raise ValueError(
                "Native Raven currently requires TP=PP=1, unquantized weights"
            )
        self.config = config
        self.dflash_layer_ids = ()
        self.dflash_tap_depths = {}
        self._dflash_capture_depth = None
        self._dflash_capture_rows = None
        self._dflash_capture_all_depths = False
        self.capture_recurrent_taps = False
        self.dflash_features = {}
        self._dflash_capture_active = False
        self.recurrent_seed = int(get_device().random_seed or 0)
        self.start_layer, self.end_layer = 0, config.logical_attention_layers
        self.layout = "huginn" if getattr(config, "qk_bias", False) else (
            "olmo2" if config.head_dim == 128 else "llama"
        )
        self.post_norm = self.layout == "olmo2"
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            prefix=add_prefix("embed_tokens", prefix),
        )
        self.adapter = ColumnParallelLinear(
            config.hidden_size * 2,
            config.hidden_size,
            bias=config.bias,
            gather_output=True,
            prefix=add_prefix("adapter", prefix),
        )
        block_class = {"llama": RavenDecoderLayer, "olmo2": Olmo2DecoderLayer,
                       "huginn": HuginnDecoderLayer}[self.layout]

        def build(count, name, offset, stride, repeats):
            blocks = nn.ModuleList()
            for index in range(count):
                block = block_class(
                    config=config,
                    layer_id=0,
                    prefix=add_prefix(f"{name}.{index}", prefix),
                    # This model materializes residuals in _blocks; it does not
                    # build the linear layer_stack used by the native Llama loop.
                    **({"stage_boundaries": False} if not self.post_norm else {}),
                )
                original = block.self_attn.attn
                block.self_attn.attn = nn.ModuleList(
                    deepcopy(original) for _ in range(repeats)
                )
                for depth, attn in enumerate(block.self_attn.attn):
                    attn.layer_id = offset + depth * stride + index
                blocks.append(block)
            return blocks

        p, c, o, r = (
            config.n_layers_in_prelude,
            config.n_layers_in_recurrent_block,
            config.n_layers_in_coda,
            config.mean_recurrence,
        )
        self.pre = build(p, "pre", 0, p, 1)
        self.core = build(c, "core", p, c, r)
        self.post = build(o, "post", p + c * r, o, config.post_kv_repeats)
        self.norm = RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.lm_head = ParallelLMHead(
            config.vocab_size, config.hidden_size, prefix=add_prefix("lm_head", prefix)
        )
        if config.tie_word_embeddings:
            self.lm_head.tie_weights(self.embed_tokens)
        self.logits_processor = LogitsProcessor(config)

    @property
    def model(self):
        return self

    @property
    def layers(self):
        return list(self.pre) + list(self.core) + list(self.post)

    def _blocks(self, blocks, hidden, positions, groups):
        for block in blocks:
            attn = block.self_attn
            if not self.post_norm:
                q, k, v = block.prepare_attention(positions, hidden)
            else:
                source = hidden
                packed, _ = attn.qkv_proj(source)
                q, k, v = packed.split(
                    [attn.q_size, attn.kv_size, attn.kv_size], dim=-1
                )
                q, k = attn._apply_qk_norm(q, k)
                q, k = attn.rotary_emb(positions, q, k)
            parts = []
            for depth, start, end, batch, backend in groups:
                with (
                    forward_context(ForwardContext(backend))
                    if backend is not None
                    else nullcontext()
                ):
                    attention = attn.attn[depth if len(attn.attn) > 1 else 0]
                    private = getattr(batch, "lcs_private_attention", None)
                    parts.append(
                        private(q[start:end], k[start:end], v[start:end], attention)
                        if private is not None else
                        attention(q[start:end], k[start:end], v[start:end], batch)
                    )
            output = attn.o_proj(torch.cat(parts))[0]
            if not self.post_norm:
                hidden = block.finish_attention(hidden, output)
                self._capture_dflash_block(block, hidden, groups)
                continue
            hidden = hidden + (
                block.post_attention_layernorm(output) if self.post_norm else output
            )
            output = block.mlp(
                hidden if self.post_norm else block.post_attention_layernorm(hidden)
            )
            hidden = hidden + (
                block.post_feedforward_layernorm(output) if self.post_norm else output
            )
            self._capture_dflash_block(block, hidden, groups)
        return hidden

    def _capture_dflash_block(self, block, hidden, groups):
        if not self._dflash_capture_active:
            return
        attention = block.self_attn.attn
        if self._dflash_capture_all_depths:
            # The mixed-phase graph masks each row by its actual logical depth.
            ids = [a.layer_id for a in attention if a.layer_id in self.dflash_layer_ids]
        else:
            depth = self._dflash_capture_depth
            if depth is None:
                depth = groups[0][0]
            index = attention[depth if len(attention) > 1 else 0].layer_id
            ids = (index,) if index in self.dflash_layer_ids else ()
        if not ids:
            return
        if len(groups) != 1 or groups[0][1:3] != (0, len(hidden)):
            raise ValueError("DFlash full-target capture requires a single depth group")
        if self._dflash_capture_rows is not None:
            batch, width, start, end = self._dflash_capture_rows
            hidden = hidden.view(batch, width, -1)[:, start:end]
        captured = hidden.clone()
        for index in ids:
            self.dflash_features[index] = captured

    def set_dflash_layers_to_capture(self, layer_ids):
        """Capture zero-based unrolled block outputs, before stage/final norms.

        Prelude and coda each appear once; core blocks appear at all R depths.
        Unlike Ouro's physical-layer contract these IDs span the complete target.
        """
        total = (self.config.n_layers_in_prelude
                 + self.config.mean_recurrence * self.config.n_layers_in_recurrent_block
                 + self.config.n_layers_in_coda)
        if (not layer_ids or len(set(layer_ids)) != len(layer_ids)
                or any(type(i) is not int or not 0 <= i < total for i in layer_ids)):
            raise ValueError("Raven DFlash requires unique logical layer IDs in range")
        if self.config.post_kv_repeats != 1:
            raise ValueError("Raven DFlash requires full-target coda with one KV timeline")
        tap_depths = {}
        for role, blocks in (("pre", self.pre), ("core", self.core), ("post", self.post)):
            for block in blocks:
                for slot_depth, attn in enumerate(block.self_attn.attn):
                    if attn.layer_id in layer_ids:
                        tap_depths[attn.layer_id] = (role, slot_depth)
        if len(tap_depths) != len(layer_ids):
            raise ValueError("Missing Raven DFlash logical attention slots")
        self.dflash_tap_depths = tap_depths
        self.dflash_layer_ids = tuple(layer_ids)

    def get_dflash_noise_embedding_scale(self):
        return float(self.config.init_values["embed_scale"])

    def prepare_recurrent(self, input_ids, positions, batch, input_embeds=None):
        injected = (
            self.embed_tokens(input_ids) if input_embeds is None else input_embeds
        )
        scale = float(self.config.init_values["embed_scale"])
        injected = self._blocks(
            self.pre, injected * scale, positions, [(0, 0, len(input_ids), batch, None)]
        )
        state_kwargs = (dict(positions=positions, tokens=input_ids, seed=self.recurrent_seed)
                        if self.config.recurrent_init_mode == "position" else {})
        hidden = initialize_recurrent_state(injected, float(self.config.init_values["std"]), scale, **state_kwargs)
        return hidden, injected

    def advance_recurrent(self, hidden, positions, groups, injected=None):
        if injected is None:
            raise ValueError("Raven requires persistent input injection")
        hidden = self.adapter(torch.cat((hidden, injected), dim=-1))[0]
        return self._blocks(self.core, hidden, positions, groups)

    def post_hidden(self, hidden, positions, groups):
        if self.layout == "huginn":
            hidden = self.norm(hidden)
        return self.norm(self._blocks(self.post, hidden, positions, groups))

    def readout_recurrent(self, hidden, positions, groups):
        hidden = self.post_hidden(hidden, positions, groups)
        return bf16_gemm_dispatch(hidden, self.lm_head.weight, None).float()

    def finish_recurrent(self, hidden, positions, groups):
        return self.post_hidden(hidden, positions, groups)

    @torch.no_grad()
    def forward(self, input_ids, positions, forward_batch, input_embeds=None, **kwargs):
        self.dflash_features = {}
        self._dflash_capture_active = bool(self.dflash_layer_ids)
        try:
            return self._forward_target(input_ids, positions, forward_batch, input_embeds)
        finally:
            self._dflash_capture_active = False

    def _forward_target(self, input_ids, positions, forward_batch, input_embeds=None):
        endpoints = (
            set(get_spec().speculative_draft_depth or ())
            if get_spec().speculative_algorithm == "LOOPSPEC"
            else set()
        )
        final = self.config.mean_recurrence - 1
        if self.config.post_kv_repeats == 1 and endpoints - {final + 1}:
            raise ValueError("Intermediate coda endpoints require explicit depth-separated post KV")
        runtime = getattr(self, "timeline_runtime", None)
        if runtime is not None:
            runtime.ensure_prefill(forward_batch.out_cache_loc, endpoints | {final + 1})
            batch, backend = runtime.target_batch(forward_batch, "pre", 0)
        else:
            batch, backend = forward_batch, None
        with (
            forward_context(ForwardContext(backend))
            if backend is not None
            else nullcontext()
        ):
            hidden, injected = self.prepare_recurrent(
                input_ids, positions, batch, input_embeds
            )
        for depth in range(final + 1):
            batch, backend = (
                runtime.target_batch(forward_batch, "core", depth)
                if runtime is not None
                else (forward_batch, None)
            )
            groups = [(depth, 0, len(input_ids), batch, backend)]
            hidden = self.advance_recurrent(hidden, positions, groups, injected)
            if depth + 1 in endpoints or depth == final:
                batch, backend = (
                    runtime.target_batch(forward_batch, "post", depth)
                    if runtime is not None
                    else (forward_batch, None)
                )
                groups = [(depth, 0, len(input_ids), batch, backend)]
                post = self.post_hidden(hidden, positions, groups)
        aux = ([self.dflash_features[i] for i in self.dflash_layer_ids]
               if self.dflash_layer_ids else None)
        return self.logits_processor(input_ids, post, self.lm_head, forward_batch, aux)

    def get_input_embeddings(self):
        return self.embed_tokens

    def get_embed_and_head(self):
        return self.embed_tokens.weight, self.lm_head.weight

    def map_weight(self, name):
        roots = {
            "transformer.prelude.": "pre.",
            "transformer.core_block.": "core.",
            "transformer.coda.": "post.",
            "transformer.wte.": "embed_tokens.",
            "transformer.adapter.": "adapter.",
            "transformer.ln_f.": "norm.",
            "lm_head.": "lm_head.",
        }
        for source, target in roots.items():
            if name.startswith(source):
                name = target + name[len(source) :]
                break
        else:
            raise ValueError(f"Unknown Raven checkpoint key: {name}")
        replacements = {
            ".attn.Wqkv.": ".self_attn.qkv_proj.",
            ".attn.proj.": ".self_attn.o_proj.",
            ".attn.q_norm.": ".self_attn.q_norm.",
            ".attn.k_norm.": ".self_attn.k_norm.",
            ".attn.qk_bias": ".self_attn.qk_bias",
            ".mlp.fc.": ".mlp.gate_up_proj.",
            ".mlp.proj.": ".mlp.down_proj.",
            ".norm_1.": ".post_attention_layernorm."
            if self.post_norm
            else ".input_layernorm.",
            ".norm_2.": ".post_feedforward_layernorm."
            if self.post_norm
            else ".post_attention_layernorm.",
            ".norm_3.": ".pre_feedforward_layernorm.",
            ".norm_4.": ".post_feedforward_layernorm.",
        }
        for source, target in replacements.items():
            name = name.replace(source, target)
        return name

    def load_weights(self, weights):
        params = dict(self.named_parameters(remove_duplicate=False))
        required = {id(param) for param in params.values()}
        loaded, seen = set(), set()
        frequency_loaded = False
        for name, value in weights:
            if name == "freqs_cis" and self.layout == "huginn":
                expected = (1, value.shape[1], 1, self.config.head_dim // 2, 2)
                if frequency_loaded or tuple(value.shape) != expected or value.dtype != torch.float32:
                    raise ValueError("Invalid or duplicate Huginn frequency buffer")
                for block in self.layers:
                    destination = block.self_attn.rotary_emb.frequencies
                    count = min(len(destination), value.shape[1])
                    destination[:count].copy_(value[0, :count, 0].to(destination.device))
                frequency_loaded = True
                seen.add(name)
                continue
            if name.endswith("rotary_emb.inv_freq"):
                continue
            target = self.map_weight(name)
            if target not in params or target in seen:
                raise ValueError(f"Unexpected or duplicate Raven weight: {name}")
            param = params[target]
            getattr(param, "weight_loader", default_weight_loader)(param, value)
            loaded.add(id(param))
            seen.add(target)
        if self.layout == "huginn" and not frequency_loaded:
            raise ValueError("Missing Huginn checkpoint frequency buffer")
        if missing := required - loaded:
            raise ValueError(
                f"Missing Raven weights: {[n for n, p in params.items() if id(p) in missing]}"
            )
        return seen


EntryClass = RavenForCausalLM
