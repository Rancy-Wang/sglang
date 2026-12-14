# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0.
"""Ouro with shared recurrent weights and independent KV at each depth.

Checkpoint names and the four sandwich norms follow the Ouro reference model.
The early-exit head is loaded, but the target always executes total_ut_steps.
"""

from typing import Iterable

import torch
from torch import nn

from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.model_executor.forward_context import get_token_to_kv_pool
from sglang.srt.models.llama import LlamaAttention, LlamaMLP
from sglang.srt.runtime_context import get_model, get_parallel
from sglang.srt.utils import add_prefix
from sglang.srt.utils.recurrent_trace import span


def _fused_ops():
    if getattr(get_model(), "ouro_fused_sandwich", False):
        from sglang.kernels.ops.layernorm import ouro

        return ouro
    return None


def _norm(config):
    # HF Ouro rounds normalized activations before multiplying by the weight.
    return RMSNorm(
        config.hidden_size,
        eps=config.rms_norm_eps,
        cast_x_before_out_mul=True,
        # Use the native HF-semantics fused kernel, preserving this cast.
    )


class OuroRotaryEmbedding(nn.Module):
    """Keep checkpoint BF16 product rounding without changing shared RoPE."""

    def __init__(self, rotary):
        super().__init__()
        self.rotary = rotary
        self.fused_ops = _fused_ops()
        self.optimized = get_model().ouro_decode_profile == "optimized"
        self.decode_key_scratch = {}

    def decode(self, positions, query, key, preserve_key):
        if self.fused_ops or not self.optimized:
            return self.forward(positions, query, key)
        if preserve_key:
            # The fused op writes both outputs. LoopVQ stores unrotated K.
            shape_key = (key.device, key.dtype, key.shape)
            if shape_key not in self.decode_key_scratch:
                self.decode_key_scratch[shape_key] = torch.empty_like(
                    key, memory_format=torch.contiguous_format
                )
            key = self.decode_key_scratch[shape_key]
        return self.rotary(positions, query, key)

    def forward(self, positions, query, key):
        if self.fused_ops:
            return self.fused_ops.rope(
                positions, query, key, self.rotary.cos_sin_cache
            )
        # The native torch path casts cos/sin and each product to input dtype.
        # CUDA's generic fused RoPE instead keeps the cache/products in FP32.
        return self.rotary.forward_native(positions, query, key)


class OuroMLP(LlamaMLP):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fused_ops = _fused_ops()
        self.optimized = get_model().ouro_decode_profile == "optimized"

    def activate(self, gate_up):
        if self.fused_ops:
            return self.fused_ops.silu_mul(gate_up)
        return self.act_fn(gate_up)

    def forward(self, hidden, forward_batch=None):
        gate_up, _ = self.gate_up_proj(hidden)
        if self.fused_ops or (
            self.optimized
            and forward_batch is not None
            and forward_batch.forward_mode.is_decode_or_idle()
        ):
            return self.down_proj(self.activate(gate_up))[0]
        gate, up = gate_up.chunk(2, dim=-1)
        # HF rounds SiLU to BF16 before multiplying by up. Neither fused
        # SiLU-and-mul nor dual-GEMM preserves that intermediate rounding.
        product = torch.nn.functional.silu(gate) * up
        return self.down_proj(product)[0]


class OuroAttention(LlamaAttention):
    def __init__(self, config, layer_id, quant_config, prefix):
        super().__init__(
            config=config,
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            layer_id=layer_id,
            rope_theta=config.rope_theta,
            rope_scaling=config.rope_scaling,
            max_position_embeddings=config.max_position_embeddings,
            quant_config=quant_config,
            prefix=prefix,
        )
        self.rotary_emb = OuroRotaryEmbedding(self.rotary_emb)
        self.attn = nn.ModuleList(
            RadixAttention(
                self.num_heads,
                self.head_dim,
                self.scaling,
                num_kv_heads=self.num_kv_heads,
                layer_id=depth * config.num_hidden_layers + layer_id,
                quant_config=quant_config,
                prefix=add_prefix(f"attn.{depth}", prefix),
            )
            for depth in range(config.total_ut_steps)
        )

        for attention in self.attn:
            attention.ouro_bf16_rounding = self.rotary_emb.fused_ops is None

    def forward(self, positions, hidden_states, forward_batch, depth):
        pool = get_token_to_kv_pool()
        vq = getattr(pool, "loopvq_enabled", False) or getattr(pool, "specvq_enabled", False)
        decode = forward_batch.forward_mode.is_decode_or_idle()
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        if decode:
            q, k_rope = self.rotary_emb.decode(positions, q, k, preserve_key=vq)
        else:
            q, k_rope = self.rotary_emb(positions, q, k)
        lcs_attention = getattr(forward_batch, "lcs_v2_attention", None)
        if lcs_attention is not None:
            output = lcs_attention(q, k_rope, v, self.attn[depth].layer_id)
            return self.o_proj(output)[0]
        if vq:
            attention = self.attn[depth]
            cos_sin_cache = self.rotary_emb.rotary.cos_sin_cache
            if decode:
                output = attention(
                    q, k, v, forward_batch, cos_sin_cache=cos_sin_cache
                )
            else:
                output = attention(
                    q, k_rope, v, forward_batch,
                    save_kv_cache=False, cos_sin_cache=cos_sin_cache,
                )
                pool.set_kv_buffer(
                    attention,
                    forward_batch.out_cache_loc,
                    k.view(-1, self.num_kv_heads, self.head_dim),
                    v.view(-1, self.num_kv_heads, self.head_dim),
                    is_decode=False,
                )
            return self.o_proj(output)[0]
        output = self.attn[depth](q, k_rope, v, forward_batch)
        return self.o_proj(output)[0]


class OuroDecoderLayer(nn.Module):
    def __init__(self, config, layer_id, quant_config, prefix):
        super().__init__()
        self.self_attn = OuroAttention(
            config, layer_id, quant_config, add_prefix("self_attn", prefix)
        )
        self.mlp = OuroMLP(
            config.hidden_size,
            config.intermediate_size,
            config.hidden_act,
            quant_config=quant_config,
            prefix=add_prefix("mlp", prefix),
        )
        self.input_layernorm = _norm(config)
        self.input_layernorm_2 = _norm(config)
        self.post_attention_layernorm = _norm(config)
        self.post_attention_layernorm_2 = _norm(config)
        self.fused_ops = _fused_ops()
        self.eps = config.rms_norm_eps

    def prepare_attention(self, hidden):
        if self.fused_ops:
            return self.fused_ops.sandwich(
                hidden, self.eps, pre=self.input_layernorm.weight
            )[1]
        return self.input_layernorm(hidden)

    def prepare_mlp(self, hidden, attention):
        if self.fused_ops:
            return self.fused_ops.sandwich(
                hidden, self.eps, branch=attention,
                post=self.input_layernorm_2.weight,
                pre=self.post_attention_layernorm.weight,
            )
        hidden = hidden + self.input_layernorm_2(attention)
        return hidden, self.post_attention_layernorm(hidden)

    def finish_mlp(self, hidden, mlp):
        if self.fused_ops:
            return self.fused_ops.sandwich(
                hidden, self.eps, branch=mlp,
                post=self.post_attention_layernorm_2.weight,
            )[0]
        return hidden + self.post_attention_layernorm_2(mlp)

    def forward(self, positions, hidden, forward_batch, depth):
        attention = self.self_attn(
            positions, self.prepare_attention(hidden), forward_batch, depth
        )
        hidden, normalized = self.prepare_mlp(hidden, attention)
        return self.finish_mlp(hidden, self.mlp(normalized, forward_batch))


class OuroModel(nn.Module):
    def __init__(self, config, quant_config, prefix):
        super().__init__()
        self.config = config
        self.dflash_layer_ids = ()
        self.dflash_features = {}
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=add_prefix("embed_tokens", prefix),
        )
        self.layers = nn.ModuleList(
            OuroDecoderLayer(config, i, quant_config, add_prefix(f"layers.{i}", prefix))
            for i in range(config.num_hidden_layers)
        )
        self.norm = _norm(config)
        self.early_exit_gate = ReplicatedLinear(
            config.hidden_size,
            1,
            bias=True,
            prefix=add_prefix("early_exit_gate", prefix),
        )

    @span("ouro.loop", before=lambda self, hidden, positions, forward_batch, depth: {
        "depth": depth, "rows": len(hidden), "mode": forward_batch.forward_mode.name,
    })
    def advance_loop(self, hidden, positions, forward_batch, depth):
        """Materialize one recurrence; never read KV from another depth."""
        if not 0 <= depth < self.config.total_ut_steps:
            raise ValueError(f"Invalid Ouro recurrence: {depth}")
        for index, layer in enumerate(self.layers):
            hidden = layer(positions, hidden, forward_batch, depth)
            if (depth == self.config.total_ut_steps - 1 or getattr(self, "capture_current_loop", False)) and index in self.dflash_layer_ids:
                # Training's Transformers hook overwrites each physical layer
                # on every recurrence: its final value is BEFORE loop-end norm.
                profile = getattr(self, "dflash_feature_profile", None)
                selected = hidden
                rows = getattr(self, "dflash_capture_rows", None)
                if rows is not None:
                    batch, width, start, end = rows
                    selected = hidden.view(batch, width, -1)[:, start:end].reshape(-1, hidden.shape[-1])
                if profile is None:
                    self.dflash_features[index] = selected.clone()
                else:
                    with profile(f"dflash_features.{index}"):
                        self.dflash_features[index] = selected.clone()
        return self.norm(hidden)

    def forward(self, input_ids, positions, forward_batch, input_embeds=None):
        self.dflash_features = {}
        hidden = self.embed_tokens(input_ids) if input_embeds is None else input_embeds
        for depth in range(self.config.total_ut_steps):
            hidden = self.advance_loop(hidden, positions, forward_batch, depth)
        if self.dflash_layer_ids:
            # Breakable prefill replays this module body without executing its
            # Python side effects. Aux tensors must be explicit graph outputs.
            return hidden, [self.dflash_features[i] for i in self.dflash_layer_ids]
        return hidden

    @span("ouro.mixed_core", before=lambda self, hidden, positions, groups: {
        "groups": [(d, a, b) for d, a, b, _, _ in groups],
    })
    def advance_batch(self, hidden, positions, groups):
        """One core invocation, shared projections across recurrent depths.

        groups contains (depth, start, end, forward_batch, attention_backend).
        Attention remains separate because every depth owns independent KV.
        """
        from sglang.srt.model_executor.forward_context import (
            ForwardContext,
            forward_context,
        )

        if len(groups) == 1:
            depth, start, end, batch, backend = groups[0]
            if start == 0 and end == len(hidden):
                # Timeline folds per-row depth into KV ids. Reuse the native
                # Ouro path for both BF16 and VQ: decode RoPE and the MLP must
                # see the same optimized profile and ForwardBatch as AR.
                with forward_context(ForwardContext(backend)):
                    return self.advance_loop(hidden, positions, batch, depth)
        if getattr(get_token_to_kv_pool(), "specvq_enabled", False):
            raise ValueError("SpecVQ requires one full mixed Timeline core view")
        for layer in self.layers:
            normalized = layer.prepare_attention(hidden)
            q, k, v = layer.self_attn.forward_prepare_native(positions, normalized)
            parts = []
            for depth, start, end, batch, backend in groups:
                with forward_context(ForwardContext(backend)):
                    parts.append(
                        layer.self_attn.attn[depth](
                            q[start:end], k[start:end], v[start:end], batch
                        )
                    )
            joined = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
            attention = layer.self_attn.o_proj(joined)[0]
            hidden, normalized = layer.prepare_mlp(hidden, attention)
            hidden = layer.finish_mlp(hidden, layer.mlp(normalized))
        return self.norm(hidden)


class OuroForCausalLM(nn.Module):
    has_injection = False
    supports_recurrent_execution = True

    def __init__(self, config, quant_config=None, prefix=""):
        super().__init__()
        if get_parallel().pp_size != 1:
            raise ValueError("Ouro currently requires pipeline-parallel-size=1")
        if quant_config is not None:
            raise ValueError("Ouro quantized checkpoint loading is not implemented")
        self.config = config
        # Physical range: the runner expands this by total_ut_steps for KV.
        self.start_layer = 0
        self.end_layer = config.num_hidden_layers
        self.model = OuroModel(config, quant_config, add_prefix("model", prefix))
        self.lm_head = (
            self.model.embed_tokens
            if config.tie_word_embeddings
            else ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                prefix=add_prefix("lm_head", prefix),
            )
        )
        self.logits_processor = LogitsProcessor(config)

    @torch.no_grad()
    def forward(
        self,
        input_ids,
        positions,
        forward_batch,
        input_embeds=None,
        get_embedding=False,
        pp_proxy_tensors=None,
    ):
        if get_embedding:
            raise ValueError("Ouro embedding serving is not implemented")
        aux = None
        if hasattr(self, "timeline_runtime"):
            from sglang.srt.model_executor.forward_context import (
                ForwardContext,
                forward_context,
            )

            runtime = self.timeline_runtime
            self.model.dflash_features = {}
            runtime.ensure_prefill(
                forward_batch.out_cache_loc, {self.config.total_ut_steps}
            )
            hidden = (
                self.model.embed_tokens(input_ids)
                if input_embeds is None
                else input_embeds
            )
            for depth in range(self.config.total_ut_steps):
                batch, backend = runtime.target_batch(forward_batch, "core", depth)
                with forward_context(ForwardContext(backend)):
                    hidden = self.model.advance_loop(hidden, positions, batch, depth)
            if self.model.dflash_layer_ids:
                aux = [self.model.dflash_features[i] for i in self.model.dflash_layer_ids]
        else:
            hidden = self.model(input_ids, positions, forward_batch, input_embeds)
            if self.model.dflash_layer_ids:
                hidden, aux = hidden
        return self.logits_processor(input_ids, hidden, self.lm_head, forward_batch, aux)

    def set_dflash_layers_to_capture(self, layer_ids):
        """Physical layer outputs from the final recurrence, in trained order."""
        if (not layer_ids or len(set(layer_ids)) != len(layer_ids)
                or any(type(i) is not int or not 0 <= i < self.config.num_hidden_layers
                       for i in layer_ids)):
            raise ValueError("Ouro DFlash requires unique physical layer IDs in range")
        self.model.dflash_layer_ids = tuple(layer_ids)

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def prepare_recurrent(self, input_ids, positions, batch):
        return self.model.embed_tokens(input_ids), None

    def advance_recurrent(self, hidden, positions, groups, injected=None):
        return self.model.advance_batch(hidden, positions, groups)

    def readout_recurrent(self, hidden, positions, groups):
        from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

        return bf16_gemm_dispatch(hidden, self.lm_head.weight, None).float()

    def finish_recurrent(self, hidden, positions, groups):
        return hidden

    def get_embed_and_head(self):
        return self.model.embed_tokens.weight, self.lm_head.weight

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        parameters = dict(self.named_parameters())
        shards = (
            (".q_proj.", ".qkv_proj.", "q"),
            (".k_proj.", ".qkv_proj.", "k"),
            (".v_proj.", ".qkv_proj.", "v"),
            (".gate_proj.", ".gate_up_proj.", 0),
            (".up_proj.", ".gate_up_proj.", 1),
        )
        required = set()
        for name in parameters:
            parts = [src for src, dst, _ in shards if dst in name]
            if parts:
                for src, dst, _ in shards:
                    if dst in name:
                        required.add(name.replace(dst, src))
            else:
                required.add(name)
        seen, loaded = set(), set()
        for name, tensor in weights:
            if name.endswith(".rotary_emb.inv_freq"):
                continue
            if self.config.tie_word_embeddings and name == "lm_head.weight":
                continue
            if name not in required or name in seen:
                raise ValueError(f"Unexpected or duplicate Ouro weight: {name}")
            seen.add(name)
            target, shard = name, None
            for src, dst, index in shards:
                if src in name:
                    target, shard = name.replace(src, dst), index
                    break
            param = parameters[target]
            loader = getattr(param, "weight_loader", default_weight_loader)
            if shard is None:
                loader(param, tensor)
            else:
                loader(param, tensor, shard)
            loaded.add(target)
        if missing := required - seen:
            raise ValueError(f"Missing Ouro checkpoint weights: {sorted(missing)}")
        return loaded


EntryClass = OuroForCausalLM
