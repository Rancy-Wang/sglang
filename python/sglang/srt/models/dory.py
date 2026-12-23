"""Native Dory with physical sublayers and depth-indexed paged attention.

The raw NVIDIA checkpoint uses alternating attention and MLP sublayers.
Numerical conventions follow vllm-project/vllm#60149.
"""

import logging
from contextlib import nullcontext

import torch
import torch.nn.functional as F
from sglang.srt.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
)
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.rotary_embedding import get_rope
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.runtime_context import get_parallel, get_spec
from sglang.srt.utils import add_prefix
from torch import nn


def unit(x):
    y = x.float()
    return (y * torch.rsqrt((y * y).sum(-1, keepdim=True) + 1e-6)).to(x.dtype)


def wide_unit(x):
    # FLA reduces each vector in FP32. Its flat view requires compact
    # rows, including the Q/K slices of the packed projection.
    if x.is_cuda and x.numel():
        from sglang.kernels.ops.attention.fla.l2norm import l2norm_fwd

        return l2norm_fwd(x.contiguous(), eps=1e-6)
    return unit(x)


class DoryAttention(nn.Module):
    def __init__(self, c, kind, slots, prefix):
        super().__init__()
        h, d = c.hidden_size, c.head_dim
        heads, kv = c.num_attention_heads, c.num_key_value_heads
        n = heads * d
        self.dim = d
        self.sizes = (n, kv * d, kv * d)
        self.qkv_proj = QKVParallelLinear(
            h, d, heads, kv, bias=False, prefix=f"{prefix}.qkv_proj"
        )
        self.g_proj = ReplicatedLinear(h, n, bias=False, prefix=f"{prefix}.g_proj")
        self.o_proj = ReplicatedLinear(n, h, bias=False, prefix=f"{prefix}.o_proj")
        self.sqk = nn.Parameter(torch.empty(n))
        self.s_gate = nn.Parameter(torch.empty(n))
        self.q_gain = d**0.5 / c.initializer_range
        g = c.attention_output_gate_logit_scale_init
        self.g_gain = (h**0.5 if g is None else g) ** 0.5 / c.initializer_range
        self.rope = get_rope(
            d,
            d,
            c.max_position_embeddings,
            c.rope_parameters[kind]["rope_theta"],
            is_neox_style=True,
            dtype=torch.float32,
        )
        # Triton extend masks distances > sliding_window_size. Decode uses
        # the count returned by get_attention_sliding_window_size instead.
        window = c.sliding_window if kind == "sliding_attention" else 0
        self.attn = nn.ModuleList(
            RadixAttention(heads, d, d**-0.5, kv, slot, sliding_window_size=window - 1)
            for slot in slots
        )
        for layer in self.attn:
            layer.dory_window = window

    def forward(self, x, positions, groups):
        q, k, v = self.qkv_proj(x)[0].split(self.sizes, -1)
        gate = self.g_proj(x)[0]
        q, k = self.rope(positions, q, k)
        # Normalize independently over each 256-dimensional head.
        q = wide_unit(q.unflatten(-1, (-1, self.dim))).flatten(-2)
        q = (q.float() * (self.sqk.float() * self.q_gain).square()).to(x.dtype)
        k = wide_unit(k.unflatten(-1, (-1, self.dim))).flatten(-2)
        parts = []
        for depth, start, end, fb, backend in groups:
            # In last_loop every loop replaces only this invocation's new
            # slots. Earlier tokens retain the final loop of their own step.
            layer = self.attn[0 if len(self.attn) == 1 else depth]
            private = getattr(fb, "lcs_private_attention", None)
            if private is not None:
                parts.append(private(q[start:end], k[start:end], v[start:end], layer))
                continue
            with (
                forward_context(ForwardContext(backend))
                if backend is not None
                else nullcontext()
            ):
                parts.append(layer(q[start:end], k[start:end], v[start:end], fb))
        a = parts[0] if len(parts) == 1 else torch.cat(parts)
        gain = (self.s_gate.float() * self.g_gain).square()
        y = (a.float() * torch.sigmoid(gate.float() * gain)).to(x.dtype)
        return self.o_proj(wide_unit(y))[0]


class DoryMLP(nn.Module):
    def __init__(self, c, prefix):
        super().__init__()
        h, m = c.hidden_size, c.intermediate_size
        self.gate_up_proj = MergedColumnParallelLinear(
            h, [m, m], bias=False, prefix=f"{prefix}.gate_up_proj"
        )
        self.down_proj = ReplicatedLinear(
            m, h, bias=False, prefix=f"{prefix}.down_proj"
        )
        self.suv_gate = nn.Parameter(torch.empty(m))
        self.suv_up = nn.Parameter(torch.empty(m))
        self.gain = h**0.5

    def forward(self, x):
        gate, up = self.gate_up_proj(x)[0].chunk(2, -1)
        gate = (gate.float() * (self.suv_gate.float() * self.gain)).to(x.dtype)
        up = (up.float() * (self.suv_up.float() * self.gain)).to(x.dtype)
        h = (F.silu(gate.float()) * up.float()).to(x.dtype)
        return self.down_proj(wide_unit(h))[0]


class DoryLayer(nn.Module):
    def __init__(self, c, i, slots, prefix):
        super().__init__()
        kind = c.layer_types[i]
        self.dory_mlp_only = kind == "mlp"
        alpha = nn.Parameter(torch.empty(c.hidden_size))
        self.scale = c.ngpt_alpha_init / c.initializer_range
        if self.dory_mlp_only:
            self.mlp_alpha = alpha
            self.mixer = DoryMLP(c, prefix)
        else:
            self.attn_alpha = alpha
            self.mixer = DoryAttention(c, kind, slots, prefix)

    def forward(self, x, positions, groups):
        if self.dory_mlp_only:
            alpha, y = self.mlp_alpha, self.mixer(x)
        else:
            alpha, y = self.attn_alpha, self.mixer(x, positions, groups)
        rate = (alpha.float() * self.scale).abs()
        old = wide_unit(x).float()
        return wide_unit(old + rate * (wide_unit(y).float() - old)).to(x.dtype)


class DoryLogitsProcessor(LogitsProcessor):
    def __init__(self, config):
        super().__init__(config)
        self.std = config.initializer_range

    def _compute_lm_head(self, hidden_states, lm_head, embedding_bias=None):
        logits = super()._compute_lm_head(hidden_states, lm_head, embedding_bias)
        return logits.float() * (lm_head.logit_scale.float() / self.std)


class DoryBackbone(nn.Module):
    def __init__(self, c, prefix):
        super().__init__()
        self.start_layer, self.end_layer = 0, c.num_hidden_layers
        self.embeddings = VocabParallelEmbedding(
            c.vocab_size, c.hidden_size, prefix=add_prefix("embeddings", prefix)
        )
        mapping = [[] for _ in c.layer_types]
        for slot, i in enumerate(c.attention_order):
            mapping[i].append(slot)
        self.layers = nn.ModuleList(
            DoryLayer(c, i, slots, add_prefix(f"layers.{i}.mixer", prefix))
            for i, slots in enumerate(mapping)
        )
        self.dflash_layer_ids = ()
        self.dflash_tap_depths = {}
        self.dflash_features = {}
        self._dflash_capture_active = False
        self._dflash_capture_depth = None
        self._dflash_capture_rows = None
        self._dflash_capture_all_depths = False
        self.capture_recurrent_taps = False

    def section(self, first, last, x, positions, groups):
        capture = self._dflash_capture_active
        if capture:
            if len(groups) != 1 or groups[0][1:3] != (0, len(x)):
                raise ValueError("Dory DFLASH capture requires one full depth group")
            depth = (
                groups[0][0]
                if self._dflash_capture_depth is None
                else self._dflash_capture_depth
            )
            all_depths = self._dflash_capture_all_depths
            rows = self._dflash_capture_rows
        for i in range(first, last):
            x = self.layers[i](x, positions, groups)
            if capture and i % 2:
                # The preceding attention owns the slot for this visit. Capture
                # before advance_recurrent normalizes the end of the section.
                attn = self.layers[i - 1].mixer.attn
                if all_depths:
                    matched = [
                        a.layer_id for a in attn if a.layer_id in self.dflash_layer_ids
                    ]
                    if matched:
                        if rows is not None:
                            batch, width, start, end = rows
                            captured = x.view(batch, width, -1)[:, start:end].clone()
                        else:
                            captured = x.clone()
                        for lid in matched:
                            self.dflash_features[lid] = captured
                else:
                    index = attn[depth if len(attn) > 1 else 0].layer_id
                    if index in self.dflash_layer_ids:
                        if rows is not None:
                            batch, width, start, end = rows
                            captured = x.view(batch, width, -1)[:, start:end].clone()
                        else:
                            captured = x.clone()
                        self.dflash_features[index] = captured
        return x


class DoryForCausalLM(nn.Module):
    has_injection = True
    supports_recurrent_execution = True

    def __init__(self, config, quant_config=None, prefix=""):
        super().__init__()
        config.validate_layout()
        if (
            get_parallel().tp_size != 1
            or get_parallel().pp_size != 1
            or quant_config is not None
        ):
            raise ValueError("Native Dory requires TP=PP=1 and unquantized weights")
        self.config = config
        self.model = DoryBackbone(config, add_prefix("model", prefix))
        self.start_layer, self.end_layer = 0, config.num_hidden_layers
        self.first = config.n_input_layers
        self.last = self.first + config.n_recurrent_layers
        self.lm_head = ParallelLMHead(
            config.vocab_size, config.hidden_size, prefix=add_prefix("lm_head", prefix)
        )
        self.lm_head.logit_scale = nn.Parameter(torch.empty(config.vocab_size))
        self.logits_processor = DoryLogitsProcessor(config)
        self._dflash_head = None
        self._dflash_started = False

    def get_input_embeddings(self):
        return self.model.embeddings

    def get_embed_and_head(self):
        return self.model.embeddings.weight, self.lm_head.weight

    def get_dflash_noise_embedding_scale(self):
        return self.config.hidden_size**0.5

    def set_dflash_layers_to_capture(self, layer_ids):
        c = self.config
        if (c.total_ut_steps, c.recurrent_kv_cache_mode, c.post_kv_repeats) != (
            4,
            "per_loop",
            1,
        ):
            raise ValueError(
                "Dory DFLASH requires four loops, per_loop and one post pass"
            )
        limit = c.logical_attention_layers - 1
        if (
            not layer_ids
            or any(type(i) is not int or not 0 <= i < limit for i in layer_ids)
            or any(a >= b for a, b in zip(layer_ids, layer_ids[1:]))
        ):
            raise ValueError("Dory taps must be increasing non-final logical block IDs")
        tap_depths = {}
        for phys, layer in enumerate(self.model.layers):
            if layer.dory_mlp_only:
                continue
            role = (
                "pre"
                if phys < self.first
                else "core"
                if phys < self.last
                else "post"
            )
            for slot_depth, attn_mod in enumerate(layer.mixer.attn):
                if attn_mod.layer_id in layer_ids:
                    tap_depths[attn_mod.layer_id] = (role, slot_depth)
        if len(tap_depths) != len(layer_ids):
            raise ValueError("Unresolved Dory DFLASH tap layer IDs")
        self.model.dflash_tap_depths = tap_depths
        self.model.dflash_layer_ids = tuple(layer_ids)

    @torch.no_grad()
    def _refresh_dflash_head(self):
        # Dense TP1 only. Preserve the original target readout and the address
        # used by the selector. Never register another checkpoint parameter.
        weight = self.lm_head.weight
        if self._dflash_head is None:
            head = nn.Module()
            head.org_vocab_size = self.config.vocab_size
            head.register_buffer("weight", torch.empty_like(weight), persistent=False)
            self._dflash_head = head
        denom = self.config.initializer_range * self.get_dflash_noise_embedding_scale()
        # Match the CPU binding's FP32 division; CUDA scalar division can
        # round a precomputed reciprocal differently before the BF16 cast.
        gain = self.lm_head.logit_scale.float() / weight.new_full(
            (1,), denom, dtype=torch.float32
        )
        for start in range(0, len(gain), 4096):
            rows = slice(start, start + 4096)
            self._dflash_head.weight[rows].copy_(
                weight[rows].float() * gain[rows, None]
            )

    def get_dflash_lm_head(self):
        if self._dflash_head is None:
            self._refresh_dflash_head()
        return self._dflash_head

    def get_attention_sliding_window_size(self):
        return self.config.sliding_window

    def prepare_recurrent(self, input_ids, positions, batch, input_embeds=None):
        x = self.model.embeddings(input_ids) if input_embeds is None else input_embeds
        x = self.model.section(
            0, self.first, x, positions, [(0, 0, len(x), batch, None)]
        )
        return x, x

    def advance_recurrent(self, hidden, positions, groups, injected):
        combined = wide_unit(hidden + injected)
        return wide_unit(
            self.model.section(self.first, self.last, combined, positions, groups)
        )

    def post_hidden(self, hidden, positions, groups):
        return self.model.section(self.last, self.end_layer, hidden, positions, groups)

    def finish_recurrent(self, hidden, positions, groups):
        return self.post_hidden(hidden, positions, groups)

    def readout_recurrent(self, hidden, positions, groups):
        return self.logits_processor._compute_lm_head(
            self.post_hidden(hidden, positions, groups), self.lm_head
        )

    @torch.no_grad()
    def forward(self, input_ids, positions, forward_batch, input_embeds=None, **kwargs):
        if not self.model.dflash_layer_ids:
            return self._forward_target(
                input_ids, positions, forward_batch, input_embeds
            )
        self.model.dflash_features = {}
        self.model._dflash_capture_active = True
        if self._dflash_head is not None:
            self._dflash_started = True
        try:
            return self._forward_target(
                input_ids, positions, forward_batch, input_embeds
            )
        finally:
            self.model._dflash_capture_active = False

    def _forward_target(self, input_ids, positions, forward_batch, input_embeds):
        runtime = getattr(self, "timeline_runtime", None)
        endpoints = {self.config.total_ut_steps}
        if get_spec().speculative_algorithm == "LOOPSPEC":
            endpoints.update(get_spec().speculative_draft_depth or ())
        if runtime is not None:
            runtime.ensure_prefill(forward_batch.out_cache_loc, endpoints)

        def view(role, depth):
            if runtime is None:
                return forward_batch, None
            return runtime.target_batch(forward_batch, role, depth)

        batch, backend = view("pre", 0)
        with (
            forward_context(ForwardContext(backend))
            if backend is not None
            else nullcontext()
        ):
            x, initial = self.prepare_recurrent(
                input_ids, positions, batch, input_embeds
            )
        for depth in range(self.config.total_ut_steps):
            groups = [(depth, 0, len(x), *view("core", depth))]
            x = self.advance_recurrent(x, positions, groups, initial)
            if depth + 1 in endpoints:
                groups = [(depth, 0, len(x), *view("post", depth))]
                post = self.post_hidden(x, positions, groups)
        ids = self.model.dflash_layer_ids
        aux = [self.model.dflash_features[i] for i in ids] if ids else None
        return self.logits_processor(
            input_ids, post, self.lm_head, forward_batch, aux_hidden_states=aux
        )

    def load_weights(self, weights):
        if self._dflash_started:
            raise RuntimeError("Rebuild the Dory DFLASH worker before updating weights")
        params = dict(self.named_parameters())
        packed = {
            "qkv_proj": [("q_proj", "q"), ("k_proj", "k"), ("v_proj", "v")],
            "gate_up_proj": [("gate_proj", 0), ("up_proj", 1)],
        }
        expected = {}
        for target in params:
            path = target.replace("model.", "backbone.", 1)
            chunks = packed.get(target.split(".")[-2], ())
            if chunks:
                for src, shard in chunks:
                    expected[path.replace(target.split(".")[-2], src)] = (target, shard)
            else:
                expected[path] = (target, None)
        self.loaded_tensor_count = 0
        for name, tensor in weights:
            if name not in expected:
                raise ValueError(f"Unexpected or duplicate Dory weight {name}")
            target, shard = expected.pop(name)
            param = params[target]
            loader = getattr(param, "weight_loader", default_weight_loader)
            if shard is None:
                loader(param, tensor)
            else:
                loader(param, tensor, shard)
            self.loaded_tensor_count += 1
        if expected:
            raise ValueError(f"Missing Dory weights {list(expected)[:8]}")
        if (
            self._dflash_head is not None
            or get_spec().speculative_algorithm in ("DFLASH", "LCSH")
        ):
            self._refresh_dflash_head()
        logging.getLogger(__name__).info(
            "Loaded %d Dory checkpoint tensors", self.loaded_tensor_count
        )
        return set(params)


EntryClass = DoryForCausalLM
