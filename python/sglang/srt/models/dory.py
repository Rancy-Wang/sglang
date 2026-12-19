"""Native Dory with physical sublayers and depth-indexed paged attention.

The raw NVIDIA checkpoint uses alternating attention and MLP sublayers.
Numerical conventions follow vllm-project/vllm#60149.
"""

import logging
from contextlib import contextmanager, nullcontext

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
from sglang.srt.runtime_context import get_parallel, get_schedule, get_spec
from sglang.srt.utils import add_prefix
from torch import nn


def unit(x):
    y = x.float()
    return (y * torch.rsqrt((y * y).sum(-1, keepdim=True) + 1e-6)).to(x.dtype)


@contextmanager
def projection_precision():
    # Verification and AR multiply identical rows at different batch widths.
    # Avoid rounding split-K partial sums to BF16. Keep native BF16 GEMMs
    # and scope the settings to this worker's Dory forward/capture.
    backend = torch.backends.cuda.matmul
    flag = backend.allow_bf16_reduced_precision_reduction
    split = getattr(backend, "allow_bf16_reduced_precision_reduction_split_k", None)
    previous = flag if split is None else (flag, split)
    # PyTorch supports disabling split-K only with cuBLASLt.
    blas = torch.backends.cuda.preferred_blas_library() if split is not None else None
    try:
        if blas is not None:
            torch.backends.cuda.preferred_blas_library("cublaslt")
        backend.allow_bf16_reduced_precision_reduction = (
            False if split is None else (False, False)
        )
        yield
    finally:
        backend.allow_bf16_reduced_precision_reduction = previous
        if blas is not None:
            torch.backends.cuda.preferred_blas_library(blas)


def cross_depth_layout(config):
    # All methods, including the AR denominator, use the same policy. Other
    # cache/depth layouts are AR-only and need no multi-lane projections.
    return config.total_ut_steps == 4 and config.recurrent_kv_cache_mode == "per_loop"


def wide_unit(x):
    # A torch reduction over a wide row can change its reduction tree with
    # the number of other rows. One FLA program per vector keeps the FP32
    # sum local to that vector, even across AR and mixed-depth replays.
    if x.is_cuda and x.numel():
        from sglang.kernels.ops.attention.fla.l2norm import l2norm_fwd

        return l2norm_fwd(x.contiguous(), eps=1e-6)
    return unit(x)


def projection_floor(config):
    if not cross_depth_layout(config):
        return 16
    # Up to four verification positions plus one new draft per request.
    # Size for the supported graph buckets, capped at the B=16 bucket.
    limit = min(16, get_schedule().max_running_requests or 16)
    return max(16, ((limit * (config.total_ut_steps + 1) + 15) // 16) * 16)


def projection_rows(x, minimum):
    # Small decode cohorts otherwise switch between matrix-vector and
    # matrix-matrix accumulation across AR, speculative lanes and verification.
    # Only pad GEMM input rows. No extra positions reach RoPE or paged KV.
    if 0 < len(x) < minimum:
        return F.pad(x, (0, 0, 0, minimum - len(x)))
    return x


class DoryAttention(nn.Module):
    def __init__(self, c, kind, slots, prefix):
        super().__init__()
        self.normalize = wide_unit if cross_depth_layout(c) else unit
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

    def forward(self, x, positions, groups, minimum):
        rows = projection_rows(x, minimum)
        q, k, v = self.qkv_proj(rows)[0][: len(x)].split(self.sizes, -1)
        gate = self.g_proj(rows)[0][: len(x)]
        q, k = self.rope(positions, q, k)
        # Q and K are strided slices of the packed projection. Split only
        # their last dimension, preserving the original token stride.
        q = unit(q.unflatten(-1, (-1, self.dim))).flatten(-2)
        q = (q.float() * (self.sqk.float() * self.q_gain).square()).to(x.dtype)
        k = unit(k.unflatten(-1, (-1, self.dim))).flatten(-2)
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
        return self.o_proj(projection_rows(self.normalize(y), minimum))[0][: len(y)]


class DoryMLP(nn.Module):
    def __init__(self, c, prefix):
        super().__init__()
        self.normalize = wide_unit if cross_depth_layout(c) else unit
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

    def forward(self, x, minimum):
        gate, up = self.gate_up_proj(projection_rows(x, minimum))[0][: len(x)].chunk(
            2, -1
        )
        gate = (gate.float() * (self.suv_gate.float() * self.gain)).to(x.dtype)
        up = (up.float() * (self.suv_up.float() * self.gain)).to(x.dtype)
        h = (F.silu(gate.float()) * up.float()).to(x.dtype)
        return self.down_proj(projection_rows(self.normalize(h), minimum))[0][: len(h)]


class DoryLayer(nn.Module):
    def __init__(self, c, i, slots, prefix):
        super().__init__()
        kind = c.layer_types[i]
        self.normalize = wide_unit if cross_depth_layout(c) else unit
        self.dory_mlp_only = kind == "mlp"
        alpha = nn.Parameter(torch.empty(c.hidden_size))
        self.scale = c.ngpt_alpha_init / c.initializer_range
        if self.dory_mlp_only:
            self.mlp_alpha = alpha
            self.mixer = DoryMLP(c, prefix)
        else:
            self.attn_alpha = alpha
            self.mixer = DoryAttention(c, kind, slots, prefix)

    def forward(self, x, positions, groups, minimum):
        if self.dory_mlp_only:
            alpha, y = self.mlp_alpha, self.mixer(x, minimum)
        else:
            alpha, y = self.attn_alpha, self.mixer(x, positions, groups, minimum)
        rate = (alpha.float() * self.scale).abs()
        old = self.normalize(x).float()
        return self.normalize(old + rate * (self.normalize(y).float() - old)).to(
            x.dtype
        )


class DoryLogitsProcessor(LogitsProcessor):
    def __init__(self, config):
        super().__init__(config)
        self.std = config.initializer_range
        self.minimum = projection_floor(config)
        self.precision = (
            projection_precision if cross_depth_layout(config) else nullcontext
        )

    def _compute_lm_head(self, hidden_states, lm_head, embedding_bias=None):
        with self.precision():
            logits = super()._compute_lm_head(
                projection_rows(hidden_states, self.minimum), lm_head, embedding_bias
            )[: len(hidden_states)]
        return logits.float() * (lm_head.logit_scale.float() / self.std)


class DoryBackbone(nn.Module):
    def __init__(self, c, prefix):
        super().__init__()
        self.precision = projection_precision if cross_depth_layout(c) else nullcontext
        self.minimum = projection_floor(c)
        self.cross_depth = cross_depth_layout(c)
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

    def section(self, first, last, x, positions, groups):
        # A prompt may arrive alone or packed alongside a longer request.
        # Use the large-M projection family for both prefill schedules.
        minimum = self.minimum
        if self.cross_depth and groups[0][3].forward_mode.is_extend():
            minimum = 128
        with self.precision():
            for i in range(first, last):
                x = self.layers[i](x, positions, groups, minimum)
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
        self.normalize = wide_unit if cross_depth_layout(config) else unit
        self.model = DoryBackbone(config, add_prefix("model", prefix))
        self.start_layer, self.end_layer = 0, config.num_hidden_layers
        self.first = config.n_input_layers
        self.last = self.first + config.n_recurrent_layers
        self.lm_head = ParallelLMHead(
            config.vocab_size, config.hidden_size, prefix=add_prefix("lm_head", prefix)
        )
        self.lm_head.logit_scale = nn.Parameter(torch.empty(config.vocab_size))
        self.logits_processor = DoryLogitsProcessor(config)

    def get_input_embeddings(self):
        return self.model.embeddings

    def get_attention_sliding_window_size(self):
        return self.config.sliding_window

    def prepare_recurrent(self, input_ids, positions, batch, input_embeds=None):
        x = self.model.embeddings(input_ids) if input_embeds is None else input_embeds
        x = self.model.section(
            0, self.first, x, positions, [(0, 0, len(x), batch, None)]
        )
        return x, x

    def advance_recurrent(self, hidden, positions, groups, injected):
        combined = self.normalize(hidden + injected)
        return self.normalize(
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
        return self.logits_processor(input_ids, post, self.lm_head, forward_batch)

    def load_weights(self, weights):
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
        logging.getLogger(__name__).info(
            "Loaded %d Dory checkpoint tensors", self.loaded_tensor_count
        )
        return set(params)


EntryClass = DoryForCausalLM
