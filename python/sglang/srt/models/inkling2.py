"""Inkling-2-Mini and d24 VarLoop text decoder for the SGLang v0.5.22 runtime.

Loop order and stream ownership follow upstream 5c7b970. This backend uses
RadixAttention, the Inkling convolution pool and BF16 activations on SM80.
"""

from collections.abc import Iterable
from typing import ClassVar

import torch
from sglang.srt.distributed import tensor_model_parallel_all_reduce
from sglang.srt.layers.aux_hidden_states import AuxHiddenStatePacker
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.inkling_common.inkling2_moe import Inkling2MoE, expert_shard
from sglang.srt.models.inkling_common.inkling2_sconv import ShortConvolution
from sglang.srt.models.inkling_common.kernels.inkling2 import inkling2_score
from sglang.srt.models.inkling_common.sconv import SconvType
from sglang.srt.runtime_context import get_exec, get_parallel
from torch import nn
from torch.nn import functional as F


def rms(x, gain=None, eps=1e-6):
    x = x.float()
    y = x * (x.square().mean(-1, keepdim=True) + eps).rsqrt()
    return y if gain is None else y * gain


def clipped(x, limit, gain=None):
    x = x.float()
    if gain is not None:
        x = x * gain
    return (
        x * (limit / (x.norm(dim=-1, keepdim=True) + 1e-6)).clamp_max(1.0)
    ).bfloat16()


def mix(sources, queries):
    """Normalized-value AttnRes, with FP32 residual scores and accumulation."""
    states = rms(torch.stack(sources, dim=1))
    queries = queries.float().reshape(-1, states.shape[-1])
    scores = (queries @ states.transpose(1, 2)) * (states.shape[-1] ** -0.5)
    return (scores.softmax(-1) @ states).unbind(1)


class Controller(nn.Module):
    def __init__(self, h, rank):
        super().__init__()
        self.down_weight = nn.Parameter(torch.empty(rank, 2 * h))
        self.forget_weight = nn.Parameter(torch.empty(h, rank))
        self.gain_weight = nn.Parameter(torch.empty(h, rank))

    def forward(self, x, message):
        both = torch.cat((rms(x), rms(message)), -1)
        z = F.linear(both.bfloat16(), self.down_weight).float()
        forget = F.linear(z, self.forget_weight.float()).tanh()
        gain = F.linear(z, self.gain_weight.float()).tanh()
        return (1 - forget) * x + gain * message


def parameter_group(**shapes):
    module = nn.Module()
    for name, shape in shapes.items():
        module.register_parameter(name, nn.Parameter(torch.empty(shape)))
    return module


class Inkling2Attention(nn.Module):
    def __init__(self, c, i, tp):
        super().__init__()
        self.cfg = c
        self.local = i in c.local_layer_ids
        h, d, rd = c.hidden_size, c.head_dim, c.d_rel
        self.heads, self.kv = c.num_attention_heads // tp, c.num_key_value_heads // tp
        self.tp = tp
        for name, dim in (
            ("wq_du", self.heads * d),
            ("wk_dv", self.kv * d),
            ("wv_dv", self.kv * d),
            ("wr_du", self.heads * rd),
            ("attn_sink_proj", self.heads),
            ("gate_attn", self.heads * d),
        ):
            setattr(self, name, nn.Linear(h, dim, bias=False))
        self.wo_ud = nn.Linear(self.heads * d, h, bias=False)
        self.q_l2_clip = parameter_group(scale=(self.heads, d))
        self.rel_l2_clip = parameter_group(scale=(self.heads, rd))
        self.rel_logits_proj = parameter_group(proj=(rd, c.rel_extent))
        self.register_buffer(
            "zero_sink", torch.zeros(self.heads, dtype=torch.float32), persistent=False
        )
        for name, stream in (
            ("k", SconvType.K_LOCAL if self.local else SconvType.K_FULL),
            ("v", SconvType.V_LOCAL if self.local else SconvType.V_FULL),
        ):
            setattr(
                self,
                name + "_sconv",
                ShortConvolution(
                    self.kv * d,
                    c.sconv_kernel_size,
                    stream,
                    layer_id=i,
                    is_dynamic=not self.local,
                    dynamic_input_size=h,
                    n_heads=self.kv,
                ),
            )
        repeats = (
            c.loop_config["num_passes"]
            if i in c.loop_core_layers and not c.loop_share_cache
            else 1
        )
        self.attn = nn.ModuleList(
            [
                RadixAttention(
                    self.heads,
                    d,
                    d**-0.5,
                    self.kv,
                    c.cache_layer_id(i, p),
                    sliding_window_size=c.sliding_window_size - 1 if self.local else -1,
                    use_prefill_attention_wrapper=False,
                )
                for p in range(repeats)
            ]
        )
        for layer in self.attn:
            layer.unified_deterministic_decode = True

    def forward(self, streams, positions, batch, pass_idx, slot):
        c = self.cfg
        qin, kin, vin = streams
        q = clipped(
            self.wq_du(qin).view(-1, self.heads, c.head_dim),
            c.qk_l2_clip_threshold,
            self.q_l2_clip.scale,
        )
        r = clipped(
            self.wr_du(qin).view(-1, self.heads, c.d_rel),
            c.rel_l2_clip_threshold,
            self.rel_l2_clip.scale,
        )
        if not self.local and c.log_scaling_n_floor:
            tau = (
                1
                + c.log_scaling_alpha
                * ((positions.float() + 1) / c.log_scaling_n_floor).clamp_min(1.0).log()
            )
            q = (q * tau[:, None, None]).bfloat16()
            r = (r * tau[:, None, None]).bfloat16()
        bias = r @ self.rel_logits_proj.proj
        aux = torch.cat((bias, self.attn_sink_proj(qin)[..., None]), -1).contiguous()
        with (
            self.k_sconv.state_layer_override(slot),
            self.v_sconv.state_layer_override(slot),
        ):
            k = self.k_sconv(
                self.wk_dv(kin),
                positions,
                batch,
                dynamic_input=None if self.local else kin,
            )
            v = self.v_sconv(
                self.wv_dv(vin),
                positions,
                batch,
                dynamic_input=None if self.local else vin,
            )
        k = clipped(k.view(-1, self.kv, c.head_dim), c.qk_l2_clip_threshold)
        v = rms(v.view(-1, self.kv, c.head_dim)).bfloat16()
        attention = self.attn[0 if c.loop_share_cache else pass_idx]
        out = attention(
            q,
            k,
            v,
            batch,
            sinks=self.zero_sink,
            score_mod=inkling2_score,
            aux_tensors=[aux],
        )
        gated = (
            out.view_as(q.flatten(1)).float() * self.gate_attn(qin).float().sigmoid()
        )
        result = self.wo_ud(gated.bfloat16())
        return tensor_model_parallel_all_reduce(result) if self.tp > 1 else result


class Inkling2Layer(nn.Module):
    def __init__(self, c, i, tp, storage):
        super().__init__()
        self.i = i
        self.cfg = c
        h = c.hidden_size
        self.attn = Inkling2Attention(c, i, tp)
        self.mlp = Inkling2MoE(c, tp, storage)
        for name in (
            ("attn",) if self.attn.local else ("q_input", "k_input", "v_input")
        ) + ("mlp",):
            setattr(self, name + "_norm", parameter_group(weight=(h,)))
        self.controllers = nn.ModuleDict()
        if i in c.loop_core_layers:
            for name in ("attn", "k", "v", "mlp"):
                self.controllers[name] = Controller(h, c.loop_config["gate_rank"])
        self.attn_sconv = ShortConvolution(
            h, c.sconv_kernel_size, SconvType.ATTN, layer_id=i, tp_rank=0, tp_size=1
        )
        self.mlp_sconv = ShortConvolution(
            h, c.sconv_kernel_size, SconvType.MLP, layer_id=i, tp_rank=0, tp_size=1
        )

    def forward(self, state, positions, batch, p, bank, res):
        blocks, partial = state
        c, i = self.cfg, self.i
        slot = c.conv_layer_id(i, p)
        streams = (
            mix((*blocks, partial), res.attn_queries[i - 1]) if blocks else (partial,)
        )
        if self.attn.local:
            streams = streams * 3
            norms = (self.attn_norm,) * 3
        else:
            norms = (self.q_input_norm, self.k_input_norm, self.v_input_norm)
        if bank is not None:
            sources, queries = bank
            messages = mix(sources, queries[i - c.loop_core_layers.start])
            streams = tuple(
                self.controllers[name](x, messages[j])
                for j, (name, x) in enumerate(
                    zip(("attn", "k", "v"), streams, strict=True)
                )
            )
        if self.attn.local and bank is None:
            normalized = (rms(streams[0], norms[0].weight).bfloat16(),) * 3
        else:
            normalized = tuple(
                rms(x, n.weight).bfloat16() for x, n in zip(streams, norms, strict=True)
            )
        attn = self.attn(normalized, positions, batch, p, slot)
        with (
            self.attn_sconv.state_layer_override(slot),
            self.mlp_sconv.state_layer_override(slot),
        ):
            update = self.attn_sconv(attn, positions, batch).float()
            if i % c.n_layers_per_attn_res_block == 0:
                blocks = (*blocks, partial)
            else:
                update = partial.float() + update
            mlp_in = mix((*blocks, update), res.mlp_queries[i])[0]
            if bank is not None:
                mlp_in = self.controllers["mlp"](mlp_in, messages[3])
            mlp = self.mlp(rms(mlp_in, self.mlp_norm.weight).bfloat16())
            next_partial = update + self.mlp_sconv(mlp, positions, batch).float()
        return blocks, next_partial.bfloat16()


class Inkling2CausalLLM(nn.Module):
    def __init__(self, c, tp, storage):
        super().__init__()
        self.config = c
        h = c.hidden_size
        self.embed_tokens = VocabParallelEmbedding(c.padded_vocab_size, h)
        self.embed_norm = parameter_group(weight=(h,))
        self.norm = parameter_group(weight=(h,))
        self.lm_head = ParallelLMHead(c.padded_vocab_size, h)
        self.layers = nn.ModuleList(
            Inkling2Layer(c, i, tp, storage) for i in range(c.num_hidden_layers)
        )
        self.attn_res = nn.Module()
        self.attn_res.attn_queries = nn.ParameterList(
            nn.Parameter(
                torch.empty(
                    (h,) if i in c.local_layer_ids else (3, h), dtype=torch.float32
                )
            )
            for i in range(1, c.num_hidden_layers)
        )
        self.attn_res.mlp_queries = nn.ParameterList(
            nn.Parameter(torch.empty(h, dtype=torch.float32))
            for _ in range(c.num_hidden_layers)
        )
        self.attn_res.output_query = nn.Parameter(torch.empty(h, dtype=torch.float32))
        if c.loop_config:
            shape = (2 * len(c.loop_core_layers), h)
            self.middle_cycle_cross_pass_queries = nn.Parameter(
                torch.empty(shape, dtype=torch.float32)
            )
            self.middle_cycle_cross_pass_kv_queries = nn.Parameter(
                torch.empty(shape, dtype=torch.float32)
            )
        self.layers_to_capture = ()

    def get_input_embeddings(self):
        def embed(ids):
            return rms(self.embed_tokens(ids), self.embed_norm.weight).bfloat16()

        embed.weight = self.embed_tokens.weight
        embed.num_embeddings = self.embed_tokens.num_embeddings
        embed.shard_indices = self.embed_tokens.shard_indices
        return embed

    def forward(
        self,
        input_ids,
        positions,
        forward_batch,
        input_embeds=None,
        *,
        num_passes=None,
        taps=None,
    ):
        c = self.config
        taps = self.layers_to_capture if taps is None else tuple(taps)
        captured = (
            AuxHiddenStatePacker.for_batch(forward_batch, len(taps)) if taps else None
        )
        x = (
            self.get_input_embeddings()(input_ids)
            if input_embeds is None
            else rms(input_embeds, self.embed_norm.weight).bfloat16()
        )
        if x.shape[0] == 0:
            for _ in taps:
                captured.append(x)
            return x, captured.finalize() if captured is not None else None
        visit = 0

        def run(state, indices, p=0, bank=None):
            nonlocal visit
            for i in indices:
                if visit in taps:
                    captured.append(state[1])
                state = self.layers[i](
                    state, positions, forward_batch, p, bank, self.attn_res
                )
                visit += 1
            return state

        core = c.loop_core_layers
        if not c.loop_config:
            state = run(((), x), range(c.num_hidden_layers))
        else:
            passes = c.loop_config["num_passes"]
            if num_passes is not None:
                if (
                    type(num_passes) is not int
                    or not 1 <= num_passes <= passes
                    or (num_passes != passes and not c.loop_config["is_varloop"])
                ):
                    raise ValueError("Requested pass count outside allocated target")
                passes = num_passes
            prelude = run(((), x), range(core.start))
            q, kv = (
                self.middle_cycle_cross_pass_queries,
                self.middle_cycle_cross_pass_kv_queries,
            )
            queries = torch.stack((q[::2], kv[::2], kv[1::2], q[1::2]), 1)
            bank = None
            for p in range(passes):
                if p:
                    bank = ((*state[0][len(prelude[0]) + 1 :], state[1]), queries)
                state = run(prelude, core, p, bank)
            state = run(state, range(core.stop, c.num_hidden_layers))
        out = mix((*state[0], state[1]), self.attn_res.output_query)[0]
        out = rms(out, self.norm.weight).bfloat16()
        if visit in taps:
            captured.append(out)
        return out, captured.finalize() if captured is not None else None


class Inkling2ForConditionalGeneration(nn.Module):
    fall_back_to_pt_during_load = False
    allow_patterns_overrides: ClassVar[list[str]] = ["model*.safetensors"]

    def __init__(self, config, quant_config=None, prefix=""):
        super().__init__()
        self.config = config
        self.text_config = c = config.get_text_config()
        para = get_parallel()
        self.rank, self.tp = para.tp_rank, para.tp_size
        if get_exec().comm.enable_scattered_sconv:
            raise ValueError("Inkling2 requires full-width convolution state")
        if para.pp_size != 1 or para.attn_dp_enabled:
            raise ValueError(
                "Inkling2 requires one pipeline stage and non-DP attention"
            )
        if quant_config is not None:
            raise ValueError("Inkling2 loads per-layer expert formats directly")
        storage = getattr(config, "inkling2_expert_storage", "bf16")
        if storage not in ("bf16", "w4a16"):
            raise ValueError("inkling2_expert_storage must be bf16 or w4a16")
        if (
            c.num_attention_heads % self.tp
            or c.num_key_value_heads % self.tp
            or c.intermediate_size % self.tp
            or (c.num_attention_heads, c.num_key_value_heads, c.head_dim)
            != (c.swa_num_attention_heads, c.swa_num_key_value_heads, c.swa_head_dim)
            or c.pre_norm_pre_affine
            or c.final_norm_pre_affine
            or not c.attn_res_normalize_values
            or not c.use_value_norm_no_gamma
            or c.rms_norm_eps != 1e-6
            or c.o_bias
            or c.q_bias
        ):
            raise ValueError("Unsupported Inkling2 attention, norm or TP layout")
        self.start_layer, self.end_layer = 0, c.num_layer_visits
        self.llm = Inkling2CausalLLM(c, self.tp, storage)
        self.logits_processor = LogitsProcessor(c)

    @property
    def model(self):
        return self.llm

    @property
    def lm_head(self):
        return self.llm.lm_head

    def get_input_embeddings(self):
        return self.llm.get_input_embeddings()

    def get_draft_input_embeddings(self):
        return self.get_input_embeddings()

    def get_embed_and_head(self):
        return self.llm.embed_tokens.weight, self.lm_head.weight

    def get_dflash_valid_vocab_size(self):
        return self.text_config.vocab_size

    def get_attention_sliding_window_size(self):
        # The decode KV list includes the query itself. RadixAttention's
        # extend mask instead takes the largest allowed backward distance.
        return self.text_config.sliding_window_size

    def get_num_kv_cache_layers(self):
        return self.text_config.num_attention_layers

    @property
    def capture_aux_hidden_states(self):
        return bool(self.llm.layers_to_capture)

    def set_dflash_layers_to_capture(self, layer_ids):
        self.llm.layers_to_capture = tuple(
            self.text_config.resolve_dflash_capture_layers(layer_ids)
        )

    def set_dspark_layers_to_capture(self, layer_ids):
        ids = list(layer_ids or ())
        if (
            not ids
            or ids != sorted(set(ids))
            or ids[0] < 0
            or ids[-1] != self.text_config.num_layer_visits
        ):
            raise ValueError("DSpark needs sorted visits ending at post-final-norm")
        self.llm.layers_to_capture = tuple(ids)

    def set_eagle3_layers_to_capture(self, layer_ids=None):
        n = self.text_config.num_layer_visits
        ids = [2, n // 2, n - 3] if layer_ids is None else [i + 1 for i in layer_ids]
        if not ids or ids != sorted(set(ids)) or not 0 < ids[0] <= ids[-1] < n:
            raise ValueError("Eagle3 requires ordered pre-norm layer outputs")
        self.llm.layers_to_capture = tuple(ids)

    @torch.no_grad()
    def forward(self, input_ids, positions, forward_batch, input_embeds=None, **kwargs):
        if forward_batch.contains_mm_inputs():
            raise ValueError(
                "This Inkling2 backend expects text or external input_embeds"
            )
        hidden, aux = self.llm(input_ids, positions, forward_batch, input_embeds)
        return self.logits_processor(
            input_ids, hidden, self.lm_head, forward_batch, aux_hidden_states=aux
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters())
        loaded = set()
        experts = [{} for _ in self.llm.layers]
        for key, value in weights:
            name = key.removeprefix("model.")
            if name.startswith(("visual.", "mtp.")):
                continue
            name = name.replace(".embed.weight", ".embed_tokens.weight").replace(
                ".unembed.weight", ".lm_head.weight"
            )
            if ".mlp.experts." in name:
                i = int(name.split(".")[2])
                leaf = name.rsplit(".", 1)[1]
                if leaf in experts[i]:
                    raise ValueError(f"Duplicate expert tensor {key}")
                experts[i][leaf] = expert_shard(leaf, value, self.rank, self.tp)
                continue
            if name not in params or name in loaded:
                raise ValueError(f"Unexpected or duplicate Inkling2 tensor {key}")
            param = params[name]
            loader = getattr(param, "weight_loader", None)
            if loader is None:
                if ".attn." in name and param.shape != value.shape:
                    dim = 1 if name.endswith(".wo_ud.weight") else 0
                    if value.shape[dim] != param.shape[dim] * self.tp:
                        raise ValueError(f"Wrong TP extent for {key}")
                    value = value.chunk(self.tp, dim)[self.rank]
                if param.shape != value.shape:
                    raise ValueError(
                        f"Wrong shape for {key}: {value.shape} vs {param.shape}"
                    )
                loader = default_weight_loader
            loader(param, value)
            loaded.add(name)
        for i, (layer, parts) in enumerate(zip(self.llm.layers, experts, strict=True)):
            layer.mlp.install(parts)
            loaded.update(f"llm.layers.{i}.mlp.{w}_weight" for w in ("w13", "w2"))
        if missing := params.keys() - loaded:
            raise ValueError(f"Incomplete Inkling2 checkpoint: {sorted(missing)[:6]}")
        return loaded


class Inkling2LoopForConditionalGeneration(Inkling2ForConditionalGeneration):
    pass


EntryClass = [Inkling2ForConditionalGeneration, Inkling2LoopForConditionalGeneration]
