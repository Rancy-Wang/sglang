"""LCS argument validation, proposal sampling and captured linear dispatch."""

import torch
import os
from dataclasses import dataclass



@dataclass(frozen=True)
class ModelPolicy:
    block_width: int
    stages: int
    loops_per_stage: int
    private_kv: bool
    decoupled_layers: int


def model_policy(config):
    policies = {
        "ouro": ModelPolicy(4, 4, 1, False, 2),
        "huginn_raven": ModelPolicy(8, 8, 4, True, 0),
    }
    try:
        policy = policies[config.model_type]
    except KeyError:
        raise ValueError(f"LCS has no policy for {config.model_type}") from None
    if config.total_ut_steps != policy.stages * policy.loops_per_stage:
        raise ValueError("LCS policy must cover the complete target recurrence")
    return policy


def _active():
    from sglang.srt.model_executor.forward_context import (
        get_forward_context, has_forward_context,
    )

    return has_forward_context() and get_forward_context().use_lcs_v2_linear


class LinearMethod:
    def __init__(self, original):
        self.original = original

    def __getattr__(self, name):
        return getattr(self.original, name)

    def apply(self, layer, x, bias=None):
        from sglang.kernels.ops.gemm.lcs_v2 import matmul

        if _active():
            return matmul(x, layer.weight.T, x.dtype, bias)
        return self.original.apply(layer, x, bias)


class LMHeadMethod:
    """Keep the standard logits gather/softcap and only specialize its GEMM."""

    def __init__(self, original, fp32_output):
        self.original = original
        self.fp32_output = fp32_output

    def __call__(self, hidden, head, bias=None):
        from sglang.kernels.ops.gemm.lcs_v2 import matmul

        if _active():
            dtype = torch.float32 if self.fp32_output else hidden.dtype
            return matmul(hidden, head.weight.T, dtype, bias)
        return self.original(hidden, head, bias)


def install(model):
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    for module in model.modules():
        method = getattr(module, "quant_method", None)
        if type(method) is UnquantizedLinearMethod:
            module.quant_method = LinearMethod(method)
    processor = model.logits_processor
    processor._compute_lm_head = LMHeadMethod(
        processor._compute_lm_head, processor.use_fp32_lm_head
    )


def probabilities(logits, temperature, top_p):
    # Parameters have trailing singleton vocab axis and may vary by request.
    greedy = temperature == 0
    p = torch.softmax(logits.float() / temperature.clamp_min(1.e-20), -1)
    ordered, indices = torch.sort(p, descending=True, dim=-1)
    keep = (ordered.cumsum(-1) - ordered) <= top_p
    ordered = ordered * keep
    ordered = ordered / ordered.sum(-1, keepdim=True).clamp_min(1.e-30)
    p = torch.zeros_like(p).scatter(-1, indices, ordered)
    onehot = torch.zeros_like(p).scatter(-1, logits.argmax(-1, keepdim=True), 1.)
    return torch.where(greedy, onehot, p)


def draw(p, uniform):
    # Random numbers are supplied by the caller, so TP ranks share decisions.
    # Clamp the final cdf for rounding at 1 and avoid zero-mass leading bins.
    cdf = p.double().cumsum(-1)
    total = cdf[..., -1]
    threshold = torch.minimum(uniform.double() * total, torch.nextafter(total, torch.zeros_like(total)))
    return (cdf <= threshold.unsqueeze(-1)).sum(-1).clamp_max(p.shape[-1] - 1)


def reject_sample(p, q, token, acceptance_uniform, residual_uniform):
    p, q = p.double(), q.double()
    p = p / p.sum(-1, keepdim=True)
    q = q / q.sum(-1, keepdim=True).clamp_min(1.e-300)
    pt = p.gather(-1, token.unsqueeze(-1)).squeeze(-1)
    qt = q.gather(-1, token.unsqueeze(-1)).squeeze(-1)
    accepted = (qt > 0) & (acceptance_uniform * qt < pt)
    residual = (p - q).clamp_min(0)
    mass = residual.sum(-1, keepdim=True)
    # Zero mass implies p=q in exact arithmetic, so rejection is unreachable.
    law = torch.where(mass > 0, residual / mass.clamp_min(1.e-30), p)
    replacement = draw(law, residual_uniform)
    return accepted, torch.where(accepted, token, replacement)


def verify_block(target, proposals, tokens, width, uniforms):
    """Verify [anchor,d1,d2,d3], emit accepted drafts plus one correction.

    target/proposals: [B,4,V]/[B,3,V]; tokens: [B,4]. width includes
    the already emitted anchor. Returns emitted tokens, materialized count and
    first rejected edge (-1 for all accepted). Padding never affects the result.
    """
    capacity = tokens.shape[1]
    count = torch.ones_like(width)
    rejected = torch.full_like(width, -1)
    active = torch.ones_like(width, dtype=torch.bool)
    correction = draw(target[:, 0], uniforms[:, 0, 1])
    output = torch.zeros_like(tokens)
    for j in range(capacity - 1):
        valid = active & (j + 1 < width)
        ok, result = reject_sample(target[:, j], proposals[:, j], tokens[:, j + 1],
                                   uniforms[:, j, 0], uniforms[:, j, 1])
        output[:, j] = torch.where(valid, result, correction)
        rejected = torch.where(valid & ~ok, j, rejected)
        correction = torch.where(valid, result, correction)
        count = count + (valid & ok).to(count.dtype)
        active = valid & ok
        correction = torch.where(active, draw(target[:, j + 1], uniforms[:, j + 1, 1]), correction)
    output[:, capacity - 1] = correction
    # Place the correction at the first unaccepted position; later output is masked.
    output.scatter_(1, (count - 1).unsqueeze(1), correction.unsqueeze(1))
    return output, count, rejected

def handle_server_args(server_args):
    from sglang.srt.arg_groups.overrides import declare_resolution, model_config_of, resolving_view
    from sglang.srt.speculative.loopspec.config import handle_server_args as base_validate
    # Same native recurrent scheduler, model, backend and ownership constraints.
    base_validate(server_args, allowed_models=("OuroForCausalLM", "RavenForCausalLM"))
    cfg = resolving_view(server_args)
    model = model_config_of(server_args).hf_config
    policy = model_policy(model)
    layers = model.n_layers_in_recurrent_block if policy.private_kv else model.num_hidden_layers
    if policy.private_kv and (cfg.tp_size != 1 or model.post_kv_repeats != 1):
        raise ValueError('R32 LCS requires TP1 and compact target coda KV')
    decoupled = policy.decoupled_layers if cfg.lcs_decoupled_layers is None else cfg.lcs_decoupled_layers
    if not 0 <= decoupled <= layers:
        raise ValueError('lcs_decoupled_layers exceeds physical core layers')
    if cfg.dtype not in ('bfloat16', 'bf16') or cfg.kv_cache_dtype not in ('auto','bf16','bfloat16'):
        raise ValueError('LCS-v2 requires explicit BF16 model dtype and BF16 KV')
    if cfg.loopvq_codebook_dir or getattr(cfg,'specvq_codebook_dir',None):
        raise ValueError('LCS-v2 BF16 does not support KV quantization')
    if not cfg.disable_overlap_schedule:
        raise ValueError('LCS-v2 currently requires --disable-overlap-schedule')
    declare_resolution(server_args, 'lcs_v2', lcs_decoupled_layers=decoupled, speculative_num_draft_tokens=policy.block_width,
                       speculative_num_steps=policy.block_width - 1, speculative_eagle_topk=1)


def validate_request(params, obj):
    from sglang.srt.speculative.loopspec.config import validate_request as base_validate
    base_validate(params,obj)
    from sglang.srt.sampling.sampling_params import TOP_K_ALL
    if (params.frequency_penalty or params.presence_penalty or params.repetition_penalty != 1
            or params.min_new_tokens or params.min_p or params.logit_bias
            or params.top_k not in (-1,1,TOP_K_ALL)):
        raise ValueError('LCS-v2 supports temperature/top-p and greedy; penalties/min-p/top-k are unsupported')
    if getattr(obj,'return_logprob',False):
        raise ValueError('LCS-v2 logprob output is not implemented')


class NativePagedTailAttention:
    """Native target arithmetic over private speculative logical slots.

    Reservations and their lifetimes belong to the worker. Preparing this view
    never changes the committed request table. A role's depth map determines
    physical addresses, including compact single-plane prelude/coda storage.
    """

    def __init__(self, batch, rows, heads, kv_heads, dim, max_length, device,
                 splits=8):
        from sglang.kernels.ops.attention.decode_attention import (
            decode_attention_fwd_grouped, decode_attention_fwd_normal,
        )
        if heads % kv_heads or rows not in (1, 4, 5, 8, 9):
            raise ValueError("Invalid native LCS head layout or query width")
        self.validate_indices = os.environ.get("SGLANG_LCS_VALIDATE_PRIVATE_KV") == "1"
        self.batch, self.rows, self.dim = batch, rows, dim
        self.heads, self.kv_heads, self.splits = heads, kv_heads, splits
        count = batch * rows
        self.indptr = torch.zeros(count + 1, device=device, dtype=torch.int32)
        # Native attention multiplies the index by KV row stride. Recurrent
        # pools routinely exceed 2**31 elements even when slot IDs fit int32.
        self.indices = torch.zeros(count * (max_length + 16), device=device, dtype=torch.int64)
        self.partial = torch.empty((count, heads, splits, dim), device=device, dtype=torch.float32)
        self.lse = torch.empty((count, heads, splits), device=device, dtype=torch.float32)
        self.split_counts = torch.full((count,), splits, device=device, dtype=torch.int32)
        self.output = torch.empty((count, heads, dim), device=device, dtype=torch.bfloat16)
        self.locations = torch.zeros(count, device=device, dtype=torch.int64)
        self.operation = decode_attention_fwd_normal if heads == kv_heads else decode_attention_fwd_grouped

    def prepare(self, table, owners, depth_map, depths, lengths, tail_slots,
                tail_mask, write_slots):
        from sglang.kernels.ops.kvcache.recurrent_tail import private_tail_indices

        if depth_map.shape[0] == 1:
            depths = torch.zeros_like(depths)
        active = owners != 0
        sizes = lengths[:, None] + tail_mask.sum(-1)
        sizes = torch.where(active[:, None], sizes, 0).clamp_min(1)
        self.indptr[1:].copy_(sizes.flatten().cumsum(0))
        private_tail_indices(table, owners, depth_map, depths, lengths,
                             tail_slots, tail_mask, self.indptr, self.indices)
        locations = depth_map[depths, write_slots]
        self.locations.copy_(torch.where(active[:, None], locations, 0).flatten())

    def __call__(self, query, key, value, pool, layer):
        if self.validate_indices:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Private KV diagnostics require eager execution")
            indices = self.indices[:int(self.indptr[-1])].tolist()
            locations = self.locations.tolist()
            capacity = len(pool.get_key_buffer(layer.layer_id))
            bad = [(i, value) for i, value in enumerate(indices) if not 0 <= value < capacity]
            bad_writes = [(i, value) for i, value in enumerate(locations) if not 0 <= value < capacity]
            print({"private_kv_layer": layer.layer_id, "capacity": capacity,
                   "indptr": self.indptr.tolist(), "index_range": [min(indices), max(indices)],
                   "write_locations": locations, "bad_reads": bad[:16], "bad_writes": bad_writes[:16]}, flush=True)
            if bad or bad_writes:
                raise ValueError("Private KV physical index outside layer buffer")
        # The ordinary SGLang store dispatch preserves layout/dtype semantics.
        pool.set_kv_buffer(layer, self.locations,
                           key.view(-1, self.kv_heads, self.dim),
                           value.view(-1, self.kv_heads, self.dim))
        self.operation(query.view(-1, self.heads, self.dim),
                       pool.get_key_buffer(layer.layer_id),
                       pool.get_value_buffer(layer.layer_id), self.output,
                       self.indptr, self.indices, self.partial, self.lse,
                       self.split_counts, self.splits, self.dim ** -0.5, 1.0)
        return self.output.flatten(1)


class SharedPagedTailAttention:
    """Tensor Core MQ attention for dec0 current-depth R32 private slots."""

    def __init__(self, batch, rows, heads, kv_heads, dim, max_length, device, splits=8):
        if heads % kv_heads or rows not in (1, 9) or dim not in (64, 96):
            raise ValueError("Unsupported shared-prefix R32 layout")
        self.batch, self.rows, self.heads = batch, rows, heads
        self.kv_heads, self.dim = kv_heads, dim
        self.partial = torch.empty((batch, heads, splits, rows, dim), device=device, dtype=torch.float32)
        self.lse = torch.empty((batch, heads, splits, rows), device=device, dtype=torch.float32)
        self.output = torch.empty((batch, rows, heads, dim), device=device, dtype=torch.bfloat16)
        self.locations = torch.zeros(batch * rows, device=device, dtype=torch.int64)

    def prepare(self, table, owners, depth_map, depths, lengths, tail_slots, tail_mask, write_slots):
        self.inputs = table, owners, depth_map, depths, lengths, tail_slots, tail_mask
        mapped_depths = depths if depth_map.shape[0] > 1 else torch.zeros_like(depths)
        locations = depth_map[mapped_depths, write_slots]
        self.locations.copy_(torch.where(owners[:, None] != 0, locations, 0).flatten())

    def __call__(self, query, key, value, pool, layer):
        from sglang.kernels.ops.attention.lcs_v2 import private_mq_attention
        pool.set_kv_buffer(layer, self.locations, key.view(-1, self.kv_heads, self.dim),
                           value.view(-1, self.kv_heads, self.dim))
        private_mq_attention(query.view(self.batch, self.rows, self.heads, self.dim),
            pool.get_key_buffer(layer.layer_id), pool.get_value_buffer(layer.layer_id),
            *self.inputs, self.partial, self.lse, self.output)
        return self.output.flatten(0, 1).flatten(1)
