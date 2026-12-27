"""LCS argument validation, proposal sampling and captured linear dispatch."""

import torch
import os
from dataclasses import dataclass
from contextlib import contextmanager


class GraphTiming:
    """Opt-in event nodes; read only after the worker's existing synchronization."""

    def __init__(self):
        self.events = {}

    @contextmanager
    def scope(self, name):
        if name not in self.events:
            self.events[name] = tuple(torch.cuda.Event(enable_timing=True, external=True) for _ in range(2))
        start, end = self.events[name]
        start.record()
        yield
        end.record()

    def results(self):
        return {name: start.elapsed_time(end) for name, (start, end) in self.events.items()}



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
        "dory": ModelPolicy(4, 4, 1, True, 0),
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

    # Dory's native LM head applies an independent per-token FP32 gain.
    if getattr(getattr(model, "config", None), "model_type", None) == "dory":
        raise ValueError("Dory requires the native scaled LM head")

    for module in model.modules():
        method = getattr(module, "quant_method", None)
        if type(method) is UnquantizedLinearMethod:
            module.quant_method = LinearMethod(method)
    processor = model.logits_processor
    processor._compute_lm_head = LMHeadMethod(
        processor._compute_lm_head, processor.use_fp32_lm_head
    )


def probabilities(logits, temperature, top_p, *, draft=False, restore_append=False):
    """FP32 PyTorch AR target. A cheaper draft filter is never used for p."""
    p = torch.softmax(logits.float() / temperature.clamp_min(1e-20), -1)
    if draft and p.is_cuda:
        from sgl_kernel import top_p_renorm_prob

        thresholds = top_p.expand(*p.shape[:-1], 1).reshape(-1).contiguous()
        return top_p_renorm_prob(p.view(-1, p.shape[-1]), thresholds).view_as(p)

    # Scatter back into the now dead unsorted values. As in the AR sampler,
    # keep the cutoff token, including exact equality of the preceding sum.
    ordered, indices = torch.sort(p, descending=True, dim=-1)
    if restore_append:
        # The CUDA scan/reduction grid can depend on the number of rows.
        # Preserve the original grid without sorting the draft-only row.
        ordered = torch.nn.functional.pad(ordered, (0, 0, 0, 1))
    ordered.masked_fill_(ordered.cumsum(-1).sub_(ordered) > top_p, 0)
    ordered.div_(ordered.sum(-1, keepdim=True))
    if restore_append:
        ordered = ordered[:, :-1]
    return p.scatter_(-1, indices, ordered)


def draw(p, uniform=None):
    """One FP32 race. CUDA graph replay advances the Philox offsets."""
    if uniform is not None and not p.is_cuda:
        # The CPU oracle supplies a quantile, including boundary test cases.
        # Descend a reduction tree without constructing a vocabulary CDF.
        size = p.shape[-1]
        padded = 1 << (size - 1).bit_length()
        values = torch.nn.functional.pad(p.float(), (0, padded - size))
        total = values.sum(-1)
        left = torch.minimum(uniform.float() * total, torch.nextafter(total, torch.zeros_like(total)))
        index = torch.zeros_like(left, dtype=torch.long)
        while padded > 1:
            lo, hi = values.chunk(2, -1)
            mass = lo.sum(-1)
            right = (left >= mass) & (hi.sum(-1) > 0)
            index = index * 2 + right
            values = torch.where(right[..., None], hi, lo)
            left = torch.where(right, left - mass, left)
            padded //= 2
        return index

    noise = torch.empty_like(p, dtype=torch.float32).exponential_().clamp_min_(1e-30)
    result = torch.div(p, noise, out=noise).argmax(-1)
    # Acceptance uniforms are already shared. The independently generated
    # noise need not agree across ranks, only the selected token must agree.
    if p.is_cuda and torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
        from sglang.srt.runtime_context import get_parallel

        if get_parallel().tp_size > 1:
            get_parallel().tp_group.broadcast(result, src=0)
    return result


def reject_sample(p, q, token, acceptance_uniform, residual_uniform):
    pt = p.gather(-1, token.unsqueeze(-1)).squeeze(-1)
    qt = q.gather(-1, token.unsqueeze(-1)).squeeze(-1)
    accepted = (qt > 0) & (acceptance_uniform * qt < pt)
    residual = (p - q).clamp_min_(0)
    law = torch.where(residual.sum(-1, keepdim=True) > 0, residual, p)
    replacement = draw(law, residual_uniform)
    return accepted, torch.where(accepted, token, replacement)


def verify_block(target, proposals, tokens, width, uniforms, owners=None):
    """Verify the contiguous prefix. Only one [B,V] correction is drawn.

    With owners, q stays in the request bank. Padding after the first
    rejection never contributes to the residual or the accepted length.
    """
    drafts = tokens[:, 1:]
    k = drafts.shape[1]
    rows = torch.arange(len(tokens), device=tokens.device)
    owners = rows if owners is None else owners
    cols = torch.arange(k, device=tokens.device)
    valid = cols + 1 < width[:, None]
    pt = target[:, :k].gather(-1, drafts[..., None]).squeeze(-1)
    qt = proposals[owners[:, None], cols, drafts]
    ok = valid & (qt > 0) & (uniforms[:, :k, 0] * qt < pt)
    n = ok.long().cumprod(1).sum(1)
    rejected = n + 1 < width
    bonus = target[rows, n]
    q = proposals[owners, n.clamp_max(k - 1)]
    residual = (bonus - q).clamp_min_(0)
    use_residual = rejected & (residual.sum(-1) > 0)
    law = torch.where(use_residual[:, None], residual, bonus)
    correction = draw(law, uniforms[rows, n, 1])
    output = torch.cat((drafts, correction[:, None]), 1)
    output.scatter_(1, n[:, None], correction[:, None])
    return output, n + 1, torch.where(rejected, n, -1)


def handle_server_args(server_args):
    from sglang.srt.arg_groups.overrides import declare_resolution, model_config_of, resolving_view
    from sglang.srt.speculative.loopspec.config import handle_server_args as base_validate
    # Same native recurrent scheduler, model, backend and ownership constraints.
    cfg = resolving_view(server_args)
    hybrid = cfg.speculative_algorithm == "LCSH"
    allowed = ("OuroForCausalLM", "RavenForCausalLM", "DoryForCausalLM")
    base_validate(server_args, allowed_models=allowed, allow_draft=hybrid)
    model = model_config_of(server_args).hf_config
    policy = model_policy(model)
    if hybrid:
        if cfg.lcsh_verify_width is not None and cfg.lcsh_verify_width < policy.stages:
            raise ValueError("LCSH verification width must cover all stages")
        if cfg.tp_size != 1:
            raise ValueError("LCSH requires TP1")
        if not cfg.speculative_draft_model_path and not cfg.lcs_draft_checkpoint:
            raise ValueError("LCSH requires draft model weights or --lcs-draft-checkpoint")
    elif cfg.lcs_draft_checkpoint:
        raise ValueError("LCS target-only mode does not load draft checkpoints")
    layers = model.n_layers_in_recurrent_block if policy.private_kv else model.num_hidden_layers
    if policy.private_kv and (cfg.tp_size != 1 or model.post_kv_repeats != 1):
        raise ValueError('R32 LCS requires TP1 and compact target coda KV')
    decoupled = policy.decoupled_layers if cfg.lcs_decoupled_layers is None else cfg.lcs_decoupled_layers
    if model.model_type == "dory" and decoupled:
        raise ValueError("Dory LCS requires current-depth KV")
    if not 0 <= decoupled <= layers:
        raise ValueError('lcs_decoupled_layers exceeds physical core layers')
    if cfg.dtype not in ('bfloat16', 'bf16') or cfg.kv_cache_dtype not in ('auto','bf16','bfloat16'):
        raise ValueError('LCS-v2 requires explicit BF16 model dtype and BF16 KV')
    if cfg.loopvq_codebook_dir or getattr(cfg,'specvq_codebook_dir',None):
        raise ValueError('LCS-v2 BF16 does not support KV quantization')
    if not cfg.disable_overlap_schedule:
        raise ValueError('LCS-v2 currently requires --disable-overlap-schedule')
    width = (cfg.lcsh_verify_width or 8) if hybrid else policy.block_width
    declare_resolution(server_args, 'lcs_v2', lcs_decoupled_layers=decoupled, speculative_num_draft_tokens=width,
                       speculative_num_steps=width - 1, speculative_eagle_topk=1)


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
                tail_mask, write_slots, write_depths=None):
        from sglang.kernels.ops.kvcache.recurrent_tail import private_tail_indices

        if depth_map.shape[0] == 1:
            depths = torch.zeros_like(depths)
        active = owners != 0
        sizes = lengths[:, None] + tail_mask.sum(-1)
        sizes = torch.where(active[:, None], sizes, 0).clamp_min(1)
        self.indptr[1:].copy_(sizes.flatten().cumsum(0))
        private_tail_indices(table, owners, depth_map, depths, lengths,
                             tail_slots, tail_mask, self.indptr, self.indices)
        wd = depths if write_depths is None else (
            torch.zeros_like(write_depths) if depth_map.shape[0] == 1 else write_depths
        )
        locations = depth_map[wd, write_slots]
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


class DoryPagedTailAttention(NativePagedTailAttention):
    """Full and per-query local views of the same private Timeline slots."""

    def __init__(self, *args, positions, window, **kwargs):
        super().__init__(*args, **kwargs)
        if self.dim != 256 or (self.heads, self.kv_heads) != (16, 4):
            raise ValueError("Expected Dory 16:4 GQA with 256-dimensional heads")
        self.positions, self.window = positions, window
        self.local_ptr = torch.zeros_like(self.indptr)
        self.local_indices = self.indices.new_empty(self.batch * self.rows * window)

    def prepare(self, table, owners, depth_map, depths, lengths, tail_slots,
                tail_mask, write_slots, write_depths=None):
        from sglang.kernels.ops.attention.lcs_v2 import crop_causal_indices
        from sglang.kernels.ops.kvcache.recurrent_tail import private_tail_indices

        active = (owners != 0)[:, None]
        sizes = torch.where(active, lengths[:, None] + tail_mask.sum(-1), 0).clamp_min(1)
        self.indptr[1:].copy_(sizes.flatten().cumsum(0))
        if depth_map.shape[0] == 1:
            depths = torch.zeros_like(depths)
        # Dory advances one loop per stage. Draft slots are always written on
        # plane zero, even while a target row is reading a deeper plane.
        private_tail_indices(table, owners, depth_map, depths.contiguous(), lengths,
                             tail_slots, tail_mask.contiguous(), self.indptr, self.indices,
                             spec_loops=1)
        write = depths if write_depths is None or depth_map.shape[0] == 1 else write_depths
        self.locations.copy_(torch.where(active, depth_map[write, write_slots], 0).flatten())
        # Phase-zero draft readout may skip intervening post slots. Use the
        # actual query position for the left edge, not the compacted row size.
        left = (self.positions.flatten() + 1 - self.window).clamp_min(0)
        local = (sizes.flatten() - left).clamp(min=1, max=self.window)
        self.local_ptr[1:].copy_(local.cumsum(0))
        crop_causal_indices(self.indptr, self.indices, self.local_ptr, self.local_indices, self.window)

    def __call__(self, query, key, value, pool, layer):
        if not layer.dory_window:
            return super().__call__(query, key, value, pool, layer)
        if layer.dory_window != self.window:
            raise ValueError("Inconsistent Dory window")
        pool.set_kv_buffer(layer, self.locations,
                           key.view(-1, self.kv_heads, self.dim),
                           value.view(-1, self.kv_heads, self.dim))
        self.operation(query.view(-1, self.heads, self.dim),
                       pool.get_key_buffer(layer.layer_id),
                       pool.get_value_buffer(layer.layer_id), self.output,
                       self.local_ptr, self.local_indices, self.partial, self.lse,
                       self.split_counts, self.splits, self.dim ** -0.5, 1.0)
        return self.output.flatten(1)


class SharedPagedTailAttention:
    """Tensor Core MQ attention for dec0 current-depth R32 private slots."""

    def __init__(self, batch, rows, heads, kv_heads, dim, max_length, device, splits=8,
                 *, positions=None, spec_loops=4):
        if kv_heads <= 0 or heads % kv_heads or rows not in (1, 5, 8, 9) or dim not in (64, 96, 256):
            raise ValueError("Unsupported shared-prefix R32 layout")
        self.positions = positions
        self.spec_loops = spec_loops
        self.tile = {}
        if dim == 256:
            # Eight rows still fit BR=32 with all four Q heads. For nine
            # rows the wider tile trades register pressure for one KV scan.
            if heads // kv_heads == 4:
                wide = batch >= 8 and os.environ.get("SGLANG_LCSH_R9_G4") == "1"
                group = 2 if rows == 9 and not wide else 4
            else:
                group = 1
            splits = 16 if batch <= 2 else 8 if batch <= 8 else 4
            self.tile = dict(group=group, bn=32 if batch <= 2 else 64, warps=8, stages=2)
        self.batch, self.rows, self.heads = batch, rows, heads
        self.kv_heads, self.dim = kv_heads, dim
        self.partial = torch.empty((batch, heads, splits, rows, dim), device=device, dtype=torch.float32)
        self.lse = torch.empty((batch, heads, splits, rows), device=device, dtype=torch.float32)
        self.output = torch.empty((batch, rows, heads, dim), device=device, dtype=torch.bfloat16)
        self.locations = torch.zeros(batch * rows, device=device, dtype=torch.int64)

    def prepare(self, table, owners, depth_map, depths, lengths, tail_slots, tail_mask, write_slots, write_depths=None):
        self.inputs = table, owners, depth_map, depths, lengths, tail_slots, tail_mask
        wd = depths if write_depths is None else write_depths
        mapped_depths = wd if depth_map.shape[0] > 1 else torch.zeros_like(wd)
        locations = depth_map[mapped_depths, write_slots]
        self.locations.copy_(torch.where(owners[:, None] != 0, locations, 0).flatten())

    def __call__(self, query, key, value, pool, layer):
        from sglang.kernels.ops.attention.lcs_v2 import private_mq_attention
        pool.set_kv_buffer(layer, self.locations, key.view(-1, self.kv_heads, self.dim),
                           value.view(-1, self.kv_heads, self.dim))
        private_mq_attention(query.view(self.batch, self.rows, self.heads, self.dim),
            pool.get_key_buffer(layer.layer_id), pool.get_value_buffer(layer.layer_id),
            *self.inputs, self.partial, self.lse, self.output, self.spec_loops,
            positions=self.positions, window=getattr(layer, "dory_window", 0), **self.tile)
        return self.output.flatten(0, 1).flatten(1)


def strict_hybrid_head(count, correction, columns, branches, inject_context):
    """Choose one rooted branch per row, in order of increasing priority.

    A shorter matching branch replaces the *whole* older branch. Its last
    token has not been processed yet, so it cannot supply a context feature.
    No verifier suffix or previously published head is a candidate.
    """
    width = torch.ones_like(count)
    tokens = torch.zeros_like(branches[-1][2])
    # An ablated Ouro head still owns feature buffers. Dory has no such buffers.
    features, mask = branches[-1][3:]
    context = torch.zeros_like(features) if features is not None else None
    valid = torch.zeros_like(mask) if mask is not None else None
    for base, length, source, features, feature_valid in branches:
        match = (length > 0) & (base == count) & (source[:, 0] == correction)
        width = torch.where(match, length, width)
        tokens = torch.where(match[:, None], source, tokens)
        if inject_context:
            context = torch.where(match[:, None, None], features, context)
            valid = torch.where(match[:, None], feature_valid, valid)
    tokens = torch.where(columns[None] < width[:, None], tokens, 0)
    tokens[:, 0] = correction
    if inject_context:
        valid &= columns[None] < width[:, None] - 1
        context = torch.where(valid[:, :, None], context, 0)
    return tokens, width, context, valid


def selector_tail(model, readout, tokens, head_width, uniforms, temperature, proposals):
    """Walk a DFlash2 lattice conditioned on the realized LCS head.

    A known token need not be in the top K. Replicating it across all K
    predecessor states forces the next edge to use that token regardless of
    the selector's path through known slots. Their original q stays intact.
    """
    batch, slots, hidden = readout.shape
    verify_edges = tokens.shape[1] - 1
    if verify_edges > slots or (proposals is not None and proposals.shape[1] != verify_edges):
        raise ValueError("LCSH target width and proposal storage disagree")
    # The final noise slot participates in bidirectional attention and the
    # selector even if the verifier is reserved for a shorter prefix.
    if verify_edges < slots:
        tokens = torch.nn.functional.pad(tokens, (0, slots - verify_edges))
    ids, unary = model.compute_candidates(readout.reshape(-1, hidden))
    ids = ids.view(batch, slots, -1)
    known = torch.arange(1, slots + 1, device=tokens.device)[None] < head_width[:, None]
    lattice_ids = torch.where(known[..., None], tokens[:, 1:, None], ids)
    selector = model.candidate_selector
    scores = selector.build_lattice(
        candidate_ids=lattice_ids, unary_logits=unary.view_as(ids),
        hidden_states=readout, anchor_token_ids=tokens[:, 0],
    )
    predicted, q = selector.sample_path(
        candidate_ids=lattice_ids, scores=scores, uniforms=uniforms,
        temperatures=temperature.clamp_min(1e-5), greedy_mask=temperature == 0,
    )
    if proposals is not None:
        # DFlash2 samples from its K-way conditional. Top-p is applied to
        # target p by the verifier, never a second time to the residual.
        selected = ids[:, :verify_edges]
        keep = known[:, :verify_edges, None]
        # Only K entries per row are needed to protect the known head.
        values = torch.where(keep, proposals.gather(-1, selected), q[:, :verify_edges])
        proposals.masked_fill_(~keep, 0)
        proposals.scatter_(-1, selected, values)
    return torch.cat((tokens[:, :1], predicted[:, :verify_edges]), dim=1), proposals


def validate_dflash2_config(config, target):
    draft = config.dflash_config
    if (config.hidden_size != target.hidden_size or config.vocab_size != target.vocab_size
            or draft.get("block_size") != 8 or config.is_causal
            or not draft.get("selector_rank") or not draft.get("selector_top_k")
            or not draft.get("conv_kernel_size") or not draft.get("conv_group_size")
            or config.sliding_window != 2048
            or list(config.layer_types) != ["sliding_attention"] * config.num_hidden_layers
            or not draft["target_layer_ids"]
            or not all(
                0 <= i < getattr(target, "logical_attention_layers", target.num_hidden_layers)
                for i in draft["target_layer_ids"]
            )):
        raise ValueError("Incompatible LCSH DFlash2 target, block, selector, convolution or attention")


class HybridDraft:
    """One draft checkpoint, shared native DFlash layers and optional DSpark head.

    Construct before target KV sizing so resident draft weights are accounted
    for. Context KV uses target logical slots; no second request allocator.
    """

    def __init__(self, worker):
        import json
        import time
        from pathlib import Path
        from safetensors.torch import load_file
        from transformers import Qwen3Config
        from sglang.srt.models.dflash import DFlash2DraftModel, DFlashDraftModel
        from sglang.srt.models.dspark import GatedMarkovHead
        from sglang.srt.runtime_context import get_spec

        started = time.perf_counter()
        cfg = get_spec()
        device = worker.model_runner.device
        target = worker.model_runner.model
        self.private_kv = worker.policy.private_kv
        self.r32 = target.config.model_type == "huginn_raven"
        self.use_shallow_head_context = not self.private_kv
        self.target_hidden_size = target.config.hidden_size
        checkpoint = cfg.lcs_draft_checkpoint
        root = Path(cfg.speculative_draft_model_path or ".")
        bundle = torch.load(checkpoint, map_location="cpu", weights_only=True) if checkpoint else None
        self.legacy_r32 = self.r32 and bundle is not None
        markov = None
        extras = {}
        self.use_qk_norm = True
        self.dflash2 = False
        self.sliding_window = 0
        if self.legacy_r32:
            if "cfg" not in bundle:
                raise ValueError("R32 LCSH requires its trained R32 checkpoint")
            architecture = bundle["cfg"]
            if architecture["d_model"] != self.target_hidden_size or architecture["vocab_size"] != target.config.vocab_size:
                raise ValueError("R32 draft and target dimensions differ")
            self.use_qk_norm = architecture["use_qk_norm"]
            config = Qwen3Config(hidden_size=architecture["d_draft"],
                intermediate_size=architecture["interm"], num_hidden_layers=architecture["n_layers"],
                num_attention_heads=architecture["n_heads"], num_key_value_heads=architecture["n_kv_heads"],
                head_dim=architecture["head_dim"], vocab_size=architecture["vocab_size"],
                rms_norm_eps=1.e-5, max_position_embeddings=65536,
                rope_parameters={"rope_type": "default", "rope_theta": architecture["rope_theta"]},
                dflash_config={"target_layer_ids": [0, 7, 15, 23, 31], "mask_token_id": 0})
            state, markov = {}, {}
            for key, value in bundle["state_dict"].items():
                if key.startswith("markov."):
                    markov[key.removeprefix("markov.")] = value
                elif key in ("mask_emb", "slot_pos_emb", "emb_in.weight", "head_out.weight"):
                    extras[key] = value
                else:
                    pieces = key.split(".")
                    if pieces[0] == "layers" and pieces[2] in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm"):
                        pieces.insert(2, "self_attn")
                    elif pieces[0] == "layers" and pieces[2] in ("gate_proj", "up_proj", "down_proj"):
                        pieces.insert(2, "mlp")
                    state[".".join(pieces)] = value
        else:
            raw_config = json.loads((root / "config.json").read_text())
            config = Qwen3Config(**raw_config)
            self.dflash2 = raw_config.get("architectures") == ["DFlash2DraftModel"]
            if self.r32 and not self.dflash2:
                raise ValueError("R32 LCSH requires DFlash2DraftModel or a legacy R32 checkpoint")
            if self.dflash2:
                if bundle is not None or cfg.lcs_draft_variant == "dspark":
                    raise ValueError("DFlash2 requires its own complete export without legacy adapters")
                validate_dflash2_config(config, target.config)
                self.sliding_window = int(config.sliding_window)
            if bundle is not None:
                if bundle.get("fusion") is not None or bundle.get("tied_markov") is not None:
                    raise ValueError("LCSH requires ordinary DFlash or GatedMarkov checkpoint, not MultiUT/tied adapters")
                state, markov = bundle["draft_model"], bundle.get("dspark_markov")
            else:
                state = load_file(str(root / "model.safetensors"), device="cpu")
        if cfg.lcs_draft_variant == "dflash2" and not self.dflash2:
            raise ValueError("LCSH dflash2 requires a DFlash2DraftModel checkpoint")
        with torch.device(device):
            self.model = DFlash2DraftModel(config) if self.dflash2 else DFlashDraftModel(config)
            if self.legacy_r32:
                self.model.fc = torch.nn.Linear(5 * self.target_hidden_size, config.hidden_size, bias=False)
                if not self.use_qk_norm:
                    for layer in self.model.layers:
                        layer.self_attn.q_norm = torch.nn.Identity()
                        layer.self_attn.k_norm = torch.nn.Identity()
            # Module.to also casts buffers, but native fused CUDA RoPE requires
            # its original FP32 table. Preserve it rather than upcasting a
            # rounded BF16 table after the weight conversion.
            rope_tables = [(layer.self_attn.rotary_emb,
                            layer.self_attn.rotary_emb.cos_sin_cache)
                           for layer in self.model.layers]
            self.model.to(dtype=torch.bfloat16).eval()
            for rope, table in rope_tables:
                rope.cos_sin_cache = table
        expected = set(dict(self.model.named_parameters()))
        if self.dflash2:
            # A set of fused names alone cannot detect an absent K or V shard.
            required = set()
            for name in expected:
                if ".qkv_proj." in name:
                    required.update(name.replace(".qkv_proj.", f".{part}_proj.") for part in "qkv")
                elif ".gate_up_proj." in name:
                    required.update(name.replace(".gate_up_proj.", f".{part}_proj.") for part in ("gate", "up"))
                else:
                    required.add(name)
            actual = {name.removeprefix("model.") for name in state}
            if actual != required or len(actual) != len(state):
                raise ValueError(f"Invalid DFlash2 shards: missing={required-actual}, unexpected={actual-required}")
        mapped = set()
        for key in state:
            key = key.removeprefix("model.")
            for old, new in (("q_proj", "qkv_proj"), ("k_proj", "qkv_proj"), ("v_proj", "qkv_proj"),
                             ("gate_proj", "gate_up_proj"), ("up_proj", "gate_up_proj")):
                key = key.replace("." + old + ".", "." + new + ".")
            mapped.add(key)
        if expected != mapped:
            raise ValueError(f"Incomplete LCSH draft weights: missing={expected-mapped}, unexpected={mapped-expected}")
        self.model.load_weights(state.items())
        self.model.requires_grad_(False)
        if self.dflash2:
            self.model.set_block_size(8)
            # Only bind the target head after checking and loading draft weights.
            resolve_head = getattr(target, "get_dflash_lm_head", None)
            self.model.lm_head = resolve_head() if resolve_head is not None else target.lm_head
        self.markov = None
        if cfg.lcs_draft_variant == "dspark":
            if markov is None:
                raise ValueError("LCSH dspark requires a checkpoint with dspark_markov weights")
            self.markov = GatedMarkovHead(vocab_size=config.vocab_size,
                markov_rank=markov["markov_w1.weight"].shape[1], hidden_size=config.hidden_size)
            self.markov.load_state_dict(markov, strict=True)
            self.markov.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
        self.layer_ids = tuple(config.dflash_config["target_layer_ids"])
        self.mask_token = int(config.dflash_config["mask_token_id"])
        self.hidden_size = config.hidden_size
        self.heads, self.dim = config.num_key_value_heads, config.head_dim
        self.query_heads = config.num_attention_heads
        self.mask_embedding = self.slot_embedding = self.emb_in = self.head_out = None
        if self.legacy_r32:
            self.embedding_scale = float(target.config.init_values["embed_scale"])
        elif hasattr(target, "get_dflash_noise_embedding_scale"):
            self.embedding_scale = float(target.get_dflash_noise_embedding_scale())
        else:
            self.embedding_scale = 1.0
        if self.legacy_r32:
            expected_extras = {"mask_emb", "slot_pos_emb"}
            if self.target_hidden_size != self.hidden_size:
                expected_extras |= {"emb_in.weight", "head_out.weight"}
            if set(extras) != expected_extras:
                raise ValueError(f"Unexpected R32 draft adapters: {set(extras) ^ expected_extras}")
            extras = {k: v.to(device=device, dtype=torch.bfloat16) for k, v in extras.items()}
            self.mask_embedding, self.slot_embedding = extras["mask_emb"], extras["slot_pos_emb"]
            self.slot_embedding[0].zero_()
            self.emb_in, self.head_out = extras.get("emb_in.weight"), extras.get("head_out.weight")
        else:
            if self.query_heads % self.heads or self.hidden_size != self.target_hidden_size:
                raise ValueError("LCSH draft requires matching hidden size and divisible GQA heads")
            if not self.private_kv and self.query_heads != self.heads:
                raise ValueError("Ouro LCSH requires a matching-width MHA draft")
            target.set_dflash_layers_to_capture(self.layer_ids)
            if self.private_kv:
                target.model.capture_recurrent_taps = True
            else:
                target.model.capture_current_loop = True
        aux = worker.model_runner.spec_aux_config
        aux.dflash_draft_num_layers = len(self.model.layers)
        aux.dflash_draft_cell_size_per_token = len(self.model.layers) * self.heads * self.dim * 4
        self.weight_load_seconds = time.perf_counter() - started
        self.source = str(checkpoint or root)
        self.variant = "dflash2" if self.dflash2 else cfg.lcs_draft_variant

    def allocate_context(self, worker):
        capacity = worker.model_runner.token_to_kv_pool.logical_size
        device = worker.model_runner.device
        self.context_k = [torch.zeros((capacity + 1, self.heads, self.dim), device=device,
                                     dtype=torch.bfloat16) for _ in self.model.layers]
        self.context_v = [torch.zeros_like(k) for k in self.context_k]
        self.identity_map = torch.arange(capacity + 1, device=device, dtype=torch.int64)[None]

    def project(self, features):
        return self.model.project_target_hidden(torch.cat(features, -1))

    def context_kv(self, hidden, positions, layer):
        attn = layer.self_attn
        key, value = attn.kv_proj_only(self.model.prepare_context_hidden_for_kv(layer, hidden))
        key = attn.apply_k_rope(positions, attn.apply_k_norm(key) if self.use_qk_norm else key)
        return key.view(-1, self.heads, self.dim), value.view(-1, self.heads, self.dim)

    def append_context(self, hidden, positions, locations, valid=None):
        from sglang.kernels.ops.kvcache.recurrent_tail import store_hybrid_context
        if valid is None:
            valid = torch.ones_like(locations, dtype=torch.bool)
        for index, layer in enumerate(self.model.layers):
            key, value = self.context_kv(hidden, positions, layer)
            store_hybrid_context(key, value, self.context_k[index], self.context_v[index], locations, valid)
