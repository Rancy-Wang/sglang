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
    cfg = resolving_view(server_args)
    hybrid = cfg.speculative_algorithm == "LCSH"
    base_validate(server_args, allowed_models=("OuroForCausalLM", "RavenForCausalLM"), allow_draft=hybrid)
    model = model_config_of(server_args).hf_config
    policy = model_policy(model)
    if hybrid:
        if cfg.lcsh_verify_width is not None and policy.private_kv:
            raise ValueError("LCSH-DFlash2 verification width is specific to Ouro")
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
            *self.inputs, self.partial, self.lse, self.output)
        return self.output.flatten(0, 1).flatten(1)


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
        tail_q = torch.zeros_like(proposals).scatter_(
            -1, ids[:, :verify_edges], q[:, :verify_edges]
        )
        proposals = torch.where(known[:, :verify_edges, None], proposals, tail_q)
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
            or not all(0 <= i < target.num_hidden_layers for i in draft["target_layer_ids"])):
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
        self.r32 = worker.policy.private_kv
        self.target_hidden_size = target.config.hidden_size
        checkpoint = cfg.lcs_draft_checkpoint
        root = Path(cfg.speculative_draft_model_path or ".")
        bundle = torch.load(checkpoint, map_location="cpu", weights_only=True) if checkpoint else None
        markov = None
        extras = {}
        self.use_qk_norm = True
        self.dflash2 = False
        self.sliding_window = 0
        if self.r32:
            if bundle is None or "cfg" not in bundle:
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
            if self.r32:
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
            self.model.lm_head = target.lm_head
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
        self.embedding_scale = float(target.config.init_values["embed_scale"]) if self.r32 else 1.0
        if self.r32:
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
            if self.query_heads != self.heads or self.hidden_size != self.target_hidden_size:
                raise ValueError("Ouro LCSH requires a matching-width MHA draft")
            target.set_dflash_layers_to_capture(self.layer_ids)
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
