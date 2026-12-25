"""Native launch and request validation for Ouro LoopCache."""

from .method_config import resolve_config

CYCLIC_WIDTH = 5
MAX_CYCLIC_REQUESTS = 256 // CYCLIC_WIDTH


def thresholds(config):
    return {
        key: getattr(config, "loopcache_cyclic_" + key, None)
        for key in ("min_tokens", "min_batch", "min_kv_tokens")
    }


def method_config(model, config, method, length=1, *, batch=1, kv_tokens=0):
    # Thinking and base Ouro checkpoints share their upstream tuning.
    name = {24: "ouro-1.4b", 48: "ouro-2.6b"}[model.num_hidden_layers]
    shallow = str(method) == "3"
    return resolve_config(
        name, method, length, config.loopcache_profile,
        confidence_margin=config.loopcache_confidence_margin,
        shallow_layers=config.loopcache_shallow_layers if shallow else None,
        loop_gap=config.loopcache_loop_gap if shallow else None,
        batch=batch, kv_tokens=kv_tokens, **thresholds(config),
    )


def configure_recurrent_defaults(server_args):
    from sglang.srt.arg_groups.overrides import declare_resolution, resolving_view

    cfg = resolving_view(server_args)
    if (cfg.speculative_algorithm or "").upper() != "LOOPCACHE":
        if (
            cfg.loopcache_method != "auto"
            or any(t is not None for t in thresholds(cfg).values())
            or cfg.loopcache_profile != "tuned"
            or cfg.loopcache_confidence_margin is not None
            or cfg.loopcache_shallow_layers is not None
            or cfg.loopcache_loop_gap is not None
        ):
            raise ValueError("LoopCache options require --speculative-algorithm LOOPCACHE")
        return
    declare_resolution(
        server_args,
        "loopcache_recurrent_defaults",
        attention_backend=cfg.attention_backend or "triton",
        page_size=cfg.page_size if cfg.page_size is not None else 1,
        disable_radix_cache=True,
        disable_overlap_schedule=True,
        max_running_requests=8 if cfg.max_running_requests is None else cfg.max_running_requests,
    )


def handle_server_args(server_args):
    from sglang.srt.arg_groups.overrides import (
        declare_resolution,
        model_config_of,
        resolving_view,
    )
    from sglang.srt.model_executor.recurrent_runner import (
        recurrent_execution_compatible,
    )

    cfg = resolving_view(server_args)
    model = model_config_of(server_args).hf_config
    if (
        model.architectures != ["OuroForCausalLM"]
        or model.total_ut_steps != 4
        or model.num_hidden_layers not in (24, 48)
    ):
        raise ValueError("LoopCache requires a supported four-loop Ouro checkpoint")
    if cfg.tp_size != 1 or cfg.dcp_size != 1:
        raise ValueError("LoopCache requires TP=1 and DCP=1")
    if not recurrent_execution_compatible(server_args):
        raise ValueError(
            "LoopCache requires native CUDA/Triton recurrent execution with unquantized timeline KV"
        )
    if (
        cfg.loopvq_codebook_dir
        or cfg.speculative_draft_model_path
        or cfg.speculative_adaptive
        or cfg.speculative_use_rejection_sampling
        or cfg.enable_deterministic_inference
        or cfg.ouro_decode_profile not in ("hf_reference", "optimized")
        or cfg.lora_paths
        or cfg.is_embedding
        or cfg.quantization is not None
        or cfg.dtype not in ("auto", "bfloat16")
        or cfg.kv_cache_dtype not in ("auto", "bfloat16", "bf16")
    ):
        raise ValueError("LoopCache requires native Ouro with BF16 weights and KV")
    if cfg.loopcache_method != "3" and (
        cfg.loopcache_shallow_layers is not None or cfg.loopcache_loop_gap is not None
    ):
        raise ValueError("LoopCache shallow layer overrides require --loopcache-method 3")
    if cfg.loopcache_method != "auto" and any(t is not None for t in thresholds(cfg).values()):
        raise ValueError("LoopCache cyclic thresholds require --loopcache-method auto")
    method_config(model, cfg, cfg.loopcache_method)
    if cfg.loopcache_method != "1" and cfg.max_running_requests > MAX_CYCLIC_REQUESTS:
        raise ValueError(
            f"LoopCache cyclic methods support at most {MAX_CYCLIC_REQUESTS} running requests"
        )
    declare_resolution(
        server_args,
        "loopcache",
        speculative_num_steps=1,
        speculative_eagle_topk=1,
        speculative_num_draft_tokens=CYCLIC_WIDTH,
    )


def validate_request(params, obj):
    if params.top_k != 1:
        raise ValueError("LoopCache supports only greedy decoding")
    if (
        params.frequency_penalty
        or params.presence_penalty
        or params.repetition_penalty != 1
        or params.min_new_tokens
        or params.logit_bias
        or params.json_schema
        or params.regex
        or params.ebnf
        or params.structural_tag
        or params.custom_params
        or params.watermark
        or getattr(obj, "custom_logit_processor", None)
        or getattr(obj, "return_logprob", False)
        or getattr(obj, "return_hidden_states", False)
        or getattr(obj, "return_sampling_mask", False)
        or getattr(obj, "return_routed_experts", False)
        or getattr(obj, "return_indexer_topk", False)
        or getattr(obj, "positional_embed_overrides", None) is not None
        or getattr(obj, "session_params", None)
        or getattr(obj, "input_embeds", None) is not None
    ):
        raise ValueError(
            "LoopCache requires greedy requests with unmodified logits and token output"
        )
