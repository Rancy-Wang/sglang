"""Native launch and request validation for LoopCache."""

from .method_config import resolve_config

CYCLIC_WIDTH = 5
MAX_CYCLIC_REQUESTS = 256 // CYCLIC_WIDTH


def thresholds(config):
    return {
        key: getattr(config, "loopcache_cyclic_" + key, None)
        for key in ("min_tokens", "min_batch", "min_kv_tokens")
    }


def checkpoint(model):
    arch = model.architectures
    if (
        arch == ["OuroForCausalLM"]
        and model.total_ut_steps == 4
        and model.num_hidden_layers in (24, 48)
    ):
        return {24: "ouro-1.4b", 48: "ouro-2.6b"}[model.num_hidden_layers]
    if arch == ["DoryForCausalLM"]:
        if (
            model.total_ut_steps,
            model.recurrent_kv_cache_mode,
            model.post_kv_repeats,
        ) == (4, "per_loop", 1):
            return "dory-4b"
        raise ValueError(
            "Dory LoopCache requires four loops, per_loop and compact target coda"
        )
    if arch == ["RavenForCausalLM"]:
        if (
            model.mean_recurrence,
            model.recurrent_init_mode,
            model.post_kv_repeats,
        ) != (32, "position", 1):
            raise ValueError(
                "R32 LoopCache requires 32 loops, position initialization and one post plane"
            )
        layout = (model.n_embd, model.n_layers_in_recurrent_block)
        if layout in ((5280, 4), (2048, 6)):
            return "huginn-3.5b" if layout[0] == 5280 else "raven-llama-3.2"
    raise ValueError("Unsupported LoopCache checkpoint")


def method_config(model, config, method, length=1, *, batch=1, kv_tokens=0):
    # Thinking and base Ouro checkpoints share their upstream tuning.
    name = checkpoint(model)
    shallow = str(method) == "3"
    selected = resolve_config(
        name,
        method,
        length,
        config.loopcache_profile,
        confidence_margin=config.loopcache_confidence_margin,
        shallow_layers=config.loopcache_shallow_layers if shallow else None,
        loop_gap=config.loopcache_loop_gap if shallow else None,
        batch=batch,
        kv_tokens=kv_tokens,
        **thresholds(config),
    )
    if not name.startswith("ouro") and selected["method"] != 1:
        raise ValueError(
            f"{name}: LoopCache cyclic M2/M3 is unsupported (auto requires prompt length <8192)"
        )
    return selected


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
            raise ValueError(
                "LoopCache options require --speculative-algorithm LOOPCACHE"
            )
        return
    declare_resolution(
        server_args,
        "loopcache_recurrent_defaults",
        attention_backend=cfg.attention_backend or "triton",
        page_size=cfg.page_size if cfg.page_size is not None else 1,
        disable_radix_cache=True,
        disable_overlap_schedule=True,
        max_running_requests=8
        if cfg.max_running_requests is None
        else cfg.max_running_requests,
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
    name = checkpoint(model)
    if not name.startswith("ouro") and (
        str(cfg.loopcache_method) not in ("1", "auto")
        or cfg.loopcache_profile != "tuned"
        or cfg.loopcache_confidence_margin is not None
        or any(t is not None for t in thresholds(cfg).values())
    ):
        raise ValueError(
            "R32 and Dory require tuned LoopCache M1 or auto without overrides, cyclic M2/M3 unsupported"
        )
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
        raise ValueError(
            "LoopCache requires native recurrent execution with BF16 weights and KV"
        )
    if cfg.loopcache_method != "3" and (
        cfg.loopcache_shallow_layers is not None or cfg.loopcache_loop_gap is not None
    ):
        raise ValueError(
            "LoopCache shallow layer overrides require --loopcache-method 3"
        )
    if cfg.loopcache_method != "auto" and any(
        t is not None for t in thresholds(cfg).values()
    ):
        raise ValueError("LoopCache cyclic thresholds require --loopcache-method auto")
    method_config(model, cfg, cfg.loopcache_method)
    if (
        name.startswith("ouro")
        and cfg.loopcache_method != "1"
        and cfg.max_running_requests > MAX_CYCLIC_REQUESTS
    ):
        raise ValueError(
            f"LoopCache cyclic methods support at most {MAX_CYCLIC_REQUESTS} running requests"
        )
    declare_resolution(
        server_args,
        "loopcache",
        speculative_num_steps=1,
        speculative_eagle_topk=1,
        speculative_num_draft_tokens={"raven-llama-3.2": 33, "huginn-3.5b": 9}.get(
            name, CYCLIC_WIDTH
        ),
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

    # Reject unsupported auto before the scheduler admits the prefill.
    ids = getattr(obj, "input_ids", None)
    if ids is not None and len(ids) >= 8192:
        from sglang.srt.runtime_context import get_spec, process_model_config

        cfg = get_spec()
        if cfg.loopcache_method == "auto":
            method_config(process_model_config().hf_config, cfg, "auto", len(ids))
