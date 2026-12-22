"""Admission limits for the Context consumers implemented by this engine.

Run only for explicit Context requests. Native requests do not pay validation
or acquire restrictions from these staged integration limits.
"""

from __future__ import annotations


CONTEXT_ATTENTION_MODES = (
    "legacy",
    "paged-segment",
    "cascade-segment",
    "packed-mask",
    "cascade-mask",
    "interval",
    "auto",
)


def validate_context_hicache(args):
    """Only resolved layouts implemented by both directions of the MHA host pool."""
    if (
        args.page_size != 1
        or args.disaggregation_mode != "null"
        or getattr(args, "hicache_host_memory_mode", "cache") != "cache"
        or getattr(args, "hicache_storage_backend", None) is not None
        or getattr(args, "enable_storage", False)
        or getattr(args, "disable_radix_cache", False)
    ):
        raise ValueError(
            "Context HiCache requires local DRAM-only FULL cache with page_size=1"
        )
    policy = getattr(args, "hicache_write_policy", "write_through")
    if policy not in ("write_back", "write_through", "write_through_selective"):
        raise ValueError(f"Unsupported Context HiCache write policy: {policy}")
    backend = getattr(args, "hicache_io_backend", "kernel")
    layout = getattr(args, "hicache_mem_layout", "page_first")
    layouts = {
        "kernel": ("page_first", "layer_first"),
        "direct": ("page_first_direct", "layer_first"),
    }
    if layout not in layouts.get(backend, ()):
        raise ValueError(f"Unsupported Context HiCache IO/layout: {backend}/{layout}")


def validate_context_config(args, model_config, *, has_insert=False, cache_policy=None):
    from sglang.srt.environ import envs

    if envs.SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND.get() != "python":
        raise ValueError(
            "Context requires SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python; "
            "the Rust tree core does not support Context operation keys"
        )
    architectures = model_config.hf_config.architectures or ()
    architecture = getattr(model_config, "_resolved_model_arch", None)
    if not isinstance(architecture, str):
        architecture = architectures[0] if architectures else None
    dsv41 = architecture == "DeepseekV4ForCausalLM" and getattr(
        model_config.hf_config, "model_type", None
    ) == "deepseek_v41"
    attention_mode = getattr(args, "context_attention_mode", "legacy")
    if attention_mode not in CONTEXT_ATTENTION_MODES:
        raise ValueError(f"Unknown Context attention mode: {attention_mode!r}")
    if dsv41:
        if attention_mode not in ("legacy", "auto"):
            raise ValueError("V4.1 Context attention requires legacy or auto")
        if args.page_size != 256 or has_insert or cache_policy:
            raise ValueError("V4.1 Context requires page_size=256 and Drop/Reposition only")
        if args.disaggregation_mode != "null" or getattr(args, "enable_encoder_swa_bounded_replay", False):
            raise ValueError("V4.1 Context requires local paged SWA without PD or bounded replay")
        if getattr(args, "enable_decoder_swa_bounded_replay", False):
            raise ValueError("V4.1 Context needs SWA from all layers")
        if getattr(args, "device", "cuda") == "cuda":
            import torch
            if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10:
                raise ValueError("V4.1 Context has no masked SM100 DeepGEMM indexer")
    elif args.page_size != 1:
        raise ValueError("Context Drop/Reposition requires page_size=1")
    elif getattr(model_config, "is_hybrid_swa", False) or (
        architecture == "GptOssForCausalLM"
        and not getattr(args, "disable_hybrid_swa_memory", False)
    ):
        raise ValueError("Context requires --disable-hybrid-swa-memory; independent SWA cache recovery is not supported")
    qwen_hybrid = architecture in {
        "Qwen3_5ForConditionalGeneration", "Qwen3_5MoeForConditionalGeneration",
        "Qwen3_5ForCausalLM", "Qwen3_5MoeForCausalLM",
    }
    if getattr(args, "enable_hierarchical_cache", False):
        text = getattr(model_config.hf_config, "text_config", model_config.hf_config)
        layers = getattr(text, "layers_block_type", None) or getattr(
            text, "layer_types", None
        )
        if (
            dsv41
            or qwen_hybrid
            or any(kind not in {"full_attention", "attention"} for kind in layers or ())
            or any(
                getattr(model_config, flag, False)
                for flag in (
                    "is_mamba",
                    "is_hybrid_ssm",
                    "is_hybrid_mamba",
                    "is_linear_attention",
                )
            )
        ):
            raise ValueError("Context HiCache requires FULL-only attention")
        validate_context_hicache(args)
    if cache_policy and (has_insert or qwen_hybrid):
        raise ValueError("New cache policies do not support Insert or hybrid Linear attention")
    mode = getattr(args, "context_execution_mode", "occurrence")
    if mode not in {"occurrence", "staged"}:
        raise ValueError("Unknown Context execution mode")
    if mode == "staged":
        if has_insert or qwen_hybrid:
            raise ValueError("Context staged execution does not yet support Insert or hybrid Linear attention")
    if architecture not in {
        "QWenLMHeadModel",
        "Qwen2ForCausalLM",
        "Qwen2MoeForCausalLM",
        "Qwen3ForCausalLM",
        "Qwen3MoeForCausalLM",
        "GptOssForCausalLM",
        "MiniMaxM2ForCausalLM",
    } and not qwen_hybrid and not dsv41:
        raise ValueError(f"Context Drop/Reposition is not supported by {architecture}")
    if qwen_hybrid:
        if has_insert:
            raise ValueError("Insert is not supported for Qwen3.8/Qwen3.5 hybrid Linear attention; its state semantics are pending")
        config = getattr(model_config.hf_config, "text_config", model_config.hf_config)
        # SGLang's Qwen config consumes HF layer_types during construction and
        # exposes the execution layout through layers_block_type instead.
        kinds = getattr(config, "layers_block_type", None)
        if kinds is None:
            kinds = getattr(config, "layer_types", None)
        if kinds:
            kinds = ["full_attention" if kind == "attention" else kind for kind in kinds]
        if (
            not kinds or len(kinds) != config.num_hidden_layers
            or "full_attention" not in kinds
            or any(kind not in {"full_attention", "linear_attention"} for kind in kinds)
        ):
            raise ValueError("Context Qwen hybrid requires Full/Linear attention layers")
        if args.disaggregation_mode != "null":
            raise ValueError("Context Qwen hybrid PD is not yet supported")
        for name in ("enable_linear_replayssm", "enable_int8_mamba_checkpoint"):
            if getattr(args, name, False):
                raise ValueError(f"Context Qwen hybrid is not yet supported with {name}")
    if getattr(model_config.hf_config, "dual_chunk_attention_config", None):
        raise ValueError("Context Drop/Reposition does not support DualChunk RoPE")
    if architecture == "MiniMaxM2ForCausalLM":
        config = model_config.hf_config
        head_dim = getattr(config, "head_dim", None)
        rotary_dim = getattr(config, "rotary_dim", None)
        attention_types = getattr(config, "attn_type_list", None)
        if (
            type(head_dim) is not int
            or type(rotary_dim) is not int
            or not 0 < rotary_dim <= head_dim
            or rotary_dim % 2
            or not attention_types
            or len(attention_types) != config.num_hidden_layers
            or any(kind != 1 for kind in attention_types)
        ):
            raise ValueError("Context MiniMax requires full attention and even partial RoPE")
    if (model_config.is_multimodal and not dsv41) or str(model_config.dtype) not in (
        "torch.float16",
        "torch.bfloat16",
    ):
        raise ValueError("Context requires text-only FP16/BF16 model execution")
    prefill = args.prefill_attention_backend or args.attention_backend
    decode = args.decode_attention_backend or args.attention_backend
    # FA4 shares the adapter but needs validation on supported hardware first.
    supported = {"triton", "flashinfer", "fa3"}
    if dsv41:
        supported = {"dsv4", "deepseek_v4"}
        if prefill not in supported or decode not in supported:
            raise ValueError("V4.1 Context requires the deepseek_v4 (dsv4) backend")
    elif prefill not in supported or decode not in supported:
        raise ValueError("Context requires a validated backend: Triton, FlashInfer or FA3")
    if not dsv41 and args.kv_cache_dtype not in ("auto", "float16", "bfloat16"):
        raise ValueError("Context requires unquantized FP16/BF16 KV")
    if args.disaggregation_mode != "null":
        from sglang.srt.environ import envs

        if args.disaggregation_transfer_backend != "mooncake":
            raise ValueError("Context PD currently requires Mooncake transfer")
        for name in (
            "disaggregation_decode_enable_offload_kvcache",
            "disaggregation_enable_kv_checksum",
        ):
            if getattr(args, name, False):
                raise ValueError(f"Context PD is not yet supported with {name}")
        if envs.SGLANG_DISAGG_STAGING_BUFFER.get():
            raise ValueError("Context PD staging transfer is not yet supported")
    if args.pp_size != 1 or args.attn_cp_size != 1 or args.dcp_size != 1:
        raise ValueError("Context currently supports TP without PP/CP/DCP")
    if args.speculative_algorithm or args.dllm_algorithm:
        raise ValueError("Context requires autoregressive non-speculative scheduling")
    if args.enable_deterministic_inference:
        raise ValueError("Context batch-invariant attention is not yet supported")
    for name in (
        "enable_kv_cache_events",
        "kv_events_config",
        "kv_events",
        "enable_external_cache_linker",
        "enable_unified_cache_external_linker",
        "enable_hisparse",
        "enable_lmcache",
        "enable_flexkv",
        "enable_session_radix_cache",
        "enable_beam_search",
    ):
        if getattr(args, name, False):
            raise ValueError(f"Context is not yet supported with {name}")
    if args.radix_cache_backend is not None:
        raise ValueError("Context requires the native unified Radix cache")


def validate_context_request(args, model_config, request):
    validate_context_config(args, model_config)
    if request.input_ids is None or request.input_embeds is not None:
        raise ValueError("A Context program requires its original input_ids")
    if request.contains_mm_input() or request.session_id or request.session_params:
        raise ValueError("Context requires text input without session KV reuse")
    if request.lora_path is not None:
        raise ValueError("Context LoRA cache compatibility is not yet supported")
    if (request.sampling_params or {}).get("beam_width", 1) > 1:
        raise ValueError("Context beam scheduling is not yet supported")
    # Validate tensor IPC or native PD rebootstrap JSON before scheduler IPC.
    from sglang.srt.context_system.planner import ContextProgram

    program = ContextProgram.from_wire(request.context_program, request.input_ids)
    if program.paired_positions != (args.page_size == 256):
        raise ValueError("Context position mode does not match the model")
    if request.context_program.get("version") in (9, 10):
        validate_context_config(args, model_config, cache_policy=program.layout.cache_policy)
    if request.context_program.get("version") in (7, 8):
        validate_context_config(args, model_config, has_insert=True)
    return program
