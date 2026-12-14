"""FLOODGATES is a native recurrent policy with a local, adapter-only checkpoint."""

from pathlib import Path


def handle_server_args(server_args):
    from sglang.srt.arg_groups.overrides import (
        declare_resolution,
        model_config_of,
        resolving_view,
    )
    from sglang.srt.speculative.loopspec.config import handle_server_args as recurrent
    from .checkpoint import validate

    cfg = resolving_view(server_args)
    path = cfg.speculative_draft_model_path
    if not path or not all(
        (Path(path) / f).is_file() for f in ("args.json", "drafter.pt")
    ):
        raise ValueError(
            "FLOODGATES needs --speculative-draft-model-path with args.json and drafter.pt"
        )
    if cfg.floodgates_schedule not in (None, "fixed", "cost"):
        raise ValueError("Expected --floodgates-schedule fixed or cost")
    if cfg.tp_size != 1 or not cfg.disable_overlap_schedule:
        raise ValueError("FLOODGATES requires TP1 and --disable-overlap-schedule")
    if (
        cfg.dtype not in ("bfloat16", "bf16")
        or cfg.kv_cache_dtype not in ("auto", "bf16", "bfloat16")
        or cfg.loopvq_codebook_dir
        or cfg.quantization is not None
    ):
        raise ValueError("FLOODGATES requires BF16 model and unquantized BF16 KV")
    if cfg.sampling_backend != "pytorch":
        raise ValueError(
            "FLOODGATES top-p semantics require --sampling-backend pytorch"
        )
    if cfg.lcs_draft_checkpoint:
        raise ValueError("FLOODGATES cannot load an LCS checkpoint")
    ouro, args = validate(cfg.model_path, path)
    model = model_config_of(server_args).hf_config
    if model.total_ut_steps != (4 if ouro else 32) or (
        not ouro
        and (model.post_kv_repeats != 1 or model.recurrent_init_mode != "position")
    ):
        raise ValueError(
            "Expected full recurrence and position-initialized compact R32 KV"
        )
    recurrent(server_args, allow_draft=True)
    declare_resolution(
        server_args,
        "floodgates",
        speculative_num_steps=args["k"],
        speculative_num_draft_tokens=args["k"] + 1,
        speculative_eagle_topk=1,
        floodgates_schedule=cfg.floodgates_schedule or "fixed",
    )


def validate_request(params, obj):
    from sglang.srt.speculative.lcs_utils import validate_request as validate_recurrent

    validate_recurrent(params, obj)
    if params.top_k != 1 and (params.temperature != 1.0 or params.top_p != 0.7):
        raise ValueError("FLOODGATES supports greedy or temperature=1 and top_p=0.7")
    if params.stop_strs or params.stop_regex_strs:
        raise ValueError("FLOODGATES supports token stops only")
