"""Fail-closed public contract for the BF16 R4 Ouro implementation."""

def handle_server_args(server_args):
    from sglang.srt.arg_groups.overrides import declare_resolution, model_config_of, resolving_view
    from sglang.srt.speculative.loopspec.config import handle_server_args as base_validate
    # Same native recurrent scheduler, model, backend and ownership constraints.
    base_validate(server_args)
    cfg = resolving_view(server_args)
    model = model_config_of(server_args).hf_config
    if model.total_ut_steps != 4 or model.num_hidden_layers != 48:
        raise ValueError('LCS-v2 currently requires Ouro R4 with 48 core layers')
    if not 0 <= cfg.lcs_decoupled_layers <= 48:
        raise ValueError('lcs_decoupled_layers must be between 0 and 48')
    if cfg.dtype not in ('bfloat16', 'bf16') or cfg.kv_cache_dtype not in ('auto','bf16','bfloat16'):
        raise ValueError('LCS-v2 requires explicit BF16 model dtype and BF16 KV')
    if cfg.loopvq_codebook_dir or getattr(cfg,'specvq_codebook_dir',None):
        raise ValueError('LCS-v2 BF16 does not support KV quantization')
    if not cfg.disable_overlap_schedule:
        raise ValueError('LCS-v2 currently requires --disable-overlap-schedule')
    declare_resolution(server_args, 'lcs_v2', speculative_num_draft_tokens=4,
                       speculative_num_steps=3, speculative_eagle_topk=1)


def validate_request(params, obj):
    from sglang.srt.speculative.loopspec.config import validate_request as base_validate
    base_validate(params,obj)
    if (params.frequency_penalty or params.presence_penalty or params.repetition_penalty != 1
            or params.min_new_tokens or params.min_p or params.top_k not in (-1,1)):
        raise ValueError('LCS-v2 supports temperature/top-p and greedy; penalties/min-p/top-k are unsupported')
    if params.temperature > 0 and params.top_k != -1:
        raise ValueError('LCS-v2 sampling requires unrestricted top-k (-1)')
    if getattr(obj,'return_logprob',False):
        raise ValueError('LCS-v2 logprob output is not implemented')
