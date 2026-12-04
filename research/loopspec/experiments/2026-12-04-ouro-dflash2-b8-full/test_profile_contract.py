"""Exercise the real compatibility hook without loading GPU dependencies."""
import ast
from pathlib import Path
from types import SimpleNamespace as NS

root = Path(__file__).resolve().parents[4]
source = root/'python/sglang/srt/arg_groups/kv_cache_hook.py'
tree = ast.parse(source.read_text())
fn = next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='handle_loopvq_compatibility')
scope = dict(Any=object,resolved_view=lambda x:x,
             model_config_of=lambda x:NS(hf_config=NS(architectures=['OuroForCausalLM'])),
             attention_backends_of=lambda x:(x.backend,))
exec(compile(ast.Module(body=[fn],type_ignores=[]),str(source),'exec'),scope)
hook = scope[fn.name]
base = dict(ouro_decode_profile='optimized',dtype='bfloat16',kv_cache_dtype='bfloat16',
            speculative_algorithm='DFLASH',backend='triton',loopvq_codebook_dir=None,
            triton_attention_num_kv_splits=8,device='cuda',tp_size=1,pp_size=1,dp_size=1,
            attn_dp_size=1,attn_cp_size=1,dcp_size=1)
for method in (None,'LOOPSPEC','LCS','LCS_V2','LCSH','DFLASH'):
    hook(NS(**(base|dict(speculative_algorithm=method))))
for change in (dict(dtype='float16'),dict(backend='flashinfer'),dict(speculative_algorithm='EAGLE'),
               dict(loopvq_codebook_dir='/unused',triton_attention_num_kv_splits=48)):
    try:hook(NS(**(base|change)))
    except ValueError:pass
    else:raise AssertionError(change)
print('Ouro DFLASH allowed; BF16/Triton and LoopVQ restrictions preserved.')
