import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from mechanical_refactor_reproduction_utils import Repro
r=Repro(base='f668f4acedb49895f2a1ae1273808a37b3878dfa~1',target='f668f4acedb49895f2a1ae1273808a37b3878dfa')
src='python/sglang/srt/layers/attention/lcs_v2.py'
dst='python/sglang/kernels/ops/attention/lcs_v2.py'
r.requalify_call_sites('paged_mq_bf16','PagedMQAttention',paths=[src])
r.extract_symbols_to_new_module(src,dst,symbols=['_bf16_paged_mq_stage1','_merge_splits_and_tail_kernel'],order=['_bf16_paged_mq_stage1','_merge_splits_and_tail_kernel'],header='"""BF16 paged multi-query attention with fused split and causal-tail merge."""\nimport torch\nimport triton\nimport triton.language as tl\n')
r.move_symbol('paged_mq_bf16',src=src,dst=dst,into_class=None,from_class='PagedMQAttention',dedent=4)
r.add_import(src,'from sglang.kernels.ops.attention.lcs_v2 import paged_mq_bf16')
sys.exit(1 if r.run() else 0)
