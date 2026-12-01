import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from mechanical_refactor_reproduction_utils import Repro
r=Repro(base='bcc99cf4da2613e4d1c09020c8f216b63fe84473~1', target='bcc99cf4da2613e4d1c09020c8f216b63fe84473')
r.extract_symbols_to_new_module("python/sglang/srt/layers/attention/lcs_v2.py", "python/sglang/kernels/ops/kvcache/recurrent_tail.py", symbols=["_commit_verified_tail", "commit_verified_tail"], order=["_commit_verified_tail", "commit_verified_tail"], header='"""Commit accepted BF16 recurrent tails into paged KV storage."""\n\nimport triton\nimport triton.language as tl\n')
r.remove_imported_name("python/sglang/srt/speculative/lcs_v2/runtime.py", module="sglang.srt.layers.attention.lcs_v2", name="commit_verified_tail")
r.add_import("python/sglang/srt/speculative/lcs_v2/runtime.py", "from sglang.kernels.ops.kvcache.recurrent_tail import commit_verified_tail")
sys.exit(1 if r.run() else 0)
