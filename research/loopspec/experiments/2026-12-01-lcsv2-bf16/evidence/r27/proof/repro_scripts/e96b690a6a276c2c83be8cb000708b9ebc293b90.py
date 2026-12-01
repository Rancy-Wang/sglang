"""Auto-generated reproduce script. Audit each call, then run.

commit:  HEAD
subject: lcs-kernels(gemm-move,mechanical_provable): relocate small-row GEMM


Each call is a faithful relocation primitive. Running this reproduces the commit
in a throwaway worktree and diffs it byte-for-byte; PASS means the commit is
exactly these relocations.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mechanical_refactor_reproduction_utils import Repro

r = Repro(base='e96b690a6a276c2c83be8cb000708b9ebc293b90~1', target='e96b690a6a276c2c83be8cb000708b9ebc293b90')
r.extract_symbols_to_new_module('python/sglang/srt/speculative/lcs_v2/linear.py', 'python/sglang/kernels/ops/gemm/lcs_v2.py', symbols=['_tiles', 'matmul'], header='"""Small-row BF16 GEMM with invariant K reduction and A100 tuning."""\n\nimport torch\nimport triton\n\nfrom sglang.srt.batch_invariant_ops.batch_invariant_ops import matmul_kernel_persistent\nfrom sglang.srt.utils import get_device_core_count\n\n\n', order=['_tiles', 'matmul'], drop_assigns=[])
r.remove_imported_name('python/sglang/srt/speculative/lcs_v2/linear.py', module=None, name='triton', asname=None)
r.remove_imported_name('python/sglang/srt/speculative/lcs_v2/linear.py', module='sglang.srt.batch_invariant_ops.batch_invariant_ops', name='matmul_kernel_persistent', asname=None)
r.remove_imported_name('python/sglang/srt/speculative/lcs_v2/linear.py', module='sglang.srt.utils', name='get_device_core_count', asname=None)
r.remove_imported_name('research/loopspec/experiments/2026-12-01-lcsv2-bf16/linear_oracle.py', module='sglang.srt.speculative.lcs_v2.linear', name='matmul', asname=None)
r.add_import('python/sglang/srt/speculative/lcs_v2/linear.py', 'from sglang.kernels.ops.gemm.lcs_v2 import matmul')
r.add_import('research/loopspec/experiments/2026-12-01-lcsv2-bf16/linear_oracle.py', 'from sglang.kernels.ops.gemm.lcs_v2 import matmul')
residual = r.run()
sys.exit(1 if residual else 0)
