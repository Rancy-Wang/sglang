"""Isolate BF16 reduction order in the strict AR/LoopCache correctness audit.

Run the ordinary SGLang HTTP server. The launcher and its spawned scheduler
both set PyTorch matmul flags. This is *never* used for speed or formal runs.
"""

import os
import sys

import torch
from torch.utils._python_dispatch import TorchDispatchMode


class ReferenceRows(TorchDispatchMode):
    """Only for strict comparisons. Keep the same GEMM row count as AR.

    SGLang may dispatch the BF16 kernel as a custom op or directly via
    aten. Keep the real backend in both cases, including its return dtype.
    """

    def __init__(self, batch):
        super().__init__()
        self.batch = batch

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.ops.aten.mm.default or func._schema.name.endswith(
            "::bf16_gemm_dispatch"
        ):
            x = args[0]
            if x.ndim == 2 and len(x) > self.batch and len(x) % self.batch == 0:
                return torch.cat(
                    [func(part, *args[1:], **kwargs) for part in x.split(self.batch)]
                )
        return func(*args, **kwargs)


def reference_matmuls():
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (False, False)
    torch.backends.cuda.preferred_blas_library("cublaslt")
    assert not torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    assert not torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction_split_k
    print("reference-only full BF16 reduction", os.getpid(), flush=True)


if __name__ in ("__main__", "__mp_main__"):
    reference_matmuls()
    # Audit-only projection shapes. No changes to normal serving.
    from sglang.srt.speculative.loopcache.worker import LoopCacheWorker

    LoopCacheWorker._projections = lambda self, batch: ReferenceRows(batch)


if __name__ == "__main__":
    from sglang.launch_server import (
        kill_process_tree,
        load_plugins,
        prepare_server_args,
        run_server,
    )

    load_plugins()
    args = prepare_server_args(sys.argv[1:])
    if args.ouro_decode_profile != "hf_reference":
        raise ValueError("Strict audit requires hf_reference")
    try:
        run_server(args)
    finally:
        kill_process_tree(os.getpid(), include_parent=False)
