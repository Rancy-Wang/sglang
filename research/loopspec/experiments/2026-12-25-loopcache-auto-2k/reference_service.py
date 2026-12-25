"""Isolate BF16 reduction order in the strict AR/LoopCache correctness audit.

Run the ordinary SGLang HTTP server. The launcher and its spawned scheduler
both set PyTorch matmul flags. This is *never* used for speed or formal runs.
"""

import os
import sys

import torch


def reference_matmuls():
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (False, False)
    torch.backends.cuda.preferred_blas_library("cublaslt")
    assert not torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    assert not torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction_split_k
    print("reference-only full BF16 reduction", os.getpid(), flush=True)


if __name__ in ("__main__", "__mp_main__"):
    reference_matmuls()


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
