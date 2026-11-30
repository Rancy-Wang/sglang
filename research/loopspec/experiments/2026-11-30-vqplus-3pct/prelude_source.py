# SPDX-License-Identifier: Apache-2.0
"""F22 standalone preparation; no service hook or production mutation."""
from __future__ import annotations

import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
FROZEN = {
    "kernels/jit/csrc/elementwise/rope.cuh": "46780a3c1b3339a5f925f463f9589b39b95cc1f6689c3b7e3384eccc0b35ac73",
    "kernels/ops/attention/rope.py": "079a4d99dadbad673159bdb7ec9231467a4ff6c4aa63a40850022e61995a70f9",
    "kernels/ops/loopvq/encode.py": "fcc33c0f849179b6f9b30c32023847d634ab17248c8942d1e1dfed2fff857df6",
    "kernels/jit/utils/arch.py": "dc9789c480cbbcde565be8d93af765aaf3ae318789964b99e590ddf9409a8dab",
    "kernels/jit/utils/compile/loader.py": "2a48d429aa1068e0b2084e271ee2c08e7dca8388aee73edd3a5e5824cf950b02",
}
_MODULES = {}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_identity():
    actual = {name: digest(ROOT / "python/sglang" / name) for name in FROZEN}
    if actual != FROZEN:
        raise RuntimeError("F22 frozen query/helper/compiler sources changed; re-audit first")
    return {**actual, **{name: digest(HERE / name) for name in ("prelude_source.py", "prelude_f22.cuh")}}


def prepare(device):
    import torch
    from sglang.kernels.jit.utils import load_jit
    from sglang.kernels.jit.utils.arch import get_default_target_flags
    from sglang.kernels.jit.utils.compile.toolchain import cuda_home, device_compiler_path

    hashes = source_identity()
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("F22 must prepare before graph capture")
        if torch.cuda.get_device_capability(device) != (8, 0):
            raise ValueError("F22 standalone currently targets SM80")
        index = torch.cuda.current_device()
        if index not in _MODULES:
            _MODULES[index] = load_jit(
                "vq3_f22_qrope_rawhp", hashes["prelude_f22.cuh"][:16],
                cuda_files=[str(HERE / "prelude_f22.cuh")],
                cuda_wrappers=[("run", "F22Prelude::run")],
                extra_include_paths=[str(ROOT / "python/sglang/kernels/jit/csrc")],
            )
        info = {"source_hashes": hashes, "cuda_flags": get_default_target_flags(),
                "extra_cuda_flags": [], "cuda_home": cuda_home(), "nvcc": device_compiler_path(),
                "query_helper": "production rope_rotate_head<bf16_t,true,128,2>",
                "service_activated": False, "intended_service_batch": 16,
                "module_path": str(getattr(_MODULES[index], "__file__", "not_exposed"))}
        return _MODULES[index], info
