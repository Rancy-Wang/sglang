"""Minimal CUDA API-handle diagnostic; not an attention acceptance test.

No Torch import occurs until execution. --emit-source is CPU-only. Run each
mode in a separate process and preserve Compute Sanitizer's own exit/log;
this script never changes or suppresses sanitizer reporting options.
"""

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess


HERE = Path(__file__).resolve().parent
_HEADERS = r'''
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <vector>
'''
_COPY = r'''
__global__ void isolated_copy_kernel(const float* input, float* output, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) output[i] = input[i];
}
torch::Tensor copy_check(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda() && input.scalar_type() == at::kFloat && input.is_contiguous(),
                "copy_check requires contiguous CUDA FP32 input");
    const c10::cuda::CUDAGuard guard(input.device());
    auto output = torch::empty_like(input);
    if (input.numel()) {
        isolated_copy_kernel<<<(input.numel() + 255) / 256, 256, 0,
                               c10::cuda::getCurrentCUDAStream()>>>(
            input.data_ptr<float>(), output.data_ptr<float>(), input.numel());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return output;
}
'''


def source_for(mode):
    if mode == "torch":
        return ""
    if mode == "copy":
        return _HEADERS + _COPY
    if mode != "pair":
        raise ValueError("mode must be torch, copy or pair")
    tree = ast.parse((HERE / "bfround_source.py").read_text())
    constants = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in ("_PAIR", "_CHECK"):
                    constants[target.id] = ast.literal_eval(node.value)
    if set(constants) != {"_PAIR", "_CHECK"}:
        raise RuntimeError("Re-audit checker source extraction")
    return _HEADERS + constants["_PAIR"] + constants["_CHECK"]


def mapped_cuda_libraries():
    try:
        lines = Path("/proc/self/maps").read_text().splitlines()
    except OSError:
        return []
    return sorted({line.split()[-1] for line in lines
                   if any(token in line for token in ("libcuda", "libnvrtc", "libc10_cuda", "libtorch_cuda"))})


def command_record(command):
    try:
        result = subprocess.run(command, text=True, capture_output=True, timeout=20)
        return {"command": command, "returncode": result.returncode,
                "stdout": result.stdout, "stderr": result.stderr}
    except OSError as error:
        return {"command": command, "error": str(error)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("torch", "copy", "pair"), required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--calls", type=int, default=2)
    parser.add_argument("--module-tag", default="default")
    parser.add_argument("--emit-source", action="store_true")
    args = parser.parse_args()
    if args.calls < 1 or not re.fullmatch(r"[a-z0-9_]+", args.module_tag):
        parser.error("--calls must be positive and --module-tag must use lowercase letters/digits/underscores")
    source = source_for(args.mode)
    if args.emit_source:
        print(source, end="")
        return
    if args.output is None or args.output.exists():
        parser.error("Supply a new --output path")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = {"mode": args.mode, "calls_requested": args.calls, "passed": False,
              "phases": [], "calls": [], "pid": os.getpid(),
              "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
              "checker_file_sha256": hashlib.sha256((HERE / "bfround_source.py").read_bytes()).hexdigest(),
              "environment": {name: os.environ.get(name) for name in (
                  "CUDA_HOME", "CUDA_MODULE_LOADING", "CUDA_VISIBLE_DEVICES",
                  "LD_LIBRARY_PATH", "TORCH_EXTENSIONS_DIR", "CC", "CXX")}}

    def save():
        args.output.write_text(json.dumps(result, indent=2) + "\n")

    def phase(name):
        row = {"phase": name, "time": datetime.now(timezone.utc).isoformat(),
               "cuda_libraries": mapped_cuda_libraries()}
        result["phases"].append(row)
        print("SANITIZER_ISOLATION " + json.dumps(row), flush=True)
        save()

    try:
        phase("before_torch_import")
        import torch
        from torch.utils.cpp_extension import CUDA_HOME, load_inline

        result.update(torch=torch.__version__, torch_cuda=torch.version.cuda,
                      resolved_cuda_home=CUDA_HOME)
        nvcc = str(Path(CUDA_HOME) / "bin/nvcc") if CUDA_HOME else shutil.which("nvcc")
        if nvcc:
            result["nvcc"] = command_record([nvcc, "--version"])
        phase("before_cuda_init")
        torch.cuda.init()
        result["gpu"] = torch.cuda.get_device_name(0)
        result["capability"] = list(torch.cuda.get_device_capability(0))
        if result["capability"] != [8, 0]:
            raise ValueError("This isolation reproducer targets the existing SM80 build")
        phase("before_extension_load")
        extension = None
        if args.mode != "torch":
            declarations = ("torch::Tensor copy_check(torch::Tensor);" if args.mode == "copy" else
                            "std::vector<torch::Tensor> rounding_check(torch::Tensor);")
            extension = load_inline(
                name=f"vq3_sanitizer_{args.mode}_{args.module_tag}",
                cpp_sources="#include <torch/extension.h>\n#include <vector>\n" + declarations,
                cuda_sources=source,
                functions=["copy_check" if args.mode == "copy" else "rounding_check"],
                extra_cuda_cflags=["-O3", "-lineinfo", "--fmad=false",
                                   "-gencode=arch=compute_80,code=sm_80"],
            )
            result["extension_path"] = extension.__file__
            if shutil.which("readelf"):
                result["extension_dynamic"] = command_record(["readelf", "-d", extension.__file__])
        phase("after_extension_load")
        # Small, fixed, odd length: signs, ties, finite edges, subnormal, Inf/NaN.
        words = [0, 0x80000000, 0x3f800000, 0x3f807fff, 0x3f808000,
                 0x3f808001, 0xbf808000, 0x00010000, 0x7f7fffff,
                 0x7f800000, 0xff800000, 0x7fc00000, 0xffc00000]
        cpu = torch.tensor([x if x < 0x80000000 else x - 0x100000000 for x in words],
                           dtype=torch.int32).view(torch.float32)
        values = cpu.cuda()
        for index in range(args.calls):
            phase(f"before_call_{index}")
            if args.mode == "pair":
                scalar, packed = extension.rounding_check(values)
                torch.cuda.synchronize()
                scalar, packed = scalar.cpu(), packed.cpu()
                finite_or_inf = ~torch.isnan(cpu)
                assert torch.equal(scalar[finite_or_inf].view(torch.int32),
                                   packed[finite_or_inf].view(torch.int32))
                assert torch.isnan(scalar[~finite_or_inf]).all()
                assert torch.isnan(packed[~finite_or_inf]).all()
            elif args.mode == "copy":
                output = extension.copy_check(values)
                torch.cuda.synchronize()
                assert torch.equal(output.cpu().view(torch.int32), cpu.view(torch.int32))
            else:
                output = values + 1.0
                torch.cuda.synchronize()
                torch.testing.assert_close(output.cpu(), cpu + 1.0, atol=0, rtol=0, equal_nan=True)
            result["calls"].append({"index": index, "elements": values.numel(), "passed": True})
            phase(f"after_call_{index}")
        result["passed"] = True
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        result["final_cuda_libraries"] = mapped_cuda_libraries()
        save()


if __name__ == "__main__":
    main()
