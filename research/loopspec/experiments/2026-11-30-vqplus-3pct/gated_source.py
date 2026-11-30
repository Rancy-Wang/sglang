# SPDX-License-Identifier: Apache-2.0
"""F17: complementary device-length gates with the caller's single merge.

The two kernels retain independent physical geometries and the same logical
32-slot partition policy. A request belongs to exactly one branch; the other
branch returns before writing scratch or entering any block barrier. Neither
host dispatch nor graph replay reads a device length back to the CPU.
"""

import torch

from sglang.kernels.ops.loopvq.residual_attention_payload_cuda import (
    _SOURCE,
    _replace_once,
)
from sglang.kernels.ops.loopvq.residual_context import context_source, context_suffix

from bfround_source import verify_rounding
from combined_source import source_for as combined_source_for
from consume_source import source_for as consume_source_for


BASELINES = ("consume512", "original512")
_DUMMY = "    if (length && LOC[begin] == 0) length = 0; // graph dummy request\n"


def gate_for(fast):
    return (
        "    const bool use_fast = (gridDim.x == 16 && length >= 2048)\n"
        "                       || (gridDim.x == 8 && length >= 8192);\n"
        f"    if (use_fast != {'true' if fast else 'false'}) return;\n"
    )


def branch_source(baseline="consume512", *, fast=False, max_context_len=32768):
    """Generate one auditable branch before namespace/header composition."""
    if baseline not in BASELINES:
        raise ValueError(f"F17 baseline must be one of {BASELINES}")
    if fast:
        source, old_kernel, threads = combined_source_for("pv"), "combined_stage1", 256
    elif baseline == "consume512":
        source, old_kernel, threads = consume_source_for(512), "consume_stage1", 512
    else:
        source, old_kernel, threads = _SOURCE, "payload_stage1", 512
    # Apply separately: context_source intentionally requires a single CAP anchor.
    source = context_source(source, max_context_len)
    source = _replace_once(source, _DUMMY, _DUMMY + gate_for(fast))
    source = _replace_once(
        source, "THREADS = VQPLUS_THREADS", f"THREADS = {threads}"
    )
    kernel = "gated_fast_stage1" if fast else "gated_base_stage1"
    return source.replace(old_kernel, kernel)


_SIGNATURE = r'''torch::Tensor q, torch::Tensor ki, torch::Tensor vi,
    torch::Tensor kc, torch::Tensor vc, torch::Tensor kr, torch::Tensor vr,
    torch::Tensor ks, torch::Tensor vs, torch::Tensor hk, torch::Tensor hv,
    torch::Tensor ptr, torch::Tensor loc, torch::Tensor rope, torch::Tensor out,
    torch::Tensor lse, int64_t offset, double scale, int64_t target'''
_ARGUMENTS = "q, ki, vi, kc, vc, kr, vr, ks, vs, hk, hv, ptr, loc, rope, out, lse, offset, scale, target"
_WRAPPER = r'''
void residual_init() {
    vq3_f17_base::residual_init();
    vq3_f17_fast::residual_init();
}

// The fast occupancy is reported for fixed_probe tuple compatibility only.
// The baseline is a separate kernel; neither query changes policy capacity324.
int64_t residual_capacity() { return vq3_f17_fast::residual_capacity(); }
int64_t baseline_capacity() { return vq3_f17_base::residual_capacity(); }

std::vector<torch::Tensor> rounding_check(torch::Tensor input) {
    return vq3_f17_fast::rounding_check(input);
}

void residual_cuda(''' + _SIGNATURE + r''') {
    // All tensor handles and scalar arguments are forwarded in original order.
    vq3_f17_base::residual_cuda(''' + _ARGUMENTS + r''');
    if (q.size(0) == 8 || q.size(0) == 16) {
        vq3_f17_fast::residual_cuda(''' + _ARGUMENTS + r''');
    }
    // Existing ResidualAttention.forward performs the sole merge after return.
}
'''


def source_for(baseline="consume512", max_context_len=32768):
    headers, pieces = [], []
    for fast, namespace in ((False, "vq3_f17_base"), (True, "vq3_f17_fast")):
        source = branch_source(baseline, fast=fast, max_context_len=max_context_len)
        body = []
        for line in source.splitlines(keepends=True):
            if line.startswith("#include "):
                if line not in headers:
                    headers.append(line)
            else:
                body.append(line)
        pieces.append(f"namespace {namespace} {{\n" + "".join(body) + "\n}\n")
    # Includes must be outside user namespaces, including F09's appended guard
    # and vector headers. RUN is undefined by each original launch wrapper.
    return "".join(headers) + "\n" + "\n".join(pieces) + _WRAPPER


_EXTENSIONS = {}
_CAPACITIES = {}
_CAPACITY_DETAILS = {}
_ROUNDING_RESULTS = {}


def prepare(device, baseline="consume512", max_context_len=32768):
    """Return (extension, fast resident capacity), with policy324 unchanged."""
    source = source_for(baseline, max_context_len)
    key = (baseline, max_context_len > 32768)
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Prepare F17 device gates before graph capture")
        if torch.cuda.get_device_capability(device) != (8, 0):
            raise ValueError("F17 device gates currently target SM80")
        if key not in _EXTENSIONS:
            from torch.utils.cpp_extension import load_inline

            _EXTENSIONS[key] = load_inline(
                name=f"vq3_f17_gated_{baseline}" + context_suffix(max_context_len),
                cpp_sources="#include <torch/extension.h>\n#include <vector>\n"
                "void residual_init();\nint64_t residual_capacity();\n"
                "int64_t baseline_capacity();\n"
                "std::vector<torch::Tensor> rounding_check(torch::Tensor);\n"
                "void residual_cuda(" + ",".join(["torch::Tensor"] * 16)
                + ",int64_t,double,int64_t);",
                cuda_sources=source,
                functions=["residual_init", "residual_capacity", "baseline_capacity",
                           "residual_cuda", "rounding_check"],
                extra_cuda_cflags=[
                    "-O3", "-lineinfo", "--fmad=false", "-Xptxas=-v",
                    "-DVQPLUS_UNROLL=1", "-DVQPLUS_GLOBAL=1", "-DVQPLUS_ASYNC=0",
                    "-DVQPAGE_LAYOUT=2", "-DVQPAGE_COOP=0", "-DVQPAGE_SCALAR=0",
                    "-gencode=arch=compute_80,code=sm_80",
                ],
            )
        device_key = (key, torch.cuda.current_device())
        extension = _EXTENSIONS[key]
        if device_key not in _CAPACITIES:
            _ROUNDING_RESULTS[device_key] = verify_rounding(
                extension, torch.device("cuda", torch.cuda.current_device())
            )
            extension.residual_init()
            fast_capacity = int(extension.residual_capacity())
            base_capacity = int(extension.baseline_capacity())
            if min(fast_capacity, base_capacity) <= 0:
                raise RuntimeError("F17 returned an invalid resident capacity")
            _CAPACITIES[device_key] = fast_capacity
            _CAPACITY_DETAILS[device_key] = {
                "baseline": baseline, "baseline_capacity": base_capacity,
                "fast_capacity": fast_capacity, "policy_capacity": 324,
            }
        return extension, _CAPACITIES[device_key]
