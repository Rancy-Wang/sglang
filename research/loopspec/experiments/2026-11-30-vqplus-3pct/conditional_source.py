# SPDX-License-Identifier: Apache-2.0
"""C08 task-only reader for C06 BF16 precomposed parent/child tables.

KR/VR carry packed child nibbles; KS/VS are unused ABI placeholders. No
production residual_bits flag is changed. K RoPE and all reductions retain
the selected F02/F05 parent's arithmetic; HP stays unchanged.
"""
import torch

from sglang.kernels.ops.loopvq.residual_attention_payload_cuda import _replace_once
from consume_source import source_for as consume_source_for
from metadata_source import source_for as metadata_source_for


PARENTS = ("consume256", "loc_only")


def edits():
    return (
        ("TABLE = 32 * 256 * 4;", "TABLE = 32 * 4096 * 4;"),
        ("""        const unsigned z0 = __ldg(reinterpret_cast<const uint16_t*>(residual + row * 64 + group * 2));
        const unsigned z1 = __ldg(reinterpret_cast<const uint16_t*>(residual + row * 64 + group * 2 + 32));
        const float scale0 = __half2float(__ldg(scales + row * 4 + group / 8));
        const float scale1 = __half2float(__ldg(scales + row * 4 + group / 8 + 2));
        const uint2 c0 = __ldg(reinterpret_cast<const uint2*>(table + (group * 256 + code0) * 4));
        const uint2 c1 = __ldg(reinterpret_cast<const uint2*>(table + ((group + 16) * 256 + code1) * 4));""",
         """        const unsigned packed0 = __ldg(residual + row * 16 + group / 2);
        const unsigned packed1 = __ldg(residual + row * 16 + group / 2 + 8);
        const unsigned child0 = (packed0 >> ((group & 1) * 4)) & 15;
        const unsigned child1 = (packed1 >> ((group & 1) * 4)) & 15;
        const uint2 c0 = __ldg(reinterpret_cast<const uint2*>(table + (group * 4096 + (code0 << 4) + child0) * 4));
        const uint2 c1 = __ldg(reinterpret_cast<const uint2*>(table + ((group + 16) * 4096 + (code1 << 4) + child1) * 4));"""),
        ("""            const int r0 = (int)(z0 << (28 - j * 4)) >> 28;
            const int r1 = (int)(z1 << (28 - j * 4)) >> 28;
            const float low = fmaf(scale0, (float)r0, __bfloat162float(v0[j]));
            const float high = fmaf(scale1, (float)r1, __bfloat162float(v1[j]));""",
         """            const float low = __bfloat162float(v0[j]);
            const float high = __bfloat162float(v1[j]);"""),
        ("""        const uint2 packed = __ldg(reinterpret_cast<const uint2*>(residual + row * 64 + group16 * 8));
        const float scale = __half2float(__ldg(scales + row * 4 + group16 / 2));""",
         """        const unsigned packed = __ldg(reinterpret_cast<const uint16_t*>(residual + row * 16 + group16 * 2));"""),
        ("            const unsigned z = (group < 2 ? packed.x : packed.y) >> ((group & 1) * 16);",
         "            const unsigned child = (packed >> (group * 4)) & 15;"),
        ("table + ((group16 * 4 + group) * 256 + code) * 4",
         "table + ((group16 * 4 + group) * 4096 + (code << 4) + child) * 4"),
        ("""                const int r = (int)(z << (28 - j * 4)) >> 28;
                const float value = fmaf(scale, (float)r, __bfloat162float(cv[j]));
                acc[group * 4 + j] = fmaf(p, bf(value), acc[group * 4 + j]);""",
         """                const float value = __bfloat162float(cv[j]);
                acc[group * 4 + j] = fmaf(p, value, acc[group * 4 + j]);"""),
    )


HOST_ANCHOR = "torch::Tensor lse, int64_t offset, double scale, int64_t target) {\n"
GUARDS = """    TORCH_CHECK(q.dim() == 3 && q.size(0) == 16 && q.size(1) == 8 && q.size(2) == 128,
                "C08 task reader supports only B16/H8/D128");
    TORCH_CHECK(ptr.numel() == 17 && loc.numel() == 32768,
                "C08 task reader requires the B16/N2048 fixture");
    TORCH_CHECK(kr.dim() == 3 && vr.dim() == 3 && kr.size(1) == 8 && vr.size(1) == 8 &&
                kr.size(2) == 16 && vr.size(2) == 16 && kr.is_contiguous() && vr.is_contiguous(),
                "C08 KR/VR are page2 child-nibble buffers, not INT4 residuals");
    TORCH_CHECK(kc.numel() == 8 * 32 * 4096 * 4 && vc.numel() == 8 * 32 * 4096 * 4 &&
                kc.scalar_type() == at::kBFloat16 && vc.scalar_type() == at::kBFloat16 &&
                kc.is_contiguous() && vc.is_contiguous(),
                "C08 requires BF16 precomposed256-parent/16-child tables");
"""


def source_for(parent="loc_only"):
    if parent not in PARENTS:
        raise ValueError(f"C08 parent must be one of {PARENTS}")
    source = consume_source_for(256) if parent == "consume256" else metadata_source_for("loc_only")
    for old, new in edits():
        source = _replace_once(source, old, new)
    source = _replace_once(source, HOST_ANCHOR, HOST_ANCHOR + GUARDS)
    kernel = "consume_stage1" if parent == "consume256" else "metadata_stage1"
    return source.replace(kernel, "conditional_stage1")


_EXTENSIONS, _CAPACITIES = {}, {}


def prepare(device, parent="loc_only", max_context_len=32768):
    from sglang.kernels.ops.loopvq.residual_context import context_source, context_suffix
    source = context_source(source_for(parent), max_context_len)
    key = (parent, max_context_len > 32768)
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Prepare C08 before graph capture")
        if torch.cuda.get_device_capability(device) != (8, 0):
            raise ValueError("C08 targets SM80")
        if key not in _EXTENSIONS:
            from torch.utils.cpp_extension import load_inline
            _EXTENSIONS[key] = load_inline(
                name=f"vq3_c08_conditional_{parent}" + context_suffix(max_context_len),
                cpp_sources="#include <torch/extension.h>\nvoid residual_init();\nint64_t residual_capacity();\n"
                "void residual_cuda(" + ",".join(["torch::Tensor"] * 16) + ",int64_t,double,int64_t);",
                cuda_sources=source, functions=["residual_init", "residual_capacity", "residual_cuda"],
                extra_cuda_cflags=["-O3", "-lineinfo", "--fmad=false", "-Xptxas=-v",
                    "-DVQPLUS_THREADS=256", "-DVQPLUS_UNROLL=1", "-DVQPLUS_GLOBAL=1", "-DVQPLUS_ASYNC=0",
                    "-DVQPAGE_LAYOUT=2", "-DVQPAGE_COOP=0", "-DVQPAGE_SCALAR=0",
                    "-gencode=arch=compute_80,code=sm_80"],
            )
        device_key = (key, torch.cuda.current_device())
        extension = _EXTENSIONS[key]
        if device_key not in _CAPACITIES:
            extension.residual_init()
            _CAPACITIES[device_key] = extension.residual_capacity()
        return extension, _CAPACITIES[device_key]
