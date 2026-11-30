# SPDX-License-Identifier: Apache-2.0
"""C09 exact compact-table reader; direct uint16 IDs with a dedicated ABI.

Only the measured layer23 K544/V512 pitches and C08 consume256 parent are
integrated. No production format, encoder, dispatch or memory planner changes.
"""
import torch

from sglang.kernels.ops.loopvq.residual_attention_payload_cuda import _replace_once
from conditional_source import source_for as conditional_source_for


K_PITCH, V_PITCH = 544, 512


def edits():
    return (
        ("TABLE = 32 * 4096 * 4;", "TABLE = 32 * 4096 * 4;\n"
         "constexpr int K_PITCH = 544, V_PITCH = 512;\n"
         "static_assert(VQPLUS_GLOBAL == 1, \"C09 requires global compact tables\");"),
        ("""        const int code0 = __ldg(idx + row * 32 + group);
        const int code1 = __ldg(idx + row * 32 + group + 16);
        const unsigned packed0 = __ldg(residual + row * 16 + group / 2);
        const unsigned packed1 = __ldg(residual + row * 16 + group / 2 + 8);
        const unsigned child0 = (packed0 >> ((group & 1) * 4)) & 15;
        const unsigned child1 = (packed1 >> ((group & 1) * 4)) & 15;
        const uint2 c0 = __ldg(reinterpret_cast<const uint2*>(table + (group * 4096 + (code0 << 4) + child0) * 4));
        const uint2 c1 = __ldg(reinterpret_cast<const uint2*>(table + ((group + 16) * 4096 + (code1 << 4) + child1) * 4));""",
         """        const unsigned id0 = __ldg(reinterpret_cast<const uint16_t*>(residual + row * 64 + group * 2));
        const unsigned id1 = __ldg(reinterpret_cast<const uint16_t*>(residual + row * 64 + group * 2 + 32));
        const uint2 c0 = __ldg(reinterpret_cast<const uint2*>(table + (group * K_PITCH + id0) * 4));
        const uint2 c1 = __ldg(reinterpret_cast<const uint2*>(table + ((group + 16) * K_PITCH + id1) * 4));"""),
        ("""        const unsigned codes = __ldg(reinterpret_cast<const unsigned*>(idx + row * 32 + group16 * 4));
        const unsigned packed = __ldg(reinterpret_cast<const uint16_t*>(residual + row * 16 + group16 * 2));""",
         """        const uint2 packed = __ldg(reinterpret_cast<const uint2*>(residual + row * 64 + group16 * 8));"""),
        ("""            const unsigned child = (packed >> (group * 4)) & 15;
            const int code = (codes >> (group * 8)) & 255;
            const uint2 center = __ldg(reinterpret_cast<const uint2*>(table + ((group16 * 4 + group) * 4096 + (code << 4) + child) * 4));""",
         """            const unsigned id = ((group < 2 ? packed.x : packed.y) >> ((group & 1) * 16)) & 65535;
            const uint2 center = __ldg(reinterpret_cast<const uint2*>(table + ((group16 * 4 + group) * V_PITCH + id) * 4));"""),
    )


HOST = r'''
void residual_cuda(torch::Tensor q, torch::Tensor kd, torch::Tensor vd,
    torch::Tensor kc, torch::Tensor vc, torch::Tensor hk, torch::Tensor hv,
    torch::Tensor ptr, torch::Tensor loc, torch::Tensor rope, torch::Tensor out,
    torch::Tensor lse, int64_t offset, double scale, int64_t target) {
    TORCH_CHECK(q.is_cuda() && q.dim() == 3 && q.size(0) == 16 && q.size(1) == 8 &&
        q.size(2) == 128 && q.scalar_type() == at::kBFloat16 && q.stride(2) == 1,
        "C09 supports CUDA BF16 B16/H8/D128 queries");
    for (const auto& tensor : {kd, vd, kc, vc, hk, hv, ptr, loc, rope, out, lse}) {
        TORCH_CHECK(tensor.device() == q.device() && tensor.is_contiguous(),
            "C09 all operands must be contiguous and share the Q device");
    }
    TORCH_CHECK(kd.dim() == 3 && vd.sizes() == kd.sizes() && kd.size(0) == offset &&
        offset >= 32776 && offset % 8 == 0 && kd.size(1) == 8 && kd.size(2) == 32 &&
        kd.scalar_type() == at::kShort && vd.scalar_type() == at::kShort,
        "C09 page2 direct-ID buffers require int16[capacity,8,32] backing");
    TORCH_CHECK(kc.numel() == 8 * 32 * K_PITCH * 4 && vc.numel() == 8 * 32 * V_PITCH * 4 &&
        kc.scalar_type() == at::kBFloat16 && vc.scalar_type() == at::kBFloat16,
        "C09 requires BF16 K544/V512 compact tables");
    TORCH_CHECK(hk.scalar_type() == at::kBFloat16 && hv.scalar_type() == at::kBFloat16 &&
        hk.dim() == 3 && hk.size(1) == 8 && hk.size(2) == 128 && hv.sizes() == hk.sizes(),
        "C09 HP buffers must retain the BF16 D128 geometry");
    TORCH_CHECK(ptr.numel() == 17 && ptr.scalar_type() == at::kInt && loc.numel() == 32768 &&
        (loc.scalar_type() == at::kLong || loc.scalar_type() == at::kInt) && target == -324,
        "C09 requires the B16/N2048 fixture and frozen logical policy324");
    TORCH_CHECK(rope.scalar_type() == at::kFloat && rope.numel() >= 2048 * 128 &&
        out.scalar_type() == at::kFloat && out.dim() == 4 && out.size(0) == 16 &&
        out.size(1) == 8 && out.size(2) == SPLITS && out.size(3) == 128 &&
        lse.scalar_type() == at::kFloat && lse.dim() == 3 && lse.size(0) == 16 &&
        lse.size(1) == 8 && lse.size(2) == SPLITS,
        "C09 FP32 RoPE or32-slot scratch geometry mismatch");
    const c10::cuda::CUDAGuard guard(q.device());
    dim3 grid(q.size(0), q.size(1), SPLITS);
#define RUN(IT) compact_conditional_stage1<IT><<<grid, THREADS, SMEM, c10::cuda::getCurrentCUDAStream()>>>( \
    reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()), nullptr, nullptr, \
    reinterpret_cast<const __nv_bfloat16*>(kc.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(vc.data_ptr()), \
    reinterpret_cast<const uint8_t*>(kd.data_ptr<int16_t>()), reinterpret_cast<const uint8_t*>(vd.data_ptr<int16_t>()), \
    nullptr, nullptr, reinterpret_cast<const __nv_bfloat16*>(hk.data_ptr()), \
    reinterpret_cast<const __nv_bfloat16*>(hv.data_ptr()), ptr.data_ptr<int>(), loc.data_ptr<IT>(), \
    rope.data_ptr<float>(), out.data_ptr<float>(), lse.data_ptr<float>(), q.size(1), offset, q.stride(0), q.stride(1), scale, target)
    if (loc.scalar_type() == at::kLong) { RUN(int64_t); } else { RUN(int); }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
#undef RUN
}
'''


def source_for():
    source = conditional_source_for("consume256")
    for old, new in edits():
        source = _replace_once(source, old, new)
    # Includes disabled shared-table branches so no old head stride survives.
    for kind in ("K", "V"):
        old = f"{kind}C + h * TABLE"
        if source.count(old) != (2 if kind == "K" else 3):
            raise AssertionError(f"Unexpected C08 {kind} head-stride sites")
        source = source.replace(old, f"{kind}C + h * (32 * {kind}_PITCH * 4)")
    begin = source.index("void residual_cuda(")
    end = source.index("\nint64_t residual_capacity()", begin)
    source = source[:begin] + HOST.lstrip("\n") + source[end:]
    source = _replace_once(source, "#include <torch/extension.h>",
        "#include <torch/extension.h>\n#include <c10/cuda/CUDAGuard.h>")
    return source.replace("conditional_stage1", "compact_conditional_stage1").replace(
        "compact_compact_conditional_stage1", "compact_conditional_stage1")


_EXTENSIONS, _CAPACITIES = {}, {}


def prepare(device, max_context_len=32768):
    from sglang.kernels.ops.loopvq.residual_context import context_source, context_suffix
    source = context_source(source_for(), max_context_len)
    key = max_context_len > 32768
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Prepare C09 before graph capture")
        if torch.cuda.get_device_capability(device) != (8, 0):
            raise ValueError("C09 targets SM80")
        if key not in _EXTENSIONS:
            from torch.utils.cpp_extension import load_inline
            _EXTENSIONS[key] = load_inline(
                name="vq3_c09_compact_k544_v512" + context_suffix(max_context_len),
                cpp_sources="#include <torch/extension.h>\nvoid residual_init();\nint64_t residual_capacity();\n"
                    "void residual_cuda(" + ",".join(["torch::Tensor"] * 12) + ",int64_t,double,int64_t);",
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
