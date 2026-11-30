# SPDX-License-Identifier: Apache-2.0
"""F27: one aligned residual word and two token-local shuffles in QK only."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import torch

from sglang.kernels.ops.loopvq.residual_attention_payload_cuda import _replace_once

from bfround_source import verify_rounding
from scale_source import source_for as scale_source_for


_GUARD = r'''
#include <cstdint>
#if !VQPLUS_GLOBAL || VQPLUS_ASYNC || VQPLUS_THREADS != 256
#error "F27 requires GLOBAL=1, ASYNC=0 and THREADS=256"
#endif
'''
_PAIR = r'''
__device__ __forceinline__ uint2 residual_word_pair(
    const uint8_t* residual, long row, int group) {
    const unsigned word = __ldg(reinterpret_cast<const unsigned*>(
        residual + row * 64 + group * 4));
    // The other token half may be HP or masked; never name it in this mask.
    const unsigned members = 0xffffu << (threadIdx.x & 16);
    const int source = group >> 1;
    const int shift = (group & 1) * 16;
    const unsigned low = __shfl_sync(members, word, source, 16);
    const unsigned high = __shfl_sync(members, word, source + 8, 16);
    return make_uint2((low >> shift) & 0xffffu, (high >> shift) & 0xffffu);
}
'''
_LOAD_OLD = r'''        const unsigned z0 = __ldg(reinterpret_cast<const uint16_t*>(residual + row * 64 + group * 2));
        const unsigned z1 = __ldg(reinterpret_cast<const uint16_t*>(residual + row * 64 + group * 2 + 32));'''
_LOAD_NEW = r'''        const uint2 residual_pair = residual_word_pair(residual, row, group);
        const unsigned z0 = residual_pair.x;
        const unsigned z1 = residual_pair.y;'''
_ALIGN_GUARD = '''    TORCH_CHECK(reinterpret_cast<uintptr_t>(kr.data_ptr()) % 4 == 0,
        "F27 requires UINT32-aligned K residuals; use the parent for unaligned external buffers");
'''

_CHECK = r'''

__device__ __forceinline__ bool f27_is_compressed(int mode, int n, int count) {
    if (mode == 0) return true;
    if (mode == 1) return (n & 1) == 0;
    if (mode == 2) return (n & 1) != 0;
    if (mode == 3) return n >= 8 && n < count - 64;
    if (mode == 4) return ((n / 2) & 1) == 0;
    return (n * 13 + 17) % 7 < 4;
}

__global__ __launch_bounds__(THREADS, 6) void f27_word_check_kernel(
    const uint8_t* residual, int rows, const int* counts, const int* modes,
    const int* starts, int* output) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int group = lane & 15;
    const int count = counts[blockIdx.x], mode = modes[blockIdx.x];
    const int start = starts[blockIdx.x];
    CUDA_KERNEL_ASSERT(count >= 0 && count <= CAP && mode >= 0 && mode < 6
                       && start >= 0 && start < rows);
    int word_errors = 0, nibble_errors = 0, tested = 0;
    for (int n0 = warp * 2; n0 < count; n0 += PHYSICAL_WARPS * 2) {
        const int n = n0 + lane / 16;
        if (n < count) {
            if (f27_is_compressed(mode, n, count)) {
                const long row = (static_cast<long>(start) + n) % rows;
                const uint2 actual = residual_word_pair(residual, row, group);
                const unsigned old0 = __ldg(reinterpret_cast<const uint16_t*>(
                    residual + row * 64 + group * 2));
                const unsigned old1 = __ldg(reinterpret_cast<const uint16_t*>(
                    residual + row * 64 + group * 2 + 32));
                word_errors += actual.x != old0;
                word_errors += actual.y != old1;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int r0 = (int)(actual.x << (28 - j * 4)) >> 28;
                    const int r1 = (int)(actual.y << (28 - j * 4)) >> 28;
                    const int ref0 = (int)(old0 << (28 - j * 4)) >> 28;
                    const int ref1 = (int)(old1 << (28 - j * 4)) >> 28;
                    nibble_errors += r0 != ref0;
                    nibble_errors += r1 != ref1;
                }
                ++tested;
            }
        }
    }
    // All lanes reconverge here, unlike the token-local recovery helper.
    for (int d = 16; d; d >>= 1) {
        word_errors += __shfl_down_sync(0xffffffff, word_errors, d);
        nibble_errors += __shfl_down_sync(0xffffffff, nibble_errors, d);
        tested += __shfl_down_sync(0xffffffff, tested, d);
    }
    if (!lane) {
        atomicAdd(output + blockIdx.x * 3, word_errors);
        atomicAdd(output + blockIdx.x * 3 + 1, nibble_errors);
        atomicAdd(output + blockIdx.x * 3 + 2, tested);
    }
}

torch::Tensor residual_word_check(torch::Tensor words, torch::Tensor counts,
                                 torch::Tensor modes, torch::Tensor starts) {
    TORCH_CHECK(words.is_cuda() && words.scalar_type() == at::kInt
        && words.is_contiguous() && words.dim() == 2 && words.size(1) == 16
        && words.size(0) > 0 && words.size(0) <= 2147483647,
        "F27 words must be contiguous CUDA INT32 [positive rows,16]");
    for (const auto& input : {counts, modes, starts}) {
        TORCH_CHECK(input.is_cuda() && input.device() == words.device()
            && input.scalar_type() == at::kInt && input.is_contiguous()
            && input.dim() == 1 && input.numel() == counts.numel(),
            "F27 count/mode/start vectors must be matching CUDA INT32");
    }
    TORCH_CHECK(counts.numel() <= 2147483647 / 3, "F27 checker grid is too large");
    const c10::cuda::CUDAGuard guard(words.device());
    auto output = torch::zeros({counts.numel(), 3}, counts.options());
    if (counts.numel()) {
        f27_word_check_kernel<<<counts.numel(), THREADS, 0,
            c10::cuda::getCurrentCUDAStream()>>>(
            reinterpret_cast<const uint8_t*>(words.data_ptr<int>()), words.size(0),
            counts.data_ptr<int>(), modes.data_ptr<int>(), starts.data_ptr<int>(),
            output.data_ptr<int>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return output;
}
'''


def source_for():
    source = scale_source_for("vector")
    start = source.index("__device__ __forceinline__ float pair8_dot(")
    stop = source.index("    } else {", start)
    source = source[:start] + _replace_once(source[start:stop], _LOAD_OLD, _LOAD_NEW) + source[stop:]
    source = _replace_once(source, "__device__ __forceinline__ float pair8_dot(",
                           _PAIR + "\n__device__ __forceinline__ float pair8_dot(")
    source = _replace_once(source, "constexpr int THREADS =", _GUARD + "\nconstexpr int THREADS =")
    source = _replace_once(source, "    dim3 grid(q.size(0), q.size(1), SPLITS);",
                           _ALIGN_GUARD + "    dim3 grid(q.size(0), q.size(1), SPLITS);")
    return source.replace("scale_stage1", "residual_word_stage1") + _CHECK


def _compressed_count(mode, count):
    if mode == 0:
        return count
    if mode == 1:
        return (count + 1) // 2
    if mode == 2:
        return count // 2
    if mode == 3:
        return max(0, count - 72)
    if mode == 4:
        return (count // 4) * 2 + min(count % 4, 2)
    if mode == 5:
        return (count // 7) * 4 + sum((n * 13 + 17) % 7 < 4 for n in range(count % 7))
    raise ValueError("F27 checker mode must be0..5")


class WordMappingError(RuntimeError):
    def __init__(self, report):
        super().__init__("F27 residual word mapping/coverage mismatch; candidate rejected")
        self.report = report


def verify_word_mapping(extension, device, cap):
    started = time.monotonic()
    row = torch.arange(65536, dtype=torch.int64)[:, None]
    group = torch.arange(16, dtype=torch.int64)[None, :]
    low = (row + group * 40503) & 0xffff
    high = (row * 32771 + group * 257 + 0x5A5A) & 0xffff
    patterns = (low | (high << 16)).to(torch.int32)
    seed = 2026113027
    gen = torch.Generator(device="cpu").manual_seed(seed)
    random_words = torch.randint(0, 1 << 32, (4096, 16), dtype=torch.int64, generator=gen).to(torch.int32)
    words = torch.cat((patterns, random_words), dim=0).contiguous()
    counts, modes, starts, expected = [], [], [], []
    for mode in range(6):
        for count in range(cap + 1):
            starts.append((len(counts) * 127) % words.shape[0])
            counts.append(count); modes.append(mode)
            expected.append(_compressed_count(mode, count) * 16)
    # Explicit disjoint coverage of every corpus row, including all halfwords.
    cover_cases = 0
    for start in range(0, words.shape[0], cap):
        count = min(cap, words.shape[0] - start)
        starts.append(start); counts.append(count); modes.append(0)
        expected.append(count * 16); cover_cases += 1
    counts_t = torch.tensor(counts, dtype=torch.int32)
    modes_t = torch.tensor(modes, dtype=torch.int32)
    starts_t = torch.tensor(starts, dtype=torch.int32)
    actual = extension.residual_word_check(words.to(device), counts_t.to(device),
                                           modes_t.to(device), starts_t.to(device)).cpu()
    expected_t = torch.tensor(expected, dtype=torch.int32)
    bad = (actual[:, 0] != 0) | (actual[:, 1] != 0) | (actual[:, 2] != expected_t)
    digest = hashlib.sha256(words.numpy().tobytes() + counts_t.numpy().tobytes()
                            + modes_t.numpy().tobytes() + starts_t.numpy().tobytes()).hexdigest()
    report = {
        "cap": cap, "seed": seed, "input_rows": words.shape[0], "input_dtype": "raw_INT32_words",
        "exhaustive_halfword_patterns_per_placement": 65536, "extra_random_rows": 4096,
        "count_range_inclusive": [0, cap], "count_zero_diagnostic_only": True,
        "mask_modes": ["all", "left_only", "right_only", "HP8_recent64", "alternating_pairs", "mixed_period7"],
        "cases": len(counts), "full_corpus_coverage_cases": cover_cases,
        "word_mismatches": int(actual[:, 0].sum().item()),
        "signed_nibble_mismatches": int(actual[:, 1].sum().item()),
        "coverage_mismatch_cases": int((actual[:, 2] != expected_t).count_nonzero().item()),
        "expected_group_pairs": sum(expected), "observed_group_pairs": int(actual[:, 2].sum().item()),
        "corpus_sha256": digest, "elapsed_seconds": time.monotonic() - started,
        "status": "failed" if bool(bad.any().item()) else "passed",
        "first_failures": [{"case": i, "count": counts[i], "mode": modes[i], "start": starts[i],
                            "actual": actual[i].tolist(), "expected_groups": expected[i]}
                           for i in bad.nonzero().flatten().tolist()[:16]],
    }
    print(f"F27 word check CAP{cap}: {report['status']}, {len(counts)} cases, "
          f"word={report['word_mismatches']}, nibble={report['signed_nibble_mismatches']}, "
          f"coverage={report['coverage_mismatch_cases']}", flush=True)
    if report["status"] != "passed":
        raise WordMappingError(report)
    return report


_EXTENSIONS = {}
_CAPACITIES = {}
_ROUNDING_RESULTS = {}
_WORD_RESULTS = {}


def prepare(device, max_context_len=32768):
    """Return verified extension/actual capacity, retaining policy324."""
    from sglang.kernels.ops.loopvq.residual_context import context_source, context_suffix

    source = context_source(source_for(), max_context_len)
    key = max_context_len > 32768
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Prepare F27 cooperative residual before graph capture")
        if torch.cuda.get_device_capability(device) != (8, 0):
            raise ValueError("F27 cooperative residual currently targets SM80")
        if key not in _EXTENSIONS:
            from torch.utils.cpp_extension import load_inline

            _EXTENSIONS[key] = load_inline(
                name="vq3_f27_residual_word_t256" + context_suffix(max_context_len),
                cpp_sources="#include <torch/extension.h>\n#include <vector>\n"
                "void residual_init();\nint64_t residual_capacity();\n"
                "std::vector<torch::Tensor> rounding_check(torch::Tensor);\n"
                "torch::Tensor residual_word_check(torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor);\n"
                "void residual_cuda(" + ",".join(["torch::Tensor"] * 16)
                + ",int64_t,double,int64_t);",
                cuda_sources=source,
                functions=["residual_init", "residual_capacity", "residual_cuda", "rounding_check", "residual_word_check"],
                extra_cuda_cflags=[
                    "-O3", "-lineinfo", "--fmad=false", "-Xptxas=-v",
                    "-DVQPLUS_THREADS=256", "-DVQPLUS_UNROLL=1",
                    "-DVQPLUS_GLOBAL=1", "-DVQPLUS_ASYNC=0", "-DVQPAGE_LAYOUT=2",
                    "-DVQPAGE_COOP=0", "-DVQPAGE_SCALAR=0",
                    "-gencode=arch=compute_80,code=sm_80",
                ],
            )
        device_key = (key, torch.cuda.current_device())
        extension = _EXTENSIONS[key]
        if device_key not in _CAPACITIES:
            check_device = torch.device("cuda", torch.cuda.current_device())
            _ROUNDING_RESULTS[device_key] = verify_rounding(extension, check_device)
            _WORD_RESULTS[device_key] = verify_word_mapping(extension, check_device, 1280 if key else 1024)
            extension.residual_init()
            _CAPACITIES[device_key] = extension.residual_capacity()
        return extension, _CAPACITIES[device_key]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    from sglang.kernels.ops.loopvq.residual_context import context_source

    result = {"candidate": "F27", "status": "running", "contexts": [],
              "scope": "isolated_word_and_BF16_checks_not_attention_performance",
              "torch": torch.__version__, "cuda": torch.version.cuda,
              "source_file_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    def save():
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    save()
    try:
        device = torch.device(args.device)
        with torch.cuda.device(device):
            result["gpu"] = torch.cuda.get_device_name(device)
            for context in (32768, 40960):
                entry = {"max_context_len": context,
                         "source_sha256": hashlib.sha256(context_source(source_for(), context).encode()).hexdigest()}
                result["contexts"].append(entry); save()
                extension, capacity = prepare(device, context)
                key = (context > 32768, torch.cuda.current_device())
                entry.update(extension=extension.__file__, actual_capacity=capacity, policy_capacity=324,
                             word_check=_WORD_RESULTS[key], rounding_check=_ROUNDING_RESULTS[key])
                save()
        result["status"] = "passed"
    except Exception as exc:
        result["status"] = "failed"; result["error"] = repr(exc)
        if getattr(exc, "report", None) is not None:
            result["contexts"][-1]["word_check"] = exc.report
        save()
        raise
    save()


if __name__ == "__main__":
    main()
