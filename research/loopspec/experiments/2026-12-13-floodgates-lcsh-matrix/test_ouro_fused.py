"""CPU-only Triton interpreter checks or explicit offline sm80 compilation."""

import importlib.util
import os
from pathlib import Path

import torch
import triton

source = (
    Path(__file__).resolve().parents[4] / "python/sglang/kernels/ops/layernorm/ouro.py"
)
spec = importlib.util.spec_from_file_location("ouro_ops", source)
ops = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ops)


def offline():
    from triton.compiler import ASTSource
    from triton.backends.compiler import GPUTarget

    def compile_one(kernel, sig, const, warps=4):
        names = kernel.arg_names
        signature = dict(zip(names, sig + ["constexpr"] * len(const), strict=True))
        values = dict(zip(names[len(sig) :], const, strict=True))
        binary = triton.compile(
            ASTSource(fn=kernel, signature=signature, constexprs=values),
            target=GPUTarget("cuda", 80, 32),
            options={"num_warps": warps},
        )
        assert binary.asm["cubin"]
        print(kernel.__name__, const, len(binary.asm["cubin"]))

    b = "*bf16"
    for add, norm in [(False, True), (True, True), (True, False)]:
        compile_one(ops._sandwich, [b] * 6 + ["fp32"], [2048, add, norm])
    compile_one(ops._ouro_silu_mul, [b, b], [5632, 1024])
    compile_one(ops._ouro_rope, [b, b, "*i64", "*fp32", b, b, "i32"], [16, 128], 1)


def arithmetic():
    # Triton's CPU interpreter may truncate FP32 -> BF16. Detect its casting
    # convention with a known product. CUDA uses regular BF16 nearest-even.
    bf = torch.bfloat16
    unit = torch.ones(1, 2048, dtype=bf)
    _, probe = ops.sandwich(unit, 0.001, pre=unit[0])
    trunc = float(probe[0, 0]) < 1
    print("Interpreter truncates", trunc)

    def narrow(x):
        if trunc:
            x = (x.contiguous().view(torch.int32) & -65536).view(torch.float32)
        return x.to(bf)

    def rms(x, weight):
        x = x.float()
        return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + 1e-6) * weight.float()

    def exact(x, y):
        torch.testing.assert_close(x, y, atol=0, rtol=0)

    x = (torch.arange(6144) % 11 - 5).view(3, 2048).to(bf)
    y = (torch.arange(6144) % 7 - 2).view(3, 2048).to(bf)
    w = (torch.arange(2048) % 13 / 8).to(bf)
    z = (torch.arange(2048) % 9 / 4).to(bf)
    state = narrow(x.float() + rms(y, w))
    for add, norm in [(False, True), (True, True), (True, False)]:
        hidden, out = ops.sandwich(
            x,
            1e-6,
            branch=y if add else None,
            post=w if add else None,
            pre=z if norm else None,
        )
        exact(hidden, state if add else x)
        if norm:
            exact(out, narrow(rms(hidden, z)))
        else:
            assert out is None

    packed = (torch.arange(3 * 11264) % 17 / 4 - 2).view(3, 11264).to(bf)
    gate, up = packed.float().chunk(2, -1)
    act = narrow(gate / (1.0 + torch.exp(-gate)))
    exact(ops.silu_mul(packed), narrow(act.float() * up))
    positions = torch.tensor([7, 0, 3], dtype=torch.long)
    cache = (torch.arange(8 * 128) % 41 / 41).view(8, 128)
    qkv = torch.cat((x, y, x + y), -1)
    q, k, _ = qkv.chunk(3, -1)
    rotated = ops.rope(positions, q, k, cache)
    c, s = narrow(cache[positions]).float().unsqueeze(1).chunk(2, -1)
    for src, result in zip((x, y), rotated, strict=True):
        a, b = src.float().view(3, 16, 128).chunk(2, -1)
        expected = torch.cat((a * c - b * s, b * c + a * s), -1).flatten(1)
        exact(result, narrow(expected))
    exact(q, x)
    exact(k, y)
    print("Ouro projection inputs, residuals, SiLU and strided RoPE checked")


if __name__ == "__main__":
    if os.environ.get("TRITON_INTERPRET") == "1":
        arithmetic()
    else:
        offline()
