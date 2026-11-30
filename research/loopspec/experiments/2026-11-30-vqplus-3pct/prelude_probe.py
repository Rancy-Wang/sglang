# SPDX-License-Identifier: Apache-2.0
"""F22 standalone exact-prelude checks and paired prelude-only graph timing.

The control includes the real query+scratch-key RoPE AND production write_hp.
No production dispatch or service hook is changed by this probe.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "python"))


def bits_equal(a, b, name):
    import torch
    dtype = torch.int16 if a.dtype == torch.bfloat16 else torch.int32
    if a.shape != b.shape or not torch.equal(a.contiguous().view(dtype), b.contiguous().view(dtype)):
        raise AssertionError(f"F22 bit mismatch: {name}")


class Fixture:
    def __init__(self, batch, layout, pos_dtype, loc_dtype, mode, rope, seed=41,
                 hp_size=256, hp_offset=4096, edges=True):
        import torch
        self.batch, self.layout = batch, layout
        self.rope, self.hp_size, self.hp_offset = rope, hp_size, hp_offset
        gen = torch.Generator(device="cuda").manual_seed(seed)
        width = 4096 if layout == "packed_padded" else 3072
        if layout == "separate":
            self.storage = [torch.randn((batch, 8, 128), generator=gen, device="cuda").bfloat16() for _ in range(3)]
            self.q, self.k, self.v = self.storage
        else:
            self.storage = [torch.randn((batch, width), generator=gen, device="cuda").bfloat16()]
            self.q, self.k, self.v = [self.storage[0][:, j * 1024:(j + 1) * 1024].view(batch, 8, 128) for j in range(3)]
        if batch and edges:
            raw = [0x0000, 0x8000, 0x0001, 0x8001, 0x0080, 0x3f80, 0xbf80, 0x3f81, 0x7f7f, 0xff7f]
            special = torch.tensor([x if x < 32768 else x - 65536 for x in raw], dtype=torch.int16, device="cuda").view(torch.bfloat16)
            for x in (self.q, self.k, self.v):
                x[0, 0, :len(raw)] = special
        self.initial = [x.clone() for x in self.storage]
        self.raw_k, self.raw_v = self.k.clone(), self.v.clone()
        # Include canary rows outside the HP views passed to both implementations.
        self.hk_back = torch.full((hp_size + 2, 8, 128), .625, dtype=torch.bfloat16, device="cuda")
        self.hv_back = torch.full_like(self.hk_back, -1.125)
        self.hk, self.hv = self.hk_back[1:-1], self.hv_back[1:-1]
        self.scratch = torch.full((batch, 8, 128), .25, dtype=torch.bfloat16, device="cuda")
        positions = [0, 1, 7, 8, 63, 64, 1023, 2047, 4095, 8191, 32767, 40959]
        self.positions = torch.tensor([positions[i % len(positions)] % len(rope) for i in range(batch)], device="cuda", dtype=pos_dtype)
        locations = [hp_offset + 8 + i for i in range(batch)]
        if mode == "mixed":
            invalid = [0, hp_offset - 1, hp_offset + hp_size, hp_offset + hp_size + 7]
            locations = [invalid[i % 4] if i % 5 != 4 else loc for i, loc in enumerate(locations)]
        elif mode == "padding":
            locations = [loc if i < batch // 2 else 0 for i, loc in enumerate(locations)]
        elif mode == "boundary" and batch:
            locations[0] = hp_offset
            if batch > 1:
                locations[1] = hp_offset + hp_size - 1
            self.positions.fill_(min(7, len(rope) - 1))
        self.locations = torch.tensor(locations, device="cuda", dtype=loc_dtype)

    def reset(self):
        for x, initial in zip(self.storage, self.initial):
            x.copy_(initial)
        self.hk_back.fill_(.625)
        self.hv_back.fill_(-1.125)
        self.scratch.fill_(.25)

    def args(self):
        return (self.q, self.k, self.v, self.hk, self.hv, self.rope,
                self.positions, self.locations, self.hp_offset)

    def baseline(self):
        from sglang.kernels.ops.attention.rope import apply_rope_inplace
        from sglang.kernels.ops.loopvq.encode import write_hp
        if self.batch:  # Production zero-token attention does not launch RoPE.
            apply_rope_inplace(self.q, self.scratch, self.rope, self.positions, is_neox=True)
        write_hp(self.k, self.v, self.hk, self.hv, self.locations, self.hp_offset)

    def candidate(self, module):
        module.run(*self.args())


def compare(a, b):
    bits_equal(a.q, b.q, "query")
    bits_equal(a.hk_back, b.hk_back, "HP K and canaries")
    bits_equal(a.hv_back, b.hv_back, "HP V and canaries")
    for name in ("k", "v"):
        for f in (a, b):
            bits_equal(getattr(f, name), getattr(f, "raw_" + name), "unchanged raw " + name)
    for x, y in zip(a.storage, b.storage):
        bits_equal(x, y, "full QKV backing storage and row padding")


def exact_cases(module, rope, persist, rows):
    import torch
    for batch in (0, 1, 2, 4, 8, 16, 32, 64):
        for layout in ("packed", "packed_padded", "separate"):
            for pd in (torch.int32, torch.int64):
                for ld in (torch.int32, torch.int64):
                    for mode in ("valid", "mixed", "padding", "boundary"):
                        args = (batch, layout, pd, ld, mode, rope)
                        a, b = Fixture(*args), Fixture(*args)
                        a.baseline(); b.candidate(module)
                        compare(a, b)
                        rows.append({"batch": batch, "layout": layout, "position_dtype": str(pd),
                                     "location_dtype": str(ld), "mode": mode, "bit_exact": True})
        persist(f"exact_batch_{batch}")
    return rows


def host_rejections(module, rope):
    import torch
    f = Fixture(16, "packed", torch.int64, torch.int64, "valid", rope)
    failures = []
    for name, change in (
        ("q_raw_k_alias", lambda a: a.__setitem__(1, a[0])),
        ("hp_k_v_alias", lambda a: a.__setitem__(4, a[3])),
        ("fp16_query", lambda a: a.__setitem__(0, a[0].half())),
        ("fp32_positions", lambda a: a.__setitem__(6, a[6].float())),
        ("wrong_head_dimension", lambda a: a.__setitem__(0, a[0][..., :64])),
    ):
        args = list(f.args()); change(args)
        try:
            module.run(*args)
        except Exception as error:
            failures.append({"case": name, "rejected": True, "exception_type": type(error).__name__})
        else:
            raise AssertionError("F22 failed host rejection: " + name)
    return failures


def capture(fixture, module, baseline):
    import torch
    call = fixture.baseline if baseline else lambda: fixture.candidate(module)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fixture.reset(); call()
    torch.cuda.current_stream().wait_stream(stream)
    fixture.reset()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call()
    fixture.reset()
    return graph


def graph_cases(module, rope):
    import torch
    rows, live = [], []
    for pd in (torch.int32, torch.int64):
        for ld in (torch.int32, torch.int64):
            args = (16, "packed", pd, ld, "valid", rope)
            a, b = Fixture(*args), Fixture(*args)
            ga, gb = capture(a, module, True), capture(b, module, False)
            for phase, active in enumerate((16, 0, 1, 3, 5, 15, 16)):
                pos = (torch.arange(16, device="cuda", dtype=pd) * 997 + phase * 8191) % len(rope)
                loc = a.hp_offset + ((torch.arange(16, device="cuda", dtype=ld) + 250 + phase * 7) % a.hp_size)
                loc[active:] = 0
                for f in (a, b):
                    f.reset(); f.positions.copy_(pos); f.locations.copy_(loc)
                ga.replay(); gb.replay(); compare(a, b)
                rows.append({"position_dtype": str(pd), "location_dtype": str(ld),
                             "phase": phase, "active": active, "bit_exact": True})
            live.append((a, b, ga, gb))
    # Independent data and graphs on two streams; no shared mutable workspace.
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    for stream, (a, b, ga, gb) in zip(streams, live[:2]):
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            a.reset(); b.reset(); ga.replay(); gb.replay()
    for stream in streams:
        stream.synchronize()
    for a, b, _, _ in live[:2]:
        compare(a, b)
    return {"changing_inputs": rows, "independent_stream_pairs": 2, "passed": True}


def downstream_check(module, rope):
    """Compare unchanged F18 output/partial/LSE on mixed HP/quantized histories."""
    import torch
    from scale_source import prepare as prepare_scale
    from sglang.kernels.ops.loopvq.official_reduce import official_reduce

    b, n, h = 16, 128, 8
    qsize, hp_size = 8 + b * 56, 8 + b * 72
    args = (b, "packed", torch.int64, torch.int64, "valid", rope)
    a, c = (Fixture(*args, hp_size=hp_size, hp_offset=qsize, edges=False) for _ in range(2))
    loc = torch.empty((b, n), dtype=torch.int64, device="cuda")
    for r in range(b):
        loc[r, :8] = qsize + 8 + r * 72 + torch.arange(8, device="cuda")
        loc[r, 8:64] = 8 + r * 56 + torch.arange(56, device="cuda")
        loc[r, 64:] = qsize + 8 + r * 72 + 8 + torch.arange(64, device="cuda")
    for f in (a, c):
        f.positions.fill_(n - 1); f.locations.copy_(loc[:, -1])
    a.baseline(); c.candidate(module); compare(a, c)
    gen = torch.Generator(device="cuda").manual_seed(741)
    page2 = lambda x: x.reshape(qsize // 8, 8, h, -1).permute(0, 2, 1, 3).contiguous().reshape_as(x)
    ki, vi = [page2(torch.randint(0, 256, (qsize, h, 32), generator=gen, dtype=torch.uint8, device="cuda")) for _ in range(2)]
    cb = [torch.randn((h, 32, 256, 4), generator=gen, device="cuda").mul_(.1).bfloat16() for _ in range(2)]
    residual = []
    for _ in range(2):
        z = torch.randint(-7, 8, (qsize, h, 128), generator=gen, device="cuda") & 15
        residual.append(page2((z[..., ::2] | (z[..., 1::2] << 4)).to(torch.uint8)))
    scales = [page2(torch.full((qsize, h, 4), .01, dtype=torch.float16, device="cuda")) for _ in range(2)]
    ptr = torch.arange(b + 1, dtype=torch.int32, device="cuda") * n
    extension, capacity = prepare_scale(torch.device("cuda"), variant="vector")
    outputs = []
    for f in (a, c):
        partial = torch.empty((b, h, 32, 128), dtype=torch.float32, device="cuda")
        lse = torch.empty((b, h, 32), dtype=torch.float32, device="cuda")
        extension.residual_cuda(f.q, ki, vi, *cb, *residual, *scales, f.hk, f.hv,
                                ptr, loc.flatten(), rope, partial, lse, qsize, 128 ** -.5, -324)
        out = official_reduce(partial, lse, torch.empty_like(f.q))
        outputs.append((out, partial, lse))
    for name, x, y in zip(("output", "partial", "LSE"), *outputs):
        bits_equal(x, y, "F18 downstream " + name)
    return {"passed": True, "parent": "F18 vector", "actual_capacity": capacity,
            "logical_policy_capacity": 324, "batch": b, "context": n,
            "history": "synthetic mixed quantized+HP, valid signed INT4 sidecars",
            "output_partial_lse": "bit_exact", "timed": False}


def paired_timing(module, rope, fixtures, repeats):
    import torch
    sets = {}
    for name in ("baseline", "candidate"):
        sets[name] = [Fixture(16, "packed", torch.int64, torch.int64, "valid", rope,
                              seed=1000 + i, edges=False) for i in range(fixtures)]
    graphs = {}
    for name, group in sets.items():
        for f in group:
            f.positions.fill_(2047 % len(rope))
        stream = torch.cuda.Stream(); stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for f in group:
                f.baseline() if name == "baseline" else f.candidate(module)
        torch.cuda.current_stream().wait_stream(stream)
        for f in group: f.reset()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for f in group:
                f.baseline() if name == "baseline" else f.candidate(module)
        graphs[name] = graph
    samples = {name: [] for name in sets}
    for iteration in range(repeats + 5):
        order = ("baseline", "candidate") if iteration % 2 == 0 else ("candidate", "baseline")
        for name in order:
            for f in sets[name]: f.reset()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record(); graphs[name].replay(); end.record(); end.synchronize()
            if iteration >= 5:
                samples[name].append(start.elapsed_time(end) * 1000 / fixtures)
        # Every fixture was rotated once in this replay, after an untimed reset.
        for a, b in zip(sets["baseline"], sets["candidate"]): compare(a, b)
    med = {name: statistics.median(values) for name, values in samples.items()}
    return {"scope": "prelude only: actual Q+scratchK RoPE and write_hp versus fused query/rawHP",
            "fixtures_per_graph": fixtures, "warmup_pairs": 5, "repeats": repeats,
            "samples_us_per_prelude": samples, "median_us_per_prelude": med,
            "candidate_over_baseline": med["candidate"] / med["baseline"],
            "core_attention_timed": False, "service_throughput_measured": False,
            "reset": "all independent QKV fixtures reset outside events before each graph replay"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--rope", type=Path, help="Optional existing FP32 NeoX RoPE tensor; otherwise synthetic coefficients")
    p.add_argument("--fixtures", type=int, default=32)
    p.add_argument("--repeats", type=int, default=30)
    p.add_argument("--wall-seconds", type=int, default=900)
    p.add_argument("--skip-downstream", action="store_true", help="Report standalone-only scope explicitly")
    a = p.parse_args()
    if a.output.exists(): raise FileExistsError(a.output)
    if not 1 <= a.fixtures <= 64 or a.repeats < 5 or a.wall_seconds <= 0:
        p.error("Require1..64 fixtures, >=5 paired repeats and a positive wall limit")
    import torch
    from prelude_source import prepare, source_identity, digest
    started = time.monotonic()
    result = {"passed": False, "status": "starting", "source_sha": subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "script_sha256": digest(__file__), "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
        "scope": "standalone F22; no service hook, no core-kernel timing, no production source edits"}
    def persist(stage):
        result["stage"] = stage; result["elapsed_seconds"] = time.monotonic() - started
        if torch.cuda.is_initialized(): result["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        a.output.parent.mkdir(parents=True, exist_ok=True)
        temp = a.output.with_suffix(a.output.suffix + ".tmp")
        temp.write_text(json.dumps(result, indent=2) + "\n"); temp.replace(a.output)
    def timeout(*_): raise TimeoutError("F22 standalone wall limit")
    signal.signal(signal.SIGALRM, timeout); signal.alarm(a.wall_seconds)
    try:
        source_identity()
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 0):
            raise RuntimeError("F22 requires an isolated SM80 GPU")
        torch.cuda.set_per_process_memory_fraction(min(1., (8 << 30) / torch.cuda.get_device_properties(0).total_memory))
        torch.backends.cuda.matmul.allow_tf32 = False
        result["environment"] = {"torch": torch.__version__, "cuda": torch.version.cuda,
                                 "gpu": torch.cuda.get_device_name(), "sm": [8, 0], "allocator_cap_bytes": 8 << 30}
        if a.rope:
            rope = torch.load(a.rope, map_location="cpu", weights_only=True)
            if rope.dtype != torch.float32 or rope.ndim != 2 or rope.shape[1] != 128 or len(rope) < 128:
                raise ValueError("Existing RoPE must be FP32[N,128] with at least128 positions")
            result["rope"] = {"path": str(a.rope), "sha256": digest(a.rope)}
        else:
            angles = torch.arange(40960).float()[:, None] * (10000. ** (-torch.arange(64).float() / 64))[None, :]
            rope = torch.cat((angles.cos(), angles.sin()), 1)
            result["rope"] = {"source": "synthetic FP32 NeoX coefficients; no model-quality claim"}
        rope = rope.contiguous().cuda()
        result["rope"]["shape"] = list(rope.shape)
        module, result["extension"] = prepare(torch.device("cuda")); persist("prepared")
        with torch.inference_mode():
            result["exact_cases"] = []
            exact_cases(module, rope, persist, result["exact_cases"]); persist("exact_complete")
            result["host_rejections"] = host_rejections(module, rope); persist("host_guards_complete")
            result["graph"] = graph_cases(module, rope); persist("graphs_complete")
            gc.collect()
            if a.skip_downstream: result["downstream"] = {"run": False, "reason": "explicit standalone-only CLI"}
            else: result["downstream"] = downstream_check(module, rope)
            persist("downstream_complete")
            result["timing"] = paired_timing(module, rope, a.fixtures, a.repeats)
        result["passed"], result["status"] = True, "complete"; persist("complete")
        print(json.dumps({"passed": True, "exact_cases": len(result["exact_cases"]),
                          "timing": result["timing"]["median_us_per_prelude"]}), flush=True)
    except BaseException as error:
        result["status"] = "failed"; result["error"] = repr(error); persist("failed")
        raise
    finally:
        signal.alarm(0)


if __name__ == "__main__":
    main()
