"""GPU SDPA oracle and A100 shared-prefix tile comparisons, outside serving."""

import json
import os
import statistics
import sys
import time
from pathlib import Path

from devices import command, supervised


def fixture(lengths, rows, dim, heads, kh, planes, loops):
    import torch
    from sglang.kernels.ops.attention.lcs_v2 import private_mq_attention

    b = len(lengths)
    width = 4 if dim == 256 else 8
    total = width * 2
    stride = max(lengths) + total + 2
    q = torch.randn((b, rows, heads, dim), device="cuda", dtype=torch.bfloat16)
    owners = torch.arange(1, b + 1, device="cuda")
    table = torch.arange((b + 1) * stride, device="cuda", dtype=torch.int32).reshape(
        -1, stride
    )
    mapping = torch.randperm(planes * table.numel(), device="cuda").reshape(planes, -1)
    k, v = [
        torch.randn((mapping.numel(), kh, dim), device="cuda", dtype=q.dtype)
        for _ in range(2)
    ]
    lengths = torch.tensor(lengths, device="cuda", dtype=torch.int64)
    depth = ((owners - 1) * (5 if loops == 4 else 1)) % planes
    depths = depth[:, None].expand(b, rows)
    slots = table[1:, -total:].long().contiguous()
    mask = torch.zeros(b, rows, total, device="cuda", dtype=torch.bool)
    if rows == 1:
        # Phase-zero post projection keeps only the final target slot.
        mask[:, :, width - 1] = True
        positions = lengths[:, None] + width - 1
    else:
        mask[:, :width, :width] = torch.ones(
            width, width, device="cuda", dtype=torch.bool
        ).tril()
        mask[:, -1, :2] = True
        mask[:, -1, width + 1 : width + 3] = True
        positions = lengths[:, None] + torch.arange(rows, device="cuda")
        positions[:, -1] = lengths + 3
    out = torch.empty_like(q)

    def operation(window, group, bn, warps, stages, splits):
        partial = torch.empty((b, heads, splits, rows, dim), device="cuda")
        lse = torch.empty(partial.shape[:-1], device="cuda")

        def run():
            return private_mq_attention(
                q,
                k,
                v,
                table,
                owners,
                mapping,
                depths,
                lengths,
                slots,
                mask,
                partial,
                lse,
                out,
                loops,
                positions=positions.flatten(),
                window=window,
                group=group,
                bn=bn,
                warps=warps,
                stages=stages,
            )

        return run

    def reference(window):
        ref = torch.zeros_like(q, dtype=torch.float32)
        for i in range(b):
            owner = int(owners[i])
            if not owner:
                continue
            plane = int(depth[i])
            prefix = mapping[plane, table[owner, : int(lengths[i])].long()]
            tail = torch.cat(
                (
                    mapping[plane, slots[i, :width]],
                    mapping[plane % loops, slots[i, width:]],
                )
            )
            for j in range(rows):
                left = max(0, int(positions[i, j]) + 1 - window) if window else 0
                keys = torch.cat((prefix[left:], tail[mask[i, j]]))
                attn = torch.nn.functional.scaled_dot_product_attention(
                    q[i, j].float()[:, None, :],
                    k[keys].float().transpose(0, 1).repeat_interleave(heads // kh, 0),
                    v[keys].float().transpose(0, 1).repeat_interleave(heads // kh, 0),
                )
                ref[i, j] = attn[:, 0]
        return ref

    return (
        operation,
        reference,
        out,
        (table, owners, mapping, depths, lengths, slots, mask, positions, k, v),
    )


def check():
    import torch
    from sglang.kernels.ops.kvcache.recurrent_tail import publish_private_tail
    from sglang.srt.speculative.lcs_utils import SharedPagedTailAttention

    torch.manual_seed(128)
    for rows, dim, heads, kh, planes, loops in (
        (1, 256, 16, 4, 4, 1),
        (5, 256, 16, 4, 4, 1),
        (5, 256, 16, 4, 1, 1),
        (9, 64, 8, 8, 32, 4),
        (9, 96, 8, 2, 32, 4),
    ):
        op, ref, out, state = fixture(
            [31, 1022, 1024, 1425, 0, 32, 63, 64, 101],
            rows,
            dim,
            heads,
            kh,
            planes,
            loops,
        )
        table, owners, mapping, depths, lengths, slots, mask, positions, k, v = state
        owners[-1] = 0
        saved = table.clone()
        w = slots.shape[1] // 2
        write = (
            slots[:, w - 1 : w]
            if rows == 1
            else torch.cat((slots[:, :w], slots[:, w + 2 : w + 3]), 1)
        )
        wd = depths.clone()
        if rows > 1:
            wd[:, -1] %= loops
        shared = SharedPagedTailAttention(
            len(owners),
            rows,
            heads,
            kh,
            dim,
            table.shape[1],
            "cuda",
            positions=positions.flatten(),
            spec_loops=loops,
        )
        shared.prepare(table, owners, mapping, depths, lengths, slots, mask, write, wd)
        assert torch.equal(
            shared.locations.view_as(write)[:-1], mapping[wd, write][:-1]
        )
        assert not shared.locations.view_as(write)[-1].any()
        # Give actual window edges enough weight to catch one-slot errors.
        if dim == 256:
            for i in (1, 2, 3):
                phys = mapping[depths[i, 0], table[i + 1, : int(lengths[i])].long()]
                start = max(int(lengths[i]) - 1024, 0)
                v[phys[start : start + 6]] = 80
                if planes > 1:
                    v[mapping[1:, slots[i, w:]]] = 300
                    k[mapping[1:, slots[i, w:]]] = 300
            v[mapping[0, slots[:, w:][:, 0]]] = float("nan")
        for window in (0, 1024) if dim == 256 else (0,):
            expected = ref(window)
            configs = (
                (
                    (1, 32, 4, 1, 8),
                    (4, 32, 8, 2, 16),
                    (4, 64, 8, 2, 8),
                    (4, 64, 8, 2, 4),
                )
                if dim == 256
                else ((1, 64, 4, 3, 8),)
            )
            for group, bn, warps, stages, splits in configs:
                run = op(window, group, bn, warps, stages, splits)
                kernel = run()
                if dim == 256 and group == 4:
                    print(
                        "resources",
                        rows,
                        window,
                        bn,
                        warps,
                        splits,
                        kernel.n_regs,
                        kernel.n_spills,
                        flush=True,
                    )
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    run()
                out.fill_(float("nan"))
                graph.replay()
                torch.testing.assert_close(
                    out.float(), expected, atol=0.009, rtol=0.015
                )
                assert not out[-1].any()
                print(
                    "sdpa",
                    dim,
                    rows,
                    planes,
                    window,
                    group,
                    float((out.float() - expected).abs().max()),
                    flush=True,
                )
        assert torch.equal(table, saved)
        owners[-1] = len(owners)
        counts = torch.tensor([0, 1, 2, 3, 1, 2, 1, 3, 0], device="cuda")
        publish_private_tail(table, owners, lengths, slots[:, :w].contiguous(), counts)
        for i, n in enumerate(counts.tolist()):
            start = int(lengths[i])
            saved[i + 1, start : start + n] = slots[i, :n]
        assert torch.equal(saved, table)
    print("SDPA, plane isolation and rollback passed", flush=True)


def tune(folder):
    import torch

    torch.manual_seed(514)
    results = []
    for b in (1, 4, 16):
        op, ref, out, _state = fixture([1425] * b, 5, 256, 16, 4, 4, 1)
        for window in (0, 1024):
            expected = ref(window)
            for group in (1, 4):
                for bn, warps, stages in (
                    (32, 4, 2),
                    (32, 8, 2),
                    (32, 4, 1),
                    (64, 4, 2),
                    (64, 8, 2),
                ):
                    for splits in (4, 8, 16):
                        cfg = (window, group, bn, warps, stages, splits)
                        run = op(*cfg)
                        kernel = run()
                        torch.testing.assert_close(
                            out.float(), expected, atol=0.006, rtol=0.02
                        )
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph):
                            for _ in range(10):
                                run()
                        graph.replay()
                        times = []
                        a, z = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                        for _ in range(5):
                            a.record()
                            for _ in range(5):
                                graph.replay()
                            z.record()
                            z.synchronize()
                            times.append(a.elapsed_time(z) * 20)
                        results.append(
                            {
                                "b": b,
                                "window": window,
                                "group": group,
                                "bn": bn,
                                "warps": warps,
                                "stages": stages,
                                "splits": splits,
                                "regs": kernel.n_regs,
                                "spills": kernel.n_spills,
                                "us": statistics.median(times),
                            }
                        )
                print(
                    "tune",
                    b,
                    window,
                    group,
                    min(results[-15:], key=lambda x: x["us"]),
                    flush=True,
                )
                (folder / "tiles.json").write_text(json.dumps(results))


def main(idx, action):
    rev = command("git", "rev-parse", "HEAD")
    folder = Path(os.environ["ROOT"]) / rev / action / str(time.time_ns())
    print(folder, flush=True)
    with supervised(
        folder,
        idx,
        24700 + idx * 20,
        [sys.executable, "-u", __file__, "gpu", action, str(folder)],
    ) as (proc, guard, data):
        if proc.wait():
            raise RuntimeError(folder / "service.log")
        guard.record(folder / "service.log")
    (folder / "passed.json").write_text(
        json.dumps({"revision": rev, "uuid": data["uuid"], "host": data["host"]})
    )


if __name__ == "__main__":
    if sys.argv[1] == "gpu":
        import torch

        with torch.inference_mode():
            if sys.argv[2] == "tune":
                tune(Path(sys.argv[3]))
            else:
                check()
    else:
        main(int(sys.argv[1]), sys.argv[2])
