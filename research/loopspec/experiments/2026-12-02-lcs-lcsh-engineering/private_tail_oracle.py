"""Independent CSR oracle for native GQA/MHA private-slot verification.

This tests addressing/operator equivalence, not full model or scheduler parity.
"""
import argparse
import gc
import json
from pathlib import Path
from types import SimpleNamespace as NS

import torch

from sglang.kernels.ops.kvcache.recurrent_tail import publish_private_tail
from sglang.srt.speculative.lcs_utils import NativePagedTailAttention, SharedPagedTailAttention


def check(width, planes, heads, kv_heads, dim, capture, large=False, shared=False):
    torch.manual_seed(8917)
    device, batch, maximum = 'cuda', 3, 260
    rows = width + 1
    logical_capacity = 3 * (maximum + 2 * width) + 1
    if large:
        logical_capacity = 20000 if heads == kv_heads else 150000
    mapping = torch.arange(logical_capacity, device=device)[None] + logical_capacity * torch.arange(planes, device=device)[:, None]
    mapping[:, 0] = 0
    table = torch.zeros((4, maximum), device=device, dtype=torch.int32)
    for owner in range(1, 4):
        table[owner] = torch.arange(1 + (owner - 1) * (maximum + 2 * width),
                                   1 + (owner - 1) * (maximum + 2 * width) + maximum,
                                   device=device)
    tails = torch.stack([torch.arange(1 + b * (maximum + 2 * width) + maximum,
                                     1 + (b + 1) * (maximum + 2 * width), device=device)
                         for b in range(batch)])
    owners = torch.tensor([2, 1, 0], device=device)
    lengths = torch.tensor([63, 257, 0], device=device)
    depths = torch.tensor([[0] * width + [planes - 1], [planes - 1] * width + [0], [0] * rows], device=device)
    if shared:
        depths[:, -1] = depths[:, 0]
    masks = torch.zeros((batch, rows, 2 * width), device=device, dtype=torch.bool)
    for row in range(width):
        masks[:, row, :row + 1] = True
    masks[:, -1, :2] = True
    masks[:, -1, width + 1:width + 3] = True
    writes = torch.cat((tails[:, :width], tails[:, width + 2:width + 3]), 1)
    shape = (planes * logical_capacity, kv_heads, dim)
    key, value = [torch.randn(shape, device=device, dtype=torch.bfloat16) for _ in range(2)]
    key[0].zero_(); value[0].zero_()
    original_table = table.clone()
    prefix_logical = table[1:].flatten().long()
    protected = mapping[:, prefix_logical].flatten()
    prefix_k, prefix_v = key[protected].clone(), value[protected].clone()
    q = torch.randn((batch * rows, heads, dim), device=device, dtype=torch.bfloat16)
    k, v = [torch.randn((batch * rows, kv_heads, dim), device=device, dtype=torch.bfloat16) for _ in range(2)]

    def store(layer, locations, new_k, new_v):
        key.index_copy_(0, locations, new_k)
        value.index_copy_(0, locations, new_v)
    pool = NS(set_kv_buffer=store, get_key_buffer=lambda layer: key,
              get_value_buffer=lambda layer: value)
    op = (SharedPagedTailAttention if shared else NativePagedTailAttention)(batch, rows, heads, kv_heads, dim, maximum, device)
    reference_op = NativePagedTailAttention(batch, rows, heads, kv_heads, dim, maximum, device)
    max_abs_error = 0.

    def run():
        op.prepare(table, owners, mapping, depths, lengths, tails, masks, writes)
        return op(q, k, v, pool, NS(layer_id=0))

    run()
    if capture:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
    max_element_offset = 0
    for replay in range(2):
        if replay:
            owners[:2] = owners[:2].flip(0)
            depths.copy_((depths + 1) % planes)
            lengths[:2] = lengths[:2].flip(0)
        if capture:
            graph.replay()
        else:
            run()
        indices, pointers = [], [0]
        # Reference builds each causal list independently on CPU, including
        # non-contiguous draft masks and a dummy packed row.
        for b in range(batch):
            owner, length = int(owners[b]), int(lengths[b])
            for row in range(rows):
                depth = int(depths[b, row]) if planes > 1 else 0
                logical = table[owner, :length].tolist() if owner else []
                if owner:
                    logical += [int(tails[b, t]) for t in range(2 * width) if bool(masks[b, row, t])]
                physical = [int(mapping[depth, slot]) for slot in logical] or [0]
                indices.extend(physical); pointers.append(len(indices))
        max_element_offset = max(max_element_offset, max(indices) * key.stride(0))
        if not shared:
            assert op.indptr.tolist() == pointers
            assert op.indices[:len(indices)].tolist() == indices
        reference = reference_op.output
        reference_op.operation(q, key, value, reference,
                     torch.tensor(pointers, device=device, dtype=torch.int32),
                     torch.tensor(indices, device=device, dtype=torch.int64),
                     reference_op.partial, reference_op.lse,
                     reference_op.split_counts, reference_op.splits, dim ** -.5, 1.)
        actual = op.output.reshape_as(reference)
        # A dummy owner is explicitly masked by MQ; native CSR uses its slot0.
        # Neither output is published, so compare only the two active owners.
        actual, reference = actual[:2 * rows], reference[:2 * rows]
        max_abs_error = max(max_abs_error, (actual.float() - reference.float()).abs().max().item())
        if shared:
            torch.testing.assert_close(actual, reference, rtol=.02, atol=.015)
        else:
            assert torch.equal(reference, actual), (width, planes, heads, dim, replay)
        assert torch.equal(table, original_table), 'uncommitted branch published'
        assert torch.equal(key[protected], prefix_k) and torch.equal(value[protected], prefix_v), 'target prefix polluted'
    counts = torch.tensor([2, 1, 0], device=device)
    publish_private_tail(table, owners, lengths, tails[:, :width].contiguous(), counts)
    expected = original_table.clone()
    for b in range(batch):
        if int(owners[b]):
            expected[int(owners[b]), int(lengths[b]):int(lengths[b] + counts[b])] = tails[b, :int(counts[b])].int()
    assert torch.equal(table, expected), 'rejected/dummy mapping was published'
    if large:
        assert max_element_offset > 2**31
    return dict(large_address=large, max_element_offset=max_element_offset, width=width, planes=planes, heads=heads, kv_heads=kv_heads, dim=dim,
                capture=capture, replays=2, passed=True,
                shared_prefix_mq=shared, native_output_bitwise_equal=not shared, max_abs_error=max_abs_error, target_prefix_unchanged=True,
                accepted_only_mapping_publication=True)


def check_hybrid_mq(heads, kv_heads, dim, capture):
    from sglang.srt.layers.attention.lcs_v2 import PagedMQAttention
    torch.manual_seed(713)
    b, width, length = 3, 8, 257
    q = torch.randn((b, width, heads, dim), device="cuda", dtype=torch.bfloat16)
    k, v = [torch.randn((b * length + 1, kv_heads, dim), device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    table = torch.arange(1, b * length + 1, device="cuda", dtype=torch.int32).reshape(b, length)
    owners = torch.tensor([2, 0, 1], device="cuda")
    lengths = torch.tensor([257, 63, 0], device="cuda")
    mapping = torch.arange(len(k), device="cuda")[None]
    vk, vv, sk, sv = [torch.randn((b, width, kv_heads, dim), device="cuda", dtype=torch.bfloat16) for _ in range(4)]
    # Production stores only the three valid shallow head slots; test physical
    # short buffers too, so masked loads cannot read an adjacent owner's data.
    sk, sv = sk[:, :3].contiguous(), sv[:, :3].contiguous()
    mask = torch.ones((b, width, 2 * width), device="cuda", dtype=torch.bool)
    mask[:, :, width + 3:] = False
    out = torch.empty_like(q)
    op = PagedMQAttention(b, width, heads, dim, length, "cuda")
    def run():
        op(q, k, v, table, owners, mapping, lengths, vk, vv, sk, sv, mask, out)
    run()
    if capture:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        graph.replay()
    reference = []
    for row in range(b):
        slots = table[int(owners[row]), :int(lengths[row])].long()
        keys = torch.cat((k[slots], vk[row], sk[row, :3])).transpose(0, 1)[None].float()
        vals = torch.cat((v[slots], vv[row], sv[row, :3])).transpose(0, 1)[None].float()
        value = torch.nn.functional.scaled_dot_product_attention(q[row].transpose(0, 1)[None].float(),
            keys, vals, enable_gqa=heads != kv_heads)
        reference.append(value[0].transpose(0, 1))
    reference = torch.stack(reference)
    torch.testing.assert_close(out.float(), reference, atol=.012, rtol=.025)
    return dict(hybrid_mq=True, heads=heads, kv_heads=kv_heads, dim=dim, capture=capture,
                max_abs_error=(out.float()-reference).abs().max().item(), passed=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--large', action='store_true')
    p.add_argument('--shared', action='store_true')
    p.add_argument('--hybrid', action='store_true')
    args = p.parse_args(); results = []
    if args.hybrid:
        for heads, kv_heads, dim in ((32, 8, 64), (16, 16, 128)):
            for capture in (False, True):
                results.append(check_hybrid_mq(heads, kv_heads, dim, capture))
        args.output.write_text(json.dumps(results, indent=2) + '\n')
        print(json.dumps(results, indent=2))
        raise SystemExit(0)
    for width in ((8,) if args.shared else (4, 8)):
        for planes in (1, 32):
            for heads, kv_heads, dim in ((32, 8, 64), (55, 55, 96)):
                for capture in (False, True):
                    results.append(check(width, planes, heads, kv_heads, dim, capture, shared=args.shared))
                    gc.collect(); torch.cuda.empty_cache()
    if args.large:
        for heads, kv_heads, dim in ((32, 8, 64), (55, 55, 96)):
            for capture in (False, True):
                results.append(check(8, 32, heads, kv_heads, dim, capture, large=True, shared=args.shared))
                gc.collect(); torch.cuda.empty_cache()
    args.output.write_text(json.dumps(results, indent=2) + '\n')
    print(json.dumps(results, indent=2))
