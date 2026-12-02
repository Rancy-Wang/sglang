"""Exercise production one-step graphs with staggered owners and reordered rows."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace as NS

import torch

from sglang.srt.speculative import lcs_info as runtime


def check(capture, greedy, mixed_core=False, block_width=4, stages=4, direct=False):
    device, batch, size, layers, heads, dim, vocab = "cuda", 2, 4, 2, 1, 64, 16
    bank = runtime.RequestBank(size, vocab, device, block_width, stages)
    capacity = 2048
    table = torch.zeros((size + 1, 64), device=device, dtype=torch.int32)
    depth_map = torch.arange(capacity + 1, device=device)[None, :] + capacity * torch.arange(stages, device=device)[:, None]
    depth_map[:, 0] = 0
    keys = [torch.zeros((stages * capacity + 1, heads, dim), device=device, dtype=torch.bfloat16) for _ in range(layers)]
    values = [torch.zeros_like(key) for key in keys]
    pool = NS(head_num=heads, head_dim=dim, timeline=NS(maps={"core": depth_map}),
              get_key_buffer=lambda layer: keys[layer], get_value_buffer=lambda layer: values[layer])
    embedding = torch.zeros((vocab, dim), device=device, dtype=torch.bfloat16)
    embedding[:, 0] = torch.arange(vocab, device=device)

    def advance(hidden, positions, fb, phase):
        # Carry the embedded token: losing/reordering an owner's saved hidden
        # state changes its final successor token.
        # Materialize distinguishable KV at every phase and layer. Checking
        # tokens alone would not detect lost/stale per-depth publication state.
        if mixed_core:
            phase = fb.lcs_v2_attention.__self__.phases.repeat_interleave(block_width + 1)[:, None]
        for layer in range(layers):
            key = hidden + phase * 100 + layer * 10
            fb.lcs_v2_attention(torch.ones_like(key), key, key + 1000, layer)
        return hidden

    def logits(ids, hidden, head, fb):
        predicted = (hidden[:, 0].long() + 1) % vocab
        scores = torch.full((len(hidden), vocab), -100.0, device=device)
        scores.scatter_(1, predicted[:, None], 100.0)
        return NS(next_token_logits=scores)

    model = NS(config=NS(num_hidden_layers=layers, vocab_size=vocab, hidden_size=dim),
               model=NS(advance_loop=advance), lm_head=None, logits_processor=logits)
    worker = NS(direct_bank_kv=direct, bank=bank, req_to_token_pool=NS(req_to_token=table), embedding_table=embedding,
                decoupled_layers=1, model_runner=NS(device=device, model=model,
                token_to_kv_pool=pool, attn_backend=NS()),
                graph_pool=torch.cuda.graph_pool_handle() if capture else None)
    original_parallel = runtime.get_parallel
    runtime.get_parallel = lambda: NS(tp_size=1)
    try:
        if mixed_core:
            graph = runtime.MixedCycleGraph(worker, batch, greedy, capture=capture)
            graphs = [graph] * stages
        else:
            graphs = [runtime.CycleGraph(worker, batch, greedy, capture=capture, step=phase) for phase in range(stages)]
    finally:
        runtime.get_parallel = original_parallel
    assert (bank.proposals is None) == greedy
    bank.temperature.fill_(0 if greedy else 1)
    phases, emitted, next_slot, mixed = {}, {1: [], 2: []}, 1, []
    for dispatch in range(8 * stages):
        if dispatch in (0, 2):
            owner = 1 if dispatch == 0 else 2
            bank.tokens[owner].zero_()
            bank.tokens[owner, 0] = 1 if owner == 1 else 4
            bank.width[owner] = 1
            bank.lengths[owner] = 3 if owner == 1 else 1
            bank.remaining[owner] = 6 if owner == 1 else 8
            phases[owner] = 0
            bank.phase[owner] = 0
        if len(set(phases.values())) > 1:
            mixed.append(dict(phases))
        groups = {}
        for owner, phase in phases.items():
            groups.setdefault(0 if mixed_core else phase, []).append(owner)
        for phase, owners in sorted(groups.items()):
            graph = graphs[phase]
            # Alternate packed rows, including placement after a dummy row.
            packed = owners + [bank.dummy] * (batch - len(owners))
            if dispatch % 2:
                packed.reverse()
            graph.bank_ids.copy_(torch.tensor(packed, device=device))
            graph.uniforms.uniform_()
            if phase == stages - 1 or mixed_core:
                graph.slots.copy_(torch.arange(next_slot, next_slot + batch * block_width, device=device).view(batch, block_width))
                next_slot += batch * block_width
            graph.replay()
            for row, owner in enumerate(packed):
                if owner == bank.dummy:
                    if phase == stages - 1:
                        assert int(graph.counts[row]) == 0
                    continue
                owner_phase = phases[owner]
                if owner_phase < stages - 1:
                    if mixed_core:
                        assert int(graph.counts[row]) == 0
                    phases[owner] = owner_phase + 1
                else:
                    count = int(graph.counts[row])
                    emitted[owner].extend(graph.output[row, :count].tolist())
                    if int(bank.remaining[owner]):
                        phases[owner] = 0
                    else:
                        del phases[owner]
        if dispatch >= 2 and not phases:
            break
    assert mixed, "No mixed-phase dispatch was exercised"
    assert emitted == {1: list(range(2, 8)), 2: list(range(5, 13))}, emitted
    assert bank.lengths[1:3].tolist() == [9, 9]
    assert (table[1, 3:9] > 0).all() and (table[2, 1:9] > 0).all()
    for owner, prefix, anchor, count in ((1, 3, 1, 6), (2, 1, 4, 8)):
        logical = table[owner, prefix:prefix + count].long()
        for phase in range(stages):
            physical = depth_map[phase, logical]
            for layer in range(layers):
                expected = torch.arange(anchor, anchor + count, device=device).bfloat16() + phase * 100 + layer * 10
                assert torch.equal(keys[layer][physical, 0, 0], expected.bfloat16()), (owner, phase, layer, keys[layer][physical, 0, 0].tolist(), expected.tolist())
                assert torch.equal(values[layer][physical, 0, 0], (expected.bfloat16() + 1000)), (owner, phase, layer)
    return {"block_width": block_width, "stages": stages, "capture": capture, "greedy": greedy, "shared_core": mixed_core, "passed": True,
            "mixed_phase_dispatches": len(mixed), "phase_examples": mixed[:3],
            "output_ids": emitted, "row_reordering": True, "per_depth_kv_verified": True,
            "greedy_probability_bytes": 0 if bank.proposals is None else bank.proposals.numel() * 4}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--direct-bank", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = [check(capture, greedy, mixed, width, stages, direct=args.direct_bank and mixed)
               for width, stages in ((4, 4), (8, 4), (8, 8)) for mixed in (False, True)
               for capture in (False, True) for greedy in (True, False)]
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
