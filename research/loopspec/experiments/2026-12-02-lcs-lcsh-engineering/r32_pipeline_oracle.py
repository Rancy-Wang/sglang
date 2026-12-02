"""R32 production pipe lifecycle with an independent token/KV ownership oracle."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace as NS
import torch
from sglang.srt.speculative import lcs_info as runtime


def check(capture):
    device, width, stages, capacity, hidden, vocab = 'cuda', 8, 8, 2048, 64, 16
    bank = runtime.RequestBank(4, vocab, device, width, stages, private_kv=True)
    table = torch.zeros((5, 64), device=device, dtype=torch.int32)
    table[1, :3] = torch.tensor([1, 2, 3], device=device)
    table[2, :1] = 4
    maps = {}
    for role, repeats in [('pre', 1), ('core', 32), ('post', 1)]:
        maps[role] = torch.arange(capacity + 1, device=device)[None] + capacity * torch.arange(repeats, device=device)[:, None]
        maps[role][:, 0] = 0
    keys = {layer: torch.zeros((capacity * repeats + 1, 1, hidden), device=device, dtype=torch.bfloat16)
            for layer, repeats in [(0, 1), (1, 32), (33, 1)]}
    values = {layer: torch.zeros_like(key) for layer, key in keys.items()}
    def store(layer, locations, key, value):
        keys[layer.layer_id].index_copy_(0, locations, key)
        values[layer.layer_id].index_copy_(0, locations, value)
    pool = NS(head_num=1, head_dim=hidden, timeline=NS(maps=maps),
              get_key_buffer=lambda layer: keys[layer], get_value_buffer=lambda layer: values[layer],
              set_kv_buffer=store)
    embedding = torch.zeros((vocab, hidden), device=device, dtype=torch.bfloat16)
    embedding[:, 0] = torch.arange(vocab, device=device)
    def prepare(ids, positions, fb, input_embeds):
        fb.lcs_private_attention(torch.ones_like(input_embeds), input_embeds, input_embeds + 1000, NS(layer_id=0))
        return input_embeds, input_embeds
    def advance(state, positions, groups, injected):
        fb = groups[0][3]
        attention = fb.lcs_private_attention.__self__.native_attention
        depths = (attention.locations - 1).clamp_min(0) // capacity
        key = state + depths[:, None] * 100
        fb.lcs_private_attention(torch.ones_like(state), key, key + 1000, NS(layer_id=1))
        return state
    def post(state, positions, groups):
        groups[0][3].lcs_private_attention(torch.ones_like(state), state, state + 1000, NS(layer_id=33))
        return state
    def logits(ids, state, head, fb):
        predicted = (state[:, 0].long() + 1) % vocab
        scores = torch.full((len(state), vocab), -100., device=device)
        scores.scatter_(1, predicted[:, None], 100.)
        return NS(next_token_logits=scores)
    model = NS(config=NS(num_hidden_layers=3, n_layers_in_recurrent_block=1,
                         num_attention_heads=1, vocab_size=vocab, hidden_size=hidden),
               prepare_recurrent=prepare, advance_recurrent=advance, post_hidden=post,
               lm_head=None, logits_processor=logits)
    worker = NS(bank=bank, req_to_token_pool=NS(req_to_token=table), embedding_table=embedding,
                policy=NS(loops_per_stage=4), decoupled_layers=1,
                model_runner=NS(device=device, model=model, token_to_kv_pool=pool,
                                attn_backend=NS(max_kv_splits=8)),
                graph_pool=torch.cuda.graph_pool_handle() if capture else None)
    original = runtime.get_parallel
    runtime.get_parallel = lambda: NS(tp_size=1)
    try:
        graph = runtime.R32CycleGraph(worker, 2, True, capture=capture)
    finally:
        runtime.get_parallel = original
    assert set(bank.pipeline).isdisjoint({'ver_k', 'ver_v', 'spec_k', 'spec_v'})
    phases, emitted, next_slot, mixed = {}, {1: [], 2: []}, 5, 0
    for dispatch in range(64):
        if dispatch in (0, 2):
            owner = 1 if dispatch == 0 else 2
            bank.tokens[owner].zero_(); bank.tokens[owner, 0] = 1 if owner == 1 else 4
            bank.width[owner] = 1; bank.phase[owner] = 0
            bank.lengths[owner] = 3 if owner == 1 else 1
            bank.remaining[owner] = 6 if owner == 1 else 8
            phases[owner] = 0
        mixed += len(set(phases.values())) > 1
        owners = list(phases)
        packed = owners + [bank.dummy] * (2 - len(owners))
        if dispatch % 2: packed.reverse()
        for owner in owners:
            if phases[owner] == 0:
                bank.private_slots[owner].copy_(torch.arange(next_slot, next_slot + 2 * width, device=device))
                next_slot += 2 * width
        graph.bank_ids.copy_(torch.tensor(packed, device=device))
        graph.replay()
        for row, owner in enumerate(packed):
            if owner == bank.dummy:
                assert int(graph.counts[row]) == 0
                continue
            if phases[owner] == stages - 1:
                count = int(graph.counts[row]); emitted[owner].extend(graph.output[row, :count].tolist())
                if not int(bank.remaining[owner]):
                    del phases[owner]; continue
            else:
                assert int(graph.counts[row]) == 0
            phases[owner] = (phases[owner] + 1) % stages
        if dispatch > 2 and not phases: break
    assert mixed and emitted == {1: list(range(2, 8)), 2: list(range(5, 13))}, emitted
    assert bank.lengths[1:3].tolist() == [9, 9]
    for owner, prefix, anchor, count in ((1, 3, 1, 6), (2, 1, 4, 8)):
        logical = table[owner, prefix:prefix + count].long()
        for role, layer in [('pre', 0), ('core', 1), ('post', 33)]:
            for depth in range(maps[role].shape[0]):
                physical = maps[role][depth, logical]
                expected = torch.arange(anchor, anchor + count, device=device).bfloat16() + torch.tensor(depth * 100, device=device, dtype=torch.bfloat16)
                assert torch.equal(keys[layer][physical, 0, 0], expected), (owner, role, depth, keys[layer][physical, 0, 0], expected)
                assert torch.equal(values[layer][physical, 0, 0], expected + 1000)
    return dict(capture=capture, passed=True, mixed_dispatches=mixed,
                full_target_core_depths_verified=32, copied_tail_kv_bytes=0,
                output_ids=emitted, request_reordering=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--output', type=Path, required=True)
    args = p.parse_args(); results = [check(False), check(True)]
    args.output.write_text(json.dumps(results, indent=2) + '\n'); print(json.dumps(results, indent=2))
