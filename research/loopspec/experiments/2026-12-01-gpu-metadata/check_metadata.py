"""Independent full-history oracle for bounded metadata and branch recycling."""
import argparse
import importlib.util
import json
from pathlib import Path
import random
import sys
import types

ROOT = Path(__file__).resolve().parents[4]
PACKAGE = ROOT / 'python/sglang/srt/speculative/loopspec'
pkg = types.ModuleType('metadata_under_test')
pkg.__path__ = [str(PACKAGE)]
sys.modules[pkg.__name__] = pkg

def load(name):
    spec = importlib.util.spec_from_file_location(pkg.__name__ + '.' + name, PACKAGE / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module

SlotPrefix = load('prefix').SlotPrefix
Pipeline = load('pipeline').Pipeline

class Owner:
    def __init__(self, rid, prefix, bank, total, depths):
        self.rid, self.committed_slots = rid, list(prefix)
        self.committed_length = len(prefix)
        self.bank = bank
        self.mapping_base = None
        self.pending_mapping_commit = None
        self.materialized, self.owned = {}, set()
        self.produced = [self.target(1)]
        self.released = False
        self.state_live = {}
        self.state_free = []
        self.expected_states = {}
        self.total = total
        self.accepted = self.rejected = 0
        self.pipeline = Pipeline(self, self.target(1), SlotPrefix(self.committed_slots, len(prefix)), 160, total, depths)
        self.oracle = {0: tuple(prefix)}

    def target(self, index):
        return (self.rid * 17 + index * 7) % 101

    def propose(self, lane):
        # Both matching and wrong proposals; two-depth runs also fork siblings.
        token = self.target(lane.index + 1)
        if (lane.index + self.rid + lane.depth) % 5 < 2:
            token += 103
        return token, None

    def verify(self, lane):
        token = self.target(lane.index + 1)
        origin = next((d for d, (t, _) in lane.proposals.items() if t == token), None)
        self.accepted += origin is not None
        self.rejected += origin is None
        self.produced.append(token)
        return token, origin, None

    def commit(self, lane):
        assert lane.depth == self.total and lane.slot in self.owned
        assert self.pending_mapping_commit is None
        self.pending_mapping_commit = (self.committed_length, lane.slot)
        self.committed_slots.append(lane.slot)
        self.committed_length += 1
        self.owned.remove(lane.slot)
        self.materialized.pop(lane.slot)

    def retain(self, lanes):
        retained = {s for lane in lanes for s in lane.prefix.pending(self.committed_length)}
        retained.update(lane.slot for lane in lanes if lane.slot is not None)
        freed = self.owned - retained
        self.owned -= freed
        for slot in freed:
            self.materialized.pop(slot)
        live = {lane.uid for lane in lanes}
        for uid in self.state_live.keys() - live:
            self.state_free.append(self.state_live.pop(uid))
        if not lanes and not self.released:
            assert not self.owned
            if self.bank:
                self.bank.release(self.mapping_base)
            self.released = True


def run(cuda, bs, length, depths, eager=False):
    rng = random.Random(9271)
    bank, torch = None, None
    width = 4 if len(depths) == 1 else 15
    if cuda:
        import torch
        MappingBank = load('metadata').MappingBank
        mapping = torch.full((bs * width + 1, length + 512), -777, dtype=torch.int32, device='cuda')
        bank = MappingBank(mapping, width, 4)
        embeddings_cpu = ((torch.arange(512) % 7)[:, None] + torch.arange(16)[None, :] / 16).to(torch.bfloat16)
        embeddings = embeddings_cpu.cuda()
        bank.bind_prepare(lambda: embeddings[bank.values[0]], 16, torch.bfloat16)
        if not eager:
            bank.capture_prepare()
        hidden_address = bank.prepared_hidden.data_ptr()
    next_slot = bs * length + 1
    frames, graphs, max_tail = 0, {}, 0
    for wave in range(3):
        owners = [Owner(rid + wave * bs, range(1 + rid * length, 1 + (rid + 1) * length), bank, 4, depths) for rid in range(bs)]
        if bank:
            for owner in owners:
                owner.mapping_base = bank.acquire(torch.tensor(owner.committed_slots, dtype=torch.int32, device='cuda'), length)
                owner.state_free = list(range(owner.mapping_base, owner.mapping_base + width))[::-1]
        while any(o.pipeline.lanes for o in owners):
            selected = [o for o in owners if o.pipeline.lanes and rng.random() < .8]
            if not selected:
                continue
            rng.shuffle(selected)
            rows, planned = [], []
            for o in selected:
                lanes = o.pipeline.plan()
                planned.append((o, lanes))
                for lane in lanes:
                    if lane.uid not in o.oracle:
                        parent_prefix, parent_slot = o.oracle[lane.parent]
                        o.oracle[lane.uid] = parent_prefix + (parent_slot,)
                    if lane.slot is None:
                        lane.slot = next_slot
                        next_slot += 1
                        o.materialized[lane.slot] = 0
                        o.owned.add(lane.slot)
                        o.oracle[lane.uid] = (o.oracle[lane.uid], lane.slot)
                    assert tuple(lane.prefix) == o.oracle[lane.uid][0]
                    max_tail = max(max_tail, len(lane.prefix.pending(o.committed_length)))
                    rows.append((o, lane))
            if bank:
                values, lengths, length_sum = bank.prepare(rows)
                assert bank.prepared_hidden.data_ptr() == hidden_address
                assert bank.hidden_views[len(rows)].data_ptr() == hidden_address
                count = len(selected) * width
                # Replay the exact fixed-address update under real graphs, with
                # changing request order/length/branch slots on subsequent calls.
                if not eager and count not in graphs:
                    g = torch.cuda.CUDAGraph()
                    stream = torch.cuda.Stream()
                    stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(stream):
                        bank.update(count)
                    torch.cuda.current_stream().wait_stream(stream)
                    with torch.cuda.graph(g):
                        bank.update(count)
                    graphs[count] = g
                if not eager:
                    graphs[count].replay()
                actual, lens = values.cpu().tolist(), lengths.cpu().tolist()
                saved = bank.mapping.cpu()
                assert sum(lens) == length_sum
                for i, (o, lane) in enumerate(rows):
                    expected = o.oracle[lane.uid][0] + (lane.slot,)
                    row = actual[1][i]
                    assert saved[row, :len(expected)].tolist() == list(expected), (wave, frames, o.rid, lane.uid)
                    assert [actual[k][i] for k in (0, 2, 3, 4)] == [lane.token, lane.slot, len(expected)-1, lane.depth]
                    assert lens[i] == len(expected)
                assert torch.all(saved[0] == -777), 'padding row was modified'
                expected = torch.stack([o.expected_states.get(lane.uid, embeddings_cpu[lane.token]) for o,lane in rows])
                torch.testing.assert_close(bank.prepared_hidden[:len(rows)].cpu(), expected, rtol=0, atol=0)
                # Independent recurrence oracle; exactly representable increments
                # still exercise BF16 storage, row permutations and bank reuse.
                increments = torch.tensor([lane.depth + 1 for _,lane in rows], dtype=torch.bfloat16)[:,None]
                expected_next = expected + increments
                bank.save_hidden(bank.prepared_hidden[:len(rows)] + increments.cuda())
                for (o,lane), value in zip(rows, expected_next):
                    o.expected_states[lane.uid] = value.clone()
            else:
                for o in selected:
                    o.pending_mapping_commit = None
            for o, lanes in planned:
                for lane in lanes:
                    lane.depth += 1
                    o.materialized[lane.slot] = lane.depth
                o.pipeline.collect(lanes)
            frames += 1
        for o in owners:
            assert o.produced == [o.target(i) for i in range(1, 161)]
            assert o.accepted and o.rejected
            assert not o.owned and o.released
        if bank:
            assert len(bank.free) == bs and len(set(bank.free)) == bs
    return dict(bs=bs, input_length=length, depths=depths, frames=frames, max_tail=max_tail, graph_shapes=sorted(graphs), hidden_state_graph=cuda and not eager, passed=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cuda', action='store_true')
    ap.add_argument('--eager', action='store_true')
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args()
    results = []
    for depths in ((1,), (1, 2)):
        for bs, length in ((1, 2048), (8, 2048), (8, 8192)):
            result = run(a.cuda, bs, length, depths, a.eager)
            results.append(result)
            print(json.dumps(result), flush=True)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(dict(cuda=a.cuda, passed=True, cases=results), indent=2) + '\n')

if __name__ == '__main__':
    main()
