"""Exercise the real M1 worker and its two request maps on CPU in the serving env.

A recording executor tags each slot with its input, position, request and depth.
It forces a final root correction on every commit. This tests slot ownership,
not attention numerics, which are checked separately against same-card AR.
"""

import unittest
from types import SimpleNamespace as NS

import torch


class Pages(unittest.TestCase):
    def test_provisional_writes(self):
        for name, depth in (
            ("huginn-3.5b", 32),
            ("raven-llama-3.2", 32),
            ("dory-4b", 4),
        ):
            with self.subTest(model=name):
                self.probe(name, depth)

    def probe(self, name, depth):
        from sglang.srt.speculative.loopcache.method_config import resolve_config
        from sglang.srt.speculative.loopcache.worker import (
            LoopCacheWorker,
            RecurrentState,
            RequestContext,
        )

        worker = object.__new__(LoopCacheWorker)
        worker.options = {1: resolve_config(name, "auto", 1200)["options"]}
        worker.total = depth
        worker.width = depth // worker.options[1]["draft_depth"] + 1
        worker.read_width = worker.options[1].get("readout_width", worker.width)
        worker.lanes = torch.arange(worker.width)
        worker.has_prelude = worker.optimized = True
        worker.model_runner = NS(model_config=NS(context_len=2048))
        worker.device = "cpu"
        worker.model = NS(
            config=NS(hidden_size=2),
            get_input_embeddings=lambda: NS(weight=torch.ones(1)),
        )
        worker.request_map = torch.zeros((3, 2048), dtype=torch.int32)
        worker.request_map[1, :1200] = torch.arange(1, 1201)
        worker.request_map[2, :7] = torch.arange(1201, 1208)
        worker.dynamic_map = worker.request_map.clone()
        slots = iter(range(1208, 2000))
        worker.token_to_kv_pool_allocator = NS(
            alloc=lambda n: torch.tensor([next(slots) for _ in range(n)])
        )
        pairs = []
        for row, n in [(1, 1200), (2, 7)]:
            req = NS(kv=NS(), sampling_params=NS(max_new_tokens=64))
            ctx = RequestContext(
                req, row, n, 63, 1, worker._make_state(row, 1), torch.tensor([])
            )
            pairs.append((NS(seq_lens=torch.tensor([n])), ctx))

        pre, post, core = {}, {}, {}

        def writes(b):
            for i, slot in enumerate(b.out_cache_loc.tolist()):
                row, pos, tok = [
                    int(t[i]) for t in (b.req_pool_indices, b.positions, b.input_ids)
                ]
                if not slot:
                    self.assertEqual((row, pos), (0, 0))
                    continue
                self.assertGreaterEqual(pos, pairs[row - 1][1].length)
                self.assertEqual(int(worker.dynamic_map[row, pos]), slot)
                self.assertFalse((worker.request_map == slot).any())
                yield i, slot, (row, pos, tok)

        def prepare(b):
            for _, slot, tag in writes(b):
                pre[slot] = tag
            return RecurrentState(
                torch.zeros(len(b.input_ids), 2),
                b.input_ids.float()[:, None].expand(-1, 2),
            )

        def advance(b, s, depths):
            for i, slot, tag in writes(b):
                self.assertEqual(pre[slot], tag)
                self.assertEqual(s.injected[i, 0].item(), tag[-1])
                self.assertEqual(s.hidden[i, 0].item(), depths[i].item())
                core[slot, int(depths[i])] = tag
            return RecurrentState(s.hidden + 1, s.injected), True

        def finish(b, s, depths):
            logits = torch.zeros(len(b.input_ids), 6)
            for i, slot, tag in writes(b):
                self.assertEqual(pre[slot], tag)
                step = int(s.hidden[i, 0])
                self.assertEqual(core[slot, step - 1], tag)
                post[slot] = (tag, step)
                logits[i, 4 if step == depth else 3] = 9
            return NS(next_token_logits=logits)

        worker.executor = NS(prepare=prepare, execute_core=advance, finish=finish)
        for tick in range(depth * 2):
            saved = worker.request_map.clone()
            out = worker._dynamic_step(pairs, None)
            self.assertEqual(len(out), 2 if (tick + 1) % depth == 0 else 0)
            for _, ctx in pairs:
                row = ctx.row
                if out:
                    pos = ctx.length - 1
                    slot = int(worker.request_map[row, pos])
                    tag = (row, pos, row if tick < depth else 4)
                    self.assertEqual(pre[slot], tag)
                    self.assertEqual(post[slot], (tag, depth))
                    for level in range(depth):
                        self.assertEqual(core[slot, level], tag)
                    saved[row, pos] = slot
                    self.assertEqual(ctx.state.tokens[0].item(), 4)
                    self.assertFalse(ctx.state.valid[1:].any())
            self.assertTrue(torch.equal(worker.request_map, saved))


if __name__ == "__main__":
    unittest.main()
