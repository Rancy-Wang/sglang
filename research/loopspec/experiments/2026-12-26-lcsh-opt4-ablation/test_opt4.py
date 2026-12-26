"""Exercise production tensor methods on CPU without importing CUDA extensions."""

import ast
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

S = Path(__file__).resolve().parents[4] / "python/sglang/srt/speculative"


def load(path, names):
    tree = ast.parse((S / path).read_text())
    tree.body = [x for x in tree.body if getattr(x, "name", None) in names]
    for x in tree.body:
        if isinstance(x, ast.ClassDef) and x.name == "CycleGraph":
            x.body = [
                m
                for m in x.body
                if getattr(m, "name", None)
                in (
                    "refine",
                    "proposal_root",
                    "last",
                    "sample",
                    "append",
                    "root_q",
                    "write_q",
                )
            ]
    exec(compile(tree, str(path), "exec"), globals())


load(
    "lcs_utils.py",
    {
        "probabilities",
        "verify_block",
        "draw",
        "reject_sample",
        "SharedPagedTailAttention",
    },
)
load("lcs_info.py", {"RequestBank", "CycleGraph"})
load("floodgates/sampling.py", {"target_nucleus"})
torch.set_num_threads(2)


def topk_trial(p, k, top_p):
    # Rejected 4b candidate. Even a sufficient k cannot restore torch.sort
    # tie ordering. No server entry point uses this function.
    x, idx = p.topk(k)
    x = x.masked_fill(x.cumsum(-1) - x > top_p, 0)
    return torch.zeros_like(p).scatter(-1, idx, x / x.sum(-1, keepdim=True))


class Opt4(unittest.TestCase):
    def test_private_publication_launch(self):
        path = S.parents[1] / "kernels/ops/kvcache/recurrent_tail.py"
        tree = ast.parse(path.read_text())
        tree.body = [f for f in tree.body if getattr(f, "name", "") == "publish_private_tail"]
        launches = []
        ns = dict(triton=SimpleNamespace(next_power_of_2=lambda n: 1 << (n - 1).bit_length()),
                  _publish_private_tail={(3,): lambda *args: launches.append(args[5:])})
        exec(compile(tree, str(path), "exec"), ns)
        for w in (4, 7, 8):
            src = torch.empty(3, 2 * w)[:, :w]
            ns["publish_private_tail"](torch.empty(4, 19), range(3), None, src, None)
            self.assertEqual(launches[-1], (w, 4 if w == 4 else 8, 2 * w, 19))

    def test_storage_and_tiles(self):
        bank = RequestBank(4, 12, "cpu", 7, 4, True)
        bank.ensure_sampling()
        self.assertEqual(bank.private_slots.shape[1], 14)
        self.assertEqual(bank.proposals.shape[1], 6)
        with self.assertRaises(ValueError):
            RequestBank(4, 12, "cpu", 7, 8, True)
        for flag in ("0", "1"):
            with patch.dict(os.environ, SGLANG_LCSH_R9_G4=flag):
                for b in (1, 4, 8, 16):
                    for r in (5, 8, 9):
                        a = SharedPagedTailAttention(b, r, 16, 4, 256, 4096, "cpu")
                        self.assertEqual(
                            a.tile["group"],
                            2 if r == 9 and (b < 8 or flag == "0") else 4,
                        )

    def test_exact_cutoff(self):
        torch.manual_seed(104)
        for w in (7, 8):
            for vocab in (8, 49152, 131072):
                z = torch.randn(3, w + 1, vocab)
                z[0].zero_()
                p = torch.full((3, 1, 1), 0.7)
                temp = torch.ones_like(p)
                expected = target_nucleus(z)[:, :w]
                self.assertTrue(torch.equal(expected, probabilities(z[:, :w], temp, p)))
                self.assertTrue(torch.equal(expected, probabilities(z[:, :w], temp, p, restore_append=True)))
        half = probabilities(
            torch.zeros(1, 4), torch.ones(1, 1), torch.full((1, 1), 0.5)
        )
        self.assertEqual(int((half > 0).sum()), 3)
        # Compare 4b on actual vocab sizes, including ties and sufficient mass.
        # Results depend on the backend. Never use this trial as target.
        torch.manual_seed(1)
        failures = []
        for z, k in [(torch.randn(1, 131072), 65536), (torch.zeros(1, 49152), 34407)]:
            p = z.softmax(-1)
            self.assertGreater(float(p.topk(k).values.sum()), 0.7)
            failures.append(int((topk_trial(p, k, 0.7) != target_nucleus(z)).sum()))
        print("4b differences", failures)
        self.assertGreater(sum(failures), 0)

    def test_pivot_coupling(self):
        g = CycleGraph.__new__(CycleGraph)
        g.step = "mixed"
        g.bank_ids = torch.tensor([2, 1, 3])
        g.batch_indices = torch.arange(3)
        g.greedy = g.trace_logits = False
        g.block_width = 7
        g.tokens = torch.zeros(3, 7, dtype=torch.long)
        g.edges = torch.arange(6)
        g.width = torch.tensor([7, 2, 1])
        g.proposals = torch.zeros(5, 6, 3)
        g.proposals[:, :, 0] = 1
        law = torch.zeros(3, 8, 3)
        law[:, :, 0] = 1
        law[:, 1] = torch.tensor([0.1, 0.3, 0.6])
        law[1, 0] = torch.tensor([0.35, 0.65, 0])
        q, g.pivot, g.base = g.proposal_root(law)
        self.assertEqual(g.pivot.tolist(), [1, -1, -1])
        self.assertEqual(g.base.tolist(), [2, 2, 1])
        torch.testing.assert_close(q[0], torch.tensor([0.0, 1 / 3, 2 / 3]))
        torch.testing.assert_close(q[1], law[1, 1])
        g.q_owners = g.bank_ids
        g.bank = SimpleNamespace(pipeline=dict(chain_probs=torch.zeros(5, 7, 3)))
        g.write_q(0, q)
        self.assertTrue(torch.equal(g.root_q(), q))
        g.chain = torch.zeros_like(g.tokens)
        g.chain[:, 0] = torch.tensor([2, 2, 0])
        g.archive_tokens = torch.zeros(3, 2, 7, dtype=torch.long)
        g.archive_base = torch.zeros(3, 2, dtype=torch.long)
        g.archive_length = torch.zeros_like(g.archive_base)
        g.spec_len = torch.ones(3, dtype=torch.long)
        g.start = torch.zeros_like(g.spec_len)
        g.uniforms = torch.full((3, 4, 10, 2), 0.8)
        # Row 1 moves to an earlier edge with the same token. It must reset.
        law[1, 0] = torch.tensor([0.0, 0.0, 1.0])
        g.refine(law, 1)
        self.assertEqual(g.spec_len.tolist(), [2, 1, 2])
        self.assertEqual(g.start.tolist(), [0, 1, 0])
        self.assertEqual(g.base.tolist(), [2, 1, 1])
        torch.testing.assert_close(g.root_q()[1], law[1, 0])
        self.assertFalse(g.bank.pipeline["chain_probs"][0].any())

    def test_residual_distribution(self):
        torch.manual_seed(45)
        n = 120000
        for p, q in [
            ([0.4, 0.1, 0.5], [0.1, 0.8, 0.1]),
            ([0.2, 0.8, 0], [0.2, 0.8, 0]),
            ([0, 0.5, 0.5], [1, 0, 0]),
        ]:
            p, q = [torch.tensor(x).float().expand(n, -1) for x in (p, q)]
            t = draw(q, torch.rand(n))
            keep, out = reject_sample(p, q, t, torch.rand(n), torch.rand(n))
            self.assertLess(
                abs(keep.float().mean() - torch.minimum(p[0], q[0]).sum()), 0.006
            )
            torch.testing.assert_close(
                torch.bincount(out, minlength=3) / n, p[0], rtol=0, atol=0.006
            )
            inputs = torch.stack((torch.zeros_like(t), t), -1)
            ids, c, r = verify_block(
                p[:, None, :].expand(-1, 2, -1),
                q[:, None, :],
                inputs,
                torch.full_like(t, 2),
                torch.rand(n, 2, 2),
            )
            torch.testing.assert_close(
                torch.bincount(ids[:, 0], minlength=3) / n, p[0], rtol=0, atol=0.006
            )
            self.assertTrue(torch.equal(c == 2, r == -1))


if __name__ == "__main__":
    unittest.main()
