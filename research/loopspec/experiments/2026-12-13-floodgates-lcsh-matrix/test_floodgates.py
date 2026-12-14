"""CPU oracle for the actual production sampler and static ragged maps."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path.insert(
    0, str(Path(__file__).resolve().parents[4] / "python/sglang/srt/speculative")
)
from floodgates.checkpoint import validate
from floodgates.sampling import (
    allocation,
    draw,
    nucleus,
    pack,
    publication,
    target_nucleus,
    verify,
)


class SamplerTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)

    def test_ragged(self):
        gains = torch.tensor(
            [[0.99, 0.9, 0.6], [0.98, 0.1, 0.05], [0.999, 0.998, 0.997]]
        )
        widths = allocation(gains, torch.tensor([True, True, False]), 4)
        self.assertEqual(widths.tolist(), [3, 1, 0])
        drafts = torch.tensor([[2, 3, 1], [3, 4, 5], [1, 2, 3]])
        args, offsets = pack(
            torch.tensor([1, 4, 0]), drafts, torch.tensor([8, 51, 19]), widths, 7
        )
        self.assertEqual(
            [x.tolist() for x in args],
            [
                [1, 2, 3, 1, 4, 3, 0],
                [8, 9, 10, 11, 51, 52, 19],
                [0, 0, 0, 0, 1, 1, 2],
                [0, 4, 6],
                [4, 2, 1],
            ],
        )
        pred = torch.tensor([2, 3, 5, 0, 3, 2, 4])
        n, last = verify(torch.eye(6)[pred], offsets, widths, drafts)
        self.assertEqual(n.tolist(), [2, 1, 0])
        self.assertEqual(last.tolist(), [5, 2, 4])

    def test_distribution(self):
        # p=[.625,.375,0,0], q=[.2,.3,.5,0]. Test a partial overlap
        # with a mandatory residual, a true rejection and a target bonus.
        count = 60000
        q = torch.tensor([0.2, 0.3, 0.5, 0]).expand(count, 1, -1)
        logits = (
            torch.tensor([[0.5, 0.3, 0.15, 0.05], [0.0, 0.0, 0.0, 1.0]])
            .log()
            .repeat(count, 1)
        )
        d = draw(q)
        n, extra = verify(
            logits,
            torch.arange(2 * count).view(-1, 2),
            torch.ones(count, dtype=torch.long),
            d,
            q,
        )
        output = torch.where(n.bool(), d[:, 0], extra)
        self.assertTrue(torch.all(extra[n.bool()] == 3))
        self.assertAlmostEqual(n.float().mean().item(), 0.50, delta=0.009)
        self.assertAlmostEqual((output == 0).float().mean().item(), 0.625, delta=0.009)
        self.assertAlmostEqual(
            (extra[n == 0] == 0).float().mean().item(), 0.85, delta=0.011
        )
        self.assertFalse((output > 1).any())

    def test_tie_zero_mass_and_padding(self):
        self.assertTrue(
            torch.allclose(nucleus(torch.zeros(3, 5)), torch.full((3, 5), 0.2))
        )
        logits = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]).log()
        q = torch.tensor([[[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]]])
        n, extra = verify(
            logits,
            torch.tensor([[0, 1], [2, 2]]),
            torch.tensor([1, 0]),
            torch.tensor([[0], [1]]),
            q,
        )
        self.assertEqual(n.tolist(), [1, 0])
        self.assertEqual(extra.tolist(), [1, 2])

    def test_ar_tied_cutoff_residual(self):
        count = 20000
        logits = torch.zeros(2 * count, 5)
        p = target_nucleus(logits[:1])[0]
        self.assertEqual(p.tolist(), [0.25, 0.25, 0.25, 0.25, 0.0])
        q = nucleus(logits[:count])[:, None, :]
        d = draw(q)
        n, last = verify(
            logits,
            torch.arange(2 * count).view(-1, 2),
            torch.ones(count, dtype=torch.long),
            d,
            q,
        )
        self.assertTrue(torch.equal(n.bool(), d[:, 0] != 4))
        self.assertFalse((last == 4).any())
        out = torch.where(n.bool(), d[:, 0], last)
        torch.testing.assert_close(
            out.bincount(minlength=5) / count, p, atol=0.012, rtol=0
        )

    def test_refuse_wrong_target(self):
        with tempfile.TemporaryDirectory() as t:
            path = Path(t) / "Ouro-1.4B-Thinking"
            path.mkdir()
            (path / "config.json").write_text("{}")
            (path / "args.json").write_text(
                json.dumps({"model": "ByteDance/Ouro-2.6B-Thinking"})
            )
            with self.assertRaisesRegex(
                ValueError, "Expected ByteDance/Ouro-1.4B-Thinking"
            ):
                validate(path, path)

    def test_publication_truncates_after_verify(self):
        accepted = torch.tensor([2, 1, 2, 0])
        out, counts, last = publication(
            torch.tensor([[1, 7], [2, 3], [4, 5], [7, 8]]),
            accepted,
            torch.tensor([6, 9, 8, 2]),
            torch.tensor([3, 3, 1, 0]),
            torch.tensor([[7], [7], [7], [-1]]),
        )
        self.assertEqual(
            [row[:n] for row, n in zip(out.tolist(), counts.tolist())],
            [[1, 7], [2, 9], [4], []],
        )
        self.assertEqual(counts.tolist(), [2, 2, 1, 0])
        self.assertEqual(last[:3].tolist(), [7, 9, 4])
        self.assertEqual(accepted.tolist(), [2, 1, 2, 0])

    def test_zero_budget_samples_target(self):
        q = torch.tensor([[[0.0, 1.0], [0.0, 1.0]]])
        n, last = verify(
            torch.tensor([[20.0, -20.0]]),
            torch.zeros(1, 3, dtype=torch.long),
            torch.zeros(1, dtype=torch.long),
            torch.ones(1, 2, dtype=torch.long),
            q,
        )
        self.assertEqual((n.item(), last.item()), (0, 0))


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
