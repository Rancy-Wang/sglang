"""CPU laws, mixed widths, stored q ownership and optional CUDA Graph replay."""

import sys
from pathlib import Path
import unittest

import torch

sys.path.insert(
    0, str(Path(__file__).resolve().parents[4] / "python/sglang/srt/speculative")
)
from lcs_utils import draw, probabilities, reject_sample, verify_block
from floodgates.sampling import target_nucleus


class Law(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9128)
        torch.set_num_threads(2)

    def test_p(self):
        for width in (17, 257, 49152, 65536, 128256):
            x = torch.randn((2, 4, width)).bfloat16()
            x[0, 0].zero_()
            law = probabilities(x, torch.ones(2, 1, 1), torch.full((2, 1, 1), 0.7))
            torch.testing.assert_close(law, target_nucleus(x), rtol=0, atol=0)

    def test_edges(self):
        for width in (4, 7, 8):
            tokens = torch.arange(width).expand(width, width)
            owners = torch.arange(width, 0, -1)
            q = torch.zeros(width + 1, width - 1, width + 1)
            q[owners] = torch.nn.functional.one_hot(tokens[:, 1:], width + 1).float()
            chosen = torch.arange(1, width + 1).repeat(width, 1)
            chosen.diagonal().fill_(0)
            p = torch.nn.functional.one_hot(chosen, width + 1).float()
            for n in range(1, width + 1):
                counts = torch.full((width,), n)
                out, emitted, rejected = verify_block(
                    p, q, tokens, counts, torch.rand(width, width, 2), owners
                )
                for i in range(width):
                    self.assertEqual(emitted[i].item(), min(i + 1, n))
                    self.assertEqual(rejected[i].item(), i if i < n - 1 else -1)
                    self.assertEqual(
                        out[i, : emitted[i]].tolist(), chosen[i, : emitted[i]].tolist()
                    )

    def test_distribution(self):
        n = 120000
        p = torch.tensor([0.43, 0.01, 0.27, 0.29]).expand(n, -1)
        q = torch.tensor([0.07, 0.68, 0.25, 0]).expand(n, -1)
        proposed = draw(q)
        u = torch.rand(n, 4, 2)
        accept, out = reject_sample(p, q, proposed, u[:, 0, 0], u[:, 0, 1])
        self.assertLess(abs(accept.float().mean().item() - 0.33), 0.006)
        tokens = torch.stack((torch.zeros_like(out), proposed, proposed, proposed), -1)
        verified, _, _ = verify_block(
            p[:, None].expand(-1, 4, -1),
            q[:, None].expand(-1, 3, -1),
            tokens,
            torch.randint(1, 5, (n,)),
            u,
        )
        for x in (out, verified[:, 0]):
            torch.testing.assert_close(
                torch.bincount(x, minlength=4) / n, p[0], atol=0.006, rtol=0
            )

    def test_rejected_support(self):
        p = torch.tensor([[0.0, 1.0, 0.0]])
        q = torch.zeros_like(p)
        ok, y = reject_sample(
            p, q, torch.tensor([1]), torch.tensor([0.0]), torch.rand(1)
        )
        self.assertFalse(ok[0])
        self.assertEqual(y.item(), 1)
        self.assertEqual(
            draw(torch.tensor([[0.1, 0.2, 0.0]]), torch.tensor([0.99999994])).item(), 1
        )


def graph():
    from lcs_sampling import publish_chain
    from sglang.srt.speculative.lcs_utils import probabilities as runtime_law

    device = "cuda"
    torch.manual_seed(841)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        chain = torch.rand(8, 8, 257, device=device)
        dest = torch.zeros(8, 7, 257, device=device)
        rows = torch.tensor([3, 2, 1], device=device)
        active = torch.tensor([True, False, True], device=device)
        widths = torch.tensor([4, 3, 2], device=device)
        x = torch.randn(32, 49152, device=device)
        t = torch.ones(32, 1, device=device)
        top = t * 0.7
        p = runtime_law(x, t, top)

        def body():
            publish_chain(chain, dest, rows, widths, active, 8)
            q = runtime_law(x, t, top, draft=True)
            return draw(q), q

        body()
        cap = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cap, stream=stream):
            result, q = body()
        cap.replay()
        a = result.clone()
        cap.replay()
        assert not torch.equal(a, result)
        assert (q.gather(1, result[:, None]) > 0).all()
        torch.testing.assert_close(q.sum(-1), t.flatten())
        torch.testing.assert_close(p, target_nucleus(x), atol=0, rtol=0)
        expect = torch.zeros_like(dest)
        expect[3, :3] = chain[3, 1:4]
        expect[1, 0] = chain[1, 1]
        torch.testing.assert_close(dest, expect)
        print("Graph replay, bank ownership and top-p OK", flush=True)


if __name__ == "__main__":
    if "--cuda" in sys.argv:
        graph()
    else:
        unittest.main()
