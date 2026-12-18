"""CPU selector oracle. Run --checkpoint in the SGLang environment, --cuda on an idle GPU."""

import argparse
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(
    0, str(Path(__file__).resolve().parents[4] / "python/sglang/srt/speculative")
)
from lcs_utils import (
    probabilities,
    selector_tail,
    strict_hybrid_head,
    validate_dflash2_config,
    verify_block,
)


class FakeSelector:
    """One forced token (7) is outside all candidate lists. It must choose 3 next."""

    def build_lattice(
        self, *, candidate_ids, unary_logits, hidden_states, anchor_token_ids
    ):
        prev = torch.cat(
            (anchor_token_ids[:, None, None].expand(-1, 1, 2), candidate_ids[:, :-1]), 1
        )
        return torch.stack(
            (torch.zeros_like(prev), torch.where(prev == 7, 2.0, -2.0)), dim=-1
        )

    def sample_path(
        self, *, candidate_ids, scores, uniforms, temperatures, greedy_mask
    ):
        paths = []
        q = []
        b = torch.arange(len(scores))
        index = torch.zeros_like(b)
        for j in range(scores.shape[1]):
            values = scores[b, j, index]
            p = torch.softmax(values / temperatures[:, None], -1)
            index = torch.where(
                greedy_mask, values.argmax(-1), (uniforms[:, j] >= p[:, 0]).long()
            )
            paths.append(candidate_ids[b, j, index])
            q.append(p)
        return torch.stack(paths, 1), torch.stack(q, 1)


class GreedyHeadTest(unittest.TestCase):
    def test_only_one_matching_branch_survives(self):
        # Wrong root, wrong base, exact archived chain, shorter current
        # branch with the same root, zero-length stale archive, full handoff.
        for width in (7, 8):
            count = torch.tensor([1, 2, 3, 1, 2, width])
            root = torch.full_like(count, 9)
            columns = torch.arange(width)

            def branch(base, roots, lengths, value, count=count, width=width):
                ids = torch.full((len(count), width), value)
                ids[:, 0] = torch.tensor(roots)
                features = torch.full((*ids.shape, 2), float(value))
                return (base, torch.tensor(lengths), ids, features, ids.bool())

            live = branch(count, [2, 2, 2, 9, 2, 9], [4, 4, 4, 2, 3, 4], 17)
            saved = branch(
                torch.tensor([1, 1, 3, 1, 2, 2]),
                [2, 9, 9, 9, 9, 9],
                [4, 4, 3, 4, 0, 4],
                23,
            )
            saved[4][2, 1] = False
            for inject in (True, False):
                ids, sizes, features, valid = strict_hybrid_head(
                    count, root, columns, (saved, live), inject
                )
                self.assertEqual(sizes.tolist(), [1, 1, 3, 2, 1, 4])
                self.assertEqual(
                    ids[:, :4].tolist(),
                    [
                        [9, 0, 0, 0],
                        [9, 0, 0, 0],
                        [9, 23, 23, 0],
                        [9, 17, 0, 0],
                        [9, 0, 0, 0],
                        [9, 17, 17, 17],
                    ],
                )
                self.assertFalse(ids[:, 4:].any())
                self.assertEqual(
                    valid.sum(1).tolist(), [0, 0, 1, 1, 0, 3] if inject else [0] * 6
                )
                self.assertFalse(features[~valid].any())
                if inject:
                    self.assertEqual(
                        features[valid][:, 0].tolist(), [23, 17, 17, 17, 17]
                    )

    def test_rejection_unlocks_entire_selector(self):
        ids = torch.tensor([[7, 7, 7, 7, 7, 7, 7, 7]])
        one = torch.tensor([1])
        branch = (one, one * 4, ids, torch.ones(1, 8, 2), ids.bool())
        tokens, width, _, valid = strict_hybrid_head(
            one, one * 4, torch.arange(8), (branch,), True
        )
        self.assertEqual(width.item(), 1)
        self.assertFalse(valid.any())
        model = SimpleNamespace(
            candidate_selector=FakeSelector(),
            compute_candidates=lambda x: (
                torch.tensor([2, 3]).expand(len(x), -1),
                torch.zeros(len(x), 2),
            ),
        )
        out, _ = selector_tail(
            model,
            torch.zeros(1, 7, 4),
            tokens,
            width,
            torch.zeros(1, 7),
            torch.zeros(1),
            None,
        )
        self.assertEqual(out.tolist(), [[4, 2, 2, 2, 2, 2, 2, 2]])


def cpu():
    model = SimpleNamespace(
        candidate_selector=FakeSelector(),
        compute_candidates=lambda x: (
            torch.tensor([2, 3]).expand(len(x), -1),
            torch.zeros(len(x), 2),
        ),
    )
    original = torch.tensor([[4, 7, 1, 1], [1, 1, 1, 1]])
    head = torch.tensor([2, 1])
    q = torch.zeros(2, 3, 8)
    q[0, 0, 7] = 1.0
    for sampling in [True, False]:
        t = torch.ones(2) if sampling else torch.zeros(2)
        out, law = selector_tail(
            model,
            torch.zeros(2, 3, 4),
            original,
            head,
            torch.full((2, 3), 0.5),
            t,
            q if sampling else None,
        )
        assert out.tolist() == [[4, 7, 3, 2], [1, 2, 2, 2]]
        if sampling:
            assert (
                torch.equal(law[0, 0], q[0, 0])
                and law[0, 1, 3] > 0.87
                and law[1, 0, 2] > 0.87
            )
            torch.testing.assert_close(law.sum(-1), torch.ones(2, 3))
            # target has disjoint support at edge 1. Never accept the later suffix.
            p = probabilities(
                torch.eye(8)[[7, 5, 3, 2]].mul(20)[None],
                torch.ones(1, 1, 1),
                torch.full((1, 1, 1), 0.7),
            )
            emitted, n, rejected = verify_block(
                p, law[:1], out[:1], torch.tensor([4]), torch.full((1, 4, 2), 0.5)
            )
            assert (
                n.item() == 2
                and rejected.item() == 1
                and emitted[0, :2].tolist() == [7, 5]
            )
    # Reserve seven target positions while retaining the full eight-slot
    # lattice. Both greedy and sampling must agree on every retained slot.
    wide = torch.nn.functional.pad(original, (0, 4))
    wide_q = torch.nn.functional.pad(q, (0, 0, 0, 4))
    for sampling in [True, False]:
        t = torch.ones(2) if sampling else torch.zeros(2)

        def run(width, t=t, sampling=sampling):
            return selector_tail(
                model,
                torch.zeros(2, 7, 4),
                wide[:, :width],
                head,
                torch.full((2, 7), 0.5),
                t,
                wide_q[:, : width - 1] if sampling else None,
            )

        full, law = run(8)
        short, prefix = run(7)
        torch.testing.assert_close(short, full[:, :7])
        if sampling:
            torch.testing.assert_close(prefix, law[:, :6])
            torch.testing.assert_close(prefix.sum(-1), torch.ones(2, 6))
        else:
            assert prefix is None
    print(
        "head, conditional q, greedy, prefix, residual and rejected suffix OK",
        flush=True,
    )


def checkpoint(path):
    from safetensors.torch import load_file
    from sglang.srt.models.dflash import CandidateSelector, DFlashGroupedConv
    from transformers import Qwen3Config

    cfg = Qwen3Config(**json.loads((path / "config.json").read_text()))
    validate_dflash2_config(
        cfg, SimpleNamespace(hidden_size=2048, vocab_size=49152, num_hidden_layers=48)
    )
    state = load_file(str(path / "model.safetensors"), device="cpu")

    def sub(prefix):
        return {
            k.removeprefix(prefix): w for k, w in state.items() if k.startswith(prefix)
        }

    sel = CandidateSelector(
        hidden_size=2048, vocab_size=49152, state_rank=256, top_k=16
    )
    sel.load_state_dict(sub("candidate_selector."), strict=True)
    for layer in range(5):
        for scope in ("attention_conv", "mlp_conv"):
            conv = DFlashGroupedConv(2048, 8, 2, 16)
            conv.load_state_dict(sub(f"layers.{layer}.{scope}."), strict=True)
            x = torch.randn(16, 2048)
            y, coef = conv.prepare(x)
            z = conv.finish(y, coef)
            x[:8].add_(100)
            y2, coef2 = conv.prepare(x)
            torch.testing.assert_close(z[8:], conv.finish(y2, coef2)[8:])
    ids = torch.arange(16).repeat(14, 1)
    model = SimpleNamespace(
        candidate_selector=sel,
        compute_candidates=lambda x: (ids, torch.zeros_like(ids, dtype=torch.float32)),
    )
    h = torch.randn(2, 7, 2048)
    tokens = torch.tensor([[4, 999, 888, 7, 0, 0, 0, 0], [2, 0, 0, 0, 0, 0, 0, 0]])
    q = torch.zeros(2, 7, cfg.vocab_size)
    q[0, 0, 999] = 1
    q[0, 1, 888] = 1
    for temp in [0.0, 1.0]:
        out, law = selector_tail(
            model,
            h,
            tokens,
            torch.tensor([3, 1]),
            torch.rand(2, 7),
            torch.full((2,), temp),
            q,
        )
        assert torch.equal(out[0, :3], tokens[0, :3])
        torch.testing.assert_close(law.sum(-1), torch.ones(2, 7))
        for b, start in enumerate([2, 0]):
            for j in range(start, 7):
                a = sel.predecessor_codebook[out[b, j]]
                scores = (a * sel.hidden_projection(h[b, j])) @ sel.successor_codebook[
                    :16
                ].T
                if temp:
                    torch.testing.assert_close(
                        law[b, j, :16], scores.softmax(-1), atol=1e-5, rtol=1e-4
                    )
                else:
                    assert out[b, j + 1] == scores.argmax()
    print("real 10 convolutions and 16-way conditional selector OK", flush=True)


def cuda_window():
    from sglang.srt.layers.attention.lcs_v2 import PagedMQAttention

    with torch.device("cuda"):
        # Small synthetic tensors for the standalone attention unit test.
        # No generation, model input, or additional benchmark dataset.
        window = 64
        for length in (1, window - 1, window, window + 9, 2 * window):
            width = 8
            q = torch.randn(1, width, 1, 128, dtype=torch.bfloat16)
            k = torch.randn(length, 1, 128, dtype=q.dtype)
            v = torch.randn_like(k)
            tail = torch.randn_like(q)
            mask = torch.zeros(1, width, 2 * width, dtype=torch.bool)
            mask[:, :, :width] = True
            att = PagedMQAttention(
                1, width, 1, 128, length, "cuda", sliding_window=window
            )
            out = torch.empty_like(q)
            table = torch.arange(length).flip(0)[None].contiguous()
            args = (
                q,
                k,
                v,
                table,
                torch.tensor([0]),
                torch.arange(length)[None],
                torch.tensor([length]),
                tail,
                tail,
                tail,
                tail,
                mask,
                out,
            )
            att(*args)
            for j in range(width):
                ix = table[0, max(0, length + j - window + 1) :]
                kk = torch.cat((k[ix, 0], tail[0, :, 0])).float()
                vv = torch.cat((v[ix, 0], tail[0, :, 0])).float()
                expected = ((kk @ q[0, j, 0].float()) / (128**0.5)).softmax(0) @ vv
                torch.testing.assert_close(
                    out[0, j, 0].float(), expected, atol=0.008, rtol=0.03
                )
    print("GPU window boundary oracle OK", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(19)
    torch.set_num_threads(2)
    cpu()
    if args.checkpoint:
        checkpoint(args.checkpoint)
    if args.cuda:
        cuda_window()
