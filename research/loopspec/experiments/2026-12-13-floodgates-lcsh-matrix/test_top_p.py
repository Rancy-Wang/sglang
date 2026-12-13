"""Compare actual target filtering with the PyTorch service AR sampler on CPU."""

from types import SimpleNamespace
from unittest.mock import patch

import torch
from sglang.srt import runtime_context
from sglang.srt.layers.sampler import top_k_top_p_min_p_sampling_from_probs_torch
from sglang.srt.speculative import dflash_utils
from sglang.srt.speculative.floodgates.sampling import target_nucleus
from sglang.srt.speculative.lcs_utils import probabilities
from sglang.srt.speculative.loopspec.sampling import batch_probabilities


def compare(logits):
    n, v = logits.shape
    probs = logits.float().softmax(-1)
    t = torch.full((n,), 0.7)
    _, sorted_weights, idx, _ = top_k_top_p_min_p_sampling_from_probs_torch(
        probs,
        torch.full((n,), 1 << 30),
        t,
        torch.zeros(n),
        False,
        None,
        torch.arange(n),
        return_filtered_probs=True,
    )
    sorted_weights /= sorted_weights.sum(-1, keepdim=True)
    expected = torch.zeros_like(probs).scatter_(-1, idx.long(), sorted_weights)
    info = SimpleNamespace(
        temperatures=torch.ones(n // 8, 1),
        top_ps=t[::8],
        need_top_k_sampling=False,
        need_top_p_sampling=True,
    )
    runtime = SimpleNamespace(kernel=SimpleNamespace(sampling_backend="pytorch"))
    params = SimpleNamespace(temperature=1.0, top_k=1 << 30, top_p=0.7, min_p=0.0)
    with (
        patch.object(runtime_context, "get_exec", return_value=runtime),
        patch.object(dflash_utils, "get_exec", return_value=runtime),
        patch.object(
            dflash_utils,
            "top_p_renorm_prob",
            side_effect=AssertionError("wrong backend"),
        ),
    ):
        actual = dict(
            floodgates=target_nucleus(logits),
            loopspec=batch_probabilities(logits, [params] * n),
            lcs=probabilities(logits, torch.ones((n, 1)), t[:, None]),
            dflash2=dflash_utils.build_speculative_verify_target_probs(
                next_token_logits=logits,
                sampling_info=info,
                draft_token_num=8,
                bs=n // 8,
            ).reshape_as(expected),
        )
    for name, got in actual.items():
        torch.testing.assert_close(
            got, expected, atol=0, rtol=0, msg=lambda s: name + " " + s
        )
    print("All target laws equal AR", n, v, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.manual_seed(102)
    compare(torch.zeros(8, 5))
    for v in (257, 49152, 65536, 128256):
        compare(torch.randn(16, v).bfloat16())
