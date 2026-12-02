"""Compare native latent initialization to an actual Torch2.8 reference process."""

import argparse
import json
import math
from pathlib import Path

import torch


def cases():
    for dtype in (torch.float32, torch.bfloat16):
        for scale in (1., math.sqrt(5280)):
            yield dtype, .008703882797784892, scale
    yield torch.bfloat16, 0., math.sqrt(5280)


def legacy(injected, std, scale):
    value = torch.randn_like(injected)
    if std > 0:
        torch.nn.init.trunc_normal_(value, mean=0., std=std, a=-3 * std, b=3 * std)
        if scale != 1:
            value = value * scale
    else:
        value.zero_()
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--write-reference", action="store_true")
    args = parser.parse_args()
    if args.write_reference:
        if not torch.__version__.startswith("2.8."):
            raise RuntimeError(f"Expected actual Torch2.8, got {torch.__version__}")
        values = []
        for dtype, std, scale in cases():
            torch.manual_seed(17429)
            values.append(legacy(torch.empty((128, 2048), device="cuda", dtype=dtype), std, scale).cpu())
        torch.save({"torch": torch.__version__, "values": values}, args.reference)
        print("Wrote actual Torch2.8 initial states")
        return
    from sglang.srt.models.raven import initialize_recurrent_state
    reference = torch.load(args.reference, map_location="cpu", weights_only=False)
    results = []
    for index, (dtype, std, scale) in enumerate(cases()):
        injected = torch.empty((128, 2048), device="cuda", dtype=dtype)
        torch.manual_seed(17429)
        actual = initialize_recurrent_state(injected, std, scale)
        expected = reference["values"][index].to("cuda")
        assert torch.equal(actual, expected), (index, (actual - expected).abs().max().item())
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            initialize_recurrent_state(injected, std, scale)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = initialize_recurrent_state(injected, std, scale)
        graph.replay()
        first = output.clone()
        graph.replay()
        assert torch.isfinite(output).all()
        if std:
            assert not torch.equal(first, output), "Graph replay froze RNG state"
            normalized = output.float() / (std * scale)
            # BF16 inverse-CDF draws retain the checkpoint's quantized law.
            assert abs(normalized.mean().item()) < .03
            assert .95 < normalized.std().item() < 1.03
        else:
            assert not output.count_nonzero()
        results.append({"dtype": str(dtype), "std": std, "scale": scale,
                        "legacy_bitwise_equal": True, "graph_replay_passed": True,
                        "mean": output.float().mean().item(), "sample_std": output.float().std().item()})
    result = {"reference_torch": reference["torch"], "current_torch": torch.__version__, "cases": results}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
