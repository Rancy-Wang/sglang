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


def position_cases(initialize):
    results = []
    for dtype, std, scale in cases():
        shape = (512, 2048)
        injected = torch.empty(shape, device="cuda", dtype=dtype)
        positions = torch.arange(shape[0], device="cuda", dtype=torch.int64) + 31
        tokens = (positions * 319 + 7) % 65536

        def run(x=injected, pos=positions, ids=tokens, seed=17429):
            return initialize(x, std, scale, positions=pos, tokens=ids, seed=seed)

        expected = run()
        order = torch.randperm(shape[0], device="cuda")
        assert torch.equal(run(injected[order], positions[order], tokens[order]), expected[order])
        chunks = [run(injected[i:i+37], positions[i:i+37], tokens[i:i+37])
                  for i in range(0, shape[0], 37)]
        assert torch.equal(torch.cat(chunks), expected)
        padded = run(torch.empty((shape[0]+11, shape[1]), device="cuda", dtype=dtype),
                     torch.cat((positions, positions[:11])), torch.cat((tokens, tokens[:11])))
        assert torch.equal(padded[:shape[0]], expected)
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            run()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = run()
        graph.replay()
        assert torch.equal(output, expected)
        positions.add_(1000)
        graph.replay()
        assert torch.equal(output, run())
        if std:
            assert not torch.equal(output, expected)
            assert not torch.equal(run(seed=17430), output)
            assert not torch.equal(run(ids=tokens+1), output)
            torch.manual_seed(17429)
            old = initialize(injected, std, scale).float() / (std * scale)
            new = output.float() / (std * scale)
            # Compare the actual quantized inverse-CDF law, not an ideal normal.
            bins = torch.linspace(-3.1, 3.1, 513, device="cuda")
            def cdf(value):
                counts = torch.bincount(torch.bucketize(value.flatten(), bins), minlength=514)
                return counts.cumsum(0).double() / value.numel()
            distance = (cdf(new)-cdf(old)).abs().max().item()
            assert distance < .003, (dtype, scale, distance)
            assert abs(new.mean().item()-old.mean().item()) < .005
            assert abs(new.std().item()-old.std().item()) < .005
            assert torch.isfinite(output).all()
        else:
            distance = 0.
            assert not output.count_nonzero()
        results.append({"dtype": str(dtype), "std": std, "scale": scale,
                        "samples": expected.numel(), "empirical_cdf_distance": distance,
                        "reorder_chunk_padding_graph_exact": True,
                        "seed_position_token_separation": bool(std)})
    return results


def norm_shape_diagnostics():
    from sglang.srt.models.raven import CheckpointRMSNorm
    results = []
    for width in (2048, 5280):
        norm = CheckpointRMSNorm(width, 1e-5).cuda().bfloat16()
        norm.weight.data.uniform_(.5, 1.5)
        x = torch.randn((512, width), device="cuda", dtype=torch.bfloat16)
        full = norm(x)
        full_mean = x.float().pow(2).mean(-1, keepdim=True)
        for chunk in (1, 2, 4, 8, 9, 18, 36, 72, 128):
            split = torch.cat([norm(v) for v in x.split(chunk)])
            means = torch.cat([v.float().pow(2).mean(-1, keepdim=True) for v in x.split(chunk)])
            results.append({"width": width, "chunk": chunk,
                            "bf16_different_elements": (full != split).sum().item(),
                            "mean_different_rows": (full_mean != means).sum().item(),
                            "max_error": (full.float()-split.float()).abs().max().item()})
    return results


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
    result = {"reference_torch": reference["torch"], "current_torch": torch.__version__, "cases": results, "position_cases": position_cases(initialize_recurrent_state), "norm_shape_diagnostics": norm_shape_diagnostics()}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
