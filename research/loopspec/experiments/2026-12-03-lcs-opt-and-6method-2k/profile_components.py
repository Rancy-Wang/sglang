"""Diagnostic native-BF16 GEMM and actual-checkpoint Markov CUDA-graph timings.

No production method is replaced. GEMM rotates >=64 MiB of weights to avoid
calling a tiny L2-resident matrix a model-layer measurement. Markov intentionally
measures the resident draft head, including seven dependent greedy selections.
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys


def measure(call, units=1):
    for _ in range(3):
        call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(4):
            call()
    samples = []
    for _ in range(3):
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        for _ in range(10):
            graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / (40 * units))
    return dict(ms=statistics.median(samples), samples_ms=samples)


def emit(stream, **row):
    stream.write(json.dumps(row) + "\n")
    stream.flush()
    print(json.dumps(row), flush=True)


def gemm(kind, batches, stream):
    hidden, intermediate, qkv, vocab = {
        "ouro": (2048, 5632, 6144, 49152),
        "raven": (2048, 8192, 3072, 128256),
        "huginn": (5280, 17920, 15840, 65536),
    }[kind]
    for name, inputs, outputs in (("qkv", hidden, qkv), ("o_proj", hidden, hidden),
                                 ("gate_up", hidden, 2*intermediate),
                                 ("down", intermediate, hidden), ("lm_head", hidden, vocab)):
        ring_size = max(1, (64*1024**2 + 2*inputs*outputs - 1) // (2*inputs*outputs))
        weights = [torch.randn((outputs, inputs), device="cuda", dtype=torch.bfloat16) for _ in range(ring_size)]
        for batch in batches:
            for multiplier in (1, 4, 5, 8, 9):
                rows = batch * multiplier
                x = torch.randn((rows, inputs), device="cuda", dtype=torch.bfloat16)
                out = torch.empty((rows, outputs), device="cuda", dtype=torch.bfloat16)

                def call():
                    for weight in weights:
                        torch.mm(x, weight.T, out=out)

                emit(stream, model=kind, component="gemm", operation=name, B=batch,
                     row_multiplier=multiplier, rows=rows, inputs=inputs, outputs=outputs,
                     weight_ring_size=ring_size, weight_ring_bytes=ring_size*2*inputs*outputs,
                     **measure(call, ring_size))
        del weights, x, out
        gc.collect()
        torch.cuda.empty_cache()


def markov(kind, batches, stream):
    from sglang.srt.models.dspark import GatedMarkovHead
    from sglang.kernels.ops.speculative.dspark.markov_sample import MarkovSampleStep
    root = Path("/homes/ruoxi07/experiments")
    path = (root / "ouro-hybrid-dflash-20261202/checkpoints/B3b_DSparkMarkov/checkpoint.pt" if kind == "ouro"
            else root / f"three-models-6methods-20261202/checkpoints/dflash_{kind}/checkpoint.pt")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint["dspark_markov"] if kind == "ouro" else {
        k.removeprefix("markov."): v for k, v in checkpoint["state_dict"].items() if k.startswith("markov.")}
    vocab, rank = state["markov_w1.weight"].shape
    hidden = state["gate_proj.weight"].shape[1] - rank
    head = GatedMarkovHead(vocab_size=vocab, markov_rank=rank, hidden_size=hidden).cuda().bfloat16().eval()
    head.load_state_dict(state, strict=True)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    del checkpoint, state
    for batch in batches:
        tokens = torch.randint(vocab, (batch,), device="cuda")
        features = torch.randn((batch, 7, hidden), device="cuda", dtype=torch.bfloat16)
        logits = torch.randn((batch, 7, vocab), device="cuda", dtype=torch.bfloat16)
        temperatures = torch.zeros(batch, device="cuda", dtype=torch.float32)
        offset = torch.zeros((), device="cuda", dtype=torch.int64)

        def bias_reusing_embedding(previous, feature):
            embedding = head.get_prev_embeddings(previous)
            gate = torch.sigmoid(head.gate_proj(torch.cat((feature, embedding), -1)))
            return head.project_bias(gate * embedding)

        def select(scores, bias, step=0):
            return MarkovSampleStep.execute(base_logits=scores, bias=bias,
                temperatures=temperatures, key=0, offset=offset, step=step,
                step_dtype=torch.bfloat16, has_sampled_rows=False)

        def block(reuse=False, fused=False):
            previous = tokens
            generated = []
            for step in range(7):
                bias = (bias_reusing_embedding(previous, features[:, step]) if reuse else
                        head.step_bias(previous, hidden_states=features[:, step], state=None)[0])
                previous = select(logits[:, step], bias, step) if fused else (logits[:, step] + bias).argmax(-1)
                generated.append(previous)
            return torch.stack(generated, 1)

        reference = block()
        assert torch.equal(reference, block(True, False)), "Embedding reuse changed tokens"
        assert torch.equal(reference, block(True, True)), "Fused selection changed tokens"
        embedding = head.get_prev_embeddings(tokens)
        bias = head.step_bias(tokens, hidden_states=features[:, 0], state=None)[0]
        assert torch.equal(bias, bias_reusing_embedding(tokens, features[:, 0]))
        # A full-vocabulary tie must choose the smallest index as torch.argmax does.
        zeros = torch.zeros_like(logits[:, 0])
        assert torch.equal(select(zeros, zeros), torch.zeros_like(tokens))
        operations = {
            "embedding_lookup": lambda: head.get_prev_embeddings(tokens),
            "gate_with_existing_embedding": lambda: torch.sigmoid(head.gate_proj(torch.cat((features[:, 0], embedding), -1))),
            "bias_projection": lambda: head.project_bias(embedding),
            "add_argmax": lambda: (logits[:, 0]+bias).argmax(-1),
            "MarkovSampleStep": lambda: select(logits[:, 0], bias),
            "seven_steps_current": block,
            "seven_steps_reuse_embedding": lambda: block(True, False),
            "seven_steps_reuse_and_fused_select": lambda: block(True, True),
        }
        for name, call in operations.items():
            emit(stream, model=kind, component="markov", operation=name, B=batch,
                 vocab=vocab, rank=rank, hidden=hidden, checkpoint=str(path), checkpoint_sha256=digest,
                 exact_tokens=True, exact_bias=True, smallest_index_tie=True,
                 cache_policy="resident head, synthetic hidden/logits, seven unknown draft positions",
                 **measure(call))
    del head
    gc.collect()
    torch.cuda.empty_cache()


def main():
    global torch
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--models", nargs="+", default=["ouro", "raven", "huginn"])
    p.add_argument("--components", nargs="+", choices=("gemm", "markov"), default=["gemm", "markov"])
    p.add_argument("--batches", nargs="+", type=int)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    snapshot = subprocess.check_output(["nvidia-smi", "-i", os.environ["CUDA_VISIBLE_DEVICES"],
        "--query-gpu=uuid,name,memory.used", "--format=csv,noheader,nounits"], text=True)
    if any(int(row.split(",")[-1]) for row in snapshot.strip().splitlines()):
        raise RuntimeError(snapshot)
    import torch
    torch.manual_seed(20261203)
    (args.output / "provenance.json").write_text(json.dumps(dict(command=sys.argv, python=sys.executable,
        torch=torch.__version__, cuda=torch.version.cuda, gpu=snapshot,
        sha=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()), indent=2))
    with torch.inference_mode(), (args.output / "results.jsonl").open("w") as stream:
        for kind in args.models:
            batches = args.batches or ([1, 4] if kind == "huginn" else [1, 16])
            for component in args.components:
                (gemm if component == "gemm" else markov)(kind, batches, stream)


if __name__ == "__main__":
    main()
