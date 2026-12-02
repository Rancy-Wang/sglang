"""Checkpoint HF reference -> native model math gate with identical latent inputs.

The native branch uses an independent SDPA KV backend to isolate model mapping
and arithmetic. Passing this is not proof of SGLang paged-attention/service parity.
Large reference tensors stay on the experiment host, outside Git.
"""
import argparse
import json
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F


def reference(args):
    # The checkpoint reference uses its own PyTorch operators. Match the old
    # environment, which has no optional Hugging Face Hub kernel replacement.
    sys.modules["kernels"] = None
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, trust_remote_code=True,
                torch_dtype=torch.bfloat16).cuda().eval()
    state = {}
    original = model.initialize_state
    def initialize(*a, **kw):
        value = original(*a, **kw)
        state['initial'] = value.detach().cpu()
        return value
    model.initialize_state = initialize
    model.transformer.prelude[-1].register_forward_hook(
        lambda module, inputs, output: state.update(prelude=output.detach().cpu()))
    model.transformer.core_block[-1].register_forward_hook(
        lambda module, inputs, output: state.setdefault('core', []).append(output.detach().cpu()))
    initial_fixture = torch.load(args.initial_states, map_location='cpu', weights_only=False) if args.initial_states else None
    runs = []
    for question in ['Compute 17 times 23.', 'Explain why there are infinitely many primes.',
                     'Find the sum of the first 20 positive odd integers.']:
        messages = [{'role': 'user', 'content': question}]
        rendered = (tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                    if tokenizer.chat_template else 'Question: ' + question + '\nAnswer:')
        ids = tokenizer.encode(rendered, add_special_tokens=not bool(tokenizer.chat_template))
        current = torch.tensor([ids], device='cuda')
        cache, start, steps = None, 0, []
        for step in range(args.steps):
            state.clear()
            supplied = {}
            if initial_fixture is not None:
                state['initial'] = initial_fixture['runs'][len(runs)]['steps'][step]['initial']
                supplied['input_states'] = state['initial'].cuda()
            output = model(input_ids=current, num_steps=32, use_cache=True,
                past_key_values=cache, cache_position=torch.arange(start, start+current.shape[1], device='cuda'), **supplied)
            cache = output.past_key_values
            logits = output.logits[0, -1].cpu()
            steps.append(dict(state, input_ids=current.cpu(), start=start, logits=logits))
            start += current.shape[1]
            current = logits.argmax().to('cuda').reshape(1, 1)
            print(json.dumps({'prompt': len(runs), 'step': step, 'token': current.item()}), flush=True)
        runs.append({'rendered': rendered, 'input_ids': ids, 'steps': steps})
    torch.save({'model': str(args.model), 'torch': torch.__version__, 'chat_template': tokenizer.chat_template,
                'steps': args.steps, 'runs': runs}, args.reference)


class SDPA(nn.Module):
    def __init__(self, heads, kv_heads, dim):
        super().__init__()
        self.heads, self.kv_heads, self.dim = heads, kv_heads, dim
        self.key = self.value = None

    def forward(self, query, key, value, batch):
        q = query.view(1, -1, self.heads, self.dim).transpose(1, 2)
        k = key.view(1, -1, self.kv_heads, self.dim).transpose(1, 2)
        v = value.view(1, -1, self.kv_heads, self.dim).transpose(1, 2)
        prefill = self.key is None
        self.key = k if prefill else torch.cat((self.key, k), -2)
        self.value = v if prefill else torch.cat((self.value, v), -2)
        assert prefill or q.shape[-2] == 1
        y = F.scaled_dot_product_attention(q, self.key, self.value,
                is_causal=prefill, enable_gqa=self.heads != self.kv_heads)
        return y.transpose(1, 2).reshape(-1, self.heads * self.dim)


def shape_audit(model, args):
    fixture = torch.load(args.reference, map_location="cpu", weights_only=False)
    states = [core.reshape(-1, model.config.hidden_size)[-1]
              for run in fixture["runs"] for step in run["steps"] for core in step["core"]]
    inputs = torch.stack(states).cuda()
    results = []
    def compare(name, function, value):
        expected = function(value)
        for chunk in (1, 9, 32):
            actual = torch.cat([function(part) for part in value.split(chunk)])
            results.append({"operator": name, "chunk": chunk, "rows": len(value),
                            "different_elements": (actual != expected).sum().item(),
                            "max_error": (actual.float()-expected.float()).abs().max().item()})
    for index, block in enumerate(model.layers):
        for name in ("input_layernorm", "post_attention_layernorm",
                     "pre_feedforward_layernorm", "post_feedforward_layernorm"):
            op = getattr(block, name, None)
            if op is not None:
                compare(f"layer{index}.{name}", op, inputs)
        # Keep GEMM diagnostics bounded while spanning all32 core depths.
        value = inputs[:32]
        compare(f"layer{index}.qkv", lambda x: block.self_attn.qkv_proj(x)[0], value)
        compare(f"layer{index}.mlp", block.checkpoint_mlp, value)
    compare("final_norm", model.norm, inputs)
    compare("adapter", lambda x: model.adapter(x)[0], torch.cat((inputs[:32], inputs[:32]), -1))
    report = {"model": str(args.model), "torch": torch.__version__,
              "reference": str(args.reference), "diagnostic_only": True, "components": results,
              "all_exact": all(x["different_elements"] == 0 for x in results)}
    args.output.write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps({"all_exact": report["all_exact"], "different": [r for r in results if r["different_elements"]]}, indent=2))


def native(args):
    from safetensors import safe_open
    from sglang.srt.configs.raven import RavenConfig
    from sglang.srt.models.raven import RavenForCausalLM
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.runtime_context import SpawnRanks, publish
    from sglang.srt.distributed.parallel_state import init_distributed_environment, initialize_model_parallel
    config = RavenConfig(**json.loads((args.model / 'config.json').read_text()))
    publish(ServerArgs(model_path=str(args.model), dtype='bfloat16',
        disable_cuda_graph=True, attention_backend='triton'), role='test',
        ranks=SpawnRanks(world_rank=0, gpu_id=0))
    init_distributed_environment(world_size=1, rank=0, local_rank=0,
        distributed_init_method=f'tcp://127.0.0.1:{args.port}', backend='nccl')
    initialize_model_parallel()
    torch.set_default_dtype(torch.bfloat16)
    with torch.device('cuda'):
        model = RavenForCausalLM(config).eval()
    def weights():
        for path in sorted(args.model.glob('*.safetensors')):
            with safe_open(path, framework='pt', device='cpu') as handle:
                for name in handle.keys():
                    yield name, handle.get_tensor(name)
    loaded = model.load_weights(weights())
    if args.shape_audit:
        return shape_audit(model, args)
    attention = []
    for block in model.layers:
        attn = block.self_attn
        replacements = [SDPA(attn.num_heads, attn.num_kv_heads, attn.head_dim) for _ in attn.attn]
        attn.attn = nn.ModuleList(replacements)
        attention.extend(replacements)
    fixture = torch.load(args.reference, map_location='cpu', weights_only=False)
    assert fixture['model'] == str(args.model)
    results = []
    for run in fixture['runs']:
        for attn in attention:
            attn.key = attn.value = None
        for i, step in enumerate(run['steps']):
            ids = step['input_ids'].flatten().cuda()
            positions = torch.arange(step['start'], step['start'] + len(ids), device='cuda')
            hidden, injected = model.prepare_recurrent(ids, positions, None)
            pre_error = (injected.float() - step['prelude'].flatten(0, 1).cuda().float()).abs().max().item()
            # Checkpoint owns the latent law. Supply the actual nonzero reference
            # state so CUDA RNG launch shapes/torch versions cannot confound math.
            hidden = step['initial'].flatten(0, 1).cuda()
            core_errors = []
            for depth in range(32):
                hidden = model.advance_recurrent(hidden, positions, [(depth, 0, len(ids), None, None)], injected)
                core_errors.append((hidden.float() - step['core'][depth].flatten(0, 1).cuda().float()).abs().max().item())
            logits = model.readout_recurrent(hidden, positions, [(31, 0, len(ids), None, None)])[-1].float()
            expected = step['logits'].cuda().float()
            error = (logits - expected).abs().max().item()
            result = dict(prompt=len(results) // args.steps, step=i, prelude_max_error=pre_error,
                core_max_errors=core_errors, logit_max_error=error,
                expected_token=expected.argmax().item(), native_token=logits.argmax().item())
            result['passed'] = result['expected_token'] == result['native_token'] and error < 1e-3
            results.append(result)
            report = {'model': str(args.model), 'reference_torch': fixture['torch'], 'native_torch': torch.__version__,
                'layout': model.layout, 'weights_loaded': len(loaded), 'attention': 'independent SDPA math oracle, not production paged backend',
                'initial_states': 'actual checkpoint nonzero states supplied identically', 'runs': results,
                'passed': len(results) == sum(len(run['steps']) for run in fixture['runs']) and all(row['passed'] for row in results)}
            args.output.write_text(json.dumps(report, indent=2) + '\n')
            print(json.dumps(result), flush=True)
    assert report['passed'], 'Native model math gate failed; inspect per-depth diagnostics'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--write-reference', action='store_true')
    parser.add_argument('--shape-audit', action='store_true')
    parser.add_argument('--initial-states', type=Path)
    parser.add_argument('--steps', type=int, default=8)
    parser.add_argument('--port', type=int, default=31581)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(731)
    with torch.inference_mode():
        (reference if args.write_reference else native)(args)


if __name__ == '__main__':
    main()
