import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from engine import Bank, Engine, load_prompts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--inputs', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--prompts', type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(731)
    torch.cuda.manual_seed_all(731)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    prompts = load_prompts(tokenizer, args.inputs, args.prompts)
    model = AutoModelForCausalLM.from_pretrained(args.model, trust_remote_code=True,
                torch_dtype=torch.bfloat16).to('cuda').eval()
    engine = Engine(model)
    result = {'model': args.model, 'host': socket.gethostname(), 'python': sys.executable,
              'git_sha': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
              'versions': {k: importlib.metadata.version(k) for k in ('torch', 'transformers')},
              'config': model.config.to_dict(), 'chat_template': tokenizer.chat_template,
              'source_hashes': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in Path(args.model).glob('*.py')},
              'dtype': 'bfloat16', 'R': 32, 'seed': 731,
              'initialization': 'native truncated-normal; RNG replay before each paired forward',
              'stop': 'fixed 64 predictions, EOS observed and recorded, not truncated for numerical gate',
              'runs': []}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for prompt in prompts:
            native_cache = None
            custom_cache = Bank()
            native_ids = torch.tensor([prompt['input_ids']], device='cuda')
            custom_ids = native_ids.clone()
            start = 0
            run = dict(prompt=prompt, native_tokens=[], custom_tokens=[], max_logit_diff=0.0, steps=[])
            before = time.perf_counter()
            for i in range(64):
                cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
                native = model(input_ids=native_ids, num_steps=32, use_cache=True,
                    past_key_values=native_cache,
                    cache_position=torch.arange(start, start+native_ids.shape[1], device='cuda'))
                native_cache = native.past_key_values
                torch.set_rng_state(cpu_rng)
                torch.cuda.set_rng_state(cuda_rng)
                custom = engine.forward(custom_ids, custom_cache, start)
                diff = float((native.logits[:, -1].float()-custom[:, -1]).abs().max())
                nt, ct = int(native.logits[0, -1].argmax()), int(custom[0, -1].argmax())
                run['native_tokens'].append(nt)
                run['custom_tokens'].append(ct)
                run['max_logit_diff'] = max(run['max_logit_diff'], diff)
                run['steps'].append({'i': i, 'max_logit_diff': diff, 'native': nt, 'custom': ct})
                start += native_ids.shape[1]
                native_ids = torch.tensor([[nt]], device='cuda')
                custom_ids = torch.tensor([[ct]], device='cuda')
                if i % 8 == 0:
                    print(json.dumps({'prompt': prompt['id'], 'step': i, 'diff': diff, 'match': nt == ct}), flush=True)
            run['matches'] = sum(a == b for a,b in zip(run['native_tokens'], run['custom_tokens']))
            run['seconds'] = time.perf_counter()-before
            run['passed'] = run['matches'] == 64 and run['max_logit_diff'] < 1e-3
            result['runs'].append(run)
            result['passed'] = len(result['runs']) == len(prompts) and all(x['passed'] for x in result['runs'])
            out.write_text(json.dumps(result, indent=2))
            print(json.dumps({'prompt': prompt['id'], 'passed': run['passed'], 'matches': run['matches'], 'max_diff': run['max_logit_diff']}), flush=True)
            del native_cache, custom_cache, native, custom
    assert result['passed'], 'Forward gate failed: downstream experiments prohibited'


if __name__ == '__main__':
    main()
