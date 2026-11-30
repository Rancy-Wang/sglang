"""Freeze all 30 prompts and checkpoint template/token IDs, without generation."""
import argparse
import hashlib
import json
from pathlib import Path
from datasets import load_dataset
from transformers import AutoTokenizer

p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--cache',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
t=AutoTokenizer.from_pretrained(a.model,trust_remote_code=True)
d=load_dataset('math-ai/aime25',split='test',cache_dir=a.cache)
assert len(d)==30
rows=[]
for i,row in enumerate(d):
    prompt=t.apply_chat_template([dict(role='user',content='Question: '+row['problem']+'\nAnswer:')],tokenize=False,add_generation_prompt=True,enable_thinking=True)
    ids=t.encode(prompt,add_special_tokens=False)
    assert len(ids)+32768<=40960 and len(ids)<=4096
    rows.append(dict(id=i,problem=row['problem'],answer=str(row['answer']),prompt=prompt,input_ids=ids))
value=dict(dataset='math-ai/aime25',fingerprint=d._fingerprint,template=t.chat_template,
           eos_token_id=t.eos_token_id,decoding='greedy',max_new_tokens=32768,ignore_eos=False,rows=rows)
encoded=json.dumps(value,ensure_ascii=False,sort_keys=True).encode()
assert not a.output.exists()
a.output.write_bytes(encoded+b'\n')
print(json.dumps(dict(samples=len(rows),sha256=hashlib.sha256(encoded+b'\n').hexdigest(),max_prompt=max(len(x['input_ids']) for x in rows))))
