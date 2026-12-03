"""Full-dataset, content-separated DFlash token cache; no GPU imports or row cap."""
import argparse
from collections import Counter, deque
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import re
import unicodedata

import numpy as np
from transformers import PreTrainedTokenizerFast

EXPECTED_ROWS = 1420909
EXPECTED_SHA = '0aa633c56ccbe3262c33d4c864443bdf83eb405ecaf5b1bdd4eab573b9436771'
MODELS = {'raven':'Raven-Llama-3.2','huginn':'Huginn-3.5B','inkling':'Inkling-2-Mini','ouro':'Ouro-2.6B-Thinking'}
MASKS = {'raven':128002,'huginn':65516,'inkling':200007}
FIX_HASH = {'ouro':'47df8be5bd52db10f68483980e22019a989fe32a9d260bc726e05ef790c0ec40',
            'raven':'0d0aa5c01f31e75a7eb9b3a452cbdc1a56cee82b2493a7434a9f7520931a2f23',
            'huginn':'7965fb761fb145599d382e98f928be435a9ce87409db632df389d38af3e1f18a',
            'inkling':'2fa4c9126e0c3791e25fa0a79717a63ca4c75ca59e63bc2ed2782fceb4e57c95'}


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def normalized(text):
    return re.sub(r'\s+',' ',unicodedata.normalize('NFKC',text)).strip()


def messages(row):
    return [{'role':{'human':'user','gpt':'assistant'}.get(m.get('role',m.get('from')),m.get('role',m.get('from'))),
             'content':m.get('content',m.get('value',''))} for m in row['conversations']]


def content_hash(row):
    value=[(m['role'],normalized(m['content'])) for m in messages(row)]
    return hashlib.sha256(json.dumps(value,ensure_ascii=False).encode()).hexdigest()


def init_worker(settings):
    global SETTINGS,TOKENIZER
    SETTINGS=settings
    os.environ['TOKENIZERS_PARALLELISM']='false'
    TOKENIZER=PreTrainedTokenizerFast.from_pretrained(settings['model'])


def encode_row(item):
    line_index,line=item
    row=json.loads(line)
    key=content_hash(row)
    if row.get('id') in SETTINGS['heldout_ids'] or key in SETTINGS['heldout_hashes']:
        return line_index,'heldout',None,None,key
    msgs=messages(row)
    plain=normalized(' '.join(m['content'] for m in msgs))
    if any(anchor in plain for anchor in SETTINGS['text_anchors']):
        return line_index,'fixture_text',None,None,key
    kind=SETTINGS['kind']
    if kind=='raven':
        # Checkpoint has no template: use an explicitly recorded Llama3 chat
        # serialization, with the released tokenizer's existing special tokens.
        text=TOKENIZER.bos_token+''.join('<|start_header_id|>'+m['role']+'<|end_header_id|>\n\n'+m['content']+'<|eot_id|>' for m in msgs)
        header='<|start_header_id|>assistant<|end_header_id|>\n\n';end='<|eot_id|>'
    else:
        text=TOKENIZER.apply_chat_template(msgs,tokenize=False,add_generation_prompt=False,reasoning_effort=0.0)
        header='<|begin_header|>Huginn<|end_header|>\n\n';end='<|end_turn|>'
    if kind=='inkling':
        enc=TOKENIZER.apply_chat_template(msgs,tokenize=True,return_dict=True,
                return_assistant_tokens_mask=True,add_generation_prompt=False,reasoning_effort=0.0)
        ids=enc['input_ids'];mask=enc['assistant_masks']
    else:
        enc=TOKENIZER(text,add_special_tokens=False,return_offsets_mapping=True)
        ids=enc['input_ids'];mask=[0]*len(ids)
        spans=[(m.start(1),m.end(1)) for m in re.finditer(re.escape(header)+'(.*?'+re.escape(end)+')',text,re.S)]
        for i,(start,stop) in enumerate(enc['offset_mapping']):
            mask[i]=int(stop>start and any(start>=a and stop<=b for a,b in spans))
    # A fixture occurring anywhere in a source conversation necessarily
    # contains its interior token anchor; check BEFORE training truncation.
    by_first=SETTINGS['token_anchors']
    for i,t in enumerate(ids):
        for anchor in by_first.get(t,[]):
            if ids[i:i+len(anchor)]==anchor:
                return line_index,'fixture_tokens',None,None,key
    if MASKS[kind] in ids:
        return line_index,'mask_token_conflict',None,None,key
    ids=ids[:SETTINGS['max_length']];mask=mask[:len(ids)]
    if sum(mask)<32 or sum(mask[:max(len(ids)-15,0)])<2:
        return line_index,'insufficient_assistant_tokens',None,None,key
    split='val' if int(key[:16],16)%1024==0 else 'train'
    return line_index,split,np.asarray(ids,dtype=np.uint32),np.asarray(mask,dtype=np.uint8),key


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,required=True);p.add_argument('--heldout-source',type=Path,required=True)
    p.add_argument('--models',type=Path,required=True);p.add_argument('--fixtures',type=Path,required=True)
    p.add_argument('--inkling-fixture',type=Path,required=True);p.add_argument('--kind',choices=['raven','huginn','inkling'],required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--workers',type=int,default=16)
    p.add_argument('--max-length',type=int,default=3072)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    source_hash=sha(a.source)
    assert source_hash==EXPECTED_SHA,(source_hash,EXPECTED_SHA)
    with a.heldout_source.open() as f:tail=[json.loads(s) for s in deque(f,maxlen=512)]
    heldout_ids={r['id'] for r in tail};heldout_hashes={content_hash(r) for r in tail}
    text_anchors=[];token_anchors={};fixture_manifest={}
    for kind,name in MODELS.items():
        path=a.inkling_fixture if kind=='inkling' else a.fixtures/(kind+'-reference-fixture.json')
        digest=sha(path);assert digest==FIX_HASH[kind]
        obj=json.loads(path.read_text())
        sequences=obj['prompts_2k'] if kind=='inkling' else [seq for group in obj['input_ids'].values() for seq in group]
        tok=PreTrainedTokenizerFast.from_pretrained(str(a.models/name))
        for seq in sequences:
            middle=len(seq)//2
            anchor=seq[middle:middle+min(64,len(seq)//4)]
            if kind==a.kind:token_anchors.setdefault(anchor[0],[]).append(anchor)
            text=normalized(tok.decode(anchor,skip_special_tokens=True))
            if len(text)>=64:text_anchors.append(text)
        fixture_manifest[kind]={'path':str(path),'sha256':digest,'sequences':len(sequences)}
    model=a.models/MODELS[a.kind]
    tok=PreTrainedTokenizerFast.from_pretrained(str(model))
    assert MASKS[a.kind]<len(tok) and MASKS[a.kind] in tok.get_added_vocab().values()
    settings={'model':str(model),'kind':a.kind,'max_length':a.max_length,
              'heldout_ids':heldout_ids,'heldout_hashes':heldout_hashes,
              'text_anchors':sorted(set(text_anchors)),'token_anchors':token_anchors}
    a.output.mkdir(parents=True)
    outputs={};indexes={'train':[],'val':[]};offsets=Counter();counts=Counter()
    for split in indexes:
        outputs[split]=((a.output/(split+'.tokens.bin')).open('wb'),(a.output/(split+'.mask.bin')).open('wb'))
    try:
        with (a.output/'excluded.jsonl').open('w') as excluded, a.source.open() as source, mp.get_context('spawn').Pool(a.workers,initializer=init_worker,initargs=(settings,)) as pool:
            for line_index,status,ids,mask,key in pool.imap(encode_row,enumerate(source),chunksize=64):
                counts[status]+=1
                if status not in indexes:
                    excluded.write(json.dumps({'source_line':line_index,'reason':status,'content_sha256':key})+'\n');continue
                outputs[status][0].write(ids.tobytes());outputs[status][1].write(mask.tobytes())
                indexes[status].append((offsets[status],len(ids),line_index));offsets[status]+=len(ids)
                if sum(counts.values())%10000==0:print(json.dumps({'rows':sum(counts.values()),'counts':dict(counts)}),flush=True)
    finally:
        for pair in outputs.values():
            for f in pair:f.close()
    assert sum(counts.values())==EXPECTED_ROWS and counts['heldout']>=512
    assert counts['train']>0 and counts['val']>0
    for split,rows in indexes.items():np.save(a.output/(split+'.index.npy'),np.asarray(rows,dtype=np.int64))
    manifest={'complete':True,'source':str(a.source),'source_sha256':source_hash,'source_rows':EXPECTED_ROWS,
              'counts':dict(counts),'token_counts':dict(offsets),'model':str(model),'kind':a.kind,
              'max_length':a.max_length,'mask_token_id':MASKS[a.kind],
              'model_config_sha256':sha(model/'config.json'),'fixtures':fixture_manifest,
              'heldout_source_sha256':sha(a.heldout_source),'heldout_content_hashes':sorted(heldout_hashes),
              'validation_split':'normalized full conversation SHA256 first64bits modulo1024 ==0',
              'template':tok.chat_template if a.kind!='raven' else 'explicit Llama3 BOS + role headers + content + eot; no injected system prompt',
              'fixture_exclusion':'interior 64-token anchors checked before truncation; cross-model decoded normalized text anchors; heldout ID + normalized full-content hash',
              'text_anchors':settings['text_anchors'],'token_anchors':token_anchors,
              'artifacts':{f.name:sha(f) for f in a.output.iterdir() if f.is_file()}}
    (a.output/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({'complete':True,'counts':dict(counts),'output':str(a.output)}),flush=True)


if __name__=='__main__':main()
