"""Full finite source, exact checkpoint template, conservative exclusion ledger."""
import argparse
from collections import Counter
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import re
import unicodedata
import numpy as np
from common import TARGET, SOURCE_SHA, FIXTURE_SHA, require_environment, sha, save

def normalized(text):
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', text)).strip()

def messages(row):
    return [{'role': {'human': 'user', 'gpt': 'assistant'}.get(m.get('role', m.get('from')), m.get('role', m.get('from'))),
             'content': m.get('content', m.get('value', ''))} for m in row['conversations']]

def content_hash(row):
    # Identical to the old three-model validation split's content normalization.
    return hashlib.sha256(json.dumps([(m['role'], normalized(m['content'])) for m in messages(row)], ensure_ascii=False).encode()).hexdigest()

def user_keys(msgs):
    return [hashlib.sha256(normalized(m['content']).encode()).hexdigest() for m in msgs if m['role'] == 'user']

def init_worker(settings):
    global SETTINGS, TOK
    from transformers import AutoTokenizer
    SETTINGS = settings
    TOK = AutoTokenizer.from_pretrained(TARGET, trust_remote_code=True)

def encode(item):
    index, line = item
    row = json.loads(line); msgs = messages(row); key = content_hash(row); users = user_keys(msgs)
    def skip(reason):
        return index, reason, None, None, key, users
    if row.get('id') in SETTINGS['demo_ids'] or key in SETTINGS['demo_contents'] or any(k in SETTINGS['demo_users'] for k in users):
        return skip('demo_or_shared_prompt')
    if int(key[:16], 16) % 1024 == 0 or any(k in SETTINGS['prior_val_users'] for k in users):
        return skip('prior_validation_content')
    if not users or not any(m['role'] == 'assistant' for m in msgs):
        return skip('no_user_or_assistant')
    plain = normalized(' '.join(m['content'] for m in msgs))
    if any(a in plain for a in SETTINGS['text_anchors']):
        return skip('fixture_text')
    text = TOK.apply_chat_template(msgs, tokenize=False, enable_thinking=True, add_generation_prompt=False)
    encoded = TOK(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoded['input_ids']
    anchors = SETTINGS['token_anchors']
    for i, token in enumerate(ids):
        if any(ids[i:i+len(a)] == a for a in anchors.get(token, [])):
            return skip('fixture_tokens')
    if 16 in ids:
        return skip('mask_token_conflict')
    spans = [(m.start(1), m.end(1)) for m in re.finditer(re.escape('<|im_start|>assistant\n') + '(.*?' + re.escape('<|im_end|>') + ')', text, re.S)]
    mask = [int(b > a and any(a >= start and b <= end for start, end in spans)) for a,b in encoded['offset_mapping']]
    ids = ids[:SETTINGS['max_length']]; mask = mask[:len(ids)]
    if sum(mask) < 32 or sum(mask[:-7]) < 2:
        return skip('insufficient_assistant_tokens')
    # Any user prompt group assigned to validation stays out of training.
    split = 'val' if any(int(k[:16], 16) % 1024 == 0 for k in users) else 'train'
    return index, split, np.asarray(ids, np.uint32), np.asarray(mask, np.uint8), key, users

def main():
    require_environment()
    p = argparse.ArgumentParser()
    p.add_argument('--source', type=Path, default=Path('/homes/ruoxi07/repo/SpecForge/cache/dataset/perfectblend_train.jsonl'))
    p.add_argument('--demo', type=Path, default=Path('/homes/ruoxi07/repo/SpecForge/cache/dataset/perfectblend_demo_175k_seed42.jsonl'))
    p.add_argument('--fixture', type=Path, default=Path('/homes/ruoxi07/lcs-lcsh-20261202/e38/ouro-reference-fixture.json'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--workers', type=int, default=32)
    p.add_argument('--max-length', type=int, default=8192)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    assert sha(a.source) == SOURCE_SHA
    assert sha(a.fixture) == FIXTURE_SHA
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TARGET, trust_remote_code=True)
    demo_ids, demo_contents, demo_users = set(), set(), set()
    for line in a.demo.open():
        row = json.loads(line); demo_ids.add(row.get('id')); demo_contents.add(content_hash(row)); demo_users.update(user_keys(messages(row)))
    demo_ids.discard(None)
    prior_val_users = set()
    with a.source.open() as source:
        for line in source:
            row = json.loads(line)
            if int(content_hash(row)[:16], 16) % 1024 == 0:
                prior_val_users.update(user_keys(messages(row)))
    obj = json.loads(a.fixture.read_text())
    sequences = [x for group in obj['input_ids'].values() for x in group]
    token_anchors, text_anchors = {}, []
    for seq in sequences:
        anchor = seq[len(seq)//2:len(seq)//2+64]
        token_anchors.setdefault(anchor[0], []).append(anchor)
        decoded = normalized(tok.decode(anchor, skip_special_tokens=True))
        if len(decoded) >= 64:
            text_anchors.append(decoded)
    settings = dict(demo_ids=demo_ids, demo_contents=demo_contents, demo_users=demo_users, prior_val_users=prior_val_users,
                    token_anchors=token_anchors, text_anchors=text_anchors, max_length=a.max_length)
    a.output.mkdir(parents=True)
    files = {s: ((a.output/f'{s}.tokens.bin').open('wb'), (a.output/f'{s}.mask.bin').open('wb')) for s in ['train','val']}
    indexes = {'train': [], 'val': []}; counts = Counter(); offsets = Counter()
    groups = {'train': set(), 'val': set()}
    # Store all user hashes for an independent exact no-overlap audit. If two
    # multi-turn rows connect groups across splits, fail rather than publish.
    try:
        with a.source.open() as source, (a.output/'excluded.jsonl').open('w') as excluded, mp.get_context('spawn').Pool(a.workers, initializer=init_worker, initargs=(settings,)) as pool:
            for index, split, ids, mask, key, users in pool.imap(encode, enumerate(source), chunksize=64):
                counts[split] += 1
                if split not in files:
                    excluded.write(json.dumps({'source_line':index,'reason':split,'content_sha256':key})+'\n')
                else:
                    files[split][0].write(ids.tobytes()); files[split][1].write(mask.tobytes())
                    indexes[split].append((offsets[split],len(ids),index)); offsets[split] += len(ids)
                    groups[split].update(users)
                if sum(counts.values()) % 10000 == 0:
                    print(json.dumps({'rows':sum(counts.values()),'counts':dict(counts)}),flush=True)
    finally:
        for pair in files.values():
            for f in pair: f.close()
    assert sum(counts.values()) == 1420909
    overlap = groups['train'] & groups['val']
    # Exact row-level second pass removes every connected validation prompt
    # from train. Avoid changing a row's membership by accidental stream order.
    if overlap:
        train_indices = indexes['train']; excluded_lines = set()
        with a.source.open() as f:
            for index, line in enumerate(f):
                if any(k in groups['val'] for k in user_keys(messages(json.loads(line)))):
                    excluded_lines.add(index)
        indexes['train'] = [r for r in train_indices if r[2] not in excluded_lines]
        counts['validation_shared_prompt_removed'] = len(train_indices)-len(indexes['train'])
        counts['train'] = len(indexes['train'])
        # These token bytes are unreachable by the published index, kept only
        # in the immutable raw cache; the loader never reads them for training.
        save(a.output/'validation_shared_prompt_excluded_lines.json', sorted(excluded_lines))
    retained_lines = {r[2] for r in indexes['train']}
    audited_users = set()
    with a.source.open() as source:
        for index, line in enumerate(source):
            if index in retained_lines:
                audited_users.update(user_keys(messages(json.loads(line))))
    assert not audited_users & (groups['val'] | demo_users | prior_val_users)
    for split, rows in indexes.items():
        assert rows
        np.save(a.output/f'{split}.index.npy', np.asarray(rows, np.int64))
    sample_msgs = [{'role':'user','content':'Compute 2 + 2.'}]
    prompt = tok.apply_chat_template(sample_msgs, tokenize=False, enable_thinking=True, add_generation_prompt=True)
    assert prompt.endswith('<think>\n')
    save(a.output/'manifest.json', dict(complete=True, source=str(a.source), source_sha256=SOURCE_SHA, source_rows=1420909,
        counts=dict(counts), max_length=a.max_length, dataset_epochs=1, token_counts=dict(offsets),
        template=tok.chat_template, template_sha256=hashlib.sha256(tok.chat_template.encode()).hexdigest(),
        thinking_prompt=prompt, thinking_prompt_ids=tok(prompt,add_special_tokens=False)['input_ids'],
        exclusion='Entire demo175K by ID/content/any user prompt; prior content-hash validation; fixture text and 64-token anchors before truncation; prompt-grouped new validation with second-pass shared-user removal',
        demo_sha256=sha(a.demo), demo_content_count=len(demo_contents), fixture_sha256=FIXTURE_SHA,
        train_val_user_overlap_before_second_pass=len(overlap), train_val_user_overlap_after_second_pass=len(audited_users & groups['val']),
        train_prior_val_overlap=len(audited_users & prior_val_users), train_demo_overlap=len(audited_users & demo_users),
        mask_token_id=16, special_token=tok.convert_ids_to_tokens(16), target=TARGET,
        artifacts={p.name:sha(p) for p in a.output.iterdir() if p.is_file()}))
    print(json.dumps({'complete':True,'counts':dict(counts),'output':str(a.output)}),flush=True)

if __name__ == '__main__':
    main()
