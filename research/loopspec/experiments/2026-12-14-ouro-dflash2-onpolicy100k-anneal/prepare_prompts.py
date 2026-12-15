"""Stratified PerfectBlend prompt pool builder with 7-benchmark + Epoch-1 val de-leaking."""
import argparse
import glob
import hashlib
import json
import os
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from common import (
    DEMO_PATH,
    EVAL_DATASETS,
    FIXTURE_PATH,
    FIXTURE_SHA,
    PERFECTBLEND_PARQUET_DIR,
    ROOT,
    TOKENIZER_JSON_SHA,
    get_spec,
    require_environment,
    save,
    sha,
)

SOURCE_TO_DOMAIN = {
    'meta-math/MetaMathQA': 'math',
    'HuggingFaceH4/orca-math-word-problems-200k': 'math',
    'theblackcat102/evol-codealpaca-v1': 'code',
    'openbmb/UltraInteract_sft': 'reasoning',
    'Post-training-Data-Flywheel/AutoIF-instruct-61k': 'reasoning',
    'mlabonne/ultrachat_200k_sft': 'chat',
    'HuggingFaceH4/ultrafeedback_binarized': 'chat',
    'mlabonne/lmsys-arena-human-preference-55k-sharegpt': 'chat',
}

TRAIN_TARGETS = {'math': 31500, 'code': 21000, 'reasoning': 26250, 'chat': 26250}
VAL_TARGETS = {'math': 300, 'code': 300, 'reasoning': 300, 'chat': 300}


def normalized(text: str) -> str:
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', text)).strip()


def match_norm(text: str) -> str:
    return normalized(text).lower()


def msg_list(convs) -> list[dict]:
    return [
        {
            'role': {'human': 'user', 'gpt': 'assistant'}.get(
                m.get('role', m.get('from')), m.get('role', m.get('from'))
            ),
            'content': m.get('content', m.get('value', '')),
        }
        for m in convs
    ]


def content_hash(msgs: list[dict]) -> str:
    payload = [(m['role'], normalized(m['content'])) for m in msgs]
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode()).hexdigest()


def user_keys(msgs: list[dict]) -> list[str]:
    return [
        hashlib.sha256(normalized(m['content']).encode()).hexdigest()
        for m in msgs
        if m['role'] == 'user'
    ]


def extract_prompt_messages(msgs: list[dict]) -> list[dict] | None:
    """Keep optional first system turn plus first user turn for single-turn <think> rollout."""
    out = []
    if msgs and msgs[0]['role'] == 'system' and isinstance(msgs[0]['content'], str) and msgs[0]['content'].strip():
        out.append({'role': 'system', 'content': msgs[0]['content']})
    for m in msgs:
        if m['role'] == 'user':
            content = m.get('content', '')
            if not isinstance(content, str) or not content.strip():
                return None
            out.append({'role': 'user', 'content': content})
            return out
    return None


def shingle_hashes(text: str, word_n: int = 8, char_n: int = 64, char_stride: int = 1) -> tuple[set[bytes], set[bytes]]:
    nt = match_norm(text)
    words = nt.split(' ')
    w_hashes = set()
    if len(words) >= word_n:
        for i in range(len(words) - word_n + 1):
            w_hashes.add(hashlib.blake2b(' '.join(words[i:i + word_n]).encode(), digest_size=8).digest())
    c_hashes = set()
    if len(nt) >= char_n:
        for i in range(0, len(nt) - char_n + 1, char_stride):
            c_hashes.add(hashlib.blake2b(nt[i:i + char_n].encode(), digest_size=8).digest())
    return w_hashes, c_hashes


class BenchmarkLeakIndex:
    def __init__(self, texts: list[str], word_n: int = 8, char_n: int = 64):
        self.exact = set()
        self.words = set()
        self.chars = set()
        self.word_n = word_n
        self.char_n = char_n
        for raw in texts:
            nt = match_norm(raw)
            if not nt:
                continue
            self.exact.add(nt)
            wh, ch = shingle_hashes(nt, word_n=word_n, char_n=char_n, char_stride=1)
            self.words.update(wh)
            self.chars.update(ch)

    def matches(self, raw: str) -> str | None:
        nt = match_norm(raw)
        if not nt:
            return 'empty'
        if nt in self.exact:
            return 'eval_exact'
        wh, ch = shingle_hashes(nt, word_n=self.word_n, char_n=self.char_n, char_stride=4)
        if wh & self.words:
            return 'eval_8gram'
        if ch & self.chars:
            return 'eval_char64'
        return None


def load_eval_texts() -> dict[str, list[str]]:
    import pyarrow.parquet as pq
    out = {}
    for name, (path, key, expected) in EVAL_DATASETS.items():
        files = sorted(path.glob('*/test-*.parquet')) if name == 'BBH' else [path]
        texts = []
        for f in files:
            if f.suffix == '.jsonl':
                with f.open(encoding='utf-8') as handle:
                    for line in handle:
                        if not line.strip():
                            continue
                        val = json.loads(line)[key]
                        texts.extend(val if isinstance(val, list) else [val])
            else:
                texts.extend(pq.read_table(f, columns=[key]).column(key).to_pylist())
        expected_texts = expected * 2 if name == 'MT-Bench' else expected
        if len(texts) != expected_texts:
            raise ValueError((name, len(texts), expected_texts))
        out[name] = texts
    return out


def main():
    require_environment()
    p = argparse.ArgumentParser()
    p.add_argument('--model-key', default='ouro-2.6b', choices=['ouro-2.6b', 'ouro-1.4b'])
    p.add_argument('--output-dir', type=Path, default=ROOT / 'prompts')
    p.add_argument('--seed', type=int, default=20261214)
    p.add_argument('--min-prompt-tokens', type=int, default=16)
    p.add_argument('--max-prompt-tokens', type=int, default=2048)
    a = p.parse_args()

    a.output_dir.mkdir(parents=True, exist_ok=True)
    train_out = a.output_dir / 'train_105k.jsonl'
    val_out = a.output_dir / 'val_1200.jsonl'
    if train_out.exists() or val_out.exists():
        raise FileExistsError(f'Refusing to overwrite existing prompt pool under {a.output_dir}')

    spec = get_spec(a.model_key)
    target = spec['target']
    assert sha(Path(target) / 'tokenizer.json') == TOKENIZER_JSON_SHA
    assert sha(FIXTURE_PATH) == FIXTURE_SHA

    from sglang.srt.utils.hf_transformers import get_tokenizer
    from tokenizers import Tokenizer
    import pyarrow.parquet as pq

    tok = get_tokenizer(target, trust_remote_code=True)
    raw_tok = Tokenizer.from_file(str(Path(target) / 'tokenizer.json'))

    eval_texts_by_name = load_eval_texts()
    all_eval_texts = [t for items in eval_texts_by_name.values() for t in items]
    eval_index = BenchmarkLeakIndex(all_eval_texts, word_n=8, char_n=64)

    fixture_obj = json.loads(FIXTURE_PATH.read_text())
    fixture_texts = []
    for group in fixture_obj['input_ids'].values():
        for seq in group:
            anchor = seq[len(seq) // 2 : len(seq) // 2 + 64]
            decoded = normalized(tok.decode(anchor, skip_special_tokens=True))
            if len(decoded) >= 64:
                fixture_texts.append(decoded)

    demo_ids, demo_contents, demo_users = set(), set(), set()
    with DEMO_PATH.open() as f:
        for line in f:
            row = json.loads(line)
            msgs = msg_list(row['conversations'])
            demo_ids.add(row.get('id'))
            demo_contents.add(content_hash(msgs))
            demo_users.update(user_keys(msgs))
    demo_ids.discard(None)

    parqs = sorted(Path(x) for x in glob.glob(str(PERFECTBLEND_PARQUET_DIR / '*.parquet')))
    assert parqs, f'Missing parquets under {PERFECTBLEND_PARQUET_DIR}'

    # Pass 1: collect prior Epoch-1 validation user keys using the exact 2026-12-04 rule.
    prior_val_users = set()
    source_rows = 0
    for pq_path in parqs:
        table = pq.read_table(pq_path, columns=['conversations'])
        for convs in table.column('conversations').to_pylist():
            source_rows += 1
            msgs = msg_list(convs)
            ch = content_hash(msgs)
            if int(ch[:16], 16) % 1024 == 0:
                prior_val_users.update(user_keys(msgs))
            for uk in user_keys(msgs):
                if int(uk[:16], 16) % 1024 == 0:
                    prior_val_users.add(uk)

    # Pass 2: filter, de-leak, deduplicate by unique normalized user prompt.
    counts = Counter()
    by_domain = defaultdict(list)
    seen_users = set()
    row_id = -1
    for pq_path in parqs:
        table = pq.read_table(pq_path, columns=['conversations', 'source'])
        convs_col = table.column('conversations').to_pylist()
        src_col = table.column('source').to_pylist()
        for convs, src in zip(convs_col, src_col):
            row_id += 1
            domain = SOURCE_TO_DOMAIN.get(src)
            if domain is None:
                counts['unknown_source'] += 1
                continue
            msgs = msg_list(convs)
            key = content_hash(msgs)
            users = user_keys(msgs)
            if row_id in demo_ids or key in demo_contents or any(u in demo_users for u in users):
                counts['excluded_demo'] += 1
                continue
            if int(key[:16], 16) % 1024 == 0 or any(u in prior_val_users for u in users):
                counts['excluded_epoch1_val'] += 1
                continue
            prompt_msgs = extract_prompt_messages(msgs)
            if prompt_msgs is None:
                counts['no_user'] += 1
                continue
            user_text = prompt_msgs[-1]['content']
            uk = hashlib.sha256(normalized(user_text).encode()).hexdigest()
            if uk in seen_users:
                counts['duplicate_prompt'] += 1
                continue
            plain_all = normalized(' '.join(m['content'] for m in msgs))
            if any(anchor in plain_all for anchor in fixture_texts):
                counts['excluded_fixture'] += 1
                continue
            leak = eval_index.matches(user_text)
            if leak is None and len(prompt_msgs) > 1:
                leak = eval_index.matches(prompt_msgs[0]['content'])
            if leak is not None:
                counts[f'excluded_{leak}'] += 1
                continue
            seen_users.add(uk)
            by_domain[domain].append((row_id, domain, src, uk, prompt_msgs))
            counts[f'eligible_{domain}'] += 1

    # Stratified sample 3x candidate buffer for tokenizing fast, then slice exact target after token check.
    rng = random.Random(a.seed)
    sampled_train, sampled_val = [], []
    domain_available = {d: len(v) for d, v in by_domain.items()}

    def render_and_check(cand):
        rid, domain, src, uk, pmsgs = cand
        text = tok.apply_chat_template(
            pmsgs, tokenize=False, enable_thinking=True, add_generation_prompt=True
        )
        if not text.endswith('<think>\n'):
            return None, 'missing_think_suffix'
        ids = tok.encode(text, add_special_tokens=False)
        if 16 in ids:
            return None, 'mask_token_conflict'
        if not (a.min_prompt_tokens <= len(ids) <= a.max_prompt_tokens):
            return None, 'length_out_of_range'
        if ids[-2:] != [3, 198]:
            return None, 'bad_think_token_ids'
        return {
            'prompt_id': rid,
            'domain': domain,
            'source': src,
            'user_key': uk,
            'messages': pmsgs,
            'prompt_ids': ids,
            'prompt_tokens': len(ids),
        }, None

    raw_check_samples = []
    for domain in sorted(TRAIN_TARGETS):
        items = list(by_domain[domain])
        rng.shuffle(items)
        need_val = VAL_TARGETS[domain]
        need_train = TRAIN_TARGETS[domain]
        got_val, got_train = [], []
        for item in items:
            row, err = render_and_check(item)
            if row is None:
                counts[f'tok_skip_{err}'] += 1
                continue
            if len(raw_check_samples) < 256:
                raw_check_samples.append((item[4], row['prompt_ids']))
            if len(got_val) < need_val:
                got_val.append(row)
            elif len(got_train) < need_train:
                got_train.append(row)
            if len(got_val) == need_val and len(got_train) == need_train:
                break
        if len(got_val) != need_val or len(got_train) != need_train:
            raise RuntimeError(
                f'Insufficient clean prompts for domain={domain}: val={len(got_val)}/{need_val}, train={len(got_train)}/{need_train}'
            )
        sampled_val.extend(got_val)
        sampled_train.extend(got_train)

    # Verify byte-for-byte tokenizer agreement against raw tokenizer.json on sampled rows.
    for pmsgs, ids in raw_check_samples:
        text = tok.apply_chat_template(pmsgs, tokenize=False, enable_thinking=True, add_generation_prompt=True)
        assert raw_tok.encode(text, add_special_tokens=False).ids == ids

    rng.shuffle(sampled_train)
    rng.shuffle(sampled_val)

    # Independent zero-leakage post-audit across selected train & val pools.
    train_uks = {r['user_key'] for r in sampled_train}
    val_uks = {r['user_key'] for r in sampled_val}
    assert not (train_uks & val_uks)
    assert not ((train_uks | val_uks) & (demo_users | prior_val_users))
    eval_recheck_hits = 0
    for row in sampled_train + sampled_val:
        if eval_index.matches(row['messages'][-1]['content']) is not None:
            eval_recheck_hits += 1
    assert eval_recheck_hits == 0

    with train_out.open('w') as f:
        for row in sampled_train:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    with val_out.open('w') as f:
        for row in sampled_val:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')

    audit = {
        'complete': True,
        'seed': a.seed,
        'source_rows': source_rows,
        'domain_available_after_deleak': domain_available,
        'filter_counts': dict(counts),
        'train_count': len(sampled_train),
        'val_count': len(sampled_val),
        'train_domain_counts': dict(Counter(r['domain'] for r in sampled_train)),
        'val_domain_counts': dict(Counter(r['domain'] for r in sampled_val)),
        'eval_benchmarks_checked': {k: len(v) for k, v in eval_texts_by_name.items()},
        'train_val_user_overlap': 0,
        'train_val_vs_epoch1_val_overlap': 0,
        'train_val_vs_demo_overlap': 0,
        'eval_recheck_hits': eval_recheck_hits,
        'raw_tokenizer_verified_rows': len(raw_check_samples),
        'thinking_suffix_token_ids': [3, 198],
    }
    manifest = {
        **audit,
        'artifacts': {
            train_out.name: sha(train_out),
            val_out.name: sha(val_out),
        },
    }
    save(a.output_dir / 'leakage_audit.json', audit)
    save(a.output_dir / 'prompt_manifest.json', manifest)
    print(json.dumps(audit, indent=2))


if __name__ == '__main__':
    main()
