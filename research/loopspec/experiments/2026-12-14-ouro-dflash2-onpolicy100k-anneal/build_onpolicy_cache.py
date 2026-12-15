"""Merge on-policy shards, filter degeneracies, verify <think> loss_mask, build TokenCache."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np

from common import ROOT, TOKENIZER_JSON_SHA, get_spec, require_environment, save, sha


def has_tail_repetition(ids: list[int], window: int = 256, min_period: int = 1, max_period: int = 32, min_repeats: int = 8) -> bool:
    """Detect degenerate constant-period loop at the end of an assistant generation."""
    if len(ids) < 64:
        return False
    tail = ids[-window:]
    n = len(tail)
    for p in range(min_period, min(max_period, n // min_repeats) + 1):
        unit = tail[n - p:]
        k = 1
        while (k + 1) * p <= n and tail[n - (k + 1) * p : n - k * p] == unit:
            k += 1
        if k >= min_repeats and k * p >= 64:
            return True
    return False


def build_sequence_and_mask(row: dict, max_length: int = 8192) -> tuple[list[int], list[int], dict] | tuple[None, None, str]:
    prompt_ids = row['prompt_ids']
    output_ids = row['output_ids']
    finish_reason = row.get('finish_reason', 'unknown')
    if len(prompt_ids) < 16 or prompt_ids[-2:] != [3, 198]:
        return None, None, 'bad_prompt_think_suffix'
    if len(output_ids) < 32:
        return None, None, 'short_output'
    if has_tail_repetition(output_ids):
        return None, None, 'tail_repetition'

    # Exclude trailing stop token only if empty; keep <|im_end|> (id=2) inside loss_mask when present.
    full_ids = (prompt_ids + output_ids)[:max_length]
    if 16 in full_ids:
        return None, None, 'mask_token_16_conflict'

    prefix_len = len(prompt_ids) - 2  # up through <|im_start|>assistant\n; <think>\n is supervised!
    mask = [0] * prefix_len + [1] * (len(full_ids) - prefix_len)
    assert len(full_ids) == len(mask)
    assert full_ids[prefix_len] == 3 and full_ids[prefix_len + 1] == 198
    assert mask[prefix_len - 1] == 0 and mask[prefix_len] == 1 and mask[prefix_len + 1] == 1
    if finish_reason == 'stop' and len(prompt_ids) + len(output_ids) <= max_length:
        assert full_ids[-1] == 2 and mask[-1] == 1

    supervised = sum(mask)
    if supervised < 32 or sum(mask[:-7]) < 2:
        return None, None, 'insufficient_supervised_tokens'

    meta = {
        'has_close_think': 4 in output_ids,
        'ended_eos': (finish_reason == 'stop' and full_ids[-1] == 2),
        'supervised_tokens': supervised,
        'total_tokens': len(full_ids),
    }
    return full_ids, mask, meta


def load_shards(shards_dir: Path) -> list[dict]:
    files = sorted(shards_dir.glob('shard_*.jsonl'))
    if not files:
        raise FileNotFoundError(f'No shard_*.jsonl under {shards_dir}')
    rows = []
    for f in files:
        with f.open(encoding='utf-8') as handle:
            for line in handle:
                if line.strip():
                    rows.append(json.loads(line))
    # Deduplicate by prompt_id and sort deterministically.
    by_id = {r['prompt_id']: r for r in rows}
    return [by_id[k] for k in sorted(by_id)]


def write_split(split: str, records: list[dict], out_dir: Path, target_count: int, max_length: int) -> dict:
    counts = Counter()
    kept = []
    for r in records:
        ids, mask, meta = build_sequence_and_mask(r, max_length=max_length)
        if ids is None:
            counts[f'drop_{meta}'] += 1
            continue
        kept.append((r, ids, mask, meta))

    if len(kept) < target_count:
        raise RuntimeError(
            f'Split {split}: only {len(kept)} clean rows < required {target_count} (drops={dict(counts)})'
        )
    kept = kept[:target_count]

    tokens_f = (out_dir / f'{split}.tokens.bin').open('wb')
    mask_f = (out_dir / f'{split}.mask.bin').open('wb')
    index = []
    offset = 0
    domain_counts = Counter()
    close_think_count = 0
    eos_count = 0
    lengths = []
    sup_lengths = []
    try:
        for r, ids, mask, meta in kept:
            arr_ids = np.asarray(ids, dtype=np.uint32)
            arr_mask = np.asarray(mask, dtype=np.uint8)
            tokens_f.write(arr_ids.tobytes())
            mask_f.write(arr_mask.tobytes())
            index.append((offset, len(ids), int(r['prompt_id'])))
            offset += len(ids)
            domain_counts[r['domain']] += 1
            close_think_count += int(meta['has_close_think'])
            eos_count += int(meta['ended_eos'])
            lengths.append(meta['total_tokens'])
            sup_lengths.append(meta['supervised_tokens'])
    finally:
        tokens_f.close()
        mask_f.close()

    np.save(out_dir / f'{split}.index.npy', np.asarray(index, dtype=np.int64))
    return {
        'rows': len(kept),
        'dropped_rows': sum(counts.values()),
        'drop_reasons': dict(counts),
        'token_count': offset,
        'domain_counts': dict(domain_counts),
        'close_think_ratio': round(close_think_count / len(kept), 4),
        'eos_ratio': round(eos_count / len(kept), 4),
        'mean_total_tokens': round(float(np.mean(lengths)), 2),
        'p95_total_tokens': int(np.percentile(lengths, 95)),
        'max_total_tokens': int(np.max(lengths)),
        'mean_supervised_tokens': round(float(np.mean(sup_lengths)), 2),
    }


def main():
    require_environment()
    p = argparse.ArgumentParser()
    p.add_argument('--model-key', required=True, choices=['ouro-2.6b', 'ouro-1.4b'])
    p.add_argument('--train-shards', type=Path, required=True)
    p.add_argument('--val-shards', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--target-train', type=int, default=100000)
    p.add_argument('--target-val', type=int, default=1024)
    p.add_argument('--max-length', type=int, default=8192)
    a = p.parse_args()

    if a.output.exists():
        raise FileExistsError(f'Refusing to overwrite existing dataset cache {a.output}')
    a.output.mkdir(parents=True)

    spec = get_spec(a.model_key)
    assert sha(Path(spec['target']) / 'tokenizer.json') == TOKENIZER_JSON_SHA

    train_rows = load_shards(a.train_shards)
    val_rows = load_shards(a.val_shards)
    assert not ({r['user_key'] for r in train_rows} & {r['user_key'] for r in val_rows})

    train_stats = write_split('train', train_rows, a.output, a.target_train, a.max_length)
    val_stats = write_split('val', val_rows, a.output, a.target_val, a.max_length)

    manifest = {
        'complete': True,
        'model_key': a.model_key,
        'target': spec['target'],
        'max_length': a.max_length,
        'think_prefix_ids': [3, 198],
        'eos_token_id': 2,
        'mask_token_id': 16,
        'train': train_stats,
        'val': val_stats,
        'artifacts': {f.name: sha(f) for f in sorted(a.output.iterdir()) if f.is_file()},
    }
    save(a.output / 'manifest.json', manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
