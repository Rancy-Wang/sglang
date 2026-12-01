"""Compare same-prefix LCS targets with raw native AR logits (diagnostic only)."""
import argparse
import json
import math
from pathlib import Path


def compare(root, attempt):
    ar_dir = root / 'audit' / ('ar-' + attempt)
    lcs_dir = root / 'audit' / ('lcs-' + attempt)
    def records(directory, prefix):
        return [json.loads(line.split(prefix, 1)[1])
                for line in (directory / 'server.log').read_text().splitlines()
                if prefix + '{' in line]
    ar = records(ar_dir, 'AR_TARGET ')
    lcs = records(lcs_dir, 'LCS_TARGET ')
    lookup = {(x['rid'].replace('ar-', 'lcs-', 1), x['generated']): x for x in ar}
    outputs = {}
    for bs in (1, 8):
        for rep in (0, 1):
            rows = json.loads((ar_dir / f'b{bs}-r{rep}.json').read_text())
            for row in rows:
                outputs[row['rid'].replace('ar-', 'lcs-', 1)] = row['output_ids']
    result = {}
    for bs in (1, 8):
        seen, forks, drifts = set(), [], []
        missing = 0
        for x in lcs:
            if not x['rid'].startswith(f'lcs-b{bs}-'):
                continue
            for j in range(x['count']):
                # LCS context.generated counts cycle emissions only; native
                # AR generated also includes the initial prefill output token.
                pos = x['generated'] + j + 1
                key = (x['rid'], pos)
                assert key not in seen
                seen.add(key)
                a = lookup[key]
                ai, av = a['top_ids'], a['top_values']
                li, lv = x['top_ids'][j], x['top_values'][j]
                assert ai[0] == outputs[x['rid']][pos]
                assert x['output'][j] == outputs[x['rid']][pos]
                assert a['finite'] and all(math.isfinite(v) for v in lv)
                ulp = 2 ** (math.floor(math.log2(abs(av[0]))) - 7)
                common = set(ai) & set(li)
                if ai[0] in li:
                    drifts.append(max(abs(
                        (lv[li.index(t)] - lv[li.index(ai[0])]) -
                        (av[ai.index(t)] - av[0])) for t in common))
                else:
                    missing += 1
                if ai[0] != li[0]:
                    gap = av[0] - av[ai.index(li[0])] if li[0] in ai else None
                    forks.append(dict(rid=x['rid'], position=pos,
                        ar_ids=ai, lcs_ids=li, ar_values=av, lcs_values=lv,
                        ar_raw_ulp=ulp, ar_gap=gap,
                        within_ar_ulp=gap is not None and gap <= ulp))
        assert len(seen) == bs * 2 * 127
        result[str(bs)] = dict(positions=len(seen), forks=len(forks),
            outside_ar_ulp=sum(not f['within_ar_ulp'] for f in forks),
            fork_details=forks, centered_common_top4_max=max(drifts),
            missing_ar_winner_in_lcs_top4=missing)
    result['scope'] = 'Same-prefix teacher forcing, raw AR top4; not full-logit equivalence or speed'
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--attempt', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.root, args.attempt)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: {n: v for n, v in row.items() if n != 'fork_details'}
                      if isinstance(row, dict) else row for k, row in result.items()}, indent=2))
