"""Postprocess single-cohort SSE logs; exclude the declining-concurrency tail."""
import argparse
import json
from pathlib import Path

METHODS = ('bf16', 'loopspec', 'specvq', 'specvqplus')


def interval(events, bs):
    rows = [[e for e in events if e['index'] == i] for i in range(bs)]
    assert all(r and r[-1]['finish_reason'] is not None for r in rows)
    assert all(all(a['count'] <= b['count'] and a['time'] <= b['time']
                   for a, b in zip(r, r[1:])) for r in rows)
    start = max(next(e['time'] for e in r if e['count'] >= 2) for r in rows)
    last_token_times = [next(e['time'] for e in r if e['count'] == r[-1]['count']) for r in rows]
    end = min(last_token_times)
    before = [max((e['count'] for e in r if e['time'] <= start), default=0) for r in rows]
    after = [max((e['count'] for e in r if e['time'] <= end), default=0) for r in rows]
    tokens = sum(after) - sum(before)
    valid = end > start and tokens > 0 and all(t > start for t in last_token_times)
    return dict(start=start, end=end, seconds=end-start, tokens=tokens,
                counts_start=before, counts_end=after, valid_interval=valid,
                tokens_per_second=tokens/(end-start) if valid else None,
                excluded_tail_seconds=max(last_token_times)-end,
                excluded_tail_tokens=sum(r[-1]['count'] for r in rows)-sum(after))


def report(root):
    cells=[]; lines=['| BS | BF16 tok/s | LoopSpec tok/s | ×BF16 | SpecVQ tok/s | ×BF16 | SpecVQ+ tok/s | ×BF16 |',
                    '| --- | --- | --- | --- | --- | --- | --- | --- |']; complete=True
    workload=json.loads((root/'aime25-inputs.json').read_text())
    for bs in (1,2,4,8,16):
        job=root/'throughput-single'/f'bs{bs}';values=[]
        for method in METHODS:
            d=job/method; p=d/'summary.json'
            if not p.exists():values.append(None);complete=False;continue
            manifest=json.loads((job/'manifest.json').read_text());s=json.loads(p.read_text())
            assert manifest['single_cohort'] and manifest['require_cuda_graph'] and not manifest['smoke']
            assert manifest['protocol']=='native-performance-with-disclosed-fp-drift'
            assert not any(manifest[k] for k in ('fp32_lm_head','full_precision_reduction','invariant_math'))
            assert s['complete'] and s['cuda_graph_verified'] and s['samples']==bs
            assert len(s['cohorts'])==1 and s['cohorts'][0]['ids']==list(range(bs))
            events=[json.loads(l) for l in (d/'cohort-00'/'events.jsonl').open()]
            assert {e['id'] for e in events}==set(range(bs))
            stats=interval(events,bs)
            valid=s['valid_pure_decode'] and stats['valid_interval'] and not any(e['retraction_count'] for e in events)
            value=stats['tokens_per_second'] if valid else 'invalid';values.append(value)
            prompts=[len(r['input_ids']) for r in workload['rows'][:bs]]
            cells.append(dict(bs=bs,method=method,host=manifest['host'],gpu_uuids=manifest['gpu_uuids'],
                source=manifest['source'],valid=valid,full_batch=stats,prompt_tokens=prompts,
                context_tokens_start=[p+n for p,n in zip(prompts,stats['counts_start'])],
                context_tokens_end=[p+n for p,n in zip(prompts,stats['counts_end'])],
                whole_cohort_tokens_per_second=s['decode_tokens_per_second'],output_tokens=s['output_tokens'],
                source_summary=str(p),reused_from=s.get('reused_from')))
        base=values[0];line=[str(bs)]
        for i,v in enumerate(values):
            line.append(f'{v:.2f}' if isinstance(v,float) else '无效' if v=='invalid' else '待完成')
            if i:line.append(f'{v/base:.3f}×' if isinstance(v,float) and isinstance(base,float) else '—')
        lines.append('| '+' | '.join(line)+' |')
    lines += ['', '主指标：满并发服务decode吞吐。每个BS取前BS题、单批；起点为所有请求均返回至少2个token的时刻，终点为第一条请求最后一个token到达。分子扣除起点前已返回的所有token，排除并发下降后的长尾。',
              'TP2、greedy、正常EOS、最多新增32768；decode CUDA Graph。prefill、图捕获及预热不计入。回退/起始并发不足/已知GPU共享的结果不计有效速比。',
              '各方法区间终点及上下文长度可能不同，因此这是各自满并发区间的服务吞吐，不是固定相同历史长度的kernel对比；BS1没有并发下降长尾。默认浮点路径不保证输出逐token一致。',
              '', '| BS | 方法 | 满并发秒数 | 计入token | 排除尾部秒数 | 排除尾部token |',
              '| --- | --- | --- | --- | --- | --- |']
    for c in cells:
        f=c['full_batch'];lines.append(f"| {c['bs']} | {c['method']} | {f['seconds']:.3f} | {f['tokens']} | {f['excluded_tail_seconds']:.3f} | {f['excluded_tail_tokens']} |")
    text='\n'.join(lines)+'\n';(root/'throughput-full-batch.md').write_text(text)
    (root/'throughput-full-batch-metadata.json').write_text(json.dumps(dict(complete=complete,metric='full-batch-decode',cells=cells),indent=2))
    print(text)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    report(p.parse_args().root)
