"""Audit saved measurements, preserving missing and capacity-boundary cells."""
import argparse
import json
from pathlib import Path
import re
import statistics

GRID = (1, 2, 4, 8, 16, 32)
LENGTHS = (2048, 4096)

def read(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default

def loop_counts(log):
    result = {}
    pattern = r'LoopSpec rid=(\S+) cycles=(\d+) reused=(\d+) restarts=(\d+) accepted=(\[[^\]]+\]) rejected=(\d+) proposed=(\[[^\]]+\]) tested=(\[[^\]]+\])'
    for m in re.finditer(pattern, log):
        rid, cycles, reused, restarts, accepted, rejected, proposed, tested = m.groups()
        row = dict(cycles=int(cycles), reused=int(reused), restarts=int(restarts), accepted=json.loads(accepted), rejected=int(rejected), proposed=json.loads(proposed), tested=json.loads(tested))
        assert rid not in result or result[rid] == row, ('TP count disagreement', rid)
        result[rid] = row
    return result

def acceptance(system, rows, counts, official):
    rids = {r['rid'] for r in rows}
    if system == 'ar':
        return dict(gamma=1.0, acceptance_rate=None, definition='one verified token per full R=4 autoregressive step')
    if system == 'fixed':
        values = [counts[rid] for rid in rids]
        accepted = sum(sum(r['accepted']) for r in values)
        tested = sum(sum(r['tested']) for r in values)
        cycles = sum(r['cycles'] for r in values)
        emitted = sum(len(r['output_ids']) - 1 for r in rows)
        return dict(gamma=emitted/cycles, equivalent_ar_steps=4*emitted/cycles,
                    acceptance_rate=accepted/tested, accepted=accepted, tested=tested,
                    cycles=cycles, definition='verified decode tokens per recurrent core cycle; acceptance=accepted/tested target verifications')
    if system == 'dflash':
        meta = [r['meta'] for r in rows]
        verify = sum(r['spec_verify_ct'] for r in meta)
        accepted = sum(r['spec_num_correct_drafts'] for r in meta)
        proposed = sum(r['spec_num_proposed_drafts'] for r in meta)
        return dict(gamma=sum(len(r['output_ids']) for r in rows)/verify,
                    acceptance_rate=accepted/proposed, accepted=accepted, proposed=proposed,
                    verify_calls=verify, definition='completion tokens / verification calls (including bonus); acceptance=correct/proposed draft tokens')
    selected = [r for r in official if set(r['rids']).issubset(rids) and r['rids'] and r['tp_rank'] in (0, None)]
    # TP rank must be known for independent accounting; no averaging duplicated ranks.
    assert selected and all(r['tp_rank'] == 0 for r in selected), ('missing official rank accounting', rids)
    assert {rid for r in selected for rid in r['rids']} == rids
    emitted = sum(r['emitted'] for r in selected)
    cycles = sum(r['active_cycles'] for r in selected)
    return dict(gamma=emitted/cycles, acceptance_rate=None,
                actual_batches=[r['batch'] for r in selected], actual_widths=[r['width'] for r in selected],
                graph_calls=sum(r['graph_calls'] for r in selected), graph_enabled=all(r['graph_enabled'] for r in selected),
                emitted=emitted, active_cycles=cycles,
                definition='verified outputs per active recurrent cycle; official implementation exposes no draft accepted/tested probability')

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--run', action='append', required=True, help='system=matrix directory name')
    a=p.parse_args(); systems={}; cells=[]
    for item in a.run:
        system, name=item.split('=',1); folder=a.root/'matrix'/name
        log=(folder/'server.log').read_text() if (folder/'server.log').exists() else ''
        counts=loop_counts(log)
        official=[json.loads(line.split('LOOPCACHE_ACCOUNTING ',1)[1]) for line in log.splitlines() if 'LOOPCACHE_ACCOUNTING ' in line]
        systems[system]=dict(directory=str(folder), launch=read(folder/'launch.json'), execution=read(folder/'execution.json'), gpu_after=read(folder/'gpu-after.json'))
        for length in LENGTHS:
            boundary=None
            for bs in GRID:
                cell=folder/f'l{length}-b{bs}'; summary=read(cell/'summary.json')
                if summary is None:
                    cells.append(dict(system=system,length=length,bs=bs,status='not_run_after_boundary' if boundary else 'missing', preceding_boundary=boundary))
                    continue
                row=dict(summary,system=system)
                if summary['status']=='ok':
                    metrics=[]
                    for rep in range(3):
                        rows=read(cell/f'measure-{rep}.json')
                        assert len(rows)==bs and all(r['input_tokens']==length and len(r['output_ids'])==512 and r['meta']['finish_reason']['type']=='length' for r in rows)
                        metrics.append(acceptance(system,rows,counts,official))
                    row['acceptance_repeats']=metrics
                    row['gamma_median']=statistics.median(m['gamma'] for m in metrics)
                    row['acceptance_rate_median']=statistics.median(m['acceptance_rate'] for m in metrics) if all(m['acceptance_rate'] is not None for m in metrics) else None
                    if system=='loopcache':
                        row['actual_widths']=sorted({v for m in metrics for v in m['actual_widths']})
                        row['actual_batches']=sorted({v for m in metrics for v in m['actual_batches']})
                        if row['actual_batches'] != [bs]:
                            row['status']='split_batch'
                    assert all(r['decode_valid'] for r in summary['repeats'])
                if row['status']!='ok':boundary=dict(bs=bs,status=row['status'])
                cells.append(row)
    lookup={(r['system'],r['length'],r['bs']):r for r in cells}
    for row in cells:
        if row['status']!='ok':continue
        for baseline in ('ar','fixed'):
            base=lookup.get((baseline,row['length'],row['bs']))
            row['speedup_vs_'+baseline]=row['decode_tokens_s_median']/base['decode_tokens_s_median'] if base and base['status']=='ok' else None
    limits=[]
    for system in systems:
        for length in LENGTHS:
            rows=[r for r in cells if r['system']==system and r['length']==length]
            valid=[r['bs'] for r in rows if r['status']=='ok']
            limits.append(dict(system=system,length=length,max_no_fallback_bs=max(valid,default=None),boundaries=[dict(bs=r['bs'],status=r['status']) for r in rows if r['status'] not in ('ok','not_run_after_boundary')]))
    output=dict(systems=systems,cells=cells,limits=limits,
                all_cells_accounted=all(r['status'] not in ('missing','split_batch') for r in cells),
                definitions=dict(decode='client wall interval after all first tokens, remaining output tokens / duration; not GPU kernel-only',
                e2e='all output tokens / first submission to final response',tpot='mean per-request elapsed after first token / remaining tokens',
                memory='max per-device nvidia-smi used sampled at 250 ms; includes reserved KV and graphs',
                gamma='algorithm-specific; definitions retained per repeat, not directly interchangeable'))
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps(dict(all_cells_accounted=output['all_cells_accounted'],limits=limits),indent=2))

if __name__=='__main__':main()
