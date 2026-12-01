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
    result, ranks = {}, {}
    pattern = r'LoopSpec rid=(\S+) cycles=(\d+) reused=(\d+) restarts=(\d+) accepted=(\[[^\]]+\]) rejected=(\d+) proposed=(\[[^\]]+\]) tested=(\[[^\]]+\])'
    for line in log.splitlines():
        m = re.search(pattern,line)
        if m is None:continue
        rank = re.search(r'TP(\d+)\]',line)
        assert rank is not None, line
        rid, cycles, reused, restarts, accepted, rejected, proposed, tested = m.groups()
        row = dict(cycles=int(cycles), reused=int(reused), restarts=int(restarts), accepted=json.loads(accepted), rejected=int(rejected), proposed=json.loads(proposed), tested=json.loads(tested))
        ranks.setdefault(rid,{}).setdefault(int(rank[1]),[]).append(row)
    for rid, groups in ranks.items():
        assert set(groups)=={0,1} and groups[0]==groups[1], ('TP count disagreement',rid)
        # A retracted request may release more than one context under the same
        # rid. Preserve those counts instead of mistaking them for duplicate TP.
        row = {k:sum(r[k] for r in groups[0]) for k in ('cycles','reused','restarts','rejected')}
        for key in ('accepted','proposed','tested'):
            row[key] = [sum(r[key][i] for r in groups[0]) for i in range(2)]
        row['context_lifetimes'] = len(groups[0])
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
        emitted = sum(r['tested'][0] for r in values)
        if all(r['context_lifetimes']==1 for r in values):
            assert emitted == sum(len(r['output_ids']) - 1 for r in rows)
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
    peers=[r for r in official if r['tp_rank']==1 and set(r['rids']).issubset(rids) and r['rids']]
    fields=('rids','calls','emitted','active_cycles','method','batch','capacity','width','cycles_per_call','graph_enabled','graph_calls')
    canonical=lambda group:sorted([json.dumps({k:r[k] for k in fields},sort_keys=True) for r in group])
    assert canonical(selected)==canonical(peers), ('official TP count disagreement',rids)
    assert all(r['graph_enabled'] and r['graph_calls']>0 for r in selected), ('official graph not exercised',rids)
    emitted = sum(r['emitted'] for r in selected)
    cycles = sum(r['active_cycles'] for r in selected)
    return dict(gamma=emitted/cycles, acceptance_rate=None,
                actual_batches=[r['batch'] for r in selected], actual_widths=[r['width'] for r in selected],
                graph_calls=sum(r['graph_calls'] for r in selected), graph_enabled=all(r['graph_enabled'] for r in selected),
                emitted=emitted, active_cycles=cycles,
                phases_per_cycle=4, gamma_per_core_phase=emitted/(4*cycles),
                definition='method 3 verified outputs per complete depth=4 cyclic cycle (BatchDecoder.cycle runs four tick phases); official implementation exposes no draft accepted/tested probability')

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
        execution=systems[system]['execution'] or {}
        for length in LENGTHS:
            boundary=None
            for bs in GRID:
                cell=folder/f'l{length}-b{bs}'; summary=read(cell/'summary.json')
                if summary is None:
                    if cell.is_dir() and execution.get('passed') is False:
                        status='execution_failure'
                        if 'RuntimeError: Out of memory. Try to lower your batch size.' in log and 'Available full tokens: 0' in log:
                            status='kv_pool_oom'
                        elif re.search(r'(?:CUDA out of memory|OutOfMemoryError: CUDA)',log):
                            status='cuda_oom'
                        evidence=[line for line in log.splitlines() if re.search(r'Out of memory|out of memory|Available full tokens|Try to allocate',line)][-12:]
                        row=dict(system=system,length=length,bs=bs,status=status,error=execution.get('error'),evidence=evidence,repeats=[])
                        cells.append(row);boundary=dict(bs=bs,status=status)
                        continue
                    cells.append(dict(system=system,length=length,bs=bs,status='not_run_after_boundary' if boundary else 'missing', preceding_boundary=boundary))
                    continue
                row=dict(summary,system=system)
                if summary.get('repeats'):
                    assert len(summary['repeats']) == 3
                    metrics=[]
                    for rep in range(3):
                        rows=read(cell/f'measure-{rep}.json')
                        assert len(rows)==bs and all(r['input_tokens']==length and len(r['output_ids'])==512 and r['meta']['finish_reason']['type']=='length' for r in rows)
                        if any(r['meta'].get('num_retractions',0)>0 for r in rows):
                            row['status']='retraction'
                        metrics.append(acceptance(system,rows,counts,official))
                    row['acceptance_repeats']=metrics
                    warmup=read(cell/'warmup-summary.json')
                    assert warmup and warmup['peak_gpu_memory_gib']>0
                    row['warmup']=warmup
                    row['peak_gpu_memory_gib_median']=statistics.median(r['peak_gpu_memory_gib'] for r in summary['repeats'])
                    row['peak_gpu_memory_gib_max']=max(r['peak_gpu_memory_gib'] for r in summary['repeats'])
                    row['peak_workload_gpu_memory_gib_max']=max(warmup['peak_gpu_memory_gib'],row['peak_gpu_memory_gib_max'])
                    row['prefill_and_admission_seconds_median']=statistics.median(r['e2e_seconds']-r['decode_seconds'] for r in summary['repeats'])
                    row['decode_seconds_median']=statistics.median(r['decode_seconds'] for r in summary['repeats'])
                    row['e2e_seconds_median']=statistics.median(r['e2e_seconds'] for r in summary['repeats'])
                    row['gamma_median']=statistics.median(m['gamma'] for m in metrics)
                    row['acceptance_rate_median']=statistics.median(m['acceptance_rate'] for m in metrics) if all(m['acceptance_rate'] is not None for m in metrics) else None
                    if system=='loopcache':
                        row['actual_widths']=sorted({v for m in metrics for v in m['actual_widths']})
                        row['actual_batches']=sorted({v for m in metrics for v in m['actual_batches']})
                        if row['status']=='ok' and row['actual_batches'] != [bs]:
                            row['status']='split_batch'
                    if row['status']=='ok':
                        assert all(r['decode_valid'] and r['peak_gpu_memory_gib']>0 for r in summary['repeats'])
                    else:
                        for key in ('decode_tokens_s','e2e_tokens_s','tpot_ms','ttft_ms'):
                            row[key+'_median']=None
                if row['status']!='ok':boundary=dict(bs=bs,status=row['status'])
                cells.append(row)
    lookup={(r['system'],r['length'],r['bs']):r for r in cells}
    for row in cells:
        if row['status']!='ok':continue
        for baseline in ('ar','fixed'):
            base=lookup.get((baseline,row['length'],row['bs']))
            row['speedup_vs_'+baseline]=row['decode_tokens_s_median']/base['decode_tokens_s_median'] if base and base['status']=='ok' else None
            row['e2e_speedup_vs_'+baseline]=row['e2e_tokens_s_median']/base['e2e_tokens_s_median'] if base and base['status']=='ok' else None
    limits=[]
    for system in systems:
        for length in LENGTHS:
            rows=[r for r in cells if r['system']==system and r['length']==length]
            valid=[r['bs'] for r in rows if r['status']=='ok']
            limits.append(dict(system=system,length=length,max_no_fallback_bs=max(valid,default=None),boundaries=[dict(bs=r['bs'],status=r['status']) for r in rows if r['status'] not in ('ok','not_run_after_boundary')]))
    output=dict(systems=systems,cells=cells,limits=limits,
                all_cells_accounted=all(r['status'] in ('ok','kv_pool_oom','cuda_oom','retraction','invalid_decode_barrier','not_run_after_boundary') for r in cells),
                definitions=dict(decode='client wall interval after all first tokens, remaining output tokens / duration; not GPU kernel-only',
                e2e='all output tokens / first submission to final response',tpot='mean per-request elapsed after first token / remaining tokens',
                prefill_and_admission='submission to all-first-token barrier; includes queue, prefill and some early decode, not pure GPU prefill compute',
                memory='max per-device nvidia-smi used sampled at 250 ms; includes reserved KV and graphs; steady max and workload max including full warmup both retained',
                gamma='algorithm-specific; definitions retained per repeat, not directly interchangeable'))
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps(dict(all_cells_accounted=output['all_cells_accounted'],limits=limits),indent=2))

if __name__=='__main__':main()
