"""Direct PyTorch CPU annotations, paired exactly to full-B recurrent spans.

The decorator's outer CPU duration also includes constructing/recording timing
CUDA events. This report retains both measurements instead of hiding overhead.
"""
import argparse
import gzip
import json
from pathlib import Path
from analyze_profile import stats
import ijson


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args();result=[]
    for path in sorted(a.root.rglob('*-recurrent-*.jsonl')):
        rows=[json.loads(line) for line in path.read_text().splitlines()]
        lookup={r['id']:r for r in rows}
        prepares=sorted((r for r in rows if r['stage']=='loopspec.prepare_rows'),key=lambda r:r['id'])
        if not prepares:continue
        bs=int(path.parent.parent.name.split('-b')[-1]);rank=prepares[0]['tp_rank'];pid=prepares[0]['pid']
        trace=path.parent/f'b{bs}-TP-{rank}.trace.json.gz'
        # A single trace expands beyond 1 GiB. Keep only CPU spans while
        # streaming; all-call count/PID/order checks below remain unchanged.
        with gzip.open(trace, 'rb') as source:
            events=[event for event in ijson.items(source,'traceEvents.item',use_float=True)
                    if event.get('cat')=='user_annotation' and event.get('name')=='recurrent::loopspec.prepare_rows']
        annotations=sorted((e for e in events if e.get('cat')=='user_annotation' and e.get('name')=='recurrent::loopspec.prepare_rows' and e.get('pid')==pid),key=lambda e:e['ts'])
        assert len(annotations)==len(prepares),(trace,len(annotations),len(prepares))
        selected=[]
        for outer,inner in zip(prepares,annotations):
            assert inner['dur']/1000 <= outer['cpu_ms']+.01,(outer,inner)
            parent=lookup.get(outer['parent'])
            while parent is not None and parent['stage']!='loopspec.step':parent=lookup.get(parent['parent'])
            if parent and len(parent.get('input',{}).get('requests',[]))==bs:selected.append((outer,inner))
        assert selected
        result.append(dict(trace=str(trace),metadata=str(path),bs=bs,tp_rank=rank,
            cpu_profiler_annotation=stats([inner['dur']/1000 for _,inner in selected]),
            cpu_outer_instrumented=stats([outer['cpu_ms'] for outer,_ in selected]),
            gpu_stream=stats([outer['gpu_stream_ms'] for outer,_ in selected]),
            pairing='same PID, CPU user_annotation only, sorted call order, exact all-call count equality; full-B filter from parent step',
            parser=dict(name='ijson',version=ijson.__version__,streaming=True)))
        del events
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps([dict(bs=r['bs'],rank=r['tp_rank'],cpu_mean=r['cpu_profiler_annotation']['mean_ms'],cpu_median=r['cpu_profiler_annotation']['median_ms']) for r in result],indent=2))

if __name__=='__main__':main()
