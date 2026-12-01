"""Full prepare_rows CPU and GPU-stream spans, grouped by TP rank and BS."""
import argparse
import json
from pathlib import Path
import statistics


def stats(values):
    values=sorted(values)
    return dict(n=len(values),mean_ms=statistics.mean(values),median_ms=statistics.median(values),p95_ms=values[min(len(values)-1,int(.95*len(values)))],min_ms=values[0],max_ms=values[-1])


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args();result=[]
    for path in sorted(a.root.rglob('*-recurrent-*.jsonl')):
        rows=[json.loads(x) for x in path.read_text().splitlines()]
        lookup={r['id']:r for r in rows}
        bs=int(next(part[1:] for part in path.parts if part.startswith('b') and part[1:].isdigit())) if any(part.startswith('b') and part[1:].isdigit() for part in path.parts) else int(path.parent.parent.name.split('-b')[-1])
        selected=[]
        for r in rows:
            if r['stage']!='loopspec.prepare_rows':continue
            parent=lookup.get(r['parent'])
            while parent is not None and parent['stage']!='loopspec.step':parent=lookup.get(parent['parent'])
            if parent and len(parent.get('input',{}).get('requests',[]))==bs:selected.append(r)
        if selected:
            cpu=stats([r['cpu_ms'] for r in selected]);gpu=stats([r['gpu_stream_ms'] for r in selected])
            result.append(dict(path=str(path),bs=bs,tp_rank=selected[0]['tp_rank'],cpu=cpu,gpu_stream=gpu,median_under_0_3_ms=cpu['median_ms']<.3 and gpu['median_ms']<.3))
    a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

if __name__=='__main__':main()
