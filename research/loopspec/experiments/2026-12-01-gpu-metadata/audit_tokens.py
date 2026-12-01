"""Compare saved fixed-length streams; numerical paths remain explicitly distinct."""
import argparse
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--run',action='append',required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--results',type=Path,help='audited matrix statuses, including metadata-detected retractions')
    a=p.parse_args();runs=dict(s.split('=',1) for s in a.run);outputs={};repeat_checks=[]
    statuses={(r['system'],r['length'],r['bs']):r['status'] for r in json.loads(a.results.read_text())['cells']} if a.results else {}
    for system,name in runs.items():
        directory=a.root/'matrix'/name
        for summary in directory.glob('l*-b*/summary.json'):
            cell=json.loads(summary.read_text())
            if cell['status']!='ok':continue
            length,bs=cell['length'],cell['bs']
            if a.results and statuses.get((system,length,bs))!='ok':continue
            for rep in range(3):
                rows=json.loads((summary.parent/f'measure-{rep}.json').read_text())
                assert len(rows)==bs
                ids=[r['output_ids'] for r in rows]
                assert all(len(x)==512 for x in ids)
                outputs[system,length,bs,rep]=ids
                if rep:
                    repeat_checks.append(dict(system=system,length=length,bs=bs,repeat=rep,exact=ids==outputs[system,length,bs,0]))
    comparisons=[]
    for system in runs:
        if system=='ar':continue
        for key,ids in outputs.items():
            label,length,bs,rep=key
            if label!=system:continue
            reference=outputs.get(('ar',length,bs,rep))
            if reference is None:continue
            failures=[];prefix=full=0
            for i,(left,right) in enumerate(zip(reference,ids)):
                first=next((j for j,(u,v) in enumerate(zip(left,right)) if u!=v),None)
                prefix+=left[:128]==right[:128]
                full+=left==right
                if first is not None:
                    failures.append(dict(request_index=i,first_difference=first,ar_token=left[first],system_token=right[first]))
            comparisons.append(dict(system=system,length=length,bs=bs,repeat=rep,total=bs,prefix_128_exact=prefix,full_512_exact=full,failures=failures))
    summary={}
    for system in runs:
        if system=='ar':continue
        rows=[r for r in comparisons if r['system']==system]
        summary[system]={k:sum(r[k] for r in rows) for k in ('total','prefix_128_exact','full_512_exact')}
    fixed=summary.get('fixed',{})
    result=dict(comparisons=comparisons,summary=summary,repeat_checks=repeat_checks,
                loopspec_full_matrix_token_exact=bool(fixed.get('total')) and fixed['full_512_exact']==fixed['total'],
                numerical_note='AR/LoopSpec/DFlash use invariant GEMM and FP32-output BF16 lm-head; DFlash uses its existing hf_reference Ouro path. Official LoopCache uses its pinned native implementation. Cross-system differences are reported, never silently labeled exact.')
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(summary=summary,loopspec_full_matrix_token_exact=result['loopspec_full_matrix_token_exact'],repeat_failures=[r for r in repeat_checks if not r['exact']]),indent=2))

if __name__=='__main__':main()
