"""Exact token, length and acceptance comparison; never hides first divergence."""
import argparse
import json
from pathlib import Path
import re


def read(path):
    return json.loads(Path(path).read_text())


def counts(directory):
    result={}
    pattern=r'LoopSpec rid=(\S+) cycles=(\d+) reused=(\d+) restarts=(\d+) accepted=(\[[^\]]+\]) rejected=(\d+) proposed=(\[[^\]]+\]) tested=(\[[^\]]+\])'
    for match in re.finditer(pattern,(directory/'server.log').read_text()):
        rid,cycles,reused,restarts,accepted,rejected,proposed,tested=match.groups()
        if rid.startswith(('orig-b','fixed-b')):
            key=rid.split('-',1)[1]
            row=dict(cycles=int(cycles),reused=int(reused),restarts=int(restarts),accepted=json.loads(accepted),rejected=int(rejected),proposed=json.loads(proposed),tested=json.loads(tested))
            if key in result:
                assert result[key]==row,('TP ranks disagree',key)
            result[key]=row
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--ar',type=Path,required=True);p.add_argument('--orig',type=Path,required=True);p.add_argument('--fixed',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();cases=[]
    for bs in (1,8):
        for rep in range(2):
            label=f'b{bs}-r{rep}'
            groups={name:read(getattr(a,name)/(label+'.json')) for name in ('ar','orig','fixed')}
            for i in range(bs):
                row=dict(case=label,index=i,comparisons={})
                for left,right in (('ar','orig'),('ar','fixed'),('orig','fixed')):
                    x,y=(groups[n][i]['output_ids'] for n in (left,right))
                    first=next((j for j,(u,v) in enumerate(zip(x,y)) if u!=v),None)
                    same=x==y and len(x)==128
                    row['comparisons'][left+'_'+right]=dict(exact=same,lengths=[len(x),len(y)],first_difference=first,tokens=None if first is None else [x[first],y[first]])
                cases.append(row)
    orig,fixed=counts(a.orig),counts(a.fixed)
    accept=dict(complete=len(orig)==18 and len(fixed)==18,exact=orig==fixed,orig=orig,fixed=fixed)
    result=dict(passed=all(c['exact'] for row in cases for c in row['comparisons'].values()) and accept['complete'] and accept['exact'],cases=cases,acceptance=accept)
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(passed=result['passed'],acceptance_complete=accept['complete'],acceptance_exact=accept['exact'],failed=[r for r in cases if not all(c['exact'] for c in r['comparisons'].values())]),indent=2))
    raise SystemExit(0 if result['passed'] else 1)

if __name__=='__main__':main()
