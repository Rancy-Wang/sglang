"""Bundle this experiment's evidence only after all required gates pass.

The evidence directory contains the downloaded, unchanged remote artifacts,
four-system-matrix.json, cross-system-tokens.json and the two local streaming
CPU profile analyses. Large raw logs remain outside Git.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent
SYSTEMS={'ar','fixed','dflash','loopcache'}


def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):digest.update(block)
    return digest.hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--remote-root',default='/homes/ruoxi07/experiments/loopspec/2026-12-01-gpu-metadata')
    p.add_argument('--analysis-checkout',default='/homes/ruoxi07/repo/sglang-gpu-metadata-report')
    a=p.parse_args();root=a.root.resolve();remote=Path(a.remote_root)
    read=lambda name:json.loads((root/name).read_text())
    data=read('four-system-matrix.json');correct=read('invariant-correctness-r5.json');tokens=read('cross-system-tokens.json');cleanup=read('final-gpu-cleanup.json')
    assert set(data['systems'])==SYSTEMS and data['all_cells_accounted']
    grid={(s,l,b) for s in SYSTEMS for l in (2048,4096) for b in (1,2,4,8,16,32)}
    assert len(data['cells'])==48 and {(r['system'],r['length'],r['bs']) for r in data['cells']}==grid
    assert correct['passed'] and tokens['loopspec_full_matrix_token_exact']
    assert all(r['exact'] for r in tokens['repeat_checks'])
    assert cleanup['passed'] and {g['index'] for g in cleanup['gpus']}=={4,5}
    assert all(g['memory_mib']==0 for g in cleanup['gpus']) and not cleanup['gpu_processes'].strip()
    uuids={g['uuid'] for g in cleanup['gpus']}
    fixture=read('inputs.json');model=read('model-config-evidence.json')
    assert model['config']['total_ut_steps']==4
    assert fixture['sampling']==dict(temperature=0,top_k=1,ignore_eos=True,stop=[],max_new_tokens=512)
    for length in (2048,4096):
        rows=fixture['input_ids'][str(length)]
        assert len(rows)==32 and all(len(r)==length for r in rows) and len({tuple(r) for r in rows})==32
    for system,meta in data['systems'].items():
        launch=meta['launch'];cmd=launch['command'];folder=root/'matrix'/Path(meta['directory']).name
        assert {r[1].strip() for r in list(csv.reader(launch['gpu'].splitlines()))[1:]}==uuids
        assert cmd[cmd.index('--tp-size')+1]=='2' and cmd[cmd.index('--dtype')+1]=='bfloat16'
        assert cmd[cmd.index('--model-path')+1]==fixture['model_path']
        assert '--quantization' not in cmd and '--kv-cache-dtype' not in cmd
        if system!='loopcache':
            assert launch['math_profile']=='invariant' and 'cuda graph: True' in (folder/'server.log').read_text()
        else:
            assert launch['math_profile']=='native' and cmd[cmd.index('--loopcache-method')+1]=='3'
        meta['local_evidence_copy']=str(folder)
        meta['directory']=str(remote/'matrix'/folder.name)
    outer={k:read(n) for k,n in [('orig','orig-profile-r3.json'),('fixed','fixed-profile-r5.json')]}
    assert len(outer['fixed'])==4 and all(r['median_under_0_3_ms'] for r in outer['fixed'] if r['bs']==8)
    cpu={k:read(f'{k}-profiler-cpu.json') for k in ('orig','fixed')}
    for key,rows in cpu.items():
        assert len(rows)==4
        for row in rows:
            reference=next(r for r in outer[key] if (r['bs'],r['tp_rank'])==(row['bs'],row['tp_rank']))
            assert row['cpu_outer_instrumented']==reference['cpu'] and row['gpu_stream']==reference['gpu_stream']
            for field in ('trace','metadata'):
                local=Path(row[field]).resolve()
                row[field+'_sha256']=sha(local)
                row[field]=str(remote/local.relative_to(root))
    oracles={k:read(n) for k,n in [('cuda_graph','cuda-oracle-r4.json'),('cuda_eager','cuda-oracle-r4-eager.json')]}
    assert all(r['passed'] and r['cuda'] for r in oracles.values())
    data.update(schema_version=1,task_id='2026-12-01-gpu-metadata',rounds_used=6,
                analysis_checkout=a.analysis_checkout,
                analysis_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=HERE,text=True).strip(),
                analysis_scripts_sha256={f.name:sha(f) for f in sorted(HERE.glob('*.py'))},
                status_counts=dict(Counter(r['status'] for r in data['cells'])),
                correctness=correct,cross_system_token_audit=tokens,lifecycle_oracles=oracles,
                prepare_rows_profiles=outer,profiler_cpu_annotations=cpu,final_gpu_cleanup=cleanup,
                model_config_evidence=model,
                input_fixture=dict(path=str(remote/'inputs.json'),sha256=sha(root/'inputs.json'),sampling=fixture['sampling'],dataset_sha256=fixture['dataset_sha256']),
                native_correctness=json.loads((HERE/'native-correctness.json').read_text()),
                acceptance_scope='LoopSpec token/acceptance exactness uses the recorded invariant math configuration; four-system results require aligned lengths, not cross-implementation token equality. Native failures and all cross-system divergences are retained. prepare_rows gate is BS8 CPU/GPU stream medians, not a bound on every step.',
                acceptance_gates_passed=True)
    a.output.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(dict(passed=True,status_counts=data['status_counts'],analysis_commit=data['analysis_commit']),indent=2))


if __name__=='__main__':main()
