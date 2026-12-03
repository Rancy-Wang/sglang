"""Export only completed, validated full training into a new HF directory."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
from safetensors import safe_open
from ouro_budget import validate_export_metadata
from assess_convergence import assess


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8<<20),b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--convergence-report',type=Path,required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError('Refusing to overwrite an existing delivered model')
    meta = json.loads((a.checkpoint/'checkpoint.json').read_text())
    data = json.loads((a.data/'manifest.json').read_text())
    assert data['complete'] and data['source_rows']==1420909 and data['counts']['heldout']>=512
    assert sha(a.data/'manifest.json')==meta['dataset_manifest_sha256']
    metrics = [json.loads(line) for line in (a.run/'metrics.jsonl').read_text().splitlines()]
    complete = [x for x in metrics if x['event']=='training_schedule_complete'][-1]
    assert complete['mode']=='full' and complete['global_step']==meta['global_step']
    validation = [x for x in metrics if x['event']=='validation']
    validate_export_metadata(meta, data, validation[-1])
    assert all(math.isfinite(x['loss_example_mean']) for x in validation)
    convergence = json.loads(a.convergence_report.read_text())
    # Export the user-authorized exact budget, preserving any unmet plateau
    # criterion explicitly instead of falsely declaring convergence or adding steps.
    actual_assessment = assess(metrics)
    assert all(convergence.get(k) == v for k,v in actual_assessment.items())
    assert convergence['checks']['budget_complete']
    assert convergence['checks']['finite_loss_and_gradients']
    assert convergence['metrics_sha256']==sha(a.run/'metrics.jsonl')
    assert convergence['global_step']==meta['global_step']
    config = json.loads((a.checkpoint/'config.json').read_text())
    assert config['num_hidden_layers']==5 and config['block_size']==16
    assert config['architectures']==['DFlashDraftModel']
    taps = config['dflash_config']['target_layer_ids']
    with safe_open(a.checkpoint/'model.safetensors',framework='pt',device='cpu') as f:
        assert tuple(f.get_slice('fc.weight').get_shape()) == (config['hidden_size'],len(taps)*config['hidden_size'])
        for i in range(5):
            assert f'layers.{i}.self_attn.q_proj.weight' in f.keys()
    startup = [x for x in metrics if x['event']=='start'][0]
    target = [x for x in metrics if x['event']=='target_io_gate'][0]
    assert all(target['checks'].values())
    # Staging lives next to the destination; rename publishes a complete set.
    staging = a.output.with_name(a.output.name+'.staging')
    staging.mkdir(parents=True,exist_ok=False)
    for name in ('config.json','model.safetensors'):
        shutil.copy2(a.checkpoint/name,staging/name)
        (staging/name).chmod(0o644)
        assert sha(a.checkpoint/name)==sha(staging/name)
    shutil.copy2(a.convergence_report,staging/'convergence-report.json')
    kind = data['kind']
    manifest = {'format':'HF/SGLang DFlashDraftModel','training_budget_complete':True,
        'full_dataset_traversal':False, 'budget_profile':meta['budget_profile'],
        'global_step':meta['global_step'], 'max_steps':meta['max_steps'],
        'global_batch_size':meta['global_batch_size'], 'consumed_samples':meta['consumed_samples'],
        'completed_epochs':0, 'source_coverage_fraction':meta['consumed_samples']/data['counts']['train'],
        'budget_note':'Historical Ouro-aligned 10000 updates from the shuffled full source; not six-epoch traversal.',
        'sglang_sha':startup['sglang_sha'],'specforge_sha':startup['specforge_sha'],
        'training_torch':startup['torch'],'target_provenance':target['target_provenance'],
        'saved_tensor_offload':startup.get('saved_tensor_offload','none'),
        'target_layer_ids':taps,'block_size':16,'num_hidden_layers':5,
        'mask_token_id':config['dflash_config']['mask_token_id'],
        'feature_semantics':('logical visit INPUT at 5/17/23/41; final normalized OUTPUT at 48' if kind=='inkling' else 'zero-based full-depth unrolled block OUTPUT before extra stage/final norm'),
        'target_depth':{'inkling':{'num_passes':3,'effective_layers':48},'raven':{'R':32,'effective_layers':200,'recurrent_init_mode':'position'},'huginn':{'R':32,'effective_layers':132,'recurrent_init_mode':'position'}}[kind],
        'target_io_semantics':('original embed_norm folded into BF16 embedding; unpadded unembed 200058; FP32 softcap30' if kind=='inkling' else 'checkpoint embedding times original embed_scale; original tied/untied raw head'),
        'training':{'loss_type':'dflash','loss_decay_gamma':7.0,'num_anchors':512,'lr':6e-4,'warmup_ratio':.04,
                    'warmup_steps':400,'lr_scheduler':'cosine','total_steps':10000,
                    'max_grad_norm':1.0,'dtype':'bfloat16','world_size':meta['world_size'],
                    'producer_count':meta['producer_count'],'topology':meta['topology'],
                    'fsdp_sharding':'SHARD_GRAD_OP','batch_size':meta['batch_size'],'accumulation':1},
        'source_dataset_sha256':data['source_sha256'],'dataset_manifest_sha256':sha(a.data/'manifest.json'),
        'dataset_counts':data['counts'],'fixture_hashes':data['fixtures'],
        'last_validation':validation[-1],'convergence_report':convergence,
        'training_log':str(a.run/'metrics.jsonl'),'training_log_sha256':sha(a.run/'metrics.jsonl'),
        'checkpoint':str(a.checkpoint),'artifact_sha256':{name:sha(staging/name) for name in ('config.json','model.safetensors')}}
    (staging/'export-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (staging/'export-manifest.json').chmod(0o644)
    staging.rename(a.output)
    print(json.dumps({'path':str(a.output),'sha256':{name:sha(a.output/name) for name in ('config.json','model.safetensors','export-manifest.json')}},indent=2))


if __name__=='__main__':
    main()
