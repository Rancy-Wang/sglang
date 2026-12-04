"""Round-one CPU, target alignment, upstream export, and IB collectives gates."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
import torch
from common import TARGET,TAPS,ROOT,make_draft,make_objective,save,sha,require_environment

def main():
    require_environment()
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['cpu','target','nccl'])
    p.add_argument('--output',type=Path,required=True);p.add_argument('--gpu',default='0')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if a.mode=='cpu':
        from specforge.config.draft.codec import parse_draft
        from specforge.modeling import build_draft_model
        from specforge.checkpoint.formats.sglang.converters import dflash2
        config=parse_draft(json.loads(Path(__file__).with_name('ouro-dflash2.json').read_text()),target_config=None)
        model=build_draft_model(config,device='meta',dtype=torch.bfloat16)
        converted=dflash2(config)
        assert converted['architectures']==['DFlash2DraftModel']
        assert converted['dflash_config']['block_size']==8
        assert converted['dflash_config']['target_layer_ids']==TAPS
        names={k:tuple(v.shape) for k,v in model.state_dict().items()}
        assert any('candidate_selector' in n for n in names)
        assert any('conv' in n for n in names)
        save(a.output/'cpu.json',{'passed':True,'serving_config':converted,'weights':names})
    elif a.mode=='target':
        from transformers import AutoTokenizer
        from capture import Capture
        from specforge.checkpoint.draft_dir import save_draft
        tok=AutoTokenizer.from_pretrained(TARGET,trust_remote_code=True)
        ids=tok.apply_chat_template([{'role':'user','content':'Compute 2 + 2 and explain briefly.'}],tokenize=True,enable_thinking=True,add_generation_prompt=True,return_dict=False)
        batch={'input_ids':torch.tensor([ids]),'attention_mask':torch.ones(1,len(ids),dtype=torch.long),'loss_mask':torch.ones(1,len(ids))}
        capture=Capture(a.gpu,a.output/'capture.log',max_length=8192)
        try:
            features=capture(batch,diagnostic=True);reference=capture.diagnostic();repeat=capture(batch)
            exact=torch.equal(features[0],reference['features']) and torch.equal(features,repeat)
            draft=make_draft('cuda',backend='flex_attention')
            with torch.no_grad():
                embedding=draft.embed_tokens(batch['input_ids'].cuda())[0].cpu()
                head=draft.lm_head(reference['probe'].cuda()).cpu()
            assert exact and torch.equal(embedding,reference['embedding']) and torch.equal(head,reference['head_projection'])
            objective=make_objective(draft,anchors=8,chunk=8)
            inputs={k:v.cuda() for k,v in batch.items()};inputs['hidden_states']=features.cuda()
            torch.manual_seed(42)
            result=objective(inputs,step=0,total_steps=100)
            result.loss.backward()
            assert torch.isfinite(result.loss)
            assert all(torch.isfinite(p.grad).all() for p in draft.parameters() if p.grad is not None)
            save_draft(draft,a.output/'canonical')
            command=[os.environ['D2_PYTHON'],'-m','specforge.cli','export','--converter','sglang','--checkpoint',str(a.output/'canonical'),'--target-model',TARGET,'--output-dir',str(a.output/'serving')]
            subprocess.run(command,check=True,stdout=(a.output/'export.log').open('w'),stderr=subprocess.STDOUT)
            serving=json.loads((a.output/'serving/config.json').read_text())
            assert serving['architectures']==['DFlash2DraftModel']
            report={'passed':True,'transport_exact':exact,'embedding_exact':True,'head_exact':True,
                'layer_hook_exact':reference['hook_exact'],'layer_calls':reference['calls'],
                'capture_logits_unchanged':reference['capture_logits_unchanged'],'taps':TAPS,'total_ut_steps':4,
                'input_ids':ids,'smoke_loss':float(result.loss),'export_command':command,
                'artifacts':{str(f.relative_to(a.output)):sha(f) for d in ['canonical','serving'] for f in (a.output/d).iterdir() if f.is_file()}}
            save(a.output/'target.json',report);print(json.dumps(report),flush=True)
        finally:capture.close()
    else:
        import torch.distributed as dist
        from datetime import timedelta
        local=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(local)
        dist.init_process_group('nccl',timeout=timedelta(seconds=180))
        rank=dist.get_rank();world=dist.get_world_size()
        try:
            x=torch.full((16*1024*1024,),float(rank+1),device='cuda')
            for _ in range(3):dist.all_reduce(x);x.fill_(rank+1)
            torch.cuda.synchronize();start=time.perf_counter()
            for _ in range(10):x.fill_(rank+1);dist.all_reduce(x)
            torch.cuda.synchronize();elapsed=time.perf_counter()-start
            assert bool((x==world*(world+1)/2).all())
            save(a.output/f'nccl-rank{rank}.json',{'passed':True,'rank':rank,'world_size':world,
                'hostname':__import__('socket').gethostname(),'gpu':torch.cuda.get_device_name(local),
                'seconds_per_64MiB_allreduce':elapsed/10,'socket_ifname':os.environ.get('NCCL_SOCKET_IFNAME'),
                'hca':os.environ.get('NCCL_IB_HCA'),'torch':torch.__version__,'nccl_version':torch.cuda.nccl.version()})
            dist.barrier()
        finally:dist.destroy_process_group()

if __name__=='__main__':main()
