"""Independent native, IPC, draft-forward, and greedy/commit gates for Inkling."""
import argparse
import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

ENGINE = '/homes/ruoxi07/experiments/inkling2-lcs-20261203/scripts'


def compare(a,b):
    a,b = a.float(),b.float()
    delta = a-b
    return {'exact':bool(torch.equal(a,b)), 'max_abs':float(delta.abs().max()),
            'relative_rmse':float(delta.square().mean().sqrt()/b.square().mean().sqrt().clamp_min(1e-12))}


def save(path,value):
    path.write_text(json.dumps(value,indent=2)+'\n')


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=['native','bridge','draft-spec','draft-standalone','decode'],required=True)
    p.add_argument('--model',default='/homes/ruoxi07/models/Inkling-2-Mini')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--reference',type=Path)
    p.add_argument('--draft',type=Path)
    p.add_argument('--config',type=Path)
    p.add_argument('--repo',type=Path)
    p.add_argument('--target-python')
    p.add_argument('--gpu',default='0')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(0)
    if a.stage=='native':
        sys.path.insert(0,ENGINE)
        import inkling2_standalone_engine as eng
        from transformers import PreTrainedTokenizerFast
        tokenizer=PreTrainedTokenizerFast.from_pretrained(a.model)
        ids=tokenizer.encode('The capital of France is Paris. Explain why the sky appears blue.',add_special_tokens=True)
        weights=eng.load_inkling2_weights(a.model,'cuda:0',io_path=str(a.output/'absent-io.pt'))
        plain=eng.prefill_prompt_with_taps(weights,ids,capture_taps=False)
        native=eng.prefill_prompt_with_taps(weights,ids,capture_taps=True)
        cache_exact={name:torch.equal(plain[name],native[name]) for name in
                     ('k_cache','v_cache','conv_k','conv_v','conv_attn','conv_mlp')}
        capture_unchanged=plain['next_tok']==native['next_tok'] and all(cache_exact.values())
        features=list(native['taps_5'])
        probe=torch.arange(2304,device='cuda').float().sin().bfloat16()[None]
        head=lambda x:30.0*torch.tanh(F.linear(x,weights.lm_head_w).float()/30.0)
        logits=head(features[-1][-1:].cuda())[0]
        row={'ids':ids,'taps':[5,17,23,41,48],'features':features,'capture_unchanged':capture_unchanged,
             'embedding':F.embedding(torch.tensor(ids,device='cuda'),weights.embed_w).cpu(),
             'head_sample':weights.lm_head_w[:64].cpu(),'head_probe':probe.cpu(),
             'head_projection':head(probe).cpu(),'logits':logits.cpu()}
        torch.save(row,a.output/'native.pt')
        save(a.output/'native-report.json',{'passed':capture_unchanged and int(logits.argmax())==plain['next_tok'],
             'cache_exact':cache_exact,'capture_unchanged':capture_unchanged,'input_ids':ids,
             'softcapped_argmax':int(logits.argmax()),'original_argmax':plain['next_tok']})
        assert capture_unchanged and int(logits.argmax())==plain['next_tok']
    elif a.stage=='bridge':
        from native_target import InklingDFlashTargetEngine
        ref=torch.load(a.reference,map_location='cpu',weights_only=True)
        engine=InklingDFlashTargetEngine(a.model,a.target_python,a.gpu,a.output/'worker.log',a.repo)
        try:
            engine.set_capture_layers(ref['taps'])
            ids=torch.tensor([ref['ids']]);mask=torch.ones_like(ids)
            output=engine.generate_dflash_data(ids,mask,mask,diagnostic=True)
            diagnostic=engine.diagnostic()
            fields={name:torch.equal(ref[name],diagnostic[name]) for name in
                    ('embedding','head_sample','head_probe','head_projection','logits')}
            features=[torch.equal(x,y) for x,y in zip(ref['features'],diagnostic['features'])]
            transport=torch.equal(output.hidden_states[0],torch.cat(ref['features'],-1))
            repeated=torch.equal(output.hidden_states,engine.generate_dflash_data(ids,mask,mask).hidden_states)
            report={'fields_exact':fields,'features_exact':features,'transport_exact':transport,
                    'second_request_exact':repeated,'provenance':engine.provenance}
            report['passed']=all(fields.values()) and all(features) and transport and repeated
            save(a.output/'bridge-report.json',report)
            assert report['passed'],report
        finally:engine.close()
    elif a.stage=='draft-spec':
        from transformers import Qwen3Config
        from specforge.modeling.draft.dflash import DFlashDraftModel
        from safetensors.torch import load_file,save_file
        if a.draft.exists():
            config=Qwen3Config(**json.loads((a.draft/'config.json').read_text()))
        else:
            config=Qwen3Config(**json.loads(a.config.read_text()))
        config._attn_implementation='sdpa'
        torch.set_default_dtype(torch.bfloat16)
        draft=DFlashDraftModel(config).cuda().eval()
        torch.set_default_dtype(torch.float32)
        if a.draft.exists():
            draft.load_state_dict(load_file(str(a.draft/'model.safetensors'),device='cuda'),strict=True)
        else:
            a.draft.mkdir(parents=True)
            config.save_pretrained(a.draft)
            save_file({k:v.cpu().contiguous() for k,v in draft.state_dict().items()},str(a.draft/'model.safetensors'))
        cases=[]
        for b,s in ((1,19),(2,31)):
            features=torch.randn(b,s,5*2304,device='cuda',dtype=torch.bfloat16)
            noise=torch.randn(b,16,2304,device='cuda',dtype=torch.bfloat16)
            context_positions=torch.arange(s,device='cuda')[None].expand(b,-1)
            noise_positions=torch.arange(s,s+16,device='cuda')[None].expand(b,-1)
            positions=torch.cat((context_positions,noise_positions),-1)
            lengths=torch.tensor([s-i*3 for i in range(b)],device='cuda')
            mask=torch.cat((torch.arange(s,device='cuda')[None]<lengths[:,None],
                            torch.ones(b,16,device='cuda',dtype=torch.bool)),-1)[:,None,None]
            result=draft(position_ids=positions,attention_mask=mask,noise_embedding=noise,target_hidden=features)
            cases.append({k:v.cpu() for k,v in {'features':features,'noise':noise,'context_positions':context_positions,
                          'noise_positions':noise_positions,'lengths':lengths,'result':result}.items()})
        torch.save(cases,a.output/'draft-reference.pt')
        save(a.output/'draft-spec-report.json',{'passed':True,'torch':torch.__version__,'cases':len(cases),
             'draft':str(a.draft),'semantics':'standard SpecForge SDPA forward; random inputs, no training/benchmark rows'})
    elif a.stage=='draft-standalone':
        from standard_dflash_standalone import StandardDFlash
        draft=StandardDFlash(a.draft,'cuda:0')
        cases=torch.load(a.reference,map_location='cuda:0',weights_only=True)
        report=[]
        for case in cases:
            kv=draft.project_context(case['features'],case['context_positions'])
            actual=draft(case['noise'],case['noise_positions'],kv,case['lengths'])
            error=compare(actual,case['result'])
            report.append(error)
        # Different Torch/SDPA versions may accumulate BF16 differently; quantify
        # every error and require <0.5% relative RMS, rather than claim bit parity.
        passed=all(r['relative_rmse']<.005 for r in report)
        save(a.output/'draft-standalone-report.json',{'passed':passed,'torch':torch.__version__,'cases':report,
             'tolerance_relative_rmse':.005})
        assert passed,report
    else:
        sys.path.insert(0,ENGINE)
        import inkling2_standalone_engine as eng
        from standard_dflash_standalone import StandardDFlash
        from inkling_dflash_decode import Decoder
        ref=torch.load(a.reference,map_location='cpu',weights_only=True)
        weights=eng.load_inkling2_weights(a.model,'cuda:0',io_path=str(a.output/'absent-io.pt'))
        pf=eng.prefill_prompt_with_taps(weights,ref['ids'],capture_taps=True)
        ar=Decoder(eng,weights,[pf],1)
        baseline=ar.generate(32)
        del ar
        import gc
        gc.collect();torch.cuda.empty_cache()
        draft=StandardDFlash(a.draft,'cuda:0')
        decoder=Decoder(eng,weights,[pf],1,draft)
        # The verifier must not mutate any committed KV or sconv before accept.
        cache=decoder.cache
        names=('k_cache','v_cache','conv_k','conv_v','conv_attn','conv_mlp')
        cache.k_cache[:,:,:,pf['length']:].zero_()
        cache.v_cache[:,:,:,pf['length']:].zero_()
        before={name:getattr(cache,name).clone() for name in names}
        decoder.graphs['draft'].replay();decoder.graphs['target'].replay()
        verifier_unchanged={name:torch.equal(value,getattr(cache,name)) for name,value in before.items()}
        commits=[]
        for n in (0,1,2,16):
            for name,value in before.items():getattr(cache,name).copy_(value)
            decoder.commit.fill_(n);decoder.graphs['commit'].replay()
            checks={}
            for name,raw in zip(names[2:],decoder.raw):
                expected=torch.cat((before[name],raw.permute(0,1,3,2)),-1)[...,n:n+3]
                checks[name]=torch.equal(expected,getattr(cache,name))
            length=pf['length']
            for name,raw in (('k_cache',decoder.ver_k),('v_cache',decoder.ver_v)):
                value=getattr(cache,name)
                checks[name]=torch.equal(value[:,:,:,:length],before[name][:,:,:,:length]) and torch.equal(
                    value[:,:,:,length:length+n],raw[:,:,:,:n]) and torch.equal(
                    value[:,:,:,length+n:],before[name][:,:,:,length+n:])
            commits.append({'n':n,'checks':checks,'passed':all(checks.values())})
        del before
        decoder.reset([pf]);candidate=decoder.generate(32)
        a_ids,b_ids=baseline['output_ids'][0],candidate['output_ids'][0]
        first=next((i for i,(x,y) in enumerate(zip(a_ids,b_ids)) if x!=y),None)
        report={'passed':all(verifier_unchanged.values()) and all(x['passed'] for x in commits) and a_ids==b_ids,
                'verifier_committed_state_unchanged':verifier_unchanged,'commit_checks':commits,
                'matched_requests':int(a_ids==b_ids),'num_requests':1,'first_divergence':first,
                'ar':baseline,'dflash':candidate}
        save(a.output/'decode-report.json',report)
        assert report['passed'],{'first_divergence':first,'commit_checks':commits}


if __name__=='__main__':main()
