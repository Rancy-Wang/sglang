"""Compare unchanged SpecForge loss/gradients with and without CPU saved tensors."""
import argparse
import contextlib
import json
from pathlib import Path

import torch
from transformers import Qwen3Config
from specforge.modeling.draft.dflash import DFlashDraftModel
from training_components import ObservedDFlash, load_target_io


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.parent.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(42)
    config=Qwen3Config(**json.loads(a.config.read_text()));config._attn_implementation='flex_attention'
    torch.set_default_dtype(torch.bfloat16)
    draft=DFlashDraftModel(config).cuda()
    torch.set_default_dtype(torch.float32)
    draft.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    embedding,head=load_target_io('/homes/ruoxi07/models/Inkling-2-Mini','inkling','cuda:0',
        inkling_io='/homes/ruoxi07/experiments/inkling2-lcs-20261203/target_io.pt')
    model=ObservedDFlash(draft_model=draft,target_lm_head=head,target_embed_tokens=embedding,
        mask_token_id=draft.mask_token_id,block_size=16,attention_backend='flex_attention',
        num_anchors=512,loss_decay_gamma=7.0,loss_type='dflash')
    ids=torch.randint(0,190000,(1,128),device='cuda')
    features=torch.randn(1,128,11520,device='cuda',dtype=torch.bfloat16)
    mask=torch.ones_like(ids,dtype=torch.float32)
    outputs=[];gold=None;gradient_checks={}
    for offload in (False,True):
        model.zero_grad(set_to_none=True);torch.manual_seed(314)
        ctx=torch.autograd.graph.save_on_cpu(pin_memory=True) if offload else contextlib.nullcontext()
        with ctx:loss,acc,metrics=model(ids,features,mask)
        loss.backward()
        outputs.append({'loss':float(loss.detach()),'accuracy':float(acc)})
        current={name:param.grad.detach().cpu().clone() for name,param in draft.named_parameters()}
        if gold is None:gold=current
        else:
            for name,value in current.items():
                gradient_checks[name]={'exact':torch.equal(value,gold[name]),
                    'max_abs':float((value.float()-gold[name].float()).abs().max())}
        del loss,acc,current
    passed=outputs[0]==outputs[1] and all(x['exact'] for x in gradient_checks.values())
    a.output.write_text(json.dumps({'passed':passed,'torch':torch.__version__,'outputs':outputs,
        'parameter_gradients':gradient_checks,'semantics':'all original SpecForge loss, anchors and gradient checkpoint math unchanged'},indent=2)+'\n')
    assert passed


if __name__=='__main__':main()
