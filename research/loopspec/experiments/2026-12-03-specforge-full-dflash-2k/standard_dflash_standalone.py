"""Standard five-layer SpecForge DFlash inference, without HF-version coupling.

This loads the actual exported HF tensors; it does not use Inkling's official
MTP or historical three-layer block-diffusion adapters. Target I/O is supplied
by the validated standalone target, including its folded embedding norm.
"""
import json
import ast
import inspect
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F
from safetensors.torch import load_file


def install_block16_attention(eng):
    """Extend the original Q<=9 attention tile locally, without editing its file.

    Inkling has three Q heads per KV head: Q16 needs 48 rows, padded to 64.
    The original max-32 selection silently leaves 16 rows unwritten. All
    original Q1/Q3/Q8/Q9 paths retain exactly their previous tile dimensions.
    """
    if getattr(eng._run_layer, '_dflash_full_gqa_rows', False):
        return
    tree = ast.parse(inspect.getsource(eng._run_layer))
    replacements = []
    class Tile(ast.NodeTransformer):
        def visit_Assign(self, node):
            if any(isinstance(t, ast.Name) and t.id == 'M_PAD' for t in node.targets):
                node.value = ast.parse('max(16, triton.next_power_of_2(GQA_GROUP * Q))', mode='eval').body
                replacements.append(node)
            return node
    tree = ast.fix_missing_locations(Tile().visit(tree))
    assert len(replacements) == 1, 'Original engine attention selection changed; review adapter'
    namespace = dict(eng._run_layer.__globals__)
    exec(compile(tree, inspect.getsourcefile(eng._run_layer), 'exec'), namespace)
    function = namespace['_run_layer']
    function._dflash_full_gqa_rows = True
    eng._run_layer = function


def rms(x, weight, eps):
    value = x.float()
    value = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + eps)
    return value.to(x.dtype) * weight


class StandardDFlash(nn.Module):
    def __init__(self, directory, device):
        super().__init__()
        directory = Path(directory)
        self.config = json.loads((directory/'config.json').read_text())
        c = self.config
        if c['architectures'] != ['DFlashDraftModel'] or c['num_hidden_layers'] != 5 or c['block_size'] != 16:
            raise ValueError('This task requires a standard five-layer block16 DFlash export')
        self.eps = c['rms_norm_eps']
        self.n_heads, self.n_kv, self.dim = c['num_attention_heads'], c['num_key_value_heads'], c['head_dim']
        self.mask_token_id = c['dflash_config']['mask_token_id']
        self.taps = c['dflash_config']['target_layer_ids']
        self.weights = load_file(str(directory/'model.safetensors'), device=str(device))
        expected = {'fc.weight', 'hidden_norm.weight', 'norm.weight'}
        for i in range(5):
            expected |= {f'layers.{i}.{suffix}' for suffix in (
                'input_layernorm.weight','post_attention_layernorm.weight',
                'self_attn.q_proj.weight','self_attn.k_proj.weight','self_attn.v_proj.weight',
                'self_attn.o_proj.weight','self_attn.q_norm.weight','self_attn.k_norm.weight',
                'mlp.gate_proj.weight','mlp.up_proj.weight','mlp.down_proj.weight')}
        if set(self.weights) != expected:
            raise ValueError({'missing':sorted(expected-set(self.weights)), 'unexpected':sorted(set(self.weights)-expected)})
        self.weights = {k:v.to(torch.bfloat16) for k,v in self.weights.items()}
        theta = (c.get('rope_parameters') or {}).get('rope_theta', c.get('rope_theta', 10000.0))
        self.inv_freq = 1.0 / (theta ** (torch.arange(0,self.dim,2,device=device,dtype=torch.float32)/self.dim))

    def rope(self, x, positions):
        angles = positions.float()[..., None] * self.inv_freq
        angles = torch.cat((angles, angles), -1)
        cos, sin = angles.cos().to(x.dtype)[:,None], angles.sin().to(x.dtype)[:,None]
        a, b = x.chunk(2, -1)
        return x*cos + torch.cat((-b, a), -1)*sin

    def project_context(self, features, positions):
        c = self.weights
        target = rms(F.linear(features, c['fc.weight']), c['hidden_norm.weight'], self.eps)
        b, s, _ = target.shape
        result = []
        for i in range(5):
            prefix = f'layers.{i}.self_attn.'
            key = F.linear(target, c[prefix+'k_proj.weight']).view(b,s,self.n_kv,self.dim)
            key = rms(key, c[prefix+'k_norm.weight'], self.eps).transpose(1,2)
            key = self.rope(key, positions)
            value = F.linear(target, c[prefix+'v_proj.weight']).view(b,s,self.n_kv,self.dim).transpose(1,2)
            result.append((key, value))
        return result

    def forward(self, noise_embedding, positions, context_kv, context_lengths=None):
        hidden = noise_embedding
        b, qlen, _ = hidden.shape
        for i, (context_k, context_v) in enumerate(context_kv):
            prefix = f'layers.{i}.'
            c = self.weights
            x = rms(hidden, c[prefix+'input_layernorm.weight'], self.eps)
            q = F.linear(x, c[prefix+'self_attn.q_proj.weight']).view(b,qlen,self.n_heads,self.dim)
            q = rms(q, c[prefix+'self_attn.q_norm.weight'], self.eps).transpose(1,2)
            key = F.linear(x,c[prefix+'self_attn.k_proj.weight']).view(b,qlen,self.n_kv,self.dim)
            key = rms(key,c[prefix+'self_attn.k_norm.weight'],self.eps).transpose(1,2)
            value = F.linear(x,c[prefix+'self_attn.v_proj.weight']).view(b,qlen,self.n_kv,self.dim).transpose(1,2)
            q, key = self.rope(q,positions), self.rope(key,positions)
            key, value = torch.cat((context_k,key),-2), torch.cat((context_v,value),-2)
            mask = None
            if context_lengths is not None:
                prefix_mask = torch.arange(context_k.shape[-2],device=hidden.device)[None] < context_lengths[:,None]
                keep = torch.cat((prefix_mask,torch.ones((b,qlen),device=hidden.device,dtype=torch.bool)),-1)
                mask = keep[:,None,None,:]
            attn = F.scaled_dot_product_attention(q,key,value,attn_mask=mask,
                    dropout_p=0.0,is_causal=False,scale=self.dim**-.5,enable_gqa=True)
            attn = attn.transpose(1,2).reshape(b,qlen,self.n_heads*self.dim)
            hidden = hidden + F.linear(attn,c[prefix+'self_attn.o_proj.weight'])
            x = rms(hidden,c[prefix+'post_attention_layernorm.weight'],self.eps)
            gated = F.silu(F.linear(x,c[prefix+'mlp.gate_proj.weight'])) * F.linear(x,c[prefix+'mlp.up_proj.weight'])
            hidden = hidden + F.linear(gated,c[prefix+'mlp.down_proj.weight'])
        return rms(hidden,self.weights['norm.weight'],self.eps)


def full_target_with_taps(eng, weights, cache, work, tokens, positions, prefix_lengths,
                          tail_mask, taps_out, **kwargs):
    """Capture exactly the same logical visit inputs as native prefill.

    Scoped Python hook is executed while constructing/capturing the graph; graph
    replay only executes the tensor copies. No original engine file is changed.
    """
    original = eng._run_layer
    tap_slot = {5:0,17:1,29:2,47:3}
    def layer(lw, slot, hidden, *args, **kw):
        if slot in tap_slot:
            taps_out[:,:,tap_slot[slot]].copy_(hidden)
        return original(lw,slot,hidden,*args,**kw)
    eng._run_layer = layer
    try:
        eng.forward_full_48_step(weights,cache,work,tokens,positions,prefix_lengths,tail_mask,**kwargs)
        taps_out[:,:,4].copy_(work.final_h)
    finally:
        eng._run_layer = original
