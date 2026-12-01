"""Independent segmented HF-weight forward; no model.forward/core-forward calls.

Keys are post-RoPE, indexed by native block id: P+r*L+l, prelude i,
coda -1-i. Replacement changes reads of old positions only, never current KV.
"""
import importlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import bias as attn_bias


class Bank:
    def __init__(self, parent=None, limit=None):
        self.data = {}
        self.parent = parent
        self.limit = limit

    def get(self, slot, end):
        if end == 0:
            return None
        if slot in self.data:
            k, v = self.data[slot]
        elif self.parent is not None:
            assert self.limit is None or end <= self.limit
            return self.parent.get(slot, end)
        else:
            raise KeyError((slot, end, 'unmaterialized KV'))
        assert k.shape[-2] >= end, (slot, k.shape, end)
        return k[..., :end, :], v[..., :end, :]

    def put(self, slot, start, k, v):
        old = self.get(slot, start)
        self.data[slot] = (k, v) if old is None else (
            torch.cat((old[0], k), dim=-2), torch.cat((old[1], v), dim=-2))

    def crop(self, end):
        self.data = {s: (k[..., :end, :], v[..., :end, :]) for s, (k, v) in self.data.items()}


class Engine:
    def __init__(self, model):
        self.model = model
        self.tr = model.transformer
        self.cfg = model.config
        self.P = len(self.tr.prelude)
        self.L = len(self.tr.core_block)
        self.C = len(self.tr.coda)
        self.R = 32
        self.huginn = hasattr(model, 'freqs_cis')
        self.module = importlib.import_module(type(model).__module__)
        assert self.cfg.mean_recurrence == self.R
        assert getattr(self.cfg, 'test_time_noise', 0) == 0

    def block(self, block, x, freqs, slot, bank, start, read_slot=None):
        b, n, e = x.shape
        a = block.attn
        q, k, v = a.Wqkv(block.norm_1(x)).split(a.chunks, dim=2)
        q = q.view(b, n, a.n_head, a.head_dim)
        k = k.view(b, n, a.n_kv_heads, a.head_dim)
        v = v.view(b, n, a.n_kv_heads, a.head_dim)
        if self.cfg.qk_bias:
            qb, kb = a.qk_bias.split(1, dim=0)
            q, k = (q + qb).to(q.dtype), (k + kb).to(k.dtype)
        if self.huginn:
            q, k = self.module.apply_rotary_emb_complex_like(q, k, freqs_cis=freqs)
            q, k = q.transpose(1, 2), k.transpose(1, 2)
        else:
            q, k = q.transpose(1, 2), k.transpose(1, 2)
            q, k = self.module.apply_rotary_pos_emb(q, k, *freqs)
        v = v.transpose(1, 2)
        past = bank.get(slot if read_slot is None else read_slot, start)
        bank.put(slot, start, k, v)
        if past is not None:
            k, v = torch.cat((past[0], k), -2), torch.cat((past[1], v), -2)
        kwargs = {} if self.huginn else {'enable_gqa': True}
        if n < k.shape[-2]:
            if n > 1:
                y = F.scaled_dot_product_attention(q, k, v, attn_bias.causal_lower_right(n, k.shape[-2]), dropout_p=0.0, **kwargs)
            else:
                y = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False, **kwargs)
        else:
            y = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=True, **kwargs)
        y = a.proj(y.transpose(1, 2).reshape(b, n, e).contiguous())
        if self.huginn:
            x = block.norm_2(y + x)
            return block.norm_4(block.mlp(block.norm_3(x)) + x)
        x = y + x
        return block.mlp(block.norm_2(x)) + x

    def prelude(self, ids, bank, start=0, states=None):
        x = self.tr.wte(ids)
        if self.model.emb_scale != 1:
            x = x * self.model.emb_scale
        positions = torch.arange(start, start + ids.shape[1], device=ids.device)
        freqs = self.model.freqs_cis[:, positions] if self.huginn else self.model.rotary_emb(x, positions[None])
        for i, block in enumerate(self.tr.prelude):
            x = self.block(block, x, freqs, i, bank, start)
        # Preserve the exact checkpoint initializer and its RNG consumption.
        h = self.model.initialize_state(x) if states is None else states.clone()
        return h, x, freqs

    def tick(self, h, injected, freqs, r, bank, start, source=None):
        h = self.tr.adapter(torch.cat((h, injected.to(h.device)), dim=-1))
        for l, block in enumerate(self.tr.core_block):
            src = r if source is None else source(r, l)
            h = self.block(block, h, freqs, self.P + r*self.L + l,
                           bank, start, self.P + src*self.L + l)
        return h

    def readout(self, h, freqs, bank, start):
        if self.huginn:
            h = self.tr.ln_f(h)
        for i, block in enumerate(self.tr.coda):
            h = self.block(block, h, freqs, -1-i, bank, start)
        return self.model.lm_head(self.tr.ln_f(h)).float()

    @torch.inference_mode()
    def forward(self, ids, bank, start=0, depth=32, source=None, states=None):
        h, injected, freqs = self.prelude(ids, bank, start, states)
        for r in range(depth):
            h = self.tick(h, injected, freqs, r, bank, start, source)
        return self.readout(h, freqs, bank, start)


def load_prompts(tokenizer, path, count=4):
    rows = json.loads(Path(path).read_text())['rows'][:count]
    out = []
    for row in rows:
        messages = [{'role': 'user', 'content': 'Question: ' + row['problem'] + '\nAnswer:'}]
        if tokenizer.chat_template:
            rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            ids = tokenizer.encode(rendered, add_special_tokens=False)
            template_kind = 'checkpoint chat template'
        else:
            rendered = messages[0]['content']
            ids = tokenizer.encode(rendered, add_special_tokens=True)
            template_kind = 'base-model Question/Answer completion; checkpoint has no chat template'
        out.append({'id': row['id'], 'problem': row['problem'], 'messages': messages,
                    'rendered': rendered, 'input_ids': ids, 'template_kind': template_kind})
    return out
