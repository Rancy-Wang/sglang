"""Auditable frozen target I/O, mmap dataset, and validation observations.

Training loss remains SpecForge OnlineDFlashModel.forward unchanged. Validation
position statistics are teacher-forced agreement, NOT measured decode acceptance.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from safetensors import safe_open
from specforge.core.dflash import OnlineDFlashModel


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def checkpoint_tensor(root, key):
    root = Path(root)
    index = root / 'model.safetensors.index.json'
    files = ([root / json.loads(index.read_text())['weight_map'][key]]
             if index.exists() else sorted(root.glob('*.safetensors')))
    for path in files:
        with safe_open(path, framework='pt', device='cpu') as f:
            if key in f.keys():
                return f.get_tensor(key)
    raise KeyError(f'Missing required target tensor {key} in {root}')


class ScaledEmbedding(nn.Module):
    def __init__(self, weight, scale):
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.scale = scale

    def forward(self, ids):
        return torch.nn.functional.embedding(ids, self.weight) * self.scale


class FrozenHead(nn.Module):
    def __init__(self, weight, softcap=None):
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.softcap = softcap

    def forward(self, hidden):
        logits = torch.nn.functional.linear(hidden, self.weight)
        if self.softcap is not None:
            logits = self.softcap * torch.tanh(logits.float() / self.softcap)
        return logits


def load_target_io(model, kind, device, inkling_io=None):
    raw = json.loads((Path(model) / 'config.json').read_text())
    if kind == 'inkling':
        if inkling_io is None:
            raise ValueError('Inkling needs independently verified folded target I/O')
        # This artifact must be produced/checked against the loaded standalone
        # target, including embed_norm and padded-vocabulary trimming.
        io = torch.load(inkling_io, map_location='cpu', weights_only=True)
        embedding, head = io['embed_tokens'], io['lm_head']
        scale, softcap = 1.0, 30.0
        if head.shape != (200058, 2304) or embedding.shape != (201024, 2304):
            raise ValueError('Unexpected Inkling target I/O shape')
    else:
        embedding = checkpoint_tensor(model, 'transformer.wte.weight')
        head = embedding if raw['tie_embeddings'] else checkpoint_tensor(model, 'lm_head.weight')
        scale = float(raw['init_values']['embed_scale'])
        softcap = None
        expected = (raw['vocab_size'], raw['n_embd'])
        if tuple(embedding.shape) != expected or tuple(head.shape) != expected:
            raise ValueError('Target I/O shape does not match raw checkpoint config')
    embedding = embedding.to(device=device, dtype=torch.bfloat16)
    head = embedding if head is embedding else head.to(device=device, dtype=torch.bfloat16)
    # Restore actual storage tying (the conversion above changes object identity).
    if kind != 'inkling' and raw['tie_embeddings']:
        head = embedding
    return ScaledEmbedding(embedding, scale), FrozenHead(head, softcap)


class TokenCache(torch.utils.data.Dataset):
    def __init__(self, path, split):
        path = Path(path)
        self.index = np.load(path / f'{split}.index.npy', mmap_mode='r')
        self.tokens = np.memmap(path / f'{split}.tokens.bin', mode='r', dtype=np.uint32)
        self.mask = np.memmap(path / f'{split}.mask.bin', mode='r', dtype=np.uint8)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        start, length, _ = self.index[i]
        return (torch.from_numpy(self.tokens[start:start+length].astype(np.int64)),
                torch.from_numpy(self.mask[start:start+length].astype(np.float32)))


def collate(rows):
    length = max(len(ids) for ids, _ in rows)
    ids = torch.zeros((len(rows), length), dtype=torch.long)
    attention = torch.zeros_like(ids)
    loss = torch.zeros_like(ids, dtype=torch.float32)
    for n, (tokens, mask) in enumerate(rows):
        ids[n, :len(tokens)] = tokens
        attention[n, :len(tokens)] = 1
        loss[n, :len(tokens)] = mask
    return ids, attention, loss


class ObservedDFlash(OnlineDFlashModel):
    """Observe stock loss's exact sampled anchors/logits only during validation."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.observing = False
        self.observation = None
        self.lm_head.register_forward_hook(self._observe_head)

    def _sample_anchor_positions(self, *args, **kwargs):
        result = super()._sample_anchor_positions(*args, **kwargs)
        if self.observing:
            self.observed_anchors, self.observed_keep = result
        return result

    def _observe_head(self, module, args, logits):
        if not self.observing:
            return
        with torch.no_grad():
            ids, loss_mask = self.observed_input
            offsets = torch.arange(self.block_size, device=ids.device)
            indices = self.observed_anchors[..., None] + offsets
            safe = indices.clamp(max=ids.shape[1]-1)
            labels = ids[:, None].expand(-1, safe.shape[1], -1).gather(2, safe)
            mask = loss_mask[:, None].expand(-1, safe.shape[1], -1).gather(2, safe) > .5
            valid = mask & (indices < ids.shape[1]) & self.observed_keep[..., None]
            valid[..., 0] = False
            correct = logits.argmax(-1).reshape_as(labels).eq(labels) & valid
            prefix = (correct[..., 1:] & valid[..., 1:]).long().cumprod(-1)
            self.observation = torch.stack((correct.sum((0, 1)), valid.sum((0, 1)),
                torch.cat((torch.zeros(1, device=ids.device), prefix.sum((0, 1)))))).double()

    def forward(self, input_ids, hidden_states, loss_mask):
        if self.observing:
            self.observed_input = (input_ids, loss_mask)
        return super().forward(input_ids, hidden_states, loss_mask)
