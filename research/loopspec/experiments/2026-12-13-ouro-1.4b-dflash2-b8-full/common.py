"""Frozen experiment contract and full-source mmap access for Ouro-1.4B-Thinking DFlash2."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path('/homes/ruoxi07/experiments/loopspec/2026-12-13-ouro-1.4b-dflash2-b8-full')
DATA_DIR = Path('/homes/ruoxi07/experiments/loopspec/2026-12-04-ouro-dflash2-b8-full/datasets/ouro-full-8192')
TARGET = '/homes/ruoxi07/models/Ouro-1.4B-Thinking'
EXPORT_DIR = Path('/homes/ruoxi07/models/Ouro-1.4B-Thinking-DFlash2')
TAPS = [1, 6, 11, 16, 21]
PHYSICAL_LAYERS = 24
TOTAL_UT_STEPS = 4
SPEC_SHA = 'f13a31bf0f0209c0c06a7b8928b3d126ae879156'
SOURCE_SHA = '0aa633c56ccbe3262c33d4c864443bdf83eb405ecaf5b1bdd4eab573b9436771'
DATA_MANIFEST_SHA = '7dda36715b42792f8255c2fb85073e63bbecf93f2b7bbfa81aedd5b1c472f399'
TOKENIZER_JSON_SHA = 'fcb808fe5e7642f5299be28aea07fc7f6d4f4364c3ac5e408e15a772cbc8fa8d'
FIXTURE_PATH = '/homes/ruoxi07/lcs-lcsh-20261202/e38/ouro-reference-fixture.json'
FIXTURE_SHA = '47df8be5bd52db10f68483980e22019a989fe32a9d260bc726e05ef790c0ec40'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.partial')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def require_environment():
    for key in ('TMPDIR', 'TORCHINDUCTOR_CACHE_DIR', 'TRITON_CACHE_DIR', 'HF_HOME', 'HF_DATASETS_CACHE'):
        if not Path(os.environ.get(key, '/missing')).is_relative_to(ROOT):
            raise RuntimeError(f'{key} must be within {ROOT}')


class TokenCache:
    def __init__(self, path, split='train'):
        import numpy as np
        self.path = Path(path)
        self.manifest = json.loads((self.path / 'manifest.json').read_text())
        if not self.manifest['complete']:
            raise ValueError('Incomplete token cache')
        self.index = np.load(self.path / f'{split}.index.npy', mmap_mode='r')
        self.tokens = np.memmap(self.path / f'{split}.tokens.bin', mode='r', dtype=np.uint32)
        self.mask = np.memmap(self.path / f'{split}.mask.bin', mode='r', dtype=np.uint8)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        import numpy as np
        import torch
        start, length, source_line = self.index[i]
        return {
            'input_ids': torch.from_numpy(self.tokens[start:start + length].astype(np.int64)),
            'loss_mask': torch.from_numpy(self.mask[start:start + length].astype(np.float32)),
            'sample_id': int(source_line),
        }


def collate(rows):
    import torch
    length = max(len(r['input_ids']) for r in rows)
    ids = torch.zeros((len(rows), length), dtype=torch.long)
    attention = torch.zeros_like(ids)
    mask = torch.zeros_like(ids, dtype=torch.float32)
    for i, row in enumerate(rows):
        n = len(row['input_ids'])
        ids[i, :n] = row['input_ids']
        attention[i, :n] = 1
        mask[i, :n] = row['loss_mask']
    return {
        'input_ids': ids,
        'attention_mask': attention,
        'loss_mask': mask,
        'sample_ids': [r['sample_id'] for r in rows],
    }


def make_draft(device='cpu', dtype=None, backend='eager'):
    import torch
    from specforge.config.draft.codec import parse_draft
    from specforge.loading import initialize_draft
    from specforge.checkpoint.target import TargetWeights
    config = parse_draft(json.loads(Path(__file__).with_name('ouro-1.4b-dflash2.json').read_text()), target_config=None)
    return initialize_draft(
        config,
        target=TargetWeights(TARGET, keys={'embed_tokens': 'model.embed_tokens.weight', 'lm_head': 'lm_head.weight'}),
        device=device,
        dtype=dtype or torch.bfloat16,
        backend=backend,
    )


def make_objective(draft, anchors=512, chunk=256):
    from specforge.algorithms.objectives import build_objective_model
    return build_objective_model(
        draft,
        name='dflash2',
        options={'num_anchors': anchors, 'selector_stop_gradient': False},
        loss={'execution': {'chunk_size': chunk, 'checkpoint': False},
              'terms': {'selector': {'coefficient': 1.0}}},
        weighting={'kind': 'exponential', 'gamma': 7.0},
        frozen_modules=(draft.embed_tokens, draft.lm_head),
        attention_backend='flex_attention',
    )
