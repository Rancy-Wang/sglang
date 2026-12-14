"""Shared contract, model specs, and TokenCache/draft builders for 100k on-policy continuation."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path('/homes/ruoxi07/experiments/loopspec/2026-12-14-ouro-dflash2-onpolicy100k-anneal')
LEGACY_DATA_DIR = Path('/homes/ruoxi07/experiments/loopspec/2026-12-04-ouro-dflash2-b8-full/datasets/ouro-full-8192')
SPEC_SHA = 'f13a31bf0f0209c0c06a7b8928b3d126ae879156'
TOKENIZER_JSON_SHA = 'fcb808fe5e7642f5299be28aea07fc7f6d4f4364c3ac5e408e15a772cbc8fa8d'
FIXTURE_PATH = Path('/homes/ruoxi07/lcs-lcsh-20261202/e38/ouro-reference-fixture.json')
FIXTURE_SHA = '47df8be5bd52db10f68483980e22019a989fe32a9d260bc726e05ef790c0ec40'
PERFECTBLEND_PARQUET_DIR = Path(
    '/homes/ruoxi07/.cache/huggingface/hub/datasets--mlabonne--open-perfectblend/snapshots/'
    'af60f3c18201652a83a93f46fcfee1b646ba3df7/data'
)
DEMO_PATH = Path('/homes/ruoxi07/repo/SpecForge/cache/dataset/perfectblend_demo_175k_seed42.jsonl')
SOURCE_JSONL_PATH = Path('/homes/ruoxi07/repo/SpecForge/cache/dataset/perfectblend_train.jsonl')

BENCH_ROOT = Path('/homes/ruoxi07/experiments/loopspec/2026-12-13-floodgates-lcsh-matrix')
BENCH_DATA_DIR = BENCH_ROOT / 'assets/datasets'
LOOPVQ_HUB = Path('/homes/ruoxi07/experiments/loopvq/2026-11-23-reproduction/cache/huggingface/hub')
EVAL_DATASETS = {
    'GSM8K': (
        LOOPVQ_HUB / 'datasets--openai--gsm8k/snapshots/740312add88f781978c0658806c59bc2815b9866/main/test-00000-of-00001.parquet',
        'question',
        1319,
    ),
    'MATH-500': (
        LOOPVQ_HUB / 'datasets--HuggingFaceH4--MATH-500/snapshots/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be/test.jsonl',
        'problem',
        500,
    ),
    'AIME25': (
        Path('/homes/ruoxi07/.cache/huggingface/hub/datasets--math-ai--aime25/snapshots/563bb8404243c5f09de6ec262f2db674fe5bce9b/test.jsonl'),
        'problem',
        30,
    ),
    'HumanEval': (
        BENCH_DATA_DIR / 'humaneval/openai_humaneval/test-00000-of-00001.parquet',
        'prompt',
        164,
    ),
    'MBPP': (
        BENCH_DATA_DIR / 'mbpp/full/test-00000-of-00001.parquet',
        'text',
        500,
    ),
    'BBH': (
        BENCH_DATA_DIR / 'bbh',
        'input',
        6511,
    ),
    'MT-Bench': (
        BENCH_DATA_DIR / 'mt-bench.jsonl',
        'turns',
        80,
    ),
}

MODEL_SPECS = {
    'ouro-2.6b': {
        'model_name': 'Ouro-2.6B-Thinking',
        'target': '/homes/ruoxi07/models/Ouro-2.6B-Thinking',
        'physical_layers': 48,
        'taps': [1, 12, 23, 34, 45],
        'total_ut_steps': 4,
        'config_file': 'ouro-2.6b-dflash2.json',
        'epoch1_model': Path('/homes/ruoxi07/models/Ouro-2.6B-Thinking-DFlash2'),
        'epoch1_ckpt': Path(
            '/homes/ruoxi07/experiments/loopspec/2026-12-04-ouro-dflash2-b8-full/'
            'checkpoints/full-epoch1-plan-a-wandb-02/step-0013961'
        ),
        'export_dir': Path('/homes/ruoxi07/models/Ouro-2.6B-Thinking-DFlash2-onpolicy100k'),
        'wandb_project': 'ouro-2.6b-thinking-dflash2',
    },
    'ouro-1.4b': {
        'model_name': 'Ouro-1.4B-Thinking',
        'target': '/homes/ruoxi07/models/Ouro-1.4B-Thinking',
        'physical_layers': 24,
        'taps': [1, 6, 11, 16, 21],
        'total_ut_steps': 4,
        'config_file': 'ouro-1.4b-dflash2.json',
        'epoch1_model': Path('/homes/ruoxi07/models/Ouro-1.4B-Thinking-DFlash2'),
        'epoch1_ckpt': Path(
            '/homes/ruoxi07/experiments/loopspec/2026-12-13-ouro-1.4b-dflash2-b8-full/'
            'checkpoints/full-epoch1-a10-a11-wandb/step-0013961'
        ),
        'export_dir': Path('/homes/ruoxi07/models/Ouro-1.4B-Thinking-DFlash2-onpolicy100k'),
        'wandb_project': 'ouro-1.4b-thinking-dflash2',
    },
}


def get_spec(model_key: str) -> dict:
    if model_key not in MODEL_SPECS:
        raise KeyError(f'Unknown model_key {model_key!r}; expected one of {sorted(MODEL_SPECS)}')
    return MODEL_SPECS[model_key]


def sha(path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f'.partial.{os.getpid()}')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def require_environment() -> None:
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


def make_draft(model_key: str, device='cpu', dtype=None, backend='eager'):
    import torch
    from specforge.config.draft.codec import parse_draft
    from specforge.loading import initialize_draft
    from specforge.checkpoint.target import TargetWeights
    spec = get_spec(model_key)
    config = parse_draft(json.loads(Path(__file__).with_name(spec['config_file']).read_text()), target_config=None)
    return initialize_draft(
        config,
        target=TargetWeights(spec['target'], keys={'embed_tokens': 'model.embed_tokens.weight', 'lm_head': 'lm_head.weight'}),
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
