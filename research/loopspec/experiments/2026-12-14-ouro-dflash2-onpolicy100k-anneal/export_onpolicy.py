"""Fail-closed exporter for Ouro-2.6B / 1.4B on-policy 100k continuation models."""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess

from common import (
    SPEC_SHA,
    get_spec,
    require_environment,
    save,
    sha,
)


def validate_completion(outcome, recipe, checkpoint, validation):
    if outcome.get('smoke') or not outcome.get('full_epoch'):
        raise ValueError('Only a completed formal multi-epoch run can be exported')
    epochs = recipe['dataset_epochs']
    if epochs < 1 or outcome.get('epochs_completed') != epochs or outcome.get('step_in_epoch') != 0:
        raise ValueError('Incomplete epoch cursor')
    if recipe['total_steps'] != recipe['steps_per_epoch'] * epochs:
        raise ValueError('Invalid epoch schedule')
    if outcome['consumed_samples'] != recipe['train_rows'] * epochs:
        raise ValueError('Training source coverage is incomplete')
    if not outcome['step'] == checkpoint['step'] == recipe['total_steps']:
        raise ValueError('Final optimizer step mismatch')
    if checkpoint['consumed_samples'] != recipe['train_rows'] * epochs:
        raise ValueError('Checkpoint source coverage is incomplete')
    if not validation['full'] or validation['samples'] != recipe['val_rows'] or validation['step'] != outcome['step']:
        raise ValueError('Final full validation is required')
    if checkpoint['recipe'] != recipe:
        raise ValueError('Checkpoint recipe mismatch')
    if checkpoint.get('epoch_cursor') != epochs or checkpoint.get('step_in_epoch') != 0:
        raise ValueError('Checkpoint epoch cursor mismatch')
    loss = validation['metrics']['loss']
    if not math.isfinite(loss['value']) or not loss['denominator'] > 0:
        raise ValueError('Final validation loss must be finite and observed')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model-key', required=True, choices=['ouro-2.6b', 'ouro-1.4b'])
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--output', type=Path, default=None)
    a = p.parse_args()
    require_environment()

    spec = get_spec(a.model_key)
    out_dir = a.output or spec['export_dir']
    if out_dir.resolve() == spec['epoch1_model'].resolve():
        raise RuntimeError(f'Refusing to overwrite Epoch-1 model dir {out_dir}')
    if out_dir.exists():
        raise FileExistsError(f'Refusing to overwrite existing output {out_dir}')

    outcome = json.loads((a.run / 'outcome.json').read_text())
    recipe = json.loads((a.run / 'recipe.json').read_text())
    assert recipe['model_key'] == a.model_key
    folder = a.run / f"step-{outcome['step']:07d}"
    checkpoint = json.loads((folder / 'complete.json').read_text())
    validation = json.loads((a.run / f"validation-step-{outcome['step']}.json").read_text())
    validate_completion(outcome, recipe, checkpoint, validation)
    assert recipe['specforge_sha'] == SPEC_SHA
    assert recipe['config_sha256'] == sha(Path(__file__).with_name(spec['config_file']))
    assert checkpoint['model_file_sha256'] == sha(folder / 'model.pt')

    command = [
        os.environ['D2_PYTHON'], '-m', 'specforge.cli', 'export', '--converter', 'sglang',
        '--checkpoint', str(folder / 'canonical'),
        '--target-model', spec['target'],
        '--output-dir', str(out_dir),
    ]
    subprocess.run(command, check=True)

    config = json.loads((out_dir / 'config.json').read_text())
    assert config['architectures'] == ['DFlash2DraftModel'] and config['num_hidden_layers'] == 5
    assert config['dflash_config']['block_size'] == 8 and config['dflash_config']['target_layer_ids'] == spec['taps']

    for name in (
        'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json',
        'chat_template.jinja', 'vocab.json', 'merges.txt', 'added_tokens.json',
    ):
        source = Path(spec['target']) / name
        if source.is_file():
            shutil.copy2(source, out_dir / name)
    assert (out_dir / 'tokenizer_config.json').exists()
    for f in out_dir.iterdir():
        if f.is_file():
            f.chmod(0o644)

    manifest = dict(
        budget_profile='dflash2-onpolicy100k-cosine',
        model_key=a.model_key,
        model_name=spec['model_name'],
        full_epochs=True,
        epochs_completed=outcome['epochs_completed'],
        global_step=outcome['step'],
        consumed_samples=outcome['consumed_samples'],
        train_rows=recipe['train_rows'],
        global_batch_size=recipe['global_batch_size'],
        scheduler=recipe['scheduler'],
        learning_rate=recipe['learning_rate'],
        specforge_sha=SPEC_SHA,
        sglang_sha=recipe['sglang_sha'],
        export_sglang_sha=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=os.environ['D2_REPO'], text=True).strip(),
        target_model_path=spec['target'],
        target_layer_ids=spec['taps'],
        total_ut_steps=spec['total_ut_steps'],
        physical_layers=spec['physical_layers'],
        epoch1_model_dir=str(spec['epoch1_model']),
        epoch1_model_safetensors_sha256=sha(spec['epoch1_model'] / 'model.safetensors'),
        final_validation=validation,
        recipe=recipe,
        run_path=str(a.run),
        checkpoint_path=str(folder),
        export_command=command,
        artifacts={f.name: sha(f) for f in sorted(out_dir.iterdir()) if f.is_file()},
    )
    save(out_dir / 'export-manifest.json', manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
