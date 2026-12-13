"""Fail-closed full-epoch export for Ouro-1.4B-Thinking DFlash2; never overwrites prior artifacts."""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
from common import (
    EXPORT_DIR,
    FIXTURE_SHA,
    PHYSICAL_LAYERS,
    ROOT,
    SPEC_SHA,
    TAPS,
    TARGET,
    TOTAL_UT_STEPS,
    require_environment,
    save,
    sha,
)


def validate_completion(outcome, recipe, checkpoint, validation):
    if outcome.get('smoke') or not outcome.get('full_epoch'):
        raise ValueError('Only a completed formal full epoch can be exported')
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
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--output', type=Path, default=EXPORT_DIR)
    a = p.parse_args()
    require_environment()
    assert a.run.is_relative_to(ROOT)
    if a.output.exists():
        raise FileExistsError(a.output)
    outcome = json.loads((a.run / 'outcome.json').read_text())
    recipe = json.loads((a.run / 'recipe.json').read_text())
    folder = a.run / f"step-{outcome['step']:07d}"
    checkpoint = json.loads((folder / 'complete.json').read_text())
    validation = json.loads((a.run / f"validation-step-{outcome['step']}.json").read_text())
    validate_completion(outcome, recipe, checkpoint, validation)
    assert recipe['specforge_sha'] == SPEC_SHA
    assert recipe['config_sha256'] == sha(Path(__file__).with_name('ouro-1.4b-dflash2.json'))
    assert checkpoint['model_file_sha256'] == sha(folder / 'model.pt')
    command = [
        os.environ['D2_PYTHON'], '-m', 'specforge.cli', 'export', '--converter', 'sglang',
        '--checkpoint', str(folder / 'canonical'), '--target-model', TARGET, '--output-dir', str(a.output),
    ]
    subprocess.run(command, check=True)
    config = json.loads((a.output / 'config.json').read_text())
    assert config['architectures'] == ['DFlash2DraftModel'] and config['num_hidden_layers'] == 5
    assert config['dflash_config']['block_size'] == 8 and config['dflash_config']['target_layer_ids'] == TAPS
    for name in (
        'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json',
        'chat_template.jinja', 'vocab.json', 'merges.txt', 'added_tokens.json',
    ):
        source = Path(TARGET) / name
        if source.is_file():
            shutil.copy2(source, a.output / name)
    assert (a.output / 'tokenizer_config.json').exists()
    for f in a.output.iterdir():
        if f.is_file():
            f.chmod(0o644)
    manifest = dict(
        budget_profile='dflash2-full-epoch',
        full_epoch=True,
        epochs_completed=outcome['epochs_completed'],
        global_step=outcome['step'],
        consumed_samples=outcome['consumed_samples'],
        train_rows=recipe['train_rows'],
        global_batch_size=recipe['global_batch_size'],
        specforge_sha=SPEC_SHA,
        sglang_sha=recipe['sglang_sha'],
        export_sglang_sha=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=os.environ['D2_REPO'], text=True).strip(),
        target_model_path=TARGET,
        target_layer_ids=TAPS,
        total_ut_steps=TOTAL_UT_STEPS,
        physical_layers=PHYSICAL_LAYERS,
        feature_semantics='final recurrence physical layer output before loop-end norm',
        final_validation=validation,
        recipe=recipe,
        run_path=str(a.run),
        checkpoint_path=str(folder),
        fixture_sha256=FIXTURE_SHA,
        export_command=command,
        artifacts={f.name: sha(f) for f in a.output.iterdir() if f.is_file()},
    )
    save(a.output / 'export-manifest.json', manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
