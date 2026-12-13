"""CPU-only contract tests for Ouro-1.4B-Thinking DFlash2 scripts (no CUDA or remote access)."""
import json
from pathlib import Path
import random
from export_epoch import validate_completion
from train_epoch import local_slice, windows


HERE = Path(__file__).resolve().parent


def test_config():
    cfg = json.loads((HERE / 'ouro-1.4b-dflash2.json').read_text())
    assert cfg['architectures'] == ['DFlash2DraftModel']
    assert cfg['num_hidden_layers'] == 5
    assert cfg['hidden_size'] == 2048
    assert cfg['vocab_size'] == 49152
    assert cfg['conv_configs']['default'] == {'type': 'grouped_causal', 'kernel_size': 2, 'group_size': 16}
    spec = cfg['spec_config']
    assert spec['block']['block_size'] == 8
    assert spec['selector_rank'] == 256 and spec['selector_top_k'] == 16
    tf = spec['target_features']
    assert tf['mask_token_id'] == 16
    assert tf['target_layer_ids'] == [1, 6, 11, 16, 21]
    assert len(tf['target_layer_ids']) == 5 and max(tf['target_layer_ids']) < 23


def test_schedule_and_epochs():
    for n in (1, 15, 64, 137):
        order0 = list(range(n))
        order1 = list(range(n))
        random.Random(42).shuffle(order0)
        random.Random(43).shuffle(order1)
        if n >= 15:
            assert order0 != order1
        sched = windows(n, 8, 2, 4)
        seen = [
            i for w in sched for m in w for r in range(8)
            for i in local_slice(order0, m, r, 8, 2)
        ]
        assert seen == order0 and sorted(seen) == list(range(n))


def test_export_fail_closed():
    recipe = dict(
        dataset_epochs=1, train_rows=893469, val_rows=1232,
        steps_per_epoch=13961, total_steps=13961,
    )
    outcome = dict(smoke=False, full_epoch=True, epochs_completed=1, step_in_epoch=0, consumed_samples=893469, step=13961)
    checkpoint = dict(step=13961, consumed_samples=893469, epoch_cursor=1, step_in_epoch=0, recipe=recipe)
    validation = dict(full=True, samples=1232, step=13961, metrics={'loss': {'value': 2.8, 'denominator': 100}})
    validate_completion(outcome, recipe, checkpoint, validation)

    bad_cases = [
        ({**outcome, 'smoke': True}, recipe, checkpoint, validation),
        ({**outcome, 'full_epoch': False}, recipe, checkpoint, validation),
        ({**outcome, 'consumed_samples': 893468}, recipe, checkpoint, validation),
        ({**outcome, 'step_in_epoch': 1}, recipe, checkpoint, validation),
        (outcome, recipe, checkpoint, {**validation, 'full': False}),
        (outcome, recipe, checkpoint, {**validation, 'samples': 128}),
        (outcome, recipe, checkpoint, {**validation, 'metrics': {'loss': {'value': float('nan'), 'denominator': 1}}}),
    ]
    for o, r, c, v in bad_cases:
        try:
            validate_completion(o, r, c, v)
        except ValueError:
            pass
        else:
            raise AssertionError(f'Expected ValueError for {(o, v)}')


if __name__ == '__main__':
    test_config()
    test_schedule_and_epochs()
    test_export_fail_closed()
    print('All CPU contract tests passed.')
