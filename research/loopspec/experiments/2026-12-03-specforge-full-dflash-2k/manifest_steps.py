"""Read training steps from current and historical DFlash export manifests."""


def completed_training_step(manifest):
    if not isinstance(manifest, dict):
        raise ValueError('Export manifest must be an object')
    fields = {}
    if 'global_step' in manifest:
        fields['global_step'] = manifest['global_step']
    metadata = manifest.get('metadata', {})
    if isinstance(metadata, dict) and 'global_step' in metadata:
        fields['metadata.global_step'] = metadata['global_step']
    if not fields:
        raise ValueError('Export manifest has no training global_step')
    if any(type(value) is not int or value < 0 for value in fields.values()):
        raise ValueError(f'Training global_step must be a nonnegative integer: {fields}')
    if len(set(fields.values())) != 1:
        raise ValueError(f'Conflicting training global_step fields: {fields}')
    step = next(iter(fields.values()))
    if step < 10000:
        raise ValueError(f'Final evaluation requires global_step >= 10000, got {step}')
    return step, list(fields)
