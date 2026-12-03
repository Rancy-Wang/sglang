"""Pure contracts for the user-authorized historical Ouro budget."""
PROFILE = 'ouro-aligned-10k'


def budget(world, batch, accumulation, max_steps, topology, kind):
    if max_steps != 10000 or accumulation != 1:
        raise ValueError('Ouro alignment requires max_steps=10000 and accumulation=1')
    expected = (8, 1) if topology == 'colocated' else (3, 2)
    if topology not in ('colocated', 'disaggregated') or (world, batch) != expected:
        raise ValueError(f'Expected trainer world/batch {expected} for {topology}')
    if kind == 'inkling' and topology != 'disaggregated':
        raise ValueError('Inkling requires dedicated producer and trainer GPUs')
    return {'budget_profile':PROFILE, 'max_steps':max_steps,
            'global_batch_size':world*batch, 'planned_consumed_samples':max_steps*world*batch,
            'warmup_steps':400, 'trainer_world_size':world, 'batch_size':batch,
            'accumulation':1, 'topology':topology, 'producer_count':5 if topology=='disaggregated' else 0}


def validate_export_metadata(meta, data, final_validation):
    if meta.get('budget_profile') != PROFILE or meta.get('mode') != 'full' or not meta.get('complete'):
        raise ValueError('Export requires completed Ouro-aligned full-budget checkpoint')
    if meta.get('global_step') != 10000 or meta.get('total_steps') != 10000 or meta.get('max_steps') != 10000:
        raise ValueError('Export requires exactly 10000 optimizer steps')
    global_batch = meta.get('global_batch_size')
    if global_batch not in (6,8) or meta.get('consumed_samples') != 10000*global_batch:
        raise ValueError('Incorrect sample consumption for the declared batch')
    if final_validation.get('scope') != 'full' or final_validation.get('global_step') != 10000:
        raise ValueError('Final validation must be full and at step10000')
    if final_validation.get('examples') != data['counts']['val']:
        raise ValueError('Final validation did not cover the entire validation split')
