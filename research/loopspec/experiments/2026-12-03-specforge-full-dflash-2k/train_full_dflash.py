"""Full-data DFlash training with rank-local exact optimizer checkpoints.

Run with torchrun. Smoke runs are explicitly non-deliverable; full runs require
independent gate evidence. Final inference export is a separate reviewed step.
"""
import argparse
import datetime
import functools
import json
import math
import os
from pathlib import Path
import random
import subprocess
import time
import itertools

from ouro_budget import budget

import numpy as np
import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['smoke', 'full'], required=True)
    p.add_argument('--kind', choices=['raven', 'huginn', 'inkling'], required=True)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--data', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--repo', type=Path, required=True)
    p.add_argument('--target-python', required=True)
    p.add_argument('--gate-evidence', type=Path)
    p.add_argument('--reference', type=Path, required=True)
    p.add_argument('--resume', type=Path)
    p.add_argument('--budget-profile', choices=['ouro-aligned'], required=True)
    p.add_argument('--max-steps', type=int, default=10000)
    p.add_argument('--batch-size', type=int, required=True)
    p.add_argument('--accumulation', type=int, default=1)
    p.add_argument('--topology', choices=['colocated','disaggregated'], required=True)
    p.add_argument('--pool-dir', type=Path)
    p.add_argument('--smoke-steps', type=int, default=3)
    p.add_argument('--smoke-length', type=int, default=128)
    p.add_argument('--validate-every', type=int, default=2000)
    p.add_argument('--validation-subset', type=int, default=256)
    p.add_argument('--checkpoint-every', type=int, default=2000)
    a = p.parse_args()
    rank, local, world = [int(os.environ[k]) for k in ('RANK', 'LOCAL_RANK', 'WORLD_SIZE')]
    plan = budget(world, a.batch_size, a.accumulation, a.max_steps, a.topology, a.kind)
    if os.environ.get('PYTORCH_NO_CUDA_MEMORY_CACHING') not in (None, '0'):
        raise ValueError('Ouro-aligned runs require the native CUDA caching allocator')
    if a.smoke_steps < 1 or a.smoke_steps > a.max_steps:
        raise ValueError('Invalid smoke step budget')
    if a.validation_subset < 1 or a.validate_every < 1 or a.checkpoint_every < 1:
        raise ValueError('Positive validation/checkpoint intervals required')
    # SpecForge imports yunchang, which probes the current CUDA device.
    torch.cuda.set_device(local)
    import torch.distributed as dist
    from torch.distributed.fsdp import (FullyShardedDataParallel as FSDP,
        ShardingStrategy, StateDictType, FullStateDictConfig)
    from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
    from torch.utils.data import DataLoader, DistributedSampler
    from safetensors.torch import load_file, save_file
    from transformers import Qwen3Config, PreTrainedTokenizerFast
    from specforge.modeling.draft.dflash import DFlashDraftModel, Qwen3DFlashDecoderLayer
    from specforge.optimizer import BF16Optimizer
    from native_target import RavenDFlashTargetEngine, InklingDFlashTargetEngine
    from training_components import ObservedDFlash, TokenCache, collate, load_target_io, sha
    dist.init_process_group('nccl', timeout=datetime.timedelta(minutes=60), device_id=torch.device('cuda', local))
    device = torch.device('cuda', local)
    if a.accumulation < 1 or a.smoke_steps < 1:
        raise ValueError('Positive accumulation/steps required')
    config_json = json.loads(a.config.read_text())
    assert config_json['num_hidden_layers'] == 5 and config_json['block_size'] == 16
    assert len(config_json['dflash_config']['target_layer_ids']) == 5
    if '/models/' in str(a.output.resolve()) or a.output.name.endswith('-DFlash'):
        raise ValueError('Training/checkpoints must stay outside final inference destinations')
    if a.output.exists() and a.resume is None:
        # torchrun ranks all use the same initially absent output directory.
        existing = [f for f in a.output.iterdir() if f.name not in {'target-logs'}]
        if existing:
            raise FileExistsError('Use --resume for an existing run')
    dist.barrier()
    a.output.mkdir(parents=True, exist_ok=True)
    manifest = None
    if a.mode == 'full':
        assert a.data is not None and a.gate_evidence is not None
        manifest = json.loads((a.data/'manifest.json').read_text())
        assert manifest['complete'] and manifest['source_rows'] == 1420909
        assert manifest['kind'] == a.kind and manifest['counts']['heldout'] >= 512
        assert manifest['mask_token_id'] == config_json['dflash_config']['mask_token_id']
        evidence = json.loads(a.gate_evidence.read_text())
        for name in ('native_feature_alignment', 'target_io_alignment', 'single_gpu_backward',
                     'eight_gpu_backward_resume', 'production_dflash_load', 'greedy_parity'):
            entry = evidence[name]
            assert entry['passed'] is True
            assert sha(entry['artifact']) == entry['sha256']
        assert evidence['draft_config_sha256'] == sha(a.config)
        assert evidence['sglang_sha'] == subprocess.check_output(['git', '-C', str(a.repo), 'rev-parse', 'HEAD'], text=True).strip()
        if rank == 0:
            for name, digest in manifest['artifacts'].items():
                assert sha(a.data/name) == digest, name
        dist.barrier()
        train, val = TokenCache(a.data, 'train'), TokenCache(a.data, 'val')
    else:
        # Synthetic training-only text: no benchmark fixture is consumed here.
        tokenizer = PreTrainedTokenizerFast.from_pretrained(str(a.model))
        unit = tokenizer('A training smoke check computes gradients on ordinary text. ', add_special_tokens=False)['input_ids']
        ids = torch.tensor((unit * math.ceil(a.smoke_length/len(unit)))[:a.smoke_length])
        assert config_json['dflash_config']['mask_token_id'] not in ids
        train = [(ids, torch.ones_like(ids, dtype=torch.float32))] * (world*a.batch_size*a.smoke_steps)
        val = train[:world]
    sampler = DistributedSampler(train, num_replicas=world, rank=rank, shuffle=True, seed=42, drop_last=True)
    loader = DataLoader(train, batch_size=a.batch_size, sampler=sampler, collate_fn=collate,
                        num_workers=0, drop_last=True, generator=torch.Generator().manual_seed(1442))
    total_steps = a.max_steps
    run_steps = total_steps if a.mode == 'full' else a.smoke_steps
    if len(loader) < run_steps:
        raise ValueError('Dataset must support this complete budget without replay')
    torch.manual_seed(42); random.seed(42); np.random.seed(42)
    config = Qwen3Config(**config_json)
    config._attn_implementation = 'flex_attention'
    # Construct directly in BF16 to avoid a transient fp32 full-model GPU copy.
    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        draft = DFlashDraftModel(config).to(device)
    finally:
        torch.set_default_dtype(old_dtype)
    if a.resume:
        checkpoint_meta = json.loads((a.resume/'checkpoint.json').read_text())
        assert checkpoint_meta['complete'] and checkpoint_meta['world_size'] == world
        assert checkpoint_meta['config_sha256'] == sha(a.config)
        assert checkpoint_meta['total_steps'] == total_steps
        for key, value in plan.items():
            if checkpoint_meta.get(key) != value:
                raise ValueError(f'Resume budget mismatch: {key}')
        assert checkpoint_meta['mode'] == a.mode and checkpoint_meta['run_steps'] == run_steps
        draft.load_state_dict(load_file(str(a.resume/'model.safetensors')), strict=True)
    draft.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', ','.join(map(str, range(world)))).split(',')
    if a.topology == 'disaggregated':
        from producer_pool import PoolTargetEngine
        if a.pool_dir is None:
            raise ValueError('Disaggregated trainers require --pool-dir')
        engine = PoolTargetEngine(a.pool_dir, rank, draft.target_layer_ids)
    else:
        engine = RavenDFlashTargetEngine(a.model, a.target_python, visible[local],
            a.output/'target-logs'/f'rank{rank}-{int(time.time())}.log', a.repo)
        engine.set_capture_layers(draft.target_layer_ids)
    embed, head = load_target_io(a.model, a.kind, device,
        inkling_io=engine.provenance['io_path'] if a.kind == 'inkling' else None)
    wrapped = ObservedDFlash(draft_model=draft, target_lm_head=head,
                            target_embed_tokens=embed, mask_token_id=draft.mask_token_id,
                            block_size=16, attention_backend='flex_attention',
                            num_anchors=512, loss_decay_gamma=7.0, loss_type='dflash')
    # Frozen embedding/head stay replicated, outside FSDP optimizer shards.
    wrapped.draft_model = FSDP(draft, use_orig_params=True, device_id=device,
        sharding_strategy=ShardingStrategy.SHARD_GRAD_OP,
        auto_wrap_policy=functools.partial(transformer_auto_wrap_policy,
            transformer_layer_cls={Qwen3DFlashDecoderLayer}), limit_all_gathers=True)
    fsdp = wrapped.draft_model
    optimizer = BF16Optimizer(fsdp, lr=6e-4, max_grad_norm=1.0,
                              warmup_ratio=.04, total_steps=total_steps)
    optimizer.configure_grad_norm_reduction(enabled=world > 1)
    def event(value):
        if rank == 0:
            value = {'time_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(), **value}
            with (a.output/'metrics.jsonl').open('a') as f:
                f.write(json.dumps(value)+'\n'); f.flush()
            print(json.dumps(value), flush=True)

    def rng_state():
        return {'cpu':torch.get_rng_state(), 'cuda':torch.cuda.get_rng_state(),
                'python':random.getstate(), 'numpy':np.random.get_state()}

    def restore_rng(state):
        torch.set_rng_state(state['cpu']); torch.cuda.set_rng_state(state['cuda'])
        random.setstate(state['python']); np.random.set_state(state['numpy'])

    def save(step, epoch, next_batch):
        destination = a.output/f'checkpoint-{step:08d}'
        if rank == 0:
            destination.mkdir(exist_ok=False)
        dist.barrier()
        with FSDP.state_dict_type(fsdp, StateDictType.FULL_STATE_DICT,
                                  FullStateDictConfig(offload_to_cpu=True, rank0_only=True)):
            weights = fsdp.state_dict()
        if rank == 0:
            save_file({k:v.contiguous() for k,v in weights.items()}, str(destination/'model.safetensors'))
            config.save_pretrained(destination)
        del weights
        torch.save({'optimizer':optimizer.state_dict(), 'rng':rng_state()}, destination/f'rank-{rank}.pt')
        dist.barrier()
        if rank == 0:
            metadata = {'complete':True, 'global_step':step, 'epoch':epoch, 'next_batch':next_batch,
                        'world_size':world, 'config_sha256':sha(a.config), 'total_steps':total_steps,
                        'mode':a.mode, **plan, 'run_steps':run_steps,
                        'consumed_samples':step*plan['global_batch_size'],
                        'fsdp_sharding':'SHARD_GRAD_OP', 'saved_tensor_offload':'none',
                        'dataset_manifest_sha256':sha(a.data/'manifest.json') if a.data else None}
            with (destination/'checkpoint.json.tmp').open('w') as f:
                f.write(json.dumps(metadata, indent=2)+'\n'); f.flush(); os.fsync(f.fileno())
            os.replace(destination/'checkpoint.json.tmp', destination/'checkpoint.json')
            # Only remove optimizer shards of older COMPLETE checkpoints owned by
            # this run; keep model checkpoints and both latest resume points.
            complete = sorted(x for x in a.output.glob('checkpoint-*') if (x/'checkpoint.json').exists())
            for old in complete[:-2]:
                for shard in old.glob('rank-*.pt'):
                    shard.unlink()
            event({'event':'checkpoint', **metadata, 'path':str(destination)})
        dist.barrier()
        return destination

    @torch.no_grad()
    def validate(step, full=False):
        previous_rng = rng_state()
        torch.manual_seed(12345 + rank)
        wrapped.eval(); wrapped.observing = True
        accum = torch.zeros(3, 16, dtype=torch.float64, device=device)
        losses = torch.zeros(4, dtype=torch.float64, device=device)
        selected = (list(range(len(val))) if full else
                    np.random.default_rng(20261203).permutation(len(val))[:a.validation_subset].tolist())
        try:
            for k in range(math.ceil(len(selected)/world)):
                index = k*world+rank
                ids, attention, loss_mask = [x.to(device) for x in collate([val[selected[min(index, len(selected)-1)]]])]
                target = engine.generate_dflash_data(ids, attention, loss_mask)
                loss, accuracy, metrics = wrapped(ids, target.hidden_states, loss_mask)
                if not torch.isfinite(loss):
                    raise RuntimeError('Non-finite validation loss')
                if index < len(selected):
                    accum += wrapped.observation
                    count = metrics['accuracy_denom']
                    losses += torch.stack((loss.double(), torch.ones((),device=device),
                                           accuracy.double()*count, count.double()))
            dist.all_reduce(accum); dist.all_reduce(losses)
            stats = {'event':'validation', 'global_step':step, 'loss_example_mean':(losses[0]/losses[1]).item(),
                     'token_accuracy':(losses[2]/losses[3]).item(), 'examples':int(losses[1]),
                     'scope':'full' if full else 'fixed-subset', 'subset_seed':20261203,
                     'position_correct':accum[0].tolist(), 'position_total':accum[1].tolist(),
                     'prefix_correct':accum[2].tolist(),
                     'semantics':'teacher-forced held-out token/prefix agreement; not decode accept rate'}
            event(stats)
            return stats
        finally:
            wrapped.observing = False; wrapped.train(); restore_rng(previous_rng)

    succeeded = False
    try:
        if engine.proc is None:
            engine.set_capture_layers(draft.target_layer_ids)
        ref = torch.load(a.reference, map_location='cpu', weights_only=True)
        ids = torch.tensor([ref['ids']], device=device)
        target = engine.generate_dflash_data(ids, torch.ones_like(ids), torch.ones_like(ids), diagnostic=True)
        diagnostic = engine.diagnostic()
        alignment = {
            'embedding_exact':torch.equal(embed(ids)[0].cpu(), diagnostic['embedding']),
            'head_sample_exact':torch.equal(head.weight[:64].detach().cpu(), diagnostic['head_sample']),
            'head_projection_exact':torch.equal(head(diagnostic['head_probe'].to(device)).detach().cpu(), diagnostic['head_projection']),
            'features_exact':torch.equal(target.hidden_states[0].cpu(), torch.cat(ref['features'], -1)),
        }
        assert all(alignment.values()), alignment
        event({'event':'target_io_gate', 'checks':alignment, 'target_provenance':engine.provenance})
        del target, diagnostic
        state = {'epoch':0, 'next_batch':0, 'global_step':0}
        if a.resume:
            state = checkpoint_meta
            local_state = torch.load(a.resume/f'rank-{rank}.pt', map_location='cpu', weights_only=False)
            optimizer.load_state_dict(local_state['optimizer']); restore_rng(local_state['rng'])
            del local_state
        else:
            torch.manual_seed(42+rank); random.seed(42+rank); np.random.seed(42+rank)
        step = state['global_step']
        event({'event':'start', 'mode':a.mode, 'world_size':world, 'total_steps':total_steps,
               **plan, 'run_steps':run_steps, 'source_train_rows':len(train),
               'source_val_rows':len(val), 'sampling':'DistributedSampler shuffle seed42, no replacement',
               'config_sha256':sha(a.config), 'saved_tensor_offload':'none',
               'fsdp_sharding':'SHARD_GRAD_OP',
               'sglang_sha':subprocess.check_output(['git','-C',str(a.repo),'rev-parse','HEAD'],text=True).strip(),
               'specforge_sha':subprocess.check_output(['git','-C','/homes/ruoxi07/repo/SpecForge','rev-parse','HEAD'],text=True).strip(),
               'torch':torch.__version__, 'rank_local_trainable_parameters':sum(p.numel() for p in fsdp.parameters())})
        last_checkpoint = None
        last_validation = None
        sampler.set_epoch(0); wrapped.train()
        batches = itertools.islice(enumerate(loader), state['next_batch'], run_steps)
        prefetch = None
        if a.topology == 'disaggregated':
            from producer_pool import FeaturePrefetch
            prefetch = FeaturePrefetch(batches, engine)
            stream = iter(prefetch)
        else:
            stream = ((index, cpu, None) for index, cpu in batches)
        try:
            iterator = iter(stream)
            while step < run_steps:
                started = time.monotonic()
                batch_index, cpu_batch, cpu_features = next(iterator)
                ids, attention, loss_mask = [x.to(device) for x in cpu_batch]
                if cpu_features is None:
                    hidden = engine.generate_dflash_data(ids, attention, loss_mask).hidden_states
                else:
                    hidden = cpu_features.to(device)
                loss, accuracy, metrics = wrapped(ids, hidden, loss_mask)
                finite = torch.isfinite(loss).int(); dist.all_reduce(finite, op=dist.ReduceOp.MIN)
                if not finite:
                    raise RuntimeError('Non-finite training loss on at least one rank')
                loss.backward()
                norm = optimizer.step(); step += 1
                if not torch.isfinite(norm):
                    raise RuntimeError('Non-finite gradient norm')
                group = torch.stack((loss.detach().double(), accuracy.detach().double()))
                dist.all_reduce(group); group /= world
                event({'event':'train', 'global_step':step, 'epoch':0,
                       'epoch_fraction':step*plan['global_batch_size']/len(train),
                       'consumed_samples':step*plan['global_batch_size'],
                       'loss':group[0].item(), 'token_accuracy_example_mean':group[1].item(),
                       'lr':optimizer.get_learning_rate(), 'grad_norm':float(norm),
                       'seconds':time.monotonic()-started,
                       'peak_allocated_GB':torch.cuda.max_memory_allocated()/1e9})
                del hidden, cpu_features, loss
                if step % a.validate_every == 0 or step == run_steps:
                    validate(step, full=False)
                if step == run_steps:
                    last_validation = validate(step, full=True)
                if step % a.checkpoint_every == 0 or step == run_steps:
                    last_checkpoint = save(step, 0, batch_index+1)
            assert step == run_steps
        finally:
            if prefetch is not None:
                prefetch.close()
        event({'event':'training_schedule_complete', 'global_step':step, **plan,
               'consumed_samples':step*plan['global_batch_size'],
               'mode':a.mode, 'checkpoint':str(last_checkpoint), 'validation':last_validation,
               'final_export_ready':False,
               'note':'Ouro-aligned step budget completion; not six-epoch traversal or a convergence claim.'})
        succeeded = True

    finally:
        engine.close()
        if succeeded:
            dist.destroy_process_group()


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        import traceback, sys
        traceback.print_exc(); sys.stderr.flush(); sys.stdout.flush()
        # Let torchrun terminate peers; do not hang inside NCCL teardown.
        os._exit(1)
