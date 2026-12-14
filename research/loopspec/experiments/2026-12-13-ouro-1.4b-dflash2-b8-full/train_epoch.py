"""Finite full-epoch single-node A10 8-GPU colocated trainer for Ouro-1.4B-Thinking DFlash2."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import subprocess
import time

from common import (
    DATA_DIR,
    DATA_MANIFEST_SHA,
    PHYSICAL_LAYERS,
    ROOT,
    SPEC_SHA,
    TAPS,
    TARGET,
    TOTAL_UT_STEPS,
    TokenCache,
    collate,
    make_draft,
    make_objective,
    require_environment,
    save,
    sha,
)


def local_slice(order, micro, rank, world, batch):
    start = (micro * world + rank) * batch
    return order[start:start + batch]


def windows(size, world, batch, accumulation):
    micros = math.ceil(size / (world * batch))
    return [list(range(i, min(i + accumulation, micros))) for i in range(0, micros, accumulation)]


def cpu_contract():
    for n in (1, 7, 8, 31, 32, 33, 137):
        for world in (1, 4, 8):
            for batch in (1, 2):
                for accumulation in (1, 4):
                    order = list(range(n))
                    random.Random(42).shuffle(order)
                    schedule = windows(n, world, batch, accumulation)
                    seen = [
                        i for window in schedule for micro in window for rank in range(world)
                        for i in local_slice(order, micro, rank, world, batch)
                    ]
                    assert seen == order and sorted(seen) == list(range(n))
                    for resume in (0, len(schedule) // 2, len(schedule)):
                        before = sum(
                            len(local_slice(order, m, r, world, batch))
                            for w in schedule[:resume] for m in w for r in range(world)
                        )
                        after = sum(
                            len(local_slice(order, m, r, world, batch))
                            for w in schedule[resume:] for m in w for r in range(world)
                        )
                        assert before + after == n
    print('Full-epoch coverage, uneven tail and resume cursor contracts passed.')


def state_hash(state):
    import torch
    h = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        t = tensor.detach().cpu().contiguous()
        h.update(name.encode())
        h.update(str((tuple(t.shape), t.dtype)).encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cpu-contract', action='store_true')
    p.add_argument('--data', type=Path, default=DATA_DIR)
    p.add_argument('--output', type=Path)
    p.add_argument('--topology', choices=['colocated', 'split'], default='colocated')
    p.add_argument('--wandb-project', default='ouro-1.4b-thinking-dflash2')
    p.add_argument('--wandb-name', default='ouro-1.4b-thinking-dflash2-b8-full-a10-a11')
    p.add_argument('--wandb-mode', choices=['online', 'disabled'], default='disabled')
    p.add_argument('--epochs', type=int, default=1)
    p.add_argument('--batch-size', type=int, default=2)
    p.add_argument('--accumulation', type=int, default=4)
    p.add_argument('--stop-after', type=int, help='Smoke only: absolute optimizer step; never truncates the LR horizon')
    p.add_argument('--resume', type=Path)
    p.add_argument('--formal-gates', type=Path)
    p.add_argument('--save-interval', type=int, default=500)
    p.add_argument('--quick-val', type=int, default=128)
    a = p.parse_args()
    if a.cpu_contract:
        cpu_contract()
        return
    require_environment()
    assert a.output and a.output.is_relative_to(ROOT)
    assert a.epochs > 0 and a.batch_size > 0 and a.accumulation > 0 and a.save_interval > 0
    if not a.stop_after:
        if not a.formal_gates:
            raise ValueError('Formal training requires all pre-full gates')
        gates = json.loads(a.formal_gates.read_text())
        assert a.topology == 'colocated'
        for key in ('tokenizer_exact', 'target_exact', 'two_node_ib_nccl', 'colocated_8gpu_smoke', 'resume_exact', 'sglang_decode'):
            assert gates.get(key) is True, (key, gates.get(key))
        assert gates['specforge_sha'] == SPEC_SHA
        assert gates['config_sha256'] == sha(Path(__file__).with_name('ouro-1.4b-dflash2.json'))
        assert gates['training_script_sha256'] == sha(Path(__file__))
    import torch
    import torch.distributed as dist
    from capture import Capture
    from specforge.checkpoint.draft_dir import save_draft
    from specforge.modeling.draft.layers.kernels import configure_kernels
    from specforge.runtime.contracts import TrainBatch
    from specforge.training.backend import FSDPTrainingBackend, ParallelConfig
    from specforge.training.contracts import OptimizerSpec, PrecisionSpec, SchedulerSpec, StepContext
    from specforge.training.program import program_spec
    from specforge.training.runner import DataParallelRunner

    local = int(os.environ.get('LOCAL_RANK', 0))
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '0,1,2,3,4,5,6,7').split(',')
    torch.cuda.set_device(local)
    dist.init_process_group('nccl', timeout=timedelta(minutes=5))
    rank, world = dist.get_rank(), dist.get_world_size()
    hosts = [None] * world
    dist.all_gather_object(hosts, __import__('socket').gethostname().split('.')[0])
    if not a.stop_after:
        assert set(hosts) in ({'a10'}, {'a10', 'a11'}) and world == 8 and a.batch_size == 2 and a.accumulation == 4, hosts
    capture_gpu = str(local) if a.topology == 'split' else visible[local]
    if a.topology == 'split':
        assert visible == ['4', '5', '6', '7'], visible
    train, val = TokenCache(a.data), TokenCache(a.data, 'val')
    schedule = windows(len(train), world, a.batch_size, a.accumulation)
    steps_per_epoch = len(schedule)
    total_steps = steps_per_epoch * a.epochs

    def epoch_order(epoch):
        order = list(range(len(train)))
        random.Random(42 + epoch).shuffle(order)
        return order

    a.output.mkdir(parents=True, exist_ok=True)
    assert not (a.output / 'recipe.json').exists(), 'Use a new output directory for every launch/resume'
    record = dict(
        specforge_sha=SPEC_SHA,
        target=TARGET,
        topology=a.topology,
        world_size=world,
        sglang_sha=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=os.environ['D2_REPO'], text=True).strip(),
        actual_specforge_sha=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=os.environ['D2_SPEC'], text=True).strip(),
        training_script_sha256=sha(Path(__file__)),
        rank_hosts=hosts,
        batch_size=a.batch_size,
        accumulation=a.accumulation,
        global_batch_size=world * a.batch_size * a.accumulation,
        dataset_epochs=a.epochs,
        train_rows=len(train),
        val_rows=len(val),
        total_steps=total_steps,
        steps_per_epoch=steps_per_epoch,
        warmup_reference_steps=steps_per_epoch,
        shuffle_seed=42,
        learning_rate=0.0005,
        scheduler='constant',
        warmup_ratio=0.05,
        anchors=512,
        weighting='exponential',
        gamma=7.0,
        token_loss='ce',
        selector_coefficient=1.0,
        config_sha256=sha(Path(__file__).with_name('ouro-1.4b-dflash2.json')),
        data_manifest_sha256=sha(a.data / 'manifest.json'),
        smoke=bool(a.stop_after),
    )
    assert record['actual_specforge_sha'] == SPEC_SHA
    if not a.stop_after:
        assert record['data_manifest_sha256'] == DATA_MANIFEST_SHA
        assert len(train) == 893469 and len(val) == 1232 and steps_per_epoch == 13961
    stop = [False]

    def on_signal(signum, frame):
        stop[0] = True

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    capture = None
    backend = None
    pool = None
    tracker = None
    resume_info = {}
    step = 0
    consumed = 0
    stopping = torch.tensor(0, device='cuda')
    try:
        torch.manual_seed(42)
        draft = make_draft('cuda', backend='flex_attention')
        configure_kernels(draft, use_liger=True, use_fused_conv=None)
        objective = make_objective(draft)
        spec = program_spec(objective)
        backend = FSDPTrainingBackend(
            ParallelConfig(world, 'SHARD_GRAD_OP', fsdp_process_group=dist.group.WORLD),
            precision=PrecisionSpec.resolve(runtime='fsdp', model_dtype=torch.bfloat16, sharding_strategy='SHARD_GRAD_OP'),
            optimizer_spec=OptimizerSpec(lr=0.0005),
            scheduler_spec=SchedulerSpec(kind='constant', total_steps=steps_per_epoch, warmup_ratio=0.05),
            max_grad_norm=1.0,
        )
        wrapped = backend.prepare_model(objective, frozen_modules=objective.frozen_modules, blocks=spec.partition.blocks)
        runner = DataParallelRunner(wrapped, backend, spec)
        torch.manual_seed(42 + rank)
        if a.resume:
            info = json.loads((a.resume / 'complete.json').read_text())
            resume_info = info
            for key in ('world_size', 'global_batch_size', 'steps_per_epoch', 'warmup_reference_steps', 'config_sha256', 'data_manifest_sha256'):
                assert info['recipe'][key] == record[key], key
            assert sha(a.resume / 'model.pt') == info['model_file_sha256']
            model = torch.load(a.resume / 'model.pt', map_location='cpu', weights_only=False)
            local_state = torch.load(a.resume / f'rank{rank}.pt', map_location='cpu', weights_only=False)
            backend.load_state_dict(dict(model=model, **local_state))
            del model, local_state
            step, consumed = info['step'], info['consumed_samples']
            assert step < total_steps and (a.stop_after is None or a.stop_after > step)
            expected_consumed = (step // steps_per_epoch) * len(train) + min((step % steps_per_epoch) * world * a.batch_size * a.accumulation, len(train))
            assert consumed == expected_consumed
            assert info['epoch_cursor'] == step // steps_per_epoch and info['step_in_epoch'] == step % steps_per_epoch
            assert not info['recipe']['smoke'] or a.stop_after, 'A smoke checkpoint cannot seed formal training'
            restored = backend._module_state_dict()
            if rank == 0:
                digest = state_hash(restored)
                assert digest == info['weight_tensor_sha256']
                save(a.output / 'resume-check.json', dict(
                    passed=True,
                    step=step,
                    consumed_samples=consumed,
                    weight_tensor_sha256=digest,
                    source=str(a.resume),
                ))
            del restored
        if rank == 0:
            from wandb_tracking import Tracker, train_metrics, val_metrics
            previous = resume_info.get('recipe', {})
            history = list(previous.get('history_runs', []))
            if a.resume:
                history.append(str(a.resume.parent))
            record.update(
                history_runs=list(dict.fromkeys(history)),
                target_total_ut_steps=TOTAL_UT_STEPS,
                target_physical_layers=PHYSICAL_LAYERS,
                target_layer_ids=TAPS,
                block_size=8,
                conv_kernel_size=2,
                conv_group_size=16,
                selector_rank=256,
                selector_top_k=16,
                capture_topology='A10(GPU0-3)+A11(GPU4-7) 8-GPU colocated IB-NCCL' if set(hosts) == {'a10', 'a11'} else 'A10 8-GPU colocated',
                tmux_sessions=['ouro-1.4b-dflash2-train-a10', 'ouro-1.4b-dflash2-train-a11'] if set(hosts) == {'a10', 'a11'} else ['ouro-1.4b-dflash2-train-a10'],
            )
            tracker = Tracker(a.output, record, a.wandb_project, a.wandb_name, a.wandb_mode, previous)
            record.update(tracker.refresh())
            save(a.output / 'recipe.json', record)
            tracker.replay(record['history_runs'], step, len(train))
        capture = Capture(capture_gpu, a.output / f'capture-rank{rank}.log')
        save(a.output / f'capture-provenance-rank{rank}.json', capture.provenance)
        pool = ThreadPoolExecutor(max_workers=1)

        def make_batch(dataset, indices):
            # All ranks participate in the final collective, even when a rank
            # has no real samples. Its masked dummy contributes zero weight.
            rows = [dataset[i] for i in indices]
            if not rows:
                row = dataset[0]
                row['loss_mask'].zero_()
                row['sample_id'] = -1
                rows = [row]
            batch = collate(rows)
            batch['hidden_states'] = capture(batch)
            ids = [str(i) for i in batch.pop('sample_ids')]
            return TrainBatch(ids, 'dflash', batch)

        def checkpoint():
            state = backend.state_dict()
            destination = a.output / f'step-{step:07d}'
            if rank == 0:
                destination.mkdir(exist_ok=False)
            dist.barrier()
            destination.mkdir(parents=True, exist_ok=True)
            tmp = destination / f'rank{rank}.pt.partial'
            torch.save({'optimizer': state['optimizer'], 'rng': state['rng']}, tmp)
            tmp.rename(destination / f'rank{rank}.pt')
            if rank == 0:
                model = state['model']
                digest = state_hash(model)
                torch.save(model, destination / 'model.pt')
                with torch.random.fork_rng(devices=[]):
                    replica = make_draft('cpu')
                    replica.load_state_dict(objective.draft_state(model), strict=True)
                    save_draft(replica, destination / 'canonical')
                    del replica
                if tracker:
                    record.update(tracker.refresh())
                    save(a.output / 'recipe.json', record)
                info = dict(
                    step=step,
                    consumed_samples=consumed,
                    recipe=record,
                    epoch_cursor=step // steps_per_epoch,
                    step_in_epoch=step % steps_per_epoch,
                    model_file_sha256=sha(destination / 'model.pt'),
                    weight_tensor_sha256=digest,
                )
            dist.barrier()
            if rank == 0:
                save(destination / 'complete.json', info)
            dist.barrier()
            del state
            return destination

        def validate(limit):
            totals = {}
            with runner.evaluation():
                count = min(limit, len(val))
                for micro in range(math.ceil(count / (world * a.batch_size))):
                    indices = local_slice(list(range(count)), micro, rank, world, a.batch_size)
                    b = make_batch(val, indices)
                    result = runner.evaluate(b, StepContext(global_step=step, total_steps=total_steps))
                    metrics = dict(result.ratios, loss=(result.numerator, result.denominator))
                    for key, pair in metrics.items():
                        pair = torch.stack([v.detach().float() for v in pair])
                        totals[key] = totals.get(key, torch.zeros_like(pair)) + pair
            report = {}
            for key, value in sorted(totals.items()):
                dist.all_reduce(value)
                report[key] = dict(
                    numerator=value[0].cpu().tolist(),
                    denominator=value[1].cpu().tolist(),
                    value=(value[0] / value[1].clamp_min(1)).cpu().tolist(),
                )
            if rank == 0:
                validation = dict(step=step, full=count == len(val), samples=count, metrics=report)
                save(a.output / f'validation-step-{step}.json', validation)
                if tracker:
                    tracker.event(step, val_metrics(validation))

        timer = time.perf_counter()
        start_consumed = consumed
        smoke_end = False
        while step < total_steps:
            epoch = step // steps_per_epoch
            order = epoch_order(epoch)
            micros = [m for window in schedule[step % steps_per_epoch:] for m in window]
            iterator = iter(micros)

            def submit_next():
                m = next(iterator, None)
                return None if m is None else pool.submit(make_batch, train, local_slice(order, m, rank, world, a.batch_size))

            future = submit_next()
            while step < (epoch + 1) * steps_per_epoch:
                window = schedule[step % steps_per_epoch]
                began = time.perf_counter()
                for j, _micro in enumerate(window):
                    batch = future.result()
                    future = submit_next()
                    pending = runner.forward_backward(
                        batch,
                        StepContext(
                            global_step=step,
                            total_steps=total_steps,
                            accumulation_steps=len(window),
                            collect_detailed_metrics=(a.wandb_mode == 'online' or step % 10 == 0),
                        ),
                        is_boundary=(j == len(window) - 1),
                    )
                metrics = runner.apply_step(pending)
                values = metrics.materialize()
                assert math.isfinite(values['loss']) and math.isfinite(values['grad_norm']), values
                step += 1
                consumed = epoch * len(train) + min((window[-1] + 1) * world * a.batch_size, len(train))
                if rank == 0:
                    elapsed = time.perf_counter() - timer
                    rate = (consumed - start_consumed) / elapsed
                    row = dict(
                        step=step,
                        total_steps=total_steps,
                        epoch_cursor=step // steps_per_epoch,
                        step_in_epoch=step % steps_per_epoch,
                        consumed_samples=consumed,
                        step_seconds=time.perf_counter() - began,
                        elapsed_seconds=elapsed,
                        samples_per_second=rate,
                        eta_seconds=(a.epochs * len(train) - consumed) / rate,
                        learning_rate=metrics.learning_rate,
                        metrics=values,
                        cuda_allocated_bytes=torch.cuda.memory_allocated(),
                        cuda_reserved_bytes=torch.cuda.memory_reserved(),
                    )
                    with (a.output / 'training.jsonl').open('a') as f:
                        f.write(json.dumps(row) + '\n')
                    print(json.dumps(row), flush=True)
                    if tracker:
                        tracker.event(step, train_metrics(row, len(train)))
                stopping = torch.tensor(int(stop[0]), device='cuda')
                dist.all_reduce(stopping, op=dist.ReduceOp.MAX)
                epoch_end = (step % steps_per_epoch == 0)
                smoke_end = bool(a.stop_after and step >= a.stop_after)
                if epoch_end or smoke_end or bool(stopping) or (step % a.save_interval == 0):
                    if future is not None:
                        future.result()
                    rng = backend._rng_state()
                    try:
                        validate(len(val) if epoch_end else a.quick_val)
                    finally:
                        backend._set_rng_state(rng)
                    checkpoint()
                if epoch_end or smoke_end or bool(stopping):
                    break
            if smoke_end or bool(stopping):
                break
        if rank == 0:
            save(a.output / 'outcome.json', dict(
                step=step,
                consumed_samples=consumed,
                full_epoch=(step == total_steps),
                epochs_completed=step // steps_per_epoch,
                epoch_cursor=step // steps_per_epoch,
                step_in_epoch=step % steps_per_epoch,
                stopped_by_signal=bool(stopping),
                smoke=bool(a.stop_after),
            ))
    finally:
        if tracker is not None:
            tracker.close()
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
        if capture is not None:
            capture.close()
        if backend is not None:
            backend.close()
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
