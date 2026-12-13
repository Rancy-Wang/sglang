"""Rank-zero owned, durable, nonblocking W&B scalar/config reporting.

The GPU process never makes network calls. Its child uploads numeric events,
never tensors, prompts, checkpoints or credentials. Local JSONL is authoritative.
"""
import argparse
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time
from common import ROOT, save


def warn(path, phase, error):
    # Do not stringify external exceptions: HTTP messages may contain secrets.
    with Path(path).open('a') as f:
        f.write(json.dumps({'time': time.time(), 'phase': phase, 'error_type': type(error).__name__}) + '\n')


def train_metrics(row, train_rows):
    return {
        **{'train/' + k: v for k, v in row['metrics'].items()},
        'train/lr': row['learning_rate'],
        'train/epoch': row['consumed_samples'] / train_rows,
        'train/consumed_samples': row['consumed_samples'],
        'perf/step_seconds': row['step_seconds'],
        'perf/samples_per_second': row['samples_per_second'],
        'perf/eta_hours': row['eta_seconds'] / 3600,
    }


def val_metrics(report):
    result = {'val/full': int(report['full']), 'val/samples': report['samples']}
    for key, metric in report['metrics'].items():
        value = metric['value']
        if isinstance(value, list):
            for i, v in enumerate(value):
                result[f'val/{key}/position_{i}'] = v
        else:
            result['val/' + key] = value
    return result


class PendingStep:
    """Merge train + val at the same native W&B step; skip committed replay."""

    def __init__(self, run, remote_last=-1, on_commit=None):
        self.run = run
        self.last = max(int(run.step) - 1, remote_last)
        self.step = None
        self.data = {}
        self.on_commit = on_commit

    def emit(self):
        if self.step is not None:
            self.run.log(self.data, step=self.step)
            self.last = self.step
            self.step = None
            self.data = {}
            if self.on_commit:
                self.on_commit(self.last)

    def add(self, event):
        step = event['step']
        if step <= self.last:
            return
        if self.step is not None and step != self.step:
            assert step > self.step
            self.emit()
        self.step = step
        self.data.update(event['metrics'])


class Tracker:
    def __init__(self, output, recipe, project, name, mode, previous=None):
        assert int(os.environ.get('RANK', '0')) == 0
        self.output = Path(output)
        self.mode = mode
        self.proc = None
        self.log = None
        self.directory = self.output / 'wandb-events'
        self.directory.mkdir(parents=True, exist_ok=True)
        self.warning = self.directory / 'warnings.jsonl'
        self.outbox = self.directory / 'events.jsonl'
        previous = previous or {}
        self.metadata = {
            'wandb_run_id': previous.get('wandb_run_id') or secrets.token_hex(4),
            'wandb_url': previous.get('wandb_url'),
            'wandb_project': project,
            'wandb_mode': mode,
            'wandb_last_uploaded_step': previous.get('wandb_last_uploaded_step', -1),
        }
        self.state = self.directory / 'state.json'
        save(self.directory / 'identity.json', self.metadata)
        if mode == 'disabled':
            return
        settings = dict(
            self.metadata,
            name=name,
            config=recipe,
            tags=['smoke' if recipe['smoke'] else 'full-epoch', 'a10-8gpu-colocated', 'ouro-1.4b-thinking'],
        )
        save(self.directory / 'config.json', settings)
        self.outbox.touch(exist_ok=False)
        try:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES='')
            for key in list(env):
                if key in {'RANK', 'LOCAL_RANK', 'WORLD_SIZE', 'LOCAL_WORLD_SIZE', 'MASTER_ADDR', 'MASTER_PORT'} or key.startswith('TORCHELASTIC_'):
                    env.pop(key)
            self.log = (self.directory / 'sdk.log').open('w')
            self.proc = subprocess.Popen(
                [sys.executable, '-u', __file__, '--worker', str(self.directory)],
                env=env,
                stdout=self.log,
                stderr=subprocess.STDOUT,
            )
            # Startup only, bounded; step-time GPU work never waits for W&B.
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline and self.proc.poll() is None:
                if self.state.exists():
                    state = json.loads(self.state.read_text())
                    if state.get('wandb_url'):
                        self.metadata.update({k: state[k] for k in self.metadata if k in state})
                        break
                time.sleep(0.1)
        except Exception as error:
            warn(self.warning, 'launch', error)

    def event(self, step, metrics):
        if self.mode == 'disabled':
            return
        try:
            with self.outbox.open('a') as f:
                f.write(json.dumps({'step': step, 'metrics': metrics}) + '\n')
        except Exception as error:
            warn(self.warning, 'local_outbox', error)

    def replay(self, directories, through, train_rows):
        events = {}
        for folder in directories:
            folder = Path(folder)
            assert folder.is_relative_to(ROOT)
            path = folder / 'training.jsonl'
            if path.exists():
                for line in path.read_text().splitlines():
                    row = json.loads(line)
                    if row['step'] <= through:
                        events.setdefault(row['step'], {}).update(train_metrics(row, train_rows))
            for path in folder.glob('validation-step-*.json'):
                report = json.loads(path.read_text())
                if report['step'] <= through:
                    events.setdefault(report['step'], {}).update(val_metrics(report))
        for step, metrics in sorted(events.items()):
            self.event(step, metrics)

    def refresh(self):
        if self.state.exists():
            try:
                state = json.loads(self.state.read_text())
                self.metadata.update({k: state[k] for k in self.metadata if k in state})
            except Exception as error:
                warn(self.warning, 'metadata', error)
        return self.metadata

    def close(self):
        if self.proc is None:
            return
        (self.directory / 'finish').touch()
        try:
            self.proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
            warn(self.warning, 'finish_timeout', TimeoutError())
        if self.log:
            self.log.close()


def worker(directory):
    import wandb
    config = json.loads((directory / 'config.json').read_text())
    run = None
    warning = directory / 'warnings.jsonl'
    try:
        while run is None:
            try:
                run = wandb.init(
                    project=config['wandb_project'],
                    name=config['name'],
                    mode=config['wandb_mode'],
                    id=config['wandb_run_id'],
                    resume='allow',
                    config=config['config'],
                    tags=config['tags'],
                    allow_val_change=True,
                    dir=os.environ['WANDB_DIR'],
                    settings=wandb.Settings(init_timeout=10, save_code=False, disable_git=True),
                )
            except Exception as error:
                warn(warning, 'init', error)
                for _ in range(60):
                    if (directory / 'finish').exists():
                        return
                    time.sleep(1)
        metadata = {k: config[k] for k in ('wandb_run_id', 'wandb_project', 'wandb_mode')}
        metadata.update(wandb_url=run.url, status='online', pid=os.getpid())
        save(directory / 'state.json', metadata)
        while True:
            try:
                public = wandb.Api(timeout=10).run(f'{run.entity}/{run.project}/{run.id}')
                remote_last = public.lastHistoryStep
                remote_last = -1 if remote_last is None else int(remote_last)
                break
            except Exception as error:
                warn(warning, 'resume_watermark', error)
                if (directory / 'finish').exists():
                    return
                time.sleep(2)

        def committed(step):
            metadata['wandb_last_uploaded_step'] = step
            save(directory / 'state.json', metadata)

        pending = PendingStep(run, max(remote_last, config.get('wandb_last_uploaded_step', -1)), committed)
        committed(pending.last)
        with (directory / 'events.jsonl').open() as f:
            while True:
                start = f.tell()
                line = f.readline()
                if line and line.endswith('\n'):
                    try:
                        pending.add(json.loads(line))
                    except Exception as error:
                        warn(warning, 'log', error)
                        f.seek(start)
                        time.sleep(2)
                elif (directory / 'finish').exists():
                    try:
                        pending.emit()
                    except Exception as error:
                        warn(warning, 'final_log', error)
                    break
                else:
                    f.seek(start)
                    time.sleep(0.2)
        metadata.update(status='finished', last_uploaded_step=pending.last, wandb_last_uploaded_step=pending.last)
        save(directory / 'state.json', metadata)
    finally:
        if run is not None:
            try:
                run.finish()
            except Exception as error:
                warn(warning, 'finish', error)


def auth(output):
    import wandb
    try:
        api = wandb.Api(timeout=15)
        viewer = api.viewer
        assert viewer is not None and bool(api.default_entity)
        result = {
            'authenticated': True,
            'default_entity_present': bool(api.default_entity),
            'wandb_version': wandb.__version__,
            'module_path': wandb.__file__,
        }
        save(output, result)
        print(json.dumps(result))
    except Exception as error:
        # Authentication is a prelaunch gate, not a silent offline fallback.
        print(json.dumps({'authenticated': False, 'error_type': type(error).__name__}))
        raise SystemExit(2)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--worker', type=Path)
    p.add_argument('--auth', type=Path)
    a = p.parse_args()
    if a.worker:
        worker(a.worker)
    elif a.auth:
        auth(a.auth)
    else:
        p.error('Choose --worker or --auth')
