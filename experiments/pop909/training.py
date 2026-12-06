"""Shared POP909 Gaussian-DDPM training, with a separate format and run per backbone.

Only a completed *and validated* update is checkpointed. On interruption, resume
from last.pt; work since that checkpoint is replayed, never a partial AdamW step.
Before the first validation there is no resumable checkpoint. last.pt is committed
first and contains the validation report, so resume can finish publishing best.pt
and metrics/<update>.json if interrupted between file replacements.
"""

import json
import math
import os
import pickle
import random
import shutil
import tempfile
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path
from uuid import uuid4

import torch

from .data import DEFAULT_DATA, file_sha256, load_splits
from .transformer_ddpm.evaluation import evaluate
from .transformer_ddpm.model import Config, CosineDDPM, METER_TO_ID, MelodyTransformer, noise_mse, pack

DIFFUSION_STEPS = Config().diffusion_steps
_DATASET = 'POP909'


def _components(model_type):
    if model_type == 'transformer':
        return Config(), MelodyTransformer
    if model_type == 'unet':
        from .unet_ddpm.model import UnetConfig, MelodyUNet
        return UnetConfig(), MelodyUNet
    raise ValueError(f'unsupported backbone: {model_type}')


def _check_int(name, value, minimum):
    if type(value) is not int or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')


def _check_seed(value):
    if type(value) is not int or not -(1 << 63) <= value < (1 << 64):
        raise ValueError('seed must be in the PyTorch manual_seed range [-2^63, 2^64-1]')


@dataclass(frozen=True)
class _TrainConfig:
    steps: int = 20_000
    batch_size: int = 128
    lr: float = 2e-4
    warmup_steps: int = 500
    eval_every: int = 1_000
    seed: int = 7
    optimizer: str = 'AdamW'
    clip_grad_norm: float = 1.0

    def __post_init__(self):
        for name in ('steps', 'batch_size', 'eval_every'):
            _check_int(name, getattr(self, name), 1)
        _check_int('warmup_steps', self.warmup_steps, 0)
        _check_seed(self.seed)
        if not math.isfinite(self.lr) or self.lr <= 0:
            raise ValueError('lr must be finite and positive')
        if self.optimizer != 'AdamW' or self.clip_grad_norm != 1.0:
            raise ValueError('this checkpoint format uses AdamW and gradient clipping at 1.0')


def _check_eval_config(opts, diffusion_steps):
    if set(opts) != {'noise_steps', 'groups', 'seed', 'batch_size'}:
        raise ValueError('invalid eval_config fields')
    _check_int('val_groups', opts['groups'], 0)
    _check_int('eval_batch_size', opts['batch_size'], 1)
    _check_seed(opts['seed'])
    ts = opts['noise_steps']
    if (not isinstance(ts, list) or not ts
            or any(type(t) is not int or not 0 <= t <= diffusion_steps for t in ts)
            or len(set(ts)) != len(ts)):
        raise ValueError(f'noise_steps must be distinct integers in [0, {diffusion_steps}]')


def load_checkpoint(path, *, for_inference=False, model_type='transformer'):
    """Load a checkpoint for one explicit backbone; never reinterpret another model's weights."""
    architecture, _ = _components(model_type)
    format_name = f'pop909/{model_type}_ddpm/v1'
    weights_format = f'pop909/{model_type}_ddpm/weights-v1'
    try:
        state = torch.load(path, map_location='cpu', weights_only=True)
    except (pickle.UnpicklingError, EOFError, RuntimeError, ValueError, IndexError) as exc:
        raise ValueError(f'{path}: cannot read a complete weights-only POP909 checkpoint: {exc}') from exc
    if not isinstance(state, dict) or state.get('dataset_id') != _DATASET or state.get('format') not in (format_name, weights_format):
        raise ValueError(f'{path}: expected a POP909 {model_type} checkpoint; cannot mix experiments')
    pretrained = state['format'] == weights_format
    if pretrained and not for_inference:
        raise ValueError(f'{path}: pretrained weights have no optimizer or RNG state; resume needs a training last.pt')
    required = {'dataset_sha256', 'train_meters', 'model_config', 'eval_config', 'update', 'model'}
    if not pretrained:
        required.update(('run_id', 'data_path', 'device_type', 'train_config', 'best_update', 'best_score',
                         'validation', 'optimizer', 'rng'))
    if missing := required.difference(state):
        raise ValueError(f'{path}: incomplete checkpoint, missing {sorted(missing)}')
    try:
        if state['model_config'] != asdict(architecture):
            raise ValueError(f'incompatible {model_type} architecture')
        if state.get('diffusion_steps', DIFFUSION_STEPS) != DIFFUSION_STEPS:
            raise ValueError('incompatible diffusion schedule')
        _check_eval_config(state['eval_config'], DIFFUSION_STEPS)
        digest = state['dataset_sha256']
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
            raise ValueError('invalid dataset SHA-256 digest')
        meters = state['train_meters']
        if not meters or meters != sorted(set(meters)) or any(m not in METER_TO_ID for m in meters):
            raise ValueError('invalid train_meters')
        step = state['update']
        _check_int('update', step, 1)
        if pretrained:
            return state
        saved = state['train_config']
        if set(saved) != set(asdict(_TrainConfig())):
            raise ValueError('incomplete or incompatible train_config')
        cfg = _TrainConfig(**saved)
        if state['device_type'] not in ('cpu', 'cuda'):
            raise ValueError('unsupported training device type')
        best = state['best_update']
        _check_int('best_update', best, 1)
        report = state['validation']
        score = report['selection_score']
        if not (best <= step <= cfg.steps and report['split'] == 'validation' and report['update'] == step
                and math.isfinite(score) and math.isfinite(state['best_score']) and score <= state['best_score']
                and (best != step or score == state['best_score'])):
            raise ValueError('inconsistent completed update or validation score')
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f'{path}: invalid checkpoint metadata: {exc}') from exc
    return state


@contextmanager
def _atomic_writer(path):
    tmp = tempfile.NamedTemporaryFile(dir=path.parent, prefix=f'.{path.name}.', suffix='.tmp', delete=False)
    try:
        with tmp:
            yield tmp
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def _publish_best(directory):
    # Copy the already-committed bytes, not a second serialization of live tensors.
    with (directory / 'last.pt').open('rb') as source, _atomic_writer(directory / 'best.pt') as dest:
        shutil.copyfileobj(source, dest)


def _report_bytes(report):
    return (json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8')


def _publish_report(directory, step, contents):
    path = directory / 'metrics' / f'{step:08d}.json'
    if path.exists():
        if path.read_bytes() != contents:
            raise ValueError(f'{path}: existing metrics disagree with last.pt; check the run directory')
        return
    with _atomic_writer(path) as dest:
        dest.write(contents)


def _recover_outputs(directory, last, model_type):
    """Idempotently finish an interrupted publication; never replace an equal or better best."""
    best_path = directory / 'best.pt'
    matched = False
    if best_path.exists():
        best = load_checkpoint(best_path, model_type=model_type)
        same_run = all(best[k] == last[k] for k in ('run_id', 'dataset_sha256', 'device_type', 'eval_config'))
        matched = (best['update'], best['best_score']) == (last['best_update'], last['best_score'])
        # The only normal mismatch is last.pt committed immediately before publishing a new strict best.
        superseded = best['update'] < last['best_update'] and best['best_score'] < last['best_score']
        if not same_run or best['best_update'] != best['update'] or not (matched or superseded):
            raise ValueError(f'{best_path}: does not match last.pt; restore the checkpoints from the same run')
    if not matched:
        if last['best_update'] != last['update']:
            raise ValueError(f'{best_path}: missing the earlier best at update {last["best_update"]}; restore it')
        _publish_best(directory)
    _publish_report(directory, last['update'], _report_bytes(last['validation']))


def _restore(state, model, optimizer, sampler, device, noise_rng):
    try:
        model.load_state_dict(state.pop('model'))
        optimizer.load_state_dict(state.pop('optimizer'))
        for parameter in model.parameters():
            moments = optimizer.state.get(parameter, {})
            if ('step' not in moments or any(k not in moments or moments[k].shape != parameter.shape
                                             for k in ('exp_avg', 'exp_avg_sq'))):
                raise ValueError('missing or incompatible AdamW moments')
        rng = state.pop('rng')
        sampler.setstate(rng['sampler'])
        torch.set_rng_state(rng['cpu'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state(rng['cuda'], device=device)
        if noise_rng is not None:
            noise_rng.set_state(rng['noise'])
    except (KeyError, TypeError, ValueError, IndexError, AttributeError, RuntimeError) as exc:
        raise ValueError(f'cannot restore model, AdamW or RNG state from last.pt: {exc}') from exc


def _update(model, ddpm, optimizer, sampler, rows, cfg, device, lr, noise_rng):
    batch = [sampler.choice(rows) for _ in range(cfg.batch_size)]  # uniform over train windows, with replacement
    clean, cond = pack(batch, device)
    t = torch.randint(1, ddpm.steps + 1, (cfg.batch_size,), device=device, generator=noise_rng)
    x, eps = ddpm.perturb(clean, t, cond[0], generator=noise_rng)
    for group in optimizer.param_groups:
        group['lr'] = lr
    optimizer.zero_grad(set_to_none=True)
    loss = noise_mse(model, x, t, cond, eps)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_grad_norm, error_if_nonfinite=True)
    optimizer.step()
    return loss.detach()


def _fit(directory, path, cfg, opts, device, state=None, *, model_type='transformer'):
    device = torch.device(device)
    if device.type not in ('cpu', 'cuda'):
        raise ValueError('training supports CPU and CUDA devices')
    if state is not None and state['device_type'] != device.type:
        raise ValueError(f"last.pt used {state['device_type']}; resume with --device {state['device_type']}")
    if state is None:
        directory.mkdir(parents=True, exist_ok=True)
        if any(directory.iterdir()):
            raise FileExistsError(f'{directory}: train needs a new or empty directory; use resume for an existing run')
    else:
        if cfg.steps < state['update']:
            raise ValueError(f"--steps is a total; last.pt has already completed {state['update']} updates")
        if not (directory / 'metrics').is_dir():
            raise ValueError(f'{directory}: missing metrics directory; resume in the original run directory')

    arch, model_factory = _components(model_type)
    _check_eval_config(opts, DIFFUSION_STEPS)
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f'{path}: dataset not found; use --data to specify the matching POP909 JSONL')
    digest = file_sha256(path)
    if state is not None and digest != state['dataset_sha256']:
        raise ValueError(f'{path}: dataset SHA-256 mismatch; resume requires the exact original JSONL bytes')
    rows = load_splits(path, ('train', 'validation'))
    train_rows, val_rows = rows['train'], rows['validation']
    if not train_rows or not val_rows:
        raise ValueError('POP909 training requires nonempty train and validation splits')
    meters = sorted({row['meter'] for row in train_rows})

    sampler = random.Random(cfg.seed)
    noise_rng = None
    if model_type == 'unet':
        # Match the small-batch comparison: corruption is independent of dropout.
        noise_rng = torch.Generator(device=device).manual_seed(cfg.seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
    if state is None:
        (directory / 'metrics').mkdir()  # exclusive reservation if two fresh trainers saw an empty directory
        torch.default_generator.manual_seed(cfg.seed)
        if device.type == 'cuda':
            with torch.cuda.device(device):
                torch.cuda.manual_seed(cfg.seed)
    model = model_factory(arch).to(device)
    ddpm = CosineDDPM(device, DIFFUSION_STEPS)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    if state is None:
        if model_type == 'unet':
            dropout_seed = (cfg.seed + 1) % (1 << 64)
            torch.default_generator.manual_seed(dropout_seed)
            if device.type == 'cuda':
                with torch.cuda.device(device):
                    torch.cuda.manual_seed(dropout_seed)
        run_id, completed, best_update, best_score = uuid4().hex, 0, 0, -math.inf
    else:
        if meters != state['train_meters']:
            raise ValueError('training meters do not match last.pt')
        # Restore *after* random parameter initialization. The next random draws belong to the next update.
        _restore(state, model, optimizer, sampler, device, noise_rng)
        _recover_outputs(directory, state, model_type)
        run_id, completed = state['run_id'], state['update']
        best_update, best_score = state['best_update'], state['best_score']
    if completed == cfg.steps:
        print(f'already at update {completed}; use --steps N > {completed} to continue (checkpoint unchanged)')
        return

    metadata = dict(format=f'pop909/{model_type}_ddpm/v1', dataset_id=_DATASET,
                    dataset_sha256=digest, data_path=str(path), diffusion_steps=DIFFUSION_STEPS,
                    model_config=asdict(arch), train_config=asdict(cfg), eval_config=opts, train_meters=meters,
                    run_id=run_id, device_type=device.type)
    print(f'{directory}: {len(train_rows)} train / {len(val_rows)} validation windows; '
          f'{model_type}, parameters={sum(p.numel() for p in model.parameters())}, '
          f'{device}, batch={cfg.batch_size}, updates {completed + 1}..{cfg.steps}', flush=True)
    model.train()
    for step in range(completed + 1, cfg.steps + 1):
        lr = cfg.lr * min(1., step / max(1, cfg.warmup_steps))
        loss = _update(model, ddpm, optimizer, sampler, train_rows, cfg, device, lr, noise_rng)
        validate = step % cfg.eval_every == 0 or step == cfg.steps
        if validate or step == completed + 1 or step % 100 == 0:
            print(f'update={step}/{cfg.steps} train_noise_mse={loss.item():.6f} lr={lr:.6g}', flush=True)
        if not validate:
            continue

        model.eval()
        # An extra final validation on a short run must not affect a later continuation.
        with torch.inference_mode(), torch.random.fork_rng(devices=[device] if device.type == 'cuda' else []):
            report = evaluate(model, ddpm, val_rows, device=device, **opts)
        model.train()
        score = float(report['selection_score'])
        if not math.isfinite(score):
            raise ValueError(f'update {step}: validation selection_score is not finite; no checkpoint written')
        improved = score > best_score
        if improved:
            best_update, best_score = step, score
        report.update(split='validation', update=step, eval_config=opts, dataset_sha256=digest,
                      train_noise_mse=loss.item(), lr=lr)
        contents = _report_bytes(report)
        report = json.loads(contents)  # Only plain JSON types enter the weights-only checkpoint.
        rng = dict(sampler=sampler.getstate(), cpu=torch.get_rng_state(),
                   cuda=torch.cuda.get_rng_state(device) if device.type == 'cuda' else None)
        if noise_rng is not None:
            rng['noise'] = noise_rng.get_state()
        snapshot = dict(metadata, update=step, best_update=best_update, best_score=best_score, validation=report,
                        model=model.state_dict(), optimizer=optimizer.state_dict(), rng=rng)
        with _atomic_writer(directory / 'last.pt') as dest:
            torch.save(snapshot, dest)
        if improved:
            _publish_best(directory)
        _publish_report(directory, step, contents)
        print(f'validation update={step} score={score:.6f} best={best_score:.6f} at {best_update}', flush=True)


def train(args, device, *, model_type='transformer'):
    cfg = _TrainConfig(steps=args.steps, batch_size=args.batch_size, lr=args.lr, warmup_steps=args.warmup_steps,
                       eval_every=args.eval_every, seed=args.seed)
    opts = dict(noise_steps=args.noise_steps, groups=args.val_groups, seed=args.seed, batch_size=args.eval_batch_size)
    _fit(args.run_dir, args.data, cfg, opts, device, model_type=model_type)


def resume(args, device, *, model_type='transformer'):
    path = args.run_dir / 'last.pt'
    if not path.is_file():
        raise FileNotFoundError(f'{path}: no validated checkpoint; choose the original run or train in a fresh directory')
    state = load_checkpoint(path, model_type=model_type)
    cfg = _TrainConfig(**state['train_config'])
    if args.steps is not None:
        cfg = replace(cfg, steps=args.steps)
    _fit(args.run_dir, args.data if args.data is not None else state['data_path'], cfg, state['eval_config'],
         device, state, model_type=model_type)


def add_training_commands(subparsers, *, model_type='transformer'):
    _components(model_type)
    cli = subparsers.add_parser('train', help='start a fresh POP909 run; checkpoint after each validation')
    cli.set_defaults(handler=partial(train, model_type=model_type))
    cli.add_argument('--run-dir', type=Path, required=True, help='new or empty output directory')
    cli.add_argument('--data', type=Path, default=DEFAULT_DATA, help='one POP909 samples.jsonl')
    cli.add_argument('--steps', type=int, default=100_000 if model_type == 'unet' else _TrainConfig.steps,
                     help='total AdamW updates')
    cli.add_argument('--batch-size', type=int, default=32 if model_type == 'unet' else _TrainConfig.batch_size)
    cli.add_argument('--lr', type=float, default=_TrainConfig.lr, help='learning rate after linear warmup')
    cli.add_argument('--warmup-steps', type=int, default=_TrainConfig.warmup_steps, help='0 disables warmup')
    cli.add_argument('--eval-every', type=int, default=_TrainConfig.eval_every, help='validation/checkpoint interval')
    cli.add_argument('--val-groups', type=int, default=32, help='fixed validation songs; 0 uses all validation windows')
    cli.add_argument('--noise-steps', type=int, nargs='+', default=[64, 128, 192])
    cli.add_argument('--eval-batch-size', type=int, default=32 if model_type == 'unet' else 16)
    cli.add_argument('--seed', type=int, default=_TrainConfig.seed)

    cli = subparsers.add_parser('resume', help='continue after the last validated update, replaying any unsaved work')
    cli.set_defaults(handler=partial(resume, model_type=model_type))
    cli.add_argument('--run-dir', type=Path, required=True, help='existing run containing last.pt')
    cli.add_argument('--steps', type=int, help='new total updates (not additional); default: saved budget')
    cli.add_argument('--data', type=Path, help='relocated data file with the same SHA-256; default: saved path')
