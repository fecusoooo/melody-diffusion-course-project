"""Small-budget, single-seed POP909 backbone comparison; not a quality ranking."""

import argparse
from dataclasses import asdict
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import time

import torch

from experiments.pop909.data import DEFAULT_DATA, file_sha256, load_splits
from experiments.pop909.transformer_ddpm.evaluation import evaluate
from experiments.pop909.transformer_ddpm.model import (
    Config, CosineDDPM, MelodyTransformer, noise_mse, pack,
)
from experiments.pop909.unet_ddpm.model import MelodyUNet, UnetConfig


UPSTREAM_REVISION = 'c8155b1dc622e3f1ef0d53dc6e5a570ca105bcec'
UPSTREAM_URL = (
    'https://github.com/lucidrains/denoising-diffusion-pytorch/blob/'
    f'{UPSTREAM_REVISION}/denoising_diffusion_pytorch/denoising_diffusion_pytorch_1d.py'
)
NOISE_STEPS = (64, 128, 192)
DIFFUSION_STEPS = 256
WEIGHT_DECAY = 0.01
GRAD_CLIP = 1.0
CAVEAT = (
    'Small-budget, single-seed comparison from random initialization on a fixed '
    'validation panel; not a general quality claim or a test-set result. '
    'The U-Net is a documented adaptation, not bit-identical to upstream.'
)


def _json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')


def _json_hash(value):
    return hashlib.sha256(_json_bytes(value)).hexdigest()


def _write_json(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def _tensor_hash(value):
    """Only generator states and first/last real batches are copied to the CPU."""
    tensor = value.detach().contiguous().cpu()
    digest = hashlib.sha256(_json_bytes({'shape': list(tensor.shape), 'dtype': str(tensor.dtype)}))
    digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def _start_phase(device):
    _sync(device)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    return time.perf_counter()


def _finish_phase(device, started):
    _sync(device)
    elapsed = time.perf_counter() - started
    peak = {
        'allocated_bytes': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None,
        'reserved_bytes': torch.cuda.max_memory_reserved(device) if device.type == 'cuda' else None,
    }
    return elapsed, peak


def _merge_peak(total, peak):
    for key, value in peak.items():
        if value is not None:
            total[key] = max(total[key] or 0, value)


def _validation_signature(report):
    """Model-independent quantities must match at every evaluation of both models."""
    return {
        'split': report['split'],
        'seed': report['seed'],
        'batch_size': report['batch_size'],
        'panel': report['panel'],
        'sample_count': report['sample_count'],
        'group_count': report['group_count'],
        'valid_token_count': report['valid_token_count'],
        'true_onset_count': report['true_onset_count'],
        'noisy_selection_score': report['noisy_selection_score'],
        'by_noise_step': {
            step: {key: values[key] for key in ('forward_seed', 'reverse_seed', 'noisy')}
            for step, values in report['by_noise_step'].items()
        },
    }


def _train_step(model, optimizer, ddpm, rows, sample_rng, noise_rng, sample_digest,
                device, args, update, expected):
    batch = [rows[sample_rng.randrange(len(rows))] for _ in range(args.batch_size)]
    sample_ids = [row['sample_id'] for row in batch]
    # Newline framing makes batch boundaries and ordering part of the digest.
    sample_digest.update(_json_bytes(sample_ids) + b'\n')
    clean, cond = pack(batch, device)
    times = torch.randint(1, DIFFUSION_STEPS + 1, (args.batch_size,),
                          device=device, generator=noise_rng)
    noisy, eps = ddpm.perturb(clean, times, cond[0], generator=noise_rng)
    audit = {
        'update': update,
        'batch_sample_ids_sha256': _json_hash(sample_ids),
        'cumulative_sample_ids_sha256': sample_digest.hexdigest(),
        'noise_rng_state_sha256': _tensor_hash(noise_rng.get_state()),
    }
    if update in (1, args.steps):
        audit['actual_batch_fingerprint'] = {
            'sample_ids': sample_ids,
            'timesteps': times.tolist(),
            'timesteps_sha256': _tensor_hash(times),
            'masked_noise_sha256': _tensor_hash(eps),
            'noisy_input_sha256': _tensor_hash(noisy),
        }
    if expected is not None and audit != expected:
        raise AssertionError(f'training streams differ at update {update}')

    lr = args.lr * min(1.0, update / args.warmup_steps) if args.warmup_steps else args.lr
    for group in optimizer.param_groups:
        group['lr'] = lr
    optimizer.zero_grad(set_to_none=True)
    loss = noise_mse(model, noisy, times, cond, eps)
    if not bool(torch.isfinite(loss)):
        raise FloatingPointError(f'non-finite training loss at update {update}')
    loss.backward()
    # The global norm checks every gradient and raises before an invalid update.
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP, error_if_nonfinite=True)
    optimizer.step()
    result = {'loss': loss.item(), 'gradient_norm_before_clip': grad_norm.item(), 'lr': lr, 'audit': audit}
    optimizer.zero_grad(set_to_none=True)
    return result


def _run_model(name, factory, cfg, args, device, splits, dataset_hash,
               reference_audits=None, reference_validation=None):
    out = args.out_dir / name
    out.mkdir()
    (out / 'evaluations').mkdir()
    _sync(device)
    wall_start = time.perf_counter()
    torch.manual_seed(args.seed)
    model = factory(cfg).to(device=device, dtype=torch.float32)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=WEIGHT_DECAY)
    ddpm = CosineDDPM(device, DIFFUSION_STEPS)
    # Architecture-dependent initialization must not advance the dropout stream.
    # Dropout never consumes the explicitly passed corruption generator.
    torch.manual_seed(args.seed + 1)
    sample_rng = random.Random(args.seed)
    noise_rng = torch.Generator(device=device).manual_seed(args.seed)
    initial_noise_state = _tensor_hash(noise_rng.get_state())
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    _write_json(out / 'config.json', {
        'model_name': name, 'config': asdict(cfg), 'initialization': 'random',
        'parameter_count': parameter_count, 'dataset_sha256': dataset_hash,
        'shared_run_configuration': '../run_config.json',
    })
    train_seconds = 0.0
    evaluation_seconds = 0.0
    training_peak = {'allocated_bytes': None, 'reserved_bytes': None}
    evaluation_peak = dict(training_peak)
    audits = []
    sample_digest = hashlib.sha256()
    validation_signature = reference_validation
    evaluation_records = []
    final_report = None
    schedule = sorted({0, args.steps, *range(args.eval_every, args.steps + 1, args.eval_every)})
    schedule_set = set(schedule)

    with (out / 'train.jsonl').open('x', encoding='utf-8') as train_log:
        for update in range(args.steps + 1):
            if update:
                started = _start_phase(device)
                record = _train_step(
                    model, optimizer, ddpm, splits['train'], sample_rng, noise_rng,
                    sample_digest, device, args, update,
                    reference_audits[update - 1] if reference_audits is not None else None,
                )
                elapsed, peak = _finish_phase(device, started)
                train_seconds += elapsed
                _merge_peak(training_peak, peak)
                audits.append(record['audit'])
                record.update(update=update, training_seconds=elapsed,
                              cumulative_training_seconds=train_seconds, peak_cuda_memory=peak)
                train_log.write(_json_bytes(record).decode('utf-8') + '\n')
                train_log.flush()

            if update in schedule_set:
                started = _start_phase(device)
                final_report = evaluate(
                    model, ddpm, splits['validation'], device=device,
                    noise_steps=NOISE_STEPS, groups=args.val_groups,
                    seed=args.seed, batch_size=args.eval_batch_size,
                )
                elapsed, peak = _finish_phase(device, started)
                evaluation_seconds += elapsed
                _merge_peak(evaluation_peak, peak)
                signature = _validation_signature(final_report)
                if validation_signature is None:
                    validation_signature = signature
                elif signature != validation_signature:
                    raise AssertionError(f'validation panel/direct baseline differs for {name} at update {update}')
                evaluation_record = {
                    'model_name': name, 'update': update, 'evaluation_seconds': elapsed,
                    'peak_cuda_memory': peak, 'report': final_report,
                }
                _write_json(out / 'evaluations' / f'update_{update:06d}.json', evaluation_record)
                evaluation_records.append({
                    'update': update, 'evaluation_seconds': elapsed,
                    'selection_score': final_report['selection_score'],
                })
                print(f'{name} update={update} selection_score={final_report["selection_score"]:.6f} '
                      f'train_s={train_seconds:.3f} eval_s={evaluation_seconds:.3f}', flush=True)

    pairing = {
        'update_count': len(audits),
        'initial_noise_rng_state_sha256': initial_noise_state,
        'final_noise_rng_state_sha256': _tensor_hash(noise_rng.get_state()),
        'sample_ids_order_sha256': sample_digest.hexdigest(),
        'per_update_audit_sha256': _json_hash(audits),
        'first_actual_batch': audits[0]['actual_batch_fingerprint'],
        'last_actual_batch': audits[-1]['actual_batch_fingerprint'],
        'validation_panel_and_baselines_sha256': _json_hash(validation_signature),
    }
    _write_json(out / 'pairing.json', pairing)
    with (out / 'last.pt').open('xb') as checkpoint:
        torch.save({
            'model_name': name, 'config': asdict(cfg), 'state_dict': model.state_dict(),
            'update': args.steps, 'optimizer': optimizer.state_dict(),
            'dataset_sha256': dataset_hash, 'diffusion_steps': DIFFUSION_STEPS,
        }, checkpoint)
    _sync(device)
    summary = {
        'parameter_count': parameter_count,
        'training_seconds': train_seconds,
        'evaluation_seconds': evaluation_seconds,
        'model_total_wall_seconds': time.perf_counter() - wall_start,
        'training_peak_cuda_memory': training_peak,
        'evaluation_peak_cuda_memory': evaluation_peak,
        'evaluation_updates': schedule,
        'evaluations': evaluation_records,
        'final_metrics': final_report,
        'pairing': pairing,
        'checkpoint': f'{name}/last.pt',
    }
    _write_json(out / 'summary.json', summary)
    return summary, audits, validation_signature


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--out-dir', type=Path, required=True,
                        help='New or empty directory; existing files are never overwritten.')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--steps', type=int, default=2000)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--eval-every', type=int, default=1000)
    parser.add_argument('--val-groups', type=int, default=32)
    parser.add_argument('--eval-batch-size', type=int, default=32)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--warmup-steps', type=int, default=500)
    return parser


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    for name in ('steps', 'batch_size', 'eval_every', 'val_groups', 'eval_batch_size'):
        if getattr(args, name) < 1:
            parser.error(f'--{name.replace("_", "-")} must be positive')
    if args.warmup_steps < 0:
        parser.error('--warmup-steps must be nonnegative')
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error('--lr must be finite and positive')
    if not 0 <= args.seed < 2**63 - 1:
        parser.error('--seed must be in [0, 2**63 - 2]')
    device = torch.device(args.device)
    if device.type not in ('cpu', 'cuda'):
        parser.error('--device must be cpu or cuda[:INDEX]')
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            parser.error('CUDA requested but unavailable; use --device cpu for a tiny check')
        if device.index is None:
            device = torch.device('cuda', 0)
        torch.cuda.set_device(device)
    if args.out_dir.is_symlink():
        parser.error('--out-dir must not be a symlink')
    if args.out_dir.exists() and (not args.out_dir.is_dir() or any(args.out_dir.iterdir())):
        parser.error('--out-dir must be nonexistent or an empty directory')

    # The shared loader validates the entire dataset for song leakage, but only
    # train/validation rows are returned. No test rows are evaluated or trained on.
    splits = load_splits(args.data, ('train', 'validation'))
    dataset_hash = file_sha256(args.data)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_default_dtype(torch.float32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    configs = {'transformer': Config(), 'unet': UnetConfig()}
    configuration = {
        'purpose': CAVEAT,
        'arguments': {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        'dataset': {
            'path': str(args.data.resolve()), 'sha256': dataset_hash,
            'splits': {
                split: {
                    'sample_count': len(rows),
                    'group_count': len({row['group_id'] for row in rows}),
                    'sample_ids_sha256': _json_hash([row['sample_id'] for row in rows]),
                    'group_ids_sha256': _json_hash(sorted({row['group_id'] for row in rows})),
                }
                for split, rows in splits.items()
            },
            'validation': 'Shared POP909 loader validates source, schema, unique IDs and group-disjoint splits.',
        },
        'models': {name: asdict(cfg) for name, cfg in configs.items()},
        'upstream_revision': UPSTREAM_REVISION,
        'upstream_backbone_url': UPSTREAM_URL,
        'device': str(device),
        'device_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu',
        'torch_version': str(torch.__version__),
        'cuda_version': torch.version.cuda,
        'precision': 'float32; no autocast, GradScaler or TF32',
        'optimizer': {'name': 'AdamW', 'lr': args.lr, 'weight_decay': WEIGHT_DECAY,
                      'betas': [0.9, 0.999], 'eps': 1e-8, 'clip_grad_norm': GRAD_CLIP,
                      'warmup_steps': args.warmup_steps,
                      'schedule': 'lr * min(1, update / warmup_steps), one-based update; constant after warmup'},
        'rng': {'initialization_seed': args.seed, 'dropout_seed_after_initialization': args.seed + 1,
                'sample_id_seed': args.seed, 'training_timestep_and_noise_seed': args.seed,
                'validation_seed': args.seed,
                'training_sampling': 'Independent random.Random, uniform windows with replacement',
                'training_corruption': 'Independent device torch.Generator; timestep then forward noise per update',
                'validation': 'Existing evaluator uses isolated per-level forward/reverse generators'},
        'diffusion_steps': DIFFUSION_STEPS,
        'validation_noise_steps': list(NOISE_STEPS),
        'model_order': ['transformer', 'unet'],
        'augmentation': False,
        'pretrained_initialization': False,
        'test_evaluation': False,
        'timing': 'CUDA synchronized at every training/evaluation boundary. Training includes batch packing and pairing audits; excludes evaluation, checkpoint/report/log writes and initialization. Model total wall includes those overheads.',
        'memory': 'Absolute CUDA allocated/reserved peaks measured separately for training and evaluation; CPU peaks are null.',
        'pairing': 'All ordered sample-ID batches and post-draw generator states matched per update; actual timestep/noise/input SHA256 matched on first and last updates. Full noise is never copied per update.',
    }
    _write_json(args.out_dir / 'run_config.json', configuration)
    _sync(device)
    started = time.perf_counter()
    transformer, audits, baseline = _run_model(
        'transformer', MelodyTransformer, configs['transformer'], args, device, splits, dataset_hash,
    )
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    unet, _, _ = _run_model(
        'unet', MelodyUNet, configs['unet'], args, device, splits, dataset_hash,
        reference_audits=audits, reference_validation=baseline,
    )
    if transformer['pairing'] != unet['pairing']:
        raise AssertionError('final paired training/validation audit differs between backbones')
    _sync(device)
    summary = {
        'interpretation': CAVEAT,
        'dataset_sha256': dataset_hash,
        'pairing_assertions_passed': True,
        'validation_panel_and_direct_baselines': baseline,
        'total_comparison_wall_seconds': time.perf_counter() - started,
        'models': {'transformer': transformer, 'unet': unet},
    }
    _write_json(args.out_dir / 'summary.json', summary)
    print(f'Paired comparison saved to {args.out_dir / "summary.json"}. {CAVEAT}', flush=True)


if __name__ == '__main__':
    main()
