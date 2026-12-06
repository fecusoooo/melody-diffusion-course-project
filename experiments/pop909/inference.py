"""Explicit held-out assessment and listening examples from a POP909 checkpoint."""

import json
from functools import partial
from pathlib import Path
from uuid import uuid4

import torch

from tools.melody_format import STEPS, STEPS_PER_QUARTER, sample_tokens, segment_layout
from .data import DEFAULT_DATA, file_sha256, load_splits
from .transformer_ddpm.evaluation import evaluate
from .transformer_ddpm.model import CosineDDPM, METER_TO_ID, VOCAB, conditions, decode, pack
from .training import DIFFUSION_STEPS, _components, load_checkpoint


def restore(path, device, model_type='transformer'):
    checkpoint = load_checkpoint(path, for_inference=True, model_type=model_type)
    cfg, model_factory = _components(model_type)
    model = model_factory(cfg).to(device)
    model.load_state_dict(checkpoint['model'])
    model.eval()
    return checkpoint, model, CosineDDPM(device, DIFFUSION_STEPS)


def split_rows(checkpoint, path, split):
    if file_sha256(path) != checkpoint['dataset_sha256']:
        raise ValueError('JSONL does not match the POP909 data used for this checkpoint')
    return load_splits(path, (split,))[split]


def write_rows(path, rows):
    for row in rows:
        sample_tokens(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=f)


@torch.inference_mode()
def assess(args, device, *, model_type='transformer'):
    if args.out is not None and args.out.exists():
        raise FileExistsError(args.out)
    checkpoint, model, ddpm = restore(args.checkpoint, device, model_type)
    rows = split_rows(checkpoint, args.data, args.split)
    # By default validate reproduces the selection panel; final test covers every window.
    opts = dict(checkpoint['eval_config'])
    if args.split == 'test':
        opts['groups'] = 0
    for name in ('groups', 'batch_size', 'seed', 'noise_steps'):
        value = getattr(args, name)
        if value is not None:
            opts[name] = value
    report = evaluate(model, ddpm, rows, device=device, **opts)
    report.update(split=args.split, checkpoint=str(args.checkpoint), update=checkpoint['update'],
                  dataset_sha256=checkpoint['dataset_sha256'], eval_config=opts)
    if args.out is None:
        print(json.dumps(report, ensure_ascii=False, allow_nan=False))
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open('x', encoding='utf-8') as f:
            print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), file=f)
        print(f"{args.split}: update={checkpoint['update']} score={report['selection_score']:.6f} report={args.out}")


@torch.inference_mode()
def generate(args, device, *, model_type='transformer'):
    if args.out.exists():
        raise FileExistsError(args.out)
    checkpoint, model, ddpm = restore(args.checkpoint, device, model_type)
    if args.meter not in checkpoint['train_meters']:
        raise ValueError(f"meter {args.meter} was not seen in this checkpoint's training split")
    bars, length = segment_layout(args.meter)
    cond = conditions([length], [args.meter], device)
    rng = torch.Generator(device=device).manual_seed(args.seed)
    noise = torch.randn((1, STEPS, VOCAB), generator=rng, device=device) * cond[0][..., None]
    scores = ddpm.reverse(model, noise, ddpm.steps, cond, generator=rng)
    name = f'generated:{uuid4().hex}'
    row = {'sample_id': name + '@0', 'song_id': name, 'group_id': name, 'split': 'generated',
           'source_dataset': 'generated', 'source_path': str(args.checkpoint), 'seed': args.seed,
           'style': 'pop', 'meter': args.meter, 'steps_per_quarter': STEPS_PER_QUARTER,
           'start_bar_index': 0, 'bar_numbers': ['1', str(bars)], 'start_quarters': '0',
           'valid_steps': length, 'tokens': decode(scores[0], length)}
    write_rows(args.out, [row])
    print(f'generated {args.meter} POP909-style excerpt: {args.out}')


@torch.inference_mode()
def reconstruct(args, device, *, model_type='transformer'):
    if args.out.exists():
        raise FileExistsError(args.out)
    checkpoint, model, ddpm = restore(args.checkpoint, device, model_type)
    if not 0 <= args.noise_step <= ddpm.steps:
        raise ValueError(f'--noise-step must be in [0, {ddpm.steps}]')
    rows = split_rows(checkpoint, args.data, args.split)
    if args.sample_id is None:
        row = min(rows, key=lambda r: r['sample_id'])
    else:
        row = next((r for r in rows if r['sample_id'] == args.sample_id), None)
        if row is None:
            raise ValueError(f'{args.sample_id} is not in split {args.split}')
    clean, cond = pack([row], device)
    rng = torch.Generator(device=device).manual_seed(args.seed)
    t = torch.tensor([args.noise_step], device=device)
    x, _ = ddpm.perturb(clean, t, cond[0], generator=rng)
    restored = ddpm.reverse(model, x, args.noise_step, cond, generator=rng)
    output = [dict(row, variant='original')]
    for kind, scores in [('noisy', x), ('reconstructed', restored)]:
        output.append(dict(row, tokens=decode(scores[0], row['valid_steps']), variant=kind, split='experiment',
                           source_split=row['split'], source_sample_id=row['sample_id'], noise_step=args.noise_step,
                           seed=args.seed, checkpoint=str(args.checkpoint),
                           sample_id=f"{row['sample_id']}:{kind}:t{args.noise_step}:s{args.seed}"))
    write_rows(args.out, output)
    print(f"{args.split}: {row['sample_id']}, t={args.noise_step}, original/noisy/reconstructed: {args.out}")


def add_inference_commands(commands, *, model_type='transformer'):
    _components(model_type)
    for name, split in [('validate', 'validation'), ('test', 'test')]:
        cli = commands.add_parser(name)
        cli.set_defaults(handler=partial(assess, model_type=model_type), split=split)
        cli.add_argument('--checkpoint', type=Path, required=True)
        cli.add_argument('--data', type=Path, default=DEFAULT_DATA)
        cli.add_argument('--groups', type=int, help='fixed number of songs (one excerpt each); 0 = every excerpt')
        cli.add_argument('--noise-steps', type=int, nargs='+')
        cli.add_argument('--batch-size', type=int)
        cli.add_argument('--seed', type=int)
        cli.add_argument('--out', type=Path, help='new JSON report; default: stdout')
    gen = commands.add_parser('generate')
    gen.set_defaults(handler=partial(generate, model_type=model_type))
    gen.add_argument('--meter', choices=METER_TO_ID, default='4/4')
    rec = commands.add_parser('reconstruct')
    rec.set_defaults(handler=partial(reconstruct, model_type=model_type))
    rec.add_argument('--data', type=Path, default=DEFAULT_DATA)
    rec.add_argument('--split', choices=('validation', 'test'), default='validation')
    rec.add_argument('--sample-id', help='default: first sample ID in the chosen split')
    rec.add_argument('--noise-step', type=int, default=128)
    for cli in (gen, rec):
        cli.add_argument('--checkpoint', type=Path, required=True)
        cli.add_argument('--seed', type=int, default=17)
        cli.add_argument('--out', type=Path, required=True, help='new JSONL file')
