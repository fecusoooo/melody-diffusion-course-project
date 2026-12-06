"""POP909 U-Net: train, resume, evaluate, generate and reconstruct in separate runs."""

import argparse

import torch

from ..training import add_training_commands
from ..inference import add_inference_commands


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    add_training_commands(commands, model_type='unet')
    add_inference_commands(commands, model_type='unet')
    for cli in commands.choices.values():
        cli.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable in this Python environment')
    if device.type == 'cpu':
        torch.set_num_threads(2)
    try:
        args.handler(args, device)
    except (OSError, ValueError) as exc:
        parser.exit(1, f'{exc}\n')


if __name__ == '__main__':
    main()
