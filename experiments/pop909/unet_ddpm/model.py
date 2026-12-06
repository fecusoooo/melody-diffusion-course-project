"""Meter-conditioned, padding-aware adaptation of lucidrains' MIT Unet1D.

Source: https://github.com/lucidrains/denoising-diffusion-pytorch/blob/
c8155b1dc622e3f1ef0d53dc6e5a570ca105bcec/denoising_diffusion_pytorch/
denoising_diffusion_pytorch_1d.py (Phil Wang; license in adjacent LICENSE).

Retains the upstream convolution sizes, two skips per resolution, channel RMSNorm,
FiLM residual blocks, linear down/up attention and full bottleneck attention.
Changes: default three resolutions, with a 160-wide input/finest skip to avoid
compressing 130 independent noisy channels before any skip; [batch, time, channel]
layout; learned meter embedding added to the sinusoidal timestep MLP; explicit
PAD masking throughout; configurable attention heads applied at every level;
PyTorch reshape/einsum instead of einops. Fixed sinusoidal frequencies are cached.
Self-conditioning, learned variance, Fourier alternatives and the upstream
training/diffusion machinery are omitted. This is not an unmodified upstream run.

Downsampling uses the original stride-two convolution, with pairwise-any prefix
masks. Upsampling restores the saved finer-resolution mask *before* convolution,
so partially valid coarse cells cannot create extra valid fine positions.
"""

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from tools.melody_format import METERS, REST


@dataclass(frozen=True)
class UnetConfig:
    width: int = 64
    init_width: int = 160
    dim_mults: tuple[int, ...] = (1, 2, 4)
    dropout: float = 0.1
    heads: int = 4
    dim_head: int = 32


def _mask(x, valid):
    return x.masked_fill(~valid, 0)


class _RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.g = nn.Parameter(torch.ones(1, dim, 1))
        self.scale = dim ** 0.5

    def forward(self, x, valid):
        x = F.normalize(_mask(x, valid), dim=1)
        return _mask(x * self.g * self.scale, valid)


class _SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        if dim < 4 or dim % 2:
            raise ValueError('UNet width must be even and at least four')
        half_dim = dim // 2
        frequencies = torch.exp(torch.arange(half_dim) * (-math.log(10000) / (half_dim - 1)))
        self.register_buffer('frequencies', frequencies, persistent=False)

    def forward(self, time):
        angles = time[:, None] * self.frequencies[None, :]
        return torch.cat((angles.sin(), angles.cos()), dim=-1)


class _Block(nn.Module):
    def __init__(self, dim, dim_out, dropout=0.):
        super().__init__()
        self.proj = nn.Conv1d(dim, dim_out, 3, padding=1)
        self.norm = _RMSNorm(dim_out)
        self.act = nn.SiLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, valid, scale_shift=None):
        x = self.norm(self.proj(_mask(x, valid)), valid)
        if scale_shift is not None:
            scale, shift = scale_shift
            x = _mask(x * (scale + 1) + shift, valid)
        return _mask(self.dropout(self.act(x)), valid)


class _ResnetBlock(nn.Module):
    def __init__(self, dim, dim_out, condition_dim, dropout):
        super().__init__()
        self.mlp = nn.Sequential(nn.SiLU(), nn.Linear(condition_dim, dim_out * 2))
        self.block1 = _Block(dim, dim_out, dropout)
        self.block2 = _Block(dim_out, dim_out)
        self.res_conv = nn.Conv1d(dim, dim_out, 1) if dim != dim_out else nn.Identity()

    def forward(self, x, condition, valid):
        scale_shift = self.mlp(condition)[:, :, None].chunk(2, dim=1)
        h = self.block1(x, valid, scale_shift)
        h = self.block2(h, valid)
        return h + _mask(self.res_conv(_mask(x, valid)), valid)


class _LinearAttention(nn.Module):
    def __init__(self, dim, heads, dim_head):
        super().__init__()
        self.heads = heads
        self.scale = dim_head ** -0.5
        hidden = heads * dim_head
        self.norm = _RMSNorm(dim)
        self.to_qkv = nn.Conv1d(dim, hidden * 3, 1, bias=False)
        self.to_out = nn.Conv1d(hidden, dim, 1)
        self.out_norm = _RMSNorm(dim)

    def forward(self, x, valid):
        batch, _, length = x.shape
        q, k, v = (part.reshape(batch, self.heads, -1, length)
                   for part in self.to_qkv(self.norm(x, valid)).chunk(3, dim=1))
        key_valid = valid[:, None, :, :]
        q = _mask(q.softmax(dim=-2) * self.scale, key_valid)
        k = k.masked_fill(~key_valid, -torch.finfo(k.dtype).max).softmax(dim=-1)
        k = _mask(k, key_valid)
        context = torch.einsum('bhdn,bhen->bhde', k, v)
        out = torch.einsum('bhde,bhdn->bhen', context, q)
        out = out.reshape(batch, -1, length)
        return _mask(x, valid) + self.out_norm(self.to_out(out), valid)


class _Attention(nn.Module):
    def __init__(self, dim, heads, dim_head):
        super().__init__()
        self.heads = heads
        self.scale = dim_head ** -0.5
        hidden = heads * dim_head
        self.norm = _RMSNorm(dim)
        self.to_qkv = nn.Conv1d(dim, hidden * 3, 1, bias=False)
        self.to_out = nn.Conv1d(hidden, dim, 1)

    def forward(self, x, valid):
        batch, _, length = x.shape
        q, k, v = (part.reshape(batch, self.heads, -1, length)
                   for part in self.to_qkv(self.norm(x, valid)).chunk(3, dim=1))
        scores = torch.einsum('bhdi,bhdj->bhij', q * self.scale, k)
        key_valid = valid[:, None, :, :]
        weights = scores.masked_fill(~key_valid, -torch.finfo(scores.dtype).max).softmax(dim=-1)
        weights = _mask(weights, key_valid)
        out = torch.einsum('bhij,bhdj->bhdi', weights, v).reshape(batch, -1, length)
        return _mask(x, valid) + _mask(self.to_out(_mask(out, valid)), valid)


class MelodyUNet(nn.Module):
    """Predict epsilon from x[B,128,130], t[B], valid[B,128], meter[B].

    Timesteps use the shared DDPM's integer range 1..256. Validity masks are
    contiguous prefixes; invalid inputs are ignored and outputs exactly zero.
    """

    def __init__(self, cfg: UnetConfig):
        super().__init__()
        self.cfg = cfg
        width = cfg.width
        init_width = cfg.init_width
        condition_dim = width * 4
        self.init_conv = nn.Conv1d(REST + 1, init_width, 7, padding=3)
        self.time_mlp = nn.Sequential(
            _SinusoidalPosEmb(width), nn.Linear(width, condition_dim),
            nn.GELU(), nn.Linear(condition_dim, condition_dim),
        )
        self.meter = nn.Embedding(len(METERS), condition_dim)
        dims = [init_width, *(width * multiplier for multiplier in cfg.dim_mults)]
        in_out = list(zip(dims[:-1], dims[1:]))
        self.downs = nn.ModuleList()
        self.ups = nn.ModuleList()

        for index, (dim_in, dim_out) in enumerate(in_out):
            last = index == len(in_out) - 1
            self.downs.append(nn.ModuleList([
                _ResnetBlock(dim_in, dim_in, condition_dim, cfg.dropout),
                _ResnetBlock(dim_in, dim_in, condition_dim, cfg.dropout),
                _LinearAttention(dim_in, cfg.heads, cfg.dim_head),
                nn.Conv1d(dim_in, dim_out, 3, padding=1) if last else
                nn.Conv1d(dim_in, dim_out, 4, stride=2, padding=1),
            ]))

        mid_dim = dims[-1]
        self.mid_block1 = _ResnetBlock(mid_dim, mid_dim, condition_dim, cfg.dropout)
        self.mid_attn = _Attention(mid_dim, cfg.heads, cfg.dim_head)
        self.mid_block2 = _ResnetBlock(mid_dim, mid_dim, condition_dim, cfg.dropout)

        for dim_in, dim_out in reversed(in_out):
            self.ups.append(nn.ModuleList([
                _ResnetBlock(dim_out + dim_in, dim_out, condition_dim, cfg.dropout),
                _ResnetBlock(dim_out + dim_in, dim_out, condition_dim, cfg.dropout),
                _LinearAttention(dim_out, cfg.heads, cfg.dim_head),
                nn.Conv1d(dim_out, dim_in, 3, padding=1),
            ]))

        self.final_res_block = _ResnetBlock(init_width * 2, init_width, condition_dim, cfg.dropout)
        self.final_conv = nn.Conv1d(init_width, REST + 1, 1)

    def forward(self, x, t, valid, meter):
        mask = valid[:, None, :]
        x = _mask(self.init_conv(_mask(x.transpose(1, 2), mask)), mask)
        initial = x
        condition = self.time_mlp(t) + self.meter(meter)
        skips = []
        masks = []

        for index, (block1, block2, attention, downsample) in enumerate(self.downs):
            masks.append(mask)
            x = block1(x, condition, mask)
            skips.append(x)
            x = attention(block2(x, condition, mask), mask)
            skips.append(x)
            x = downsample(_mask(x, mask))
            if index < len(self.downs) - 1:
                mask = mask.reshape(mask.shape[0], 1, -1, 2).any(dim=-1)
            x = _mask(x, mask)

        x = self.mid_block1(x, condition, mask)
        x = self.mid_attn(x, mask)
        x = self.mid_block2(x, condition, mask)

        for block1, block2, attention, upsample in self.ups:
            mask = masks.pop()
            x = block1(torch.cat((x, skips.pop()), dim=1), condition, mask)
            x = block2(torch.cat((x, skips.pop()), dim=1), condition, mask)
            x = attention(x, mask)
            if masks:
                mask = masks[-1]
                x = F.interpolate(x, size=mask.shape[-1], mode='nearest')
            x = _mask(upsample(_mask(x, mask)), mask)

        x = self.final_res_block(torch.cat((x, initial), dim=1), condition, mask)
        return _mask(self.final_conv(x), mask).transpose(1, 2)
