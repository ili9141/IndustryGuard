"""U-Net shared by the DDPM and the segmenter (both trained from scratch).

DDPM:      in = [y_t, x, m] (3+3+1 = 7 channels) + timestep t,  out = predicted noise (3)
Segmenter: in = RGB image (3), no timestep,                       out = defect logit (1)

Architecture (DDPM / ADM style, Ho et al. 2020; Nichol & Dhariwal 2021):
  residual blocks (GroupNorm -> SiLU -> conv) with the timestep embedding added
  between the two convolutions, self-attention at low resolution, skip
  connections between the encoder and the decoder at each resolution.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal embedding of the (integer) timestep, as in the Transformer."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    a = t.float()[:, None] * freqs[None]
    return torch.cat([a.cos(), a.sin()], dim=1)


def norm(c: int) -> nn.GroupNorm:
    return nn.GroupNorm(min(32, c // 4) if c >= 8 else 1, c)


class ResBlock(nn.Module):
    def __init__(self, cin: int, cout: int, temb: int | None, dropout: float):
        super().__init__()
        self.n1, self.c1 = norm(cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.t = nn.Linear(temb, cout) if temb else None
        self.n2, self.c2 = norm(cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, h, emb):
        o = self.c1(F.silu(self.n1(h)))
        if self.t is not None:
            o = o + self.t(F.silu(emb))[:, :, None, None]
        o = self.c2(self.drop(F.silu(self.n2(o))))
        return o + self.skip(h)


class Attention(nn.Module):
    def __init__(self, c: int, heads: int = 4):
        super().__init__()
        self.heads = heads
        self.n = norm(c)
        self.qkv = nn.Conv2d(c, 3 * c, 1)
        self.out = nn.Conv2d(c, c, 1)

    def forward(self, h, emb=None):
        b, c, H, W = h.shape
        q, k, v = self.qkv(self.n(h)).reshape(b, 3, self.heads, c // self.heads, H * W).unbind(1)
        o = F.scaled_dot_product_attention(q.transpose(-1, -2), k.transpose(-1, -2),
                                           v.transpose(-1, -2))
        return h + self.out(o.transpose(-1, -2).reshape(b, c, H, W))


class UNet(nn.Module):
    def __init__(self, in_ch: int = 7, out_ch: int = 3, ch: int = 64,
                 mults=(1, 2, 2, 4), n_res: int = 2, attn_res=(16, 8),
                 dropout: float = 0.1, img: int = 64, use_time: bool = True):
        super().__init__()
        self.use_time = use_time
        temb = ch * 4 if use_time else None
        if use_time:
            self.temb = nn.Sequential(nn.Linear(ch, temb), nn.SiLU(), nn.Linear(temb, temb))
        self.ch = ch
        self.inp = nn.Conv2d(in_ch, ch, 3, padding=1)

        self.down = nn.ModuleList()
        chans, c, res = [ch], ch, img
        for i, mlt in enumerate(mults):
            for _ in range(n_res):
                blk = nn.ModuleList([ResBlock(c, ch * mlt, temb, dropout)])
                c = ch * mlt
                if res in attn_res:
                    blk.append(Attention(c))
                self.down.append(blk)
                chans.append(c)
            if i < len(mults) - 1:
                self.down.append(nn.ModuleList([nn.Conv2d(c, c, 3, stride=2, padding=1)]))
                chans.append(c)
                res //= 2

        self.mid = nn.ModuleList([ResBlock(c, c, temb, dropout), Attention(c),
                                  ResBlock(c, c, temb, dropout)]) if attn_res else \
            nn.ModuleList([ResBlock(c, c, temb, dropout)])

        self.up = nn.ModuleList()
        for i, mlt in reversed(list(enumerate(mults))):
            for j in range(n_res + 1):
                blk = nn.ModuleList([ResBlock(c + chans.pop(), ch * mlt, temb, dropout)])
                c = ch * mlt
                if res in attn_res:
                    blk.append(Attention(c))
                if i > 0 and j == n_res:
                    blk.append(nn.Upsample(scale_factor=2, mode="nearest"))
                    blk.append(nn.Conv2d(c, c, 3, padding=1))
                    res *= 2
                self.up.append(blk)

        self.out = nn.Sequential(norm(c), nn.SiLU(), nn.Conv2d(c, out_ch, 3, padding=1))
        if use_time:  # start as an identity-free predictor: zero the last conv
            nn.init.zeros_(self.out[-1].weight)
            nn.init.zeros_(self.out[-1].bias)

    @staticmethod
    def _run(blk, h, emb):
        for layer in blk:
            h = layer(h, emb) if isinstance(layer, (ResBlock, Attention)) else layer(h)
        return h

    def forward(self, x, t=None):
        emb = self.temb(timestep_embedding(t, self.ch)) if self.use_time else None
        h = self.inp(x)
        hs = [h]
        for blk in self.down:
            h = self._run(blk, h, emb)
            hs.append(h)
        h = self._run(self.mid, h, emb)
        for blk in self.up:
            h = self._run(blk, torch.cat([h, hs.pop()], 1), emb)
        return self.out(h)


def ddpm_unet() -> UNet:
    """The generator used for A, B and C (identical architecture, 18.5 M parameters measured;
    an earlier docstring said ~15 M, which was an estimate)."""
    return UNet(in_ch=7, out_ch=3, ch=64, mults=(1, 2, 2, 4), n_res=2, attn_res=(16, 8))


def seg_unet() -> UNet:
    """Compact segmenter (~1.9 M parameters), no timestep, no attention."""
    return UNet(in_ch=3, out_ch=1, ch=32, mults=(1, 2, 4), n_res=1, attn_res=(),
                dropout=0.0, use_time=False)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
