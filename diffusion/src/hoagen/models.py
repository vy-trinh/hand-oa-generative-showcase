"""Networks: the grade/time-conditioned denoiser, the KL classifier, and a small conditional VAE.

All normalisation is GroupNorm. It keeps no running statistics, so mixing real
and synthetic crops in a batch cannot shift hidden state, and the classifier
can be run as a pure function of its weights (needed by the optional bilevel step).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

NUM_GRADES = 5            # KL 0-4
NULL_GRADE = NUM_GRADES   # extra embedding index meaning "no grade given"


def _groups(channels: int) -> int:
    """Largest group count up to 8 that divides the channel count."""
    groups = 8
    while channels % groups:
        groups //= 2
    return groups


# --------------------------------------------------------------------------- denoiser


class ResBlock(nn.Module):
    """Two convolutions with a residual connection; the conditioning vector is added in between."""

    def __init__(self, c_in: int, c_out: int, emb_dim: int, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(_groups(c_in), c_in)
        self.conv1 = nn.Conv2d(c_in, c_out, 3, padding=1)
        self.emb = nn.Linear(emb_dim, c_out)
        self.norm2 = nn.GroupNorm(_groups(c_out), c_out)
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1)
        nn.init.zeros_(self.conv2.weight)       # each block starts as the identity
        nn.init.zeros_(self.conv2.bias)
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.emb(emb)[:, :, None, None]
        h = self.conv2(self.drop(F.silu(self.norm2(h))))
        return self.skip(x) + h


class SelfAttention(nn.Module):
    """Single-head self-attention over the pixels of a (small) feature map."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(_groups(channels), channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.out = nn.Conv2d(channels, channels, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, 3, c, h * w).unbind(1)
        attended = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        return x + self.out(attended.transpose(1, 2).reshape(b, c, h, w))


class Denoiser(nn.Module):
    """U-Net that predicts the noise in ``x_t`` given the timestep and a KL grade.

    ``grade`` is 0-4, or ``NULL_GRADE`` for "no grade". Training drops the grade
    at random so that one network gives both the conditional and the
    unconditional prediction that classifier-free guidance combines.
    """

    def __init__(self, base_channels: int = 32, channel_mults: tuple[int, ...] = (1, 2, 4, 8),
                 blocks_per_level: int = 2, attention_levels: tuple[int, ...] = (3,),
                 dropout: float = 0.0) -> None:
        super().__init__()
        self.base = base_channels
        emb_dim = base_channels * 4
        channels = [base_channels * m for m in channel_mults]
        levels = len(channels)
        self.time_mlp = nn.Sequential(nn.Linear(base_channels, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))
        self.grade_emb = nn.Embedding(NUM_GRADES + 1, emb_dim)
        self.stem = nn.Conv2d(1, channels[0], 3, padding=1)

        self.down_blocks, self.down_attn, self.downsample = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        skip_channels: list[int] = []
        current = channels[0]
        for level, width in enumerate(channels):
            for _ in range(blocks_per_level):
                self.down_blocks.append(ResBlock(current, width, emb_dim, dropout))
                self.down_attn.append(SelfAttention(width) if level in attention_levels else nn.Identity())
                current = width
                skip_channels.append(current)
            if level < levels - 1:
                self.downsample.append(nn.Conv2d(current, current, 3, stride=2, padding=1))

        self.mid1 = ResBlock(current, current, emb_dim, dropout)
        self.mid_attn = SelfAttention(current) if (levels - 1) in attention_levels else nn.Identity()
        self.mid2 = ResBlock(current, current, emb_dim, dropout)

        self.up_blocks, self.up_attn, self.upsample = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        for level in reversed(range(levels)):
            width = channels[level]
            for _ in range(blocks_per_level):
                self.up_blocks.append(ResBlock(current + skip_channels.pop(), width, emb_dim, dropout))
                self.up_attn.append(SelfAttention(width) if level in attention_levels else nn.Identity())
                current = width
            if level > 0:
                self.upsample.append(nn.Conv2d(current, current, 3, padding=1))

        self.out_norm = nn.GroupNorm(_groups(current), current)
        self.out_conv = nn.Conv2d(current, 1, 3, padding=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)
        self.levels, self.blocks = levels, blocks_per_level

    def _time_embedding(self, t: torch.Tensor) -> torch.Tensor:
        half = self.base // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
        angles = t.float()[:, None] * freqs[None]
        return torch.cat([angles.sin(), angles.cos()], dim=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor, grade: torch.Tensor) -> torch.Tensor:
        # A side the downsampling steps cannot halve exactly (the native 180 px crops, for example) is padded by
        # reflection to the next size they can, and the prediction is cut back to the input's size. Sizes that
        # divide evenly take the path they always took.
        multiple = 2 ** (self.levels - 1)
        height, width = x.shape[-2:]
        pad_h, pad_w = (-height) % multiple, (-width) % multiple
        top, left = pad_h // 2, pad_w // 2
        if pad_h or pad_w:
            x = F.pad(x, (left, pad_w - left, top, pad_h - top), mode="reflect")
        emb = self.time_mlp(self._time_embedding(t).to(x.dtype)) + self.grade_emb(grade)
        h = self.stem(x)
        skips: list[torch.Tensor] = []
        block = 0
        for level in range(self.levels):
            for _ in range(self.blocks):
                h = self.down_attn[block](self.down_blocks[block](h, emb))
                skips.append(h)
                block += 1
            if level < self.levels - 1:
                h = self.downsample[level](h)
        h = self.mid2(self.mid_attn(self.mid1(h, emb)), emb)
        block = 0
        for i, level in enumerate(reversed(range(self.levels))):
            for _ in range(self.blocks):
                h = self.up_attn[block](self.up_blocks[block](torch.cat([h, skips.pop()], dim=1), emb))
                block += 1
            if level > 0:
                h = self.upsample[i](F.interpolate(h, scale_factor=2.0, mode="nearest"))
        out = self.out_conv(F.silu(self.out_norm(h)))
        if pad_h or pad_w:
            out = out[..., top:top + height, left:left + width]
        return out


def build_denoiser(diff_cfg) -> Denoiser:
    return Denoiser(base_channels=int(diff_cfg.base_channels), channel_mults=tuple(diff_cfg.channel_mults),
                    blocks_per_level=int(diff_cfg.blocks_per_level),
                    attention_levels=tuple(diff_cfg.attention_levels), dropout=float(diff_cfg.dropout))


# --------------------------------------------------------------------------- classifier


class BasicBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int, act) -> None:
        super().__init__()
        self.act = act
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False)
        self.norm1 = nn.GroupNorm(_groups(c_out), c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False)
        self.norm2 = nn.GroupNorm(_groups(c_out), c_out)
        self.skip = None
        if stride != 1 or c_in != c_out:
            self.skip = nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride, bias=False),
                                      nn.GroupNorm(_groups(c_out), c_out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return self.act(h + (x if self.skip is None else self.skip(x)))


class Classifier(nn.Module):
    """A small ResNet-18-shaped network for one-channel crops, five KL grades out. Trained from scratch.

    ``activation="silu"`` gives a smooth network. The optional bilevel step needs
    that: with ReLU the gradient of the training loss jumps whenever a unit
    switches on or off, so the loss *after* a gradient step is not a continuous
    function of the training crops and cannot be differentiated reliably.
    """

    def __init__(self, width: int = 32, num_classes: int = NUM_GRADES, activation: str = "relu") -> None:
        super().__init__()
        if activation not in ("relu", "silu"):
            raise ValueError("activation must be 'relu' or 'silu'")
        act = F.relu if activation == "relu" else F.silu
        self.act = act
        self.stem_conv = nn.Conv2d(1, width, 3, 2, 1, bias=False)
        self.stem_norm = nn.GroupNorm(_groups(width), width)
        layers, current = [], width
        for i, channels in enumerate((width, width * 2, width * 4, width * 8)):
            layers += [BasicBlock(current, channels, 1 if i == 0 else 2, act), BasicBlock(channels, channels, 1, act)]
            current = channels
        self.layers = nn.Sequential(*layers)
        self.head = nn.Linear(current, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.stem_norm(self.stem_conv(x)))
        return self.head(self.layers(h).mean(dim=(2, 3)))


# --------------------------------------------------------------------------- conditional VAE


class CVAE(nn.Module):
    """A plain conditional VAE: the cheap alternative generator the diffusion model is compared with.

    Editing a crop means encoding it with its own grade and decoding the latent
    code with the requested grade.
    """

    def __init__(self, image_size: int, width: int = 32, latent_dim: int = 64) -> None:
        super().__init__()
        self.feature_side = image_size // 16
        self.feature_channels = width * 8
        flat = self.feature_channels * self.feature_side ** 2
        self.enc_grade = nn.Embedding(NUM_GRADES, width)
        encoder, current = [], 1
        for channels in (width, width * 2, width * 4, width * 8):
            encoder += [nn.Conv2d(current, channels, 3, 2, 1), nn.GroupNorm(_groups(channels), channels), nn.SiLU()]
            current = channels
        self.encoder = nn.Sequential(*encoder)
        self.to_stats = nn.Linear(flat + width, latent_dim * 2)
        self.dec_grade = nn.Embedding(NUM_GRADES, width)
        self.from_latent = nn.Linear(latent_dim + width, flat)
        decoder = []
        for channels in (width * 4, width * 2, width, width):
            decoder += [nn.Upsample(scale_factor=2.0, mode="nearest"), nn.Conv2d(current, channels, 3, padding=1),
                        nn.GroupNorm(_groups(channels), channels), nn.SiLU()]
            current = channels
        self.decoder = nn.Sequential(*decoder)
        self.out = nn.Conv2d(current, 1, 3, padding=1)
        self.latent_dim = latent_dim

    def encode(self, x: torch.Tensor, grade: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.encoder(x).flatten(1)
        mu, logvar = self.to_stats(torch.cat([features, self.enc_grade(grade)], 1)).chunk(2, dim=1)
        return mu, logvar.clamp(-10.0, 10.0)

    def decode(self, z: torch.Tensor, grade: torch.Tensor) -> torch.Tensor:
        h = self.from_latent(torch.cat([z, self.dec_grade(grade)], 1))
        h = h.view(-1, self.feature_channels, self.feature_side, self.feature_side)
        return torch.tanh(self.out(self.decoder(h)))

    def loss(self, x: torch.Tensor, grade: torch.Tensor, beta: float) -> tuple[torch.Tensor, dict]:
        mu, logvar = self.encode(x, grade)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        recon = F.mse_loss(self.decode(z, grade), x)
        kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        return recon + beta * kl, {"recon": float(recon.detach()), "kl": float(kl.detach())}

    @torch.no_grad()
    def edit(self, x: torch.Tensor, source_grade: torch.Tensor, target_grade: torch.Tensor) -> torch.Tensor:
        mu, _ = self.encode(x, source_grade)
        return self.decode(mu, target_grade)
