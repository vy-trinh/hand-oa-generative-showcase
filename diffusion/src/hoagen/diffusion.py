"""Noise schedule, the denoising objective, and SDEdit-style editing.

Training is the usual noise-prediction objective on real training crops with
their real baseline grade. Editing follows SDEdit: push the source crop part of
the way along the noise schedule, then denoise it back while conditioning on
the *requested* grade. Low strength keeps the source; high strength hands more
of the picture to the model. Nothing here is a model of how one person's joint
changes over time: the data has no before/after pairs.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from .models import NULL_GRADE


class Schedule:
    """Cumulative signal level ``alpha_bar[t]`` for ``t = 0 .. T-1``."""

    def __init__(self, timesteps: int = 1000, kind: str = "linear") -> None:
        if kind == "linear":
            # Scaled so that other T values keep the same total amount of noise as T = 1000.
            scale = 1000.0 / timesteps
            betas = torch.linspace(1e-4 * scale, 2e-2 * scale, timesteps, dtype=torch.float64)
        elif kind == "cosine":
            steps = torch.arange(timesteps + 1, dtype=torch.float64) / timesteps
            curve = torch.cos((steps + 0.008) / 1.008 * math.pi / 2) ** 2
            betas = (1 - curve[1:] / curve[:-1]).clamp(max=0.999)
        else:
            raise ValueError(f"unknown schedule: {kind}")
        self.timesteps = timesteps
        self.alpha_bar = torch.cumprod(1.0 - betas, dim=0)

    def to(self, device: torch.device, dtype: torch.dtype = torch.float32) -> "Schedule":
        self.alpha_bar = self.alpha_bar.to(device=device, dtype=dtype)
        return self

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """The crop ``x0`` after ``t`` steps of forward noising."""
        a = self.alpha_bar[t].view(-1, 1, 1, 1).to(x0.dtype)
        return a.sqrt() * x0 + (1.0 - a).sqrt() * noise


def denoising_loss(model, schedule: Schedule, x0: torch.Tensor, grade: torch.Tensor, cond_dropout: float,
                   generator: torch.Generator | None = None) -> torch.Tensor:
    """Mean squared error between the true and the predicted noise (the standard objective)."""
    n = x0.shape[0]
    t = torch.randint(0, schedule.timesteps, (n,), generator=generator).to(x0.device)
    noise = torch.randn(x0.shape, generator=generator).to(x0.device, x0.dtype)
    drop = (torch.rand(n, generator=generator) < cond_dropout).to(x0.device)
    grade_in = torch.where(drop, torch.full_like(grade, NULL_GRADE), grade)
    return F.mse_loss(model(schedule.q_sample(x0, t, noise), t, grade_in).float(), noise.float())


def guided_noise(model, x: torch.Tensor, t: torch.Tensor, grade: torch.Tensor, guidance: float) -> torch.Tensor:
    """Classifier-free guidance: ``uncond + guidance * (cond - uncond)``. 1.0 is the plain conditional model."""
    if guidance == 1.0:
        return model(x, t, grade)
    both = model(torch.cat([x, x]), torch.cat([t, t]), torch.cat([grade, torch.full_like(grade, NULL_GRADE)]))
    cond, uncond = both.chunk(2)
    return uncond + guidance * (cond - uncond)


def edit_timesteps(total: int, strength: float, steps: int) -> list[int]:
    """Descending timesteps visited by an edit of the given strength (empty when strength is 0)."""
    if not 0.0 <= strength <= 1.0:
        raise ValueError("strength must be between 0 and 1")
    start = int(round(strength * (total - 1)))
    if start <= 0 or steps <= 0:
        return []
    return sorted({int(round(v)) for v in np.linspace(start, 0, min(steps, start + 1))}, reverse=True)


def noise_for_seeds(seeds: list[int], shape: tuple[int, ...]) -> torch.Tensor:
    """One noise image per seed, drawn on the CPU so it does not depend on the device or the batch."""
    out = torch.empty((len(seeds), *shape), dtype=torch.float32)
    for i, seed in enumerate(seeds):
        out[i] = torch.randn(shape, generator=torch.Generator().manual_seed(int(seed)))
    return out


def ddim_edit(model, schedule: Schedule, source: torch.Tensor, target_grade: torch.Tensor, noise: torch.Tensor,
              *, strength: float, guidance: float, steps: int, mask: torch.Tensor | None = None,
              eta: float = 0.0, step_noise: list[torch.Generator] | None = None) -> torch.Tensor:
    """Noise ``source`` up to ``strength`` and denoise it under ``target_grade`` (DDIM).

    ``mask`` (1 = may change, 0 = keep) pins the area outside the joint band to
    the source at every step, so that area comes back exactly as it went in.
    The area inside the band is *not* protected: that is where a change of
    grade has to show.

    The function is differentiable (no ``no_grad`` inside) because the optional
    bilevel step backpropagates through it. Use :func:`edit` for plain sampling.
    """
    timesteps = edit_timesteps(schedule.timesteps, strength, steps)
    if not timesteps:
        return source.clone()
    ab = schedule.alpha_bar.to(source.dtype)
    x = ab[timesteps[0]].sqrt() * source + (1.0 - ab[timesteps[0]]).sqrt() * noise
    for i, t in enumerate(timesteps):
        t_batch = torch.full((source.shape[0],), t, device=source.device, dtype=torch.long)
        eps = guided_noise(model, x, t_batch, target_grade, guidance).to(source.dtype)
        a_t = ab[t]
        a_prev = ab[timesteps[i + 1]] if i + 1 < len(timesteps) else torch.ones((), device=source.device, dtype=source.dtype)
        x0 = ((x - (1.0 - a_t).sqrt() * eps) / a_t.sqrt()).clamp(-1.0, 1.0)
        sigma = eta * ((1.0 - a_prev) / (1.0 - a_t)).sqrt() * (1.0 - a_t / a_prev).sqrt()
        x = a_prev.sqrt() * x0 + (1.0 - a_prev - sigma ** 2).clamp_min(0.0).sqrt() * eps
        if eta > 0.0 and i + 1 < len(timesteps):
            fresh = torch.stack([torch.randn(source.shape[1:], generator=g) for g in step_noise]).to(source.device, source.dtype)
            x = x + sigma * fresh
        if mask is not None:
            # Outside the band: the source, noised to the current level with the same noise image.
            x = mask * x + (1.0 - mask) * (a_prev.sqrt() * source + (1.0 - a_prev).sqrt() * noise)
    return x


@torch.no_grad()
def edit(model, schedule: Schedule, source: torch.Tensor, target_grade: torch.Tensor, seeds: list[int],
         *, strength: float, guidance: float, steps: int, mask: torch.Tensor | None = None,
         eta: float = 0.0) -> torch.Tensor:
    """Edit a batch of sources; image ``i`` is fully determined by (source ``i``, target ``i``, seed ``i``)."""
    noise = noise_for_seeds(seeds, tuple(source.shape[1:])).to(source.device, source.dtype)
    # Extra per-step noise (only when eta > 0) comes from a second stream tied to the same seed.
    step_noise = [torch.Generator().manual_seed(int(s) + 1_000_003) for s in seeds] if eta > 0.0 else None
    was_training = model.training
    model.eval()
    try:
        out = ddim_edit(model, schedule, source, target_grade, noise, strength=strength, guidance=guidance,
                        steps=steps, mask=mask, eta=eta, step_noise=step_noise)
    finally:
        model.train(was_training)
    return out.clamp(-1.0, 1.0)


class EMA:
    """Exponential moving average of a model's weights; sampling uses the averaged copy."""

    def __init__(self, model: torch.nn.Module, decay: float) -> None:
        self.decay = decay
        self.updates = 0
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.updates += 1
        # Early on a long average would still be mostly the random start, so ramp the decay up.
        decay = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        for key, value in model.state_dict().items():
            if value.dtype.is_floating_point:
                self.shadow[key].mul_(decay).add_(value.detach(), alpha=1.0 - decay)
            else:
                self.shadow[key].copy_(value)
