"""OPTIONAL: tune the generator with a gradient from downstream classification loss.

The ordinary pipeline does not need this file. It is here because the idea
"make the generator produce crops that help the classifier" can be written as
a two-level problem:

    inner:  train a classifier on real + generated crops;
    outer:  move the generator so that this classifier does better on *real* crops.

What is implemented is the usual tractable approximation:

* the inner problem is ``inner_steps`` plain SGD steps from a fixed start, not a
  full training run. The gradient therefore describes how the generated crops
  change the *first few* updates of a classifier. It is not the gradient of the
  accuracy of a fully trained downstream classifier, and a gain here does not
  have to carry over to full retraining. That has to be checked with the
  ordinary downstream comparison;
* the outer loss is cross-entropy on real crops. Error rate itself (0/1) has no
  gradient;
* the gradient really flows through the generated crops: a few DDIM steps of
  the editor are kept inside the autograd graph, and so are the inner updates;
* the inner classifier uses a smooth activation (SiLU). With ReLU the inner
  gradient jumps whenever a unit switches, the loss after the inner steps is
  then discontinuous in the generated crops, and a finite-difference check
  fails for some step sizes (observed while building this). The downstream
  classifiers of the ordinary pipeline are unaffected and keep ReLU.

Data roles are kept apart. The inner batches and the edited sources come from
the train participants marked ``inner``; the outer loss uses the train
participants marked ``outer``. The validation split (used to select models) and
the test split are never read here.
"""

from __future__ import annotations

import json

import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call

from .config import Cfg, to_plain
from .data import band_mask, load_split
from .diffusion import Schedule, ddim_edit, denoising_loss, noise_for_seeds
from .layout import RunPaths
from .models import Classifier, build_denoiser
from .provenance import require_compatible, stamp
from .utils import Budget, seed_everything, write_json


def unrolled_outer_loss(denoiser, schedule: Schedule, classifier, start_params: dict, real_x: torch.Tensor,
                        real_y: torch.Tensor, source_x: torch.Tensor, target_y: torch.Tensor, noise: torch.Tensor,
                        outer_x: torch.Tensor, outer_y: torch.Tensor, *, strength: float, guidance: float,
                        edit_steps: int, inner_steps: int, inner_lr: float, mask: torch.Tensor | None = None,
                        use_synthetic: bool = True) -> torch.Tensor:
    """Outer loss after ``inner_steps`` differentiable SGD steps on real + generated crops.

    With ``use_synthetic=False`` the generator is not part of the computation,
    which gives a control: its gradient must then be exactly absent.
    """
    train_x, train_y = real_x, real_y
    if use_synthetic:
        synthetic = ddim_edit(denoiser, schedule, source_x, target_y, noise, strength=strength, guidance=guidance,
                              steps=edit_steps, mask=mask)
        train_x, train_y = torch.cat([real_x, synthetic]), torch.cat([real_y, target_y])
    params = dict(start_params)
    for _ in range(inner_steps):
        inner = F.cross_entropy(functional_call(classifier, params, (train_x,)), train_y)
        grads = torch.autograd.grad(inner, list(params.values()), create_graph=True)
        params = {name: value - inner_lr * grad for (name, value), grad in zip(params.items(), grads)}
    return F.cross_entropy(functional_call(classifier, params, (outer_x,)), outer_y)


def finite_difference_check(seed: int = 97, size: int = 16, step: float = 1e-5) -> dict:
    """Compare the analytic hypergradient with a central finite difference (tiny models, float64, CPU).

    All generator weights are moved together along one random direction of unit
    length, by ``+step`` and ``-step``. The change of the outer loss divided by
    ``2 * step`` must equal the gradient projected on that direction. A second
    run without generated crops must give no gradient at all.
    """
    torch.manual_seed(seed)
    denoiser = build_denoiser(_tiny_denoiser_cfg()).double()
    # Layers that start at zero (see models.py) get small values, otherwise the generator ignores its input.
    for parameter in denoiser.parameters():
        if float(parameter.detach().abs().sum()) == 0.0:
            torch.nn.init.normal_(parameter, std=0.05)
    classifier = Classifier(width=8, activation="silu").double()
    schedule = Schedule(100, "linear").to(torch.device("cpu"), torch.float64)
    start = {k: v.detach().clone().requires_grad_(True) for k, v in classifier.named_parameters()}
    real_x = torch.randn(4, 1, size, size, dtype=torch.float64).clamp(-1, 1)
    real_y = torch.tensor([0, 1, 2, 3])
    source_x = torch.randn(3, 1, size, size, dtype=torch.float64).clamp(-1, 1) * 0.5
    target_y = torch.tensor([3, 4, 3])
    noise = noise_for_seeds([1, 2, 3], (1, size, size)).double()
    outer_x = torch.randn(5, 1, size, size, dtype=torch.float64).clamp(-1, 1)
    outer_y = torch.tensor([0, 3, 4, 1, 2])

    def objective(use_synthetic: bool = True) -> torch.Tensor:
        return unrolled_outer_loss(denoiser, schedule, classifier, start, real_x, real_y, source_x, target_y, noise,
                                   outer_x, outer_y, strength=0.3, guidance=2.0, edit_steps=3, inner_steps=2,
                                   inner_lr=0.05, use_synthetic=use_synthetic)

    parameters = list(denoiser.parameters())
    gradients = torch.autograd.grad(objective(), parameters, allow_unused=True)
    direction = [torch.randn_like(p) for p in parameters]
    length = torch.sqrt(sum((d ** 2).sum() for d in direction))
    direction = [d / length for d in direction]
    analytic = sum(float((g * d).sum()) for g, d in zip(gradients, direction) if g is not None)
    originals = [p.detach().clone() for p in parameters]
    values = []
    for sign in (1.0, -1.0):
        with torch.no_grad():
            for p, original, d in zip(parameters, originals, direction):
                p.copy_(original + sign * step * d)
        values.append(objective().item())
    with torch.no_grad():
        for p, original in zip(parameters, originals):
            p.copy_(original)
    numeric = (values[0] - values[1]) / (2 * step)
    control = torch.autograd.grad(objective(False), parameters, allow_unused=True)
    relative = abs(analytic - numeric) / max(abs(analytic), abs(numeric), 1e-12)
    gradient_norm = float(torch.sqrt(sum((g ** 2).sum() for g in gradients if g is not None)))
    return {"analytic_directional_derivative": analytic, "finite_difference": numeric, "relative_error": relative,
            "gradient_norm": gradient_norm,
            "gradient_absent_without_synthetic_crops": all(g is None for g in control),
            "passed": bool(relative < 1e-4 and abs(analytic) > 1e-10 and all(g is None for g in control)),
            "setup": "float64 CPU, tiny denoiser and classifier, 3 DDIM steps with guidance 2, 2 inner SGD steps, "
                     f"unit-length random direction, step {step}"}


def _tiny_denoiser_cfg():
    from .config import Cfg as _Cfg
    return _Cfg(base_channels=8, channel_mults=[1, 2], blocks_per_level=1, attention_levels=[1], dropout=0.0)


def bilevel_finetune(cfg: Cfg, device: torch.device) -> dict:
    """A bounded number of outer updates of the trained denoiser. Writes its own checkpoint."""
    b = cfg.bilevel
    paths = RunPaths(cfg)
    manifest, digest = paths.load_manifest_and_digest()
    saved = torch.load(paths.diffusion / "checkpoint.pt", map_location="cpu")
    # Checked before the weights are used: a denoiser from another split must not be tuned further here.
    require_compatible(saved, cfg, digest, f"the denoiser checkpoint {paths.diffusion / 'checkpoint.pt'}")
    inner = load_split(cfg, manifest, "train", role="inner").to(device)
    outer = load_split(cfg, manifest, "train", role="outer").to(device)
    from .config import _wrap
    d = _wrap(saved["diffusion_cfg"])
    denoiser = build_denoiser(d)
    denoiser.load_state_dict(saved["ema"])
    denoiser = denoiser.to(device).train()
    schedule = Schedule(int(d.timesteps), str(d.schedule)).to(device)
    optimizer = torch.optim.AdamW(denoiser.parameters(), lr=float(b.lr))
    seed_everything(int(b.seed))
    # A smooth (SiLU) classifier: the unrolled loss is then differentiable (see models.Classifier).
    classifier = Classifier(int(b.classifier_width), activation="silu").to(device)
    # Every outer step starts the inner classifier from the same weights.
    start = {k: v.detach().clone().requires_grad_(True) for k, v in classifier.named_parameters()}
    sampler = torch.Generator().manual_seed(int(b.seed))
    transitions = [list(t) for t in cfg.augment.transitions]
    inner_grades = inner.y.cpu().numpy()
    pools = {tuple(t): np.flatnonzero(inner_grades == t[0]) for t in transitions}
    pools = {t: p for t, p in pools.items() if len(p)}
    if not pools:
        raise ValueError("no inner train crop has a source grade of the requested transitions")
    mask = band_mask(int(cfg.data.image_size), cfg.edit).to(device) if cfg.edit.mask == "band" else None
    rng = np.random.default_rng(int(b.seed))
    budget, history, stopped = Budget(b.max_minutes), [], "steps"
    paths.bilevel.mkdir(parents=True, exist_ok=True)
    for step in range(int(b.outer_steps)):
        real_pick = torch.randint(len(inner), (int(b.batch_real),), generator=sampler).to(device)
        outer_pick = torch.randint(len(outer), (int(b.batch_outer),), generator=sampler).to(device)
        chosen = [list(pools)[i] for i in rng.integers(0, len(pools), int(b.batch_synth))]
        source_pick = torch.tensor([int(rng.choice(pools[t])) for t in chosen], device=device)
        target = torch.tensor([t[1] for t in chosen], device=device)
        noise = noise_for_seeds([int(b.seed) * 100_003 + step * 1009 + i for i in range(len(chosen))],
                                tuple(inner.x.shape[1:])).to(device)
        outer_loss = unrolled_outer_loss(
            denoiser, schedule, classifier, start, inner.x[real_pick], inner.y[real_pick], inner.x[source_pick],
            target, noise, outer.x[outer_pick], outer.y[outer_pick], strength=float(cfg.edit.strength),
            guidance=float(cfg.edit.guidance), edit_steps=int(b.edit_steps), inner_steps=int(b.inner_steps),
            inner_lr=float(b.inner_lr), mask=mask)
        # The anchor keeps the generator a denoiser of real crops while the outer loss pulls on it.
        anchor = denoising_loss(denoiser, schedule, inner.x[real_pick], inner.y[real_pick], float(d.cond_dropout), sampler)
        total = outer_loss + float(b.anchor_weight) * anchor
        optimizer.zero_grad(set_to_none=True)
        total.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(denoiser.parameters(), 1.0))
        if not np.isfinite(norm) or norm <= 0.0:
            raise FloatingPointError("the hypergradient is zero or not finite")
        optimizer.step()
        history.append({"step": step + 1, "outer_loss": float(outer_loss.detach()), "anchor_loss": float(anchor.detach()),
                        "gradient_norm": norm})
        print(json.dumps(history[-1]), flush=True)
        if budget.exhausted():
            stopped = "time"
            break
    torch.save({"model": denoiser.state_dict(), "ema": denoiser.state_dict(), "ema_updates": 0, "optimizer": {},
                "step": int(saved["step"]), "seconds": float(saved.get("seconds", 0.0)),
                "diffusion_cfg": to_plain(d), "data_cfg": saved["data_cfg"], **stamp(cfg, digest),
                "bilevel_outer_steps": len(history)},
               paths.bilevel / "checkpoint.pt")
    summary = {"outer_steps_run": len(history), "stopped_by": stopped, "seconds": round(budget.seconds, 1),
               "seconds_per_outer_step": round(budget.seconds / max(1, len(history)), 3),
               "inner_train_crops": len(inner), "outer_crops": len(outer), "history": history,
               "manifest_sha256": digest,
               "roles": "inner batches and sources: train participants marked 'inner'; outer loss: train "
                        "participants marked 'outer'; validation and test are not read",
               "caveat": "Truncated unrolling: the gradient reflects the first inner SGD steps of a small "
                         "classifier, not full downstream retraining. Whether the tuned generator helps must be "
                         "tested with the ordinary downstream comparison. Not done here."}
    write_json(paths.bilevel / "summary.json", summary)
    return summary
