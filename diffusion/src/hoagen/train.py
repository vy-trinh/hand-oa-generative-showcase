"""Training loops: the KL classifier, the conditional denoiser, and the conditional VAE.

Every loop is bounded twice, by a number of optimizer steps and by an optional
wall-clock limit, and writes a summary that says which bound stopped it.
None of them can load a test crop (see ``data.load_rows``).

Every checkpoint written here records the manifest it was trained under (the
hash of the bytes that were loaded) and how its crops were prepared. Every
loader here, and the resume path of the denoiser, checks that record against
the current run before any weight is used (see ``provenance.py``).
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .config import Cfg, check_denoiser_geometry, to_plain
from .data import SplitData, conventional_augment, load_split
from .diffusion import EMA, Schedule, denoising_loss
from .layout import RunPaths
from .metrics import classification_metrics
from .models import CVAE, Classifier, build_denoiser
from .provenance import (PREPROCESSING_KEYS, IncompatibleArtifactError, describe_differences, differing_keys,
                         require_compatible, require_same_manifest, stamp)
from .utils import Budget, autocast, count_parameters, lr_at, read_json, seed_everything, write_json

# --------------------------------------------------------------------------- classifier


@torch.no_grad()
def predict_logits(model: torch.nn.Module, x: torch.Tensor, device: torch.device, batch_size: int = 256) -> torch.Tensor:
    """Class scores for every crop in ``x``, returned on the CPU as float32."""
    model.eval()
    out = []
    for start in range(0, x.shape[0], batch_size):
        with autocast(device):
            out.append(model(x[start:start + batch_size].to(device)).float().cpu())
    return torch.cat(out) if out else torch.zeros((0, 5))


def evaluate_classifier(model: torch.nn.Module, data: SplitData, device: torch.device) -> tuple[dict, np.ndarray]:
    """Metrics of ``model`` on ``data`` and the predicted grade of every crop."""
    predictions = predict_logits(model, data.x, device).argmax(1).numpy()
    return classification_metrics(data.y.cpu().numpy(), predictions), predictions


def fit_classifier(cfg: Cfg, device: torch.device, x: torch.Tensor, y: torch.Tensor, index: torch.Tensor,
                   val: SplitData, *, seed: int, augment: bool, out_dir: Path, manifest_sha256: str) -> dict:
    """Train a fresh classifier and keep the weights with the best validation macro-F1.

    ``x``/``y`` hold the training crops (real, or real followed by synthetic).
    ``index`` lists which of them a batch is drawn from, with repeats allowed:
    that is how the oversampling arms are expressed, so every arm shares this
    one loop, the same number of steps and the same selection rule.

    ``manifest_sha256`` is the digest of the manifest the caller loaded ``x``,
    ``y`` and ``val`` from. It is stored in the checkpoint, so the classifier
    cannot later be scored against another split without that being noticed.
    """
    c = cfg.classifier
    seed_everything(seed)
    model = Classifier(int(c.width)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(c.lr), weight_decay=float(c.weight_decay))
    sampler = torch.Generator().manual_seed(seed)
    x, y, index = x.to(device), y.to(device), index.to(device)
    val_x = val.x.to(device)
    val_y = val.y.cpu().numpy()
    budget = Budget(c.max_minutes)
    history, best, best_state, running, stopped = [], None, None, [], "steps"
    steps = int(c.steps)
    for step in range(steps):
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step, float(c.lr), int(c.warmup_steps), steps)
        pick = index[torch.randint(len(index), (int(c.batch_size),), generator=sampler).to(device)]
        xb, yb = x[pick], y[pick]
        if augment:
            xb = conventional_augment(xb, c, sampler)
        model.train()
        with autocast(device):
            loss = F.cross_entropy(model(xb).float(), yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        running.append(float(loss.detach()))
        out_of_time = budget.exhausted()
        if (step + 1) % int(c.eval_every) == 0 or step + 1 == steps or out_of_time:
            predictions = predict_logits(model, val_x, device).argmax(1).numpy()
            metrics = classification_metrics(val_y, predictions)
            history.append({"step": step + 1, "train_loss": float(np.mean(running)), "val_macro_f1": metrics["macro_f1"],
                            "val_balanced_accuracy": metrics["balanced_accuracy"], "val_accuracy": metrics["accuracy"]})
            running = []
            if best is None or metrics["macro_f1"] > best["macro_f1"]:
                best = dict(metrics, step=step + 1)
                best_state = copy.deepcopy(model.state_dict())
        if out_of_time:
            stopped = "time"
            break
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state": best_state, "width": int(c.width), "step": best["step"], **stamp(cfg, manifest_sha256)},
               out_dir / "best.pt")
    summary = {"seed": seed, "augment": augment, "steps_run": history[-1]["step"], "stopped_by": stopped,
               "manifest_sha256": str(manifest_sha256),
               "seconds": round(budget.seconds, 2), "parameters": count_parameters(model),
               "train_items": int(x.shape[0]), "sampling_pool": int(len(index)),
               "selected_step": best["step"], "val": best, "history": history}
    write_json(out_dir / "summary.json", summary)
    return summary


def verify_classifier_checkpoint(path: Path, cfg: Cfg, manifest_sha256: str) -> dict:
    """Read a classifier checkpoint and refuse it unless it was trained under ``manifest_sha256``."""
    saved = torch.load(path, map_location="cpu")
    require_compatible(saved, cfg, manifest_sha256, f"the classifier checkpoint {path}")
    return saved


def load_classifier(path: Path, device: torch.device, cfg: Cfg, manifest_sha256: str) -> Classifier:
    """A trained classifier, after checking that it belongs to the manifest the caller is working with.

    A classifier trained under another manifest may have trained on participants
    who are validation or test participants now. Used as the judge of edits, or
    scored on the test split, it would leak. The check runs before the weights
    are put into a model.
    """
    saved = verify_classifier_checkpoint(path, cfg, manifest_sha256)
    model = Classifier(int(saved["width"]))
    model.load_state_dict(saved["state"])
    return model.to(device).eval()


def train_reference_classifier(cfg: Cfg, device: torch.device) -> dict:
    """The real-only classifier: the baseline of step 2 and the frozen judge used as a proxy later."""
    paths = RunPaths(cfg)
    manifest, digest = paths.load_manifest_and_digest()
    train, val = load_split(cfg, manifest, "train"), load_split(cfg, manifest, "val")
    summary = fit_classifier(cfg, device, train.x, train.y, torch.arange(len(train)), val,
                             seed=int(cfg.seed), augment=False, out_dir=paths.classifier, manifest_sha256=digest)
    summary["note"] = "Validation metrics only. The test split is not loaded by this command."
    write_json(paths.classifier / "summary.json", summary)
    return summary


# --------------------------------------------------------------------------- denoiser


@torch.no_grad()
def diffusion_validation_loss(model, schedule: Schedule, data: SplitData, device: torch.device,
                              batch_size: int = 64, seed: int = 12345) -> float:
    """Denoising error on held-out crops with fixed timesteps and noise, so values are comparable over time."""
    model.eval()
    generator = torch.Generator().manual_seed(seed)
    total, count = 0.0, 0
    for start in range(0, len(data), batch_size):
        x = data.x[start:start + batch_size].to(device)
        y = data.y[start:start + batch_size].to(device)
        with autocast(device):
            loss = denoising_loss(model, schedule, x, y, cond_dropout=0.0, generator=generator)
        total += float(loss) * x.shape[0]
        count += x.shape[0]
    return total / max(1, count)


# Settings that may differ between the first session of a training and a resumed one:
# only how long to train and how often to report. Everything else must match the checkpoint.
RESUME_MAY_CHANGE = ("steps", "max_minutes", "eval_every")
RESUME_DATA_KEYS = ("joints",) + PREPROCESSING_KEYS


def check_resume(saved: dict, cfg: Cfg, manifest_sha256: str) -> None:
    """Refuse to continue a checkpoint that does not belong to this run. Called before any state is loaded.

    1. **Same manifest** (``LeakageError``). A checkpoint trained under another
       manifest may have trained on participants who are validation or test
       participants now. Continuing it would keep what it learned from them,
       and the next save would label the result with the current manifest, so
       no later check could tell. ``manifest_sha256`` is the digest of the
       manifest this session loaded its data from.
    2. **Same training data and crop preparation** (joints, size, intensity mapping).
    3. **Same model, noise schedule and optimisation settings.** The saved
       configuration is overwritten at the next save, so a silent change would
       be recorded as if it had applied to the whole training.
    4. **Same seed.**

    Points 2 to 4 raise ``IncompatibleArtifactError`` and name what differs.
    """
    require_same_manifest(saved.get("manifest_sha256"), manifest_sha256, "the diffusion checkpoint to resume from")
    problems = []
    stored_data, current_data = dict(saved.get("data_cfg") or {}), to_plain(cfg.data)
    changed = differing_keys(stored_data, current_data, RESUME_DATA_KEYS)
    if changed:
        problems.append("data: " + describe_differences(stored_data, current_data, changed))
    stored_model, current_model = dict(saved.get("diffusion_cfg") or {}), to_plain(cfg.diffusion)
    fixed = [k for k in sorted(set(stored_model) | set(current_model)) if k not in RESUME_MAY_CHANGE]
    changed = differing_keys(stored_model, current_model, fixed)
    if changed:
        problems.append("diffusion: " + describe_differences(stored_model, current_model, changed))
    if "seed" in saved and int(saved["seed"]) != int(cfg.seed):
        problems.append(f"seed: stored={int(saved['seed'])} current={int(cfg.seed)}")
    if problems:
        raise IncompatibleArtifactError(
            "cannot resume: the checkpoint was trained with other settings (" + " | ".join(problems) + "). Only "
            + ", ".join(f"diffusion.{k}" for k in RESUME_MAY_CHANGE) + " may change on resume. Use the original "
            "settings, or start a new training without --resume.")


def train_diffusion(cfg: Cfg, device: torch.device, resume: bool = False, *, train: SplitData | None = None,
                    val: SplitData | None = None, out_dir: Path | None = None, extra: dict | None = None,
                    sample_weights: torch.Tensor | None = None) -> dict:
    """Train the grade/time-conditioned denoiser on real TRAIN crops with their real grade.

    With ``resume`` the training continues from ``diffusion/checkpoint.pt``, but
    only after :func:`check_resume` has accepted that checkpoint.

    The keyword arguments are for generators that train on another set of rows
    than the train split (``foldgen.py``): ``train`` and ``val`` replace the
    crops of the train and validation split, ``out_dir`` replaces
    ``<run_dir>/diffusion``, and ``extra`` is stored in the checkpoint and the
    summary (for example which folds were held out). A resumed training must
    carry the same ``extra``. ``sample_weights`` (one non-negative weight per
    training crop) makes a batch a weighted draw with replacement; without it
    every crop is equally likely, as in the main pipeline.
    """
    d = cfg.diffusion
    extra = dict(extra or {})
    check_denoiser_geometry(cfg)
    paths = RunPaths(cfg)
    out = Path(out_dir) if out_dir is not None else paths.diffusion
    # One read of the manifest gives both the rows and their digest; that digest, and no later
    # re-read of the file, is what every checkpoint and the summary of this session record.
    manifest, digest = paths.load_manifest_and_digest()
    out.mkdir(parents=True, exist_ok=True)
    checkpoint_path, log_path = out / "checkpoint.pt", out / "log.jsonl"
    saved = None
    if resume and checkpoint_path.exists():
        # Read to the CPU and check first. Nothing of the checkpoint reaches the model, the averaged
        # weights or the optimizer unless it was trained under this manifest with these settings.
        saved = torch.load(checkpoint_path, map_location="cpu")
        check_resume(saved, cfg, digest)
        changed = [key for key, value in extra.items() if saved.get(key) != value]
        if changed:
            raise IncompatibleArtifactError(f"cannot resume: the checkpoint differs in {changed} (for example it "
                                            "was trained on other folds)")
        if int(saved["step"]) >= int(d.steps):
            # Already trained this far. Leave every file as it is.
            summary_path = out / "summary.json"
            previous = read_json(summary_path) if summary_path.exists() else {"steps_done": int(saved["step"])}
            return dict(previous, resume="nothing to do: the checkpoint already holds diffusion.steps steps")
    train = (train if train is not None else load_split(cfg, manifest, "train")).to(device)
    val = val if val is not None else load_split(cfg, manifest, "val")
    seed_everything(int(cfg.seed))
    model = build_denoiser(d).to(device)
    ema_model = build_denoiser(d).to(device)
    ema = EMA(model, float(d.ema_decay))
    schedule = Schedule(int(d.timesteps), str(d.schedule)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(d.lr), weight_decay=float(d.weight_decay))
    sampler = torch.Generator().manual_seed(int(cfg.seed))
    start_step, seconds_before = 0, 0.0
    if saved is not None:
        model.load_state_dict(saved["model"])
        ema.shadow = {k: v.to(device) for k, v in saved["ema"].items()}
        ema.updates = int(saved["ema_updates"])
        optimizer.load_state_dict(saved["optimizer"])
        start_step, seconds_before = int(saved["step"]), float(saved.get("seconds", 0.0))
        sampler.manual_seed(int(cfg.seed) + start_step)       # a resumed run draws a fresh, still seeded, stream
    else:
        log_path.write_text("")

    def save(step: int, seconds: float) -> None:
        torch.save({"model": model.state_dict(), "ema": ema.shadow, "ema_updates": ema.updates,
                    "optimizer": optimizer.state_dict(), "step": step, "seconds": seconds, "seed": int(cfg.seed),
                    "diffusion_cfg": to_plain(d), "data_cfg": to_plain(cfg.data), **extra, **stamp(cfg, digest)},
                   checkpoint_path)

    budget = Budget(d.max_minutes)
    steps, running, stopped, last_val = int(d.steps), [], "steps", None
    drawn = torch.zeros(5, dtype=torch.long, device=device)        # how often each grade was drawn (a record only)
    if sample_weights is not None and sample_weights.numel() != len(train):
        raise ValueError("sample_weights needs one weight per training crop")
    step = start_step
    for step in range(start_step, steps):
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step, float(d.lr), int(d.warmup_steps), steps)
        if sample_weights is None:
            pick = torch.randint(len(train), (int(d.batch_size),), generator=sampler).to(device)
        else:
            pick = torch.multinomial(sample_weights, int(d.batch_size), replacement=True, generator=sampler).to(device)
        xb, yb = train.x[pick], train.y[pick]
        drawn += torch.bincount(yb, minlength=5)
        if d.hflip:
            flip = (torch.rand(xb.shape[0], generator=sampler) < 0.5).to(device)
            xb = torch.where(flip[:, None, None, None], xb.flip(-1), xb)
        model.train()
        with autocast(device):
            loss = denoising_loss(model, schedule, xb, yb, float(d.cond_dropout), sampler)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(d.grad_clip))
        optimizer.step()
        ema.update(model)
        running.append(float(loss.detach()))
        if not np.isfinite(running[-1]):
            raise FloatingPointError(f"denoising loss became non-finite at step {step + 1}")
        out_of_time = budget.exhausted()
        if (step + 1) % int(d.eval_every) == 0 or step + 1 == steps or out_of_time:
            ema_model.load_state_dict(ema.shadow)
            last_val = diffusion_validation_loss(ema_model, schedule, val, device)
            seconds = seconds_before + budget.seconds
            record = {"step": step + 1, "train_loss": float(np.mean(running)), "val_loss_ema": last_val,
                      "seconds": round(seconds, 1)}
            with log_path.open("a") as handle:
                handle.write(json.dumps(record) + "\n")
            print(json.dumps(record), flush=True)
            running = []
            save(step + 1, seconds)
        if out_of_time:
            stopped = "time"
            break
    steps_done = step + 1 if steps > start_step else start_step
    this_session = steps_done - start_step
    summary = {"steps_done": steps_done, "steps_planned": steps, "stopped_by": stopped,
               "seconds_this_session": round(budget.seconds, 1),
               "seconds_per_step": round(budget.seconds / max(1, this_session), 4),
               "parameters": count_parameters(model), "train_crops": len(train), "val_crops": len(val),
               "final_val_loss_ema": last_val, "device": str(device), "batch_size": int(d.batch_size),
               "image_size": int(cfg.data.image_size), "manifest_sha256": digest,
               "resumed_from_step": start_step if saved is not None else None, **extra,
               "grade_counts_drawn_this_session": [int(c) for c in drawn.cpu()],
               "note": "Denoising loss measures noise prediction only. It says nothing about edit quality "
                       "or about usefulness for the classifier; those are measured separately."}
    write_json(out / "summary.json", summary)
    return summary


def load_denoiser(cfg: Cfg, device: torch.device, manifest_sha256: str | None = None) -> tuple[torch.nn.Module, Schedule, dict]:
    """The trained denoiser with its averaged (EMA) weights, plus its noise schedule.

    ``manifest_sha256`` is the digest of the manifest the caller loaded its data
    from; without it the checkpoint is compared with the manifest on disk.
    """
    paths = RunPaths(cfg)
    checkpoint = paths.diffusion / "checkpoint.pt"
    if cfg.augment.denoiser_checkpoint:
        checkpoint = Path(cfg.augment.denoiser_checkpoint)
        checkpoint = checkpoint if checkpoint.is_absolute() else paths.root / checkpoint
    saved = torch.load(checkpoint, map_location="cpu")
    require_compatible(saved, cfg, manifest_sha256 or paths.manifest_digest(), f"the denoiser checkpoint {checkpoint}")
    from .config import _wrap                      # local import: only needed to rebuild the saved section
    d = _wrap(saved["diffusion_cfg"])
    model = build_denoiser(d)
    model.load_state_dict(saved["ema"])
    schedule = Schedule(int(d.timesteps), str(d.schedule)).to(device)
    return model.to(device).eval(), schedule, {"step": int(saved["step"]), "manifest_sha256": saved["manifest_sha256"]}


# --------------------------------------------------------------------------- conditional VAE


def train_cvae(cfg: Cfg, device: torch.device) -> dict:
    """Train the conditional VAE baseline on the same real TRAIN crops as the denoiser."""
    v = cfg.cvae
    paths = RunPaths(cfg)
    manifest, digest = paths.load_manifest_and_digest()
    train = load_split(cfg, manifest, "train").to(device)
    val = load_split(cfg, manifest, "val").to(device)
    seed_everything(int(cfg.seed))
    model = CVAE(int(cfg.data.image_size), int(v.width), int(v.latent_dim)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(v.lr))
    sampler = torch.Generator().manual_seed(int(cfg.seed))
    budget, steps, running, stopped, history = Budget(v.max_minutes), int(v.steps), [], "steps", []
    step = 0
    for step in range(steps):
        pick = torch.randint(len(train), (int(v.batch_size),), generator=sampler).to(device)
        model.train()
        loss, _ = model.loss(train.x[pick], train.y[pick], float(v.beta))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        running.append(float(loss.detach()))
        out_of_time = budget.exhausted()
        if (step + 1) % int(v.eval_every) == 0 or step + 1 == steps or out_of_time:
            model.eval()
            with torch.no_grad():
                mu, _ = model.encode(val.x, val.y)
                val_recon = float(F.mse_loss(model.decode(mu, val.y), val.x))
            history.append({"step": step + 1, "train_loss": float(np.mean(running)), "val_reconstruction_mse": val_recon})
            print(json.dumps(history[-1]), flush=True)
            running = []
        if out_of_time:
            stopped = "time"
            break
    paths.cvae.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "width": int(v.width), "latent_dim": int(v.latent_dim),
                "image_size": int(cfg.data.image_size), "step": step + 1, **stamp(cfg, digest)},
               paths.cvae / "checkpoint.pt")
    summary = {"steps_done": step + 1, "stopped_by": stopped, "seconds": round(budget.seconds, 1),
               "parameters": count_parameters(model), "history": history, "manifest_sha256": digest}
    write_json(paths.cvae / "summary.json", summary)
    return summary


def load_cvae(cfg: Cfg, device: torch.device, manifest_sha256: str | None = None) -> CVAE:
    """The trained conditional VAE, refused unless it was trained under the caller's (or the current) manifest."""
    paths = RunPaths(cfg)
    saved = torch.load(paths.cvae / "checkpoint.pt", map_location="cpu")
    require_compatible(saved, cfg, manifest_sha256 or paths.manifest_digest(),
                       f"the VAE checkpoint {paths.cvae / 'checkpoint.pt'}")
    model = CVAE(int(saved["image_size"]), int(saved["width"]), int(saved["latent_dim"]))
    model.load_state_dict(saved["model"])
    return model.to(device).eval()
