"""Configuration: one nested dictionary with documented defaults.

A YAML file overrides the defaults, and ``--set a.b=value`` on the command
line overrides the file. A key that is not in ``DEFAULTS`` is an error, so a
typo cannot silently fall back to a default.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

DEFAULTS: dict[str, Any] = {
    # Every command reads and writes below this directory.
    "run_dir": "runs/default",
    "seed": 0,
    # "auto" picks CUDA, then Apple MPS, then CPU.
    "device": "auto",
    # Fraction of GPU memory this process may take (shared machines). null = no cap.
    "gpu_memory_fraction": None,
    "data": {
        "sheet": "",                 # hand.xlsx
        "sheet_name": "hand",
        "demographics_sheet": "Demographic data for whole OAI",
        "image_dir": "",             # folder of <participant>_<joint>.png crops
        # Joints the models are trained and evaluated on. The audit always covers the whole archive.
        "joints": ["dip2"],
        # Side length the square crops are resized to (same factor on both axes).
        "image_size": 128,
        # "percentile": linear stretch between two percentiles of the foreground pixels.
        # "none": divide by 255 only. Both are monotone and never move a pixel.
        "intensity": "percentile",
        "intensity_percentiles": [1.0, 99.0],
        # Pixels at or below this value count as background (the area outside the hand is 0).
        "background_max": 2,
    },
    "quality": {
        # A crop is "blank" when fewer than this fraction of pixels are foreground ...
        "blank_fg_fraction": 0.05,
        # ... or when the 1st-99th percentile range of its foreground is below this.
        "blank_range": 20,
        # The joint should sit in the middle of the crop: the central window
        # (this fraction of each side) must be at least `center_fg_min` foreground.
        "center_window": 0.5,
        "center_fg_min": 0.45,
        # Flag only (kept in training): narrow foreground range.
        "low_contrast_range": 40,
        # Near-duplicate screen: correlation of 32x32 thumbnails at or above this value.
        "near_duplicate_corr": 0.999,
        # Participants that share an image are split together. If that merging ever ties more
        # than this many participants into one group, the audit stops: someone has to look.
        "max_group_participants": 10,
        # Flags that remove a crop from every split.
        "exclude": ["unreadable", "wrong_size", "blank", "center_empty"],
    },
    "split": {
        "seed": 20261122,
        "n_folds": 10,
        "test_folds": [0, 1],
        "val_folds": [2],
        # Folds are balanced on the baseline grade of these joints, in this order.
        "stratify_joints": ["dip2", "dip3", "dip4", "dip5"],
        # Share of TRAIN participants set aside as the outer set of the optional bilevel step.
        "bilevel_outer_fraction": 0.2,
    },
    "classifier": {
        "width": 32,
        "steps": 3000,
        "batch_size": 64,
        "lr": 1.0e-3,
        "weight_decay": 1.0e-4,
        "warmup_steps": 100,
        "eval_every": 250,
        "max_minutes": None,
        # Conventional augmentation (used only by the arms that ask for it).
        "aug_rotate_deg": 7.0,
        "aug_translate_px": 4.0,
        "aug_scale": 0.05,
        "aug_brightness": 0.1,
        "aug_contrast": 0.1,
        "aug_hflip": True,
    },
    "diffusion": {
        "base_channels": 32,
        "channel_mults": [1, 2, 4, 8],
        "blocks_per_level": 2,
        # Levels (0 = full resolution) that get a self-attention layer.
        "attention_levels": [3],
        "dropout": 0.0,
        "timesteps": 1000,
        "schedule": "linear",        # "linear" | "cosine"
        "steps": 50000,
        "batch_size": 32,
        "lr": 2.0e-4,
        "weight_decay": 0.0,
        "warmup_steps": 500,
        "ema_decay": 0.999,
        "grad_clip": 1.0,
        # Probability of replacing the grade by the "no grade" token (classifier-free guidance).
        "cond_dropout": 0.15,
        "hflip": True,
        "eval_every": 1000,
        "max_minutes": None,
    },
    "cvae": {
        "width": 32,
        "latent_dim": 64,
        "beta": 1.0e-3,
        "steps": 20000,
        "batch_size": 64,
        "lr": 5.0e-4,
        "eval_every": 1000,
        "max_minutes": None,
    },
    "edit": {
        # Fraction of the noise schedule the source is pushed through before denoising.
        "strength": 0.5,
        # Classifier-free guidance scale (1 = plain conditional prediction).
        "guidance": 3.0,
        # Number of denoising steps actually taken (spread over the noised part of the schedule).
        "steps": 40,
        "eta": 0.0,
        # "none": the whole crop may change. "band": pixels outside the joint band are
        # copied back from the source, pixels inside are free to change. "band_foreground": as
        # "band", and background pixels inside the band (outside the hand) are copied back too,
        # so the background of an edit is the background of its source. Needs data.intensity "none".
        "mask": "none",
        "band_center": 0.5,
        "band_half_height": 0.25,
        "band_feather": 0.05,
        "batch_size": 32,
    },
    "tune": {
        "strengths": [0.3, 0.45, 0.6, 0.75],
        "guidances": [1.0, 3.0, 5.0],
        "sources_per_transition": 16,
        "seed": 4242,
        # A setting stays eligible only if the area outside the joint band keeps
        # at least this structural similarity to the source.
        "min_outside_ssim": 0.5,
        # How many eligible settings go on to the downstream comparison.
        "top_k": 2,
    },
    "augment": {
        "generator": "diffusion",    # "diffusion" | "cvae"
        # [source grade, target grade] pairs. Sources are TRAIN participants only.
        "transitions": [[0, 3], [1, 3], [0, 4], [1, 4]],
        # Number of synthetic crops added for each target grade.
        "add_per_grade": {3: 300, 4: 300},
        "seed": 1234,
        # A target grade needs at least this many real training crops to be offered.
        "min_target_train": 20,
        # Use another denoiser checkpoint for editing (for example bilevel/checkpoint.pt).
        # Relative paths are taken from run_dir. null = diffusion/checkpoint.pt.
        "denoiser_checkpoint": None,
        # Name of this generator/settings variant. Its outputs go to folders ending in
        # "_<variant>", so several generators can be compared in one run directory.
        "variant": "",
    },
    "downstream": {
        "arms": ["real", "conv_aug", "oversample", "oversample_aug", "synthetic", "synthetic_aug"],
        "seeds": [0, 1, 2],
        "bootstrap": 2000,
    },
    "evaluate": {
        "sources_per_transition": 24,
        "seeds_per_source": 3,
        "grid_rows": 8,
        "seed": 777,
        "rating_items": 60,
    },
    "bilevel": {
        "outer_steps": 20,
        "inner_steps": 2,
        "inner_lr": 0.05,
        "edit_steps": 3,
        "batch_real": 16,
        "batch_synth": 8,
        "batch_outer": 32,
        "lr": 1.0e-5,
        # Weight of the ordinary denoising loss that keeps the generator close to the data.
        "anchor_weight": 1.0,
        "classifier_width": 16,
        "max_minutes": 10,
        "seed": 99,
    },
    # Development cross-validation for choosing a classifier recipe (``cv.py``, commands cv-run and
    # cv-report). It has its own section so that the settings of the main pipeline, and the hash
    # that freezes them, stay exactly as they were.
    "record": {
        # Name of the recipe: its outputs go to <run_dir>/cv/<name>/seed<seed>/pair_<a>-<b>/.
        "name": "",
        # Each pair of folds is held out once while the other listed folds are trained on.
        # A fold of split.test_folds can never be listed here.
        "pairs": [[2, 3], [4, 5], [6, 7], [8, 9]],
        # Joints that are scored on the held-out pair (null = data.joints, the joints trained on).
        "eval_joints": None,
        # "small": the from-scratch network of the main pipeline. "resnet18" | "resnet34" | "resnet50": resnet.py.
        "arch": "small",
        # ResNets only: start from the ImageNet weights in weights_path, pinned by weights_sha256.
        "pretrained": False,
        "weights_path": "",
        "weights_sha256": "",
        "weights_source": "",
        "steps": 1500,
        "batch_size": 64,
        "lr": 3.0e-4,
        "weight_decay": 1.0e-4,
        "warmup_steps": 100,
        # Conventional augmentation with the classifier.aug_* settings.
        "augment": True,
        # "ce" | "weighted_ce" | "focal" | "corn" (ordinal head)
        "loss": "ce",
        "label_smoothing": 0.0,
        "focal_gamma": 2.94,
        "focal_alpha": [0.8, 0.8, 0.8, 1.6, 1.44],
        # grade -> whole-number multiplier of how often its crops are drawn (1 = as they occur).
        "sample_multipliers": {},
        # How often the held-out pair is scored during training. This is a curve for diagnosis only:
        # the weights that are kept and scored are always those after the last step.
        "eval_every": 250,
        # > 0: keep an exponential moving average of the weights with this decay and score the average
        # as it stands after the last step (still a fixed rule; nothing is selected). 0 = off.
        "ema_decay": 0.0,
        # true: the probabilities of a held-out crop and of its left-right mirror are averaged.
        "tta_hflip": False,
        "save_weights": True,
        "bootstrap": 2000,
        # --- the cross-validated augmentation comparison (foldgen.py, cv.py). Plain recipes leave these alone.
        # What a fit adds to its real training crops: nothing ("real"), further copies of real crops
        # ("oversample"), the same copies sent through the generator's crop size ("oversample_lowres", a
        # control for resolution), or accepted edits made by the generator of its own held-out pair
        # ("synthetic"). The classifier keeps its own crop size in every arm.
        "arm": "real",
        # Crops added for each grade of dose_grades, as a multiple of that grade's real training count.
        "dose": 0.0,
        "dose_grades": [3, 4],
        # Generator name: its denoiser is <run_dir>/gen/<gen_name>/pair_<a>-<b>/diffusion/.
        "gen_name": "",
        # Name of one set of edits made with that generator (its own transitions, augment.transitions):
        # <run_dir>/gen/<gen_name>/pair_<a>-<b>/<gen_set>/. Several sets can share one trained generator.
        "gen_set": "synthetic",
        # How the generator's training batches are drawn. "uniform": every crop equally likely (as the
        # main pipeline). "sqrt_inverse_frequency": a crop's weight is 1 / sqrt(number of training crops of
        # its grade), so crops of rare grades are a larger share of the crops drawn. "inverse_frequency": the
        # weight is 1 / that number, so every grade is drawn equally often. Only training counts are used.
        "gen_sampling": "uniform",
        # Edits generated per requested grade, before the checks.
        "gen_candidates": 400,
        "gen_seed": 4321,
        # The frozen classifier that checks the edits: a finished cv-run recipe and seed (same crop size).
        "judge_recipe": "",
        "judge_seed": 0,
        # An edit passes the "outside the band kept" check at or above this structural similarity. The band
        # edge is a ramp and the similarity window is 7 pixels wide, so even a band-masked edit stays below 1;
        # edits without a mask scored 0.575 in the full run of 2026-11-23.
        "min_outside_ssim": 0.8,
    },
    # Checks on a generated set and its export as image files for a classifier outside this pipeline
    # (``export.py``, commands check-synthetic and export-synthetic). A section of its own, so that the
    # sections the main pipeline freezes, and their hash, stay as they were.
    "export": {
        # An edit is accepted only if the area outside the joint band kept at least this similarity ...
        "min_outside_ssim": 0.8,
        # ... and if the sharpness (variance of the Laplacian) of its editable region, divided by that
        # of its source, lies in this range: neither smeared nor noisy. No classifier is involved.
        "sharpness_ratio": [0.5, 2.0],
        # Seed of the draws for the controls made of real train crops.
        "control_seed": 20261127,
        # Proposal experiments (2026-12-03): also measure, for every edit of the pool, whether the written 8-bit
        # pixels equal those of its source outside the editable region and by how many pixels the edited joint is
        # shifted. `export-synthetic --acceptance proposal` needs these two measurements. Off by default: the
        # checks of the earlier pools stay exactly what they were.
        "proposal_checks": False,
        "max_shift_px": 1,
    },
    # A generator on the native crop size (campaign of 2026-11-27). The lab's crops are 180 px, which the
    # denoiser cannot halve three times. With ``pad_denoiser`` the denoiser pads its input by reflection to the
    # next size it can halve and cuts its output back, so no crop is resampled. A section of its own, so
    # that the sections the main pipeline freezes, and their hash, stay as they were.
    "native": {
        "pad_denoiser": False,
    },
}

# Keys whose value is a free-form mapping (their own keys are not checked).
_FREE_FORM = {"augment.add_per_grade", "record.sample_multipliers"}


class Cfg(dict):
    """A dictionary whose keys can also be read as attributes: ``cfg.data.joints``."""

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value


def _wrap(value: Any) -> Any:
    """Turn nested dictionaries into ``Cfg`` objects."""
    if isinstance(value, dict):
        return Cfg({k: _wrap(v) for k, v in value.items()})
    return value


def _merge(base: dict, override: dict, path: str = "") -> dict:
    """Copy ``override`` over ``base``, rejecting keys that ``base`` does not define."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        where = f"{path}.{key}" if path else str(key)
        if key not in base:
            raise KeyError(f"unknown configuration key: {where}")
        if isinstance(base[key], dict) and where not in _FREE_FORM:
            if not isinstance(value, dict):
                raise TypeError(f"{where} must be a mapping")
            out[key] = _merge(base[key], value, where)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _set_dotted(tree: dict, dotted: str, raw: str) -> None:
    """Apply one ``a.b.c=value`` override; the value is parsed as YAML."""
    keys = dotted.split(".")
    node = tree
    for key in keys[:-1]:
        node = node.setdefault(key, {})
    node[keys[-1]] = yaml.safe_load(raw)


def load_config(path: str | None = None, overrides: list[str] | None = None) -> Cfg:
    """Defaults, then the YAML file, then ``key=value`` overrides."""
    user: dict = {}
    if path:
        user = yaml.safe_load(Path(path).read_text()) or {}
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"override must look like key=value, got: {item}")
        dotted, raw = item.split("=", 1)
        _set_dotted(user, dotted.strip(), raw)
    _expand_site_paths(user)
    cfg = _wrap(_merge(DEFAULTS, user))
    validate(cfg)
    return cfg


# Path settings may name the site's base folder as ${HOA_BASE} (or any environment variable), so that a committed
# configuration carries no account name and still works. The expansion happens after the overrides, so a path given
# with --set needs no variable. A variable that is not set is an error, never a folder called "${HOA_BASE}".
SITE_PATH_KEYS = (("run_dir",), ("data", "sheet"), ("data", "image_dir"))


def _expand_site_paths(user: dict) -> None:
    import os

    for keys in SITE_PATH_KEYS:
        node = user
        for key in keys[:-1]:
            node = node.get(key) if isinstance(node, dict) else None
        if not isinstance(node, dict) or not isinstance(node.get(keys[-1]), str) or "$" not in node[keys[-1]]:
            continue
        expanded = os.path.expandvars(node[keys[-1]])
        if "$" in expanded:
            raise ValueError(f"{'.'.join(keys)} is {node[keys[-1]]!r}: set the environment variable it names "
                             f"or give the path with --set {'.'.join(keys)}=...")
        node[keys[-1]] = expanded


def validate(cfg: Cfg) -> None:
    """Checks that would otherwise fail late or, worse, leak data without failing."""
    split = cfg.split
    test, val = set(split.test_folds), set(split.val_folds)
    folds = set(range(split.n_folds))
    if not test or not val:
        raise ValueError("split.test_folds and split.val_folds must not be empty")
    if test & val:
        raise ValueError("a fold cannot be both validation and test")
    if not (test | val) < folds:
        raise ValueError("test and validation folds must leave at least one training fold")
    if cfg.data.intensity not in ("percentile", "none"):
        raise ValueError("data.intensity must be 'percentile' or 'none'")
    if cfg.edit.mask not in ("none", "band", "band_foreground"):
        raise ValueError("edit.mask must be 'none', 'band' or 'band_foreground'")
    if cfg.edit.mask == "band_foreground" and cfg.data.intensity != "none":
        # With a per-crop intensity stretch the darkest tissue and the background both sit at -1.
        raise ValueError("edit.mask 'band_foreground' needs data.intensity 'none': only on the raw scale is "
                         "'above the background level' the same thing as 'inside the hand'")
    if cfg.augment.generator not in ("diffusion", "cvae"):
        raise ValueError("augment.generator must be 'diffusion' or 'cvae'")
    for source, target in cfg.augment.transitions:
        # Upward, or within one grade: a re-synthesis of a crop under its own real grade (label unchanged).
        if not (0 <= source <= target <= 4):
            raise ValueError(f"transition {source}->{target} is not an upward KL transition (or one within a grade)")
    record = cfg.record
    if record.arch not in ("small", "resnet18", "resnet34", "resnet50"):
        raise ValueError("record.arch must be 'small', 'resnet18', 'resnet34' or 'resnet50'")
    if not 0.0 <= float(record.ema_decay) < 1.0:
        raise ValueError("record.ema_decay must be in [0, 1)")
    if record.arm not in ("real", "oversample", "oversample_lowres", "synthetic"):
        raise ValueError("record.arm must be 'real', 'oversample', 'oversample_lowres' or 'synthetic'")
    if float(record.dose) < 0 or (record.arm != "real") != (float(record.dose) > 0):
        raise ValueError("record.dose must be positive for the oversample and synthetic arms and 0 for the real arm")
    if record.gen_sampling not in ("uniform", "sqrt_inverse_frequency", "inverse_frequency"):
        raise ValueError("record.gen_sampling must be 'uniform', 'sqrt_inverse_frequency' or 'inverse_frequency'")
    if record.arm in ("synthetic", "oversample_lowres") and not record.gen_name:
        raise ValueError("the synthetic and oversample_lowres arms need record.gen_name")
    if record.loss not in ("ce", "weighted_ce", "focal", "corn"):
        raise ValueError("record.loss must be 'ce', 'weighted_ce', 'focal' or 'corn'")
    if record.pretrained and record.arch == "small":
        raise ValueError("record.pretrained needs a ResNet in record.arch")
    listed = [int(f) for pair in record.pairs for f in pair]
    if set(listed) & test:
        raise ValueError("record.pairs lists a test fold; test folds can never be used for development")
    if len(listed) != len(set(listed)) or not set(listed) <= folds:
        raise ValueError("record.pairs must name existing folds, each at most once")
    for grade, multiplier in dict(record.sample_multipliers).items():
        if not (0 <= int(grade) <= 4) or int(multiplier) != multiplier or int(multiplier) < 1:
            raise ValueError("record.sample_multipliers maps a grade 0-4 to a whole number of at least 1")
    known_arms = {"real", "conv_aug", "oversample", "oversample_aug", "balanced",
                  "synthetic", "synthetic_aug"}
    unknown = set(cfg.downstream.arms) - known_arms
    if unknown:
        raise ValueError(f"unknown downstream arms: {sorted(unknown)}")


def check_denoiser_geometry(cfg: Cfg) -> None:
    """The denoiser halves the image once per level, so the side length must divide evenly.

    Checked when a denoiser is trained, not when a configuration is loaded: the
    classifier-only commands also run at sizes the denoiser could not take
    (for example the native 180 pixels).
    """
    depth = len(cfg.diffusion.channel_mults) - 1
    if cfg.data.image_size % (2 ** depth) != 0 and not bool(cfg.native.pad_denoiser):
        raise ValueError("data.image_size must be divisible by 2**(len(channel_mults)-1), unless native.pad_denoiser "
                         "lets the denoiser pad its input to such a size")


def to_plain(value: Any) -> Any:
    """``Cfg`` back to plain dictionaries (for YAML/JSON output)."""
    if isinstance(value, dict):
        return {k: to_plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_plain(v) for v in value]
    return value


def config_hash(cfg: Cfg, sections: list[str] | None = None) -> str:
    """Short stable hash of the whole configuration, or of the named sections."""
    plain = to_plain(cfg)
    if sections is not None:
        plain = {k: plain[k] for k in sections}
    text = json.dumps(plain, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def save_resolved(cfg: Cfg, directory: str | Path) -> Path:
    """Write the fully resolved configuration next to the outputs it produced."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    out = directory / "config.resolved.yaml"
    out.write_text(yaml.safe_dump(to_plain(cfg), sort_keys=False))
    return out
