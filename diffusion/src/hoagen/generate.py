"""Turning source crops into edited crops, and building the synthetic training set.

Two rules are enforced in code, not left to the caller:

* every synthetic crop is recorded with its source file, source grade, target
  grade and seed, so it can be regenerated and traced;
* a synthetic *training* set may only be built from TRAIN participants. Edits
  of validation crops exist (for looking at and for measuring edit quality) but
  are kept in separate folders and are rejected by the loader used for training.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from .config import Cfg
from .data import band_mask, load_rows, select_rows, to_uint8
from .diffusion import Schedule, edit
from .layout import RunPaths
from .provenance import LeakageError, require_compatible, stamp
from .utils import read_json, write_json


@dataclass
class Editor:
    """Applies one generator with one fixed group of settings to batches of crops."""

    kind: str                       # "diffusion" or "cvae"
    model: torch.nn.Module
    schedule: Schedule | None
    device: torch.device
    settings: dict                  # strength, guidance, steps, eta, mask
    band: torch.Tensor              # (1, 1, S, S), 1 inside the joint band
    batch_size: int = 32
    # Mask "band_foreground" only: a source pixel above this value (on the [-1, 1] scale) is inside the hand.
    foreground_floor: float | None = None

    def mask_for(self, sources: torch.Tensor) -> torch.Tensor | None:
        """Where an edit of ``sources`` may differ from them (1 = may change), or ``None`` for everywhere."""
        kind = self.settings["mask"]
        if kind == "none":
            return None
        band = self.band.to(sources.device)
        if kind == "band":
            return band
        if kind == "band_foreground":
            if self.foreground_floor is None:
                raise ValueError("this editor was built without the background level that mask 'band_foreground' needs")
            return band * (sources > self.foreground_floor).to(sources.dtype)
        raise ValueError(f"unknown edit mask: {kind}")

    def __call__(self, sources: torch.Tensor, source_grades: torch.Tensor, target_grades: torch.Tensor,
                 seeds: list[int]) -> torch.Tensor:
        outputs = []
        for start in range(0, sources.shape[0], self.batch_size):
            stop = start + self.batch_size
            x = sources[start:stop].to(self.device)
            target = target_grades[start:stop].to(self.device)
            if self.kind == "cvae":
                out = self.model.edit(x, source_grades[start:stop].to(self.device), target)
            else:
                s = self.settings
                mask = self.mask_for(x)
                out = edit(self.model, self.schedule, x, target, seeds[start:stop], strength=float(s["strength"]),
                           guidance=float(s["guidance"]), steps=int(s["steps"]), mask=mask, eta=float(s["eta"]))
            outputs.append(out.float().cpu())
        return torch.cat(outputs) if outputs else sources.clone()


def foreground_floor(cfg: Cfg) -> float:
    """The background level of ``data.background_max`` on the [-1, 1] scale of ``data.intensity: none``."""
    return -1.0 + 2.0 * float(cfg.data.background_max) / 255.0


def default_settings(cfg: Cfg) -> dict:
    e = cfg.edit
    return {"strength": float(e.strength), "guidance": float(e.guidance), "steps": int(e.steps),
            "eta": float(e.eta), "mask": str(e.mask)}


def chosen_settings(cfg: Cfg, manifest_sha256: str | None = None) -> tuple[dict, str]:
    """Settings picked by the validation search if it has run, else the configured defaults.

    Tuned settings are only used if they were tuned under the current manifest.
    Settings tuned under another split were chosen on participants who may be
    test participants now, so a stale file is an error, not a reason to fall
    back to the defaults quietly.
    """
    paths = RunPaths(cfg)
    selected = paths.tune / "selected.json"
    if cfg.augment.generator == "diffusion" and selected.exists():
        chosen = read_json(selected)
        require_compatible(chosen, cfg, manifest_sha256 or paths.manifest_digest(),
                           f"the tuned edit settings {selected}")
        return dict(chosen["settings"]), "tune/selected.json"
    return default_settings(cfg), "configuration defaults (not tuned)"


def load_editor(cfg: Cfg, device: torch.device, settings: dict | None = None,
                manifest_sha256: str | None = None) -> Editor:
    """The configured generator, ready to edit. Its checkpoint is checked against the caller's manifest first."""
    from .train import load_cvae, load_denoiser      # here to avoid a circular import

    band = band_mask(int(cfg.data.image_size), cfg.edit)
    if cfg.augment.generator == "cvae":
        return Editor("cvae", load_cvae(cfg, device, manifest_sha256), None, device, {"mask": "none"}, band,
                      int(cfg.edit.batch_size))
    model, schedule, _ = load_denoiser(cfg, device, manifest_sha256)
    return Editor("diffusion", model, schedule, device, settings or chosen_settings(cfg, manifest_sha256)[0], band,
                  int(cfg.edit.batch_size), foreground_floor=foreground_floor(cfg))


def plan_edits(rows: pd.DataFrame, transitions: list, per_target: dict, seed: int) -> pd.DataFrame:
    """Decide which source becomes which target with which seed.

    For each target grade the eligible sources (grades listed in ``transitions``)
    are shuffled once and used in turn, so sources are spread as evenly as the
    counts allow. Each planned crop has its own seed.
    """
    rng = np.random.default_rng(seed)
    plan = []
    for target in sorted(int(t) for t in per_target):
        wanted = int(per_target[target])
        if wanted <= 0:
            continue
        source_grades = sorted({int(s) for s, t in transitions if int(t) == target})
        candidates = rows[rows["kl_v00"].astype(int).isin(source_grades)].reset_index(drop=True)
        if candidates.empty:
            raise ValueError(f"no source crops available for target grade {target}")
        order = rng.permutation(len(candidates))
        for i in range(wanted):
            source = candidates.iloc[order[i % len(order)]]
            plan.append({"source_file": source["file"], "source_pid": int(source["pid"]),
                         "source_split": source["split"], "source_grade": int(source["kl_v00"]),
                         "target_grade": target, "seed": int(seed) * 1_000_003 + len(plan)})
    return pd.DataFrame(plan)


def run_plan(cfg: Cfg, editor: Editor, manifest: pd.DataFrame, plan: pd.DataFrame) -> tuple[torch.Tensor, torch.Tensor]:
    """Load the sources named in ``plan`` and edit them. Returns (sources, outputs) in plan order."""
    by_file = manifest.set_index("file")
    unique_files = sorted(plan["source_file"].unique())
    loaded = load_rows(cfg, by_file.loc[unique_files].reset_index())          # refuses test rows
    position = {name: i for i, name in enumerate(unique_files)}
    sources = loaded.x[[position[f] for f in plan["source_file"]]]
    outputs = editor(sources, torch.tensor(plan["source_grade"].to_numpy()),
                     torch.tensor(plan["target_grade"].to_numpy()), [int(s) for s in plan["seed"]])
    return sources, outputs


def save_grid(path: Path, columns: list[torch.Tensor], max_rows: int = 8) -> None:
    """Save an image whose columns are the given batches, one row per item (no text)."""
    rows = min(max_rows, columns[0].shape[0])
    size = columns[0].shape[-1]
    canvas = np.zeros((rows * size, len(columns) * size), np.uint8)
    for c, batch in enumerate(columns):
        for r in range(rows):
            canvas[r * size:(r + 1) * size, c * size:(c + 1) * size] = to_uint8(batch[r, 0])
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas).save(path)


def generate_synthetic(cfg: Cfg, device: torch.device, out_dir: Path | None = None,
                       settings: dict | None = None) -> dict:
    """Build the synthetic set used for augmentation, from TRAIN participants only."""
    paths = RunPaths(cfg)
    out_dir = out_dir or paths.synthetic
    manifest, digest = paths.load_manifest_and_digest()
    train_rows = select_rows(cfg, manifest, "train")
    if not (train_rows["split"] == "train").all():           # belt and braces: select_rows already filters
        raise LeakageError("synthetic training data may only come from train participants")
    per_target = {int(k): int(v) for k, v in cfg.augment.add_per_grade.items() if int(v) > 0}
    real_counts = train_rows["kl_v00"].astype(int).value_counts()
    for target in per_target:
        if int(real_counts.get(target, 0)) < int(cfg.augment.min_target_train):
            raise ValueError(f"target grade {target} has {int(real_counts.get(target, 0))} real training crops, fewer "
                             f"than augment.min_target_train={cfg.augment.min_target_train}; the model has too "
                             "little to learn that grade from")
    plan = plan_edits(train_rows, [list(t) for t in cfg.augment.transitions], per_target, int(cfg.augment.seed))
    if not (plan["source_split"] == "train").all():
        raise LeakageError("a planned source is not a train crop")
    source = "explicit argument"
    if settings is None:
        settings, source = chosen_settings(cfg, digest)
    editor = load_editor(cfg, device, settings, digest)
    sources, outputs = run_plan(cfg, editor, manifest, plan)

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "images.npy", outputs.numpy().astype(np.float16))
    plan = plan.assign(index=np.arange(len(plan)))
    plan.to_csv(out_dir / "metadata.csv", index=False, lineterminator="\n")
    save_grid(out_dir / "preview_source_then_output.png", [sources, outputs])
    summary = {"generator": editor.kind, "settings": editor.settings, "settings_source": source,
               "count": int(len(plan)),
               "count_by_target_grade": {str(k): int(v) for k, v in plan["target_grade"].value_counts().sort_index().items()},
               "count_by_transition": {f"{s}->{t}": int(n) for (s, t), n in
                                       plan.groupby(["source_grade", "target_grade"]).size().items()},
               "distinct_sources": int(plan["source_file"].nunique()),
               "source_split": "train only", **stamp(cfg, digest)}
    write_json(out_dir / "summary.json", summary)
    return summary


def load_synthetic(cfg: Cfg, manifest: pd.DataFrame, directory: Path | None = None,
                   manifest_sha256: str | None = None) -> tuple[torch.Tensor, torch.Tensor, pd.DataFrame]:
    """Load a synthetic set for training, after checking where every crop came from.

    ``manifest`` is the caller's loaded manifest and ``manifest_sha256`` its digest
    (the manifest on disk is used when no digest is given).
    """
    paths = RunPaths(cfg)
    directory = directory or paths.synthetic
    summary = read_json(directory / "summary.json")
    require_compatible(summary, cfg, manifest_sha256 or paths.manifest_digest(), f"the synthetic set {directory}")
    meta = pd.read_csv(directory / "metadata.csv")
    split_of = manifest.set_index("file")["split"]
    source_splits = meta["source_file"].map(split_of)
    if source_splits.isna().any() or not (source_splits == "train").all():
        raise LeakageError("the synthetic set contains crops made from non-train participants")
    images = torch.from_numpy(np.load(directory / "images.npy").astype(np.float32))
    if images.shape[0] != len(meta):
        raise RuntimeError("synthetic images and their metadata have different lengths")
    return images, torch.tensor(meta["target_grade"].to_numpy(), dtype=torch.long), meta
