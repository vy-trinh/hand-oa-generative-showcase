"""Generators trained per held-out fold pair, and the filtered synthetic sets they supply.

The cross-validated comparison of ``cv.py`` scores a classifier on a fold pair
it did not train on. If that classifier also trains on generated crops, the
generator must not have seen the pair either: a generator that trained on the
scored participants would carry them into the classifier's training set. So
there is one generator per held-out pair, trained on the other pairs only, and
it may supply crops only to classifiers that are scored on its own pair.

For each pair this module

1. trains a grade-conditioned denoiser on the development crops outside the
   pair (``gen-train``);
2. edits source crops from outside the pair towards a requested severe grade
   and records, for every edit, three proxy checks (``gen-edit``):

   * a frozen classifier that was trained without the pair assigns the
     requested grade;
   * that classifier did not already assign the requested grade to the
     unedited source (otherwise the edit shows nothing);
   * the area outside the joint band stayed like the source;
   * the edit is nearer to its own source than to any other training crop.

One trained generator can supply several named sets of edits
(``record.gen_set``), each with its own transitions: for example sources of
KL 0 and KL 1 edited towards KL 3 and KL 4, and the adjacent steps KL 2 to
KL 3 and KL 3 to KL 4.

The requested grade of an edit is a request, not a verified label, and the
classifier used for the first check is not an independent grader: it shares
its training data with the classifiers that will later train on the edits.
Passing the checks therefore says nothing about clinical realism. That needs
a separate, blinded human reading (``rating.py`` writes the packet).

The held-out pair is never loaded by anything in this module.

**Crop size.** The generator works at its own crop size (128 pixels in
``configs/record/gen128.yaml``). The classifier recipe that was chosen on real
crops, and the judge, keep THEIR size (the native 180 pixels or more): the
classifier is not shrunk to fit the generator. Edits are stored at the
generator's size and carried to the other size by :func:`resize_crops`, one
bilinear interpolation of the whole crop, when they are judged and when a
classifier trains on them. An edit therefore has less fine detail than a
native real crop, and a classifier could learn that difference instead of the
disease signs, because only severe labels carry it. The arm
``oversample_lowres`` exists to measure that: it adds the same real crops as
``oversample``, but sent through the generator's size and the same bridge.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .config import Cfg, _wrap
from .cv import (check_pairs, corn_probabilities, development_rows, grades_from_probabilities, pair_name,
                 split_for_pair)
from .data import band_mask, load_rows
from .diffusion import Schedule
from .evaluate import _small
from .generate import Editor, default_settings, plan_edits, save_grid
from .layout import RunPaths
from .metrics import region_similarity
from .models import NUM_GRADES, Classifier, build_denoiser
from .provenance import (PREPROCESSING_KEYS, IncompatibleArtifactError, LeakageError, differing_keys,
                         preprocessing_of, require_compatible, require_same_manifest, stamp)
from .resnet import ImageNetClassifier
from .train import predict_logits, train_diffusion
from .utils import read_json, write_json

PROXY_NOTE = ("The requested grade is a request, not a verified label. The three checks are proxies; the classifier "
              "used for the first one is not an independent grader. No human has rated these crops.")


BRIDGE = "one bilinear interpolation of the whole crop (antialiased when shrinking), clipped to [-1, 1]"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resize_crops(x: torch.Tensor, size: int) -> torch.Tensor:
    """The size bridge: (N, 1, S, S) crops in [-1, 1] -> (N, 1, size, size), same factor on both axes.

    Returns the input unchanged when it already has that size. Nothing is
    cropped, stretched or shifted; the intensity mapping is untouched.
    """
    if x.shape[-1] == int(size) and x.shape[-2] == int(size):
        return x
    out = F.interpolate(x.float(), size=(int(size), int(size)), mode="bilinear", align_corners=False,
                        antialias=int(size) < x.shape[-1])
    return out.clamp(-1.0, 1.0)


def require_bridgeable(saved: dict, cfg: Cfg, manifest_sha256: str, what: str) -> dict:
    """Same manifest and the same crop preparation except, possibly, the crop size. Returns the recorded preparation.

    A different size is bridged by :func:`resize_crops`. A different intensity
    mapping is not something a resize can undo, so it is refused.
    """
    require_same_manifest(saved.get("manifest_sha256"), manifest_sha256, what)
    recorded = saved.get("preprocessing")
    if recorded is None:
        raise IncompatibleArtifactError(f"{what} does not record how its crops were prepared")
    changed = [k for k in differing_keys(recorded, preprocessing_of(cfg), PREPROCESSING_KEYS) if k != "image_size"]
    if changed:
        raise IncompatibleArtifactError(f"{what} was made with a different crop preparation in {changed}; only the "
                                        "crop size may differ")
    return dict(recorded)


def named_pair(cfg: Cfg, name: str) -> tuple[int, ...]:
    for pair in check_pairs(cfg):
        if pair_name(pair) == name:
            return pair
    raise ValueError(f"unknown pair {name}; the configuration lists {[pair_name(p) for p in check_pairs(cfg)]}")


def generator_dir(cfg: Cfg, pair) -> Path:
    if not cfg.record.gen_name:
        raise ValueError("record.gen_name is empty: give the generator a name")
    return RunPaths(cfg).root / "gen" / str(cfg.record.gen_name) / f"pair_{pair_name(pair)}"


def set_dir(cfg: Cfg, pair) -> Path:
    """Folder of the named set of edits (``record.gen_set``) made with the generator of ``pair``."""
    name = str(cfg.record.gen_set)
    if not name or name == "diffusion" or "/" in name:
        raise ValueError("record.gen_set must be a plain name other than 'diffusion'")
    return generator_dir(cfg, pair) / name


def outer_training_rows(cfg: Cfg, manifest: pd.DataFrame, pair) -> pd.DataFrame:
    """Development rows of ``data.joints`` outside ``pair``. Raises if anything of the pair, or of test, slips in."""
    rows = development_rows(cfg, manifest, cfg.data.joints)
    train_idx, _ = split_for_pair(rows, pair, cfg.data.joints, cfg.data.joints)
    train = rows.iloc[train_idx].reset_index(drop=True)
    if train["fold"].isin([int(f) for f in pair]).any() or (train["split"] == "test").any():
        raise LeakageError("a row of the held-out pair or of the test split is among the generator's training rows")
    return train


# --------------------------------------------------------------------------- training


def generator_sampling(cfg: Cfg, labels: np.ndarray) -> tuple[torch.Tensor | None, dict]:
    """Per-crop sampling weights for generator training, and a record of the grade shares they imply.

    ``sqrt_inverse_frequency`` gives a crop the weight ``1 / sqrt(n)``, where ``n``
    is the number of training crops of its grade. A grade's share of the crops
    drawn is then proportional to ``sqrt(n)`` instead of ``n`` (a batch still
    mixes grades). ``inverse_frequency`` gives the weight ``1 / n``: every grade
    is drawn equally often. Only the labels of the generator's own training crops are used.
    """
    counts = np.bincount(labels, minlength=NUM_GRADES).astype(np.float64)
    kind = str(cfg.record.gen_sampling)
    if kind == "uniform":
        shares = counts / counts.sum()
        return None, {"sampling": "uniform", "training_grade_counts": [int(c) for c in counts],
                      "expected_grade_shares": [round(float(v), 5) for v in shares]}
    per_grade = np.zeros(NUM_GRADES)
    if kind == "inverse_frequency":
        # Sampling power 1 (added 2026-12-03): a crop's weight is 1 / n, so every grade that has crops is drawn
        # equally often. The strongest rare-grade sampling of the proposal's tuning grid.
        per_grade[counts > 0] = 1.0 / counts[counts > 0]
        note = ("a crop's weight is 1 / (training crops of its grade): every grade is drawn equally often; a "
                "hypothesis for learning rare grades better, not a tested gain")
    else:
        per_grade[counts > 0] = 1.0 / np.sqrt(counts[counts > 0])
        note = ("a crop's weight is 1 / sqrt(training crops of its grade); a hypothesis for "
                "learning rare grades better, not a tested gain")
    shares = counts * per_grade
    shares = shares / shares.sum()
    weights = torch.tensor(per_grade[labels], dtype=torch.float32)
    return weights, {"sampling": kind, "training_grade_counts": [int(c) for c in counts],
                     "expected_grade_shares": [round(float(v), 5) for v in shares],
                     "sampling_note": note}


def train_fold_denoiser(cfg: Cfg, device: torch.device, pair, resume: bool = False) -> dict:
    """Train the denoiser on the development crops outside ``pair``. The pair itself is not loaded."""
    paths = RunPaths(cfg)
    manifest, _ = paths.load_manifest_and_digest()
    target = generator_dir(cfg, pair) / "diffusion"
    if (target / "summary.json").exists() and not resume:
        raise FileExistsError(f"{target} already holds a trained generator; generators are never overwritten "
                              "(use --resume to continue it, or another record.gen_name)")
    rows = outer_training_rows(cfg, manifest, pair)
    train = load_rows(cfg, rows)
    # The loss curve is drawn on a fixed sample of the training crops (fixed noise), not on held-out crops.
    monitor = train.subset(np.arange(len(train)) < min(512, len(train)))
    weights, sampling = generator_sampling(cfg, train.y.numpy())
    extra = {"held_out_folds": [int(f) for f in pair], "training_folds": sorted(int(f) for f in rows["fold"].unique()),
             "generator_name": str(cfg.record.gen_name), **sampling,
             "monitor_note": "val_loss_ema is measured on a fixed sample of 512 TRAINING crops; no held-out crop is read"}
    return train_diffusion(cfg, device, resume=resume, train=train, val=monitor,
                           out_dir=generator_dir(cfg, pair) / "diffusion", extra=extra, sample_weights=weights)


def load_fold_denoiser(cfg: Cfg, device: torch.device, pair, manifest_sha256: str):
    """The denoiser of ``pair`` (averaged weights), refused unless it was trained under this manifest without the pair."""
    checkpoint = generator_dir(cfg, pair) / "diffusion" / "checkpoint.pt"
    saved = torch.load(checkpoint, map_location="cpu")
    require_compatible(saved, cfg, manifest_sha256, f"the denoiser checkpoint {checkpoint}")
    if saved.get("held_out_folds") != [int(f) for f in pair]:
        raise LeakageError(f"{checkpoint} was trained with held-out folds {saved.get('held_out_folds')}, not "
                           f"{[int(f) for f in pair]}: it may have seen the participants this pair is scored on")
    d = _wrap(saved["diffusion_cfg"])
    model = build_denoiser(d)
    model.load_state_dict(saved["ema"])
    schedule = Schedule(int(d.timesteps), str(d.schedule)).to(device)
    return model.to(device).eval(), schedule, {"step": int(saved["step"]), "checkpoint_sha256": _sha(checkpoint),
                                               "held_out_folds": saved["held_out_folds"],
                                               "training_folds": saved["training_folds"]}


# --------------------------------------------------------------------------- the frozen judge


def load_judge(cfg: Cfg, device: torch.device, pair, manifest_sha256: str):
    """The frozen classifier used to filter edits: a finished ``cv-run`` fit that held out the same pair.

    Returns a function crops -> grade probabilities, and a record of what was loaded.
    """
    record = cfg.record
    folder = (RunPaths(cfg).root / "cv" / str(record.judge_recipe) / f"seed{int(record.judge_seed)}"
              / f"pair_{pair_name(pair)}")
    if not (folder / "summary.json").exists():
        raise FileNotFoundError(f"judge fit not found: {folder}")
    fit = read_json(folder / "summary.json")
    if fit["manifest_sha256"] != manifest_sha256:
        raise LeakageError(f"the judge {folder} was trained under another manifest")
    if fit["held_out_folds"] != [int(f) for f in pair]:
        raise LeakageError(f"the judge {folder} did not hold out pair {pair_name(pair)}")
    judge_size = int(require_bridgeable(fit, cfg, manifest_sha256, f"the judge {folder}")["image_size"])
    if fit["final_weights_sha256"] is None or _sha(folder / "final.pt") != fit["final_weights_sha256"]:
        raise ValueError(f"{folder / 'final.pt'} is missing or changed after its fit wrote it")
    saved = torch.load(folder / "final.pt", map_location="cpu")
    ordinal = saved["record_cfg"]["loss"] == "corn"
    outputs = NUM_GRADES - 1 if ordinal else NUM_GRADES
    if saved["model"]["arch"] == "small":
        model = Classifier(int(saved["model"]["width"]), num_classes=outputs)
    else:
        model = ImageNetClassifier(outputs, arch=saved["model"]["arch"])
    model.load_state_dict(saved["state"])
    model = model.to(device).eval()

    def probabilities(x: torch.Tensor) -> torch.Tensor:
        """Grade probabilities of crops of any size: they are first brought to the size the judge was trained on."""
        logits = predict_logits(model, resize_crops(x, judge_size), device)
        return corn_probabilities(logits) if ordinal else F.softmax(logits, dim=1)

    return probabilities, {"recipe": str(record.judge_recipe), "seed": int(record.judge_seed), "ordinal": ordinal,
                           "image_size": judge_size, "crops_are_brought_to_that_size_by": BRIDGE,
                           "decoding": "ordinal median (thresholds with P(grade > k) > 0.5)" if ordinal
                           else "most probable grade",
                           "weights_sha256": fit["final_weights_sha256"], "held_out_folds": fit["held_out_folds"],
                           "development_macro_f1_of_this_fit": {k: v["macro_f1"] for k, v in fit["held_out"].items()},
                           "recall_per_grade_of_this_fit": next(iter(fit["held_out"].values()))["recall_per_grade"]}


# --------------------------------------------------------------------------- editing and the proxy checks


def distance_to_other_training_crops(outputs: torch.Tensor, train: torch.Tensor, own: np.ndarray,
                                     batch: int = 256) -> np.ndarray:
    """Root-mean-square pixel distance from each output to the nearest training crop that is not its own source."""
    reference = _small(train).flatten(1)
    queries = _small(outputs).flatten(1)
    nearest = np.empty(len(queries), np.float32)
    for start in range(0, len(queries), batch):
        distances = torch.cdist(queries[start:start + batch], reference) / reference.shape[1] ** 0.5
        rows = torch.arange(distances.shape[0])
        distances[rows, torch.from_numpy(own[start:start + batch])] = float("inf")
        nearest[start:start + batch] = distances.min(dim=1).values.numpy()
    return nearest


def make_fold_synthetic(cfg: Cfg, device: torch.device, pair) -> dict:
    """Edit sources from outside ``pair`` with the pair's own generator and record the proxy checks for every edit."""
    record = cfg.record
    paths = RunPaths(cfg)
    manifest, digest = paths.load_manifest_and_digest()
    out_dir = set_dir(cfg, pair)
    if (out_dir / "summary.json").exists():
        raise FileExistsError(f"{out_dir} already holds a synthetic set; sets are never overwritten "
                              "(use another record.gen_set)")
    rows = outer_training_rows(cfg, manifest, pair)
    train = load_rows(cfg, rows)
    model, schedule, generator_info = load_fold_denoiser(cfg, device, pair, digest)
    settings = default_settings(cfg)
    size = int(cfg.data.image_size)
    band = band_mask(size, cfg.edit)
    editor = Editor("diffusion", model, schedule, device, settings, band, int(cfg.edit.batch_size))
    per_target = {int(g): int(record.gen_candidates) for g in record.dose_grades}
    plan = plan_edits(rows, [list(t) for t in cfg.augment.transitions], per_target, int(record.gen_seed))
    position = {name: i for i, name in enumerate(rows["file"])}
    own = np.asarray([position[f] for f in plan["source_file"]])
    sources = train.x[own]
    targets = torch.tensor(plan["target_grade"].to_numpy())
    outputs = editor(sources, torch.tensor(plan["source_grade"].to_numpy()), targets, [int(s) for s in plan["seed"]])

    judge, judge_info = load_judge(cfg, device, pair, digest)
    judged = judge(outputs)
    judged_sources = judge(sources)
    similarity = region_similarity(sources, outputs, band)
    to_source = ((_small(outputs) - _small(sources)).flatten(1).pow(2).mean(1).sqrt()).numpy()
    to_other = distance_to_other_training_crops(outputs, train.x, own)
    # The judge's grade uses the judge's own decoding rule (the ordinal median for an ordinal classifier).
    plan = plan.assign(
        index=np.arange(len(plan)), source_fold=rows["fold"].to_numpy()[own],
        judge_grade=grades_from_probabilities(judged, ordinal=judge_info["ordinal"]).numpy(),
        judge_p_requested=judged[torch.arange(len(plan)), targets].numpy(),
        judge_grade_of_source=grades_from_probabilities(judged_sources, ordinal=judge_info["ordinal"]).numpy(),
        **{f"judge_p{g}": np.round(judged[:, g].numpy().astype(np.float64), 6) for g in range(NUM_GRADES)},
        outside_band_ssim=similarity["outside_ssim"].numpy(), inside_band_change=similarity["inside_change"].numpy(),
        distance_to_own_source=to_source, distance_to_nearest_other_training_crop=to_other)
    plan["check_judge_agrees"] = plan["judge_grade"] == plan["target_grade"]
    # An edit whose unedited source the judge already grades as the target shows no effect of the edit.
    plan["check_source_not_already_target"] = plan["judge_grade_of_source"] != plan["target_grade"]
    plan["check_outside_band_kept"] = plan["outside_band_ssim"] >= float(record.min_outside_ssim)
    plan["check_nearer_to_own_source"] = plan["distance_to_own_source"] < plan["distance_to_nearest_other_training_crop"]
    plan["accepted"] = (plan["check_judge_agrees"] & plan["check_source_not_already_target"]
                        & plan["check_outside_band_kept"] & plan["check_nearer_to_own_source"])
    plan["judge_agrees_with_source_label"] = plan["judge_grade_of_source"] == plan["source_grade"]
    if plan["source_fold"].isin([int(f) for f in pair]).any():
        raise LeakageError("a source crop comes from the held-out pair")

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "images.npy", outputs.numpy().astype(np.float16))
    plan.to_csv(out_dir / "metadata.csv", index=False, lineterminator="\n")
    for label, mask in (("accepted", plan["accepted"].to_numpy()), ("rejected", ~plan["accepted"].to_numpy())):
        for grade in sorted(per_target):
            chosen = np.flatnonzero(mask & (plan["target_grade"].to_numpy() == grade))[:8]
            if len(chosen):
                save_grid(out_dir / f"grid_{label}_requested_KL{grade}_source_then_edit.png",
                          [sources[chosen], outputs[chosen]])
    by_grade = {}
    for grade in sorted(per_target):
        of_grade = plan[plan["target_grade"] == grade]
        by_grade[str(grade)] = {
            "candidates": int(len(of_grade)), "accepted": int(of_grade["accepted"].sum()),
            "judge_agrees": int(of_grade["check_judge_agrees"].sum()),
            "source_already_judged_as_the_requested_grade": int((~of_grade["check_source_not_already_target"]).sum()),
            "judge_disagrees_with_the_label_of_the_source": int((~of_grade["judge_agrees_with_source_label"]).sum()),
            "by_source_grade": {str(int(g)): {"candidates": int(len(rows_g)), "accepted": int(rows_g["accepted"].sum())}
                                for g, rows_g in of_grade.groupby("source_grade")},
            "outside_band_kept": int(of_grade["check_outside_band_kept"].sum()),
            "nearer_to_own_source": int(of_grade["check_nearer_to_own_source"].sum()),
            "judge_grade_counts_of_the_edits": [int(c) for c in np.bincount(of_grade["judge_grade"], minlength=NUM_GRADES)],
            "judge_grade_counts_of_their_sources": [int(c) for c in np.bincount(of_grade["judge_grade_of_source"],
                                                                                 minlength=NUM_GRADES)],
            "median_outside_band_ssim": float(of_grade["outside_band_ssim"].median()),
            "median_inside_band_change": float(of_grade["inside_band_change"].median()),
            "distinct_sources_among_accepted": int(of_grade.loc[of_grade["accepted"], "source_file"].nunique())}
    summary = {"note": PROXY_NOTE, "generator": generator_info, "generator_name": str(record.gen_name),
               "set_name": str(record.gen_set),
               "held_out_folds": [int(f) for f in pair], "source_folds": sorted(int(f) for f in rows["fold"].unique()),
               "settings": settings, "transitions": [list(t) for t in cfg.augment.transitions],
               "judge": judge_info, "min_outside_band_ssim": float(record.min_outside_ssim),
               "candidates": int(len(plan)), "accepted": int(plan["accepted"].sum()), "by_requested_grade": by_grade,
               "images_sha256": _sha(out_dir / "images.npy"), "metadata_sha256": _sha(out_dir / "metadata.csv"),
               **stamp(cfg, digest)}
    write_json(out_dir / "summary.json", summary)
    return summary


def fold_synthetic_summary(cfg: Cfg, manifest_sha256: str, pair) -> dict:
    """The record of ``pair``'s synthetic set, refused unless it may serve a fit that is scored on ``pair``.

    Same manifest, the generator held out exactly this pair, and the crop
    preparation differs from the caller's in size at most.
    """
    directory = set_dir(cfg, pair)
    summary = read_json(directory / "summary.json")
    require_bridgeable(summary, cfg, manifest_sha256, f"the synthetic set {directory}")
    if summary["held_out_folds"] != [int(f) for f in pair]:
        raise LeakageError(f"{directory} was made by a generator with held-out folds {summary['held_out_folds']}")
    return summary


def load_fold_synthetic(cfg: Cfg, manifest: pd.DataFrame, manifest_sha256: str, pair,
                        training_files: set) -> tuple[torch.Tensor, pd.DataFrame, dict]:
    """The edits of ``pair``'s generator AT THE GENERATOR'S SIZE, after checking that they may be used for this pair.

    Refused unless: made under this manifest with the same intensity mapping;
    by the generator that held out exactly this pair; unchanged since written;
    every source is one of the classifier's own real training crops (so no
    source from the held-out pair or from test). The caller brings the crops
    to its own size with :func:`resize_crops`.
    """
    directory = set_dir(cfg, pair)
    summary = fold_synthetic_summary(cfg, manifest_sha256, pair)
    if _sha(directory / "images.npy") != summary["images_sha256"] or \
            _sha(directory / "metadata.csv") != summary["metadata_sha256"]:
        raise ValueError(f"{directory} changed after it was written")
    meta = pd.read_csv(directory / "metadata.csv")
    if not set(meta["source_file"]) <= set(training_files):
        raise LeakageError(f"{directory} contains edits whose source is not a training crop of this fit")
    split_of = manifest.drop_duplicates("file").set_index("file")["split"]
    if (meta["source_file"].map(split_of) == "test").any():
        raise LeakageError(f"{directory} contains edits of test crops")
    images = torch.from_numpy(np.load(directory / "images.npy").astype(np.float32))
    if images.shape[0] != len(meta):
        raise RuntimeError("synthetic images and their metadata have different lengths")
    return images, meta, summary
