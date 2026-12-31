"""Development cross-validation over pairs of the manifest's folds, for choosing a classifier recipe.

What this is for. The main pipeline trains on one fixed train split and picks
a checkpoint on one small validation fold (six crops of each severe grade for
``dip2``). Here the same participants are used differently: the development
folds are grouped in pairs, each pair is held out once, a recipe is trained on
the other pairs and scored on the pair it did not see. Every development crop
is then scored exactly once, by a model that never saw its participant.

Rules that the code enforces:

* A fold of ``split.test_folds`` can never be listed, and ``data.load_rows``
  still refuses test rows. The test split plays no part here.
* Training and scoring rows of a fit never share a participant group.
* A recipe has a fixed number of steps, and the weights that are scored are
  those after the last step. The held-out pair never chooses a checkpoint.
* Labels are the baseline (v00) grades, as everywhere else in this package.
  The later (v06) grade is carried through for audit tables only.
* A finished fit is never overwritten. Running the same recipe, seed and pair
  again with identical settings is skipped; with any changed setting it is
  refused, so a changed recipe needs a new name and every attempt stays on disk.
* Predictions are only combined if they were made under the current manifest
  and each scored crop is the crop the manifest describes (same participant,
  group, joint, fold and baseline grade).

What the numbers mean. They are development results: they are compared with
each other to choose a recipe, so the chosen recipe's score is optimistic.
They are not test results. Every file written here says so.
"""

from __future__ import annotations

import hashlib
import json
import os
import socket
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml

from .config import Cfg, _wrap, to_plain
from .data import conventional_augment, load_rows
from .diffusion import EMA
from .layout import RunPaths
from .metrics import classification_metrics, cluster_bootstrap, percentile_interval
from .models import NUM_GRADES, Classifier
from .provenance import LeakageError, stamp
from .resnet import ImageNetClassifier, load_imagenet_state
from .splits import require_folds
from .train import predict_logits
from .utils import Budget, autocast, count_parameters, lr_at, read_json, seed_everything, write_json

DEVELOPMENT_NOTE = ("Development result: scored on held-out fold pairs of the development participants and used to "
                    "choose a recipe. It is not a test result and not a confirmatory estimate. Labels are the "
                    "provisional baseline (v00) grades.")
CHECKPOINT_RULE = "weights after the last optimizer step; the held-out pair never chooses a checkpoint"
CHECKPOINT_RULE_EMA = ("moving average of the weights as it stands after the last optimizer step; the held-out pair "
                       "never chooses a checkpoint")
DIP = ("dip2", "dip3", "dip4", "dip5")
# What makes a scored crop the crop the manifest describes.
IDENTITY = ("file", "pid", "group_id", "joint", "fold", "kl_v00")


def pair_name(pair) -> str:
    return "-".join(str(int(f)) for f in pair)


def scope_name(joints) -> str:
    """How a set of scored joints is called in every table, so pooled DIP and dip2 numbers cannot be mixed up."""
    joints = sorted(set(joints))
    if joints == sorted(DIP):
        return "pooled DIP (dip2-dip5)"
    return "+".join(joints)


# --------------------------------------------------------------------------- folds


def check_pairs(cfg: Cfg) -> list[tuple[int, ...]]:
    """The fold pairs of the configuration, after refusing any that touch a test fold or repeat a fold."""
    pairs = [tuple(int(f) for f in pair) for pair in cfg.record.pairs]
    listed = [f for pair in pairs for f in pair]
    test = {int(f) for f in cfg.split.test_folds}
    if set(listed) & test:
        raise LeakageError(f"record.pairs lists test folds {sorted(set(listed) & test)}; they are never used here")
    if len(listed) != len(set(listed)):
        raise ValueError("a fold appears in more than one pair")
    if len(pairs) < 2:
        raise ValueError("at least two pairs are needed: one to hold out, one to train on")
    return pairs


def development_rows(cfg: Cfg, manifest: pd.DataFrame, joints) -> pd.DataFrame:
    """Usable rows of ``joints`` whose fold is listed in ``record.pairs``. Never a test row.

    Every fit, rescoring and per-pair generator takes its rows from here. An
    imported fixed split has no folds, so it is refused here, before a row is selected.
    """
    require_folds(manifest, "Cross-validation over fold pairs")
    folds = [f for pair in check_pairs(cfg) for f in pair]
    keep = manifest["usable"] & manifest["joint"].isin(list(joints)) & manifest["fold"].isin(folds)
    rows = manifest[keep].reset_index(drop=True)
    if (rows["split"] == "test").any():
        raise LeakageError("a development fold holds rows that the manifest marks as test")
    if rows["kl_v00"].isna().any():
        raise ValueError("a usable development row has no baseline grade")
    return rows


def split_for_pair(rows: pd.DataFrame, pair, train_joints, eval_joints) -> tuple[np.ndarray, np.ndarray]:
    """Row positions to train on and to score when ``pair`` is held out.

    Raises ``LeakageError`` if a participant, a group of participants the audit
    tied together, or an identical image (same decoded pixels) has rows on both
    sides. The audit screens identical images between train, validation and
    test; the fold pairs used here cut the participants differently, so the
    screen is repeated for every pair.
    """
    held = rows["fold"].isin([int(f) for f in pair]).to_numpy()
    train = ~held & rows["joint"].isin(list(train_joints)).to_numpy()
    score = held & rows["joint"].isin(list(eval_joints)).to_numpy()
    for column in ("group_id", "pid", "pixel_sha256"):
        shared = set(rows.loc[train, column].dropna()) & set(rows.loc[score, column].dropna())
        if shared:
            raise LeakageError(f"{len(shared)} value(s) of {column} are on both the training and the held-out side")
    if not train.any() or not score.any():
        raise ValueError(f"holding out pair {pair_name(pair)} leaves nothing to train on or nothing to score")
    return np.flatnonzero(train), np.flatnonzero(score)


def sampling_pool(labels: np.ndarray, multipliers: dict) -> np.ndarray:
    """Positions a batch is drawn from: every crop once, plus ``m - 1`` further copies for a grade with multiplier ``m``."""
    pool = [np.arange(len(labels))]
    for grade, multiplier in sorted((int(g), int(m)) for g, m in dict(multipliers).items()):
        if multiplier < 1:
            raise ValueError("a sampling multiplier must be at least 1")
        pool += [np.flatnonzero(labels == grade)] * (multiplier - 1)
    return np.concatenate(pool)


def added_per_grade(labels: np.ndarray, dose: float, grades) -> dict[int, int]:
    """How many crops an augmentation arm adds for each grade: ``dose`` times that grade's real training count."""
    return {int(g): int(round(float(dose) * int((labels == int(g)).sum()))) for g in grades}


def build_arm(cfg: Cfg, manifest: pd.DataFrame, manifest_sha256: str, train_rows: pd.DataFrame, x: torch.Tensor,
              y: torch.Tensor, pool: np.ndarray, pair, seed: int) -> tuple[torch.Tensor, torch.Tensor, np.ndarray, dict]:
    """Training crops and sampling pool of an augmentation arm (``record.arm``).

    ``oversample`` adds ``n`` further copies of real crops of each dosed grade,
    drawn with replacement by a seeded generator. ``synthetic`` adds the first
    ``n`` accepted edits that were requested as that grade, from the generator
    that held out this same pair. ``oversample_lowres`` adds the same real
    crops as ``oversample`` (the same draws), but each is loaded at the
    generator's crop size and brought back by the same resize as the edits:
    a control for what the lower resolution of generated crops does by itself.
    All three add the same ``n`` per grade, so their pools have identical
    grade counts. The label of an edit is the grade that was requested; it is
    not verified.

    The classifier keeps its own crop size in every arm. Edits and control
    crops are brought to it by ``foldgen.resize_crops``.
    """
    record = cfg.record
    labels = y.numpy()
    wanted = added_per_grade(labels, float(record.dose), record.dose_grades)
    info = {"arm": str(record.arm), "dose": float(record.dose),
            "added_per_grade": {str(g): n for g, n in sorted(wanted.items())}}
    from .foldgen import BRIDGE, fold_synthetic_summary, load_fold_synthetic, resize_crops   # avoids a circular import

    size, n_real = int(cfg.data.image_size), int(y.shape[0])
    if record.arm in ("oversample", "oversample_lowres"):
        rng = np.random.default_rng(int(seed) * 7919 + 17 + 1000 * int(pair[0]))
        extra = [rng.choice(np.flatnonzero(labels == g), n, replace=True) for g, n in sorted(wanted.items()) if n > 0]
        drawn = np.concatenate(extra) if extra else np.zeros(0, int)
        if record.arm == "oversample":
            return x, y, np.concatenate([pool, drawn]), info
        # The same draws, each crop loaded at the generator's size and brought back by the same bridge as the edits.
        made = fold_synthetic_summary(cfg, manifest_sha256, pair)
        low = _wrap(to_plain(cfg))
        low.data.image_size = int(made["preprocessing"]["image_size"])
        positions, inverse = np.unique(drawn, return_inverse=True)
        lowres = load_rows(low, train_rows.iloc[positions].reset_index(drop=True)).x
        added = resize_crops(lowres, size)[inverse]
        x, y = torch.cat([x, added]), torch.cat([y, y[torch.from_numpy(drawn)]])
        info.update({"control_crops": int(len(drawn)), "generator_name": made["generator_name"],
                     "loaded_at_image_size": int(low.data.image_size), "trained_at_image_size": size,
                     "size_bridge": BRIDGE,
                     "note": "the same real crops that the oversample arm adds, at the generator's resolution"})
        return x, y, np.concatenate([pool, n_real + np.arange(len(drawn))]), info

    images, meta, made = load_fold_synthetic(cfg, manifest, manifest_sha256, pair, set(train_rows["file"]))
    requested, accepted = meta["target_grade"].to_numpy(), meta["accepted"].to_numpy().astype(bool)
    chosen = []
    for grade, n in sorted(wanted.items()):
        members = np.flatnonzero((requested == grade) & accepted)
        if len(members) < n:
            raise ValueError(f"only {len(members)} accepted edits were requested as grade {grade}; this arm needs {n}")
        chosen.append(members[:n])
    chosen = np.concatenate(chosen) if chosen else np.zeros(0, int)
    x = torch.cat([x, resize_crops(images[chosen], size)])
    y = torch.cat([y, torch.tensor(requested[chosen], dtype=torch.long)])
    info.update({"synthetic_crops": int(len(chosen)), "generator_name": made["generator_name"],
                 "set_name": made["set_name"], "transitions": made["transitions"],
                 "generated_at_image_size": int(made["preprocessing"]["image_size"]), "trained_at_image_size": size,
                 "size_bridge": BRIDGE,
                 "generator_checkpoint_sha256": made["generator"]["checkpoint_sha256"],
                 "generator_held_out_folds": made["held_out_folds"],
                 "judge_weights_sha256": made["judge"]["weights_sha256"], "set_images_sha256": made["images_sha256"],
                 "distinct_sources": int(meta.iloc[chosen]["source_file"].nunique()),
                 "label_note": "the requested grade is used as the label of an edit; it is not a verified grade"})
    return x, y, np.concatenate([pool, n_real + np.arange(len(chosen))]), info


# --------------------------------------------------------------------------- losses


def class_weights(labels: np.ndarray, n_classes: int = NUM_GRADES) -> np.ndarray:
    """Inverse square root of each grade's frequency, scaled so that the grades that occur average 1."""
    counts = np.bincount(labels, minlength=n_classes).astype(np.float64)
    weights = np.zeros(n_classes)
    present = counts > 0
    weights[present] = 1.0 / np.sqrt(counts[present])
    weights[present] /= weights[present].mean()
    return weights


def focal_loss(logits: torch.Tensor, target: torch.Tensor, gamma: float, alpha: torch.Tensor) -> torch.Tensor:
    """Focal loss: cross-entropy times ``alpha[grade] * (1 - p_true) ** gamma``, averaged over the batch."""
    log_p = F.log_softmax(logits, dim=1).gather(1, target[:, None]).squeeze(1)
    return (-alpha[target] * (1.0 - log_p.exp()).pow(gamma) * log_p).mean()


def corn_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Ordinal loss of Shi, Cao and Raschka (CORN). Output ``k`` answers "is the grade above k, given it is at least k?".

    So output ``k`` is trained only on the crops whose grade is at least ``k``.
    """
    total = logits.new_zeros(())
    count = 0
    for k in range(logits.shape[1]):
        subset = target >= k
        if subset.any():
            total = total + F.binary_cross_entropy_with_logits(logits[subset, k], (target[subset] > k).float(),
                                                               reduction="sum")
            count += int(subset.sum())
    return total / max(1, count)


def corn_probabilities(logits: torch.Tensor) -> torch.Tensor:
    """(N, K-1) ordinal outputs -> (N, K) grade probabilities that are never negative and sum to 1."""
    above = torch.cumprod(torch.sigmoid(logits), dim=1)                  # P(grade > k)
    ones, zeros = torch.ones_like(above[:, :1]), torch.zeros_like(above[:, :1])
    return torch.cat([ones, above], dim=1) - torch.cat([above, zeros], dim=1)


def corn_predict(logits: torch.Tensor) -> torch.Tensor:
    """The grade is the number of thresholds that are more likely passed than not."""
    return (torch.cumprod(torch.sigmoid(logits), dim=1) > 0.5).sum(dim=1)


def grades_from_probabilities(probabilities, ordinal: bool):
    """A recipe's own decoding rule, applied to grade probabilities that were averaged (over mirrors or seeds).

    Five-way recipes take the most probable grade. Ordinal (CORN) recipes take
    the number of thresholds ``k`` with ``P(grade > k) > 0.5``, the same rule
    ``corn_predict`` applies to a single output, so averaging does not quietly
    swap the decoding rule. Works on a torch tensor or a NumPy array.
    """
    if not ordinal:
        return probabilities.argmax(1)
    if isinstance(probabilities, torch.Tensor):
        above = probabilities.flip(1).cumsum(1).flip(1)[:, 1:]
    else:
        above = np.cumsum(probabilities[:, ::-1], axis=1)[:, ::-1][:, 1:]
    return (above > 0.5).sum(1)


def make_loss(record: Cfg, train_labels: np.ndarray, device: torch.device):
    """(loss function, number of network outputs, logits -> probabilities, logits -> grade, what was used)."""
    kind = str(record.loss)
    if kind == "corn":
        return corn_loss, NUM_GRADES - 1, corn_probabilities, corn_predict, {"loss": "corn"}

    def probabilities(logits):
        return F.softmax(logits, dim=1)

    def predict(logits):
        return logits.argmax(dim=1)

    if kind == "ce":
        smoothing = float(record.label_smoothing)
        return (lambda logits, target: F.cross_entropy(logits, target, label_smoothing=smoothing),
                NUM_GRADES, probabilities, predict, {"loss": "ce", "label_smoothing": smoothing})
    if kind == "weighted_ce":
        weights = class_weights(train_labels)
        tensor = torch.tensor(weights, dtype=torch.float32, device=device)
        return (lambda logits, target: F.cross_entropy(logits, target, weight=tensor),
                NUM_GRADES, probabilities, predict,
                {"loss": "weighted_ce", "class_weights": [float(w) for w in weights],
                 "rule": "inverse square root of the training frequency, mean 1"})
    if kind == "focal":
        alpha = torch.tensor([float(a) for a in record.focal_alpha], dtype=torch.float32, device=device)
        gamma = float(record.focal_gamma)
        if alpha.numel() != NUM_GRADES:
            raise ValueError("record.focal_alpha needs one value per grade")
        return (lambda logits, target: focal_loss(logits, target, gamma, alpha),
                NUM_GRADES, probabilities, predict,
                {"loss": "focal", "gamma": gamma, "alpha": [float(a) for a in alpha.cpu()]})
    raise ValueError(f"unknown loss: {kind}")


# --------------------------------------------------------------------------- one fit


def build_model(cfg: Cfg, outputs: int) -> tuple[torch.nn.Module, dict]:
    """The network of the recipe and a record of how it was initialised."""
    record = cfg.record
    if record.arch == "small":
        return (Classifier(int(cfg.classifier.width), num_classes=outputs),
                {"arch": "small", "width": int(cfg.classifier.width), "initialisation": "random"})
    arch = str(record.arch)
    if not record.pretrained:
        return ImageNetClassifier(outputs, arch=arch), {"arch": arch, "initialisation": "random (torchvision's scheme)"}
    state, digest = load_imagenet_state(record.weights_path, record.weights_sha256)
    return ImageNetClassifier(outputs, state, arch=arch), {
        "arch": arch, "initialisation": "ImageNet-1k weights, new head",
        "weights_file": str(record.weights_path), "weights_sha256": digest,
        "weights_source": str(record.weights_source),
        "input_mapping": "[-1, 1] -> [0, 1], channel repeated three times, ImageNet mean and standard deviation"}


def fit_fixed(cfg: Cfg, device: torch.device, x: torch.Tensor, y: torch.Tensor, pool: np.ndarray,
              held_x: torch.Tensor, held_y: np.ndarray, *, seed: int, loss_labels: np.ndarray | None = None) -> dict:
    """Train one fresh network for ``record.steps`` steps and return it with the weights of the last step.

    ``pool`` lists the training positions a batch is drawn from, with repeats
    for grades that are sampled more often. The held-out crops are scored every
    ``record.eval_every`` steps to draw a curve; nothing is selected from it.

    ``loss_labels`` are the labels that class weights are computed from
    (weighted cross-entropy only): the REAL training labels of the fit. An
    augmentation arm adds repeats or edits to what is drawn, but its loss
    weights stay those of the real arm, so matched arms differ only in the
    crops they draw. Without it the labels in ``y`` are used.
    """
    record = cfg.record
    seed_everything(seed)
    reference = y.numpy() if loss_labels is None else np.asarray(loss_labels)
    loss_fn, outputs, to_probabilities, to_grade, loss_info = make_loss(record, reference, device)
    loss_info["class_weight_source"] = ("real training labels of this fit; identical in every arm"
                                        if loss_labels is not None else "the labels passed for training")
    loss_info["class_weight_label_counts"] = [int(c) for c in np.bincount(reference, minlength=NUM_GRADES)]
    model, model_info = build_model(cfg, outputs)
    model = model.to(device)
    if record.arch != "small":
        model = model.to(memory_format=torch.channels_last)      # the layout ImageNetClassifier.prepare() hands it
    average = EMA(model, float(record.ema_decay)) if float(record.ema_decay) > 0 else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(record.lr), weight_decay=float(record.weight_decay))
    sampler = torch.Generator().manual_seed(seed)
    x, y = x.to(device), y.to(device)
    pool_t = torch.from_numpy(pool).to(device)
    held_x = held_x.to(device)
    steps, batch = int(record.steps), int(record.batch_size)
    budget = Budget(None)
    history, running, logits = [], [], None
    for step in range(steps):
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step, float(record.lr), int(record.warmup_steps), steps)
        pick = pool_t[torch.randint(len(pool_t), (batch,), generator=sampler).to(device)]
        xb, yb = x[pick], y[pick]
        if record.augment:
            xb = conventional_augment(xb, cfg.classifier, sampler)
        model.train()
        with autocast(device):
            loss = loss_fn(model(xb).float(), yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if average is not None:
            average.update(model)
        running.append(float(loss.detach()))
        if not np.isfinite(running[-1]):
            raise FloatingPointError(f"the training loss became non-finite at step {step + 1}")
        if (step + 1) % int(record.eval_every) == 0 or step + 1 == steps:
            logits = predict_logits(model, held_x, device)
            metrics = classification_metrics(held_y, to_grade(logits).numpy())
            history.append({"step": step + 1, "train_loss": float(np.mean(running)),
                            "held_out_macro_f1": metrics["macro_f1"], "held_out_accuracy": metrics["accuracy"]})
            running = []
    if average is not None:
        # The curve above follows the raw weights. What is kept and scored is the average after the last step.
        model.load_state_dict(average.shadow)
        logits = predict_logits(model, held_x, device)
    probabilities, predictions = to_probabilities(logits), to_grade(logits)
    if record.tta_hflip:
        mirrored = to_probabilities(predict_logits(model, held_x.flip(-1), device))
        probabilities = (probabilities + mirrored) / 2.0
        predictions = grades_from_probabilities(probabilities, ordinal=str(record.loss) == "corn")
    seconds = budget.seconds
    return {"model": model, "probabilities": probabilities.numpy(), "predictions": predictions.numpy(),
            "history": history, "seconds": seconds, "loss_info": loss_info, "model_info": model_info,
            "parameters": count_parameters(model),
            "scoring": {"weights": CHECKPOINT_RULE_EMA if average is not None else CHECKPOINT_RULE,
                        "mirror_averaging": bool(record.tta_hflip)}}


def fit_fingerprint(cfg: Cfg, manifest_sha256: str, seed: int, pair) -> str:
    """One hash of everything that defines a fit: recipe, crop preparation, augmentation, seed, pair, manifest."""
    record = {k: v for k, v in to_plain(cfg.record).items() if k != "bootstrap"}      # bootstrap only affects reports
    payload = {"record": record, "train_joints": list(cfg.data.joints),
               "preprocessing": stamp(cfg, manifest_sha256)["preprocessing"],
               "classifier_width": int(cfg.classifier.width),
               "augmentation": {k: v for k, v in to_plain(cfg.classifier).items() if k.startswith("aug_")},
               "seed": int(seed), "held_out_folds": [int(f) for f in pair],
               "test_folds": sorted(int(f) for f in cfg.split.test_folds), "manifest_sha256": str(manifest_sha256)}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def existing_fit(folder: Path, fingerprint: str) -> dict | None:
    """The summary of a finished fit in ``folder`` with these exact settings, or None if there is no finished fit.

    A finished fit with other settings raises: results are never overwritten,
    so that no attempt can disappear. An unfinished folder (no summary) is
    moved aside and the fit starts again.
    """
    if not folder.exists():
        return None
    if (folder / "summary.json").exists():
        previous = read_json(folder / "summary.json")
        if previous.get("fit_fingerprint") != fingerprint:
            raise FileExistsError(
                f"{folder} holds a finished fit made with other settings. Finished fits are never overwritten: "
                "give the changed recipe a new record.name (or use a new run directory).")
        return previous
    folder.rename(folder.with_name(f"{folder.name}.unfinished_{time.strftime('%Y%m%dT%H%M%S')}"))
    return None


def _counts(labels) -> list[int]:
    return [int(c) for c in np.bincount(np.asarray(labels, int), minlength=NUM_GRADES)]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_recipe(cfg: Cfg, device: torch.device, only_pairs: list[str] | None = None) -> dict:
    """Train and score the recipe of ``cfg.record`` with seed ``cfg.seed`` on every fold pair (or the named ones)."""
    record = cfg.record
    if not record.name:
        raise ValueError("record.name is empty: give the recipe a name")
    paths = RunPaths(cfg)
    manifest, digest = paths.load_manifest_and_digest()
    pairs = check_pairs(cfg)
    wanted = [p for p in pairs if only_pairs is None or pair_name(p) in only_pairs]
    if only_pairs is not None and len(wanted) != len(only_pairs):
        raise ValueError(f"unknown pair among {only_pairs}; the configuration lists {[pair_name(p) for p in pairs]}")
    train_joints = list(cfg.data.joints)
    eval_joints = list(record.eval_joints or cfg.data.joints)
    rows = development_rows(cfg, manifest, sorted(set(train_joints) | set(eval_joints)))
    seed = int(cfg.seed)
    out_root = paths.root / "cv" / str(record.name) / f"seed{seed}"
    # Before anything is trained: refuse if any wanted pair already holds a finished fit with other settings.
    finished = {pair: existing_fit(out_root / f"pair_{pair_name(pair)}", fit_fingerprint(cfg, digest, seed, pair))
                for pair in wanted}
    done = [{"pair": pair_name(pair), "skipped": "already finished with identical settings; left as it is",
             "development_macro_f1": {k: v["macro_f1"] for k, v in previous["held_out"].items()}}
            for pair, previous in finished.items() if previous is not None]
    wanted = [pair for pair in wanted if finished[pair] is None]
    if not wanted:
        return {"evaluation": DEVELOPMENT_NOTE, "recipe": str(record.name), "seed": seed, "fits": done,
                "output": str(out_root), "manifest_sha256": digest}
    loading = Budget(None)
    data = load_rows(cfg, rows)                      # refuses test rows and unusable crops by itself
    seconds_loading = loading.seconds
    labels = data.y.numpy()
    for pair in wanted:
        train_idx, score_idx = split_for_pair(data.rows, pair, train_joints, eval_joints)
        pool = sampling_pool(labels[train_idx], dict(record.sample_multipliers))
        x_train, y_train, arm = data.x[train_idx], data.y[train_idx], {"arm": "real"}
        if record.arm != "real":
            x_train, y_train, pool, arm = build_arm(cfg, manifest, digest, data.rows.iloc[train_idx], x_train,
                                                    y_train, pool, pair, seed)
        fit = fit_fixed(cfg, device, x_train, y_train, pool, data.x[score_idx], labels[score_idx], seed=seed,
                        loss_labels=labels[train_idx])
        folder = out_root / f"pair_{pair_name(pair)}"
        folder.mkdir(parents=True, exist_ok=False)       # existing_fit() made sure nothing is here
        scored = data.rows.iloc[score_idx]
        table = pd.DataFrame({
            "file": scored["file"].to_numpy(), "pid": scored["pid"].to_numpy(),
            "group_id": scored["group_id"].to_numpy(), "joint": scored["joint"].to_numpy(),
            "fold": scored["fold"].to_numpy(), "kl_v00": labels[score_idx],
            "audit_kl_v06": scored["audit_kl_v06"].to_numpy(), "pred": fit["predictions"]})
        for grade in range(NUM_GRADES):
            table[f"p{grade}"] = np.round(fit["probabilities"][:, grade].astype(np.float64), 6)
        table.to_csv(folder / "predictions.csv", index=False)
        weights_sha = None
        if record.save_weights:
            torch.save({"state": fit["model"].state_dict(), "model": fit["model_info"], "recipe": str(record.name),
                        "seed": seed, "held_out_folds": [int(f) for f in pair], "step": int(record.steps),
                        "record_cfg": to_plain(record), **stamp(cfg, digest)}, folder / "final.pt")
            weights_sha = _sha(folder / "final.pt")
        train_rows = data.rows.iloc[train_idx]
        is_dip2 = (scored["joint"] == "dip2").to_numpy()
        held_out = {scope_name(eval_joints): classification_metrics(labels[score_idx], fit["predictions"])}
        if is_dip2.any() and not is_dip2.all():
            held_out["dip2"] = classification_metrics(labels[score_idx][is_dip2], fit["predictions"][is_dip2])
        summary = {
            "evaluation": DEVELOPMENT_NOTE, "recipe": str(record.name), "seed": seed,
            "fit_fingerprint": fit_fingerprint(cfg, digest, seed, pair),
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "host": socket.gethostname(),
            "held_out_folds": [int(f) for f in pair],
            "training_folds": sorted(int(f) for f in train_rows["fold"].unique()),
            "train_joints": train_joints, "scored_joints": eval_joints,
            "train_crops": int(len(train_idx)), "train_participants": int(train_rows["pid"].nunique()),
            "train_grade_counts": _counts(labels[train_idx]),
            "sampling_pool": int(len(pool)), "pool_grade_counts": _counts(y_train.numpy()[pool]),
            "arm": arm,
            "held_out_crops": int(len(score_idx)), "held_out_participants": int(scored["pid"].nunique()),
            "held_out_grade_counts": _counts(labels[score_idx]),
            "participants_on_both_sides": 0,
            "steps": int(record.steps), "batch_size": int(record.batch_size),
            "passes_over_training_crops": round(int(record.steps) * int(record.batch_size) / len(train_idx), 2),
            "checkpoint_rule": fit["scoring"]["weights"], "mirror_averaging": fit["scoring"]["mirror_averaging"],
            "seconds_training": round(fit["seconds"], 2),
            "seconds_per_step": round(fit["seconds"] / int(record.steps), 4),
            "seconds_loading_crops_once_per_process": round(seconds_loading, 2),
            "parameters": fit["parameters"], "final_train_loss": fit["history"][-1]["train_loss"],
            "history_note": "held_out_* in history is a curve for diagnosis (raw weights, no mirror averaging); "
                            "no checkpoint is chosen from it",
            "history": fit["history"], "held_out": held_out,
            "model": fit["model_info"], "loss": fit["loss_info"],
            "record_cfg": to_plain(record), "augmentation_cfg": {k: v for k, v in to_plain(cfg.classifier).items()
                                                                 if k.startswith("aug_")},
            "manifest_sha256": digest, "preprocessing": stamp(cfg, digest)["preprocessing"],
            "code_commit": os.environ.get("HOAGEN_CODE_COMMIT", ""), "torch": torch.__version__,
            "device": torch.cuda.get_device_name(0) if device.type == "cuda" else str(device),
            "final_weights_sha256": weights_sha, "predictions_sha256": _sha(folder / "predictions.csv"),
        }
        write_json(folder / "summary.json", summary)             # written last: its presence marks a finished fit
        primary = held_out[scope_name(eval_joints)]["macro_f1"]
        # Append-only log of every finished fit of this run directory, one file per machine.
        with (paths.root / "cv" / f"attempts.{socket.gethostname()}.jsonl").open("a") as handle:
            handle.write(json.dumps({"finished_at": summary["finished_at"], "recipe": str(record.name), "seed": seed,
                                     "pair": pair_name(pair), "fit_fingerprint": summary["fit_fingerprint"],
                                     "development_macro_f1": {k: v["macro_f1"] for k, v in held_out.items()},
                                     "seconds_training": summary["seconds_training"]}) + "\n")
        print(f"[cv] {record.name} seed {seed} pair {pair_name(pair)}: development macro-F1 {primary:.4f} "
              f"({scope_name(eval_joints)}), {fit['seconds']:.0f} s", flush=True)
        done.append({"pair": pair_name(pair), "development_macro_f1": {k: v["macro_f1"] for k, v in held_out.items()},
                     "seconds_training": round(fit["seconds"], 1)})
        del fit
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return {"evaluation": DEVELOPMENT_NOTE, "recipe": str(record.name), "seed": seed, "fits": done,
            "output": str(out_root), "manifest_sha256": digest}


def rescore_with_mirror(cfg: Cfg, device: torch.device, source: str) -> dict:
    """Score the stored weights of recipe ``source`` (seed ``cfg.seed``) again with mirror averaging. Nothing is trained.

    For each fold pair the stored final weights are loaded and the held-out
    crops of that pair are scored together with their left-right mirrors. The
    result is written as recipe ``<source>+mirror``. Comparing it with
    ``source`` gives the effect of mirror averaging alone, on identical weights.

    ``cfg`` must be the configuration of ``source`` (same joints and crop
    preparation); this is checked against what each fit recorded. As a check of
    the whole path, the plain grades are recomputed and must reproduce the
    stored ones.
    """
    paths = RunPaths(cfg)
    manifest, digest = paths.load_manifest_and_digest()
    seed, name = int(cfg.seed), f"{source}+mirror"
    train_joints = list(cfg.data.joints)
    eval_joints = list(cfg.record.eval_joints or cfg.data.joints)
    rows = development_rows(cfg, manifest, sorted(set(train_joints) | set(eval_joints)))
    data, done = None, []
    for pair in check_pairs(cfg):
        origin = paths.root / "cv" / source / f"seed{seed}" / f"pair_{pair_name(pair)}"
        if not (origin / "summary.json").exists():
            raise FileNotFoundError(f"fit not found: {origin}")
        fit = read_json(origin / "summary.json")
        if fit["manifest_sha256"] != digest:
            raise LeakageError(f"{origin} was made under another manifest")
        if fit.get("mirror_averaging"):
            raise ValueError(f"{origin} was already scored with mirror averaging")
        expected = {"held_out_folds": [int(f) for f in pair], "train_joints": train_joints,
                    "scored_joints": eval_joints, "preprocessing": stamp(cfg, digest)["preprocessing"]}
        for key, value in expected.items():
            if to_plain(fit[key]) != to_plain(value):
                raise ValueError(f"{origin}: '{key}' is {fit[key]!r}, the configuration given says {value!r}")
        if fit["final_weights_sha256"] is None or _sha(origin / "final.pt") != fit["final_weights_sha256"]:
            raise ValueError(f"{origin / 'final.pt'} is missing or changed after its fit wrote it")
        fingerprint = hashlib.sha256(json.dumps({"derived_from": fit["fit_fingerprint"], "rule": "mirror averaging",
                                                 "weights": fit["final_weights_sha256"]}, sort_keys=True).encode()
                                     ).hexdigest()
        folder = paths.root / "cv" / name / f"seed{seed}" / f"pair_{pair_name(pair)}"
        previous = existing_fit(folder, fingerprint)
        if previous is not None:
            done.append({"pair": pair_name(pair), "skipped": "already rescored from the same weights"})
            continue
        if data is None:
            data = load_rows(cfg, rows)
        labels = data.y.numpy()
        _, score_idx = split_for_pair(data.rows, pair, train_joints, eval_joints)
        scored = data.rows.iloc[score_idx]
        stored = pd.read_csv(origin / "predictions.csv")
        if list(stored["file"]) != list(scored["file"]):
            raise ValueError(f"{origin}: the stored predictions are not for the held-out crops of this configuration")
        saved = torch.load(origin / "final.pt", map_location="cpu")
        ordinal = saved["record_cfg"]["loss"] == "corn"
        outputs = NUM_GRADES - 1 if ordinal else NUM_GRADES
        if saved["model"]["arch"] == "small":
            model = Classifier(int(saved["model"]["width"]), num_classes=outputs)
        else:
            model = ImageNetClassifier(outputs, arch=saved["model"]["arch"])
        model.load_state_dict(saved["state"])
        model = model.to(device)
        if saved["model"]["arch"] != "small":
            model = model.to(memory_format=torch.channels_last)
        to_probabilities = corn_probabilities if ordinal else (lambda logits: F.softmax(logits, dim=1))
        to_grade = corn_predict if ordinal else (lambda logits: logits.argmax(dim=1))
        timer = Budget(None)
        held_x = data.x[score_idx].to(device)
        plain = predict_logits(model, held_x, device)
        same = int((to_grade(plain).numpy() == stored["pred"].to_numpy()).sum())
        if same < 0.995 * len(stored):
            raise ValueError(f"{origin}: only {same} of {len(stored)} stored grades were reproduced from the weights")
        probabilities = (to_probabilities(plain) + to_probabilities(predict_logits(model, held_x.flip(-1), device))) / 2
        predictions = grades_from_probabilities(probabilities, ordinal=ordinal).numpy()
        folder.mkdir(parents=True, exist_ok=False)
        table = stored[["file", "pid", "group_id", "joint", "fold", "kl_v00", "audit_kl_v06"]].copy()
        table["pred"] = predictions
        for grade in range(NUM_GRADES):
            table[f"p{grade}"] = np.round(probabilities[:, grade].numpy().astype(np.float64), 6)
        table.to_csv(folder / "predictions.csv", index=False)
        is_dip2 = (scored["joint"] == "dip2").to_numpy()
        held_out = {scope_name(eval_joints): classification_metrics(labels[score_idx], predictions)}
        if is_dip2.any() and not is_dip2.all():
            held_out["dip2"] = classification_metrics(labels[score_idx][is_dip2], predictions[is_dip2])
        summary = dict(fit)
        summary.update({
            "recipe": name, "fit_fingerprint": fingerprint, "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "host": socket.gethostname(), "mirror_averaging": True,
            "derived_from": {"recipe": source, "fit_fingerprint": fit["fit_fingerprint"],
                             "final_weights_sha256": fit["final_weights_sha256"],
                             "note": "no training: the stored weights of that fit were scored again"},
            "stored_grades_reproduced": f"{same} of {len(stored)}",
            "seconds_training": 0.0, "seconds_scoring": round(timer.seconds, 2), "held_out": held_out,
            "code_commit": os.environ.get("HOAGEN_CODE_COMMIT", ""),
            "predictions_sha256": _sha(folder / "predictions.csv")})
        write_json(folder / "summary.json", summary)
        with (paths.root / "cv" / f"attempts.{socket.gethostname()}.jsonl").open("a") as handle:
            handle.write(json.dumps({"finished_at": summary["finished_at"], "recipe": name, "seed": seed,
                                     "pair": pair_name(pair), "fit_fingerprint": fingerprint, "derived": True,
                                     "development_macro_f1": {k: v["macro_f1"] for k, v in held_out.items()},
                                     "seconds_training": 0.0}) + "\n")
        done.append({"pair": pair_name(pair), "stored_grades_reproduced": summary["stored_grades_reproduced"],
                     "development_macro_f1": {k: v["macro_f1"] for k, v in held_out.items()}})
        del model
    return {"evaluation": DEVELOPMENT_NOTE, "recipe": name, "seed": seed, "derived_from": source, "fits": done}


# --------------------------------------------------------------------------- collecting and comparing


def _same_column(a: pd.Series, b: pd.Series) -> bool:
    """Equal values, comparing numbers as numbers (a CSV round trip may turn 3 into 3.0) and the rest as text."""
    a_number, b_number = pd.to_numeric(a, errors="coerce"), pd.to_numeric(b, errors="coerce")
    if not a_number.isna().any() and not b_number.isna().any():
        return bool(np.array_equal(a_number.to_numpy(np.float64), b_number.to_numpy(np.float64)))
    return bool(np.array_equal(a.astype(str).to_numpy(), b.astype(str).to_numpy()))


def check_identity(table: pd.DataFrame, manifest: pd.DataFrame, what: str) -> None:
    """Every scored crop must be the development crop the manifest describes.

    Same file, participant, participant group, joint, fold and baseline grade,
    and not a test crop. Without this, predictions made under other labels or
    another split could be combined just because the file names agree.
    """
    reference = manifest.drop_duplicates("file").set_index("file")
    unknown = set(table["file"]) - set(reference.index)
    if unknown:
        raise LeakageError(f"{what}: {len(unknown)} scored crop(s) are not in the manifest")
    rows = reference.loc[table["file"]].reset_index()
    if (rows["split"] == "test").any():
        raise LeakageError(f"{what}: a scored crop is a test crop in the manifest")
    for column in IDENTITY[1:]:
        if not _same_column(table[column].reset_index(drop=True), rows[column]):
            raise LeakageError(f"{what}: '{column}' of the scored crops does not agree with the manifest")


def same_identity(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    return len(a) == len(b) and all(_same_column(a[c].reset_index(drop=True), b[c].reset_index(drop=True))
                                    for c in IDENTITY)


def load_predictions(root: Path, recipe: str, seed: int, pairs: list[tuple[int, ...]],
                     manifest: pd.DataFrame, manifest_sha256: str) -> tuple[pd.DataFrame, list[dict]]:
    """Per-crop predictions of one recipe and seed over all pairs (one row per crop, sorted by file) and the fit summaries.

    Refuses a fit made under another manifest than ``manifest_sha256``, a
    predictions file that changed after it was written, a crop scored twice,
    and crops whose identity does not agree with ``manifest``.
    """
    frames, summaries = [], []
    for pair in pairs:
        folder = root / "cv" / recipe / f"seed{seed}" / f"pair_{pair_name(pair)}"
        if not (folder / "summary.json").exists():
            raise FileNotFoundError(f"fit not found: {folder}")
        summary = read_json(folder / "summary.json")
        if summary.get("manifest_sha256") != manifest_sha256:
            raise LeakageError(f"{folder} was made under another manifest ({str(summary.get('manifest_sha256'))[:12]}"
                               f"..., current {manifest_sha256[:12]}...); its predictions cannot be combined")
        if summary["held_out_folds"] != [int(f) for f in pair]:
            raise ValueError(f"{folder} does not hold the fit for pair {pair_name(pair)}")
        if _sha(folder / "predictions.csv") != summary["predictions_sha256"]:
            raise ValueError(f"{folder / 'predictions.csv'} changed after its fit wrote it")
        frame = pd.read_csv(folder / "predictions.csv")
        frame["pair"] = pair_name(pair)
        frames.append(frame)
        summaries.append(summary)
    table = pd.concat(frames, ignore_index=True)
    if table["file"].duplicated().any():
        raise ValueError(f"{recipe} seed {seed}: a crop was scored more than once")
    table = table.sort_values("file").reset_index(drop=True)
    check_identity(table, manifest, f"{recipe} seed {seed}")
    if not table["fold"].astype(int).isin({int(f) for pair in pairs for f in pair}).all():
        raise LeakageError(f"{recipe} seed {seed}: a scored crop lies outside the development pairs")
    return table, summaries


def _macro_f1(y: np.ndarray, pred: np.ndarray) -> float:
    return classification_metrics(y, pred)["macro_f1"]


def _mean_sd(values) -> dict:
    array = np.asarray(values, dtype=np.float64)
    return {"mean": float(array.mean()), "sd": float(array.std(ddof=1)) if len(array) > 1 else None,
            "per_seed": [float(v) for v in array]}


def _scopes(table: pd.DataFrame) -> dict[str, np.ndarray]:
    """The named sets of crops a recipe is reported on: everything it scored, and its dip2 crops."""
    joints = sorted(table["joint"].unique())
    scopes = {scope_name(joints): np.ones(len(table), bool)}
    if "dip2" in joints and len(joints) > 1:
        scopes["dip2"] = (table["joint"] == "dip2").to_numpy()
    return scopes


def summarise_recipe(root: Path, recipe: str, seeds: list[int], pairs, n_boot: int,
                     manifest: pd.DataFrame, manifest_sha256: str) -> tuple[dict, dict]:
    """Development metrics of one recipe over its seeds. Also returns the per-seed tables for comparisons."""
    tables, seconds, fingerprints = {}, [], {}
    for seed in seeds:
        tables[seed], summaries = load_predictions(root, recipe, seed, pairs, manifest, manifest_sha256)
        seconds += [s["seconds_training"] for s in summaries]
        fingerprints[str(seed)] = {pair_name(s["held_out_folds"]): s.get("fit_fingerprint") for s in summaries}
    first = tables[seeds[0]]
    for seed in seeds[1:]:
        if not same_identity(first, tables[seed]) or not first["pair"].equals(tables[seed]["pair"]):
            raise ValueError(f"{recipe}: seeds scored different crops")
    y = first["kl_v00"].to_numpy()
    groups = first["group_id"].to_numpy()
    out = {"recipe": recipe, "seeds": seeds, "fits": len(seeds) * len(pairs), "manifest_sha256": manifest_sha256,
           "fit_fingerprints": fingerprints,
           "seconds_training_total": round(float(np.sum(seconds)), 1),
           "seconds_training_per_fit": {"mean": round(float(np.mean(seconds)), 1),
                                        "max": round(float(np.max(seconds)), 1)},
           "scopes": {}}
    for scope, mask in _scopes(first).items():
        index = np.flatnonzero(mask)
        preds = [tables[s]["pred"].to_numpy()[index] for s in seeds]
        ys = y[index]
        per_seed = [classification_metrics(ys, p) for p in preds]

        def statistic(rows: np.ndarray, ys=ys, preds=preds) -> np.ndarray:
            return np.asarray([np.mean([_macro_f1(ys[rows], p[rows]) for p in preds])])

        boot = cluster_bootstrap(groups[index], statistic, n_boot, seed=20261123)
        per_pair = {}
        for pair in pairs:
            in_pair = (first["pair"].to_numpy()[index] == pair_name(pair))
            per_pair[pair_name(pair)] = [float(_macro_f1(ys[in_pair], p[in_pair])) for p in preds]
        v06 = first["audit_kl_v06"].to_numpy()[index]
        stable = v06 == ys
        out["scopes"][scope] = {
            "crops": int(len(index)), "participants": int(pd.Series(first["pid"].to_numpy()[index]).nunique()),
            "support_per_grade": _counts(ys),
            "macro_f1": dict(_mean_sd([m["macro_f1"] for m in per_seed]),
                             ci95_participant_bootstrap=percentile_interval(boot[:, 0])),
            "f1_per_grade_mean": [float(np.mean([m["f1_per_grade"][g] for m in per_seed])) for g in range(NUM_GRADES)],
            "recall_per_grade_mean": [float(np.mean([m["recall_per_grade"][g] for m in per_seed]))
                                      for g in range(NUM_GRADES)],
            "balanced_accuracy": _mean_sd([m["balanced_accuracy"] for m in per_seed])["mean"],
            "accuracy": _mean_sd([m["accuracy"] for m in per_seed])["mean"],
            "quadratic_kappa": _mean_sd([m["quadratic_kappa"] for m in per_seed])["mean"],
            "ordinal_mae": _mean_sd([m["ordinal_mae"] for m in per_seed])["mean"],
            "macro_f1_per_held_out_pair": per_pair,
            "confusion_matrix_summed_over_seeds": np.sum([m["confusion_matrix"] for m in per_seed], axis=0).tolist(),
            "audit_only_never_used_for_selection": {
                "macro_f1_scored_against_v06_grades": float(np.mean([_macro_f1(v06.astype(int), p) for p in preds])),
                "label_stable_crops": int(stable.sum()),
                "macro_f1_on_label_stable_crops": float(np.mean([_macro_f1(ys[stable], p[stable]) for p in preds]))},
        }
    return out, tables


def compare(treatment: dict, baseline: dict, scope: str, pairs, n_boot: int) -> dict:
    """Seed-averaged macro-F1 of ``treatment`` minus ``baseline`` on the crops of ``scope``, which both must have scored.

    ``treatment`` and ``baseline`` map a seed to its prediction table. The
    interval resamples participant groups; both sides are scored on the same
    resampled crops, so the comparison is paired.
    """
    joints = list(DIP) if scope == scope_name(DIP) else scope.split("+")

    def restrict(tables: dict) -> list[pd.DataFrame]:
        return [t[t["joint"].isin(joints)].reset_index(drop=True) for t in tables.values()]

    t_tables, b_tables = restrict(treatment), restrict(baseline)
    files = t_tables[0]["file"]
    if len(files) == 0:
        raise ValueError(f"no crop of {scope} was scored by the treatment")
    for table in t_tables + b_tables:
        if len(table) != len(files) or not files.equals(table["file"]) or not same_identity(t_tables[0], table) \
                or not t_tables[0]["pair"].equals(table["pair"]):
            raise ValueError(f"the two sides did not score the same crops of {scope}; a matched comparison "
                             "needs identical images with identical participants, folds and grades")
    y = t_tables[0]["kl_v00"].to_numpy()
    groups = t_tables[0]["group_id"].to_numpy()
    t_preds = [t["pred"].to_numpy() for t in t_tables]
    b_preds = [t["pred"].to_numpy() for t in b_tables]

    def mean_f1(preds, rows) -> float:
        return float(np.mean([_macro_f1(y[rows], p[rows]) for p in preds]))

    everything = np.arange(len(y))

    def statistic(rows: np.ndarray) -> np.ndarray:
        return np.asarray([mean_f1(t_preds, rows) - mean_f1(b_preds, rows)])

    boot = cluster_bootstrap(groups, statistic, n_boot, seed=20261123)[:, 0]
    per_pair = {}
    for pair in pairs:
        rows = np.flatnonzero(t_tables[0]["pair"].to_numpy() == pair_name(pair))
        per_pair[pair_name(pair)] = mean_f1(t_preds, rows) - mean_f1(b_preds, rows)
    t_seed = [mean_f1([p], everything) for p in t_preds]
    b_seed = [mean_f1([p], everything) for p in b_preds]
    return {"scope": scope, "crops": int(len(y)), "participants": int(pd.Series(t_tables[0]["pid"]).nunique()),
            "same_images_on_both_sides": True,
            "treatment_macro_f1": float(np.mean(t_seed)), "baseline_macro_f1": float(np.mean(b_seed)),
            "difference": float(np.mean(t_seed) - np.mean(b_seed)),
            "ci95_participant_bootstrap": percentile_interval(boot),
            "share_of_resamples_above_zero": float((boot > 0).mean()),
            "difference_per_held_out_pair": per_pair,
            "pairs_with_positive_difference": int(sum(d > 0 for d in per_pair.values())),
            "treatment_per_seed": t_seed, "baseline_per_seed": b_seed,
            "every_treatment_seed_above_every_baseline_seed": bool(min(t_seed) > max(b_seed))}


def load_batch(path: str | Path) -> dict:
    """A batch file: the recipes and seeds fixed before the batch ran, and the comparisons planned for it."""
    batch = yaml.safe_load(Path(path).read_text())
    for key in ("name", "runs"):
        if key not in batch:
            raise ValueError(f"the batch file needs '{key}'")
    return batch


def report_batch(cfg: Cfg, batch_path: str | Path) -> dict:
    """Collect every recipe of a batch and its planned comparisons into ``<run_dir>/cv_report_<name>.json``."""
    batch = load_batch(batch_path)
    paths = RunPaths(cfg)
    manifest, digest = paths.load_manifest_and_digest()
    require_folds(manifest, "A report over fold pairs")
    pairs = check_pairs(cfg)
    n_boot = int(cfg.record.bootstrap)
    recipes, tables, missing = {}, {}, []
    for run in batch["runs"]:
        name, seeds = str(run["recipe"]), [int(s) for s in run["seeds"]]
        try:
            recipes[name], tables[name] = summarise_recipe(paths.root, name, seeds, pairs, n_boot, manifest, digest)
        except FileNotFoundError as exc:
            missing.append({"recipe": name, "seeds": seeds, "reason": str(exc)})
    comparisons = []
    for item in batch.get("comparisons", []):
        treatment, baseline = str(item["treatment"]), str(item["baseline"])
        if treatment in tables and baseline in tables:
            comparisons.append({"treatment": treatment, "baseline": baseline,
                                **compare(tables[treatment], tables[baseline], str(item["scope"]), pairs, n_boot)})
        else:
            comparisons.append({"treatment": treatment, "baseline": baseline, "scope": str(item["scope"]),
                                "not_computed": "one side has not finished"})
    report = {"evaluation": DEVELOPMENT_NOTE, "batch": batch["name"], "batch_file_sha256": _sha(Path(batch_path)),
              "manifest_sha256": digest,
              "identity_check": "every fit was made under this manifest; file, participant, group, joint, fold and "
                                "baseline grade of every scored crop agree with it",
              "held_out_pairs": [pair_name(p) for p in pairs], "checkpoint_rule": CHECKPOINT_RULE,
              "primary_metric": "macro-F1 over the five grades, from the pooled out-of-fold predictions",
              "bootstrap_resamples": n_boot, "fits_done": int(sum(r["fits"] for r in recipes.values())),
              "seconds_training_total": round(float(sum(r["seconds_training_total"] for r in recipes.values())), 1),
              "recipes": recipes, "comparisons": comparisons, "not_finished": missing}
    write_json(paths.root / f"cv_report_{batch['name']}.json", report)
    return report
