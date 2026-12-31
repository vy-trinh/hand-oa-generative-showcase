"""Does adding edited crops help a KL classifier on real, unseen participants?

Every arm trains a fresh classifier with the same network, the same number of
optimizer steps, the same batch size, the same validation set and the same
selection rule. The arms differ only in what a batch is drawn from:

==================  ==========================================================
real                real train crops
conv_aug            real train crops + conventional augmentation
oversample          real + *repeats of real* crops of the target grades
oversample_aug      the same + conventional augmentation
balanced            real, repeated until every grade is as frequent as the largest
synthetic           real + *edited* crops of the target grades
synthetic_aug       the same + conventional augmentation
==================  ==========================================================

``oversample`` and ``synthetic`` add the same number of crops per grade, so
they see the same grade frequencies. The comparison between them isolates
"generated" from "more weight on rare grades".

The test split is opened by one command only, after the decisions are frozen.
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import numpy as np
import torch

from .config import Cfg, config_hash
from .data import SplitData, TestLockedError, load_split
from .generate import load_synthetic
from .layout import RunPaths
from .metrics import classification_metrics, cluster_bootstrap, percentile_interval
from .provenance import require_compatible
from .train import fit_classifier, load_classifier, predict_logits, verify_classifier_checkpoint
from .utils import read_json, write_json

AUGMENTED_ARMS = {"conv_aug", "oversample_aug", "synthetic_aug"}
SYNTHETIC_ARMS = {"synthetic", "synthetic_aug"}
# Sections of the configuration that define the experiment (run_dir and device do not).
FROZEN_SECTIONS = ["seed", "data", "quality", "split", "classifier", "diffusion", "cvae", "edit", "tune",
                   "augment", "downstream"]
PRIMARY_METRIC = "macro_f1"


def planned_comparisons(arms: list[str]) -> list[tuple[str, str]]:
    """(treatment, baseline) pairs fixed in advance: each synthetic arm against the arms with the same augmentation."""
    wanted = [("synthetic", "real"), ("synthetic", "oversample"), ("synthetic", "balanced"),
              ("synthetic_aug", "conv_aug"), ("synthetic_aug", "oversample_aug")]
    return [(a, b) for a, b in wanted if a in arms and b in arms]


def build_arm(arm: str, train: SplitData, synthetic: tuple[torch.Tensor, torch.Tensor] | None,
              per_target: dict[int, int], seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool, dict]:
    """Training crops, labels, the sampling pool and the augmentation switch for one arm."""
    n_real = len(train)
    x, y = train.x, train.y
    index = torch.arange(n_real)
    labels = train.y.numpy()
    rng = np.random.default_rng(seed * 7919 + 17)
    n_synthetic = 0
    if arm in ("oversample", "oversample_aug"):
        extra = []
        for grade, count in sorted(per_target.items()):
            members = np.flatnonzero(labels == grade)
            if len(members) == 0:
                raise ValueError(f"cannot oversample grade {grade}: no real training crop has it")
            extra.append(rng.choice(members, count, replace=True))
        index = torch.cat([index] + [torch.from_numpy(e) for e in extra])
    elif arm == "balanced":
        counts = np.bincount(labels, minlength=5)
        extra = [rng.choice(np.flatnonzero(labels == g), counts.max() - counts[g], replace=True)
                 for g in range(5) if 0 < counts[g] < counts.max()]
        index = torch.cat([index] + [torch.from_numpy(e) for e in extra])
    elif arm in SYNTHETIC_ARMS:
        if synthetic is None:
            raise ValueError("a synthetic arm needs a synthetic set: run `generate` first")
        syn_x, syn_y = synthetic
        chosen = []
        for grade, count in sorted(per_target.items()):
            members = torch.nonzero(syn_y == grade).flatten()
            if len(members) < count:
                raise ValueError(f"the synthetic set has {len(members)} crops of grade {grade}, {count} needed")
            chosen.append(members[:count])
        chosen = torch.cat(chosen)
        x, y = torch.cat([train.x, syn_x[chosen]]), torch.cat([train.y, syn_y[chosen]])
        index = torch.arange(x.shape[0])
        n_synthetic = int(len(chosen))
    elif arm not in ("real", "conv_aug"):
        raise ValueError(f"unknown arm: {arm}")
    pool_labels = y[index].numpy()
    composition = {"pool_size": int(len(index)), "real_crops": n_real, "synthetic_crops": n_synthetic,
                   "pool_grade_counts": [int(c) for c in np.bincount(pool_labels, minlength=5)]}
    return x, y, index, arm in AUGMENTED_ARMS, composition


def _mean_sd(values: list[float]) -> dict:
    array = np.asarray(values, dtype=np.float64)
    return {"mean": float(array.mean()), "sd": float(array.std(ddof=1)) if len(array) > 1 else None,
            "values": [float(v) for v in array]}


def run_downstream(cfg: Cfg, device: torch.device) -> dict:
    """Train every arm for every seed and summarise the real-validation results."""
    paths = RunPaths(cfg)
    manifest, digest = paths.load_manifest_and_digest()
    train, val = load_split(cfg, manifest, "train"), load_split(cfg, manifest, "val")
    arms, seeds = list(cfg.downstream.arms), [int(s) for s in cfg.downstream.seeds]
    per_target = {int(k): int(v) for k, v in cfg.augment.add_per_grade.items() if int(v) > 0}
    synthetic = None
    if SYNTHETIC_ARMS & set(arms):
        syn_x, syn_y, _ = load_synthetic(cfg, manifest, manifest_sha256=digest)   # raises on a stale set or a non-train source
        synthetic = (syn_x, syn_y)

    results: dict[str, dict] = {}
    for arm in arms:
        runs, composition = [], None
        for seed in seeds:
            x, y, index, augment, composition = build_arm(arm, train, synthetic, per_target, seed)
            summary = fit_classifier(cfg, device, x, y, index, val, seed=seed, augment=augment,
                                     out_dir=paths.downstream / arm / f"seed{seed}", manifest_sha256=digest)
            runs.append(summary)
            print(f"[downstream] {arm} seed {seed}: val macro-F1 {summary['val']['macro_f1']:.4f}", flush=True)
        results[arm] = {
            "composition": composition,
            "val_macro_f1": _mean_sd([r["val"]["macro_f1"] for r in runs]),
            "val_balanced_accuracy": _mean_sd([r["val"]["balanced_accuracy"] for r in runs]),
            "val_ordinal_mae": _mean_sd([r["val"]["ordinal_mae"] for r in runs]),
            "val_quadratic_kappa": _mean_sd([r["val"]["quadratic_kappa"] for r in runs]),
            "val_recall_per_grade_mean": [None if any(r["val"]["recall_per_grade"][g] is None for r in runs)
                                          else float(np.mean([r["val"]["recall_per_grade"][g] for r in runs]))
                                          for g in range(5)],
            "steps_run": [r["steps_run"] for r in runs], "stopped_by": [r["stopped_by"] for r in runs],
        }
    # The matched-frequency claim is checked, not assumed.
    for syn_arm, dup_arm in (("synthetic", "oversample"), ("synthetic_aug", "oversample_aug")):
        if syn_arm in results and dup_arm in results:
            assert results[syn_arm]["composition"]["pool_grade_counts"] == results[dup_arm]["composition"]["pool_grade_counts"], \
                "oversampling and synthetic arms must see the same grade frequencies"
    comparisons = []
    for treatment, baseline in planned_comparisons(arms):
        diff = np.asarray(results[treatment]["val_macro_f1"]["values"]) - np.asarray(results[baseline]["val_macro_f1"]["values"])
        comparisons.append({"treatment": treatment, "baseline": baseline, "metric": PRIMARY_METRIC,
                            "per_seed_difference": [float(d) for d in diff], "mean_difference": float(diff.mean())})
    summary = {"split": "validation (real crops only)", "arms": results, "seeds": seeds,
               "planned_comparisons": comparisons, "add_per_grade": {str(k): v for k, v in per_target.items()},
               "classifier_budget": {"steps": int(cfg.classifier.steps), "batch_size": int(cfg.classifier.batch_size),
                                     "eval_every": int(cfg.classifier.eval_every)},
               "val_support_per_grade": [int(c) for c in np.bincount(val.y.numpy(), minlength=5)],
               "manifest_sha256": digest,
               "note": "Validation results. They were used to pick checkpoints and settings, so they are "
                       "optimistic. Only the test command gives an untouched estimate."}
    write_json(paths.downstream / "val_summary.json", summary)
    return summary


# --------------------------------------------------------------------------- freezing and the test set


def _file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _checkpoints(cfg: Cfg, paths: RunPaths) -> dict[str, str]:
    """Hash of every classifier checkpoint the test command will score."""
    found = {"reference": _file_sha(paths.classifier / "best.pt")}
    for arm in cfg.downstream.arms:
        for seed in cfg.downstream.seeds:
            found[f"{arm}/seed{int(seed)}"] = _file_sha(paths.downstream / arm / f"seed{int(seed)}" / "best.pt")
    return found


def verify_frozen_inputs(cfg: Cfg, paths: RunPaths, manifest_sha256: str) -> None:
    """Every artifact the test result will rest on must have been made under the current manifest.

    Without this, a classifier trained before the split was changed could be
    frozen and then scored on test participants it was trained on.
    """
    verify_classifier_checkpoint(paths.classifier / "best.pt", cfg, manifest_sha256)
    for arm in cfg.downstream.arms:
        for seed in cfg.downstream.seeds:
            verify_classifier_checkpoint(paths.downstream / arm / f"seed{int(seed)}" / "best.pt", cfg, manifest_sha256)
    for record in (paths.synthetic / "summary.json", paths.tune / "selected.json"):
        if record.exists():
            require_compatible(read_json(record), cfg, manifest_sha256, str(record))


def freeze_decisions(cfg: Cfg, force: bool = False) -> dict:
    """Record every choice that the test result will depend on, before the test set is opened."""
    paths = RunPaths(cfg)
    already_opened = paths.unlock_log.exists()
    if paths.decisions.exists() and not force:
        raise FileExistsError(f"{paths.decisions} exists; decisions are already frozen (use --force to replace)")
    if already_opened and not force:
        raise RuntimeError("the test set has already been opened; freezing again would be tuning on the test set")
    manifest_sha256 = paths.manifest_digest()
    verify_frozen_inputs(cfg, paths, manifest_sha256)
    decisions = {
        "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "config_hash": config_hash(cfg, FROZEN_SECTIONS),
        "manifest_sha256": manifest_sha256,
        "primary_metric": PRIMARY_METRIC,
        "planned_comparisons": [list(c) for c in planned_comparisons(list(cfg.downstream.arms))],
        "arms": list(cfg.downstream.arms), "seeds": [int(s) for s in cfg.downstream.seeds],
        "edit_settings": read_json(paths.tune / "selected.json") if (paths.tune / "selected.json").exists() else None,
        "synthetic_set": read_json(paths.synthetic / "summary.json") if (paths.synthetic / "summary.json").exists() else None,
        "checkpoints_sha256": _checkpoints(cfg, paths),
        "refrozen_after_test_was_opened": bool(already_opened),
    }
    write_json(paths.decisions, decisions)
    return decisions


def evaluate_test(cfg: Cfg, device: torch.device, unlock: bool = False) -> dict:
    """Open the test split once and score the frozen classifiers on it."""
    if not unlock:
        raise TestLockedError("pass --unlock-test to open the test split; do it once, after `freeze`")
    paths = RunPaths(cfg)
    if not paths.decisions.exists():
        raise TestLockedError("no decisions.json: run `freeze` before opening the test split")
    decisions = read_json(paths.decisions)
    if decisions["config_hash"] != config_hash(cfg, FROZEN_SECTIONS):
        raise RuntimeError("the configuration changed after the decisions were frozen")
    # The manifest is read once: the digest that is compared is the digest of the rows that get used.
    manifest, digest = paths.load_manifest_and_digest()
    if decisions["manifest_sha256"] != digest:
        raise RuntimeError("the manifest changed after the decisions were frozen")
    if decisions["checkpoints_sha256"] != _checkpoints(cfg, paths):
        raise RuntimeError("a classifier checkpoint changed after the decisions were frozen")
    verify_frozen_inputs(cfg, paths, digest)          # before a single test crop is read

    test = load_split(cfg, manifest, "test", unlock_test=True)
    log_path = paths.unlock_log
    log = read_json(log_path) if log_path.exists() else []
    log.append({"opened_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "decisions_frozen_at": decisions["frozen_at"],
                "config_hash": decisions["config_hash"], "variant": str(cfg.augment.variant or "")})
    write_json(log_path, log)

    y_true = test.y.numpy()
    groups = test.rows["group_id"].to_numpy()
    arms, seeds = decisions["arms"], decisions["seeds"]
    reference = classification_metrics(
        y_true, predict_logits(load_classifier(paths.classifier / "best.pt", device, cfg, digest),
                               test.x, device).argmax(1).numpy())
    predictions = {arm: [predict_logits(load_classifier(paths.downstream / arm / f"seed{seed}" / "best.pt", device,
                                                        cfg, digest), test.x, device).argmax(1).numpy()
                         for seed in seeds] for arm in arms}
    per_arm = {}
    for arm in arms:
        scores = [classification_metrics(y_true, p) for p in predictions[arm]]
        per_arm[arm] = {
            "macro_f1": _mean_sd([s["macro_f1"] for s in scores]),
            "balanced_accuracy": _mean_sd([s["balanced_accuracy"] for s in scores]),
            "ordinal_mae": _mean_sd([s["ordinal_mae"] for s in scores]),
            "quadratic_kappa": _mean_sd([s["quadratic_kappa"] for s in scores]),
            "accuracy": _mean_sd([s["accuracy"] for s in scores]),
            "recall_per_grade_mean": [None if scores[0]["recall_per_grade"][g] is None
                                      else float(np.mean([s["recall_per_grade"][g] for s in scores])) for g in range(5)],
            "confusion_matrix_summed_over_seeds": np.sum([s["confusion_matrix"] for s in scores], axis=0).tolist(),
        }

    def statistic(rows: np.ndarray) -> np.ndarray:
        """Seed-averaged macro-F1 and balanced accuracy of every arm on one resample of participants."""
        out = []
        for name in ("macro_f1", "balanced_accuracy"):
            for arm in arms:
                out.append(np.mean([classification_metrics(y_true[rows], p[rows])[name] for p in predictions[arm]]))
        return np.asarray(out)

    boot = cluster_bootstrap(groups, statistic, int(cfg.downstream.bootstrap), seed=int(cfg.seed) + 31337)
    column = {(name, arm): i * len(arms) + j for i, name in enumerate(("macro_f1", "balanced_accuracy"))
              for j, arm in enumerate(arms)}
    for arm in arms:
        for name in ("macro_f1", "balanced_accuracy"):
            per_arm[arm][name]["ci95_participant_bootstrap"] = percentile_interval(boot[:, column[(name, arm)]])
    comparisons = []
    for treatment, baseline in decisions["planned_comparisons"]:
        entry = {"treatment": treatment, "baseline": baseline}
        for name in ("macro_f1", "balanced_accuracy"):
            diff = boot[:, column[(name, treatment)]] - boot[:, column[(name, baseline)]]
            entry[name] = {"difference": per_arm[treatment][name]["mean"] - per_arm[baseline][name]["mean"],
                           "ci95_participant_bootstrap": percentile_interval(diff),
                           "share_of_resamples_above_zero": float((diff > 0).mean())}
        comparisons.append(entry)
    result = {"split": "test (real crops of participants never used before)", "n_crops": int(len(test)),
              "n_participants": int(test.rows["pid"].nunique()),
              "support_per_grade": [int(c) for c in np.bincount(y_true, minlength=5)],
              "reference_real_only_classifier": reference, "arms": per_arm, "seeds": seeds,
              "primary_metric": decisions["primary_metric"], "planned_comparisons": comparisons,
              "bootstrap_resamples": int(cfg.downstream.bootstrap), "manifest_sha256": digest,
              "times_test_was_opened_in_this_run_directory": len(log),
              "note": "Intervals resample participants and average over training seeds. A comparison is "
                      "supported only if its interval excludes zero; with few severe test joints wide "
                      "intervals are expected."}
    write_json(paths.test / "test_metrics.json", result)
    return result
