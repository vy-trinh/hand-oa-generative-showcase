"""Decoding rules on stored out-of-fold probabilities: seed averaging and a prior correction.

Nothing is trained here and no image is read. The input is what ``cv-run``
stored for every development crop: the five grade probabilities of a model
that never saw that crop's participant.

**Seed average.** For each crop, the probabilities of the recipe's seeds are
averaged and decoded with the recipe's own rule. Every model that contributes
to a crop's average was trained without that crop's fold pair, so the averaged
prediction is as much out-of-fold as the single ones.

**Prior correction.** The probabilities are divided by ``prior ** tau`` and
renormalised, where ``prior`` is the grade frequency in the training set of
the very fit that scored the crop, and ``tau`` comes from a fixed grid. A
rare grade is then called more readily. Nothing is fitted to held-out labels
and no other fold's model or predictions are involved: the only inputs are
the fit's own output and its own training counts. Which ``tau`` to use is
still a development choice, made by looking at these scores, like any other
recipe setting.

**Decoding names.** Five-way recipes take the most probable grade. Ordinal
(CORN) recipes take the ordinal median by default; rules whose name contains
``mode`` take the most probable grade instead and are reported separately.

**Why there is no grade-offset rule here.** An offset per grade,
``argmax(log p + b)``, can raise macro-F1 when rare grades are under-called.
Fitting ``b`` for the crops of pair P on the out-of-fold predictions of the
other pairs looks cross-fitted but is not separated from P: those predictions
come from models that were trained on P's participants, so P's images and
labels reach ``b`` through them. Scores obtained that way must not be read as
held-out. A valid version fits ``b`` on predictions produced entirely inside
each outer training set (an inner grouped split whose models never see P).
``fit_offsets`` below is the fitting step such a nested procedure would use;
nothing in this module applies it to stored predictions.

All scores are development scores.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import Cfg
from .cv import (DEVELOPMENT_NOTE, _macro_f1, _scopes, _sha, check_pairs, grades_from_probabilities, load_batch,
                 load_predictions, pair_name, same_identity)
from .layout import RunPaths
from .metrics import classification_metrics, cluster_bootstrap, percentile_interval
from .models import NUM_GRADES
from .splits import require_folds
from .utils import write_json

OFFSET_GRID = np.round(np.arange(-3.0, 3.0001, 0.25), 2)
RULES = ("as_trained", "seed_average")
# The prior correction is tried at these exponents only (0 = no correction).
TAU_GRID = (0.0, 0.1, 0.2, 0.3, 0.5)


def rule_names(ordinal: bool) -> list[str]:
    """Every decoding candidate that is scored for a recipe, in a fixed order."""
    names = ["as_trained", "seed_average"]
    names += [f"tau{tau:g}" for tau in TAU_GRID[1:]] + [f"seed_average+tau{tau:g}" for tau in TAU_GRID[1:]]
    if ordinal:
        names += ["mode"] + [f"mode+tau{tau:g}" for tau in TAU_GRID[1:]]
        names += ["seed_average+mode"] + [f"seed_average+mode+tau{tau:g}" for tau in TAU_GRID[1:]]
    return names


def training_priors(counts) -> np.ndarray:
    """Grade frequencies of a training set, with one pseudo-count per grade so that none is exactly zero."""
    counts = np.asarray(counts, dtype=np.float64) + 1.0
    return counts / counts.sum()


def prior_adjusted(probabilities: np.ndarray, priors: np.ndarray, tau: float) -> np.ndarray:
    """``p / prior ** tau``, renormalised. ``priors`` has one row per crop (the priors of the fit that scored it)."""
    adjusted = probabilities / np.power(priors, float(tau))
    return adjusted / adjusted.sum(axis=1, keepdims=True)


def log_probabilities(probabilities: np.ndarray) -> np.ndarray:
    return np.log(np.clip(probabilities, 1e-6, 1.0))


def fit_offsets(log_p: np.ndarray, y: np.ndarray, sweeps: int = 2) -> np.ndarray:
    """Offsets that maximise macro-F1 of ``argmax(log_p + b)`` on these crops, by coordinate ascent over a fixed grid.

    Deterministic. An offset only moves away from its current value if that
    strictly improves macro-F1, and values nearer zero are tried first, so
    the result is the mildest correction among equally good ones.
    """
    offsets = np.zeros(NUM_GRADES)
    best = _macro_f1(y, log_p.argmax(1))
    order = OFFSET_GRID[np.argsort(np.abs(OFFSET_GRID), kind="stable")]
    for _ in range(sweeps):
        for grade in range(1, NUM_GRADES):
            for value in order:
                trial = offsets.copy()
                trial[grade] = value
                score = _macro_f1(y, (log_p + trial).argmax(1))
                if score > best + 1e-12:
                    best, offsets = score, trial
    return offsets


def apply_rules(tables: dict, ordinal: bool = False, priors: np.ndarray | None = None) -> dict:
    """Predicted grades of every rule for one recipe. ``tables`` maps a seed to its prediction table.

    Returns ``{rule: [one array per seed]}`` for per-seed rules and ``{rule: [one array]}`` for
    seed-averaged ones. Averaged or corrected probabilities are decoded with the recipe's own rule
    (``ordinal`` for CORN recipes), except in the rules named ``mode``. Without ``priors`` (one row
    of training-set grade frequencies per crop) only "as_trained" and "seed_average" are returned.
    """
    seeds = sorted(tables)
    first = tables[seeds[0]]
    for seed in seeds[1:]:
        if not same_identity(first, tables[seed]) or not first["pair"].equals(tables[seed]["pair"]):
            raise ValueError("the seeds did not score the same crops")
    columns = [f"p{g}" for g in range(NUM_GRADES)]
    probabilities = [tables[seed][columns].to_numpy(np.float64) for seed in seeds]
    mean = np.mean(probabilities, axis=0)
    out = {"as_trained": [tables[seed]["pred"].to_numpy().astype(int) for seed in seeds],
           "seed_average": [np.asarray(grades_from_probabilities(mean, ordinal=ordinal))]}
    if priors is None:
        return out

    def decode(p: np.ndarray, as_ordinal: bool) -> np.ndarray:
        return np.asarray(grades_from_probabilities(p, ordinal=as_ordinal))

    for tau in TAU_GRID[1:]:
        out[f"tau{tau:g}"] = [decode(prior_adjusted(p, priors, tau), ordinal) for p in probabilities]
        out[f"seed_average+tau{tau:g}"] = [decode(prior_adjusted(mean, priors, tau), ordinal)]
    if ordinal:
        out["mode"] = [decode(p, False) for p in probabilities]
        out["seed_average+mode"] = [decode(mean, False)]
        for tau in TAU_GRID[1:]:
            out[f"mode+tau{tau:g}"] = [decode(prior_adjusted(p, priors, tau), False) for p in probabilities]
            out[f"seed_average+mode+tau{tau:g}"] = [decode(prior_adjusted(mean, priors, tau), False)]
    return out


def decoded(paths: RunPaths, name: str, seeds: list[int], pairs, manifest, digest) -> tuple:
    """(first table, {rule: [prediction arrays]}, is ordinal) for one recipe and seed group."""
    loaded = {seed: load_predictions(paths.root, name, seed, pairs, manifest, digest) for seed in seeds}
    tables = {seed: table for seed, (table, _) in loaded.items()}
    losses = {s["loss"]["loss"] for _, summaries in loaded.values() for s in summaries}
    if len(losses) != 1:
        raise ValueError(f"{name}: its fits were trained with different losses {sorted(losses)}")
    counts = {}
    for _, summaries in loaded.values():
        for s in summaries:
            counts.setdefault(pair_name(s["held_out_folds"]), set()).add(tuple(s["train_grade_counts"]))
    if any(len(v) != 1 for v in counts.values()):
        raise ValueError(f"{name}: seeds of one fold pair were trained on different crops")
    first = tables[seeds[0]]
    priors = np.stack([training_priors(next(iter(counts[p]))) for p in first["pair"]])
    ordinal = losses == {"corn"}
    return first, apply_rules(tables, ordinal=ordinal, priors=priors), ordinal


def compare_under_rule(cfg: Cfg, treatment: str, baseline: str, seeds: list[int], rule: str) -> dict:
    """Macro-F1 of ``treatment`` minus ``baseline`` when BOTH are decoded with the same named rule and seed group.

    Used for the augmentation arms: the decoder (for example "seed_average+tau0.3"
    on seeds 0 to 2) is fixed for all arms beforehand, so that a difference
    between arms cannot come from a difference in decoding or ensemble size.
    The priors of the prior correction are the grade frequencies of the REAL
    training crops of each fit, which every arm shares. Images must be
    identical on both sides; the interval resamples participants.
    """
    paths = RunPaths(cfg)
    manifest, digest = paths.load_manifest_and_digest()
    require_folds(manifest, "Decoding rules on out-of-fold predictions")
    pairs = check_pairs(cfg)
    n_boot = int(cfg.record.bootstrap)
    t_first, t_rules, t_ordinal = decoded(paths, treatment, seeds, pairs, manifest, digest)
    b_first, b_rules, b_ordinal = decoded(paths, baseline, seeds, pairs, manifest, digest)
    if not same_identity(t_first, b_first) or not t_first["pair"].equals(b_first["pair"]):
        raise ValueError(f"{treatment} and {baseline} did not score the same crops; a matched comparison needs "
                         "identical images")
    for name, rules in ((treatment, t_rules), (baseline, b_rules)):
        if rule not in rules:
            raise ValueError(f"rule '{rule}' does not exist for {name} (rules: {sorted(rules)})")
    y_all = t_first["kl_v00"].to_numpy().astype(int)
    groups_all, pair_all = t_first["group_id"].to_numpy(), t_first["pair"].to_numpy()
    out = {"treatment": treatment, "baseline": baseline, "seeds": seeds, "rule": rule, "scopes": {}}
    for scope, mask in _scopes(t_first).items():
        index = np.flatnonzero(mask)
        y, groups = y_all[index], groups_all[index]
        t_sets, b_sets = [p[index] for p in t_rules[rule]], [p[index] for p in b_rules[rule]]

        def score(sets, rows) -> float:
            return float(np.mean([_macro_f1(y[rows], p[rows]) for p in sets]))

        def statistic(rows: np.ndarray) -> np.ndarray:
            return np.asarray([score(t_sets, rows) - score(b_sets, rows)])

        boot = cluster_bootstrap(groups, statistic, n_boot, seed=20261123)[:, 0]
        everything = np.arange(len(y))
        per_pair = {pair_name(p): score(t_sets, np.flatnonzero(pair_all[index] == pair_name(p)))
                    - score(b_sets, np.flatnonzero(pair_all[index] == pair_name(p))) for p in pairs}
        out["scopes"][scope] = {
            "crops": int(len(index)), "treatment_macro_f1": score(t_sets, everything),
            "baseline_macro_f1": score(b_sets, everything),
            "difference": score(t_sets, everything) - score(b_sets, everything),
            "ci95_participant_bootstrap": percentile_interval(boot),
            "share_of_resamples_above_zero": float((boot > 0).mean()),
            "difference_per_held_out_pair": per_pair,
            "pairs_with_positive_difference": int(sum(d > 0 for d in per_pair.values()))}
    return out


def posthoc_report(cfg: Cfg, batch_path: str | Path) -> dict:
    """Score the fixed list of decision rules for every recipe under ``posthoc`` in the batch file.

    A batch file may also list ``rule_comparisons``: pairs of recipes that are
    compared under one named rule and seed group (:func:`compare_under_rule`).
    """
    batch = load_batch(batch_path)
    paths = RunPaths(cfg)
    manifest, digest = paths.load_manifest_and_digest()
    require_folds(manifest, "Decoding rules on out-of-fold predictions")
    pairs = check_pairs(cfg)
    n_boot = int(cfg.record.bootstrap)
    out = {}
    for run in batch.get("posthoc", []):
        name, seeds = str(run["recipe"]), [int(s) for s in run["seeds"]]
        loaded = {seed: load_predictions(paths.root, name, seed, pairs, manifest, digest) for seed in seeds}
        tables = {seed: table for seed, (table, _) in loaded.items()}
        losses = {s["loss"]["loss"] for _, summaries in loaded.values() for s in summaries}
        if len(losses) != 1:
            raise ValueError(f"{name}: its fits were trained with different losses {sorted(losses)}")
        ordinal = losses == {"corn"}
        first = tables[seeds[0]]
        # Each crop gets the grade frequencies of the training set of the fit that scored it (same for every seed).
        counts = {}
        for _, summaries in loaded.values():
            for s in summaries:
                counts.setdefault(pair_name(s["held_out_folds"]), set()).add(tuple(s["train_grade_counts"]))
        if any(len(v) != 1 for v in counts.values()):
            raise ValueError(f"{name}: seeds of one fold pair were trained on different crops")
        prior_of = {pair: training_priors(next(iter(v))) for pair, v in counts.items()}
        priors = np.stack([prior_of[p] for p in first["pair"]])
        predictions = apply_rules(tables, ordinal=ordinal, priors=priors)
        RULES = rule_names(ordinal)
        y_all = first["kl_v00"].to_numpy().astype(int)
        groups_all = first["group_id"].to_numpy()
        entry = {"recipe": name, "seeds": seeds, "scopes": {}, "rules": RULES,
                 "training_priors_per_held_out_pair": {pair: [round(float(v), 5) for v in p]
                                                       for pair, p in sorted(prior_of.items())},
                 "decoding_of_averaged_probabilities": "ordinal median (thresholds with P(grade > k) > 0.5)"
                 if ordinal else "most probable grade"}
        for scope, mask in _scopes(first).items():
            index = np.flatnonzero(mask)
            y, groups = y_all[index], groups_all[index]
            scoped = {rule: [p[index] for p in predictions[rule]] for rule in RULES}

            def statistic(rows: np.ndarray, y=y, scoped=scoped, RULES=RULES) -> np.ndarray:
                values = [np.mean([_macro_f1(y[rows], p[rows]) for p in scoped[rule]]) for rule in RULES]
                return np.asarray(values)

            boot = cluster_bootstrap(groups, statistic, n_boot, seed=20261123)
            rules = {}
            for i, rule in enumerate(RULES):
                per = [classification_metrics(y, p) for p in scoped[rule]]
                difference = boot[:, i] - boot[:, 0]
                rules[rule] = {
                    "macro_f1": float(np.mean([m["macro_f1"] for m in per])),
                    "macro_f1_per_prediction_set": [float(m["macro_f1"]) for m in per],
                    "ci95_participant_bootstrap": percentile_interval(boot[:, i]),
                    "f1_per_grade": [float(np.mean([m["f1_per_grade"][g] for m in per])) for g in range(NUM_GRADES)],
                    "recall_per_grade": [float(np.mean([m["recall_per_grade"][g] for m in per]))
                                         for g in range(NUM_GRADES)],
                    "macro_f1_per_held_out_pair": {
                        pair_name(pair): float(np.mean([_macro_f1(y[first["pair"].to_numpy()[index] == pair_name(pair)],
                                                                  p[first["pair"].to_numpy()[index] == pair_name(pair)])
                                                        for p in scoped[rule]])) for pair in pairs},
                    "difference_from_as_trained": float(np.mean([m["macro_f1"] for m in per])
                                                        - np.mean([_macro_f1(y, p) for p in scoped["as_trained"]])),
                    "difference_ci95_participant_bootstrap": percentile_interval(difference),
                }
            entry["scopes"][scope] = {"crops": int(len(index)), "rules": rules}
        out[name] = entry
    report = {"evaluation": DEVELOPMENT_NOTE, "batch": batch["name"], "batch_file_sha256": _sha(Path(batch_path)),
              "manifest_sha256": digest, "tau_grid": list(TAU_GRID),
              "rule_notes": {
                  "as_trained": "the grade each fit stored; macro-F1 averaged over seeds",
                  "seed_average": "probabilities averaged over the seeds, then the recipe's own decoding; every "
                                  "contributing model was trained without the crop's fold pair",
                  "tauX": "probabilities divided by (grade frequency in the scoring fit's own training set) ** X "
                          "and renormalised, then the recipe's own decoding; macro-F1 averaged over seeds",
                  "mode": "ordinal recipes only: the most probable grade instead of the ordinal median",
                  "selection": "every candidate of the fixed grid is listed; choosing among them is a development "
                               "choice and the chosen rule's score is optimistic"},
              "not_offered": "grade offsets fitted on other pairs' out-of-fold predictions: those predictions come "
                             "from models trained on the scored pair, so such scores would not be held-out",
              "bootstrap_resamples": n_boot, "recipes": out,
              "rule_comparisons": [compare_under_rule(cfg, str(c["treatment"]), str(c["baseline"]),
                                                      [int(s) for s in c["seeds"]], str(c["rule"]))
                                   for c in batch.get("rule_comparisons", [])]}
    write_json(paths.root / f"cv_posthoc_{batch['name']}.json", report)
    return report
