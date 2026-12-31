"""Seed averaging on stored out-of-fold probabilities, and the offset-fitting step kept for a nested procedure."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from hoagen import cv, posthoc
from test_record import record_cfg


def synthetic(n: int = 1500, undercall: int = 3, seed: int = 0):
    """Grade probabilities that are informative but under-call one rare grade."""
    rng = np.random.default_rng(seed)
    y = rng.choice(5, n, p=[0.6, 0.15, 0.17, 0.04, 0.04])
    logits = rng.normal(0, 1.0, (n, 5))
    logits[np.arange(n), y] += 2.5
    logits[:, undercall] -= 2.0
    p = np.exp(logits - logits.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True), y


def test_offsets_raise_an_undercalled_grade_and_never_lower_the_fitting_score():
    p, y = synthetic()
    log_p = posthoc.log_probabilities(p)
    offsets = posthoc.fit_offsets(log_p, y)
    assert offsets[0] == 0.0 and offsets[3] > 0.5
    assert set(np.round(offsets, 2)) <= set(posthoc.OFFSET_GRID)
    assert cv._macro_f1(y, (log_p + offsets).argmax(1)) > cv._macro_f1(y, log_p.argmax(1)) + 0.02
    assert np.array_equal(offsets, posthoc.fit_offsets(log_p, y))                 # deterministic


def test_offsets_stay_zero_when_the_plain_rule_is_already_right():
    y = np.tile(np.arange(5), 40)
    p = np.full((200, 5), 0.02)
    p[np.arange(200), y] = 0.92
    assert not posthoc.fit_offsets(posthoc.log_probabilities(p), y).any()


def test_no_offset_rule_is_applied_to_stored_predictions():
    # Offsets fitted on other pairs' out-of-fold predictions are not separated from the scored pair
    # (those predictions come from models trained on it), so the report offers no such rule.
    assert posthoc.RULES == ("as_trained", "seed_average")
    assert not hasattr(posthoc, "cross_fitted_offsets")


@pytest.fixture(scope="module")
def two_seeds(cfg, audited):
    for seed in (0, 1):
        cv.run_recipe(record_cfg(cfg, "record.name=P", f"seed={seed}"), torch.device("cpu"))
    return Path(cfg.run_dir)


def test_report_scores_every_rule_out_of_fold(cfg, two_seeds, tmp_path):
    batch = tmp_path / "batch.yaml"
    batch.write_text(yaml.safe_dump({"name": "unit_posthoc", "runs": [],
                                     "posthoc": [{"recipe": "P", "seeds": [0, 1]}]}))
    c = record_cfg(cfg, "record.name=P")
    report = posthoc.posthoc_report(c, batch)
    assert report["evaluation"] == cv.DEVELOPMENT_NOTE
    assert report["recipes"]["P"]["rules"] == posthoc.rule_names(False)
    scopes = report["recipes"]["P"]["scopes"]
    assert set(scopes) == {"dip2+dip3", "dip2"}
    rules = scopes["dip2+dip3"]["rules"]
    assert len(rules["as_trained"]["macro_f1_per_prediction_set"]) == 2          # one per seed
    assert len(rules["seed_average"]["macro_f1_per_prediction_set"]) == 1        # one averaged prediction
    assert rules["as_trained"]["difference_from_as_trained"] == 0.0
    assert rules["as_trained"]["difference_ci95_participant_bootstrap"] == [0.0, 0.0]
    # "as_trained" is exactly what cv-report gives for the same fits.
    manifest, digest = cv.RunPaths(c).load_manifest_and_digest()
    summary, tables = cv.summarise_recipe(two_seeds, "P", [0, 1], cv.check_pairs(c), 10, manifest, digest)
    assert np.isclose(rules["as_trained"]["macro_f1"], summary["scopes"]["dip2+dip3"]["macro_f1"]["mean"])
    # The seed average is the argmax of the mean probabilities.
    columns = [f"p{g}" for g in range(5)]
    mean = (tables[0][columns].to_numpy() + tables[1][columns].to_numpy()) / 2
    assert np.isclose(rules["seed_average"]["macro_f1"],
                      cv._macro_f1(tables[0]["kl_v00"].to_numpy(), mean.argmax(1)))
    assert set(rules) == set(posthoc.rule_names(False)) and "offsets_used" not in report["recipes"]["P"]
    assert "not_offered" in report and report["tau_grid"] == [0.0, 0.1, 0.2, 0.3, 0.5]
    # The prior-corrected rule uses the training counts of the fit that scored each crop, nothing else.
    priors = np.stack([posthoc.training_priors(cv.read_json(
        two_seeds / "cv" / "P" / "seed0" / f"pair_{p}" / "summary.json")["train_grade_counts"])
        for p in tables[0]["pair"]])
    y = tables[0]["kl_v00"].to_numpy()
    expected = [cv._macro_f1(y, posthoc.prior_adjusted(tables[s][columns].to_numpy(), priors, 0.5).argmax(1))
                for s in (0, 1)]
    assert np.allclose(rules["tau0.5"]["macro_f1_per_prediction_set"], expected)
    assert np.isclose(rules["seed_average+tau0.3"]["macro_f1"],
                      cv._macro_f1(y, posthoc.prior_adjusted(mean, priors, 0.3).argmax(1)))
    assert set(report["recipes"]["P"]["training_priors_per_held_out_pair"]) == {"2-3", "4-5", "6-7", "8-9"}
    assert (two_seeds / "cv_posthoc_unit_posthoc.json").exists()


def test_seed_average_decodes_an_ordinal_recipe_with_the_ordinal_median():
    import pandas as pd

    files = [f"f{i}" for i in range(4)]
    base = {"file": files, "pid": [1, 2, 3, 4], "group_id": [1, 2, 3, 4], "joint": ["dip2"] * 4, "fold": [2, 2, 3, 3],
            "kl_v00": [0, 2, 2, 4], "pair": ["2-3"] * 4, "pred": [0, 2, 2, 4]}
    a = pd.DataFrame(dict(base, p0=[0.5, 0.4, 0.1, 0.0], p1=[0.5, 0.0, 0.1, 0.0], p2=[0.0, 0.1, 0.6, 0.0],
                          p3=[0.0, 0.1, 0.1, 0.2], p4=[0.0, 0.4, 0.1, 0.8]))
    b = pd.DataFrame(dict(base, p0=[0.7, 0.4, 0.1, 0.0], p1=[0.3, 0.1, 0.1, 0.0], p2=[0.0, 0.0, 0.6, 0.0],
                          p3=[0.0, 0.1, 0.1, 0.2], p4=[0.0, 0.4, 0.1, 0.8]))
    plain = posthoc.apply_rules({0: a, 1: b}, ordinal=False)["seed_average"][0]
    ordinal = posthoc.apply_rules({0: a, 1: b}, ordinal=True)["seed_average"][0]
    assert plain.tolist() == [0, 0, 2, 4]            # crop 1: grades 0 and 4 tie at 0.4, argmax takes the first
    assert ordinal.tolist() == [0, 2, 2, 4]          # crop 1: P(>0) = 0.6, P(>1) = 0.55, P(>2) = 0.5 -> grade 2


def test_prior_correction_only_reweights_by_the_training_frequencies():
    p = np.array([[0.50, 0.10, 0.25, 0.10, 0.05], [0.2, 0.2, 0.2, 0.2, 0.2]])
    priors = np.tile(posthoc.training_priors([640, 130, 190, 12, 10]), (2, 1))
    assert np.allclose(priors.sum(1), 1.0) and np.all(priors > 0)
    assert np.allclose(posthoc.prior_adjusted(p, priors, 0.0), p)                  # tau 0 changes nothing
    q = posthoc.prior_adjusted(p, priors, 0.5)
    assert np.allclose(q.sum(1), 1.0)
    assert q[0, 3] > p[0, 3] and q[0, 0] < p[0, 0]                                  # rare grade up, common grade down
    assert q[1].argmax() == 4                                                       # a tie goes to the rarest grade
    assert np.allclose(q[0] / q[0, 0], (p[0] / priors[0] ** 0.5) / (p[0, 0] / priors[0, 0] ** 0.5))
    assert posthoc.training_priors([10, 0, 0, 0, 0])[1] > 0                         # a grade never seen is not divided by 0
    assert posthoc.rule_names(False) == ["as_trained", "seed_average", "tau0.1", "tau0.2", "tau0.3", "tau0.5",
                                         "seed_average+tau0.1", "seed_average+tau0.2", "seed_average+tau0.3",
                                         "seed_average+tau0.5"]
    assert len(posthoc.rule_names(True)) == 20 and "seed_average+mode+tau0.2" in posthoc.rule_names(True)


def test_ordinal_recipes_report_median_and_mode_decoding_separately(cfg, two_seeds, tmp_path):
    for seed in (0, 1):
        cv.run_recipe(record_cfg(cfg, "record.name=Pc", f"seed={seed}", "record.loss=corn"), torch.device("cpu"))
    batch = tmp_path / "batch.yaml"
    batch.write_text(yaml.safe_dump({"name": "unit_ordinal", "runs": [], "posthoc": [{"recipe": "Pc", "seeds": [0, 1]}]}))
    c = record_cfg(cfg, "record.name=Pc")
    report = posthoc.posthoc_report(c, batch)
    entry = report["recipes"]["Pc"]
    assert entry["rules"] == posthoc.rule_names(True) and "ordinal median" in entry["decoding_of_averaged_probabilities"]
    rules = entry["scopes"]["dip2+dip3"]["rules"]
    manifest, digest = cv.RunPaths(c).load_manifest_and_digest()
    _, tables = cv.summarise_recipe(two_seeds, "Pc", [0, 1], cv.check_pairs(c), 10, manifest, digest)
    columns = [f"p{g}" for g in range(5)]
    y = tables[0]["kl_v00"].to_numpy()
    mode = [cv._macro_f1(y, tables[s][columns].to_numpy().argmax(1)) for s in (0, 1)]
    assert np.allclose(rules["mode"]["macro_f1_per_prediction_set"], mode)
    mean = (tables[0][columns].to_numpy() + tables[1][columns].to_numpy()) / 2
    assert np.isclose(rules["seed_average"]["macro_f1"],
                      cv._macro_f1(y, np.asarray(cv.grades_from_probabilities(mean, ordinal=True))))
    assert np.isclose(rules["seed_average+mode"]["macro_f1"], cv._macro_f1(y, mean.argmax(1)))


def test_two_recipes_are_compared_under_one_named_rule(cfg, two_seeds, tmp_path):
    for seed in (0, 1):
        cv.run_recipe(record_cfg(cfg, "record.name=Q", f"seed={seed}", "record.sample_multipliers={3: 2, 4: 2}"),
                      torch.device("cpu"))
    batch = tmp_path / "batch.yaml"
    rule = "seed_average+tau0.3"
    batch.write_text(yaml.safe_dump({
        "name": "unit_rule", "runs": [], "posthoc": [{"recipe": "P", "seeds": [0, 1]}, {"recipe": "Q", "seeds": [0, 1]}],
        "rule_comparisons": [{"treatment": "Q", "baseline": "P", "seeds": [0, 1], "rule": rule},
                             {"treatment": "P", "baseline": "P", "seeds": [0, 1], "rule": rule},
                             {"treatment": "Q", "baseline": "P", "seeds": [0, 1], "rule": "as_trained"}]}))
    c = record_cfg(cfg, "record.name=P")
    report = posthoc.posthoc_report(c, batch)
    first, same, plain = report["rule_comparisons"]
    scope = first["scopes"]["dip2+dip3"]
    p = report["recipes"]["P"]["scopes"]["dip2+dip3"]["rules"][rule]["macro_f1"]
    q = report["recipes"]["Q"]["scopes"]["dip2+dip3"]["rules"][rule]["macro_f1"]
    assert first["rule"] == rule and first["seeds"] == [0, 1]
    assert np.isclose(scope["treatment_macro_f1"], q) and np.isclose(scope["baseline_macro_f1"], p)
    assert np.isclose(scope["difference"], q - p)
    low, high = scope["ci95_participant_bootstrap"]
    assert low <= high and set(scope["difference_per_held_out_pair"]) == {"2-3", "4-5", "6-7", "8-9"}
    assert same["scopes"]["dip2+dip3"]["difference"] == 0.0                      # a recipe against itself
    assert same["scopes"]["dip2+dip3"]["ci95_participant_bootstrap"] == [0.0, 0.0]
    # Under "as_trained" the comparison is the plain seed-averaged difference that cv-report gives.
    manifest, digest = cv.RunPaths(c).load_manifest_and_digest()
    pairs = cv.check_pairs(c)
    _, tp = cv.summarise_recipe(two_seeds, "P", [0, 1], pairs, 10, manifest, digest)
    _, tq = cv.summarise_recipe(two_seeds, "Q", [0, 1], pairs, 10, manifest, digest)
    assert np.isclose(plain["scopes"]["dip2+dip3"]["difference"], cv.compare(tq, tp, "dip2+dip3", pairs, 10)["difference"])
    # The priors of the correction come from the REAL training counts, which the two recipes share.
    with pytest.raises(ValueError, match="does not exist"):
        posthoc.compare_under_rule(c, "Q", "P", [0, 1], "seed_average+tau0.4")
