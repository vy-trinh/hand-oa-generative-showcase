"""Metrics and intervals of scripts/proposal/pc_tables.py on made-up predictions. Nothing is fitted."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("pc_tables", ROOT / "scripts" / "proposal" / "pc_tables.py")
T = importlib.util.module_from_spec(spec)
sys.modules["pc_tables"] = T
spec.loader.exec_module(T)


def made_up(n=600, seed=0, noise=0.35):
    rng = np.random.default_rng(seed)
    y = rng.choice(5, size=n, p=[0.6, 0.15, 0.19, 0.04, 0.02])
    pred = np.where(rng.random(n) < noise, np.clip(y + rng.integers(-1, 2, n), 0, 4), y)
    return y, pred


def test_per_grade_values_by_hand():
    cm = np.array([[8, 2, 0, 0, 0], [1, 3, 1, 0, 0], [0, 2, 6, 0, 0], [0, 0, 1, 1, 0], [0, 0, 0, 0, 0]])
    g = T.per_grade(cm)
    assert g["support"].tolist() == [10, 5, 8, 2, 0] and g["predicted"].tolist() == [9, 7, 8, 1, 0]
    assert np.allclose(g["recall"], [0.8, 0.6, 0.75, 0.5, 0.0]) and np.allclose(g["precision"], [8 / 9, 3 / 7, 0.75, 1.0, 0.0])
    assert np.allclose(g["f1"], [16 / 19, 6 / 12, 12 / 16, 2 / 3, 0.0])          # a grade with no row at all counts 0
    assert np.isclose(T.macro_f1(cm), np.mean([16 / 19, 0.5, 0.75, 2 / 3, 0.0])) and np.isclose(T.accuracy(cm), 18 / 25)


def test_quadratic_kappa_limits_and_a_hand_value():
    perfect = np.diag([5, 4, 3, 2, 1])
    assert np.isclose(T.quadratic_kappa(perfect), 1.0)
    two = np.zeros((5, 5)); two[0, 0], two[0, 1], two[1, 0], two[1, 1] = 3, 1, 1, 3      # only grades 0 and 1 occur
    # weights are (i-j)^2/16: observed 2/16, chance sum(w E) = 2 * (4*4/8)/16 = 4/16, so kappa = 1 - 2/4
    assert np.isclose(T.quadratic_kappa(two), 0.5)
    constant = np.zeros((5, 5)); constant[:, 0] = [10, 5, 3, 1, 1]                           # everything predicted KL0
    assert np.isclose(T.quadratic_kappa(constant), 0.0)


def test_the_values_agree_with_scikit_learn_when_it_is_installed():
    metrics = pytest.importorskip("sklearn.metrics")
    y, pred = made_up()
    cm = T.confusion(y, pred)
    assert np.array_equal(cm, metrics.confusion_matrix(y, pred, labels=range(5)))
    assert np.isclose(T.macro_f1(cm), metrics.f1_score(y, pred, average="macro", labels=range(5), zero_division=0))
    assert np.isclose(T.quadratic_kappa(cm), metrics.cohen_kappa_score(y, pred, weights="quadratic", labels=range(5)))
    p, r, f, s = metrics.precision_recall_fscore_support(y, pred, labels=range(5), zero_division=0)
    g = T.per_grade(cm)
    assert np.allclose(g["precision"], p) and np.allclose(g["recall"], r) and np.allclose(g["f1"], f) and (g["support"] == s).all()


def test_a_weighted_matrix_is_the_matrix_of_the_resampled_rows():
    y, pred = made_up(n=200)
    participants = np.repeat(np.arange(50), 4)
    w = T.bootstrap_weights(participants, resamples=5, seed=3)
    assert w.shape == (5, 200) and (w.sum(1) == 200).all()            # every participant brings 4 rows, 50 draws
    assert (w.reshape(5, 50, 4) == w.reshape(5, 50, 4)[:, :, :1]).all()   # the rows of a participant go together
    stack = T.confusion(y, pred, w)
    rows = np.repeat(np.arange(200), w[2].astype(int))
    assert np.array_equal(stack[2], T.confusion(y[rows], pred[rows]))
    assert np.array_equal(T.bootstrap_weights(participants, 5, 3), w)   # seeded


def data_for(arms, seeds=(42, 43, 44), n=800):
    y, _ = made_up(n=n, seed=1)
    pred = {}
    for k, (arm, noise) in enumerate(arms.items()):
        for s in seeds:
            pred[(arm, s)] = made_up(n=n, seed=1, noise=noise)[1] if False else np.where(
                np.random.default_rng(100 * k + s).random(n) < noise, np.clip(y + 1, 0, 4), y)
    return {"y": y, "participants": np.repeat(np.arange(n // 4), 4), "rows": n, "pred": pred}


def test_comparisons_intervals_and_the_family():
    arms = {"better": 0.10, "worse": 0.45, "same_as_worse": 0.45}
    data = data_for(arms)
    data["pred"].update({("same_as_worse", s): data["pred"][("worse", s)] for s in (42, 43, 44)})
    comparisons = [["better", "worse", "a clear difference"], ["same_as_worse", "worse", "identical predictions"]]
    t = T.tables_for(data, list(arms), [42, 43, 44], comparisons, resamples=400, seed=5)
    clear, same = t["comparisons"]
    assert clear["difference"] > 0.1 and clear["interval95"][0] > 0 and not clear["interval_includes_zero"]
    assert clear["seeds_with_the_treatment_higher"] == 3 and "excludes zero" in clear["wording"]
    assert same["difference"] == 0 and same["interval95"] == [0.0, 0.0] and same["wording"] == T.WORDING_ZERO
    width = lambda c, k: c[k][1] - c[k][0]
    assert width(clear, "simultaneous_interval95") >= width(clear, "interval95") * 0.9
    assert t["family"]["comparisons"] == 2 and t["family"]["max_t_critical_value"] >= 1.9
    arm = t["arms"]["better"]
    assert np.isclose(arm["mean"]["macro_f1"], np.mean([arm["per_seed"][str(s)]["macro_f1"] for s in (42, 43, 44)]))
    assert np.array(arm["confusion_matrix_summed_over_seeds"]).sum() == 3 * 800 and sum(arm["support"]) == 800
    assert T.tables_for(data, list(arms), [42, 43, 44], comparisons, resamples=400, seed=5) == t          # reproducible
    text = T.markdown(t, "test", {})
    assert "Test rows" in text and "QWK" in text and "Recall" in text and "Precision" in text
