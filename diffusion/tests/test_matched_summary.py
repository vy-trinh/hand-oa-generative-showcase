"""The summary step of the matched evaluation on made-up predictions. Nothing here builds or fits a model."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "vy_eval" / "matched_eval.py"


@pytest.fixture(scope="module")
def M():
    spec = importlib.util.spec_from_file_location("matched_eval_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


ARMS, SEEDS = ["base", "plus"], [1, 2, 3]


def make_run(M, run: Path, split: str, folder_of, good: dict) -> np.ndarray:
    """Two arms x three seeds on 40 participants with 3 rows each. `good[arm]` = share of rows predicted right."""
    rng = np.random.default_rng(7)
    patients = np.repeat([f"P{i:02d}" for i in range(40)], 3)
    y_true = rng.integers(0, 5, len(patients))
    M.write_json(run / M.OUT / "freeze.json", {
        "frozen_at": "2026-01-01T00:00:00+0000", "arms": ARMS, "seeds": SEEDS, "fits": {},
        "primary_comparison": "plus:base", "comparisons": [["plus", "base"]], "dose_choice": None,
        "bootstrap_resamples": 300, "bootstrap_seed": 5})
    for arm in ARMS:
        for seed in SEEDS:
            wrong = rng.random(len(y_true)) > good[arm]
            pred = np.where(wrong, (y_true + 1 + rng.integers(0, 4, len(y_true))) % 5, y_true)
            table = pd.DataFrame({"sample_id": [f"s{i}" for i in range(len(y_true))], "patient_id": patients,
                                  "kl_grade": y_true, "pred": pred})
            folder = folder_of(arm, seed)
            folder.mkdir(parents=True)
            table.to_csv(folder / f"{split}_predictions.csv", index=False, lineterminator="\n")
            M.write_json(folder / f"{split}_metrics.json", {
                "predictions_sha256": M.sha(folder / f"{split}_predictions.csv"),
                "metrics": {"macro_f1": M.macro_f1(y_true, pred)}})
    return y_true


def plain_macro_f1(y_true, y_pred) -> float:
    scores = []
    for grade in range(5):
        tp = sum(t == grade and p == grade for t, p in zip(y_true, y_pred))
        fp = sum(t != grade and p == grade for t, p in zip(y_true, y_pred))
        fn = sum(t == grade and p != grade for t, p in zip(y_true, y_pred))
        scores.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0)
    return sum(scores) / 5


def test_summary_of_test_predictions(M, tmp_path):
    y_true = make_run(M, tmp_path, "test", lambda arm, seed: M.fit_dir(tmp_path, arm, seed), {"base": 0.5, "plus": 0.9})
    M.main(["summarize", "--run", str(tmp_path)])
    summary = json.loads((tmp_path / M.OUT / "test_summary.json").read_text())
    assert summary["test_rows"] == 120 and summary["test_participants"] == 40
    assert summary["support_per_grade"] == np.bincount(y_true, minlength=5).tolist()
    for arm in ARMS:
        per_seed = [plain_macro_f1(y_true.tolist(), pd.read_csv(M.fit_dir(tmp_path, arm, s) / "test_predictions.csv")["pred"].tolist())
                    for s in SEEDS]
        assert summary["arms"][arm]["macro_f1"]["per_seed"] == pytest.approx(per_seed)
        assert summary["arms"][arm]["macro_f1"]["mean"] == pytest.approx(sum(per_seed) / 3)
        low, high = summary["arms"][arm]["macro_f1"]["ci95_participant_bootstrap"]
        assert low < summary["arms"][arm]["macro_f1"]["mean"] < high
    (c,) = summary["comparisons"]
    assert c["primary"] and (c["treatment"], c["baseline"]) == ("plus", "base")
    assert c["difference_in_mean_macro_f1"] == pytest.approx(
        summary["arms"]["plus"]["macro_f1"]["mean"] - summary["arms"]["base"]["macro_f1"]["mean"])
    assert c["ci95_participant_bootstrap"][0] > 0 and not c["interval_includes_zero"]      # 0.9 against 0.5 right
    assert summary["table_markdown"].splitlines()[0] == "| Strategy | Macro F1 | KL1 F1 | KL3 F1 | KL4 F1 |"
    assert "test rows" in summary["split"]


def test_two_equal_arms_give_an_interval_that_includes_zero(M, tmp_path):
    make_run(M, tmp_path, "test", lambda arm, seed: M.fit_dir(tmp_path, arm, seed), {"base": 0.7, "plus": 0.7})
    M.main(["summarize", "--run", str(tmp_path)])
    (c,) = json.loads((tmp_path / M.OUT / "test_summary.json").read_text())["comparisons"]
    assert c["interval_includes_zero"] and c["ci95_participant_bootstrap"][0] <= 0 <= c["ci95_participant_bootstrap"][1]


def test_rehearsal_reads_validation_files_only_and_is_labelled(M, tmp_path):
    base = tmp_path / M.OUT
    make_run(M, tmp_path, "val", lambda arm, seed: base / M.REHEARSAL / "attempt1" / arm / f"seed{seed}", {"base": 0.5, "plus": 0.9})
    M.main(["summarize", "--run", str(tmp_path), "--rehearsal", "attempt1"])
    summary = json.loads((base / M.REHEARSAL / "attempt1" / "summary.json").read_text())
    assert summary["split"].startswith("VALIDATION rows") and "NOT a result" in summary["split"]
    assert summary["val_rows"] == 120 and "test_rows" not in summary
    assert not (base / "test_summary.json").exists()                  # a rehearsal never writes the result file
    assert not list(base.glob("fits/*/seed*/test_*"))
    with pytest.raises(FileNotFoundError):                            # and the real summary finds no test predictions
        M.main(["summarize", "--run", str(tmp_path)])


def test_summary_refuses_predictions_changed_after_scoring(M, tmp_path):
    make_run(M, tmp_path, "test", lambda arm, seed: M.fit_dir(tmp_path, arm, seed), {"base": 0.5, "plus": 0.9})
    target = M.fit_dir(tmp_path, "plus", 2) / "test_predictions.csv"
    table = pd.read_csv(target)
    table.loc[0, "pred"] = (table.loc[0, "pred"] + 1) % 5
    table.to_csv(target, index=False, lineterminator="\n")
    with pytest.raises(RuntimeError, match="changed after they were written"):
        M.main(["summarize", "--run", str(tmp_path)])


def test_dry_run_limits_separate_rounding_from_a_wrong_checkpoint(M):
    # Run plan, amendment A6. Measured on validation rows (job 8987675): the same weights scored in another process
    # differ by at most 0.0021 per probability and in at most 2 of 1,108 grades; a checkpoint of another seed of the
    # same arm differs by at least 0.767 and in at least 109 grades. A change of either limit must be deliberate.
    assert M.PROBABILITY_TOLERANCE == 0.01 and 0.0021 < M.PROBABILITY_TOLERANCE < 0.767
    assert M.PREDICTION_TOLERANCE == 0.005 and 2 < int(M.PREDICTION_TOLERANCE * 1108) < 109
