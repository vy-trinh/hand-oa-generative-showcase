"""scripts/check_sharp_run.py on made-up files: the stricter sharpness band reuses stored check values. Nothing is fitted."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_sharp_run.py"


@pytest.fixture(scope="module")
def C():
    spec = importlib.util.spec_from_file_location("check_sharp_run_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stored_pool(C, first: Path) -> dict:
    """A first-run pool record of 12 edits, written the way the pipeline writes it, and pins that describe it."""
    pool = first / "synthetic_v"
    pool.mkdir(parents=True)
    ratio = np.array([0.45, 0.6, 0.79, 0.8, 0.9, 1.0, 1.1, 1.25, 1.3, 2.1, 0.95, 1.05], dtype=np.float32)
    table = pd.DataFrame({
        "index": np.arange(12), "source_file": [f"p{i}_dip2.png" for i in range(12)], "source_grade": [0, 1] * 6,
        "target_grade": [3] * 6 + [4] * 6, "seed": np.arange(12) + 100, "proxy_grade": [3] * 6 + [4] * 6,
        "proxy_grade_of_source": [0] * 12, "proxy_p_requested": np.round(np.linspace(0.3, 0.9, 12), 6),
        "outside_band_ssim": np.full(12, 0.999, np.float32), "inside_band_change": np.linspace(0.05, 0.1, 12).astype(np.float32),
        "editable_pixels": 5000, "sharpness_ratio": ratio, "distance_to_own_source": np.full(12, 0.1, np.float32),
        "distance_to_nearest_other_training_crop": np.full(12, 0.2, np.float32)})
    table["check_proxy_agrees"] = [True] * 11 + [False]
    table["check_source_not_already_target"] = True
    table["check_outside_band_kept"] = True
    table["check_nearer_to_own_source"] = True
    table["check_sharpness_in_range"] = (table["sharpness_ratio"] >= 0.5) & (table["sharpness_ratio"] <= 2.0)
    table["accepted"] = table[C.CHECKS].all(axis=1)
    table.to_csv(pool / "checks.csv", index=False, lineterminator="\n")
    by_grade = {}
    for grade, block in table.groupby("target_grade"):
        accepted = block[block["accepted"]]
        by_grade[str(grade)] = {
            "candidates": len(block), "accepted": len(accepted),
            "passed_sharpness_in_range": int(block["check_sharpness_in_range"].sum()),
            "accepted_by_source_grade": {str(g): int((accepted["source_grade"] == g).sum()) for g in (0, 1)},
            "distinct_sources_among_accepted": int(accepted["source_file"].nunique())}
    record = {"candidates": 12, "accepted": int(table["accepted"].sum()), "by_requested_grade": by_grade,
              "thresholds": {"min_outside_band_ssim": 0.8, "sharpness_ratio": [0.5, 2.0]}, "settings": {"strength": 0.45},
              "mask": "band_foreground", "proxy_classifier": {"checkpoint_sha256": "proxy"}, "images_sha256": "images",
              "metadata_sha256": "metadata", "checks_sha256": sha(pool / "checks.csv"), "manifest_sha256": "manifest",
              "preprocessing": {"image_size": 128}}
    (pool / "checks.json").write_text(json.dumps(record, indent=1) + "\n")
    # the band 0.8-1.25 keeps ratios 0.8, 0.9, 1.0 of grade 3 and 1.1, 1.25, 0.95 of grade 4 (the 12th edit fails the proxy)
    return {"task": "test", "variant": "v", "pool_edits": 12, "min_outside_band_ssim": 0.8,
            "sharpness_ratio": {"first_run": [0.5, 2.0], "this_run": [0.8, 1.25]}, "accepted_expected": {"3": 3, "4": 3},
            "sha256": {"first_run_checks_csv": sha(pool / "checks.csv"), "first_run_checks_json": sha(pool / "checks.json"),
                       "pool_images_npy": "images", "pool_metadata_csv": "metadata", "proxy_best_pt": "proxy",
                       "manifest": "manifest"}}


def run(C, command: str, pins: Path, first: Path, new: Path, out: Path) -> dict:
    code = C.main([command, "--pins", str(pins), "--first", str(first), "--run", str(new), "--out", str(out)])
    result = json.loads(out.read_text())
    assert (code == 0) == result["all_passed"]
    return result


def test_the_new_check_file_is_the_stored_one_with_one_band_changed(C, tmp_path):
    first, new, pins_file = tmp_path / "first", tmp_path / "new", tmp_path / "pins.json"
    pins_file.write_text(json.dumps(stored_pool(C, first)))
    stored = (first / "synthetic_v" / "checks.csv").read_text()
    assert C.rethreshold_text(stored, [0.5, 2.0])[0] == stored          # the stored band gives the stored file back
    assert run(C, "rethreshold", pins_file, first, new, tmp_path / "r.json")["accepted"] == {"3": 3, "4": 3}
    written = (new / "synthetic_v" / "checks.csv").read_text().splitlines()
    for before, after in zip(stored.splitlines(), written):
        assert before.rsplit(",", 2)[0] == after.rsplit(",", 2)[0]       # every stored value is kept as its text
    table = pd.read_csv(new / "synthetic_v" / "checks.csv")
    assert list(table.loc[table["accepted"], "index"]) == [3, 4, 5, 6, 7, 10]      # both bounds belong to the band
    record = json.loads((new / "synthetic_v" / "checks.json").read_text())
    assert record["thresholds"]["sharpness_ratio"] == [0.8, 1.25] and record["accepted"] == 6
    assert record["checks_sha256"] == sha(new / "synthetic_v" / "checks.csv") and "derived_from" in record
    assert sha(first / "synthetic_v" / "checks.csv") == json.loads(pins_file.read_text())["sha256"]["first_run_checks_csv"]
    result = run(C, "pool", pins_file, first, new, tmp_path / "p.json")
    assert result["all_passed"] and result["measurements_identical_to_the_stored_ones"]
    assert result["removed_by_the_new_band"] == {"below": {"3": 2, "4": 0}, "above": {"3": 0, "4": 1}}
    with pytest.raises(FileExistsError):                                 # written once
        C.main(["rethreshold", "--pins", str(pins_file), "--first", str(first), "--run", str(new)])


def test_the_comparison_notices_a_change_in_another_check_and_a_changed_stored_file(C, tmp_path):
    first, new, pins_file = tmp_path / "first", tmp_path / "new", tmp_path / "pins.json"
    pins_file.write_text(json.dumps(stored_pool(C, first)))
    run(C, "rethreshold", pins_file, first, new, tmp_path / "r.json")
    path = new / "synthetic_v" / "checks.csv"
    table = pd.read_csv(path)
    table.loc[11, "check_proxy_agrees"] = True                            # the one edit the proxy had refused
    table.loc[11, "accepted"] = False
    table.to_csv(path, index=False, lineterminator="\n")
    failed = run(C, "pool", pins_file, first, new, tmp_path / "p.json")["failed"]
    assert any(name.startswith("check_proxy_agrees") for name in failed)
    # a stored file that is not the pinned one: nothing is written
    other_first, other_new = tmp_path / "first2", tmp_path / "new2"
    stored_pool(C, other_first)
    text = (other_first / "synthetic_v" / "checks.csv").read_text().replace("0.999", "0.998", 1)
    (other_first / "synthetic_v" / "checks.csv").write_text(text)
    assert not run(C, "rethreshold", pins_file, other_first, other_new, tmp_path / "r2.json")["all_passed"]
    assert not (other_new / "synthetic_v").exists()


def test_validation_readout_from_predictions(C, tmp_path):
    first, new, pins_file = tmp_path / "first", tmp_path / "new", tmp_path / "pins.json"
    pins = {"existing_arms": ["real_os", "syn_d1"], "arm": "syn_sharp_d1", "seeds": [1, 2],
            "bootstrap": {"resamples": 200, "seed": 3}}
    pins_file.write_text(json.dumps(pins))
    rng = np.random.default_rng(0)
    patients = np.repeat(np.arange(30), 4)
    y_true = rng.integers(0, 5, len(patients))
    good = {"real_os": 0.5, "syn_d1": 0.5, "syn_sharp_d1": 0.9}
    for arm, share in good.items():
        for seed in pins["seeds"]:
            wrong = rng.random(len(y_true)) > share
            pred = np.where(wrong, (y_true + 1) % 5, y_true)
            folder = C.fit_folder(new if arm == pins["arm"] else first, arm, seed)
            folder.mkdir(parents=True)
            pd.DataFrame({"sample_id": [f"s{i}" for i in range(len(y_true))], "patient_id": patients, "kl_grade": y_true,
                          "pred": pred}).to_csv(folder / "val_predictions.csv", index=False, lineterminator="\n")
            f1 = C.f1_per_grade(y_true, pred)
            (folder / "report.json").write_text(json.dumps({
                "val_predictions_sha256": sha(folder / "val_predictions.csv"), "best_epoch": 7, "epochs_run": 20,
                "train_samples": 100, "added_crops": {"added_rows": 0},
                "val_metrics_of_the_saved_weights": {"macro_f1": float(f1.mean()),
                                                     "per_class_f1": {f"KL{g}": float(f1[g]) for g in range(5)}}}))
    result = run(C, "readout", pins_file, first, new, tmp_path / "out.json")
    assert result["all_passed"] and result["validation_rows"] == 120 and result["validation_participants"] == 30
    arms = result["arms"]
    assert arms["syn_sharp_d1"]["macro_f1"]["mean"] == pytest.approx(np.mean(arms["syn_sharp_d1"]["macro_f1"]["per_seed"]))
    assert [c["baseline"] for c in result["comparisons"]] == ["real_os", "syn_d1"]
    first_comparison = result["comparisons"][0]
    assert first_comparison["difference_in_mean_validation_macro_f1"] == pytest.approx(
        arms["syn_sharp_d1"]["macro_f1"]["mean"] - arms["real_os"]["macro_f1"]["mean"])
    assert first_comparison["ci95_participant_bootstrap"][0] > 0 and not first_comparison["interval_includes_zero"]
    assert "Validation rows only" in result["note"] and result["table_markdown"].count("\n") == 4
    # a stored metric that the predictions do not give is noticed
    report_path = C.fit_folder(new, "syn_sharp_d1", 1) / "report.json"
    report = json.loads(report_path.read_text())
    report["val_metrics_of_the_saved_weights"]["macro_f1"] += 0.01
    report_path.write_text(json.dumps(report))
    assert not run(C, "readout", pins_file, first, new, tmp_path / "out2.json")["all_passed"]


def test_raw_flag_lists_may_differ_only_in_the_values_of_named_flags(C):
    # Regression (closing job 8988610): the raw flag list of a fit names the added-crops file and the tag, so two of its
    # values differ by plan between this task's arm and the first run's arm. Any other difference must be noticed.
    first = ["--backbone", "densenet121", "--lr", "0.00008", "--synthetic-manifest", "/a/export/syn_d1/m.csv", "--seed", "42",
             "--tag", "syn_d1"]
    mine = [*first[:5], "/b/export/syn_sharp_d1/m.csv", "--seed", "42", "--tag", "syn_sharp_d1"]
    assert C.flag_differences(mine, first) == ["--synthetic-manifest", "--tag"]
    assert C.flag_differences(first, first) == []
    changed_lr = list(mine)
    changed_lr[3] = "0.0001"
    assert C.flag_differences(changed_lr, first) == ["--lr", "--synthetic-manifest", "--tag"]      # named, so the check fails
    assert C.flag_differences([*mine, "--epochs", "10"], first) is None                             # another length
    renamed = list(mine)
    renamed[2] = "--weight-decay"
    assert C.flag_differences(renamed, first) is None                                               # a flag itself differs
