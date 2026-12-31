"""The checks on fits that the proposal experiments reuse (scripts/proposal/pc_reuse.py). Made-up fit folders."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("pc_reuse", ROOT / "scripts" / "proposal" / "pc_reuse.py")
R = importlib.util.module_from_spec(spec)
sys.modules["pc_reuse"] = R
spec.loader.exec_module(R)
RECIPE = "r" * 64


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_fit(folder: Path, arm: str, seed: int, added: dict, train_samples: int, **changes) -> Path:
    """A finished fit as scripts/vy_eval/matched_eval.py leaves it (the fields the checks read)."""
    folder.mkdir(parents=True)
    (folder / "model.pt").write_bytes(f"weights of {arm} {seed}".encode())
    (folder / "val_predictions.csv").write_text("sample_id,pred\na,0\n")
    report = {"arm": arm, "seed": seed, "preflight_epoch_limit": None, "recipe_sha256": RECIPE, "vy_commit": R.VY_COMMIT,
              "source_manifest_sha256": R.EXPECTED_SOURCE_MANIFEST, "model_sha256": digest(folder / "model.pt"),
              "val_predictions_sha256": digest(folder / "val_predictions.csv"),
              "confusion_cells_that_differ_from_the_selected_epoch": 0, "epochs_planned": 45, "added_crops": added,
              "train_samples": train_samples, "synthetic_count": added.get("added_rows", 0),
              "synthetic_repeat": {"3": 1, "4": 1} if added.get("added_rows") else {},
              "fingerprint": "f" * 64, "environment": {"device": "NVIDIA L40S"}, "finished_at": "2026-11-27T12:00:00-0500",
              "best_epoch": 9, "epochs_run": 27, "val_metrics_of_the_saved_weights": {"macro_f1": 0.64}}
    report.update(changes)
    (folder / "report.json").write_text(json.dumps(report))
    (folder / "DONE").write_text("done\n")
    return folder


def export_csv(tmp_path: Path, name: str) -> dict:
    csv = tmp_path / f"{name}.csv"
    csv.write_text("image_path,target_kl,source_split\nx.png,3,train\n")
    return {"export": name, "kind": "duplicate", "csv": str(csv), "csv_sha256": digest(csv), "added_rows": 287,
            "added_rows_per_grade": {"3": 158, "4": 129}}


def test_a_real_only_fit_passes_with_the_entry_the_runner_writes_for_no_added_crops(tmp_path):
    """The runner records {"export": None, "added_rows": 0} for a real-only fit; that is the stored `real_os` case."""
    fit = make_fit(tmp_path / "real_os" / "seed42", "real_os", 42, {"added_rows": 0, "export": None}, 11536)
    record = R.check_fit("real_os", 42, fit, None, RECIPE)
    assert record["passed"] and record["checks"]["adds_no_crops"] and record["export_csv_sha256"] is None
    assert record["test_predictions_of_20261127"] is None
    (fit / "test_predictions.csv").write_text("sample_id,pred\nt,1\n")
    assert R.check_fit("real_os", 42, fit, None, RECIPE)["test_predictions_of_20261127"]["sha256"] == digest(fit / "test_predictions.csv")


def test_a_fit_called_real_only_that_added_crops_is_refused(tmp_path):
    added = export_csv(tmp_path, "dup_d1")
    augmented = make_fit(tmp_path / "a" / "seed42", "real_os", 42, added, 11823)
    record = R.check_fit("real_os", 42, augmented, None, RECIPE)
    assert not record["passed"] and not record["checks"]["adds_no_crops"]
    # each sign alone is enough: rows in the record, an export hash, a synthetic count, or more train items
    for k, (entry, samples, extra) in enumerate([({"added_rows": 5, "export": None}, 11536, {}),
                                                  ({"added_rows": 0, "export": "x", "csv_sha256": "c" * 64}, 11536, {}),
                                                  ({"added_rows": 0, "export": None}, 11536, {"synthetic_count": 3}),
                                                  ({"added_rows": 0, "export": None}, 11823, {})]):
        fit = make_fit(tmp_path / f"b{k}" / "seed42", "real_os", 42, entry, samples, **extra)
        assert not R.check_fit("real_os", 42, fit, None, RECIPE)["checks"]["adds_no_crops"]


def test_an_augmented_fit_passes_only_with_its_recorded_export_counts_and_repeats(tmp_path):
    added = export_csv(tmp_path, "dup_d1")
    fit = make_fit(tmp_path / "dup_d1" / "seed42", "dup_d1", 42, added, 11823)
    assert R.check_fit("dup_d1", 42, fit, "dup_d1", RECIPE)["passed"]
    Path(added["csv"]).write_text("image_path,target_kl,source_split\ny.png,4,train\n")          # the export changed
    assert not R.check_fit("dup_d1", 42, fit, "dup_d1", RECIPE)["checks"]["export_csv_is_the_recorded_one"]
    other = export_csv(tmp_path, "other") | {"added_rows_per_grade": {"3": 100, "4": 129}}
    fit = make_fit(tmp_path / "c" / "seed42", "dup_d1", 42, other, 11823)
    assert not R.check_fit("dup_d1", 42, fit, "dup_d1", RECIPE)["checks"]["added_rows_are_158_and_129_used_once"]
    fit = make_fit(tmp_path / "d" / "seed42", "dup_d1", 42, export_csv(tmp_path, "rep"), 11823, synthetic_repeat={"3": 5, "4": 9})
    assert not R.check_fit("dup_d1", 42, fit, "dup_d1", RECIPE)["checks"]["added_rows_are_158_and_129_used_once"]


def test_a_changed_model_another_recipe_a_short_fit_or_another_name_are_refused(tmp_path):
    plain = {"added_rows": 0, "export": None}
    fit = make_fit(tmp_path / "m" / "seed42", "real_os", 42, plain, 11536)
    (fit / "model.pt").write_bytes(b"other weights")
    assert not R.check_fit("real_os", 42, fit, None, RECIPE)["checks"]["model_file_is_the_recorded_one"]
    fit = make_fit(tmp_path / "r" / "seed42", "real_os", 42, plain, 11536)
    assert not R.check_fit("real_os", 42, fit, None, "x" * 64)["checks"]["recipe_is_the_unchanged_recipe"]
    fit = make_fit(tmp_path / "p" / "seed42", "real_os", 42, plain, 11536, preflight_epoch_limit=1)
    assert not R.check_fit("real_os", 42, fit, None, RECIPE)["checks"]["not_a_shortened_preflight_fit"]
    fit = make_fit(tmp_path / "n" / "seed42", "real_os", 43, plain, 11536)
    assert not R.check_fit("real_os", 42, fit, None, RECIPE)["checks"]["arm_and_seed_as_named"]


def test_a_copy_equals_its_source_and_nothing_is_overwritten(tmp_path):
    fit = make_fit(tmp_path / "src" / "seed42", "real_os", 42, {"added_rows": 0, "export": None}, 11536)
    (fit / "test_predictions.csv").write_text("never copied by this step\n")
    target = tmp_path / "eval" / "real_os" / "seed42"
    assert R.copy_fit(fit, target) == "copied" and R.copy_fit(fit, target) == "already copied"
    assert sorted(p.name for p in target.iterdir()) == sorted(R.FILES)                 # no test file travels with it
    assert all(digest(target / f) == digest(fit / f) for f in R.FILES)
    (target / "model.pt").write_bytes(b"something else")
    with pytest.raises(RuntimeError, match="nothing is overwritten"):
        R.copy_fit(fit, target)
