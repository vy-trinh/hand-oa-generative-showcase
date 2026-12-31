"""The freeze of the proposal experiments for every planned outcome of the tuning and the pool. Nothing is fitted:
fits, checkpoints and records are small made-up files."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("pc_freeze", ROOT / "scripts" / "proposal" / "pc_freeze.py")
F = importlib.util.module_from_spec(spec)
sys.modules["pc_freeze"] = F
spec.loader.exec_module(F)
BASE = ["real_plain", "real_os", "dup_d1", "rt_d1", "ctl_sev"]
SEEDS = [42, 43, 44, 45, 46, 47]
SCORED_ON_20261127 = {(arm, seed) for arm in ("real_os", "dup_d1", "rt_d1") for seed in (42, 43, 44)}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fit(folder: Path, arm: str, seed: int):
    folder.mkdir(parents=True)
    (folder / "model.pt").write_bytes(f"weights {arm} {seed}".encode())
    (folder / "val_predictions.csv").write_text(f"sample_id,pred\n{arm}{seed},0\n")
    (folder / "report.json").write_text(json.dumps({
        "arm": arm, "seed": seed, "preflight_epoch_limit": None, "recipe_sha256": "r" * 64, "fingerprint": f"{arm}{seed}",
        "model_sha256": digest(folder / "model.pt"), "val_predictions_sha256": digest(folder / "val_predictions.csv"),
        "val_metrics_of_the_saved_weights": {"macro_f1": 0.65}, "best_epoch": 9, "epochs_run": 27,
        "finished_at": "2026-12-03T22:00:00-0500", "environment": {"device": "NVIDIA L40S"}, "train_samples": 11536,
        "added_crops": {"export": None, "added_rows": 0}}))
    (folder / "DONE").write_text("done\n")


def world(tmp_path: Path, arms, selected=True, exported=(158, 129)):
    top, old = tmp_path / "top", tmp_path / "first_run"
    eval_dir = top / "eval"
    (eval_dir / "source").mkdir(parents=True)
    (eval_dir / "manifest.csv").write_text("file,split\n")
    (eval_dir / "source" / "manifest_filtered_v2.csv").write_text("x\n")
    reuse = []
    for arm in arms:
        for seed in SEEDS:
            fit(eval_dir / "vy_eval" / "fits" / arm / f"seed{seed}", arm, seed)
            if arm in ("real_os", "dup_d1", "rt_d1", "ctl_sev") and (arm != "ctl_sev" or True) and arm != "real_plain":
                entry = {"arm": arm, "seed": seed, "source": str(old / arm / f"seed{seed}"),
                         "model_sha256": digest(eval_dir / "vy_eval" / "fits" / arm / f"seed{seed}" / "model.pt"),
                         "test_predictions_of_20261127": None}
                if (arm, seed) in SCORED_ON_20261127:
                    source = old / arm / f"seed{seed}"
                    source.mkdir(parents=True)
                    (source / "test_predictions.csv").write_text(f"sample_id,pred\nt{arm}{seed},1\n")
                    (source / "test_metrics.json").write_text(json.dumps({
                        "predictions_sha256": digest(source / "test_predictions.csv"), "model_sha256": entry["model_sha256"],
                        "scored_at": "2026-11-27T15:57:00-0500", "metrics": {"macro_f1": 0.62}}))
                    entry["test_predictions_of_20261127"] = {"path": str(source / "test_predictions.csv"),
                                                             "sha256": digest(source / "test_predictions.csv")}
                if arm in ("real_os", "dup_d1", "rt_d1", "ctl_sev"):
                    reuse.append(entry)
    (top / "tune").mkdir(parents=True)
    selection = {"selected": None, "selected_at": "2026-12-03T21:00:00-0500", "basis": "settings that pass every gate"}
    if selected:
        selection["selected"] = {"generator": "g128_a05", "strength": 0.45}
        (top / "g128_a05" / "diffusion").mkdir(parents=True)
        (top / "g128_a05" / "diffusion" / "checkpoint.pt").write_bytes(b"denoiser a05")
        (top / "g128_a05" / "export").mkdir()
        (top / "g128_a05" / "export" / "supply_prop.json").write_text(json.dumps({
            "exported": {"3": exported[0], "4": exported[1]}, "accepted": {"3": exported[0], "4": exported[1]},
            "candidates": {"3": 632, "4": 516}, "predicates": ["a", "b", "c", "d"],
            "supplied_in_full": exported == (158, 129)}))
    (top / "tune" / "selection.json").write_text(json.dumps(selection))
    g1 = tmp_path / "g1"
    (g1 / "diffusion").mkdir(parents=True)
    (g1 / "diffusion" / "checkpoint.pt").write_bytes(b"denoiser g1")
    snap = tmp_path / "snap"
    snap.mkdir()
    (snap / "RUN_PLAN.md").write_text("plan\n")
    (snap / "RUN_PLAN.amendment_A1.md").write_text("a1\n")
    priors = top / "priors.json"
    priors.write_text(json.dumps({"inputs": {"manifest_sha256": digest(eval_dir / "manifest.csv"),
                                             "participants_used": "split == train of the manifest only"}}))
    reuse_file = top / "reuse_check.json"
    reuse_file.write_text(json.dumps({"all_passed": True, "fits": reuse}))
    args = ["--top", str(top), "--eval", str(eval_dir), "--g1", str(g1), "--snap", str(snap), "--reuse-check", str(reuse_file),
            "--expect-g1-sha256", digest(g1 / "diffusion" / "checkpoint.pt"), "--priors", str(priors),
            "--out", str(top / "FREEZE.json"), "--arms", *arms]
    return top, args


def frozen(top):
    return json.loads((top / "FREEZE.json").read_text())


def pairs(freeze, role=None):
    return [(c["treatment"], c["baseline"]) for c in freeze["comparisons"] if role is None or c["role"] == role]


def test_supplied_in_full_freezes_36_fits_nine_of_them_with_the_predictions_of_20261127(tmp_path):
    top, args = world(tmp_path, BASE + ["prop128_d1"])
    assert F.main(args) == 0
    freeze = frozen(top)
    assert freeze["fits_frozen"] == 36 and freeze["fits_that_keep_test_predictions_of_20261127"] == 9
    assert freeze["fits_to_be_scored_once"] == 27 and freeze["supply_of_the_128px_arm"]["state"] == "supplied_in_full"
    assert freeze["primary_comparison"] == ["prop128_d1", "real_os"] and pairs(freeze, "primary") == [("prop128_d1", "real_os")]
    assert ("prop128_d1", "rt_d1") in pairs(freeze) and ("prop128_d1", "dup_d1") in pairs(freeze) and len(pairs(freeze)) == 9
    assert not pairs(freeze, "descriptive") and len(freeze["family_for_the_simultaneous_interval"]) == 9
    kept = [k for k, v in freeze["fits"].items() if v["test_predictions"]]
    assert sorted(kept) == sorted(f"{a}/seed{s}" for a, s in SCORED_ON_20261127)
    for key in kept:                                                 # the stored files now lie next to the fit
        folder = Path(freeze["fits"][key]["folder"])
        assert digest(folder / "test_predictions.csv") == freeze["fits"][key]["test_predictions"]["sha256"]
    assert not (top / "eval" / "vy_eval" / "fits" / "prop128_d1" / "seed42" / "test_predictions.csv").exists()
    assert freeze["generators"]["selected_128"]["strength"] == 0.45 and freeze["generators"]["g1_reference"]["image_size"] == 180
    assert freeze["priors"]["sha256"] == digest(top / "priors.json") and set(freeze["plan_files_sha256"]) == {"RUN_PLAN.md", "RUN_PLAN.amendment_A1.md"}
    assert "THIS task" in freeze["disclosure"][2] and "no such claim is made" in freeze["disclosure"][2]
    with pytest.raises(SystemExit, match="written once"):
        F.main(args)


def test_no_selected_setting_is_a_planned_outcome_without_a_128_px_arm_or_a_primary_comparison(tmp_path):
    top, args = world(tmp_path, BASE, selected=False)
    assert F.main(args) == 0
    freeze = frozen(top)
    assert freeze["supply_of_the_128px_arm"]["state"] == "no_selection" and "selected_128" not in freeze["generators"]
    assert freeze["primary_comparison"] is None and "no 128 px arm" in freeze["primary_comparison_absent_because"]
    assert pairs(freeze) == [("rt_d1", "dup_d1"), ("real_os", "real_plain"), ("dup_d1", "real_os"), ("ctl_sev", "real_os"), ("ctl_sev", "dup_d1")]
    assert freeze["fits_frozen"] == 30
    top2, args2 = world(tmp_path / "b", BASE + ["prop128_d1"], selected=False)
    with pytest.raises(SystemExit, match="none of"):
        F.main(args2)


def test_a_selected_setting_whose_pool_supplies_nothing_for_a_grade_keeps_its_generator_for_the_panels(tmp_path):
    top, args = world(tmp_path, BASE, exported=(0, 57))
    assert F.main(args) == 0
    freeze = frozen(top)
    assert freeze["supply_of_the_128px_arm"]["state"] == "selected_but_not_supplied"
    assert freeze["generators"]["selected_128"]["name"] == "g128_a05"          # panels of held-out sources are still made
    assert freeze["primary_comparison"] is None and all("prop128_d1" not in c for c in pairs(freeze))
    top2, args2 = world(tmp_path / "b", BASE + ["prop128_d1"], exported=(0, 57))
    with pytest.raises(SystemExit, match="none of"):
        F.main(args2)


def test_a_shortfall_uses_the_controls_with_the_counts_of_the_arm_and_marks_the_others_descriptive(tmp_path):
    top, args = world(tmp_path, BASE + ["prop128_d1", "dup_prop", "rt_prop"], exported=(100, 129))
    assert F.main(args) == 0
    freeze = frozen(top)
    assert freeze["supply_of_the_128px_arm"]["state"] == "shortfall" and freeze["supply_of_the_128px_arm"]["exported"] == {"3": 100, "4": 129}
    assert freeze["primary_comparison"] == ["prop128_d1", "real_os"]
    content = pairs(freeze)
    assert ("prop128_d1", "rt_prop") in content and ("prop128_d1", "dup_prop") in content and ("rt_prop", "dup_prop") in content
    assert ("prop128_d1", "rt_d1") not in content and ("prop128_d1", "dup_d1") not in content   # never against other counts
    assert pairs(freeze, "descriptive") == [("rt_d1", "dup_d1")]
    assert ["rt_d1", "dup_d1"] not in freeze["family_for_the_simultaneous_interval"]
    assert freeze["fits_frozen"] == 48 and freeze["fits_to_be_scored_once"] == 39
    top2, args2 = world(tmp_path / "b", BASE + ["prop128_d1"], exported=(100, 129))
    with pytest.raises(SystemExit, match="must include"):
        F.main(args2)


def test_changed_files_unknown_test_predictions_and_another_follow_up_table_are_refused(tmp_path):
    top, args = world(tmp_path / "a", BASE + ["prop128_d1"])
    (top / "eval" / "vy_eval" / "fits" / "real_plain" / "seed42" / "model.pt").write_bytes(b"other")
    with pytest.raises(SystemExit, match="changed after its fit"):
        F.main(args)
    top, args = world(tmp_path / "b", BASE + ["prop128_d1"])
    (top / "eval" / "vy_eval" / "fits" / "prop128_d1" / "seed42" / "test_predictions.csv").write_text("x\n")
    with pytest.raises(SystemExit, match="unknown origin"):
        F.main(args)
    top, args = world(tmp_path / "c", BASE + ["prop128_d1"])
    (top / "priors.json").write_text(json.dumps({"inputs": {"manifest_sha256": "0" * 64, "participants_used": "split == train of the manifest only"}}))
    with pytest.raises(SystemExit, match="follow-up table"):
        F.main(args)
    top, args = world(tmp_path / "d", BASE + ["prop128_d1"])
    (tmp_path / "d" / "first_run" / "real_os" / "seed42" / "test_predictions.csv").write_text("tampered\n")
    with pytest.raises(SystemExit, match="not the recorded ones"):
        F.main(args)
    top, args = world(tmp_path / "e", BASE + ["prop128_d1"])
    (top / "eval" / "vy_eval").joinpath("test_unlock_log.json").write_text("[]")
    with pytest.raises(SystemExit, match="opening of the test split"):
        F.main(args)


def test_the_added_rows_of_an_arm_are_counted_from_its_export_file(tmp_path):
    csv = tmp_path / "export.csv"
    rows = [("0", "3")] * 3 + [("2", "3")] * 2 + [("3", "3")] * 4 + [("4", "4")] * 1
    csv.write_text("image_path,target_kl,source_split,kind,sample_id,source_file,source_patient_id,source_kl\n" + "".join(
        f"x{k}.png,{b},train,synthetic,s{k},{k % 7}_dip2.png,{k % 7},{a}\n" for k, (a, b) in enumerate(rows)))
    report = {"added_crops": {"csv": str(csv), "csv_sha256": digest(csv), "kind": "synthetic"}}
    added = F.added_rows_of(report)
    assert added["rows"] == 10 and added["transitions_source_to_target"] == {"0->3": 3, "2->3": 2, "3->3": 4, "4->4": 1}
    assert added["same_grade_rows"] == 5 and added["upward_rows"] == 5 and added["rows_from_kl0_sources"] == 3
    assert added["distinct_source_crops"] == 7 and added["kind"] == ["synthetic"]
    assert F.added_rows_of({"added_crops": {"export": None, "added_rows": 0}}) is None
    csv.write_text(csv.read_text() + "y.png,4,train,synthetic,s99,9_dip2.png,9,0\n")            # changed after the fit
    with pytest.raises(SystemExit, match="not the export the fit recorded"):
        F.added_rows_of(report)
