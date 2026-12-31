"""The audit must find the planted problems, and the split must never let a participant cross."""

from __future__ import annotations

import hashlib
import random
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hoagen.audit import build_manifest, grade_or_none, load_manifest, write_outputs
from hoagen.config import load_config
from hoagen.splits import UnionFind, assign_bilevel_roles, assign_folds, split_of_fold, verify_manifest


def _row(manifest, pid, joint):
    return manifest[(manifest["pid"] == pid) & (manifest["joint"] == joint)].iloc[0]


def test_audit_finds_every_planted_problem(fixture_data, audited):
    manifest, audit = audited
    planted = fixture_data["planted"]

    # Repeated sheet rows: one harmless, one whose copies disagree on a label.
    repeated = {d["id"]: d for d in audit["sheet"]["duplicated_participant_rows"]}
    assert set(repeated) == {planted["repeated_row_same_labels"], planted["repeated_row_conflicting_label"]}
    assert repeated[planted["repeated_row_same_labels"]]["label_conflicts"] == []
    assert repeated[planted["repeated_row_conflicting_label"]]["label_conflicts"] == ["v00DIP2_KL"]
    # A label the copies disagree on is not trusted.
    conflicted = _row(manifest, planted["repeated_row_conflicting_label"], "dip2")
    assert pd.isna(conflicted["kl_v00"]) and not conflicted["usable"]

    assert audit["sheet"]["participants"] == fixture_data["participants"]
    assert audit["sheet"]["duryeaid_one_to_one_with_id"] is True
    assert audit["archive"]["sheet_participants_without_any_crop"] == 1
    assert audit["archive"]["crops_whose_participant_is_not_in_sheet"] == 12
    assert audit["archive"]["n_files_with_unexpected_names"] == 2
    assert planted["in_sheet_without_crops"] not in set(manifest["pid"])

    pid, joint = planted["missing_label"]
    assert pd.isna(_row(manifest, pid, joint)["kl_v00"]) and not _row(manifest, pid, joint)["usable"]
    pid, joint = planted["invalid_label_code"]
    assert pd.isna(_row(manifest, pid, joint)["kl_v00"])
    assert audit["labels"]["invalid_raw_values_v00"] == {"9": 1}
    assert audit["sheet"]["kl_raw_value_counts"]["9"] == 1

    for pid, joint in planted["blank_crops"]:
        assert "blank" in _row(manifest, pid, joint)["flags"] and not _row(manifest, pid, joint)["usable"]
    pid, joint = planted["joint_not_in_centre"]
    assert "center_empty" in _row(manifest, pid, joint)["flags"]
    pid, joint = planted["wrong_size"]
    assert "wrong_size" in _row(manifest, pid, joint)["flags"] and not _row(manifest, pid, joint)["usable"]

    pid, joint = planted["labelled_joint_without_crop"]
    assert manifest[(manifest["pid"] == pid) & (manifest["joint"] == joint)].empty
    availability = audit["availability_of_labelled_joints"][joint]["by_v00"]
    assert sum(v["labelled"] for v in availability.values()) > sum(v["with_crop"] for v in availability.values())


def test_participants_sharing_an_image_are_split_together_but_blank_crops_do_not_merge(fixture_data, audited):
    manifest, audit = audited
    first, second, joint = fixture_data["planted"]["shared_image"]
    assert _row(manifest, first, joint)["group_id"] == _row(manifest, second, joint)["group_id"]
    assert _row(manifest, first, joint)["split"] == _row(manifest, second, joint)["split"]
    assert audit["duplicates"]["real_images_shared_by_two_participants"] == 1
    (pid_a, joint_a), (pid_b, joint_b) = fixture_data["planted"]["blank_crops"]
    assert _row(manifest, pid_a, joint_a)["group_id"] != _row(manifest, pid_b, joint_b)["group_id"]
    assert audit["split"]["groups_with_more_than_one_participant"] == 1


def test_every_participant_and_group_is_in_exactly_one_split(audited):
    manifest, audit = audited
    assert (manifest.groupby("pid")["split"].nunique() == 1).all()
    assert (manifest.groupby("group_id")["split"].nunique() == 1).all()
    assert set(manifest["split"]) == {"train", "val", "test"}
    assert all(audit["split"]["leakage_checks"].values())
    train, val, test = (set(manifest.loc[manifest["split"] == s, "pid"]) for s in ("train", "val", "test"))
    assert not (train & val) and not (train & test) and not (val & test)
    # All twelve joints of a participant travel together.
    assert (manifest.groupby("pid")["fold"].nunique() == 1).all()


def test_manifest_and_audit_are_reproducible_byte_for_byte(cfg, audited, tmp_path):
    manifest, audit = build_manifest(cfg)
    written = write_outputs(manifest, audit, tmp_path)
    run = Path(cfg.run_dir)
    second = hashlib.sha256((tmp_path / "manifest.csv").read_bytes()).hexdigest()
    first = hashlib.sha256((run / "manifest.csv").read_bytes()).hexdigest()
    assert first == second == written["manifest_sha256"]
    assert (tmp_path / "audit.json").read_bytes() == (run / "audit.json").read_bytes()


def test_loaded_manifest_is_rechecked_and_a_leak_is_caught(cfg, audited, tmp_path):
    manifest = load_manifest(Path(cfg.run_dir) / "manifest.csv")
    assert verify_manifest(manifest)
    # Move one crop of a train participant into the test split: the participant now straddles two splits.
    leaky = manifest.copy()
    victim = leaky.index[leaky["split"] == "train"][0]
    leaky.loc[victim, "split"] = "test"
    with pytest.raises(AssertionError):
        verify_manifest(leaky)
    path = tmp_path / "leaky.csv"
    leaky.to_csv(path, index=False)
    with pytest.raises(AssertionError):
        load_manifest(path)


def test_same_image_on_both_sides_of_a_split_is_caught(audited):
    manifest, _ = audited
    leaky = manifest.copy()
    a = leaky.index[(leaky["split"] == "train") & leaky["usable"]][0]
    b = leaky.index[(leaky["split"] == "test") & leaky["usable"]][0]
    leaky.loc[b, "pixel_sha256"] = leaky.loc[a, "pixel_sha256"]
    with pytest.raises(AssertionError, match="identical images"):
        verify_manifest(leaky)


def test_baseline_grade_is_the_label_and_the_later_grade_is_audit_only(cfg, audited):
    from hoagen.data import load_split

    manifest, audit = audited
    train = load_split(cfg, manifest, "train")
    assert (train.y.numpy() == train.rows["kl_v00"].astype(int).to_numpy()).all()
    changed = train.rows["kl_v00"] != train.rows["audit_kl_v06"]
    assert changed.any(), "the fixture should contain joints whose grade differs between visits"
    assert (train.y.numpy()[changed.to_numpy()] != train.rows.loc[changed, "audit_kl_v06"].astype(int).to_numpy()).all()
    assert audit["labels"]["label_used_for_training"].startswith("kl_v00")
    assert audit["visit_semantics"]["one_crop_per_participant_joint"] is True
    assert audit["sheet"]["visits"]["years_between_visits"]["median"] == pytest.approx(4.01, abs=0.02)


def test_runaway_duplicate_merging_stops_the_audit(fixture_data, tmp_path):
    # A threshold this low calls unrelated cartoons "duplicates" and would fuse everyone into one group.
    loose = load_config(None, [f"run_dir={tmp_path}", f"data.sheet={fixture_data['sheet']}",
                               f"data.image_dir={fixture_data['image_dir']}", "quality.near_duplicate_corr=0.2"])
    with pytest.raises(RuntimeError, match="tied"):
        build_manifest(loose)


def test_folds_are_balanced_within_every_stratum_and_depend_only_on_ids_and_seed():
    rng = np.random.default_rng(0)
    strata = {f"g{i}": (int(rng.integers(0, 5)), int(rng.integers(0, 3))) for i in range(1000)}
    folds = assign_folds(strata, 10, seed=7)
    for key in set(strata.values()):
        counts = np.bincount([folds[g] for g in strata if strata[g] == key], minlength=10)
        assert counts.max() - counts.min() <= 1
    shuffled = list(strata.items())
    random.Random(1).shuffle(shuffled)
    assert assign_folds(dict(shuffled), 10, seed=7) == folds
    assert assign_folds(strata, 10, seed=8) != folds
    assert np.bincount(list(folds.values()), minlength=10).tolist() == [100] * 10


def test_fold_to_split_mapping_and_bilevel_roles():
    assert [split_of_fold(f, [0, 1], [2]) for f in range(5)] == ["test", "test", "val", "train", "train"]
    strata = {f"g{i}": (i % 5,) for i in range(200)}
    roles = assign_bilevel_roles(strata, 0.2, seed=3)
    assert sum(r == "outer" for r in roles.values()) == 40
    assert set(roles.values()) == {"inner", "outer"}


def test_bilevel_roles_exist_only_inside_train(audited):
    manifest, _ = audited
    assert (manifest.loc[manifest["split"] != "train", "bilevel_role"].fillna("") == "").all()
    assert set(manifest.loc[manifest["split"] == "train", "bilevel_role"]) == {"inner", "outer"}
    outer = set(manifest.loc[manifest["bilevel_role"] == "outer", "pid"])
    inner = set(manifest.loc[manifest["bilevel_role"] == "inner", "pid"])
    assert outer and inner and not (outer & inner)


def test_union_find_and_grade_parsing():
    groups = UnionFind()
    groups.union(5, 9)
    groups.union(9, 2)
    assert groups.find(5) == groups.find(9) == groups.find(2) == 2
    assert groups.find(7) == 7
    assert [grade_or_none(v) for v in (0, 4.0, "3", 9, float("nan"), None, 2.5, "x")] == [0, 4, 3, None, None, None, None, None]
