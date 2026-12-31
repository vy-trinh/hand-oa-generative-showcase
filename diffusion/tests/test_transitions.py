"""The train-only v00 by v06 table (task HOA-PROPOSAL-COMPLETE-20261203). Made-up sheets; nothing is fitted."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("transitions", ROOT / "scripts" / "proposal" / "transitions.py")
T = importlib.util.module_from_spec(spec)
sys.modules["transitions"] = T
spec.loader.exec_module(T)

JOINTS = ("DIP2", "DIP3", "DIP4", "DIP5")


def make(n_train=40, n_other=20, seed=0):
    """A sheet and a manifest: train participants 1..n_train, then validation and test participants."""
    rng = np.random.default_rng(seed)
    people, crops = [], []
    for pid in range(1, n_train + n_other + 1):
        split = "train" if pid <= n_train else ("val" if pid % 2 else "test")
        row = {"id": pid}
        for joint in JOINTS:
            v00 = int(rng.integers(0, 5))
            v06 = int(min(4, v00 + rng.integers(0, 2)))
            row[f"v00{joint}_KL"], row[f"v06{joint}_KL"] = v00, v06
            if rng.random() < 0.9:
                crops.append({"file": f"{pid}_{joint.lower()}.png", "pid": pid, "joint": joint.lower(), "split": split,
                              "kl_v00": v00})
        people.append(row)
    return pd.DataFrame(people), pd.DataFrame(crops)


def test_counts_denominators_and_rows_add_up():
    sheet, manifest = make()
    tables = T.transition_tables(sheet, manifest)
    d = tables["denominators"]
    assert d["dip_joints_of_train_participants_in_the_sheet"] == 40 * 4 == d["with_both_grades"]
    assert d["with_a_cohort_crop"] == int((manifest["split"] == "train").sum())
    counts = np.array(tables["all_graded_joints"]["counts_v00_rows_by_v06_columns"])
    assert counts.sum() == 160 and np.tril(counts, -1).sum() == 0          # the made-up grades never go down
    for row in tables["all_graded_joints"]["by_v00_grade"]:
        n = row["joints_with_both_grades"]
        assert row["higher_at_v06"] + row["equal_at_v06"] + row["lower_at_v06"] == n
        dist = row["upward_only_conditional_distribution_renormalised"]
        if dist is not None:
            assert abs(sum(dist) - 1.0) < 1e-12 and all(dist[j] == 0.0 for j in range(row["v00_grade"] + 1))
            # the renormalised distribution is not the chance of an increase
            assert row["p_any_increase"] == pytest.approx(row["higher_at_v06"] / n)


def test_validation_and_test_participants_have_no_influence():
    sheet, manifest = make()
    before = T.transition_tables(sheet, manifest)
    changed = sheet.copy()
    held_out = changed["id"] > 40
    for joint in JOINTS:                                         # every held-out grade is replaced
        changed.loc[held_out, f"v00{joint}_KL"] = 4
        changed.loc[held_out, f"v06{joint}_KL"] = 0
    other = manifest.copy()
    other.loc[other["split"] != "train", "kl_v00"] = 4
    assert T.transition_tables(changed, other) == before
    assert T.transition_tables(changed[~held_out], other) == before          # and they need not be in the sheet at all


def test_repeated_rows_are_kept_once_when_equal_and_stop_the_command_when_they_differ():
    sheet, manifest = make()
    twice = pd.concat([sheet, sheet[sheet["id"] == 3]], ignore_index=True)
    tables = T.transition_tables(twice, manifest)
    assert tables["participants"]["repeated_sheet_rows_of_train_participants"] == 1
    assert tables["all_graded_joints"] == T.transition_tables(sheet, manifest)["all_graded_joints"]
    conflict = twice.copy()
    conflict.loc[len(conflict) - 1, "v06DIP2_KL"] = (int(conflict.loc[len(conflict) - 1, "v06DIP2_KL"]) + 1) % 5
    with pytest.raises(ValueError, match="different grades"):
        T.transition_tables(conflict, manifest)


def test_missing_participants_and_unmatched_crops_stop_the_command():
    sheet, manifest = make()
    with pytest.raises(ValueError, match="missing from the sheet"):
        T.transition_tables(sheet[sheet["id"] != 5], manifest)
    extra = pd.concat([manifest, pd.DataFrame([{"file": "1_pip2.png", "pid": 1, "joint": "pip2", "split": "train",
                                                "kl_v00": 0}])], ignore_index=True)
    with pytest.raises(ValueError, match="match no DIP"):
        T.transition_tables(sheet, extra)
    wrong = manifest.copy()
    first = wrong.index[wrong["split"] == "train"][0]
    wrong.loc[first, "kl_v00"] = (int(wrong.loc[first, "kl_v00"]) + 1) % 5
    with pytest.raises(ValueError, match="not the sheet's v00 grade"):
        T.transition_tables(sheet, wrong)
    both = manifest.copy()
    both.loc[both.index[both["split"] == "val"][0], "pid"] = 1          # a participant in two splits
    with pytest.raises(ValueError, match="more than one split"):
        T.transition_tables(sheet, both)


def test_only_whole_grades_from_0_to_4_count_and_a_missing_follow_up_grade_is_counted_as_missing():
    assert [T.grade_or_none(v) for v in (0, 4.0, "3", None, np.nan, np.inf, -np.inf, 5, -1, 2.5, "x", "")] == \
        [0, 4, 3, None, None, None, None, None, None, None, None, None]
    sheet, manifest = make()
    sheet = sheet.astype(object)
    sheet.loc[sheet["id"] == 2, "v06DIP3_KL"] = np.inf
    sheet.loc[sheet["id"] == 4, "v06DIP4_KL"] = None
    d = T.transition_tables(sheet, manifest)["denominators"]
    assert d["without_a_v06_grade"] == 2 and d["with_both_grades"] == 158 and d["v00_grade_but_no_v06_grade"] == 2


def test_the_sampler_draws_only_higher_grades_in_the_tabled_proportions_and_is_seeded():
    sheet, manifest = make(n_train=400, n_other=10, seed=3)
    tables = T.transition_tables(sheet, manifest)
    drawn = T.sample_targets(tables, [0] * 4000, seed=7)
    assert (drawn > 0).all() and (T.sample_targets(tables, [0] * 4000, seed=7) == drawn).all()
    dist = T.upward_distribution(tables, 0)
    assert "renormalised" in dist["name"] and dist["p_any_increase"] is not None
    assert np.allclose(np.bincount(drawn, minlength=5) / 4000, dist["probabilities"], atol=0.03)
    with pytest.raises(ValueError):
        T.sample_targets(tables, [4], seed=1)                      # nothing lies above grade 4
