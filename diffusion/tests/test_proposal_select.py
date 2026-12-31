"""The predeclared tuning rule of the proposal experiments (run plan section 6). Made-up tables; nothing is fitted."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("pc_select", ROOT / "scripts" / "proposal" / "pc_select.py")
S = importlib.util.module_from_spec(spec)
sys.modules["pc_select"] = S
spec.loader.exec_module(S)


def block(strength, agree, sharp=1.0, dup=0.0, shift=0, identical=True, ssim=0.9, n=40):
    """n edits per target at one strength; `agree` is the share whose judged grade equals the target."""
    rows = []
    for t in S.TARGETS:
        hits = int(round(agree * n))
        for k in range(n):
            rows.append({"strength": strength, "target_grade": t, "judge_grade": t if k < hits else 0,
                         "assessor_grade": t, "identical_outside_region": identical, "shift_dy": shift, "shift_dx": 0,
                         "nearer_to_another_train_crop": k < int(round(dup * n)), "sharpness_ratio": sharp,
                         "ssim_region": ssim, "ssim_crop": 0.95, "change_region": 0.1,
                         "source_file": f"{1000 + k}_dip{2 + k % 4}.png", "source_pid": 1000 + k, "source_split": "val",
                         "source_grade": 0, "seed": 7_000_000 + k * 10 + t, "guidance": 3.0, "steps": 40,
                         "dist_own_source": 0.05, "dist_nearest_train": 0.2})
    return pd.DataFrame(rows)


def full_grid(n=64):
    return {name: gen(*[block(s, 0.5, n=n) for s in S.PLANNED_STRENGTHS]) for name in S.PLANNED_GENERATORS}


def gen(*blocks):
    return pd.concat(blocks, ignore_index=True)


def test_the_lowest_strength_within_the_margin_of_the_best_agreement_is_chosen():
    judged = {"a00": gen(block(0.30, 0.20), block(0.45, 0.40), block(0.60, 0.50), block(0.75, 0.52)),
              "a05": gen(block(0.30, 0.30), block(0.45, 0.50), block(0.60, 0.55), block(0.75, 0.50))}
    result = S.choose(S.setting_table(judged))
    assert result["best_agreement"] == 0.55 and result["basis"] == "settings that pass every gate"
    # within 0.05 of 0.55: a05 0.45 (0.50), a00 0.60 (0.50), a05 0.60 (0.55), a00 0.75 (0.52), a05 0.75 (0.50)
    assert result["selected"]["generator"] == "a05" and result["selected"]["strength"] == 0.45
    assert len(result["near_best"]) == 5


def test_ties_go_to_the_higher_similarity_and_then_to_the_generator_listed_first():
    judged = {"a00": gen(block(0.45, 0.50, ssim=0.80)), "a05": gen(block(0.45, 0.50, ssim=0.85)),
              "a10": gen(block(0.45, 0.50, ssim=0.85))}
    assert S.choose(S.setting_table(judged))["selected"]["generator"] == "a05"


def test_a_setting_that_fails_a_gate_cannot_be_chosen_whatever_its_agreement():
    judged = {"a00": gen(block(0.30, 0.90, dup=0.10), block(0.45, 0.95, shift=3), block(0.60, 0.99, identical=False),
                         block(0.75, 0.40))}
    result = S.choose(S.setting_table(judged))
    assert result["selected"]["strength"] == 0.75 and result["best_agreement"] == 0.40
    failed = {(g["strength"]): g for g in result["gate_results"]}
    assert not failed[0.30]["duplicate_share"] and not failed[0.45]["alignment_share"]
    assert not failed[0.60]["identical_outside_region_share"]


def test_the_fallback_is_labelled_and_nothing_is_chosen_when_even_that_is_empty():
    only_sharpness = {"a00": gen(block(0.30, 0.30, sharp=0.4), block(0.45, 0.60, sharp=0.3), block(0.60, 0.9, dup=0.5))}
    result = S.choose(S.setting_table(only_sharpness))
    assert result["basis"].startswith("FALLBACK") and result["selected"]["strength"] == 0.45
    nothing = {"a00": gen(block(0.30, 0.9, dup=0.5), block(0.45, 0.9, shift=4))}
    result = S.choose(S.setting_table(nothing))
    assert result["selected"] is None and "no 128 px arm" in result["reading"]


def test_agreement_is_the_mean_over_targets_and_not_the_pooled_share():
    table = block(0.45, 0.0, n=10)
    table.loc[table["target_grade"] == 1, "judge_grade"] = 1          # only KL1 agrees
    row = S.setting_table({"a00": table}).iloc[0]
    assert np.isclose(row["agreement"], 0.25) and row["agreement_to_kl1"] == 1.0 and row["agreement_to_kl4"] == 0.0


def test_only_the_complete_planned_grid_on_the_planned_validation_items_is_accepted():
    import pytest

    grid = full_grid()
    report = S.validate(grid)
    assert report["settings"] == 12 and report["edits_per_setting"] == 256 and report["sources"] == 64

    def broken(change):
        tables = {k: v.copy() for k, v in full_grid().items()}
        change(tables)
        return tables

    cases = {
        "exactly": lambda t: t.pop("g128_a10"),                                             # a generator is missing
        "strengths": lambda t: t.update(g128_a05=t["g128_a05"][t["g128_a05"]["strength"] != 0.75]),   # a strength is missing
        "validation crop": lambda t: t["g128_a00"].__setitem__("source_split", "test"),
        "KL 0 crop": lambda t: t["g128_a00"].__setitem__("source_grade", 1),
        "guidance or steps": lambda t: t["g128_a00"].__setitem__("steps", 10),
        "finite": lambda t: t["g128_a05"].loc.__setitem__((3, "ssim_region"), float("nan")),
        "edits,": lambda t: t.update(g128_a00=t["g128_a00"].iloc[1:]),                    # one edit is missing
        "different participants": lambda t: t["g128_a00"].__setitem__("source_pid", 5),
        "noise seed": lambda t: t["g128_a10"].__setitem__("seed", t["g128_a10"]["seed"] + 1),
        "outside 0..4": lambda t: t["g128_a00"].__setitem__("judge_grade", 7),
    }
    for message, change in cases.items():
        with pytest.raises(ValueError, match=message):
            S.validate(broken(change))
    # edits per target: one target replaced by another keeps 256 rows and must still be refused
    tables = full_grid()
    tables["g128_a00"].loc[tables["g128_a00"]["target_grade"] == 4, "target_grade"] = 3
    with pytest.raises(ValueError, match="per target"):
        S.validate(tables)
