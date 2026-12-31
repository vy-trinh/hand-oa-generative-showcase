"""The carry rule of batch 4 and the recipe of C3: applied to made-up reports and to the real recipe files."""

from __future__ import annotations

from pathlib import Path

import pytest

from hoagen import carry

CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "record"
BASE = (0.6000, 0.5800)                                   # made-up baseline scores of seeds 0 and 1


def report(**per_variant) -> dict:
    """A batch report with made-up per-seed scores; variants not named sit exactly on the baseline."""
    names = (carry.COMBINED, *carry.STRUCTURAL, *carry.OPTIMISER)
    scores = {carry.BASELINE: BASE, **{name: BASE for name in names}}
    for key, value in per_variant.items():
        scores[{"combined": carry.COMBINED, "s256": "B-corn-256", "aug": "B-corn-aug", "ema": "B-corn-ema",
                "lr6": "B-corn-lr6e-4", "lr10": "B-corn-lr1e-3", "wd": "B-corn-wd1e-2"}[key]] = value
    return {"batch": "unit", "not_finished": [], "manifest_sha256": "x",
            "recipes": {name: {"seeds": [0, 1], "scopes": {carry.SCOPE: {"macro_f1": {"per_seed": list(value)}}}}
                        for name, value in scores.items()}}


def plus(a: float, b: float) -> tuple[float, float]:
    return BASE[0] + a, BASE[1] + b


def test_a_variant_needs_the_margin_on_the_mean_and_every_seed_above():
    table = carry.carry_table(report(s256=plus(0.020, 0.020), aug=plus(0.030, -0.001), ema=plus(0.009, 0.009),
                                     lr6=plus(0.010, 0.010), lr10=plus(-0.02, -0.02)))
    rows = table["variants"]
    assert rows["B-corn-256"]["carried"]
    assert not rows["B-corn-aug"]["carried"] and rows["B-corn-aug"]["mean_at_least_margin_above"]     # below in one seed
    assert not rows["B-corn-ema"]["carried"] and rows["B-corn-ema"]["above_in_every_seed"]            # mean too small
    assert rows["B-corn-lr6e-4"]["carried"]                                                           # "at least": the margin itself passes
    assert not rows["B-corn-lr1e-3"]["carried"] and not rows["B-corn-256-aug-ema"]["carried"]         # equal to baseline is not above
    assert table["carried"] == ["B-corn-256", "B-corn-lr6e-4"]
    assert table["threshold_for_the_mean"] == pytest.approx(0.6000)


def test_seeds_are_compared_as_equal_seeds_not_every_seed_with_every_seed():
    # seed 1 of the variant (0.585) is below the baseline's seed 0 (0.600), yet above the baseline's seed 1
    table = carry.carry_table(report(s256=(0.640, 0.585)))
    assert table["variants"]["B-corn-256"]["carried"]


def test_the_rule_refuses_a_report_with_a_missing_seed_or_an_unfinished_fit():
    incomplete = report()
    incomplete["recipes"]["B-corn-aug"]["seeds"] = [0]
    incomplete["recipes"]["B-corn-aug"]["scopes"][carry.SCOPE]["macro_f1"]["per_seed"] = [0.6]
    with pytest.raises(carry.CarryError, match="no finished seed"):
        carry.carry_table(incomplete)
    unfinished = report()
    unfinished["not_finished"] = ["B-corn-ema:1"]
    with pytest.raises(carry.CarryError, match="unfinished"):
        carry.carry_table(unfinished)
    absent = report()
    del absent["recipes"]["B-corn-wd1e-2"]
    with pytest.raises(carry.CarryError, match="no recipe"):
        carry.carry_table(absent)


def test_seeds_are_read_by_number_not_by_position():
    swapped = report(s256=(0.585, 0.640))                 # stored in the order seed 1, seed 0
    swapped["recipes"]["B-corn-256"]["seeds"] = [1, 0]
    assert carry.carry_table(swapped)["variants"]["B-corn-256"]["per_seed"] == [0.640, 0.585]


def test_changes_are_read_from_the_recipe_files_that_batch_4_ran():
    assert carry.changes_of(CONFIGS, "B-corn-256") == {"data.image_size": 256}
    assert carry.changes_of(CONFIGS, "B-corn-ema") == {"record.ema_decay": 0.995}
    assert carry.changes_of(CONFIGS, "B-corn-lr1e-3") == {"record.lr": 0.001}
    assert carry.changes_of(CONFIGS, "B-corn-wd1e-2") == {"record.weight_decay": 0.01}
    assert set(carry.changes_of(CONFIGS, "B-corn-aug")) == {"classifier.aug_brightness", "classifier.aug_contrast",
                                                             "classifier.aug_rotate_deg", "classifier.aug_scale",
                                                             "classifier.aug_translate_px"}
    combined = carry.changes_of(CONFIGS, carry.COMBINED)
    union = {**carry.changes_of(CONFIGS, "B-corn-256"), **carry.changes_of(CONFIGS, "B-corn-aug"),
             **carry.changes_of(CONFIGS, "B-corn-ema")}
    assert combined == union                               # the combined recipe is exactly the three single changes


def c3(**per_variant) -> dict:
    return carry.compose_c3(carry.carry_table(report(**per_variant)), CONFIGS)


def test_nothing_carried_gives_the_unchanged_baseline_with_five_fresh_seeds():
    out = c3()
    assert out["recipe"] == "B-corn" and out["changes_from_baseline"] == {} and out["used"] == []
    assert out["seeds"] == [20, 21, 22, 23, 24] and out["fits"] == 20
    assert "ensemble-size check" in out["what_it_is"]


def test_the_combined_recipe_is_used_as_it_is_when_carried():
    out = c3(combined=plus(0.02, 0.02), s256=plus(0.03, 0.03))
    assert out["recipe"] == carry.COMBINED and out["used"] == [carry.COMBINED]
    assert out["not_used_although_carried"] == ["B-corn-256"]
    assert out["recipe_file_exists"]


def test_single_carried_changes_are_united_when_the_combined_recipe_is_not_carried():
    one = c3(s256=plus(0.02, 0.02))
    assert one["recipe"] == "B-corn-256" and one["recipe_file_exists"]          # the same settings as an existing recipe
    two = c3(s256=plus(0.02, 0.02), ema=plus(0.02, 0.02))
    assert two["recipe"] == carry.NEW_NAME and not two["recipe_file_exists"]
    assert two["changes_from_baseline"] == {"data.image_size": 256, "record.ema_decay": 0.995}
    three = c3(s256=plus(0.02, 0.02), ema=plus(0.02, 0.02), aug=plus(0.02, 0.02))
    assert three["recipe"] == carry.COMBINED                                    # all three singles equal the combined recipe


def test_at_most_the_best_learning_rate_or_weight_decay_change_is_added():
    out = c3(lr6=plus(0.02, 0.02), lr10=plus(0.03, 0.03), wd=plus(0.025, 0.025))
    assert out["used"] == ["B-corn-lr1e-3"] and out["recipe"] == "B-corn-lr1e-3"
    assert out["not_used_although_carried"] == ["B-corn-lr6e-4", "B-corn-wd1e-2"]
    on_top = c3(combined=plus(0.02, 0.02), wd=plus(0.02, 0.02))
    assert on_top["used"] == [carry.COMBINED, "B-corn-wd1e-2"] and on_top["recipe"] == carry.NEW_NAME
    assert on_top["changes_from_baseline"]["record.weight_decay"] == 0.01
    assert on_top["changes_from_baseline"]["data.image_size"] == 256
    not_carried = c3(lr10=plus(0.03, -0.001))
    assert not_carried["recipe"] == "B-corn"


def test_carry_report_holds_the_table_and_the_recipe():
    out = carry.carry_report(report(s256=plus(0.02, 0.02)), CONFIGS)
    assert out["carried"] == ["B-corn-256"] and out["c3"]["recipe"] == "B-corn-256"
    assert out["rule"] == carry.RULE_TEXT and "development" in out["evaluation"]
