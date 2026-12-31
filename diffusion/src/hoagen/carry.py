"""The carry rule of batch 4 and the recipe of the third frozen candidate (C3), applied mechanically.

Nothing is trained here and no prediction is read: the input is a finished
batch report (``cv_report_<batch>.json``) and the recipe files.

Both rules were written to the status file at 17:53 on 2026-11-23, before any
fit of batch 4 existed:

**Carry rule.** "A variant is carried forward only if its mean over seeds 0
and 1 is at least 0.010 above B-corn's mean of the same seeds and it is above
B-corn in both seeds."

**Recipe of C3.** "C3 = B-corn with the carried changes (if the combined
256 + augmentation + averaging recipe is carried it is used as it is; of
learning rate and weight decay at most the single best carried one is added)
[...] If nothing is carried, C3 is the unchanged B-corn recipe."

This module is a later, mechanical implementation of those two sentences. It
changes no rule. It reads them as follows, and the reviewer's independent
calculation reads them the same way:

1. "Above B-corn in both seeds" compares equal seeds: the variant's seed 0
   with B-corn's seed 0, and seed 1 with seed 1.
2. Scores are compared as stored, without rounding ("at least 0.010" is
   ``difference >= 0.010``, with a tolerance of 1e-12 for binary fractions).
3. The single best carried learning-rate or weight-decay change is added
   whether the rest is the combined recipe or a union of single changes.
   "Best" is the highest mean over the two seeds.

A change is whatever differs between the variant's recipe file and the
baseline's recipe file, so the composed recipe cannot drift from what batch 4
actually ran. All scores are development scores.
"""

from __future__ import annotations

from pathlib import Path

import yaml

BASELINE = "B-corn"
COMBINED = "B-corn-256-aug-ema"
STRUCTURAL = ("B-corn-256", "B-corn-aug", "B-corn-ema")
OPTIMISER = ("B-corn-lr6e-4", "B-corn-lr1e-3", "B-corn-wd1e-2")
SEEDS = (0, 1)
SCOPE = "pooled DIP (dip2-dip5)"
MARGIN = 0.010
TOLERANCE = 1e-12
NEW_NAME = "B-corn-c3"
C3_SEEDS = (20, 21, 22, 23, 24)
C3_DECODER = "seed_average+tau0.5"          # on the mirror-averaged outputs, ordinal median: the decoder of C2
RULE_TEXT = ("A variant is carried forward only if its mean over seeds 0 and 1 is at least 0.010 above B-corn's mean "
             "of the same seeds and it is above B-corn in both seeds (equal seeds compared; unrounded scores).")
COMPOSITION_TEXT = ("C3 = B-corn with the carried changes: the combined 256 + augmentation + averaging recipe as it is "
                    "if it is carried, else the union of the carried single changes of that group; plus at most the "
                    "single best carried learning-rate or weight-decay change. Nothing carried: unchanged B-corn.")


class CarryError(ValueError):
    """The rule cannot be applied to this report (a recipe or seed is missing, or a fit is unfinished)."""


def _seed_scores(report: dict, recipe: str, seeds: tuple[int, ...], scope: str) -> list[float]:
    entry = report.get("recipes", {}).get(recipe)
    if entry is None:
        raise CarryError(f"the report has no recipe '{recipe}'")
    stored = dict(zip([int(s) for s in entry["seeds"]], entry["scopes"][scope]["macro_f1"]["per_seed"]))
    missing = [s for s in seeds if s not in stored]
    if missing:
        raise CarryError(f"recipe '{recipe}' has no finished seed {missing} in the report")
    return [float(stored[s]) for s in seeds]


def carry_table(report: dict, *, baseline: str = BASELINE, variants: tuple[str, ...] = (COMBINED, *STRUCTURAL, *OPTIMISER),
                seeds: tuple[int, ...] = SEEDS, scope: str = SCOPE, margin: float = MARGIN) -> dict:
    """Apply the carry rule to every variant of a finished batch report."""
    if report.get("not_finished"):
        raise CarryError(f"the report lists unfinished fits: {report['not_finished']}")
    base = _seed_scores(report, baseline, seeds, scope)
    base_mean = sum(base) / len(base)
    rows = {}
    for name in variants:
        scores = _seed_scores(report, name, seeds, scope)
        mean = sum(scores) / len(scores)
        above_each = [v > b for v, b in zip(scores, base)]
        enough = mean - base_mean >= margin - TOLERANCE
        rows[name] = {"per_seed": scores, "mean": mean, "difference_of_means": mean - base_mean,
                      "difference_per_seed": [v - b for v, b in zip(scores, base)],
                      "mean_at_least_margin_above": bool(enough), "above_in_every_seed": bool(all(above_each)),
                      "carried": bool(enough and all(above_each))}
    return {"rule": RULE_TEXT, "scope": scope, "seeds": list(seeds), "margin": margin, "baseline": baseline,
            "baseline_per_seed": base, "baseline_mean": base_mean, "threshold_for_the_mean": base_mean + margin,
            "variants": rows, "carried": [name for name, row in rows.items() if row["carried"]],
            "batch": report.get("batch"), "manifest_sha256": report.get("manifest_sha256"),
            "evaluation": "development model selection; out-of-fold macro-F1; the test folds are not read"}


def _flat(tree: dict, prefix: str = "") -> dict:
    out = {}
    for key, value in tree.items():
        if isinstance(value, dict):
            out.update(_flat(value, f"{prefix}{key}."))
        else:
            out[f"{prefix}{key}"] = value
    return out


def recipe_settings(config_dir: str | Path, name: str) -> dict:
    """Every setting of a recipe file as dotted keys, without the recipe's own name."""
    path = Path(config_dir) / f"{name}.yaml"
    if not path.exists():
        raise CarryError(f"no recipe file {path}")
    flat = _flat(yaml.safe_load(path.read_text()))
    flat.pop("record.name", None)
    return flat


def changes_of(config_dir: str | Path, variant: str, baseline: str = BASELINE) -> dict:
    """What a variant's recipe file sets differently from the baseline's (dotted key -> the variant's value)."""
    base, other = recipe_settings(config_dir, baseline), recipe_settings(config_dir, variant)
    removed = [key for key in base if key not in other]
    if removed:
        raise CarryError(f"recipe '{variant}' lacks settings of '{baseline}': {removed}")
    return {key: value for key, value in other.items() if base.get(key, _MISSING) != value}


_MISSING = object()


def compose_c3(table: dict, config_dir: str | Path, *, known: tuple[str, ...] = (BASELINE, COMBINED, *STRUCTURAL, *OPTIMISER)) -> dict:
    """The recipe of C3 from a carry table, by the recorded composition rule."""
    rows, carried = table["variants"], set(table["carried"])
    baseline = table["baseline"]
    parts: list[str] = []
    if COMBINED in carried:
        parts.append(COMBINED)
    else:
        parts.extend(name for name in STRUCTURAL if name in carried)
    optimiser = [name for name in OPTIMISER if name in carried]
    if optimiser:
        parts.append(max(optimiser, key=lambda name: rows[name]["mean"]))    # ties: the first in OPTIMISER
    changes: dict = {}
    for name in parts:
        for key, value in changes_of(config_dir, name, baseline).items():
            if key in changes and changes[key] != value:
                raise CarryError(f"'{name}' sets {key}={value}, another carried change sets {changes[key]}")
            changes[key] = value
    target = {**recipe_settings(config_dir, baseline), **changes}
    same = [name for name in known if recipe_settings(config_dir, name) == target]
    return {"composition_rule": COMPOSITION_TEXT, "carried": sorted(carried), "used": parts,
            "not_used_although_carried": sorted(carried - set(parts)),
            "recipe": same[0] if same else NEW_NAME, "recipe_file_exists": bool(same),
            "changes_from_baseline": changes, "seeds": list(C3_SEEDS), "fits": 4 * len(C3_SEEDS),
            "decoder": f"mirror averaging, then rule {C3_DECODER} (seed average, prior correction tau 0.5, ordinal median)",
            "what_it_is": ("unchanged baseline with five fresh seeds: an ensemble-size check" if not parts
                           else "baseline plus the carried changes, five fresh seeds")}


def carry_report(report: dict, config_dir: str | Path) -> dict:
    """Carry table and the recipe of C3 for one finished batch report."""
    table = carry_table(report)
    return {**table, "c3": compose_c3(table, config_dir)}
