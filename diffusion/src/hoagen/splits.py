"""Participant-level splitting and the leakage checks every stage relies on.

The unit of splitting is a *group*: one participant, or several participants
that turned out to share an image. All crops of a group (every joint, every
duplicate) get the same fold, and a fold belongs to exactly one of
train / val / test.

A manifest can also hold a split that was made outside this pipeline
(``import-split``, see ``split_import.py``). Such a manifest has no folds, and
the functions at the top of this module keep it that way: nothing reads folds
into it, ``audit`` does not replace it, and every load compares it with the
record of its import.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Hashable, Iterable, Mapping, Sequence

import pandas as pd

# A manifest written by ``import-split`` carries a split that was made outside this pipeline. Such a
# manifest has no folds: every row holds this value in the ``fold`` column.
NO_FOLD = -1
# The record ``import-split`` writes next to that manifest (source files, hashes, checks).
IMPORT_RECORD = "split_import.json"
FOLD_COMMANDS = ("cv-run", "cv-rescore", "cv-report", "cv-posthoc", "cv-carry", "gen-train", "gen-edit")


class FixedSplitError(RuntimeError):
    """Something was about to re-split, re-read or replace a split that was imported from outside."""


def is_fixed_split(manifest: pd.DataFrame) -> bool:
    """True if the manifest holds an imported split (no row has a fold). A mixture of both kinds is refused."""
    folds = manifest["fold"].astype(int)
    absent = folds == NO_FOLD
    if len(folds) and absent.all():
        return True
    if (folds < 0).any():
        raise FixedSplitError("the manifest mixes rows with and without a fold; neither `audit` nor `import-split` "
                              "writes such a file")
    return False


def require_folds(manifest: pd.DataFrame, what: str) -> None:
    """Refuse anything that works on folds when the manifest holds an imported fixed split."""
    if is_fixed_split(manifest):
        raise FixedSplitError(
            f"{what} works on the folds that `audit` deals. This manifest holds an imported fixed split (train, "
            "validation and test were given from outside; it has no folds), and reading folds into it would split "
            f"its participants again. Not available on an imported split: {', '.join(FOLD_COMMANDS)}. The stages of "
            "the main pipeline (train-classifier, train-diffusion, tune-edit, generate, downstream, freeze, "
            "evaluate-test) use the imported train, validation and test rows as they are.")


def holds_fixed_split(run_dir: str | Path) -> bool:
    """True if ``run_dir`` holds an imported split: the import record, or a manifest without folds."""
    run_dir = Path(run_dir)
    if (run_dir / IMPORT_RECORD).exists():
        return True
    manifest = run_dir / "manifest.csv"
    if not manifest.exists() or "fold" not in pd.read_csv(manifest, nrows=0).columns:
        return False
    folds = pd.read_csv(manifest, usecols=["fold"])["fold"]
    return bool(len(folds) and (folds == NO_FOLD).any())


def refuse_fold_command(run_dir: str | Path, command: str) -> None:
    """Called before a fold-based command does anything in ``run_dir``."""
    if holds_fixed_split(run_dir):
        raise FixedSplitError(
            f"`{command}` works on the folds that `audit` deals, and {run_dir} holds an imported fixed split "
            f"({IMPORT_RECORD}). Its participants keep the train / validation / test assignment they were imported "
            f"with; they are not dealt into folds. Not available here: {', '.join(FOLD_COMMANDS)}.")


def refuse_audit(run_dir: str | Path) -> None:
    """Called before `audit` scans a crop or writes a file: it never replaces an imported split."""
    if holds_fixed_split(run_dir):
        raise FixedSplitError(
            f"{run_dir} holds an imported split. `audit` would replace its manifest with a split dealt by this "
            "pipeline, and every later stage would then use other train, validation and test participants. "
            "Run `audit` in another run directory.")


def check_import_record(record_path: str | Path, manifest: pd.DataFrame, manifest_sha256: str,
                        joints: Iterable[str]) -> None:
    """Every load of a manifest runs this. It does nothing for a manifest that `audit` wrote.

    An imported split is pinned by its import record: the manifest that is
    loaded must be, byte for byte, the file ``import-split`` wrote, and the
    configuration must use every joint of the imported cohort. So an imported
    manifest that was edited afterwards, or copied without its record, or
    narrowed to some of its joints, cannot be trained on quietly.
    """
    record_path = Path(record_path)
    fixed = is_fixed_split(manifest)
    if not record_path.exists():
        if fixed:
            raise FixedSplitError(
                f"the manifest has no folds (an imported split), but its import record {record_path} is missing. "
                "Without the record nothing shows which external file the split came from. Run `import-split` "
                "again into a new run directory.")
        return
    if not fixed:
        raise FixedSplitError(
            f"{record_path} says this run directory holds an imported split, but manifest.csv has folds: it is not "
            "the imported manifest. Use a separate run directory for each split.")
    recorded = json.loads(record_path.read_text()).get("manifest_sha256")
    if str(recorded) != str(manifest_sha256):
        raise FixedSplitError(
            f"manifest.csv is not the file `import-split` wrote (recorded {str(recorded)[:12]}..., found "
            f"{str(manifest_sha256)[:12]}...). The imported cohort, labels or split may have been changed. Run "
            "`import-split` again into a new run directory.")
    cohort, asked = sorted(set(manifest["joint"])), sorted({str(j) for j in joints})
    if asked != cohort:
        raise FixedSplitError(
            f"data.joints is {asked}, the imported cohort has the joints {cohort}. Every stage uses the whole "
            "imported cohort; set data.joints to exactly these joints.")


class UnionFind:
    """Merges items into groups; used to tie together participants that share an image."""

    def __init__(self) -> None:
        self.parent: dict[Hashable, Hashable] = {}

    def find(self, item: Hashable) -> Hashable:
        self.parent.setdefault(item, item)
        root = item
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[item] != root:          # path compression
            self.parent[item], item = root, self.parent[item]
        return root

    def union(self, a: Hashable, b: Hashable) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            # The smaller id becomes the root, so group names do not depend on input order.
            lo, hi = (ra, rb) if ra < rb else (rb, ra)
            self.parent[hi] = lo


def _hash_key(seed: int, salt: str, item: Hashable) -> str:
    return hashlib.sha256(f"{seed}:{salt}:{item}".encode()).hexdigest()


def assign_folds(strata: Mapping[Hashable, Sequence[int]], n_folds: int, seed: int) -> dict[Hashable, int]:
    """Deal groups into folds so that every stratum is spread evenly.

    ``strata`` maps a group to its stratification key (for example the baseline
    grades of its DIP joints). Groups are ordered by key, ties broken by a
    seeded hash, and dealt out in turn. Every run of equal keys therefore lands
    in the folds with counts that differ by at most one, and the result depends
    only on the group ids, their keys and the seed.
    """
    order = sorted(strata, key=lambda g: (tuple(strata[g]), _hash_key(seed, "fold", g)))
    return {group: i % n_folds for i, group in enumerate(order)}


def split_of_fold(fold: int, test_folds: Iterable[int], val_folds: Iterable[int]) -> str:
    if fold in set(test_folds):
        return "test"
    if fold in set(val_folds):
        return "val"
    return "train"


def assign_bilevel_roles(train_strata: Mapping[Hashable, Sequence[int]], outer_fraction: float,
                         seed: int) -> dict[Hashable, str]:
    """Mark a share of the TRAIN groups as the outer set of the optional bilevel step.

    The outer set supplies the loss that is differentiated. It is carved out of
    train, so it never touches the validation set (model selection) or the test set.
    """
    if not 0.0 < outer_fraction < 1.0:
        return {group: "inner" for group in train_strata}
    every = max(2, round(1.0 / outer_fraction))
    order = sorted(train_strata, key=lambda g: (tuple(train_strata[g]), _hash_key(seed, "bilevel", g)))
    return {group: ("outer" if i % every == 0 else "inner") for i, group in enumerate(order)}


def verify_manifest(manifest: pd.DataFrame) -> dict[str, bool]:
    """Raise ``AssertionError`` on any leak between splits; return the checks that passed.

    Called when the manifest is built and again every time it is loaded, so a
    hand-edited or stale manifest cannot be trained on quietly.
    """
    checks: dict[str, bool] = {}

    per_pid = manifest.groupby("pid")["split"].nunique()
    assert (per_pid == 1).all(), f"participants in more than one split: {list(per_pid[per_pid > 1].index[:5])}"
    checks["each_participant_in_one_split"] = True

    per_group = manifest.groupby("group_id")["split"].nunique()
    assert (per_group == 1).all(), f"groups in more than one split: {list(per_group[per_group > 1].index[:5])}"
    checks["each_group_in_one_split"] = True

    per_pid_group = manifest.groupby("pid")["group_id"].nunique()
    assert (per_pid_group == 1).all(), "a participant belongs to two groups"
    checks["each_participant_in_one_group"] = True

    # An image (by decoded pixels) may not sit on both sides of a split. Only crops
    # that can be loaded are checked: excluded ones (blank, for example) are identical
    # to each other by nature and never reach a model.
    loadable = manifest[manifest["usable"].astype(bool)]
    per_hash = loadable.groupby("pixel_sha256")["split"].nunique()
    assert (per_hash == 1).all(), "identical images found in two splits"
    checks["no_identical_image_across_splits"] = True

    assert set(manifest["split"].unique()) <= {"train", "val", "test"}, "unknown split name"
    checks["split_names_valid"] = True

    roles = manifest.loc[manifest["split"] != "train", "bilevel_role"].fillna("")
    assert (roles == "").all(), "bilevel roles may only be given to train participants"
    per_group_role = manifest[manifest["split"] == "train"].groupby("group_id")["bilevel_role"].nunique()
    assert (per_group_role == 1).all(), "a train group has both bilevel roles"
    checks["bilevel_roles_inside_train_only"] = True
    return checks
