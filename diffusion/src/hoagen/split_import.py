"""Import a cohort and a train / validation / test split that were made outside this pipeline.

``audit`` builds the manifest of a run from the label sheet and the crop folder
and deals the participants into folds itself. A teammate may already have
frozen a cohort and a split in a file of their own (an "external manifest"),
and two methods can only be compared fairly if both use that file.
``import-split`` writes the manifest of a run from such a file without
changing an assignment:

* the cohort is exactly the rows of the external file, no more and no fewer;
* the label of a row is the grade in the external file, and it must equal the
  baseline (v00) grade in the label sheet;
* the split of a row is the split in the external file.

Nothing is repaired. Before anything is written, the external file is checked
against itself, against the label sheet and against the crop files:

* the columns exist and no cell is empty or malformed;
* ``sample_id``, ``patient_id``, ``joint`` and ``filename`` say the same thing;
* no row appears twice, and every participant is in one split only;
* every listed crop exists and decodes;
* every participant is in the sheet, every label equals the sheet's baseline
  grade, and no label rests on repeated sheet rows that disagree;
* no image (by decoded pixels) is on two sides of the split, and no group of
  participants that share an identical or near-identical image is.

Any of these stops the import with ``SplitImportError``, which lists every
problem found. The way forward is then to ask the owner of the file.

What is reported and does NOT stop the import: where this pipeline's own
quality rules disagree with the external cohort. Rows the rules of ``audit``
would have excluded stay in the cohort (``usable`` is true for every imported
row; the flags are kept in the ``flags`` column), and crops those rules would
have kept but the external cohort leaves out stay out. Both are counted in
the import record.

The manifest written here has no folds (``fold`` is ``splits.NO_FOLD`` in
every row). The commands that work on folds (``cv-run``, ``gen-train`` and the
others in ``splits.FOLD_COMMANDS``) refuse such a manifest, and ``audit``
refuses to overwrite it. The manifest is pinned by ``split_import.json``: every
later load compares its SHA-256 with that record (``splits.check_import_record``).

No model is trained here. Test crops are decoded for the checks (hashes, size,
quality statistics), as ``audit`` does for every crop; they are never loaded
for a model through this module.
"""

from __future__ import annotations

import hashlib
import io
import os
import re
import socket
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from .audit import (GRADES, JOINT_RE, MANIFEST_COLUMNS, _label_column, _table, find_duplicates, grade_or_none,
                    load_manifest, read_sheet, scan_images)
from .config import Cfg, config_hash, save_resolved
from .splits import FOLD_COMMANDS, IMPORT_RECORD, NO_FOLD, assign_bilevel_roles, verify_manifest
from .utils import read_json, write_json

REQUIRED_COLUMNS = ["sample_id", "patient_id", "joint", "joint_group", "hand", "kl_grade", "filename", "split"]
# Further scores some external manifests carry. They are compared with the sheet and not imported.
SCORE_COLUMNS = {"op_score": "OP", "jsn_score": "JSN", "er_score": "ER"}
SPLITS = ("train", "val", "test")
PROBLEMS_NAME = "split_import_problems.json"
REPORT_NAME = "split_import.md"
EXTERNAL_JOINT = re.compile(r"(dip|pip|mcp)([2-5])", re.IGNORECASE)
PARTICIPANT = re.compile(r"[1-9][0-9]*")


class SplitImportError(RuntimeError):
    """The external manifest cannot be imported as it is. ``problems`` lists everything that was found."""

    def __init__(self, problems: list[dict]) -> None:
        self.problems = problems
        self.problems_file: str | None = None      # set by `import_split` when the full lists were written
        lines = [f"the external split cannot be imported: {len(problems)} problem(s) found, nothing was written"]
        for p in problems:
            shown = ", ".join(p["examples"][:5])
            more = f" (and {len(p['examples']) - 5} more)" if len(p["examples"]) > 5 else ""
            lines.append(f" - {p['check']}: {p['message']}" + (f" [{shown}{more}]" if shown else ""))
        super().__init__("\n".join(lines))


class _Problems:
    """Collects blocking problems so that one run of the import reports all of them."""

    def __init__(self) -> None:
        self.items: list[dict] = []

    def add(self, check: str, message: str, examples=()) -> None:
        examples = [str(e) for e in examples]
        self.items.append({"check": check, "message": message, "count": len(examples), "examples": examples})

    def stop_if_any(self) -> None:
        if self.items:
            raise SplitImportError(self.items)


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _int_or_none(raw: Any) -> int | None:
    """A sheet or CSV cell as a whole number, or ``None`` when it is empty or not a number."""
    if raw is None:
        return None
    text = str(raw).strip()
    if text == "" or text.lower() == "nan":
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    return int(value) if np.isfinite(value) and value == int(value) else None


def _where(table: pd.DataFrame, mask) -> list[str]:
    """Rows of the external file as ``line N (sample_id)``; the header is line 1."""
    return [f"line {i + 2} ({table.at[i, 'sample_id']})" for i in np.flatnonzero(np.asarray(mask))]


# --------------------------------------------------------------------------- the external file by itself


def read_external(path: str | Path, expect_sha256: str | None = None) -> tuple[pd.DataFrame, dict]:
    """Read the external manifest as text, check its form, and return it with typed columns added.

    Added columns: ``pid`` (int), ``joint_lower``, ``jtype``, ``finger``, ``kl``, ``hand_value``.
    Raises ``SplitImportError`` when the file is not the expected one or its rows are not well formed;
    the sheet and the crops are only consulted after this has passed.
    """
    path = Path(path)
    raw = path.read_bytes()
    digest = _sha(raw)
    problems = _Problems()
    if expect_sha256 and digest != str(expect_sha256).strip().lower():
        problems.add("source file", f"{path} has SHA-256 {digest}, expected {str(expect_sha256).strip().lower()}")
        problems.stop_if_any()
    table = pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False)
    info = {"path": str(path.resolve()), "sha256": digest, "bytes": len(raw), "rows": int(len(table)),
            "columns": [str(c) for c in table.columns],
            "sha256_was_pinned": bool(expect_sha256)}
    missing = [c for c in REQUIRED_COLUMNS if c not in table.columns]
    if missing:
        problems.add("columns", f"required column(s) missing: {missing}; the file has {info['columns']}")
        problems.stop_if_any()
    if table.empty:
        problems.add("rows", "the file has no rows")
        problems.stop_if_any()
    info["columns_compared_with_the_sheet_but_not_imported"] = [c for c in SCORE_COLUMNS if c in table.columns]
    info["columns_ignored"] = [c for c in table.columns if c not in REQUIRED_COLUMNS and c not in SCORE_COLUMNS]

    for column in REQUIRED_COLUMNS:
        if column == "hand":
            continue                                    # an empty hand cell is allowed if the sheet has none either
        empty = table[column].str.strip() == ""
        if empty.any():
            problems.add("empty cell", f"column '{column}' is empty in {int(empty.sum())} row(s)", _where(table, empty))
    bad_pid = ~table["patient_id"].map(lambda v: bool(PARTICIPANT.fullmatch(v)))
    if bad_pid.any():
        problems.add("patient_id", f"{int(bad_pid.sum())} value(s) are not a participant number", _where(table, bad_pid))
    bad_joint = ~table["joint"].map(lambda v: bool(EXTERNAL_JOINT.fullmatch(v)))
    if bad_joint.any():
        problems.add("joint", f"{int(bad_joint.sum())} value(s) are not DIP/PIP/MCP 2-5", _where(table, bad_joint))
    grades = table["kl_grade"].map(grade_or_none)
    bad_grade = grades.isna()
    if bad_grade.any():
        problems.add("kl_grade", f"{int(bad_grade.sum())} value(s) are not a grade 0-4", _where(table, bad_grade))
    bad_split = ~table["split"].isin(SPLITS)
    if bad_split.any():
        problems.add("split", f"{int(bad_split.sum())} value(s) are not one of {list(SPLITS)}: "
                              f"{sorted(set(table.loc[bad_split, 'split']))[:5]}", _where(table, bad_split))
    hands = table["hand"].map(_int_or_none)
    bad_hand = (table["hand"].str.strip() != "") & hands.isna()
    if bad_hand.any():
        problems.add("hand", f"{int(bad_hand.sum())} value(s) are not a whole number", _where(table, bad_hand))
    problems.stop_if_any()                              # the checks below need well-formed cells

    table = table.copy()
    table["pid"] = table["patient_id"].astype(int)
    table["joint_lower"] = table["joint"].str.lower()
    table["jtype"] = table["joint_lower"].str[:3]
    table["finger"] = table["joint_lower"].str[3:].astype(int)
    table["kl"] = grades.astype(int)
    table["hand_value"] = pd.array(hands.tolist(), dtype="Int64")

    wrong_group = table["joint_group"].str.lower() != table["jtype"]
    if wrong_group.any():
        problems.add("joint_group", f"{int(wrong_group.sum())} row(s) whose joint_group is not the type of their joint",
                     _where(table, wrong_group))
    wrong_id = table["sample_id"] != table["patient_id"] + "_" + table["joint_lower"]
    if wrong_id.any():
        problems.add("sample_id", f"{int(wrong_id.sum())} row(s) whose sample_id is not <patient_id>_<joint>",
                     _where(table, wrong_id))
    wrong_name = table["filename"] != table["patient_id"] + "_" + table["joint_lower"] + ".png"
    if wrong_name.any():
        problems.add("filename", f"{int(wrong_name.sum())} row(s) whose filename is not <patient_id>_<joint>.png, so "
                                 "the crop would belong to another participant or joint than the row says",
                     _where(table, wrong_name))
    for what, keys in (("sample_id", ["sample_id"]), ("filename", ["filename"]),
                       ("participant and joint", ["pid", "joint_lower"])):
        repeated = table.duplicated(keys, keep=False)
        if repeated.any():
            problems.add("repeated row", f"{int(repeated.sum())} rows share their {what} with another row",
                         _where(table, repeated))
    per_participant = table.groupby("pid")["split"].nunique()
    straddling = per_participant[per_participant > 1].index
    if len(straddling):
        problems.add("participant in two splits", f"{len(straddling)} participant(s) have rows in more than one split",
                     [f"{pid}: {sorted(set(table.loc[table['pid'] == pid, 'split']))}" for pid in straddling])
    absent = [s for s in SPLITS if not (table["split"] == s).any()]
    if absent:
        problems.add("split", f"no row is in {absent}; the pipeline needs train, validation and test")
    problems.stop_if_any()
    return table, info


def read_source_config(path: str | Path | None, table: pd.DataFrame, problems: _Problems) -> dict | None:
    """The configuration the external split was made with: its hash, what it declares, and whether the rows agree."""
    if path is None:
        return None
    path = Path(path)
    raw = path.read_bytes()
    declared = yaml.safe_load(raw) or {}
    dataset = declared.get("dataset") or {}
    out = {"path": str(path.resolve()), "sha256": _sha(raw), "bytes": len(raw), "declared": declared}
    visit = dataset.get("visit")
    if visit is not None and str(visit) != "v00":
        problems.add("source configuration", f"it declares visit '{visit}'. This pipeline's label is the baseline "
                                             "(v00) grade, so a split made on another visit's grades is not imported")
    if dataset.get("joints") is not None:
        declared_joints = sorted(str(j).lower() for j in dataset["joints"])
        beyond = sorted(set(table["joint_lower"]) - set(declared_joints))
        if beyond:
            problems.add("source configuration", f"the manifest has joints {beyond} that the configuration "
                                                 f"({declared_joints}) does not list: they do not belong together")
        out["declared_joints_without_rows"] = sorted(set(declared_joints) - set(table["joint_lower"]))
    if dataset.get("valid_kl_grades") is not None:
        beyond = sorted(set(table["kl"]) - {int(g) for g in dataset["valid_kl_grades"]})
        if beyond:
            problems.add("source configuration", f"the manifest has grades {beyond} outside valid_kl_grades")
    declared_split = declared.get("split") or {}
    participants = table.groupby("split")["pid"].nunique()
    total = int(table["pid"].nunique())
    out["declared_split"] = declared_split
    out["observed_share_of_participants"] = {s: round(int(participants.get(s, 0)) / total, 4) for s in SPLITS}
    out["note"] = ("The declared ratios and seed are recorded, not re-applied. The saved assignment of each row is "
                   "what was imported.")
    return out


# --------------------------------------------------------------------------- the checks against sheet and crops


def _score_column(joint: str, suffix: str) -> str:
    return f"v00{joint[:-1].upper()}{joint[-1]}_{suffix}"


def build_import(cfg: Cfg, manifest_path: str | Path, source_config: str | Path | None = None,
                 expect_sha256: str | None = None, previous_manifest: str | Path | None = None
                 ) -> tuple[pd.DataFrame, dict]:
    """Check the external manifest against the sheet and the crops; return this pipeline's manifest and the record.

    Raises ``SplitImportError`` with every problem found. Writes nothing.
    """
    table, source = read_external(manifest_path, expect_sha256)
    problems = _Problems()
    config_info = read_source_config(source_config, table, problems)
    joints = sorted(set(table["joint_lower"]))
    asked = sorted({str(j) for j in cfg.data.joints})
    if asked != joints:
        problems.add("data.joints", f"the configuration has data.joints {asked}, the external cohort has {joints}. "
                                    "Set data.joints to exactly these joints, so that every stage uses the whole cohort")
    root = Path(cfg.data.image_dir)
    if not root.is_dir():
        problems.add("data.image_dir", f"{root} is not a folder")
        problems.stop_if_any()

    # --- the crop files: do they exist, do they decode, what do they hold?
    present = {p.name for p in root.iterdir() if p.is_file()}
    missing = ~table["filename"].isin(present)
    if missing.any():
        problems.add("missing crop", f"{int(missing.sum())} listed crop file(s) are not in {root}",
                     list(table.loc[missing, "filename"]))
    # All crops of the cohort's joints are scanned, so that the cohort can be compared with what `audit` would keep.
    in_scope = sorted(name for name in present
                      if (match := JOINT_RE.match(name)) and match.group(2) + match.group(3) in joints)
    frame, thumbs, _ = scan_images(cfg, in_scope)
    listed = frame["file"].isin(set(table["filename"])).to_numpy() if len(frame) else np.zeros(0, bool)
    cohort = frame[listed].reset_index(drop=True)
    unreadable = cohort["_flags"].map(lambda flags: "unreadable" in flags) if len(cohort) else pd.Series([], dtype=bool)
    if len(cohort) and unreadable.any():
        problems.add("unreadable crop", f"{int(unreadable.sum())} listed crop file(s) cannot be decoded",
                     list(cohort.loc[unreadable, "file"]))

    # --- the label sheet: is every participant there, and is every label its baseline grade?
    people, sheet_info = read_sheet(cfg)
    known = set(int(p) for p in people.index)
    conflicting = {(int(d["id"]), str(c)) for d in sheet_info["duplicated_participant_rows"] for c in d["label_conflicts"]}

    def sheet_grade(pid: int, joint: str, visit: str = "v00") -> int | None:
        column = _label_column(visit, joint)
        return grade_or_none(people.at[pid, column]) if pid in known and column in people.columns else None

    not_in_sheet, from_conflict, no_grade, other_grade, other_hand = [], [], [], [], []
    for sample, pid, joint, grade, hand in zip(table["sample_id"], table["pid"], table["joint_lower"], table["kl"],
                                               table["hand_value"]):
        if pid not in known:
            not_in_sheet.append(sample)
            continue
        if (pid, _label_column("v00", joint)) in conflicting:
            from_conflict.append(sample)
            continue
        in_sheet = sheet_grade(pid, joint)
        if in_sheet is None:
            no_grade.append(sample)
        elif in_sheet != grade:
            other_grade.append(f"{sample}: file says {grade}, sheet says {in_sheet}")
        if "Hand" in people.columns:
            sheet_hand = _int_or_none(people.at[pid, "Hand"])
            if sheet_hand != (None if pd.isna(hand) else int(hand)):
                other_hand.append(f"{sample}: file says {hand}, sheet says {sheet_hand}")
    if not_in_sheet:
        problems.add("participant not in the sheet", f"{len(not_in_sheet)} row(s) whose participant has no row in "
                                                     f"{cfg.data.sheet}", not_in_sheet)
    if from_conflict:
        problems.add("conflicting labels", f"{len(from_conflict)} row(s) whose participant appears more than once in "
                                           "the sheet with different baseline grades for this joint", from_conflict)
    if no_grade:
        problems.add("no baseline grade", f"{len(no_grade)} row(s) for which the sheet has no valid baseline (v00) "
                                          "grade", no_grade)
    if other_grade:
        problems.add("label differs from the sheet", f"{len(other_grade)} row(s) whose kl_grade is not the sheet's "
                                                     "baseline (v00) grade", other_grade)
    if other_hand:
        problems.add("hand differs from the sheet", f"{len(other_hand)} row(s) whose hand is not the sheet's Hand",
                     other_hand)

    # --- further scores of the external file: compared with the sheet, not imported and not blocking.
    scores: dict[str, Any] = {}
    for column, suffix in SCORE_COLUMNS.items():
        if column not in table.columns:
            continue
        compared, differing = 0, 0
        for pid, joint, value in zip(table["pid"], table["joint_lower"], table[column]):
            sheet_column = _score_column(joint, suffix)
            if pid in known and sheet_column in people.columns:
                compared += 1
                differing += _int_or_none(value) != _int_or_none(people.at[pid, sheet_column])
        scores[column] = {"sheet_columns": f"v00<JOINT>_{suffix}", "rows_compared": compared,
                          "rows_that_differ_from_the_sheet": int(differing)}

    # --- identical and near-identical images: none may sit on two sides of the split.
    split_of_file = dict(zip(table["filename"], table["split"]))
    duplicates: dict[str, Any] = {}
    if len(cohort):
        cohort["split"] = cohort["file"].map(split_of_file)
        per_hash = cohort.groupby("pixel_sha256")["split"].nunique()
        crossing = list(per_hash[per_hash > 1].index)
        if crossing:
            problems.add("identical image in two splits",
                         f"{len(crossing)} image(s) (same decoded pixels) are listed in more than one split",
                         [" = ".join(f"{f} ({s})" for f, s in zip(block["file"], block["split"]))
                          for _, block in cohort[cohort["pixel_sha256"].isin(crossing)].groupby("pixel_sha256")])
        groups, duplicates = find_duplicates(cohort, thumbs[listed], cfg)
        cohort["group_id"] = [f"g{groups.find(int(p))}" for p in cohort["pid"]]
        per_group = cohort.groupby("group_id")["split"].nunique()
        torn = list(per_group[per_group > 1].index)
        if torn:
            pairs = [f"{p['a']} ({split_of_file[p['a']]}) ~ {p['b']} ({split_of_file[p['b']]}), thumbnail correlation "
                     f"{p['corr']}" for p in duplicates["near_duplicate_pairs"]
                     if split_of_file[p["a"]] != split_of_file[p["b"]]]
            members = [f"{g}: " + ", ".join(f"{pid} ({split})" for pid, split in
                                             sorted(set(zip(block["pid"], block["split"]))))
                       for g, block in cohort[cohort["group_id"].isin(torn)].groupby("group_id")]
            problems.add("shared image across splits",
                         f"{len(torn)} group(s) of participants that share an identical or near-identical image "
                         f"(thumbnail correlation at or above {cfg.quality.near_duplicate_corr}) have members in "
                         "different splits", pairs + members)
        largest = int(cohort.groupby("group_id")["pid"].nunique().max())
        if largest > int(cfg.quality.max_group_participants):
            problems.add("duplicate screen", f"it tied {largest} participants into one group (limit "
                                             f"{cfg.quality.max_group_participants}); someone has to look")
    problems.stop_if_any()

    # --- every check passed: build this pipeline's manifest, one row per row of the external file.
    by_file = table.set_index("filename")
    rows = by_file.loc[cohort["file"]]
    if not (rows["pid"].to_numpy() == cohort["pid"].to_numpy()).all() or \
            not (rows["joint_lower"].to_numpy() == cohort["joint"].to_numpy()).all():
        raise RuntimeError("internal error: a crop's file name and its row disagree after the checks passed")
    pids = [int(p) for p in cohort["pid"]]
    manifest = pd.DataFrame({
        "file": cohort["file"].to_numpy(), "pid": pids,
        "duryeaid": pd.array([_int_or_none(people.at[p, "duryeaid"]) if "duryeaid" in people.columns else None
                              for p in pids], dtype="Int64"),
        "group_id": cohort["group_id"].to_numpy(), "joint": cohort["joint"].to_numpy(),
        "jtype": cohort["jtype"].to_numpy(), "finger": cohort["finger"].astype(int).to_numpy(),
        "hand": pd.array([_int_or_none(people.at[p, "Hand"]) if "Hand" in people.columns else None for p in pids],
                         dtype="Int64"),
        "in_sheet": True,
        "kl_v00": pd.array(rows["kl"].tolist(), dtype="Int64"),
        "audit_kl_v06": pd.array([sheet_grade(p, j, "v06") for p, j in zip(pids, cohort["joint"])], dtype="Int64"),
        "width": cohort["width"].to_numpy(), "height": cohort["height"].to_numpy(), "mode": cohort["mode"].to_numpy(),
        "fg_fraction": cohort["fg_fraction"].to_numpy(), "fg_range": cohort["fg_range"].to_numpy(),
        "center_fg": cohort["center_fg"].to_numpy(), "mean": cohort["mean"].to_numpy(), "std": cohort["std"].to_numpy(),
        "flags": cohort["_flags"].map(lambda flags: ";".join(sorted(flags))).to_numpy(),
        # The external cohort is used as it is: no imported row is excluded by this pipeline's quality rules.
        "usable": True,
        "file_sha256": cohort["file_sha256"].to_numpy(), "pixel_sha256": cohort["pixel_sha256"].to_numpy(),
        "fold": NO_FOLD, "split": rows["split"].to_numpy(),
    })
    # The optional bilevel step needs an outer part of TRAIN. It is carved out of the imported train
    # participants with the rule `audit` uses; validation and test are not touched by it.
    strat_joints = list(cfg.split.stratify_joints)
    grade_of = {(g, j): int(k) for g, j, k in zip(manifest["group_id"], manifest["joint"], manifest["kl_v00"])}
    train_groups = sorted(manifest.loc[manifest["split"] == "train", "group_id"].unique())
    roles = assign_bilevel_roles({g: tuple(grade_of.get((g, j), -1) for j in strat_joints) for g in train_groups},
                                 cfg.split.bilevel_outer_fraction, cfg.split.seed)
    manifest["bilevel_role"] = [roles.get(g, "") if s == "train" else ""
                                for g, s in zip(manifest["group_id"], manifest["split"])]
    manifest = manifest[MANIFEST_COLUMNS].sort_values("file").reset_index(drop=True)
    leakage_checks = verify_manifest(manifest)
    if len(manifest) != len(table) or set(manifest["file"]) != set(table["filename"]):
        raise RuntimeError("internal error: the manifest does not hold exactly the rows of the external file")

    # --- where this pipeline's quality rules disagree with the external cohort (reported, never applied).
    excluding = set(cfg.quality.exclude)
    flag_counts: Counter = Counter()
    for flags in cohort["_flags"]:
        flag_counts.update(flags)
    would_exclude = cohort[cohort["_flags"].map(lambda flags: bool(set(flags) & excluding))]
    outside = frame[~listed]
    kept_by_audit_rules, reasons = [], Counter()
    for file, pid, joint, flags in zip(outside["file"], outside["pid"], outside["joint"], outside["_flags"]):
        pid = int(pid)
        if pid not in known:
            reasons["participant not in the sheet"] += 1
        elif (pid, _label_column("v00", joint)) in conflicting or sheet_grade(pid, joint) is None:
            reasons["no valid baseline grade"] += 1
        elif set(flags) & excluding:
            reasons["excluded by a quality flag: " + ";".join(sorted(set(flags) & excluding))] += 1
        else:
            kept_by_audit_rules.append((file, joint, sheet_grade(pid, joint)))
    quality = {
        "rule": "Reported only. The imported cohort is used exactly as listed; `usable` is true for every row.",
        "flags_of_this_pipeline_that_exclude": sorted(excluding),
        "flag_counts_in_the_cohort": dict(sorted(flag_counts.items())),
        "cohort_rows_this_pipeline_would_have_excluded": int(len(would_exclude)),
        "those_rows": [{"file": f, "flags": ";".join(sorted(fl)), "split": split_of_file[f]}
                       for f, fl in zip(would_exclude["file"], would_exclude["_flags"])],
        "crops_of_these_joints_in_the_folder": int(len(frame)),
        "crops_outside_the_cohort": int(len(outside)),
        "outside_the_cohort_but_usable_by_this_pipelines_rules": {
            "crops": len(kept_by_audit_rules),
            "by_joint": dict(sorted(Counter(j for _, j, _ in kept_by_audit_rules).items())),
            "by_baseline_grade": {str(g): sum(1 for _, _, k in kept_by_audit_rules if k == g) for g in GRADES},
            "note": "the external cohort leaves these out (its own quality filter); they stay out"},
        "outside_the_cohort_and_not_usable_here_either": dict(sorted(reasons.items())),
    }

    def counts(frame_: pd.DataFrame) -> dict:
        return {s: int((frame_["split"] == s).sum()) for s in SPLITS}

    cohort_info = {
        "rows": int(len(manifest)), "participants": int(manifest["pid"].nunique()), "joints": joints,
        "rows_per_split": counts(manifest),
        "participants_per_split": {s: int(manifest.loc[manifest["split"] == s, "pid"].nunique()) for s in SPLITS},
        "rows_per_split_and_grade": {s: {str(g): int(((manifest["split"] == s) & (manifest["kl_v00"] == g)).sum())
                                         for g in GRADES} for s in SPLITS},
        "rows_per_split_and_joint": {s: {j: int(((manifest["split"] == s) & (manifest["joint"] == j)).sum())
                                         for j in joints} for s in SPLITS},
        "groups": int(manifest["group_id"].nunique()),
        "groups_with_more_than_one_participant": int((manifest.groupby("group_id")["pid"].nunique() > 1).sum()),
        "bilevel_outer_participants": int(manifest.loc[manifest["bilevel_role"] == "outer", "pid"].nunique()),
        "sizes": {f"{w}x{h}": int(n) for (w, h), n in manifest.groupby(["width", "height"]).size().items()},
        "modes": {str(k): int(v) for k, v in manifest["mode"].value_counts().items()},
    }
    lines = "".join(f"{f}:{a}:{b}\n" for f, a, b in zip(manifest["file"], manifest["file_sha256"], manifest["pixel_sha256"]))
    record = {
        "what": ("Split imported from outside this pipeline. The cohort, the labels and the train / validation / test "
                 "assignment are those of the source manifest. Nothing was split again, relabelled, repaired or "
                 "removed."),
        "source_manifest": source, "source_config": config_info,
        "inputs": {"sheet": str(Path(cfg.data.sheet).resolve()), "sheet_sha256": _sha(Path(cfg.data.sheet).read_bytes()),
                   "image_dir": str(root.resolve()),
                   "config_hash_data_quality_split": config_hash(cfg, ["data", "quality", "split"])},
        "column_mapping": {"patient_id": "pid", "filename": "file", "kl_grade": "kl_v00 (the label)",
                           "joint": "joint (lower case), jtype, finger", "split": "split",
                           "hand": "hand (must equal the sheet's Hand)",
                           "sample_id": "checked (<patient_id>_<joint>), not stored",
                           "joint_group": "checked (type of the joint), not stored"},
        "set_by_the_import": {
            "fold": f"{NO_FOLD} in every row: an imported split has no folds",
            "usable": "true in every row: the cohort is used as listed",
            "in_sheet": "true in every row (checked)",
            "group_id": "participants that share an identical or near-identical image (the rule of `audit`), "
                        "else one group per participant; used to resample participants in intervals",
            "bilevel_role": "an outer part of the imported TRAIN participants for the optional bilevel step, "
                            "by the rule of `audit` (split.seed, split.bilevel_outer_fraction)",
            "audit_kl_v06": "the later grade from the sheet, for audit tables only, never a label",
            "duryeaid, width, height, mode, statistics, flags, file_sha256, pixel_sha256": "read from sheet and crops"},
        "cohort": cohort_info,
        "checks_passed": {
            "source_manifest_sha256_was_the_expected_one": True if expect_sha256 else None,
            "required_columns_present_and_no_cell_empty_or_malformed": True,
            "sample_id_patient_id_joint_and_filename_agree": True,
            "no_row_appears_twice": True,
            "every_participant_in_one_split": True,
            "train_validation_and_test_all_present": True,
            "source_configuration_agrees_with_the_rows": True if config_info else None,
            "data_joints_are_the_joints_of_the_cohort": True,
            "every_listed_crop_exists": True,
            "every_listed_crop_decodes": True,
            "every_participant_is_in_the_label_sheet": True,
            "no_label_rests_on_repeated_sheet_rows_that_disagree": True,
            "every_label_equals_the_baseline_grade_of_the_sheet": True,
            "hand_equals_the_sheet": True,
            "no_identical_image_in_two_splits": True,
            "no_group_sharing_an_image_in_two_splits": True,
            "manifest_holds_exactly_the_rows_of_the_source": True,
            "leakage_checks_of_every_later_load": leakage_checks,
        },
        "image_digests": {
            "sha256_of_file_sha256_and_pixel_sha256_of_every_row": _sha(lines.encode()),
            "note": "one line `file:file_sha256:pixel_sha256` per row, in manifest order. Equal on two machines "
                    "means the same crop files were checked on both."},
        "sheet": {k: sheet_info[k] for k in ("rows", "participants", "duplicated_participant_rows") if k in sheet_info},
        "scores_compared_with_the_sheet_but_not_imported": scores,
        "duplicates": {k: duplicates.get(k) for k in (
            "exact_duplicate_clusters", "real_images_shared_by_two_participants", "near_duplicate_threshold",
            "near_duplicate_pair_count", "near_duplicate_pairs", "highest_thumbnail_corr_between_participants",
            "most_similar_pairs_between_participants")},
        "differences_from_this_pipelines_quality_rules": quality,
        "previous_manifest": compare_with_previous(previous_manifest, manifest) if previous_manifest else None,
        "not_available_on_this_split": list(FOLD_COMMANDS),
    }
    record["limits"] = limits_of(record)
    return manifest, record


def compare_with_previous(path: str | Path, manifest: pd.DataFrame) -> dict:
    """How the imported split relates to an earlier manifest of this pipeline (for example the split of earlier runs).

    The point is the test split: a participant who is a test participant now
    may have been a training participant of everything that was fitted under
    the earlier manifest. Counts only; no participant is listed.
    """
    raw = Path(path).read_bytes()
    previous = load_manifest(io.BytesIO(raw))
    by_file = previous.drop_duplicates("file").set_index("file")
    shared = manifest[manifest["file"].isin(by_file.index)]
    then = by_file.loc[shared["file"]]
    split_then = previous.drop_duplicates("pid").set_index("pid")["split"]
    group_then = previous.drop_duplicates("pid").set_index("pid")["group_id"]
    people = manifest.drop_duplicates("pid").set_index("pid")["split"]
    table = {now: {before: int(((people == now) & (split_then.reindex(people.index).fillna("absent") == before)).sum())
                   for before in (*SPLITS, "absent")} for now in SPLITS}
    groups = pd.DataFrame({"group": group_then.reindex(people.index), "split": people}).dropna()
    per_group = groups.groupby("group")
    return {
        "path": str(Path(path).resolve()), "sha256": _sha(raw), "rows": int(len(previous)),
        "cohort_rows_found_there": int(len(shared)), "cohort_rows": int(len(manifest)),
        "same_file_sha256": int((then["file_sha256"].to_numpy() == shared["file_sha256"].to_numpy()).sum()),
        "same_pixel_sha256": int((then["pixel_sha256"].to_numpy() == shared["pixel_sha256"].to_numpy()).sum()),
        "same_baseline_grade": int((then["kl_v00"].reset_index(drop=True)
                                    == shared["kl_v00"].reset_index(drop=True)).fillna(False).sum()),
        "usable_there": int(then["usable"].astype(bool).sum()),
        "participants_by_split_now_and_split_then": table,
        "test_participants_now_that_were_train_or_validation_then": table["test"]["train"] + table["test"]["val"],
        "test_participants_now": int((people == "test").sum()),
        "groups_of_the_earlier_manifest": {
            "with_more_than_one_cohort_participant": int((per_group.size() > 1).sum()),
            "with_members_in_two_splits_now": int((per_group["split"].nunique() > 1).sum()),
            "note": "group ids of the earlier manifest are not reused; groups are computed again from the crops"},
    }


def limits_of(record: dict) -> list[str]:
    """What a reader of a result on this split has to know. Stored with the record and printed in the report."""
    cohort, quality = record["cohort"], record["differences_from_this_pipelines_quality_rules"]
    out = [
        "The cohort and the split were made outside this pipeline, with the source's own quality filter, "
        "stratification and seed. This import checked them; it did not choose them.",
        f"Quality rules differ. The cohort holds {quality['cohort_rows_this_pipeline_would_have_excluded']} crop(s) "
        f"this pipeline's rules would have excluded, and leaves out "
        f"{quality['outside_the_cohort_but_usable_by_this_pipelines_rules']['crops']} crop(s) of the same joints that "
        "those rules would have kept. Neither was changed.",
        "Labels are the baseline (v00) grades of the sheet, as provisional as before; whether the crops show the "
        "baseline visit is still not confirmed.",
        f"The manifest has no folds. {', '.join(FOLD_COMMANDS)} are refused on it. Results of earlier "
        "cross-validation runs were made on other participants' assignments and are not comparable row by row.",
        f"Test: {cohort['rows_per_split']['test']} crops of {cohort['participants_per_split']['test']} participants. "
        "The lock of this pipeline (`evaluate-test --unlock-test`, after `freeze`) counts openings in this run "
        "directory only. It cannot know how often the same test participants were scored elsewhere.",
    ]
    previous = record.get("previous_manifest")
    if previous:
        seen = previous["test_participants_now_that_were_train_or_validation_then"]
        out.append(
            f"Earlier work of this project has used the test participants: {seen} of "
            f"{previous['test_participants_now']} were train or validation participants under the earlier manifest "
            f"{previous['sha256'][:12]}. Earlier experiments trained, tuned or scored on these participants, so no "
            "model, generator, tuned setting or decision from them can be assumed independent of this test split. "
            "Models for this split are fitted afresh (stored artifacts of another manifest are refused), and the "
            "new split does not turn its test participants into participants that were never looked at.")
    return out


# --------------------------------------------------------------------------- writing


def render_markdown(record: dict) -> str:
    """The import record as a short readable report. Every number comes from ``split_import.json``."""
    source, cohort = record["source_manifest"], record["cohort"]
    quality = record["differences_from_this_pipelines_quality_rules"]
    out = ["# Imported split\n\n", record["what"] + "\n\n",
           f"- Source manifest: `{source['path']}`, SHA-256 `{source['sha256']}`, {source['rows']} rows.\n"]
    if record["source_config"]:
        config = record["source_config"]
        out.append(f"- Source configuration: `{config['path']}`, SHA-256 `{config['sha256']}`; declared split "
                   f"{config['declared_split']}; observed share of participants {config['observed_share_of_participants']}.\n")
    else:
        out.append("- Source configuration: not given.\n")
    out.append(f"- Label sheet SHA-256 `{record['inputs']['sheet_sha256']}`; crop folder `{record['inputs']['image_dir']}`.\n")
    out.append(f"- Manifest written: SHA-256 `{record.get('manifest_sha256', 'n/a')}`, {cohort['rows']} rows, "
               f"{cohort['participants']} participants, joints {', '.join(cohort['joints'])}.\n")
    out.append(f"- Digest of the crop hashes of every row: `{record['image_digests']['sha256_of_file_sha256_and_pixel_sha256_of_every_row']}`.\n")
    out.append("\n## Cohort as imported\n\n")
    out.append(_table(["split", "KL0", "KL1", "KL2", "KL3", "KL4", "crops", "participants"],
                      [[s] + [cohort["rows_per_split_and_grade"][s][str(g)] for g in GRADES]
                       + [cohort["rows_per_split"][s], cohort["participants_per_split"][s]] for s in SPLITS]))
    out.append(f"\nCrop sizes {cohort['sizes']}, modes {cohort['modes']}. Groups: {cohort['groups']} "
               f"({cohort['groups_with_more_than_one_participant']} with more than one participant).\n")
    out.append("\n## Checks that passed\n\n")
    for name, value in record["checks_passed"].items():
        if isinstance(value, dict):
            out.append(f"- {name}: {', '.join(k for k, v in value.items() if v)}\n")
        else:
            out.append(f"- {name}: {'yes' if value else 'not applicable (nothing was given to compare with)'}\n")
    out.append("\n## Differences from this pipeline's quality rules (reported, not applied)\n\n")
    out.append(f"- Flags among the imported crops: {quality['flag_counts_in_the_cohort'] or 'none'}.\n")
    out.append(f"- Imported crops this pipeline would have excluded: {quality['cohort_rows_this_pipeline_would_have_excluded']}. "
               "They stay in the cohort.\n")
    kept = quality["outside_the_cohort_but_usable_by_this_pipelines_rules"]
    out.append(f"- Crops of the same joints outside the cohort: {quality['crops_outside_the_cohort']} of "
               f"{quality['crops_of_these_joints_in_the_folder']} in the folder. Of these, {kept['crops']} are usable "
               f"by this pipeline's rules (by baseline grade {kept['by_baseline_grade']}); the rest: "
               f"{quality['outside_the_cohort_and_not_usable_here_either'] or 'none'}. They stay out.\n")
    duplicates = record["duplicates"]
    out.append(f"- Identical images shared by two participants: {duplicates['real_images_shared_by_two_participants']}; "
               f"near-duplicate pairs: {duplicates['near_duplicate_pair_count']}; highest thumbnail correlation between "
               f"two participants: {duplicates['highest_thumbnail_corr_between_participants']}.\n")
    for column, score in record["scores_compared_with_the_sheet_but_not_imported"].items():
        out.append(f"- `{column}` (not imported): {score['rows_that_differ_from_the_sheet']} of {score['rows_compared']} "
                   "rows differ from the sheet.\n")
    previous = record.get("previous_manifest")
    if previous:
        out.append(f"\n## Compared with the earlier manifest `{previous['sha256'][:12]}`\n\n")
        out.append(f"- Imported crops found there: {previous['cohort_rows_found_there']} of {previous['cohort_rows']}; "
                   f"same file hash {previous['same_file_sha256']}, same pixel hash {previous['same_pixel_sha256']}, "
                   f"same baseline grade {previous['same_baseline_grade']}, usable there {previous['usable_there']}.\n\n")
        table = previous["participants_by_split_now_and_split_then"]
        out.append(_table(["split now", "train then", "validation then", "test then", "not in the earlier manifest"],
                          [[s] + [table[s][b] for b in (*SPLITS, "absent")] for s in SPLITS]))
    out.append("\n## Limits\n\n")
    out += [f"- {line}\n" for line in record["limits"]]
    return "".join(out)


def _provenance(record: dict) -> dict:
    """The SHA-256 of every input an import record names (``None`` where an optional input was not given)."""
    config, previous = record.get("source_config"), record.get("previous_manifest")
    return {"source_manifest": record["source_manifest"]["sha256"],
            "source_config": config["sha256"] if config else None,
            "sheet": record["inputs"]["sheet_sha256"],
            "previous_manifest": previous["sha256"] if previous else None}


def _brief(record: dict, run: Path) -> dict:
    """What the command prints: taken from a complete import record, never from an unfinished one."""
    cohort, quality = record["cohort"], record["differences_from_this_pipelines_quality_rules"]
    hashes = _provenance(record)
    return {"imported": True, "run_dir": str(run), "manifest": str(run / "manifest.csv"),
            "manifest_sha256": record["manifest_sha256"], "imported_at": record["imported_at"],
            "source_manifest_sha256": hashes["source_manifest"], "source_config_sha256": hashes["source_config"],
            "sheet_sha256": hashes["sheet"], "previous_manifest_sha256": hashes["previous_manifest"],
            "image_digest": record["image_digests"]["sha256_of_file_sha256_and_pixel_sha256_of_every_row"],
            "rows": cohort["rows"], "participants": cohort["participants"], "rows_per_split": cohort["rows_per_split"],
            "participants_per_split": cohort["participants_per_split"],
            "rows_per_split_and_grade": cohort["rows_per_split_and_grade"],
            "differences_from_this_pipelines_quality_rules": {k: v for k, v in quality.items() if k != "those_rows"},
            "previous_manifest": record["previous_manifest"], "limits": record["limits"],
            "record": str(run / IMPORT_RECORD), "report": str(run / REPORT_NAME)}


def manifest_bytes(manifest: pd.DataFrame) -> bytes:
    """The manifest as the bytes that are written (same format as ``audit.write_outputs``)."""
    return manifest.to_csv(index=False, lineterminator="\n", float_format="%.6g").encode()


def import_split(cfg: Cfg, manifest_path: str | Path, source_config: str | Path | None = None,
                 expect_sha256: str | None = None, previous_manifest: str | Path | None = None) -> dict:
    """Check the external manifest and write ``manifest.csv``, ``split_import.json`` and ``split_import.md``.

    A run directory holds one split for good. If it already holds this same
    import, the files are left as they are and the result says so; if it holds
    any other manifest (from ``audit`` or from another import), nothing is
    written and the import is refused.
    """
    run = Path(cfg.run_dir)
    target, record_path = run / "manifest.csv", run / IMPORT_RECORD
    if target.exists() and not record_path.exists():
        raise FileExistsError(f"{target} exists and was not written by `import-split` (no {IMPORT_RECORD} next to "
                              "it). A run directory keeps its split; import into a new, empty run directory.")
    try:
        manifest, record = build_import(cfg, manifest_path, source_config, expect_sha256, previous_manifest)
    except SplitImportError as error:
        if not target.exists():                 # a run directory that already holds a split is left untouched
            run.mkdir(parents=True, exist_ok=True)
            write_json(run / PROBLEMS_NAME, {"imported": False, "problems": error.problems,
                                             "source_manifest": str(Path(manifest_path).resolve())})
            error.problems_file = str(run / PROBLEMS_NAME)
        raise
    raw = manifest_bytes(manifest)
    digest = _sha(raw)
    if target.exists():
        # The record on disk is never rewritten, so this import has to agree with it in every input it names.
        existing = read_json(record_path)
        differing = [name for name, same in (
            ("manifest.csv", target.read_bytes() == raw and existing.get("manifest_sha256") == digest),
            ("source manifest", _provenance(existing)["source_manifest"] == _provenance(record)["source_manifest"]),
            ("source configuration", _provenance(existing)["source_config"] == _provenance(record)["source_config"]),
            ("label sheet", _provenance(existing)["sheet"] == _provenance(record)["sheet"]),
            ("previous manifest", _provenance(existing)["previous_manifest"] == _provenance(record)["previous_manifest"]),
        ) if not same]
        if differing:
            raise FileExistsError(
                f"{run} already holds an imported split, and this import differs from its record in: "
                f"{', '.join(differing)} (recorded {_provenance(existing)}). A run directory keeps its split and "
                "its record; import into a new, empty run directory.")
        return dict(_brief(existing, run), files_written=[], status=(
            "this run directory already holds exactly this import (same manifest, source files, sheet and previous "
            "manifest); the checks passed again and no file was written or changed, the stored configuration "
            "included. Everything reported here is read from the record on disk."))
    run.mkdir(parents=True, exist_ok=True)
    record = dict(record, manifest_sha256=digest, imported_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                  host=socket.gethostname(), code_commit=os.environ.get("HOAGEN_CODE_COMMIT", ""))
    target.write_bytes(raw)
    (run / REPORT_NAME).write_text(render_markdown(record))
    resolved = save_resolved(cfg, run)          # the configuration this split was imported with
    write_json(record_path, record)             # written last: a manifest without its record is refused by every load
    if (run / PROBLEMS_NAME).exists():
        (run / PROBLEMS_NAME).unlink()          # left by an earlier attempt that failed
    return dict(_brief(record, run), status="imported",
                files_written=[target.name, REPORT_NAME, resolved.name, IMPORT_RECORD])
