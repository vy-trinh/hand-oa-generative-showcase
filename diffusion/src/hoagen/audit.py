"""Audit of the label sheet and the crop archive. Builds the manifest and the split.

Nothing here trains a model. The audit answers, from the files alone:

* who is a participant, and does a crop's file name point at the right sheet row;
* which labels are missing or invalid, and which sheet rows are duplicated;
* which crops are unusable (blank, joint not in the crop) or duplicated;
* how the grades are distributed, and which labelled joints have no crop at all;
* what the two visits in the sheet are, as far as the sheet itself shows.

It then assigns every participant to a fold *before* any model exists, and
writes ``manifest.csv`` (one row per crop), ``audit.json`` and ``audit.md``.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image

from .config import Cfg, config_hash
from .splits import UnionFind, assign_bilevel_roles, assign_folds, refuse_audit, split_of_fold, verify_manifest

JOINT_RE = re.compile(r"^(\d+)_(dip|pip|mcp)([2-5])\.png$")
ALL_JOINTS = [f"{jtype}{finger}" for jtype in ("dip", "pip", "mcp") for finger in (2, 3, 4, 5)]
GRADES = (0, 1, 2, 3, 4)
THUMB = 32  # side of the thumbnails used by the near-duplicate screen

MANIFEST_COLUMNS = [
    "file", "pid", "duryeaid", "group_id", "joint", "jtype", "finger", "hand", "in_sheet",
    "kl_v00", "audit_kl_v06", "width", "height", "mode", "fg_fraction", "fg_range",
    "center_fg", "mean", "std", "flags", "usable", "file_sha256", "pixel_sha256",
    "fold", "split", "bilevel_role",
]


def grade_or_none(raw: Any) -> int | None:
    """A KL cell as an integer 0-4, or ``None`` when it is empty or not a valid grade."""
    if raw is None:
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    if math.isnan(value) or value not in GRADES:
        return None
    return int(value)


def _label_column(visit: str, joint: str) -> str:
    """``("v00", "dip2")`` -> ``"v00DIP2_KL"``, the sheet's naming."""
    return f"{visit}{joint[:-1].upper()}{joint[-1]}_KL"


# --------------------------------------------------------------------------- sheet


def read_sheet(cfg: Cfg) -> tuple[pd.DataFrame, dict]:
    """Read the label sheet into one row per participant, and report what was odd."""
    path = cfg.data.sheet
    hand = pd.read_excel(path, sheet_name=cfg.data.sheet_name)
    info: dict[str, Any] = {"path": str(path), "rows": int(len(hand)), "columns": int(hand.shape[1])}
    if "id" not in hand.columns:
        raise KeyError("the label sheet has no 'id' column (the participant id used in file names)")

    label_cols = [c for c in hand.columns if re.fullmatch(r"v0[06](DIP|PIP|MCP)[2-5]_KL", str(c))]
    info["kl_label_columns"] = len(label_cols)

    # --- every value that appears in a KL column, before any cleaning, to expose non-grade codes.
    raw_values: Counter = Counter()
    for column in label_cols:
        for value, count in hand[column].value_counts(dropna=False).items():
            raw_values[_value_name(value)] += int(count)
    info["kl_raw_value_counts"] = dict(sorted(raw_values.items()))
    # Grades are numbers; anything that is not a number cannot be a grade and becomes "missing".
    hand[label_cols] = hand[label_cols].apply(pd.to_numeric, errors="coerce").astype(float)

    # --- duplicated participant rows: keep one row; blank out labels the copies disagree on.
    people = hand.drop_duplicates("id", keep="first").set_index("id", drop=False)
    people.index = people.index.astype(int)
    duplicates = []
    for pid, block in hand[hand["id"].duplicated(keep=False)].groupby("id", sort=True):
        differing = [c for c in hand.columns if block[c].nunique(dropna=False) > 1]
        conflicts = [c for c in differing if c in label_cols]
        for column in conflicts:
            people.loc[int(pid), column] = np.nan
        duplicates.append({"id": int(pid), "rows": int(len(block)),
                           "columns_that_differ": [str(c) for c in differing],
                           "label_conflicts": [str(c) for c in conflicts]})
    info["participants"] = int(len(people))
    info["duplicated_participant_rows"] = duplicates

    # --- the second id column is an alias of the first if the mapping is one-to-one.
    if "duryeaid" in people.columns:
        info["duryeaid_one_to_one_with_id"] = bool(people["duryeaid"].is_unique)
        info["duryeaid_equal_to_id_rows"] = int((people["duryeaid"] == people["id"]).sum())
    else:
        info["duryeaid_one_to_one_with_id"] = None

    # --- which hand was read (one hand per participant in this sheet).
    if "Hand" in people.columns:
        info["hand_counts"] = {str(k): int(v) for k, v in people["Hand"].value_counts().sort_index().items()}
        same = pd.Series(True, index=people.index)
        for column in ("v00hand", "v06hand"):
            if column in people.columns:
                same &= people[column] == people["Hand"]
        info["hand_same_at_both_visits"] = bool(same.all())

    # --- is `id` the cohort's participant id? The second sheet lists the whole cohort.
    try:
        demo = pd.read_excel(path, sheet_name=cfg.data.demographics_sheet)
        id_col = next(c for c in demo.columns if str(c).lower() == "id")
        cohort = set(demo[id_col].astype(int))
        info["cohort_sheet_participants"] = len(cohort)
        info["cohort_sheet_ids_unique"] = bool(demo[id_col].is_unique)
        info["ids_found_in_cohort_sheet"] = int(people.index.isin(cohort).sum())
    except Exception as exc:  # the cohort sheet is optional
        info["cohort_sheet_participants"] = None
        info["cohort_sheet_note"] = f"not read: {type(exc).__name__}"

    # --- visits: the folder columns carry the participant id and an acquisition date.
    info["visits"] = _visit_dates(people)

    return people, info


def _value_name(value: Any) -> str:
    """A sheet cell as a short label: 'missing', '3', '9', or the text itself."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "missing"
    try:
        return f"{float(value):g}"
    except (TypeError, ValueError):
        return str(value)


def _visit_dates(people: pd.DataFrame) -> dict:
    """What the sheet's folder columns say about the two visits (ids and dates)."""
    out: dict[str, Any] = {}
    parsed: dict[str, pd.Series] = {}
    for visit in ("v00", "v06"):
        column = f"{visit}Folder"
        if column not in people.columns:
            out[visit] = None
            continue
        parts = people[column].astype(str).str.split("/")
        ok = parts.map(len) == 4
        embedded = pd.to_numeric(parts[ok].map(lambda p: p[1]), errors="coerce")
        dates = pd.to_datetime(parts[ok].map(lambda p: p[2]), format="%Y%m%d", errors="coerce")
        parsed[visit] = dates
        out[visit] = {
            "rows_parsed": int(ok.sum()),
            "folder_id_matches_id": int((embedded == people.loc[ok, "id"]).sum()),
            "folder_prefixes": {str(k): int(v) for k, v in parts[ok].map(lambda p: p[0]).value_counts().items()},
            "first_date": str(dates.min().date()) if dates.notna().any() else None,
            "last_date": str(dates.max().date()) if dates.notna().any() else None,
        }
    if len(parsed) == 2:
        years = ((parsed["v06"] - parsed["v00"]).dt.days / 365.25).dropna()
        if len(years):
            out["years_between_visits"] = {
                "n": int(len(years)), "min": round(float(years.min()), 2),
                "median": round(float(years.median()), 2), "max": round(float(years.max()), 2),
            }
    return out


# --------------------------------------------------------------------------- images


def image_stats(pixels: np.ndarray, cfg: Cfg) -> dict:
    """Simple, conservative statistics of one 8-bit grayscale crop."""
    foreground = pixels > cfg.data.background_max
    n_fg = int(foreground.sum())
    if n_fg >= 50:
        p1, p99 = np.percentile(pixels[foreground], [1, 99])
        fg_range = float(p99 - p1)
    else:
        fg_range = 0.0
    h, w = pixels.shape
    win = cfg.quality.center_window
    r0, r1 = int(round(h * (1 - win) / 2)), int(round(h * (1 + win) / 2))
    c0, c1 = int(round(w * (1 - win) / 2)), int(round(w * (1 + win) / 2))
    return {
        "fg_fraction": float(foreground.mean()),
        "fg_range": fg_range,
        "center_fg": float(foreground[r0:r1, c0:c1].mean()),
        "mean": float(pixels.mean()),
        "std": float(pixels.std()),
    }


def quality_flags(stats: dict, cfg: Cfg) -> list[str]:
    """Flags from the statistics. Which flags exclude a crop is set in ``quality.exclude``."""
    q = cfg.quality
    flags = []
    if stats["fg_fraction"] < q.blank_fg_fraction or stats["fg_range"] < q.blank_range:
        flags.append("blank")
    elif stats["center_fg"] < q.center_fg_min:
        flags.append("center_empty")
    if "blank" not in flags and stats["fg_range"] < q.low_contrast_range:
        flags.append("low_contrast")
    return flags


def scan_images(cfg: Cfg, names: list[str] | None = None) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    """Decode every crop once: size, hashes, quality statistics and a small thumbnail.

    ``names`` limits the scan to these files of the crop folder (``import-split``
    scans the joints of an imported cohort only). Without it every file is scanned.
    """
    root = Path(cfg.data.image_dir)
    names = sorted(p.name for p in root.iterdir() if p.is_file()) if names is None else sorted(names)
    rows, thumbs, unparsed = [], [], []
    for name in names:
        match = JOINT_RE.match(name)
        if not match:
            unparsed.append(name)
            continue
        row: dict[str, Any] = {
            "file": name, "pid": int(match.group(1)), "jtype": match.group(2),
            "finger": int(match.group(3)), "joint": match.group(2) + match.group(3),
        }
        raw = (root / name).read_bytes()
        row["file_sha256"] = hashlib.sha256(raw).hexdigest()
        thumb = np.zeros(THUMB * THUMB, np.float32)
        try:
            with Image.open(root / name) as image:
                row["mode"], (row["width"], row["height"]) = image.mode, image.size
                gray = image.convert("L")
                pixels = np.asarray(gray)
                thumb = np.asarray(gray.resize((THUMB, THUMB), Image.Resampling.BILINEAR), np.float32).ravel()
            row["pixel_sha256"] = hashlib.sha256(pixels.tobytes()).hexdigest()
            row.update(image_stats(pixels, cfg))
            row["_flags"] = quality_flags(row, cfg)
            if row["mode"] != "L":
                row["_flags"].append("not_gray8")
        except Exception:
            row.update({"mode": "", "width": 0, "height": 0, "pixel_sha256": "unreadable:" + row["file_sha256"],
                        "fg_fraction": 0.0, "fg_range": 0.0, "center_fg": 0.0, "mean": 0.0, "std": 0.0,
                        "_flags": ["unreadable"]})
        rows.append(row)
        thumbs.append(thumb)
    frame = pd.DataFrame(rows)
    if len(frame):
        # The archive has one crop size; anything else would need padding or stretching.
        readable = frame[frame["width"] > 0]
        if len(readable):
            size = readable.groupby(["width", "height"]).size().idxmax()
            for i in frame.index:
                wrong = (frame.at[i, "width"], frame.at[i, "height"]) != size
                if wrong and "unreadable" not in frame.at[i, "_flags"]:
                    frame.at[i, "_flags"].append("wrong_size")
    return frame, np.stack(thumbs) if thumbs else np.zeros((0, THUMB * THUMB), np.float32), unparsed


def find_duplicates(frame: pd.DataFrame, thumbs: np.ndarray, cfg: Cfg) -> tuple[UnionFind, dict]:
    """Exact and near duplicates. Participants that share a real image are merged into one group.

    Only crops that pass the quality rules count. Blank and off-centre crops look
    alike without being the same picture, and they are never loaded anyway.
    """
    groups = UnionFind()
    for pid in frame["pid"]:
        groups.find(int(pid))
    excluding = set(cfg.quality.exclude)
    informative = ~frame["_flags"].map(lambda f: bool(set(f) & excluding)).to_numpy()

    report: dict[str, Any] = {}
    # --- exact duplicates, by decoded pixels.
    clusters = []
    for _, block in frame.groupby("pixel_sha256"):
        if len(block) < 2:
            continue
        excluded = not informative[block.index[0]]
        pids = sorted(set(int(p) for p in block["pid"]))
        clusters.append({"files": list(block["file"])[:20], "n_files": int(len(block)),
                         "participants": len(pids), "excluded_for_quality": bool(excluded)})
        if not excluded:                      # e.g. blank crops are identical by nature, not by identity
            for other in pids[1:]:
                groups.union(pids[0], other)
    report["exact_duplicate_clusters"] = clusters
    report["real_images_shared_by_two_participants"] = sum(
        1 for c in clusters if not c["excluded_for_quality"] and c["participants"] > 1)

    # --- near duplicates: correlation of small thumbnails, all pairs.
    index = np.flatnonzero(informative)
    near_pairs: list[dict] = []
    closest: list[tuple[float, int, int]] = []          # most similar pairs of different participants
    best_cross = float("nan")
    if len(index) > 1:
        x = torch.from_numpy(thumbs[index]).float()
        x = x - x.mean(1, keepdim=True)
        x = x / x.norm(dim=1, keepdim=True).clamp_min(1e-6)
        pid = torch.from_numpy(frame["pid"].to_numpy()[index])
        threshold = float(cfg.quality.near_duplicate_corr)
        best_cross = -1.0
        for start in range(0, len(index), 2048):
            sims = x[start:start + 2048] @ x.T
            rows_here = torch.arange(start, min(start + 2048, len(index)))
            sims[torch.arange(len(rows_here)), rows_here] = -1.0          # not a pair with itself
            cross = sims.clone()
            cross[pid[rows_here][:, None] == pid[None, :]] = -1.0          # other participants only
            best_cross = max(best_cross, float(cross.max()))
            top_value, top_flat = cross.flatten().topk(min(10, cross.numel()))
            closest += [(float(v), start + int(f) // cross.shape[1], int(f) % cross.shape[1])
                        for v, f in zip(top_value, top_flat)]
            closest = sorted(closest, reverse=True)[:20]
            hit_rows, hit_cols = torch.nonzero(sims >= threshold, as_tuple=True)
            for a, b in zip((hit_rows + start).tolist(), hit_cols.tolist()):
                if a < b:
                    fa, fb = frame.iloc[index[a]], frame.iloc[index[b]]
                    if fa["pixel_sha256"] == fb["pixel_sha256"]:
                        continue                                             # already an exact duplicate
                    near_pairs.append({"a": fa["file"], "b": fb["file"],
                                       "corr": round(float(sims[a - start, b]), 5),
                                       "same_participant": bool(fa["pid"] == fb["pid"])})
                    groups.union(int(fa["pid"]), int(fb["pid"]))
    report["near_duplicate_threshold"] = float(cfg.quality.near_duplicate_corr)
    report["near_duplicate_pairs"] = near_pairs[:200]
    report["near_duplicate_pair_count"] = len(near_pairs)
    report["highest_thumbnail_corr_between_participants"] = None if math.isnan(best_cross) else round(best_cross, 4)
    # The few most similar pairs are listed so a person can look at them (each pair appears once).
    listed, seen = [], set()
    for value, a, b in closest:
        pair = tuple(sorted((frame.iloc[index[a]]["file"], frame.iloc[index[b]]["file"])))
        if pair not in seen:
            seen.add(pair)
            listed.append({"a": pair[0], "b": pair[1], "corr": round(value, 4)})
    report["most_similar_pairs_between_participants"] = listed[:5]
    return groups, report


# --------------------------------------------------------------------------- manifest


def build_manifest(cfg: Cfg) -> tuple[pd.DataFrame, dict]:
    """Run the whole audit and return the manifest and the audit report."""
    people, sheet_info = read_sheet(cfg)
    frame, thumbs, unparsed = scan_images(cfg)
    if frame.empty:
        raise RuntimeError(f"no crops named <participant>_<joint>.png found in {cfg.data.image_dir}")
    groups, duplicate_report = find_duplicates(frame, thumbs, cfg)

    # --- join crops to sheet rows through the participant id in the file name.
    in_sheet = frame["pid"].isin(people.index)
    kl_v00, kl_v06, raw_invalid = [], [], Counter()
    for pid, joint, known in zip(frame["pid"], frame["joint"], in_sheet):
        values = []
        for visit in ("v00", "v06"):
            column = _label_column(visit, joint)
            raw = people.at[pid, column] if known and column in people.columns else None
            grade = grade_or_none(raw)
            if visit == "v00" and grade is None and _value_name(raw) != "missing":
                raw_invalid[_value_name(raw)] += 1
            values.append(grade)
        kl_v00.append(values[0])
        kl_v06.append(values[1])
    frame["in_sheet"] = in_sheet.to_numpy()
    frame["kl_v00"] = pd.array(kl_v00, dtype="Int64")
    frame["audit_kl_v06"] = pd.array(kl_v06, dtype="Int64")
    frame["hand"] = pd.array([people.at[p, "Hand"] if k and "Hand" in people.columns else None
                              for p, k in zip(frame["pid"], in_sheet)], dtype="Int64")
    frame["duryeaid"] = pd.array([people.at[p, "duryeaid"] if k and "duryeaid" in people.columns else None
                                  for p, k in zip(frame["pid"], in_sheet)], dtype="Int64")

    excluding = set(cfg.quality.exclude)
    frame["flags"] = frame["_flags"].map(lambda f: ";".join(sorted(f)))
    frame["usable"] = [bool(k and g is not None and not (set(f) & excluding))
                       for k, g, f in zip(in_sheet, kl_v00, frame["_flags"])]
    frame["group_id"] = [f"g{groups.find(int(p))}" for p in frame["pid"]]
    largest = int(frame.groupby("group_id")["pid"].nunique().max())
    if largest > int(cfg.quality.max_group_participants):
        raise RuntimeError(
            f"duplicate detection tied {largest} participants into one group (limit "
            f"{cfg.quality.max_group_participants}). Either many participants really share images, or "
            "quality.near_duplicate_corr is too low for these pictures. Inspect before splitting.")

    # --- folds: balance the baseline grades of the stratification joints across folds.
    # A crop that is excluded contributes no grade, so the balance is on usable crops.
    strat_joints = list(cfg.split.stratify_joints)
    usable = frame[frame["usable"]]
    grade_of = {(g, j): int(k) for g, j, k in zip(usable["group_id"], usable["joint"], usable["kl_v00"])}
    all_groups = sorted(frame["group_id"].unique())
    strata = {g: tuple(grade_of.get((g, j), -1) for j in strat_joints) for g in all_groups}
    folds = assign_folds(strata, cfg.split.n_folds, cfg.split.seed)
    frame["fold"] = frame["group_id"].map(folds).astype(int)
    frame["split"] = frame["fold"].map(lambda f: split_of_fold(f, cfg.split.test_folds, cfg.split.val_folds))
    train_groups = sorted(frame.loc[frame["split"] == "train", "group_id"].unique())
    roles = assign_bilevel_roles({g: strata[g] for g in train_groups},
                                 cfg.split.bilevel_outer_fraction, cfg.split.seed)
    frame["bilevel_role"] = [roles.get(g, "") if s == "train" else ""
                             for g, s in zip(frame["group_id"], frame["split"])]

    manifest = frame[MANIFEST_COLUMNS].sort_values("file").reset_index(drop=True)
    checks = verify_manifest(manifest)
    audit = _report(cfg, manifest, people, sheet_info, duplicate_report, unparsed, raw_invalid, checks)
    return manifest, audit


def _grade_counts(series: pd.Series) -> dict[str, int]:
    """Counts for grades 0-4 plus 'missing', in a JSON-friendly form."""
    out = {str(g): int((series == g).sum()) for g in GRADES}
    out["missing"] = int(series.isna().sum())
    return out


def _report(cfg: Cfg, manifest: pd.DataFrame, people: pd.DataFrame, sheet_info: dict,
            duplicate_report: dict, unparsed: list[str], raw_invalid: Counter, checks: dict) -> dict:
    """Everything the audit found, as one JSON-serialisable dictionary."""
    pids_with_crops = set(manifest["pid"])
    per_person = manifest.groupby("pid").size()
    archive = {
        "image_dir": str(cfg.data.image_dir),
        "crops": int(len(manifest)),
        "files_with_unexpected_names": unparsed[:50],
        "n_files_with_unexpected_names": len(unparsed),
        "participants_with_crops": len(pids_with_crops),
        "crops_whose_participant_is_not_in_sheet": int((~manifest["in_sheet"]).sum()),
        "sheet_participants_without_any_crop": int(len(set(people.index) - pids_with_crops)),
        "crops_per_participant": {str(k): int(v) for k, v in per_person.value_counts().sort_index().items()},
        "sizes": {f"{w}x{h}": int(n) for (w, h), n in manifest.groupby(["width", "height"]).size().items()},
        "modes": {str(k): int(v) for k, v in manifest["mode"].value_counts().items()},
        "crops_per_joint": {j: int((manifest["joint"] == j).sum()) for j in ALL_JOINTS},
    }

    flag_counts: Counter = Counter()
    for flags in manifest["flags"].fillna(""):
        flag_counts.update(f for f in flags.split(";") if f)
    labels = {
        "label_used_for_training": "kl_v00 (baseline visit) only",
        "crops_with_valid_kl_v00": int(manifest["kl_v00"].notna().sum()),
        "crops_without_valid_kl_v00": int(manifest["kl_v00"].isna().sum()),
        "invalid_raw_values_v00": dict(raw_invalid),
        "kl_v00_by_joint": {j: _grade_counts(manifest.loc[manifest["joint"] == j, "kl_v00"]) for j in ALL_JOINTS},
        "kl_v00_by_joint_type": {t: _grade_counts(manifest.loc[manifest["jtype"] == t, "kl_v00"])
                                 for t in ("dip", "pip", "mcp")},
    }
    quality = {
        "flag_counts": dict(sorted(flag_counts.items())),
        "flags_that_exclude": list(cfg.quality.exclude),
        "usable_crops": int(manifest["usable"].sum()),
        "excluded_crops": int((~manifest["usable"]).sum()),
        "excluded_by_joint": {j: int(((manifest["joint"] == j) & ~manifest["usable"]).sum()) for j in ALL_JOINTS},
    }

    # --- which labelled joints have no crop? (selection of the archive)
    have = set(zip(manifest["pid"], manifest["joint"]))
    availability: dict[str, Any] = {}
    for joint in ALL_JOINTS:
        entry: dict[str, Any] = {}
        for visit in ("v00", "v06"):
            column = _label_column(visit, joint)
            if column not in people.columns:
                continue
            grades = people[column].map(grade_or_none)
            present = pd.Series([(int(p), joint) in have for p in people.index], index=people.index)
            entry[f"by_{visit}"] = {
                str(g): {"labelled": int((grades == g).sum()), "with_crop": int(((grades == g) & present).sum())}
                for g in GRADES}
        availability[joint] = entry

    # --- how the sheet's grade changes between visits, for crops that exist. Labels only:
    # the archive holds one crop per joint, so there is no before/after image pair.
    both = manifest[manifest["kl_v00"].notna() & manifest["audit_kl_v06"].notna()]
    delta = both["audit_kl_v06"].astype(int) - both["kl_v00"].astype(int)
    changes = {t: {"higher_at_v06": int(((delta > 0) & (both["jtype"] == t)).sum()),
                   "same": int(((delta == 0) & (both["jtype"] == t)).sum()),
                   "lower_at_v06": int(((delta < 0) & (both["jtype"] == t)).sum())}
               for t in ("dip", "pip", "mcp")}
    one_crop_per_joint = bool(manifest.groupby(["pid", "joint"]).size().max() == 1)

    # --- the split.
    split_info: dict[str, Any] = {
        "seed": int(cfg.split.seed), "n_folds": int(cfg.split.n_folds),
        "test_folds": list(cfg.split.test_folds), "val_folds": list(cfg.split.val_folds),
        "stratify_joints": list(cfg.split.stratify_joints),
        "groups": int(manifest["group_id"].nunique()),
        "groups_with_more_than_one_participant": int((manifest.groupby("group_id")["pid"].nunique() > 1).sum()),
        "largest_group_participants": int(manifest.groupby("group_id")["pid"].nunique().max()),
        "participants_per_split": {s: int(manifest.loc[manifest["split"] == s, "pid"].nunique())
                                   for s in ("train", "val", "test")},
        "crops_per_split": {s: int((manifest["split"] == s).sum()) for s in ("train", "val", "test")},
        "participants_per_fold": {str(f): int(manifest.loc[manifest["fold"] == f, "pid"].nunique())
                                  for f in range(cfg.split.n_folds)},
        "bilevel_outer_participants": int(manifest.loc[manifest["bilevel_role"] == "outer", "pid"].nunique()),
        "leakage_checks": checks,
    }

    # --- what the configured experiment can lean on.
    joints = list(cfg.data.joints)
    chosen = manifest[manifest["joint"].isin(joints) & manifest["usable"]]
    by_split = {s: {str(g): int(((chosen["split"] == s) & (chosen["kl_v00"] == g)).sum()) for g in GRADES}
                for s in ("train", "val", "test")}
    transitions = []
    for source, target in cfg.augment.transitions:
        n_source, n_target = by_split["train"][str(source)], by_split["train"][str(target)]
        transitions.append({"source": int(source), "target": int(target),
                            "train_sources": n_source, "train_target_examples": n_target,
                            "supported": bool(n_source > 0 and n_target >= cfg.augment.min_target_train)})
    experiment = {
        "joints": joints,
        "usable_crops_by_split_and_grade": by_split,
        "usable_crops_by_split": {s: int((chosen["split"] == s).sum()) for s in ("train", "val", "test")},
        "participants_by_split": {s: int(chosen.loc[chosen["split"] == s, "pid"].nunique())
                                  for s in ("train", "val", "test")},
        "min_target_train": int(cfg.augment.min_target_train),
        "transitions": transitions,
    }

    return {
        "config_hash": config_hash(cfg, ["data", "quality", "split"]),
        "sheet": sheet_info,
        "archive": archive,
        "labels": labels,
        "quality": quality,
        "duplicates": duplicate_report,
        "availability_of_labelled_joints": availability,
        "visit_semantics": {
            "one_crop_per_participant_joint": one_crop_per_joint,
            "file_names_carry_a_visit": False,
            "label_change_v00_to_v06_for_existing_crops": changes,
            "note": ("The archive holds a single crop per joint and its file name has no visit. "
                     "Baseline (v00) grades are used as labels. The v06 grades are kept in the "
                     "manifest for this audit only and are never used as a training label or as a "
                     "stand-in for a follow-up image."),
        },
        "split": split_info,
        "experiment": experiment,
    }


# --------------------------------------------------------------------------- output


def write_outputs(manifest: pd.DataFrame, audit: dict, out_dir: str | Path) -> dict[str, str]:
    """Write manifest.csv, audit.json and audit.md. Same inputs give byte-identical files."""
    out_dir = Path(out_dir)
    refuse_audit(out_dir)                      # an imported split is never replaced
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.csv"
    manifest.to_csv(manifest_path, index=False, lineterminator="\n", float_format="%.6g")
    digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    audit = dict(audit, manifest_sha256=digest)
    (out_dir / "audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    (out_dir / "audit.md").write_text(render_markdown(audit))
    return {"manifest": str(manifest_path), "audit_json": str(out_dir / "audit.json"),
            "audit_md": str(out_dir / "audit.md"), "manifest_sha256": digest}


def load_manifest(path) -> pd.DataFrame:
    """Read a manifest (a path or an open buffer) and re-run the leakage checks on it."""
    manifest = pd.read_csv(path, dtype={"kl_v00": "Int64", "audit_kl_v06": "Int64", "hand": "Int64",
                                        "duryeaid": "Int64", "flags": "string", "bilevel_role": "string",
                                        "group_id": "string", "mode": "string"})
    manifest["flags"] = manifest["flags"].fillna("")
    manifest["bilevel_role"] = manifest["bilevel_role"].fillna("")
    verify_manifest(manifest)
    return manifest


def _table(header: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def render_markdown(audit: dict) -> str:
    """The audit as a short readable report. Every number comes from ``audit.json``."""
    s, a, lab, q = audit["sheet"], audit["archive"], audit["labels"], audit["quality"]
    d, sp, ex = audit["duplicates"], audit["split"], audit["experiment"]
    out = ["# Data audit\n", f"Manifest SHA-256: `{audit.get('manifest_sha256', 'n/a')}`\n"]

    out.append("## Participants and the label sheet\n")
    out.append(f"- Sheet rows: {s['rows']}; participants after removing repeated rows: {s['participants']}.\n")
    for dup in s["duplicated_participant_rows"]:
        kind = "labels disagree in " + ", ".join(dup["label_conflicts"]) if dup["label_conflicts"] else "labels identical"
        out.append(f"- Participant {dup['id']} appears {dup['rows']} times ({kind}; "
                   f"columns that differ: {', '.join(dup['columns_that_differ']) or 'none'}).\n")
    out.append(f"- `duryeaid` maps one-to-one to `id`: {s.get('duryeaid_one_to_one_with_id')}.\n")
    if s.get("cohort_sheet_participants"):
        out.append(f"- `id` values found in the whole-cohort sheet: {s['ids_found_in_cohort_sheet']} of "
                   f"{s['participants']} (cohort sheet lists {s['cohort_sheet_participants']} unique ids).\n")
    if "hand_counts" in s:
        out.append(f"- `Hand` values: {s['hand_counts']}; same hand at both visits: {s['hand_same_at_both_visits']}. "
                   "One row, so one hand, per participant.\n")
    visits = s.get("visits") or {}
    for visit in ("v00", "v06"):
        v = visits.get(visit)
        if v:
            out.append(f"- {visit} folders: id inside the folder name matches `id` in {v['folder_id_matches_id']} of "
                       f"{v['rows_parsed']} rows; dates {v['first_date']} to {v['last_date']}.\n")
    if visits.get("years_between_visits"):
        y = visits["years_between_visits"]
        out.append(f"- Years between the two folder dates: median {y['median']} (min {y['min']}, max {y['max']}, "
                   f"n = {y['n']}). This is read from folder names in the sheet, nothing else.\n")

    out.append("\n## Crop archive\n")
    out.append(f"- Crops: {a['crops']} from {a['participants_with_crops']} participants; sizes {a['sizes']}; "
               f"modes {a['modes']}.\n")
    out.append(f"- Files with unexpected names: {a['n_files_with_unexpected_names']}. Crops whose participant is "
               f"not in the sheet: {a['crops_whose_participant_is_not_in_sheet']}. Sheet participants without any "
               f"crop: {a['sheet_participants_without_any_crop']}.\n")
    out.append(f"- One crop per participant and joint: {audit['visit_semantics']['one_crop_per_participant_joint']}; "
               "file names carry no visit.\n")

    out.append("\n## Baseline (v00) grades of the crops\n")
    rows = [[j] + [lab["kl_v00_by_joint"][j][str(g)] for g in GRADES] + [lab["kl_v00_by_joint"][j]["missing"]]
            for j in ALL_JOINTS]
    out.append(_table(["joint", "KL0", "KL1", "KL2", "KL3", "KL4", "no valid grade"], rows))

    out.append("\n## Labelled joints that have no crop\n")
    out.append("Share of labelled joints for which a crop exists, by the grade at each visit "
               "(all fingers of a joint type pooled).\n\n")
    rows = []
    for jtype in ("dip", "pip", "mcp"):
        for visit in ("v00", "v06"):
            cells = []
            for g in GRADES:
                labelled = sum(audit["availability_of_labelled_joints"][f"{jtype}{f}"].get(f"by_{visit}", {})
                               .get(str(g), {}).get("labelled", 0) for f in (2, 3, 4, 5))
                with_crop = sum(audit["availability_of_labelled_joints"][f"{jtype}{f}"].get(f"by_{visit}", {})
                                .get(str(g), {}).get("with_crop", 0) for f in (2, 3, 4, 5))
                cells.append(f"{with_crop}/{labelled}" + (f" ({with_crop / labelled:.0%})" if labelled else ""))
            rows.append([jtype, visit] + cells)
    out.append(_table(["type", "grade taken at", "KL0", "KL1", "KL2", "KL3", "KL4"], rows))

    out.append("\n## Quality and duplicates\n")
    out.append(f"- Flags: {q['flag_counts']}. Flags that exclude a crop: {q['flags_that_exclude']}.\n")
    out.append(f"- Usable crops (in sheet, valid baseline grade, not excluded): {q['usable_crops']}; "
               f"not usable: {q['excluded_crops']}.\n")
    excluded = sum(1 for c in d["exact_duplicate_clusters"] if c["excluded_for_quality"])
    out.append(f"- Exact-duplicate clusters: {len(d['exact_duplicate_clusters'])} ({excluded} of them are crops "
               f"excluded for quality, such as blank ones); real images shared by two participants: "
               f"{d['real_images_shared_by_two_participants']}.\n")
    out.append(f"- Near-duplicate pairs among crops that pass the quality rules (thumbnail correlation >= "
               f"{d['near_duplicate_threshold']}): {d['near_duplicate_pair_count']}; highest correlation between "
               f"two participants: {d['highest_thumbnail_corr_between_participants']}.\n")

    out.append("\n## Split (by participant, fixed before any training)\n")
    out.append(f"- Seed {sp['seed']}, {sp['n_folds']} folds; test folds {sp['test_folds']}, validation folds "
               f"{sp['val_folds']}; balanced on the baseline grades of {sp['stratify_joints']}.\n")
    out.append(f"- Participants: {sp['participants_per_split']}; crops: {sp['crops_per_split']}; groups with more "
               f"than one participant: {sp['groups_with_more_than_one_participant']}.\n")
    out.append(f"- Leakage checks passed: {', '.join(k for k, v in sp['leakage_checks'].items() if v)}.\n")

    out.append(f"\n## Experiment joints: {', '.join(ex['joints'])}\n")
    rows = [[split] + [ex["usable_crops_by_split_and_grade"][split][str(g)] for g in GRADES]
            + [ex["usable_crops_by_split"][split], ex["participants_by_split"][split]]
            for split in ("train", "val", "test")]
    out.append(_table(["split", "KL0", "KL1", "KL2", "KL3", "KL4", "crops", "participants"], rows))
    out.append("\nUpward transitions asked for in the configuration:\n\n")
    rows = [[f"KL{t['source']} -> KL{t['target']}", t["train_sources"], t["train_target_examples"],
             "yes" if t["supported"] else "no"] for t in ex["transitions"]]
    out.append(_table(["transition", "train sources", "real train examples of the target grade",
                       f"supported (>= {ex['min_target_train']} target examples)"], rows))
    out.append("\n" + audit["visit_semantics"]["note"] + "\n")
    return "".join(out)
