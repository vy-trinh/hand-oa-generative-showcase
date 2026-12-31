"""A cohort and split made outside the pipeline are taken as they are, checked, pinned and never dealt again.

The external file of these tests is built from the cartoon fixture in the form
a teammate's builder writes it (``sample_id, patient_id, joint, joint_group,
hand, kl_grade, filename, split``). The planted problems of the fixture supply
the failures: a label that repeated sheet rows disagree on, a participant
without a sheet row, a labelled joint without a crop, one image under two
participants, blank crops.

Only the last test fits models (tiny ones, on the made-up data); it is marked
``slow``. Every other test here reads files and checks rules and fits nothing:

    pytest tests/test_split_import.py -m "not slow"
"""

from __future__ import annotations

import hashlib
import re
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from PIL import Image

from conftest import SMOKE_CONFIG
from hoagen import cv
from hoagen.audit import write_outputs
from hoagen.cli import (cmd_downstream, cmd_evaluate_test, cmd_freeze, cmd_generate, cmd_report, cmd_train_classifier,
                        cmd_train_diffusion, main)
from hoagen.config import load_config
from hoagen.data import TestLockedError, load_split, select_rows
from hoagen.foldgen import outer_training_rows
from hoagen.generate import generate_synthetic
from hoagen.layout import RunPaths
from hoagen.models import Classifier
from hoagen.provenance import LeakageError, stamp
from hoagen.split_import import PROBLEMS_NAME, SplitImportError, import_split
from hoagen.splits import (FOLD_COMMANDS, IMPORT_RECORD, NO_FOLD, FixedSplitError, check_import_record, is_fixed_split,
                           require_folds)
from hoagen.train import load_classifier
from hoagen.utils import read_json

DIP = ["dip2", "dip3", "dip4", "dip5"]
SPLITS = ("train", "val", "test")


def sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def split_of_position(i: int) -> str:
    """The split the made-up external file gives the i-th fixture participant (all joints of a participant together)."""
    return "test" if i % 10 in (0, 1) else "val" if i % 10 == 2 else "train"


def external_table(fixture_data, joints=DIP) -> pd.DataFrame:
    """One row per labelled joint that has a crop, as the teammate's builder writes it.

    That builder keeps the first of repeated sheet rows. The one label of the
    fixture that repeated rows disagree on is left out here, so this table is a
    cohort without any problem; the tests put problems back in one at a time.
    """
    planted = fixture_data["planted"]
    sheet = pd.read_excel(fixture_data["sheet"], sheet_name="hand").drop_duplicates("id", keep="first").set_index("id")
    image_dir = Path(fixture_data["image_dir"])
    rows = []
    for i, pid in enumerate(fixture_data["ids"]):
        for joint in joints:
            grade = sheet.at[pid, f"v00{joint[:-1].upper()}{joint[-1]}_KL"]
            if pd.isna(grade) or grade not in (0, 1, 2, 3, 4) or not (image_dir / f"{pid}_{joint}.png").exists():
                continue
            if (pid, joint) == (planted["repeated_row_conflicting_label"], "dip2"):
                continue
            rows.append({"sample_id": f"{pid}_{joint}", "patient_id": str(pid), "joint": joint.upper(),
                         "joint_group": joint[:3].upper(), "hand": str(int(sheet.at[pid, "Hand"])),
                         "kl_grade": str(int(grade)), "op_score": "", "jsn_score": "", "er_score": "0",
                         "filename": f"{pid}_{joint}.png", "split": split_of_position(i)})
    return pd.DataFrame(rows)


def row_for(fixture_data, pid, joint, grade, split="train") -> dict:
    """A further row in the same form, for a joint the clean table leaves out."""
    return {"sample_id": f"{pid}_{joint}", "patient_id": str(pid), "joint": joint.upper(),
            "joint_group": joint[:3].upper(), "hand": "0", "kl_grade": str(grade), "op_score": "", "jsn_score": "",
            "er_score": "0", "filename": f"{pid}_{joint}.png", "split": split}


def write_csv(table: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    return path


def config_for(fixture_data, run_dir, *overrides, joints=DIP, image_dir=None):
    return load_config(SMOKE_CONFIG, [f"run_dir={run_dir}", f"data.sheet={fixture_data['sheet']}",
                                      f"data.image_dir={image_dir or fixture_data['image_dir']}",
                                      f"data.joints=[{', '.join(joints)}]", *overrides])


def source_config(path: Path, joints=DIP, visit="v00") -> Path:
    path.write_text(yaml.safe_dump({"dataset": {"joints": [j.upper() for j in joints], "visit": visit,
                                                "valid_kl_grades": [0, 1, 2, 3, 4]},
                                    "split": {"train_ratio": 0.7, "val_ratio": 0.1, "test_ratio": 0.2, "seed": 42}}))
    return path


def files_and_hashes(run: Path) -> dict:
    return {str(p.relative_to(run)): sha(p) for p in sorted(run.rglob("*")) if p.is_file()}


@pytest.fixture(scope="module")
def imported(fixture_data, tmp_path_factory):
    """One clean import of the made-up external file. Tests read it; a test that changes anything copies it first."""
    work = tmp_path_factory.mktemp("external")
    table = external_table(fixture_data)
    source = write_csv(table, work / "manifest_external.csv")
    config = source_config(work / "data_external.yaml")
    cfg = config_for(fixture_data, work / "run")
    result = import_split(cfg, source, config, expect_sha256=sha(source))
    return SimpleNamespace(cfg=cfg, table=table, source=source, source_config=config, result=result,
                           run=Path(cfg.run_dir), work=work)


def failing(fixture_data, tmp_path, table, *overrides, **kwargs) -> SplitImportError:
    """Import ``table`` into a fresh run directory and return the error it must raise. Nothing may be written but the problem list."""
    run = tmp_path / "run"
    cfg = config_for(fixture_data, run, *overrides, **{k: kwargs.pop(k) for k in ("joints", "image_dir") if k in kwargs})
    with pytest.raises(SplitImportError) as caught:
        import_split(cfg, write_csv(table, tmp_path / "external.csv"), **kwargs)
    assert sorted(p.name for p in run.iterdir()) == [PROBLEMS_NAME]
    stored = read_json(run / PROBLEMS_NAME)
    assert stored["imported"] is False and stored["problems"] == caught.value.problems
    return caught.value


def checks_of(error: SplitImportError) -> set:
    return {p["check"] for p in error.problems}


# --------------------------------------------------------------------------- what a successful import holds


def test_import_keeps_every_row_label_and_split_of_the_external_file(imported, fixture_data):
    table, cfg, result = imported.table, imported.cfg, imported.result
    paths = RunPaths(cfg)
    manifest, digest = paths.load_manifest_and_digest()            # the loader every stage uses accepts it
    record = read_json(paths.split_import)
    assert result["status"] == "imported"
    assert result["files_written"] == ["manifest.csv", "split_import.md", "config.resolved.yaml", IMPORT_RECORD]
    assert result["manifest_sha256"] == digest == record["manifest_sha256"] == sha(paths.manifest)
    assert record["source_manifest"]["sha256"] == sha(imported.source) == result["source_manifest_sha256"]
    assert record["source_config"]["sha256"] == sha(imported.source_config) == result["source_config_sha256"]
    assert record["inputs"]["sheet_sha256"] == sha(fixture_data["sheet"])

    # Exactly the rows of the external file, each with its own label and split.
    assert len(manifest) == len(table) and set(manifest["file"]) == set(table["filename"])
    theirs = table.set_index("filename").loc[manifest["file"]]
    assert (manifest["split"].to_numpy() == theirs["split"].to_numpy()).all()
    assert (manifest["kl_v00"].astype(int).to_numpy() == theirs["kl_grade"].astype(int).to_numpy()).all()
    assert (manifest["pid"].to_numpy() == theirs["patient_id"].astype(int).to_numpy()).all()
    assert (manifest["joint"].to_numpy() == theirs["joint"].str.lower().to_numpy()).all()
    assert manifest["usable"].all() and manifest["in_sheet"].all()
    assert (manifest["fold"] == NO_FOLD).all() and is_fixed_split(manifest)
    for split in SPLITS:
        assert result["rows_per_split"][split] == int((table["split"] == split).sum()) > 0
        assert result["participants_per_split"][split] == table.loc[table["split"] == split, "patient_id"].nunique()
        for grade in range(5):
            expected = int(((table["split"] == split) & (table["kl_grade"] == str(grade))).sum())
            assert result["rows_per_split_and_grade"][split][str(grade)] == expected

    # The later grade is carried for audit tables only; it is not the label.
    assert (manifest["kl_v00"] != manifest["audit_kl_v06"]).any()
    # The outer part of the optional bilevel step lies inside the imported train split.
    assert (manifest.loc[manifest["split"] != "train", "bilevel_role"] == "").all()
    assert set(manifest.loc[manifest["split"] == "train", "bilevel_role"]) == {"inner", "outer"}
    # Two participants that share one image are one group (they are in the same split in this file).
    first, second, joint = fixture_data["planted"]["shared_image"]
    group = manifest.set_index(["pid", "joint"])["group_id"]
    assert group[(first, joint)] == group[(second, joint)]
    assert record["cohort"]["groups_with_more_than_one_participant"] == 1
    assert all(value is True or isinstance(value, dict) for value in record["checks_passed"].values())
    assert all(record["checks_passed"]["leakage_checks_of_every_later_load"].values())
    assert record["not_available_on_this_split"] == list(FOLD_COMMANDS)
    assert "Imported split" in (imported.run / "split_import.md").read_text()


def test_quality_rule_differences_are_reported_and_no_imported_row_is_dropped(imported, fixture_data, tmp_path):
    record = read_json(imported.run / IMPORT_RECORD)
    quality = record["differences_from_this_pipelines_quality_rules"]
    manifest = RunPaths(imported.cfg).load_manifest()
    blank = fixture_data["planted"]["blank_crops"]
    # `audit` excludes blank crops. The external cohort lists two: they stay, flagged, and are counted.
    assert quality["flag_counts_in_the_cohort"]["blank"] == 2
    assert quality["cohort_rows_this_pipeline_would_have_excluded"] == 2
    assert {r["file"] for r in quality["those_rows"]} == {f"{pid}_{joint}.png" for pid, joint in blank}
    for pid, joint in blank:
        row = manifest[(manifest["pid"] == pid) & (manifest["joint"] == joint)].iloc[0]
        assert row["usable"] and "blank" in row["flags"]
    assert len(load_split(imported.cfg, manifest, "train")) == int((imported.table["split"] == "train").sum())

    # Crops of the same joints that the cohort leaves out, and why this pipeline could not use them either.
    in_folder = [p.name for p in Path(fixture_data["image_dir"]).iterdir() if re.fullmatch(r"\d+_dip[2-5]\.png", p.name)]
    assert quality["crops_of_these_joints_in_the_folder"] == len(in_folder)
    assert quality["crops_outside_the_cohort"] == len(in_folder) - len(imported.table) == 7
    assert quality["outside_the_cohort_and_not_usable_here_either"] == {"participant not in the sheet": 4,
                                                                        "no valid baseline grade": 3}
    assert quality["outside_the_cohort_but_usable_by_this_pipelines_rules"]["crops"] == 0

    # The other direction: a participant the external cohort leaves out although this pipeline could use the crops.
    left_out = str(fixture_data["ids"][33])
    smaller = imported.table[imported.table["patient_id"] != left_out]
    cfg = config_for(fixture_data, tmp_path / "run")
    import_split(cfg, write_csv(smaller, tmp_path / "smaller.csv"))
    kept = read_json(tmp_path / "run" / IMPORT_RECORD)["differences_from_this_pipelines_quality_rules"]
    assert kept["outside_the_cohort_but_usable_by_this_pipelines_rules"]["crops"] == 4
    assert sum(kept["outside_the_cohort_but_usable_by_this_pipelines_rules"]["by_baseline_grade"].values()) == 4
    assert int(left_out) not in set(RunPaths(cfg).load_manifest()["pid"])        # it stays out


def test_rows_flagged_off_centre_or_of_another_size_stay_in_the_cohort(fixture_data, tmp_path):
    joints = DIP + ["pip2", "mcp2"]
    table = external_table(fixture_data, joints)
    cfg = config_for(fixture_data, tmp_path / "run", joints=joints)
    import_split(cfg, write_csv(table, tmp_path / "external.csv"))
    manifest = RunPaths(cfg).load_manifest()
    quality = read_json(tmp_path / "run" / IMPORT_RECORD)["differences_from_this_pipelines_quality_rules"]
    planted = fixture_data["planted"]
    for (pid, joint), flag in ((planted["joint_not_in_centre"], "center_empty"), (planted["wrong_size"], "wrong_size")):
        row = manifest[(manifest["pid"] == pid) & (manifest["joint"] == joint)].iloc[0]
        assert row["usable"] and flag in row["flags"]
    assert quality["cohort_rows_this_pipeline_would_have_excluded"] == 4       # two blank, one off-centre, one size
    assert len(manifest) == len(table)
    train = load_split(cfg, manifest, "train")                                 # the crop of another size is padded, not refused
    assert len(train) == int((table["split"] == "train").sum())


def test_the_same_inputs_give_the_same_manifest_bytes(imported, fixture_data, tmp_path):
    cfg = config_for(fixture_data, tmp_path / "run")
    again = import_split(cfg, imported.source, imported.source_config)
    assert again["manifest_sha256"] == imported.result["manifest_sha256"]
    assert again["image_digest"] == imported.result["image_digest"]
    assert (tmp_path / "run" / "manifest.csv").read_bytes() == (imported.run / "manifest.csv").read_bytes()


# --------------------------------------------------------------------------- an external file that is not well formed


def test_a_missing_column_or_another_file_than_the_expected_one_is_refused(imported, fixture_data, tmp_path):
    error = failing(fixture_data, tmp_path / "a", imported.table.drop(columns=["split"]))
    assert checks_of(error) == {"columns"} and "split" in str(error)
    error = failing(fixture_data, tmp_path / "b", imported.table, expect_sha256="0" * 64)
    assert checks_of(error) == {"source file"}


@pytest.mark.parametrize("column, value, check", [
    ("split", "holdout", "split"), ("kl_grade", "5", "kl_grade"), ("kl_grade", "", "empty cell"),
    ("patient_id", "12ab", "patient_id"), ("joint", "CMC1", "joint"), ("hand", "left", "hand"),
    ("joint_group", "PIP", "joint_group"), ("sample_id", "1000007_dip9", "sample_id")])
def test_a_malformed_cell_is_refused_and_named(imported, fixture_data, tmp_path, column, value, check):
    table = imported.table.copy()
    table.loc[5, column] = value
    error = failing(fixture_data, tmp_path, table)
    assert check in checks_of(error)
    assert f"line 7 ({table.loc[5, 'sample_id']})" in str(error)             # the row can be found in the file


def test_rows_that_point_at_another_crop_repeat_or_straddle_two_splits_are_refused(imported, fixture_data, tmp_path):
    table = imported.table
    # The file name of another participant: the crop would be trained on under the wrong participant and label.
    wrong_file = table.copy()
    wrong_file.loc[0, "filename"] = table.loc[40, "filename"]
    assert "filename" in checks_of(failing(fixture_data, tmp_path / "a", wrong_file))
    repeated = pd.concat([table, table.iloc[[3]]], ignore_index=True)
    assert checks_of(failing(fixture_data, tmp_path / "b", repeated)) == {"repeated row"}
    # One crop of a train participant is listed as test: the participant is now on both sides.
    straddling = table.copy()
    victim = straddling.index[straddling["split"] == "train"][0]
    straddling.loc[victim, "split"] = "test"
    error = failing(fixture_data, tmp_path / "c", straddling)
    assert checks_of(error) == {"participant in two splits"} and straddling.loc[victim, "patient_id"] in str(error)
    no_validation = table[table["split"] != "val"].reset_index(drop=True)
    assert checks_of(failing(fixture_data, tmp_path / "d", no_validation)) == {"split"}


# --------------------------------------------------------------------------- against the crops and the sheet


def test_a_listed_crop_that_is_missing_or_does_not_decode_is_refused(imported, fixture_data, tmp_path):
    pid, joint = fixture_data["planted"]["labelled_joint_without_crop"]
    table = pd.concat([imported.table, pd.DataFrame([row_for(fixture_data, pid, joint, 0)])], ignore_index=True)
    table.loc[len(table) - 1, ["hand", "kl_grade", "split"]] = [imported.table.loc[imported.table["patient_id"] == str(pid), "hand"].iloc[0],
                                                              table.loc[len(table) - 1, "kl_grade"],
                                                              imported.table.loc[imported.table["patient_id"] == str(pid), "split"].iloc[0]]
    error = failing(fixture_data, tmp_path / "a", table)
    assert "missing crop" in checks_of(error) and f"{pid}_{joint}.png" in str(error)

    crops = tmp_path / "crops"
    shutil.copytree(fixture_data["image_dir"], crops)
    broken = imported.table.loc[20, "filename"]
    (crops / broken).write_bytes(b"this is not an image")
    error = failing(fixture_data, tmp_path / "b", imported.table, image_dir=crops)
    assert checks_of(error) == {"unreadable crop"} and broken in str(error)


def test_labels_are_checked_against_the_baseline_grade_of_the_sheet(imported, fixture_data, tmp_path):
    table, planted = imported.table, fixture_data["planted"]
    hand_of = table.drop_duplicates("patient_id").set_index("patient_id")["hand"]
    split_of = table.drop_duplicates("patient_id").set_index("patient_id")["split"]

    def with_row(pid, joint, grade):
        extra = row_for(fixture_data, pid, joint, grade, split_of.get(str(pid), "train"))
        extra["hand"] = hand_of.get(str(pid), "0")
        return pd.concat([table, pd.DataFrame([extra])], ignore_index=True)

    # A grade that is not the sheet's baseline grade.
    other = table.copy()
    other.loc[10, "kl_grade"] = str((int(other.loc[10, "kl_grade"]) + 1) % 5)
    error = failing(fixture_data, tmp_path / "a", other)
    assert checks_of(error) == {"label differs from the sheet"} and other.loc[10, "sample_id"] in str(error)
    # The participant appears twice in the sheet and the two rows disagree on this joint's baseline grade.
    conflict = planted["repeated_row_conflicting_label"]
    error = failing(fixture_data, tmp_path / "b", with_row(conflict, "dip2", 0))
    assert checks_of(error) == {"conflicting labels"} and f"{conflict}_dip2" in str(error)
    # The sheet has no grade for this joint, or a code that is not a grade.
    for folder, (pid, joint) in (("c", planted["missing_label"]), ("d", planted["invalid_label_code"])):
        assert checks_of(failing(fixture_data, tmp_path / folder, with_row(pid, joint, 1))) == {"no baseline grade"}
    # Crops exist for this participant, but the sheet has no row for them.
    stranger = planted["crops_without_sheet_row"]
    error = failing(fixture_data, tmp_path / "e", with_row(stranger, "dip2", 0))
    assert checks_of(error) == {"participant not in the sheet"}
    other_hand = table.copy()
    other_hand.loc[other_hand["patient_id"] == other_hand.loc[0, "patient_id"], "hand"] = "7"
    assert checks_of(failing(fixture_data, tmp_path / "f", other_hand)) == {"hand differs from the sheet"}


def test_every_problem_is_reported_in_one_go(imported, fixture_data, tmp_path):
    table = imported.table.copy()
    table.loc[10, "kl_grade"] = str((int(table.loc[10, "kl_grade"]) + 1) % 5)
    pid, joint = fixture_data["planted"]["labelled_joint_without_crop"]
    extra = row_for(fixture_data, pid, joint, 0, table.loc[table["patient_id"] == str(pid), "split"].iloc[0])
    extra["hand"] = table.loc[table["patient_id"] == str(pid), "hand"].iloc[0]
    table = pd.concat([table, pd.DataFrame([extra])], ignore_index=True)
    error = failing(fixture_data, tmp_path, table, joints=["dip2", "dip3"])
    assert {"label differs from the sheet", "missing crop", "data.joints"} <= checks_of(error)
    assert str(error).startswith("the external split cannot be imported:") and "nothing was written" in str(error)


def test_the_same_image_on_two_sides_of_the_split_is_refused(imported, fixture_data, tmp_path):
    first, second, joint = fixture_data["planted"]["shared_image"]
    table = imported.table.copy()
    assert set(table.loc[table["patient_id"].isin([str(first), str(second)]), "split"]) == {"train"}
    table.loc[table["patient_id"] == str(second), "split"] = "test"           # the whole participant, so no straddling
    error = failing(fixture_data, tmp_path, table)
    assert checks_of(error) == {"identical image in two splits", "shared image across splits"}
    assert f"{first}_{joint}.png (train)" in str(error) and f"{second}_{joint}.png (test)" in str(error)


def test_a_near_identical_image_on_two_sides_of_the_split_is_refused(imported, fixture_data, tmp_path):
    table = imported.table
    train_file = table.loc[(table["split"] == "train") & (table["joint"] == "DIP3"), "filename"].iloc[2]
    test_file = table.loc[(table["split"] == "test") & (table["joint"] == "DIP3"), "filename"].iloc[2]
    crops = tmp_path / "crops"
    shutil.copytree(fixture_data["image_dir"], crops)
    with Image.open(crops / train_file) as image:
        pixels = np.asarray(image).copy()
    pixels[80:83, 80:83] = np.clip(pixels[80:83, 80:83].astype(int) + 3, 0, 255).astype(np.uint8)   # not the same bytes or pixels
    Image.fromarray(pixels).save(crops / test_file)
    error = failing(fixture_data, tmp_path, table, image_dir=crops)
    assert checks_of(error) == {"shared image across splits"}
    assert train_file in str(error) and test_file in str(error)


def test_configuration_and_source_configuration_must_describe_the_cohort(imported, fixture_data, tmp_path):
    # data.joints narrower than the cohort would drop rows of it in every later stage.
    error = failing(fixture_data, tmp_path / "a", imported.table, joints=["dip2", "dip3"])
    assert checks_of(error) == {"data.joints"}
    # A split made on another visit's grades is not a split of baseline labels.
    later = source_config(tmp_path / "later.yaml", visit="v06")
    assert checks_of(failing(fixture_data, tmp_path / "b", imported.table, source_config=later)) == {"source configuration"}
    fewer = source_config(tmp_path / "fewer.yaml", joints=["dip2"])
    assert checks_of(failing(fixture_data, tmp_path / "c", imported.table, source_config=fewer)) == {"source configuration"}
    # No source configuration at all is allowed, and recorded as such.
    cfg = config_for(fixture_data, tmp_path / "run")
    result = import_split(cfg, imported.source)
    record = read_json(tmp_path / "run" / IMPORT_RECORD)
    assert result["source_config_sha256"] is None and record["source_config"] is None
    assert record["checks_passed"]["source_configuration_agrees_with_the_rows"] is None


# --------------------------------------------------------------------------- the run directory keeps its split


def test_a_repeated_import_changes_no_file_and_any_other_import_is_refused(imported, fixture_data, tmp_path):
    run = tmp_path / "run"
    shutil.copytree(imported.run, run)
    before = files_and_hashes(run)
    # Same inputs, but another setting of a later stage: nothing is rewritten, the stored configuration included.
    cfg = config_for(fixture_data, run, "classifier.steps=7")
    again = import_split(cfg, imported.source, imported.source_config)
    assert again["files_written"] == [] and "no file was written or changed" in again["status"]
    assert again["manifest_sha256"] == imported.result["manifest_sha256"]
    assert again["imported_at"] == imported.result["imported_at"]            # read from the record on disk
    assert files_and_hashes(run) == before

    # Another source configuration, or none: the record would no longer be true.
    other_config = source_config(tmp_path / "other.yaml")
    other_config.write_text(other_config.read_text() + "# a later edit\n")
    with pytest.raises(FileExistsError, match="source configuration"):
        import_split(cfg, imported.source, other_config)
    with pytest.raises(FileExistsError, match="source configuration"):
        import_split(cfg, imported.source)
    # Another cohort.
    smaller = imported.table[imported.table["patient_id"] != str(fixture_data["ids"][33])]
    with pytest.raises(FileExistsError, match="manifest.csv, source manifest"):
        import_split(cfg, write_csv(smaller, tmp_path / "smaller.csv"), imported.source_config)
    # A file that cannot be imported at all: the run directory is left as it is (no problem list is added to it).
    broken = imported.table.copy()
    broken.loc[0, "split"] = "holdout"
    with pytest.raises(SplitImportError):
        import_split(cfg, write_csv(broken, tmp_path / "broken.csv"), imported.source_config)
    assert files_and_hashes(run) == before


def test_import_never_replaces_the_manifest_of_an_audit_and_audit_never_replaces_an_import(
        imported, fixture_data, audited, cfg, tmp_path):
    # A run directory with the manifest of `audit` (and its stored configuration).
    audit_run = tmp_path / "audit_run"
    audit_run.mkdir()
    for name in ("manifest.csv", "audit.json", "audit.md"):
        shutil.copy(Path(cfg.run_dir) / name, audit_run / name)
    (audit_run / "config.resolved.yaml").write_text("seed: 123\n")
    before = files_and_hashes(audit_run)
    args = ["--config", SMOKE_CONFIG, "--set", f"run_dir={audit_run}", "--set", f"data.sheet={fixture_data['sheet']}",
            "--set", f"data.image_dir={fixture_data['image_dir']}", "--set", "data.joints=[dip2, dip3, dip4, dip5]"]
    with pytest.raises(FileExistsError, match="was not written by `import-split`"):
        main(["import-split", *args, "--manifest", str(imported.source)])
    assert files_and_hashes(audit_run) == before                             # not even the stored configuration

    # The other way round.
    run = tmp_path / "run"
    shutil.copytree(imported.run, run)
    before = files_and_hashes(run)
    args[3] = f"run_dir={run}"
    with pytest.raises(FixedSplitError, match="holds an imported split"):
        main(["audit", *args])
    manifest, audit = audited
    with pytest.raises(FixedSplitError, match="holds an imported split"):
        write_outputs(manifest, audit, run)
    assert files_and_hashes(run) == before


def test_an_imported_manifest_is_pinned_by_its_record(imported, fixture_data, audited, cfg, tmp_path):
    def copy(name):
        shutil.copytree(imported.run, tmp_path / name)
        return tmp_path / name

    # 1. A participant moved to another split after the import. The manifest is still free of leaks by
    #    itself, so only the record can tell that this is no longer the imported split.
    run = copy("edited")
    paths = RunPaths(config_for(fixture_data, run))
    manifest = paths.load_manifest()
    mover = manifest.loc[manifest["split"] == "test", "pid"].iloc[0]
    manifest.loc[manifest["pid"] == mover, "split"] = "train"
    manifest.loc[manifest["pid"] == mover, "bilevel_role"] = "inner"
    manifest.to_csv(paths.manifest, index=False, lineterminator="\n", float_format="%.6g")
    with pytest.raises(FixedSplitError, match="not the file `import-split` wrote"):
        paths.load_manifest_and_digest()
    with pytest.raises(FixedSplitError, match="not the file `import-split` wrote"):
        generate_synthetic(config_for(fixture_data, run), torch.device("cpu"))     # a stage refuses it too

    # 2. The manifest without its record.
    run = copy("no_record")
    (run / IMPORT_RECORD).unlink()
    with pytest.raises(FixedSplitError, match="import record .* is missing"):
        RunPaths(config_for(fixture_data, run)).load_manifest_and_digest()

    # 3. A configuration that would use only some joints of the cohort.
    with pytest.raises(FixedSplitError, match="whole imported cohort"):
        RunPaths(config_for(fixture_data, imported.run, joints=["dip2"])).load_manifest_and_digest()

    # 4. The manifest of an audit put where an imported one belongs.
    run = copy("swapped")
    shutil.copy(Path(cfg.run_dir) / "manifest.csv", run / "manifest.csv")
    with pytest.raises(FixedSplitError, match="has folds"):
        RunPaths(config_for(fixture_data, run)).load_manifest_and_digest()

    # A manifest that `audit` wrote is not concerned by any of this.
    manifest, _ = audited
    assert not is_fixed_split(manifest)
    check_import_record(tmp_path / "absent" / IMPORT_RECORD, manifest, "0" * 64, ["dip2"])
    require_folds(manifest, "anything")
    mixed = manifest.copy()
    mixed.loc[mixed.index[:3], "fold"] = NO_FOLD
    with pytest.raises(FixedSplitError, match="mixes rows"):
        is_fixed_split(mixed)


# --------------------------------------------------------------------------- folds are never read into it


@pytest.mark.parametrize("command, extra", [
    ("cv-run", []), ("cv-rescore", ["--source", "B"]), ("cv-report", ["--batch", "batch.yaml"]),
    ("cv-posthoc", ["--batch", "batch.yaml"]), ("cv-carry", ["--batch", "batch.yaml"]),
    ("gen-train", ["--pair", "2-3"]), ("gen-edit", ["--pair", "2-3"])])
def test_every_fold_command_is_refused_before_it_writes_anything(imported, fixture_data, tmp_path, command, extra):
    run = tmp_path / "run"
    shutil.copytree(imported.run, run)
    before = files_and_hashes(run)
    with pytest.raises(FixedSplitError, match=f"`{command}` works on the folds"):
        main([command, "--config", SMOKE_CONFIG, "--set", f"run_dir={run}", "--set", f"data.sheet={fixture_data['sheet']}",
              "--set", f"data.image_dir={fixture_data['image_dir']}", "--set", "data.joints=[dip2, dip3, dip4, dip5]",
              "--set", "record.name=B", *extra])
    assert files_and_hashes(run) == before
    assert command in FOLD_COMMANDS


def test_the_functions_behind_the_fold_commands_refuse_an_imported_manifest(imported, tmp_path):
    cfg = imported.cfg
    manifest = RunPaths(cfg).load_manifest()
    with pytest.raises(FixedSplitError, match="no folds"):
        cv.development_rows(cfg, manifest, cfg.data.joints)
    with pytest.raises(FixedSplitError, match="no folds"):
        outer_training_rows(cfg, manifest, (2, 3))
    batch = tmp_path / "batch.yaml"
    batch.write_text(yaml.safe_dump({"name": "b", "runs": [{"recipe": "B", "seeds": [0]}]}))
    with pytest.raises(FixedSplitError, match="no folds"):
        cv.report_batch(cfg, batch)
    assert len(FOLD_COMMANDS) == 7


# --------------------------------------------------------------------------- the ordinary stages use it as it is


def test_ordinary_loading_takes_exactly_the_imported_rows_and_the_test_lock_holds(imported):
    cfg, table = imported.cfg, imported.table
    manifest = RunPaths(cfg).load_manifest()
    for split in SPLITS:
        assert set(select_rows(cfg, manifest, split)["file"]) == set(table.loc[table["split"] == split, "filename"])
    with pytest.raises(TestLockedError):
        load_split(cfg, manifest, "test")
    with pytest.raises(TestLockedError):
        cmd_evaluate_test(cfg, unlock=False)
    for split in ("train", "val"):
        data = load_split(cfg, manifest, split)
        theirs = table.set_index("filename").loc[data.rows["file"], "kl_grade"].astype(int).to_numpy()
        assert (data.y.numpy() == theirs).all()                              # the external grade is the label
    report = cmd_report(cfg)
    assert report["stages_done"] == ["split_import"] and "audit" not in report["stages_not_done"]
    assert report["made_under_another_manifest"] == [] and report["test_split_opened"] is False


def test_weights_made_under_another_split_are_refused_on_the_imported_one(imported, audited, cfg, tmp_path):
    """No model is fitted here: the checkpoint files are written by hand with untrained weights."""
    earlier, _ = audited                                 # the split `audit` dealt for the same participants
    now = RunPaths(imported.cfg)
    then = earlier.drop_duplicates("pid").set_index("pid")["split"]
    test_now = sorted(set(now.load_manifest().query("split == 'test'")["pid"]))
    assert (then.reindex(test_now) == "train").any()     # participants that are test now were trained on then

    def checkpoint(name: str, manifest_sha256: str) -> Path:
        width = int(imported.cfg.classifier.width)
        torch.save({"state": Classifier(width).state_dict(), "width": width, "step": 1,
                    **stamp(imported.cfg, manifest_sha256)}, tmp_path / name)
        return tmp_path / name

    old = checkpoint("made_under_the_earlier_split.pt", sha(Path(cfg.run_dir) / "manifest.csv"))
    with pytest.raises(LeakageError, match="different manifest"):
        load_classifier(old, torch.device("cpu"), imported.cfg, now.manifest_digest())
    # The same weights are accepted when they carry the imported manifest: the refusal is about the split alone.
    load_classifier(checkpoint("made_under_this_split.pt", now.manifest_digest()), torch.device("cpu"), imported.cfg,
                    now.manifest_digest())


def test_the_earlier_manifest_comparison_counts_test_participants_that_were_used_before(imported, fixture_data, cfg,
                                                                                       audited, tmp_path):
    earlier, _ = audited
    run_cfg = config_for(fixture_data, tmp_path / "run")
    result = import_split(run_cfg, imported.source, imported.source_config,
                          previous_manifest=Path(cfg.run_dir) / "manifest.csv")
    previous = result["previous_manifest"]
    then = earlier.drop_duplicates("pid").set_index("pid")["split"]
    table = imported.table
    test_now = sorted(set(table.loc[table["split"] == "test", "patient_id"].astype(int)))
    expected = int(then.reindex(test_now).isin(["train", "val"]).sum())
    assert 0 < expected < len(test_now)
    assert previous["test_participants_now_that_were_train_or_validation_then"] == expected
    assert previous["test_participants_now"] == len(test_now)
    assert previous["sha256"] == sha(Path(cfg.run_dir) / "manifest.csv")
    assert previous["cohort_rows_found_there"] == previous["same_file_sha256"] == previous["same_pixel_sha256"] == len(table)
    assert previous["same_baseline_grade"] == len(table)
    assert previous["usable_there"] == len(table) - 2                         # the two blank crops were excluded there
    assert sum(sum(row.values()) for row in previous["participants_by_split_now_and_split_then"].values()) \
        == table["patient_id"].nunique()
    assert any(f"{expected} of {len(test_now)}" in line for line in result["limits"])
    # The import itself is the same with or without the comparison.
    assert result["manifest_sha256"] == imported.result["manifest_sha256"]


def test_command_line_import_reports_success_and_failure(imported, fixture_data, tmp_path, capsys):
    args = ["--config", SMOKE_CONFIG, "--set", f"data.sheet={fixture_data['sheet']}",
            "--set", f"data.image_dir={fixture_data['image_dir']}", "--set", "data.joints=[dip2, dip3, dip4, dip5]"]
    good = tmp_path / "good"
    assert main(["import-split", *args, "--set", f"run_dir={good}", "--manifest", str(imported.source),
                 "--source-config", str(imported.source_config), "--expect-sha256", sha(imported.source)]) == 0
    assert '"status": "imported"' in capsys.readouterr().out
    assert sorted(p.name for p in good.iterdir()) == ["config.resolved.yaml", "manifest.csv", IMPORT_RECORD,
                                                      "split_import.md"]
    assert sha(good / "manifest.csv") == imported.result["manifest_sha256"]

    table = imported.table.copy()
    table.loc[10, "kl_grade"] = str((int(table.loc[10, "kl_grade"]) + 1) % 5)
    bad = tmp_path / "bad"
    assert main(["import-split", *args, "--set", f"run_dir={bad}",
                 "--manifest", str(write_csv(table, tmp_path / "bad.csv"))]) == 1
    printed = capsys.readouterr()
    assert '"imported": false' in printed.out and "label differs from the sheet" in printed.err
    assert sorted(p.name for p in bad.iterdir()) == [PROBLEMS_NAME]           # no manifest, no stored configuration


@pytest.mark.slow
def test_the_main_stages_run_on_the_imported_split_and_score_exactly_its_test_rows(imported, fixture_data, tmp_path):
    """The only test of this file that fits models: a classifier, a denoiser and two downstream arms, 60 steps each."""
    table = imported.table
    run = tmp_path / "run"
    shutil.copytree(imported.run, run)
    cfg = config_for(fixture_data, run, "classifier.steps=60", "classifier.eval_every=30", "diffusion.steps=60",
                     "diffusion.eval_every=30", "downstream.arms=[real, synthetic]", "downstream.seeds=[0]",
                     "downstream.bootstrap=50")
    paths = RunPaths(cfg)
    digest = paths.manifest_digest()
    count = {split: int((table["split"] == split).sum()) for split in SPLITS}
    files = {split: set(table.loc[table["split"] == split, "filename"]) for split in SPLITS}

    cmd_train_classifier(cfg)
    classifier = read_json(paths.classifier / "summary.json")
    assert classifier["train_items"] == count["train"] and classifier["manifest_sha256"] == digest
    assert sum(classifier["val"]["support_per_grade"]) == count["val"]
    diffusion = cmd_train_diffusion(cfg)
    assert diffusion["train_crops"] == count["train"] and diffusion["val_crops"] == count["val"]
    cmd_generate(cfg)
    sources = set(pd.read_csv(paths.synthetic / "metadata.csv")["source_file"])
    assert sources <= files["train"] and not sources & (files["val"] | files["test"])
    downstream = cmd_downstream(cfg)
    assert set(downstream["val_macro_f1"]) == {"real", "synthetic"}
    assert sum(read_json(paths.downstream / "val_summary.json")["val_support_per_grade"]) == count["val"]

    # The test split stays closed until the decisions are frozen and the unlock is passed.
    with pytest.raises(TestLockedError):
        cmd_evaluate_test(cfg, unlock=True)                                  # not frozen yet
    assert not paths.unlock_log.exists()
    cmd_freeze(cfg)
    with pytest.raises(TestLockedError):
        cmd_evaluate_test(cfg, unlock=False)
    result = cmd_evaluate_test(cfg, unlock=True)
    assert result["n_crops"] == count["test"]
    scored = read_json(paths.test / "test_metrics.json")
    assert scored["n_participants"] == table.loc[table["split"] == "test", "patient_id"].nunique()
    assert scored["support_per_grade"] == [int(((table["split"] == "test") & (table["kl_grade"] == str(g))).sum())
                                           for g in range(5)]
    assert scored["manifest_sha256"] == digest and len(read_json(paths.unlock_log)) == 1

    report = cmd_report(cfg)
    assert "split_import" in report["stages_done"] and "audit" not in report["stages_not_done"]
    assert report["made_under_another_manifest"] == [] and report["without_a_recorded_manifest"] == []
    assert read_json(run / "report.json")["split_import"]["rows_per_split"] == count
    assert sha(paths.manifest) == imported.result["manifest_sha256"]         # no stage touched the manifest
