"""The blinded review package and the analysis of returned sheets (scripts/proposal/pc_review.py).

Images are random arrays. Every rating in this file is MADE UP FOR THE TEST and is labelled so; no person rated
anything.
"""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("pc_review", ROOT / "scripts" / "proposal" / "pc_review.py")
V = importlib.util.module_from_spec(spec)
sys.modules["pc_review"] = V
spec.loader.exec_module(V)
JOINTS = ("dip2", "dip3", "dip4", "dip5")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def png(path: Path, rng, size=32):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rng.integers(0, 256, (size, size), dtype=np.uint8)).save(path)
    return str(path), digest(path)


def lists(tmp_path, sources_per_joint={"dip2": 12, "dip3": 12, "dip4": 12, "dip5": 12}, real_cells=None, seed=0):
    """Edits: every source crop (one participant each) edited toward KL 1..4. Real crops: `real_cells[(grade, joint)]`."""
    rng = np.random.default_rng(seed)
    synthetic, pid = [], 1000
    for joint, n in sources_per_joint.items():
        for _ in range(n):
            pid += 1
            source_path, _ = png(tmp_path / "src" / f"{pid}_{joint}.png", rng)
            for target in (1, 2, 3, 4):
                path, file_sha = png(tmp_path / "edits" / f"{pid}_{joint}_to{target}.png", rng)
                synthetic.append({"item_id": f"{pid}_{joint}_to{target}", "source_pid": pid, "joint": joint,
                                  "target_grade": target, "image_path": path, "file_sha256": file_sha,
                                  "source_image_path": source_path})
    real_cells = real_cells or {(g, j): 3 for g in (1, 2, 3, 4) for j in JOINTS}
    real, pid = [], 5000
    for (grade, joint), n in real_cells.items():
        for _ in range(n):
            pid += 1
            path, file_sha = png(tmp_path / "real" / f"{pid}_{joint}.png", rng)
            real.append({"item_id": f"{pid}_{joint}", "source_pid": pid, "joint": joint, "grade": grade,
                         "image_path": path, "file_sha256": file_sha})
    syn_csv, real_csv = tmp_path / "synthetic.csv", tmp_path / "real.csv"
    pd.DataFrame(synthetic).to_csv(syn_csv, index=False)
    pd.DataFrame(real).to_csv(real_csv, index=False)
    return syn_csv, real_csv


def build(tmp_path, name="pkg", **kwargs):
    syn_csv, real_csv = lists(tmp_path, **kwargs)
    out = tmp_path / name
    V.main(["build", "--synthetic", str(syn_csv), "--real", str(real_csv), "--block", "block_1", "--out", str(out),
            "--per-grade", "8", "--pairs-per-grade", "2"])
    return out


def test_every_pair_is_matched_on_grade_and_joint_and_no_participant_appears_twice(tmp_path):
    # skewed: few sources for dip5; real KL4 exists for dip2 only, real KL3 has no dip4 at all
    cells = {(1, j): 4 for j in JOINTS} | {(2, j): 4 for j in JOINTS} | {(3, "dip2"): 2, (3, "dip3"): 1, (3, "dip5"): 3} | {(4, "dip2"): 3}
    out = build(tmp_path, sources_per_joint={"dip2": 9, "dip3": 7, "dip4": 6, "dip5": 2}, real_cells=cells)
    key_a = pd.read_csv(out / "KEY_DO_NOT_SHARE" / "key_part_A.csv")
    key_b = pd.read_csv(out / "KEY_DO_NOT_SHARE" / "key_part_B.csv")
    record = json.loads((out / "PACKAGE.json").read_text())
    for grade in (1, 2, 3, 4):
        block = key_a[key_a["grade"] == grade]
        syn, rea = block[block["class"] == "synthetic"], block[block["class"] == "real"]
        assert len(syn) == len(rea)                                                   # the same number of each class
        assert syn["joint"].value_counts().to_dict() == rea["joint"].value_counts().to_dict()   # joint by joint
    kl4 = key_a[key_a["grade"] == 4]
    assert set(kl4["joint"]) == {"dip2"} and (kl4["class"] == "synthetic").sum() == 3   # only the cell that has real crops
    kl3 = key_a[(key_a["grade"] == 3) & (key_a["class"] == "synthetic")]
    assert "dip4" not in set(kl3["joint"]) and len(kl3) <= 2 + 1 + 2                    # dip5 has only two sources in all
    assert key_a["matched_on_joint"].all() and not key_a["origin_participant"].duplicated().any()
    assert not key_b["origin_participant"].duplicated().any()
    assert not set(key_a["origin_participant"]) & set(key_b["origin_participant"])      # a source of B never has an edit in A
    assert record["part_A"]["grades_short_of_the_number_asked_for"]["KL4"] == 3
    assert record["part_A"]["pairs_per_grade_and_joint"]["KL4/dip2"] == 3 and record["ratings"].startswith("NONE EXIST")


def test_what_a_reviewer_receives_tells_nothing_and_the_key_is_kept_apart(tmp_path):
    out = build(tmp_path)
    reviewer = out / "REVIEWER"
    names = sorted(p.name for p in (reviewer / "part_A").iterdir())
    key_a = pd.read_csv(out / "KEY_DO_NOT_SHARE" / "key_part_A.csv")
    assert names == [f"A_{k:03d}.png" for k in range(1, len(key_a) + 1)]
    everything = "".join(p.name for p in reviewer.rglob("*")) + (reviewer / "INSTRUCTIONS.md").read_text() \
        + (reviewer / "ratings_part_A.csv").read_text() + (reviewer / "ratings_part_B.csv").read_text()
    for secret in ("synthetic", "_to3", "5001", "1001", "KEY"):
        assert secret not in everything.replace("real_or_synthetic", "")
    assert not list(reviewer.rglob("key*"))
    # the order is random but fixed by the seed: classes are mixed, and a second build gives the same package
    classes = list(key_a["class"])
    assert classes != sorted(classes) and classes != sorted(classes, reverse=True)
    again = build(tmp_path / "again")
    assert pd.read_csv(again / "KEY_DO_NOT_SHARE" / "key_part_A.csv")[["class", "grade", "joint"]].equals(key_a[["class", "grade", "joint"]])
    # files hold the pixels of their origin and nothing else
    row = key_a.iloc[0]
    with Image.open(reviewer / "part_A" / f"{row['item_id']}.png") as image:
        assert image.mode == "L" and not image.info
    blank = pd.read_csv(reviewer / "ratings_part_A.csv", dtype=str, keep_default_na=False)
    assert list(blank.columns) == V.A_COLUMNS and (blank.drop(columns="item_id") == "").all().all()
    pair = Image.open(next((reviewer / "part_B").iterdir()))
    assert pair.size == (32 + 8 + 32, 32)


def test_lists_that_would_break_the_blinding_are_refused(tmp_path):
    syn_csv, real_csv = lists(tmp_path)
    real = pd.read_csv(real_csv)
    real.loc[0, "source_pid"] = 1001                                 # a participant with a real item and an edit
    real.to_csv(real_csv, index=False)
    with pytest.raises(SystemExit, match="different participants"):
        V.main(["build", "--synthetic", str(syn_csv), "--real", str(real_csv), "--block", "b", "--out", str(tmp_path / "p")])
    syn_csv, real_csv = lists(tmp_path / "second")
    Path(pd.read_csv(syn_csv)["image_path"][0]).write_bytes(b"changed")
    with pytest.raises(SystemExit, match="not the file"):
        V.main(["build", "--synthetic", str(syn_csv), "--real", str(real_csv), "--block", "b", "--out", str(tmp_path / "q")])


def made_up_sheets(out: Path, reviewer: str, flip: int = 0):
    """Sheets filled in by the test, not by a person. `flip` wrong real-or-synthetic calls."""
    key_a = pd.read_csv(out / "KEY_DO_NOT_SHARE" / "key_part_A.csv")
    key_b = pd.read_csv(out / "KEY_DO_NOT_SHARE" / "key_part_B.csv")
    call = np.where(key_a["class"] == "synthetic", "S", "R")
    call[:flip] = np.where(call[:flip] == "S", "R", "S")
    a = pd.DataFrame({"reviewer_id": reviewer, "item_id": key_a["item_id"], "real_or_synthetic": call, "confidence_1to5": 3,
                      "perceived_kl_0to4": key_a["grade"], "plausible_1to5": 4, "artefact": "none", "comment": ""})
    b = pd.DataFrame({"reviewer_id": reviewer, "pair_id": key_b["pair_id"], "same_joint": "yes", "aligned": "yes",
                      "non_target_anatomy_unchanged": "yes", "change_visible": "unsure",
                      "perceived_kl_of_edit_0to4": key_b["requested_grade"], "plausible_1to5": 3, "comment": ""})
    pa, pb = out / f"{reviewer}_A.csv", out / f"{reviewer}_B.csv"
    a[V.A_COLUMNS].to_csv(pa, index=False)
    b[V.B_COLUMNS].to_csv(pb, index=False)
    return pa, pb


def test_made_up_sheets_are_refused_and_when_forced_the_output_says_that_it_is_no_result(tmp_path):
    out = build(tmp_path)
    pa, pb = made_up_sheets(out, V.MADE_UP, flip=4)
    base = ["analyze", "--package", str(out), "--part-a", str(pa), "--part-b", str(pb), "--reviewers-note", "none: a test",
            "--out", str(tmp_path / "analysis.json")]
    with pytest.raises(SystemExit, match="made-up"):
        V.main(base)
    V.main(base + ["--allow-made-up", "--team-review"])
    result = json.loads((tmp_path / "analysis.json").read_text())
    assert "NOT_A_RESULT" in result and result["exploratory"] and result["label"].startswith("EXPLORATORY")
    n = len(pd.read_csv(out / "KEY_DO_NOT_SHARE" / "key_part_A.csv"))
    entry = result["part_A"][V.MADE_UP]
    assert entry["correct_real_or_synthetic"]["count"] == n - 4 and entry["correct_real_or_synthetic"]["of"] == n
    lo, hi = entry["correct_real_or_synthetic"]["exact_interval95"]
    assert lo < (n - 4) / n < hi
    assert result["part_B"][V.MADE_UP]["same_joint"]["yes"]["count"] == result["part_B"][V.MADE_UP]["pairs"]
    with pytest.raises(SystemExit, match="nothing to analyse"):
        V.main(["analyze", "--package", str(out), "--reviewers-note", "x", "--out", str(tmp_path / "none.json")])


def test_several_reviewers_get_their_own_exact_intervals_and_the_pooled_share_gets_none(tmp_path):
    out = build(tmp_path)
    one, _ = made_up_sheets(out, "TEST_SHEET_ONE", flip=2)
    two, _ = made_up_sheets(out, "TEST_SHEET_TWO", flip=6)
    V.main(["analyze", "--package", str(out), "--part-a", str(one), str(two), "--reviewers-note", "two sheets written by the test",
            "--team-review", "--out", str(tmp_path / "two.json")])
    result = json.loads((tmp_path / "two.json").read_text())
    pooled = result["part_A_all_reviewers"]
    assert pooled["reviewers"] == 2 and "exact_interval95" not in pooled["correct_real_or_synthetic"]
    assert "not independent" in pooled["correct_real_or_synthetic"]["interval"]
    assert all("exact_interval95" in result["part_A"][r]["correct_real_or_synthetic"] for r in ("TEST_SHEET_ONE", "TEST_SHEET_TWO"))
    assert list(pooled["kappa_between_reviewers"]) == ["TEST_SHEET_ONE / TEST_SHEET_TWO"]


def test_incomplete_or_edited_inputs_stop_the_analysis(tmp_path):
    out = build(tmp_path)
    pa, pb = made_up_sheets(out, "TEST_SHEET")
    args = ["analyze", "--package", str(out), "--reviewers-note", "test", "--out", str(tmp_path / "x.json")]
    sheet = pd.read_csv(pa, dtype=str, keep_default_na=False)
    sheet.iloc[1:].to_csv(tmp_path / "short.csv", index=False)
    with pytest.raises(SystemExit, match="exactly the ids"):
        V.main(args + ["--part-a", str(tmp_path / "short.csv")])
    bad = sheet.copy(); bad.loc[0, "real_or_synthetic"] = "maybe"
    bad.to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(SystemExit, match="R or S"):
        V.main(args + ["--part-a", str(tmp_path / "bad.csv")])
    key_b = out / "KEY_DO_NOT_SHARE" / "key_part_B.csv"
    key_b.write_text(key_b.read_text() + "\n")
    with pytest.raises(SystemExit, match="key_part_B.csv changed"):
        V.main(args + ["--part-a", str(pa)])


def test_exact_intervals_against_known_values():
    lo, hi = V.exact_interval(8, 10)
    assert lo == pytest.approx(0.4439, abs=1e-3) and hi == pytest.approx(0.9748, abs=1e-3)
    assert V.exact_interval(0, 10)[0] == 0.0 and V.exact_interval(0, 10)[1] == pytest.approx(0.3085, abs=1e-3)
    assert V.exact_interval(10, 10)[1] == 1.0 and V.exact_interval(10, 10)[0] == pytest.approx(0.6915, abs=1e-3)
    assert V.exact_interval(0, 0) == [None, None]


def test_a_small_source_set_can_leave_part_b_empty_and_part_a_is_still_reviewable(tmp_path):
    """24 source participants, 8 pairs per grade asked for: part A takes them all and nothing is left for part B."""
    out = build(tmp_path, sources_per_joint={"dip2": 6, "dip3": 6, "dip4": 6, "dip5": 6})
    record = json.loads((out / "PACKAGE.json").read_text())
    key_b = pd.read_csv(out / "KEY_DO_NOT_SHARE" / "key_part_B.csv")
    blank_b = pd.read_csv(out / "REVIEWER" / "ratings_part_B.csv")
    assert len(key_b) == 0 and "pair_id" in key_b.columns and list(blank_b.columns) == V.B_COLUMNS and len(blank_b) == 0
    assert record["part_B"]["pairs"] == 0 and "EMPTY" in record["part_B"]["shortfall"]
    assert record["part_A"]["items"] == 2 * 24 and record["part_A"]["grades_short_of_the_number_asked_for"]   # 6 per grade, 8 asked for
    assert not list((out / "REVIEWER" / "part_B").iterdir())
    pa, pb = made_up_sheets(out, "TEST_SHEET")
    V.main(["analyze", "--package", str(out), "--part-a", str(pa), "--reviewers-note", "a sheet written by the test",
            "--team-review", "--out", str(tmp_path / "a_only.json")])
    result = json.loads((tmp_path / "a_only.json").read_text())
    assert result["part_B"] == {} and "EMPTY" in result["part_B_absent"] and "TEST_SHEET" in result["part_A"]
    with pytest.raises(SystemExit, match="no pair in part B"):
        V.main(["analyze", "--package", str(out), "--part-a", str(pa), "--part-b", str(pb), "--reviewers-note", "x",
                "--out", str(tmp_path / "b.json")])


def test_the_coordinator_note_lies_outside_the_reviewer_folder_and_states_both_limits(tmp_path):
    """Root's review of the built packages (2026-12-03): the blocks of the task show different models on the SAME
    participants, so one reviewer gets one block and the no-repeat guarantee holds within a block only; and "matched on
    grade" compares the recorded grade of a real crop with the REQUESTED grade of an edit, which nobody verified."""
    out = build(tmp_path)
    assert (out / "COORDINATOR.md").exists() and not list((out / "REVIEWER").rglob("COORDINATOR*"))
    note = (out / "COORDINATOR.md").read_text()
    for phrase in ("ONE block", "WITHIN this block", "SAME\nparticipants", "REQUESTED from the model", "recorded in the study",
                   "do not by themselves support a statement that one model is preferred"):
        assert phrase in note, phrase
    record = json.loads((out / "PACKAGE.json").read_text())
    assert record["files_sha256"]["COORDINATOR.md"] == digest(out / "COORDINATOR.md")
    assert "REQUESTED" in record["part_A"]["what_grade_means"] and "recorded grade against requested grade" in record["part_A"]["what_grade_means"]
    assert any("WITHIN this block only" in line for line in record["blinding"]) and "declared design" in record["one_block_per_reviewer"]
    people = pd.concat([pd.read_csv(out / "KEY_DO_NOT_SHARE" / name)["origin_participant"] for name in ("key_part_A.csv", "key_part_B.csv")])
    assert record["participants_in_this_block"] == people.nunique() == len(people) and f"({len(people)} participants)" in note
    # what the reviewer reads: one package only, no grade label, and nothing that tells real from model images
    instructions = (out / "REVIEWER" / "INSTRUCTIONS.md").read_text()
    assert "Please review only this one package" in instructions and "nobody\nhas verified which grade it shows" in instructions
    assert "block" not in instructions.lower() and "requested" not in instructions.replace("requested.", "").lower().replace("was\nrequested", "")
    key = pd.read_csv(out / "KEY_DO_NOT_SHARE" / "key_part_A.csv")
    assert set(key["grade_meaning"]) == {"v00 grade of the real crop", "requested grade of the edit"}
