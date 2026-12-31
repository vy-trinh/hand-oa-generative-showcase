"""The audit of the 128 px arm's export from its records (scripts/proposal/pc_supply_audit.py). Made-up tables only.

It must count source reuse as it is (a crop drawn for both requested grades), keep the two acceptance counters apart
(the four predicates that the export used; the older column that also asks a proxy classifier), and stop when two
records disagree."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("pc_supply_audit", ROOT / "scripts" / "proposal" / "pc_supply_audit.py")
S = importlib.util.module_from_spec(spec)
sys.modules["pc_supply_audit"] = S
spec.loader.exec_module(S)

PREDICATES = ["check_identical_outside_region", "check_shift_within_limit", "check_nearer_to_own_source", "check_sharpness_in_range"]
digest = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()


def world(tmp_path: Path, per_grade=(3, 2), strength=0.3, pick=None, change=None):
    """Six candidates per requested grade. Crop c0 and c1 are drawn for both grades. Candidate 1 of each grade fails
    the shift predicate; the proxy reads the requested grade only for candidates 0 and 4 of each grade."""
    rows = []
    for g_index, grade in enumerate((3, 4)):
        for k in range(6):
            index = 6 * g_index + k
            source = f"c{k}.png" if k < 2 else f"g{grade}_c{k}.png"
            rows.append({"index": index, "source_file": source, "source_grade": 0, "target_grade": grade, "seed": 100 + index,
                         "check_proxy_agrees": k in (0, 4), "check_source_not_already_target": True, "check_outside_band_kept": True,
                         "check_nearer_to_own_source": True, "check_sharpness_in_range": True,
                         "check_identical_outside_region": True, "check_shift_within_limit": k != 1,
                         "proxy_grade": grade if k in (0, 4) else 2, "proxy_grade_of_source": 0 if k else 1})
    checks = pd.DataFrame(rows)
    checks["accepted"] = checks[S.LEGACY_CHECKS].all(axis=1)
    if change == "a candidate that fails a predicate is exported":
        pick = {3: [0, 1, 2], 4: [6, 8]}
    four = checks[PREDICATES].all(axis=1)
    pool = tmp_path / "pool"; pool.mkdir()
    checks.to_csv(pool / "checks.csv", index=False)
    export = tmp_path / "export" / "prop128_d1"; export.mkdir(parents=True)
    chosen = []
    for grade, n in zip((3, 4), per_grade):
        passing = checks[(checks["target_grade"] == grade) & four]["index"].tolist()
        chosen += (pick or {}).get(grade, passing[:n])
    picked = checks.set_index("index").loc[chosen].reset_index()
    manifest = pd.DataFrame({"image_path": [f"/x/{i}.png" for i in picked["index"]], "target_kl": picked["target_grade"], "source_split": "train",
                             "kind": "synthetic", "sample_id": [f"s{i}" for i in picked["index"]], "source_file": picked["source_file"],
                             "source_patient_id": [900 if f in ("c0.png", "g3_c2.png") else 1000 + i for i, f in zip(picked["index"], picked["source_file"])],
                             "source_kl": 0, "seed": picked["seed"], "pool_index": picked["index"]})
    manifest.to_csv(export / "synthetic_manifest.csv", index=False)
    legacy = {str(g): int(checks[(checks["target_grade"] == g)]["accepted"].sum()) for g in (3, 4)}
    record = {"name": "prop128_d1", "acceptance": "proposal", "checks_required": PREDICATES, "csv_sha256": digest(export / "synthetic_manifest.csv"),
              "rows_per_grade": {str(g): int((manifest["target_kl"] == g).sum()) for g in (3, 4)},
              "pool": {"accepted": sum(legacy.values()), "checks_sha256": digest(pool / "checks.csv"),
                       "by_requested_grade": {g: {"accepted": n, "candidates": 6} for g, n in legacy.items()}},
              "rows_the_proxy_agrees_with": int(picked["check_proxy_agrees"].sum()), "screened_by_the_proxy_classifier": False,
              "distinct_source_participants": int(manifest["source_patient_id"].nunique()),
              "proxy_classifier": {"validation_macro_f1": 0.6, "validation_recall_per_grade": [0.9, 0.3, 0.7, 0.4, 0.8]},
              "edit_settings": {"strength": 0.3, "guidance": 3.0, "steps": 40}, "settings_source": "configuration defaults (not tuned)",
              "generator_checkpoint_sha256": "abc"}
    if change == "the older counter of the record is another number":
        record["pool"]["by_requested_grade"]["3"]["accepted"] += 1
    (export / "export.json").write_text(json.dumps(record))
    supply = tmp_path / "supply_prop.json"
    supply.write_text(json.dumps({"predicates": PREDICATES, "accepted": {str(g): int((four & (checks["target_grade"] == g)).sum()) for g in (3, 4)},
                                  "exported": record["rows_per_grade"]}))
    selection = tmp_path / "selection.json"
    selection.write_text(json.dumps({"selected": {"generator": "g128_a05", "strength": strength}}))
    tuned = tmp_path / "record.json"
    tuned.write_text(json.dumps({"generator": {"checkpoint_sha256": "abc", "run_dir": "/somewhere/g128_a05"}}))
    return pool / "checks.csv", export, supply, selection, tuned


def test_the_audit_counts_reuse_keeps_the_two_counters_apart_and_confirms_the_first_passing_rows(tmp_path):
    result = S.audit(*world(tmp_path))
    sources = result["sources"]
    # KL 3 takes candidates 0, 2, 3 (candidate 1 fails the shift predicate); KL 4 takes 6 and 8
    assert sources["rows"] == 5 and sources["rows_per_requested_grade"] == {"3": 3, "4": 2}
    assert sources["distinct_source_crops"] == 4 and sources["source_crops_with_rows_for_more_than_one_requested_grade"] == 1    # c0, for both grades
    assert sources["their_requested_grades"] == ["3+4"] and sources["each_pair_of_source_crop_and_requested_grade_occurs_once"]
    assert sources["distinct_source_participants"] == 3 and sources["participants_with_more_than_one_source_crop"] == 1
    assert sources["most_rows_from_one_participant"] == 3                           # participant 900: c0 twice and g3_c2
    assert sources["distinct_source_crops_among_all_candidates"] == 10 and sources["candidate_source_crops_drawn_for_more_than_one_requested_grade"] == 2
    three = result["by_requested_grade"]["3"]
    assert three["candidates"] == 6 and three["pass_the_four_predicates"] == 5 and three["passed_per_predicate"]["check_shift_within_limit"] == 5
    assert three["older_column_accepted"] == 2 and three["proxy_reads_the_requested_grade_among_candidates"] == 2
    assert three["proxy_reads_the_requested_grade_among_exported"] == 1             # candidate 0 only
    assert three["proxy_grades_of_the_exported_rows_kl0_to_kl4"] == [0, 0, 2, 1, 0]   # candidates 0, 2, 3: grades 3, 2, 2
    assert three["proxy_grades_of_their_unedited_sources_kl0_to_kl4"] == [2, 1, 0, 0, 0]
    assert result["older_counter"]["value"] == 4 and "nothing about this export" in result["older_counter"]["what_it_decided"]
    assert result["proxy_classifier"]["exported_rows_it_reads_as_requested"] == 2 and result["proxy_classifier"]["of"] == 5
    assert all(v["equal_to_the_first_passing_rows_in_pool_order"] for v in result["first_passing_rows"].values())
    assert result["settings_source"]["as_export_json_says"] == "configuration defaults (not tuned)"
    assert result["settings_source"]["export_strength_equals_the_selected_strength"] and result["settings_source"]["selected_strength"] == 0.3


@pytest.mark.parametrize("change, message", [
    ("a later passing row is exported instead of an earlier one", "not the first passing rows"),
    ("a candidate that fails a predicate is exported", "not the first passing rows"),
    ("the older counter of the record is another number", "older counter of export.json"),
    ("another strength than the selected one", "not made with the generator and the strength"),
])
def test_records_that_disagree_stop_the_command(tmp_path, change, message):
    if change == "a later passing row is exported instead of an earlier one":
        args = world(tmp_path, pick={3: [0, 2, 4], 4: [6, 8]})
    elif change == "another strength than the selected one":
        args = world(tmp_path, strength=0.45)
    else:
        args = world(tmp_path, change=change)
    with pytest.raises(SystemExit, match=message):
        S.audit(*args)


def test_the_command_writes_its_record(tmp_path):
    checks, export, supply, selection, tuned = world(tmp_path)
    out = tmp_path / "audit.json"
    assert S.main(["--checks", str(checks), "--export", str(export), "--supply", str(supply), "--selection", str(selection),
                   "--tune-record", str(tuned), "--out", str(out)]) == 0
    assert json.loads(out.read_text())["acceptance_used"] == "proposal"
