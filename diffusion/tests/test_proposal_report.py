"""The report writes PENDING only for what is unfinished; planned negative outcomes are NOT SUPPLIED / NOT APPLICABLE."""

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("pc_report", ROOT / "scripts" / "proposal" / "pc_report.py")
P = importlib.util.module_from_spec(spec)
sys.modules["pc_report"] = P
spec.loader.exec_module(P)

SETTING = {"generator": "g128_a05", "strength": 0.45, "agreement": 0.3, "agreement_within_one": 0.7, "assessor_agreement": 0.3,
           "identical_outside_region_share": 1.0, "alignment_share": 0.5, "duplicate_share": 0.0, "median_sharpness_ratio": 0.9,
           "median_ssim_region": 0.8, "passes_every_gate": False, "fails_only_sharpness": False,
           **{f"agreement_to_kl{t}": 0.3 for t in (1, 2, 3, 4)}}
INTEGRITY = {"generators": ["g128_a00", "g128_a05", "g128_a10"], "strengths": [0.3, 0.45, 0.6, 0.75], "sources": 64,
             "distinct_source_participants": 64, "edits_per_setting": 256}


def run_folder(tmp_path: Path, selected, exported=None) -> Path:
    run = tmp_path / "run"
    ev = run / "evidence" / "run"
    (ev / "tune").mkdir(parents=True)
    selection = {"selected": selected, "selected_at": "2026-12-03T21:00:00-0500", "basis": "settings that pass every gate",
                 "margin": 0.05, "best_agreement": 0.3 if selected else None,
                 "near_best": [{"generator": "g128_a05", "strength": 0.45, "agreement": 0.3}] if selected else [],
                 "reading": "no setting passed the gates, not even with the sharpness gate set aside: no 128 px arm is supplied",
                 "settings": [SETTING], "input_integrity": INTEGRITY}
    (ev / "tune" / "selection.json").write_text(json.dumps(selection))
    if exported:
        (ev / "g128_a05" / "export").mkdir(parents=True)
        (ev / "g128_a05" / "export" / "supply_prop.json").write_text(json.dumps({
            "candidates": {"3": 632, "4": 516}, "accepted": {"3": exported[0], "4": exported[1]}, "needed": {"3": 158, "4": 129},
            "exported": {"3": exported[0], "4": exported[1]}, "supplied_in_full": exported == (158, 129),
            "predicates": ["check_a", "check_b"], "passed_per_predicate": {"3": {"check_a": 9, "check_b": 9}, "4": {"check_a": 9, "check_b": 9}}}))
    return run


def render(tmp_path, run):
    out = tmp_path / "report.md"
    P.main(["--run", str(run), "--out", str(out)])
    return out.read_text()


def pending_lines(text: str) -> str:
    status = text[text.index("## Status"):text.index("## Result")]
    return status


def test_without_a_selected_setting_nothing_of_the_128_px_arm_is_called_pending(tmp_path):
    text = render(tmp_path, run_folder(tmp_path, selected=None))
    status = pending_lines(text)
    assert "prop128_d1" not in status and "training pool" not in status and "selected 128 px" not in status
    assert "training memory" not in status                                   # an optional cost figure
    assert "**NOT APPLICABLE.** No setting passed the rule of the tuning" in text
    assert "NOT SUPPLIED (planned outcome" in text and "NOT APPLICABLE: no setting was selected" in text
    assert "Panels and their evaluation (G1 at 180 px (reference))" in status      # that one is really unfinished here
    assert "**Selection (2026-12-03T21:00:00-0500): none.**" in text


def test_a_selected_setting_without_supply_is_reported_as_not_supplied(tmp_path):
    text = render(tmp_path, run_folder(tmp_path, selected={"generator": "g128_a05", "strength": 0.45, "agreement": 0.3,
                                                              "agreement_per_target": {"kl1": 0.3, "kl2": 0.3, "kl3": 0.3, "kl4": 0.3}},
                                       exported=(0, 40)))
    status = pending_lines(text)
    assert "prop128_d1" not in status and "training pool" not in status
    assert "**NOT SUPPLIED.** The pool holds no accepted edit for a requested grade" in text
    assert "Panels and their evaluation (selected 128 px setting)" in status       # the generator is still frozen for panels


def test_before_any_record_exists_everything_is_pending_and_nothing_is_invented(tmp_path):
    run = tmp_path / "empty"
    (run / "evidence" / "run").mkdir(parents=True)
    text = render(tmp_path, run)
    assert "INCOMPLETE" in text and text.count("**PENDING.**") >= 8 and "fits of prop128_d1" in pending_lines(text)
    assert "human ratings (no reviewer is available)" in pending_lines(text) and "Ratings: PENDING" in text


ACCOUNTING = {"final": True, "made_at": "2026-12-03T23:59:00-0500", "not_final_because": "",
              "successful_work": {k: {"jobs": 1, "gpu_hours": 1.0} for k in ("generator", "classifier", "scoring_and_generation", "cpu")},
              "gpu_hours_of_successful_gpu_jobs": 3.0, "cpu_job_wallclock_hours": 0.2, "jobs_that_ended_with_an_error_detail": [],
              "jobs_deleted_before_they_ran_detail": [], "jobs_with_unknown_accounting_detail": []}


def test_the_compute_section_claims_cluster_jobs_for_the_study_only_and_points_at_the_incidents(tmp_path):
    """A training outside a cluster job happened once (toy models of the test suite). The report must not say that all
    model work ran in cluster jobs; it says so for the study and sends the reader to the incident record."""
    run = run_folder(tmp_path, selected=None)
    (run / "evidence" / "job_accounting.json").write_text(json.dumps(ACCOUNTING))
    (run / "INCIDENTS.md").write_text("# Incidents\n\n## 1. Toy models were fitted on a laptop by a test command\n\ntext\n\n"
                                      "## 2. A wrong measurement produced a first selection\n\ntext\n")
    out = tmp_path / "report.md"
    prose = tmp_path / "prose.json"
    prose.write_text(json.dumps({"incidents": "No study image, model or record was touched by incident 1."}))
    P.main(["--run", str(run), "--out", str(out), "--prose", str(prose)])
    text = out.read_text()
    assert "All model work ran" not in text
    assert "Every fit, generation and scoring of the study ran in scheduled cluster jobs" in text and "recorded in section 16" in text
    section = text[text.index("## 16. Incidents and corrections during this task"):]
    assert "records 2 incident(s) and correction(s)" in section
    assert "1. Toy models were fitted on a laptop by a test command" in section and "2. A wrong measurement produced a first selection" in section
    assert "No study image, model or record was touched by incident 1." in section and "docs/proposal_completion/INCIDENTS.md" in section


def test_a_run_without_an_incident_record_says_so(tmp_path):
    text = render(tmp_path, run_folder(tmp_path, selected=None))
    assert "## 16. Incidents and corrections during this task" in text and "no incident is recorded for this run" in text
