"""The check of the scoring records (scripts/proposal/pc_scorecheck.py): one opening, a kept fit keeps its predictions
of 2026-11-27, every other fit is scored once after the opening. Made-up records; nothing is scored here."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("pc_scorecheck", ROOT / "scripts" / "proposal" / "pc_scorecheck.py")
C = importlib.util.module_from_spec(spec)
sys.modules["pc_scorecheck"] = C
spec.loader.exec_module(C)

digest = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
ARMS, SEEDS = ["real_os", "prop128_d1"], [42, 43]
KEPT = {"real_os/seed42"}                                   # scored on 2026-11-27


def world(tmp_path: Path, monkeypatch, change=None) -> Path:
    monkeypatch.setattr(C, "TEST_ROWS", 4)
    ev = tmp_path / "evidence" / "run"
    base = ev / "eval" / "vy_eval"
    fits = {}
    for arm in ARMS:
        for seed in SEEDS:
            key = f"{arm}/seed{seed}"
            folder = base / "fits" / arm / f"seed{seed}"
            folder.mkdir(parents=True)
            ids = ["a", "b", "c", "d"] if not (change == "another row order" and key == "prop128_d1/seed43") else ["b", "a", "c", "d"]
            (folder / "test_predictions.csv").write_text("sample_id,kl_grade,pred\n" + "".join(f"{i},0,{seed % 2}\n" for i in ids))
            scored = "2026-11-27T16:00:00-0500" if key in KEPT else "2026-12-03T22:20:00-0500"
            if change == "a fit scored before the opening" and key == "prop128_d1/seed42":
                scored = "2026-12-03T22:00:00-0500"
            model = f"weights-{key}"
            (folder / "test_metrics.json").write_text(json.dumps({"scored_at": scored, "model_sha256": model,
                                                                  "predictions_sha256": digest(folder / "test_predictions.csv")}))
            fits[key] = {"model_sha256": model,
                         "test_predictions": {"sha256": digest(folder / "test_predictions.csv")} if key in KEPT else None}
    if change == "a kept fit holds other predictions":
        folder = base / "fits" / "real_os" / "seed42"
        (folder / "test_predictions.csv").write_text("sample_id,kl_grade,pred\n" + "".join(f"{i},0,1\n" for i in "abcd"))
        metrics = json.loads((folder / "test_metrics.json").read_text()) | {"predictions_sha256": digest(folder / "test_predictions.csv")}
        (folder / "test_metrics.json").write_text(json.dumps(metrics))
    freeze = {"task": "T", "frozen_at": "2026-12-03T22:14:00-0500", "arms": ARMS, "seeds": SEEDS, "fits": fits,
              "fits_that_keep_test_predictions_of_20261127": 1, "fits_to_be_scored_once": 3}
    (ev / "FREEZE.json").write_text(json.dumps(freeze))
    runner = {"frozen_at": "2026-12-03T22:14:30-0500", "plan_sha256": digest(ev / "FREEZE.json"),
              "fits": {k: {"model_sha256": v["model_sha256"]} for k, v in fits.items()}}
    if change == "the runner's freeze points at another plan":
        runner["plan_sha256"] = "0" * 64
    (base / "freeze.json").write_text(json.dumps(runner))
    (base / "dry_run_validation.json").write_text(json.dumps({
        "passed": True, "checked_at": "2026-12-03T22:16:00-0500",
        "fits": {k: {"largest_probability_difference": 1e-6, "predictions_that_differ": 0} for k in fits}}))
    log = [{"opened_at": "2026-12-03T22:17:00-0500", "fits": sorted(fits), "job": "77"}]
    if change == "a second opening":
        log.append({"opened_at": "2026-12-03T22:40:00-0500", "fits": sorted(fits), "job": "78"})
    (base / "test_unlock_log.json").write_text(json.dumps(log))
    (base / "test_done.json").write_text(json.dumps({"scored_at": "2026-12-03T22:25:00-0500", "fits_scored": len(fits),
                                                     "results": {k: {"macro_f1": 0.5} for k in fits}}))
    return ev


def test_one_opening_kept_predictions_and_single_scoring_pass(tmp_path, monkeypatch):
    ev = world(tmp_path, monkeypatch)
    out = tmp_path / "score_check.json"
    assert C.main(["--ev", str(ev), "--out", str(out)]) == 0
    record = json.loads(out.read_text())
    assert record["passed"] and record["openings"] == 1 and record["problems"] == []
    assert record["fits_frozen"] == 4 and record["fits_that_kept_the_predictions_of_20261127"] == 1 and record["fits_scored_once_by_this_task"] == 3
    assert all(record["checks"].values()) and len(record["checks"]) == 12


@pytest.mark.parametrize("change, failing", [
    ("a second opening", "the test split was opened once, for exactly the frozen fits"),
    ("a kept fit holds other predictions", "a fit scored on 2026-11-27 holds exactly those predictions"),
    ("a fit scored before the opening", "every other fit was scored after the one opening"),
    ("another row order", "every prediction file is the recorded one, of the frozen weights, on the same test rows"),
    ("the runner's freeze points at another plan", "the runner's freeze lists the same fits and points at this FREEZE.json"),
])
def test_each_violation_fails_its_own_check(tmp_path, monkeypatch, change, failing):
    ev = world(tmp_path, monkeypatch, change)
    out = tmp_path / "score_check.json"
    assert C.main(["--ev", str(ev), "--out", str(out)]) == 6
    record = json.loads(out.read_text())
    assert not record["passed"] and not record["checks"][failing]
