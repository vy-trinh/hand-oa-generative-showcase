"""Reported table arithmetic and provenance checks; no model is fitted or loaded."""

import copy
import importlib.util
import json
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("report_test_table", ROOT / "scripts/proposal/report_test_table.py")
T = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(T)


def test_committed_table_matches_computed_values():
    result = T.build()
    published = ROOT / "docs/proposal_completion"
    assert T.markdown(result) == (published / "TEST_TABLE.md").read_text()
    assert result == json.loads((published / "test_table.json").read_text())
    assert len(result["results"]) == 5
    assert "QWK" not in T.markdown(result)
    assert "ctl_sev" not in [r["arm"] for r in result["results"]]
    assert [f"{r['macro_f1']:.4f}" for r in result["results"]] == [
        "0.5812", "0.6302", "0.6158", "0.6093", "0.6215"]


def test_f1_uses_both_false_positives_and_false_negatives():
    cm = [[8, 2, 0, 0, 0], [1, 3, 1, 0, 0], [0, 2, 6, 0, 0],
          [0, 0, 1, 1, 0], [0, 0, 0, 0, 0]]
    assert T.metrics(cm)["f1"] == pytest.approx([16/19, 6/12, 12/16, 2/3, 0])
    with pytest.raises(ValueError, match="nonnegative"):
        T.metrics([[-1] * 5 for _ in range(5)])


def copy_records(tmp_path):
    dest = tmp_path / "records"
    dest.mkdir()
    for name in ("tables.json", "FREEZE.json"):
        shutil.copy(T.RECORDS / name, dest / name)
    shutil.copy(T.RECORDS.parent / "NORMALIZATION.json", tmp_path / "NORMALIZATION.json")
    return dest


def test_rejects_inconsistent_metric_and_missing_seed(tmp_path):
    dest = copy_records(tmp_path)
    original = json.loads((dest / "tables.json").read_text())
    for corrupt in ("metric", "seed"):
        data = copy.deepcopy(original)
        arm = data["splits"]["test"]["arms"]["real_os"]
        if corrupt == "metric":
            arm["mean"]["f1"][3] += 0.1
        else:
            del arm["per_seed"]["47"]
        (dest / "tables.json").write_text(json.dumps(data))
        with pytest.raises(ValueError):
            T.build(dest)


def test_rejects_modified_freeze(tmp_path):
    dest = copy_records(tmp_path)
    with (dest / "FREEZE.json").open("a") as handle:
        handle.write("\n")
    with pytest.raises(ValueError, match="hash mismatch"):
        T.build(dest)


def test_private_prediction_audit_without_g1_and_rejects_changed_rows(tmp_path):
    # Made-up predictions: no study images or private participant rows in this test.
    payload = "sample_id,patient_id,kl_grade,pred\na,p,0,0\nb,p,1,2\n"
    cm = [[0] * 5 for _ in range(5)]
    cm[0][0], cm[1][2] = 1, 1
    data = {"rows": 2, "participants": 1, "arms": {}}
    freeze = {"fits": {}}
    for arm in T.ARMS:
        data["arms"][arm] = {"per_seed": {}}
        for seed in T.SEEDS:
            key = f"{arm}/seed{seed}"
            folder = tmp_path / key
            folder.mkdir(parents=True)
            (folder / "test_predictions.csv").write_text(payload)
            record = {"predictions_sha256": T.sha(folder / "test_predictions.csv"),
                      "model_sha256": "fixture", "metrics": T.metrics(cm)}
            (folder / "test_metrics.json").write_text(json.dumps(record))
            freeze["fits"][key] = {"model_sha256": "fixture"}
            data["arms"][arm]["per_seed"][str(seed)] = {"confusion_matrix": cm}
    assert len(T.audit_predictions(tmp_path, freeze, data)) == 30
    path = tmp_path / "rt_d1/seed47/test_predictions.csv"
    path.write_text(payload.replace("b,p,1,2", "b,p,1,1"))
    with pytest.raises(ValueError, match="prediction hash mismatch"):
        T.audit_predictions(tmp_path, freeze, data)
