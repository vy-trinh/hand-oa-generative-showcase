"""Aggregate records are published beside the report only after a scan (scripts/proposal/workflow/sync_docs.py):
a record that names a crop file or holds a per-image field is refused. Made-up files only."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("sync_docs", ROOT / "scripts" / "proposal" / "workflow" / "sync_docs.py")
S = importlib.util.module_from_spec(spec)
sys.modules["sync_docs"] = S
spec.loader.exec_module(S)

# Seven digits that look like a participant id of the study but lie below the range of its ids, so they are nobody's id.
# Built from parts: no file of the repository holds an id-like literal, and a scan of the repository finds none here.
FAKE_ID = "9" + "0" * 6
HASH = FAKE_ID[:1] + "123456a" + "0" * 56                     # a hash may hold seven digits after a 9: that is no crop name


def run_folder(tmp_path: Path) -> Path:
    run = tmp_path / "run"
    (run / "evidence" / "tables").mkdir(parents=True)
    (run / "evidence" / "tables" / "tables.json").write_text(json.dumps({"splits": {"test": {"rows": 1897}}, "freeze_sha256": HASH,
                                                                         "tiny": -1.0173068719754319e-05}))
    (run / "evidence" / "run" / "g128_a05" / "export").mkdir(parents=True)
    (run / "evidence" / "run" / "g128_a05" / "export" / "supply_prop.json").write_text(json.dumps({"exported": {"3": 158, "4": 129}}))
    (run / "evidence" / "run" / "FREEZE.json").write_text(json.dumps({"fits": {"real_os/seed42": {"model_sha256": HASH}}}))
    return run


def test_aggregate_records_that_exist_are_copied_and_hashes_are_no_crop_names(tmp_path):
    run, docs = run_folder(tmp_path), tmp_path / "docs"
    copied = S.publish_results(run, docs)
    assert set(copied) == {"tables.json", "FREEZE.json", "supply_prop.json"}             # the others do not exist here and are skipped
    assert (docs / "records" / "FREEZE.json").read_bytes() == (run / "evidence" / "run" / "FREEZE.json").read_bytes()
    assert copied["tables.json"] == S.sha(docs / "records" / "tables.json")


@pytest.mark.parametrize("content", [
    {"source_files_sha256": {FAKE_ID + "_dip" + "2": "abc"}},   # a crop name
    {"rows": [{"pid": 1, "pred": 2}]},                         # a per-participant field
    {"items": [{"image_path": "/x/y.png"}]},                   # a per-image field
    {"note": "see " + FAKE_ID + "_L"},                            # an id before an underscore
    {"stems": ["x_dip" + "3"]},                                  # the joint suffix of a crop file
])
def test_a_record_with_crop_names_or_per_image_fields_is_refused_and_is_not_written(tmp_path, content):
    run, docs = run_folder(tmp_path), tmp_path / "docs"
    (run / "evidence" / "run" / "FREEZE.json").write_text(json.dumps(content))
    with pytest.raises(SystemExit, match="is not published"):
        S.publish_results(run, docs)
    assert not (docs / "records" / "FREEZE.json").exists()


def test_two_supply_records_are_refused(tmp_path):
    run = run_folder(tmp_path)
    (run / "evidence" / "run" / "g128_a00" / "export").mkdir(parents=True)
    (run / "evidence" / "run" / "g128_a00" / "export" / "supply_prop.json").write_text("{}")
    with pytest.raises(SystemExit, match="one supply record was expected"):
        S.publish_results(run, tmp_path / "docs")


def test_the_list_holds_no_per_image_file():
    names = [source for source, _ in S.RESULTS] + [pattern for pattern, _ in S.RESULT_GLOBS]
    assert not [n for n in names if n.endswith(".csv") or "predictions" in n or "items" in n or "review_package" in n or "manifest" in n]


def test_the_manifest_holds_hashes_as_run_for_files_committed_with_placeholders(tmp_path, monkeypatch):
    """A configuration that is committed with a placeholder has other bytes than the file a job read. The manifest
    records the hash as run (from NORMALIZATION.json), whether it is written before or after the normalisation."""
    root = tmp_path / "diffusion"
    docs = root / "docs" / "proposal_completion"
    docs.mkdir(parents=True)
    (root / "configs" / "proposal").mkdir(parents=True)
    placeholder, plain = root / "configs" / "proposal" / "g.yaml", root / "configs" / "proposal" / "h.yaml"
    placeholder.write_text("run_dir: ${HOA_BASE}/x\n")
    plain.write_text("x: 1\n")
    as_run = "a" * 64
    (docs / "NORMALIZATION.json").write_text(json.dumps({"files": {"configs/proposal/g.yaml": {
        "sha256_as_run": as_run, "sha256_committed": S.sha(placeholder), "replacements": 1}}}))
    run = tmp_path / "run"
    run.mkdir()
    (run / "RUN_PLAN.md").write_text("plan\n")
    (run / "INVENTORY.md").write_text("inventory\n")
    monkeypatch.setattr(S, "ROOT", root)
    monkeypatch.setattr(S, "DOCS", docs)
    assert S.main(["--run", str(run)]) == 0
    manifest = json.loads((docs / "MANIFEST.json").read_text())
    assert manifest["configurations"]["configs/proposal/g.yaml"] == as_run
    assert manifest["configurations"]["configs/proposal/h.yaml"] == S.sha(plain)
    assert "INVENTORY.md" not in manifest["plan_and_records"] and not (docs / "INVENTORY.md").exists()      # inventory.py writes that copy itself
    placeholder.write_text("run_dir: ${HOA_BASE}/y\n")                       # changed after its normalisation: hashed as it stands
    assert S.main(["--run", str(run)]) == 0
    assert json.loads((docs / "MANIFEST.json").read_text())["configurations"]["configs/proposal/g.yaml"] == S.sha(placeholder)


def test_the_published_folder_is_not_one_that_git_ignores():
    """`results/` is ignored by diffusion/.gitignore; records published under that name would never be committed."""
    ignored = [line.strip().rstrip("/") for line in (ROOT / ".gitignore").read_text().splitlines() if line.strip() and not line.startswith("#")]
    target = S.publish_results.__code__.co_consts
    assert "records" in target and "results" not in [c for c in target if isinstance(c, str) and "/" not in c and " " not in c]
    assert "records" not in ignored and "results" in ignored
