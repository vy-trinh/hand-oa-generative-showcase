"""Local path lists for the review package (scripts/proposal/workflow/localize_items.py). Made-up files only."""

import hashlib
import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("localize_items", ROOT / "scripts" / "proposal" / "workflow" / "localize_items.py")
L = importlib.util.module_from_spec(spec)
sys.modules["localize_items"] = L
spec.loader.exec_module(L)

REMOTE = "/cluster/project/task"


def world(tmp_path: Path, with_sources=True):
    local = tmp_path / "evidence" / "run"
    folder = local / "panels" / "selected_128"
    (folder / "edits").mkdir(parents=True)
    (folder / "sources").mkdir()
    rows = []
    for k in range(3):
        edit, source = folder / "edits" / f"e{k}.png", folder / "sources" / f"s{k}.png"
        edit.write_bytes(f"edit {k}".encode()); source.write_bytes(f"source {k}".encode())
        row = {"item_id": f"e{k}", "target_grade": 1 + k, "image_path": f"{REMOTE}/panels/selected_128/edits/e{k}.png",
               "file_sha256": hashlib.sha256(edit.read_bytes()).hexdigest()}
        if with_sources:
            row["source_image_path"] = f"{REMOTE}/panels/selected_128/sources/s{k}.png"
        rows.append(row)
    items = folder / "items.csv"
    pd.DataFrame(rows).to_csv(items, index=False)
    return local, items


def test_paths_are_mapped_files_are_checked_and_nothing_else_changes(tmp_path):
    local, items = world(tmp_path)
    before = items.read_bytes()
    record = L.localize(items, REMOTE, local)
    assert items.read_bytes() == before                                        # the collected list is only read
    out = pd.read_csv(items.with_name("items.local.csv"))
    original = pd.read_csv(items)
    assert list(out.columns) == list(original.columns) and list(out["item_id"]) == list(original["item_id"])
    assert list(out["file_sha256"]) == list(original["file_sha256"]) and list(out["target_grade"]) == [1, 2, 3]
    for column in ("image_path", "source_image_path"):
        assert all(Path(p).is_file() and str(local.resolve()) in p for p in out[column])
    assert record["rows"] == 3 and record["columns"]["image_path"] == {"files": 3, "sha256_checked_against": "file_sha256"}
    assert record["columns"]["source_image_path"]["sha256_checked_against"] is None
    assert L.main(["--items", str(items), "--remote-top", REMOTE + "/", "--local-top", str(local)]) == 0   # a trailing slash is the same folder


def test_a_list_without_source_paths_is_mapped_too(tmp_path):
    local, items = world(tmp_path, with_sources=False)
    assert set(L.localize(items, REMOTE, local)["columns"]) == {"image_path"}


@pytest.mark.parametrize("case, message", [
    ("changed copy", "is not the file the list recorded"),
    ("missing copy", "does not exist"),
    ("path outside the task folder", "is not below"),
    ("no image_path column", "has no image_path column"),
])
def test_a_wrong_copy_or_list_is_refused_and_no_local_list_is_written(tmp_path, case, message):
    local, items = world(tmp_path)
    if case == "changed copy":
        (local / "panels" / "selected_128" / "edits" / "e1.png").write_bytes(b"another file")
    elif case == "missing copy":
        (local / "panels" / "selected_128" / "sources" / "s2.png").unlink()
    elif case == "path outside the task folder":
        table = pd.read_csv(items); table.loc[0, "image_path"] = "/elsewhere/e0.png"; table.to_csv(items, index=False)
    else:
        pd.read_csv(items).drop(columns=["image_path"]).to_csv(items, index=False)
    with pytest.raises(SystemExit, match=message):
        L.localize(items, REMOTE, local)
    assert not items.with_name("items.local.csv").exists()
