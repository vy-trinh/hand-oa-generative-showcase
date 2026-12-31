"""Site strings are replaced by placeholders in committed files, reversibly, and configurations stay usable."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from hoagen.config import load_config

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("normalize_paths", ROOT / "scripts" / "proposal" / "workflow" / "normalize_paths.py")
N = importlib.util.module_from_spec(spec)
sys.modules["normalize_paths"] = N
spec.loader.exec_module(N)
ACTUAL, LOGIN = "/cluster/students/someaccount/hoa", "someaccount@login.example.edu"
REPLACE = [f"{ACTUAL}=${{HOA_BASE}}", f"{LOGIN}=${{HOA_REMOTE}}"]


def repo(tmp_path: Path) -> Path:
    root = tmp_path / "diffusion"
    (root / "configs").mkdir(parents=True)
    (root / "docs" / "proposal_completion").mkdir(parents=True)
    (root / "configs" / "a.yaml").write_text(f"run_dir: {ACTUAL}/runs/x\ndata:\n  sheet: {ACTUAL}/data/labels/hand.xlsx\n")
    (root / "docs" / "report.md").write_text(f"Jobs ran under `{ACTUAL}/runs/x` (login {LOGIN}).\nUnrelated line.\n")
    (root / "docs" / "clean.md").write_text("nothing to replace\n")
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    return root


def test_apply_replaces_only_the_site_strings_and_check_restores_every_file(tmp_path):
    root = repo(tmp_path)
    before = {p: (root / p).read_bytes() for p in ("configs/a.yaml", "docs/report.md", "docs/clean.md")}
    assert N.main(["apply", "--root", str(root), "--replace", *REPLACE[:1], "--replace", REPLACE[1], "--forbid", "someaccount"]) == 0
    record = json.loads((root / "docs" / "proposal_completion" / "NORMALIZATION.json").read_text())
    assert set(record["files"]) == {"configs/a.yaml", "docs/report.md"} and "someaccount" not in json.dumps(record)
    assert record["files"]["docs/report.md"]["replacements"] == 2
    assert (root / "docs" / "report.md").read_text() == "Jobs ran under `${HOA_BASE}/runs/x` (login ${HOA_REMOTE}).\nUnrelated line.\n"
    assert (root / "docs" / "clean.md").read_bytes() == before["docs/clean.md"]
    assert N.main(["check", "--root", str(root), "--replace", REPLACE[0], "--replace", REPLACE[1]]) == 0
    assert N.main(["check", "--root", str(root), "--replace", "/another/base=${HOA_BASE}", "--replace", REPLACE[1]]) == 1
    (root / "configs" / "a.yaml").write_text((root / "configs" / "a.yaml").read_text() + "seed: 1\n")       # edited after the fact
    assert N.main(["check", "--root", str(root), "--replace", REPLACE[0], "--replace", REPLACE[1]]) == 1


def test_a_forbidden_text_that_is_left_stops_the_normalisation(tmp_path):
    root = repo(tmp_path)
    (root / "docs" / "other.md").write_text("contact someaccount directly\n")
    with pytest.raises(SystemExit, match="still present"):
        N.main(["apply", "--root", str(root), "--replace", REPLACE[0], "--forbid", "someaccount"])


def test_a_configuration_with_a_placeholder_works_with_the_variable_or_with_an_override(tmp_path, monkeypatch):
    cfg_file = tmp_path / "c.yaml"
    cfg_file.write_text("run_dir: ${HOA_BASE}/runs/x\ndata:\n  sheet: ${HOA_BASE}/data/labels/hand.xlsx\n  image_dir: ${HOA_BASE}/data/raw/Finger Joints\n")
    monkeypatch.delenv("HOA_BASE", raising=False)
    with pytest.raises(ValueError, match="environment variable"):
        load_config(cfg_file)
    monkeypatch.setenv("HOA_BASE", "/site/hoa")
    cfg = load_config(cfg_file)
    assert str(cfg.run_dir) == "/site/hoa/runs/x" and str(cfg.data.image_dir) == "/site/hoa/data/raw/Finger Joints"
    monkeypatch.delenv("HOA_BASE")
    cfg = load_config(cfg_file, ["run_dir=/r", "data.sheet=/s.xlsx", "data.image_dir=/i"])      # as every job script does
    assert (str(cfg.run_dir), str(cfg.data.sheet), str(cfg.data.image_dir)) == ("/r", "/s.xlsx", "/i")
