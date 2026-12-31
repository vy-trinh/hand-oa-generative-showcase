"""scripts/vy_improve/campaign.py select on made-up files: a cell of the screen from judged candidates. Nothing is fitted."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from hoagen.export import verify_export

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "vy_improve" / "campaign.py"


@pytest.fixture(scope="module")
def K():
    spec = importlib.util.spec_from_file_location("campaign_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def judged_candidates(K, monkeypatch, root: Path, accept_every: int = 2, held_out_source: bool = False):
    """A generator folder with 400 + 400 judged `adj` candidates and an evaluation folder with a manifest."""
    gen, evaluation = root / "g1", root / "eval"
    images = gen / "export" / "cand_adj" / "images"
    images.mkdir(parents=True)
    evaluation.mkdir()
    rng = np.random.default_rng(1)
    pids = np.arange(1000, 1400)
    manifest = pd.DataFrame({"file": [f"{p}_dip2.png" for p in pids], "pid": pids,
                             "split": ["train"] * 380 + ["val"] * 10 + ["test"] * 10,
                             "kl_v00": [2] * 200 + [3] * 180 + [2] * 20, "file_sha256": [f"h{p}" for p in pids]})
    manifest.to_csv(evaluation / "manifest.csv", index=False)
    monkeypatch.setattr(K, "MANIFEST_SHA256", sha(evaluation / "manifest.csv"))
    rows = []
    for index in range(800):
        target = 3 if index < 400 else 4
        source = manifest.iloc[index % 200] if target == 3 else manifest.iloc[200 + index % 180]
        if held_out_source and index == 5:
            source = manifest.iloc[385]                                  # a validation participant
        path = images / f"{Path(source['file']).stem}_to_kl{target}_p{index:05d}.png"
        Image.fromarray(rng.integers(0, 255, (8, 8), dtype=np.uint8)).save(path)
        rows.append({"image_path": str(path.resolve()), "target_kl": target, "source_split": "train", "kind": "synthetic",
                     "sample_id": path.stem, "source_file": source["file"], "source_patient_id": int(source["pid"]),
                     "source_kl": int(source["kl_v00"]), "seed": 5000 + index, "pool_index": index, "file_sha256": sha(path),
                     "pixel_sha256": "x", "source_file_sha256": source["file_sha256"], "sharpness_ratio": 1.0})
    table = pd.DataFrame(rows)
    folder = gen / "export" / "cand_adj"
    table.to_csv(folder / "synthetic_manifest.csv", index=False, lineterminator="\n")
    record = {"name": "cand_adj", "kind": "synthetic", "acceptance": "classifier_free", "rows": 800,
              "rows_per_grade": {"3": 400, "4": 400}, "csv_sha256": sha(folder / "synthetic_manifest.csv"),
              "manifest_sha256": K.MANIFEST_SHA256, "preprocessing": {"image_size": 180},
              "image_format": "8-bit grayscale PNG, 180 x 180 pixels", "intensity": "raw", "edit_settings": {"strength": 0.45},
              "thresholds": {"sharpness_ratio": [0.5, 2.0]}, "generator_checkpoint_sha256": "g"}
    (folder / "export.json").write_text(json.dumps(record))
    accepts = np.arange(800) % accept_every == 0
    judge = table[["sample_id", "pool_index", "target_kl", "source_kl", "source_file", "source_patient_id", "seed", "file_sha256"]].copy()
    judge["judge_grade"] = np.where(accepts, table["target_kl"], 2)
    judge["judge_accepts"] = accepts
    for g in range(5):
        judge[f"judge_p{g}"] = 0.2
    judge["assessor_grade"] = table["target_kl"]
    (gen / "judge").mkdir()
    judge.to_csv(gen / "judge" / "cand_adj.csv", index=False, lineterminator="\n")
    (gen / "judge" / "cand_adj.json").write_text(json.dumps({
        "candidates_csv_sha256": record["csv_sha256"], "csv_sha256": sha(gen / "judge" / "cand_adj.csv"),
        "judge": {"arm": "real_os", "seeds": [42, 43]}, "checkpoints_sha256": {"real_os/seed42": "a"}}))
    return gen, evaluation, table, judge


def test_a_cell_is_the_first_judge_accepted_edits_per_grade_in_pool_order(K, monkeypatch, tmp_path):
    gen, evaluation, _, judge = judged_candidates(K, monkeypatch, tmp_path)
    assert K.main(["select", "--gen-dir", str(gen), "--eval-dir", str(evaluation), "--generator", "g1", "--family", "adj",
                   "--dose", "d1"]) == 0
    out = evaluation / "export" / "g1_adj_d1"
    picked, record = pd.read_csv(out / "synthetic_manifest.csv"), json.loads((out / "export.json").read_text())
    assert list(picked.columns[:3]) == ["image_path", "target_kl", "source_split"]
    assert picked["target_kl"].value_counts().to_dict() == {3: 158, 4: 129} and record["rows_per_grade"] == {"3": 158, "4": 129}
    accepted = judge[judge["judge_accepts"]]
    expected = [*accepted[accepted["target_kl"] == 3]["pool_index"][:158], *accepted[accepted["target_kl"] == 4]["pool_index"][:129]]
    assert list(picked["pool_index"]) == expected
    assert record["rows_by_transition"] == {"KL2->KL3": 158, "KL3->KL4": 129} and record["kind"] == "synthetic"
    assert record["csv_sha256"] == sha(out / "synthetic_manifest.csv") and record["judge_accepted_among_candidates"] == {"3": 200, "4": 200}
    checked = verify_export(out)                                           # what the fit job runs before it trains
    assert checked["rows"] == 287 and checked["files_checked"] == 287 and checked["manifest_sha256"] == K.MANIFEST_SHA256
    with pytest.raises(FileExistsError):                                   # a cell is written once
        K.select_cell(gen, evaluation, "g1", "adj", "d1")


def test_a_dose_the_judge_does_not_supply_is_not_written(K, monkeypatch, tmp_path):
    gen, evaluation, _, _ = judged_candidates(K, monkeypatch, tmp_path, accept_every=2)     # 200 accepted per grade
    assert K.main(["select", "--gen-dir", str(gen), "--eval-dir", str(evaluation), "--generator", "g1", "--family", "adj",
                   "--dose", "d3"]) == K.SUPPLY_EXIT_CODE
    assert not (evaluation / "export").exists()


def test_a_candidate_from_a_held_out_participant_or_another_family_is_refused(K, monkeypatch, tmp_path):
    gen, evaluation, _, _ = judged_candidates(K, monkeypatch, tmp_path / "a", held_out_source=True)
    with pytest.raises(RuntimeError, match="train crop"):
        K.select_cell(gen, evaluation, "g1", "adj", "d1")
    gen, evaluation, _, _ = judged_candidates(K, monkeypatch, tmp_path / "b")
    (gen / "export" / "cand_far").mkdir()
    for name in ("synthetic_manifest.csv", "export.json"):
        (gen / "export" / "cand_far" / name).write_bytes((gen / "export" / "cand_adj" / name).read_bytes())
    for name in ("cand_adj.csv", "cand_adj.json"):
        (gen / "judge" / name.replace("adj", "far")).write_bytes((gen / "judge" / name).read_bytes())
    with pytest.raises(RuntimeError, match="outside the family"):          # KL 2 -> 3 is not a `far` transition
        K.select_cell(gen, evaluation, "g1", "far", "d1")
