"""The pixel-path check of the 128 px arm and its resolution control (scripts/proposal/pc_pixelpath.py).

Made-up exports and configurations only; nothing is fitted or generated. The regression of 2026-12-03: the check
once compared a configuration file as written (defaults unstated) with a resolved one and so could not pass."""

import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("pc_pixelpath", ROOT / "scripts" / "proposal" / "pc_pixelpath.py")
P = importlib.util.module_from_spec(spec)
sys.modules["pc_pixelpath"] = P
spec.loader.exec_module(P)

RESOLVED = {"data": {"sheet": "/somewhere/hand.xlsx", "image_dir": "/somewhere/images", "joints": ["dip2"], "image_size": 128,
                     "intensity": "none", "intensity_percentiles": [1.0, 99.0], "background_max": 2}}
AS_WRITTEN = {"data": {"sheet": "/somewhere/hand.xlsx", "image_dir": "/somewhere/images", "joints": ["dip2"], "image_size": 128,
                       "intensity": "none"}}                        # what a configuration file states; defaults are absent


def export(eval_dir: Path, name: str, size=128, mode="L", per_grade=None, manifest="m1", preprocessing=None) -> None:
    folder = eval_dir / "export" / name
    (folder / "images").mkdir(parents=True)
    paths = []
    for k in range(3):
        pixels = np.full((size, size), 40 + k, dtype=np.uint8)
        image = Image.fromarray(pixels) if mode == "L" else Image.fromarray(np.stack([pixels] * 3, axis=-1))
        image.save(folder / "images" / f"{name}_{k}.png")
        paths.append(str(folder / "images" / f"{name}_{k}.png"))
    pd.DataFrame({"image_path": paths, "target_kl": [3, 3, 4]}).to_csv(folder / "synthetic_manifest.csv", index=False)
    (folder / "export.json").write_text(json.dumps({
        "image_format": f"8-bit grayscale PNG, {size} x {size} pixels", "intensity": "raw grey levels",
        "preprocessing": preprocessing or {k: RESOLVED["data"][k] for k in P.PREPARATION_KEYS},
        "manifest_sha256": manifest, "rows_per_grade": per_grade or {"3": 2, "4": 1}}))


def configs(tmp_path: Path, new=RESOLVED, old=RESOLVED):
    a, b = tmp_path / "generator.resolved.yaml", tmp_path / "control.resolved.yaml"
    a.write_text(yaml.safe_dump(new)); b.write_text(yaml.safe_dump(old))
    return a, b


def test_two_exports_of_the_same_kind_from_the_same_preparation_pass(tmp_path):
    eval_dir = tmp_path / "eval"
    export(eval_dir, "prop128_d1"); export(eval_dir, "rt_d1")
    a, b = configs(tmp_path)
    assert P.main(["--eval", str(eval_dir), "--control", "rt_d1", "--generator-config", str(a), "--control-config", str(b)]) == 0
    record = json.loads((eval_dir / "checks" / "pixel_path.json").read_text())
    assert record["passed"] and all(record["checks"].values()) and len(record["checks"]) == 6
    assert record["resolution_control"] == "rt_d1" and record["prop128_d1"]["files"] == 3
    assert record["preparation_in_the_generator_run"] == record["preparation_in_the_run_that_wrote_the_control"]


def test_a_configuration_file_as_written_is_refused_instead_of_being_compared(tmp_path):
    """The defect: defaults that a written file leaves unstated compared unequal with the resolved values."""
    eval_dir = tmp_path / "eval"
    export(eval_dir, "prop128_d1"); export(eval_dir, "rt_d1")
    a, b = configs(tmp_path, new=AS_WRITTEN)
    with pytest.raises(SystemExit, match="not a resolved configuration"):
        P.compare(eval_dir, "rt_d1", a, b)
    a, b = configs(tmp_path, new=AS_WRITTEN, old=AS_WRITTEN)                 # two absent values never count as equal
    with pytest.raises(SystemExit, match="not a resolved configuration"):
        P.compare(eval_dir, "rt_d1", a, b)


@pytest.mark.parametrize("case, failing", [
    ("control at 180 px", "every file is 8-bit grayscale, 128 x 128"),
    ("colour files", "every file is 8-bit grayscale, 128 x 128"),
    ("other counts", "same counts per grade"),
    ("other manifest", "same manifest"),
    ("other preparation in the record", "same crop preparation in both records"),
    ("other background floor in the configuration", "generator configuration prepares crops as the configuration that wrote the control"),
])
def test_each_difference_fails_its_own_check(tmp_path, case, failing):
    eval_dir = tmp_path / "eval"
    export(eval_dir, "prop128_d1")
    new = RESOLVED
    if case == "control at 180 px":
        export(eval_dir, "rt_d1", size=180)
    elif case == "colour files":
        export(eval_dir, "rt_d1", mode="RGB")
    elif case == "other counts":
        export(eval_dir, "rt_d1", per_grade={"3": 1, "4": 2})
    elif case == "other manifest":
        export(eval_dir, "rt_d1", manifest="m2")
    elif case == "other preparation in the record":
        export(eval_dir, "rt_d1", preprocessing={"image_size": 128, "intensity": "percentile", "intensity_percentiles": [1.0, 99.0], "background_max": 2})
    else:
        export(eval_dir, "rt_d1")
        new = {"data": RESOLVED["data"] | {"background_max": 5}}
    a, b = configs(tmp_path, new=new)
    assert P.main(["--eval", str(eval_dir), "--control", "rt_d1", "--generator-config", str(a), "--control-config", str(b)]) == 9
    record = json.loads((eval_dir / "checks" / "pixel_path.json").read_text())
    assert not record["passed"] and not record["checks"][failing]


def test_the_job_script_hands_the_check_two_resolved_configurations():
    """The pool stage calls this script with config.resolved.yaml on both sides, never with a file from configs/."""
    text = (ROOT / "scripts" / "scc" / "fixed" / "pc_tune.qsub").read_text()
    call = re.search(r'pc_pixelpath\.py"[^\n]*(?:\\\n[^\n]*)*', text)
    assert call, "the pool stage does not call the pixel-path check"
    line = call.group(0)
    assert '--generator-config "$RUNG/config.resolved.yaml"' in line and '--control-config "$FIRST/config.resolved.yaml"' in line
    assert "configs/proposal" not in line and '--control "$CONTROL"' in line


def test_the_real_configuration_files_show_why_the_first_version_could_not_pass():
    """configs/proposal/*.yaml leave two of the four preparation settings to their defaults."""
    written = yaml.safe_load((ROOT / "configs" / "proposal" / "g128_a05.yaml").read_text())["data"]
    assert [k for k in P.PREPARATION_KEYS if k not in written] == ["intensity_percentiles", "background_max"]
