"""The acceptance of the proposal experiments: four predicates, none of them a classifier (run plan section 7).

Uses the made-up pool of tests/test_export.py: per requested grade, in pool order, a mild change inside the
editable region (0, 3, ...), the untouched source (1, 4, ...) and heavy noise in the region (2, 5, ...).
Nothing is fitted.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from hoagen.data import load_rows, to_uint8
from hoagen.export import PROPOSAL_CHECKS, check_synthetic, editable_region, export_synthetic, verify_export
from test_export import config_for, fixed_proxy, make_pool, run  # noqa: F401  (run is a fixture)


def with_switch(fixture_data, run):
    return config_for(fixture_data, Path(run.run_dir), "export.proposal_checks=true")


def rewrite(pool, k, change):
    """Replace edit k of the stored pool by change(source k); the pool is stored as 16-bit floats, as the pipeline stores it."""
    stored = np.load(pool.paths.synthetic / "images.npy")
    x = pool.sources.x[k: k + 1].clone()
    change(x)
    stored[k] = x.numpy().astype(np.float16)[0]
    np.save(pool.paths.synthetic / "images.npy", stored)


def test_the_four_predicates_are_measured_only_with_the_switch(fixture_data, run, monkeypatch):
    pool = make_pool(run)
    fixed_proxy(monkeypatch, pool)
    check_synthetic(run, torch.device("cpu"))
    plain = pd.read_csv(pool.paths.synthetic / "checks.csv")
    assert not [c for c in plain.columns if "shift" in c or "identical" in c]          # the earlier checks are unchanged
    with pytest.raises(ValueError, match="proposal_checks"):
        export_synthetic(run, "p", "synthetic", {3: 1}, acceptance="proposal")
    summary = check_synthetic(with_switch(fixture_data, run), torch.device("cpu"))
    checks = pd.read_csv(pool.paths.synthetic / "checks.csv")
    assert list(checks.columns[:len(plain.columns)]) == list(plain.columns)             # columns are added, none is changed
    assert checks[list(plain.columns)].equals(plain)
    untouched, noisy = checks[checks["index"] % 3 == 1], checks[checks["index"] % 3 == 2]
    assert untouched[PROPOSAL_CHECKS].all().all() and (untouched[["shift_dy", "shift_dx"]] == 0).all().all()
    assert checks["identical_outside_region"].all()                                      # every made-up edit stays inside the region
    assert not noisy["check_sharpness_in_range"].any() and not noisy["accepted_by_the_proposal_predicates"].any()
    assert summary["thresholds"]["max_shift_px"] == 1 and summary["thresholds"]["proposal_predicates"] == PROPOSAL_CHECKS


def test_a_pixel_changed_outside_the_region_and_a_moved_joint_are_refused(fixture_data, run, monkeypatch):
    pool = make_pool(run)
    cfg = with_switch(fixture_data, run)

    def outside(x):                                            # one pixel outside the editable region, by 26 grey levels
        region = editable_region(cfg, "band_foreground", x)[0, 0] >= 0.5
        ys, xs = np.nonzero(~region.numpy())
        x[0, 0, ys[0], xs[0]] = (x[0, 0, ys[0], xs[0]] + 0.2).clamp(-1, 1)

    def moved(x):                                              # the content of the region comes from 3 pixels to the left
        region = editable_region(cfg, "band_foreground", x)[0, 0] >= 0.5
        shifted = torch.roll(x[0, 0], shifts=3, dims=1)
        x[0, 0][region] = shifted[region]

    rewrite(pool, 1, outside)
    rewrite(pool, 4, moved)
    fixed_proxy(monkeypatch, pool)
    check_synthetic(cfg, torch.device("cpu"))
    checks = pd.read_csv(pool.paths.synthetic / "checks.csv").set_index("index")
    assert not checks.loc[1, "check_identical_outside_region"] and checks.loc[1, "check_shift_within_limit"]
    assert checks.loc[4, "check_identical_outside_region"] and not checks.loc[4, "check_shift_within_limit"]
    assert (int(checks.loc[4, "shift_dy"]), int(checks.loc[4, "shift_dx"])) == (0, 3)
    assert not checks.loc[1, "accepted_by_the_proposal_predicates"] and not checks.loc[4, "accepted_by_the_proposal_predicates"]


def test_the_export_takes_the_first_edits_that_pass_all_four_predicates_and_says_which_they_were(fixture_data, run, monkeypatch):
    pool = make_pool(run)
    cfg = with_switch(fixture_data, run)
    fixed_proxy(monkeypatch, pool, agrees_for=lambda k: False)            # the proxy agrees with nothing: it must not matter
    check_synthetic(cfg, torch.device("cpu"))
    checks = pd.read_csv(pool.paths.synthetic / "checks.csv")
    eligible = checks[checks[PROPOSAL_CHECKS].all(axis=1)]
    per_grade = {g: int(min(2, (eligible["target_grade"] == g).sum())) for g in (3, 4)}
    assert all(n >= 1 for n in per_grade.values())
    record = export_synthetic(cfg, "prop", "synthetic", per_grade, acceptance="proposal")
    table = pd.read_csv(Path(record["csv"]))
    expected = [int(i) for g in (3, 4) for i in eligible[eligible["target_grade"] == g]["index"].iloc[:per_grade[g]]]
    assert list(table["pool_index"]) == expected                          # pool order, nothing skipped, nothing added
    assert record["checks_required"] == PROPOSAL_CHECKS and record["acceptance"] == "proposal"
    assert record["screened_by_the_proxy_classifier"] is False and "NOT SCREENED BY ANY CLASSIFIER" in record["note"]
    assert table["identical_outside_region"].all() and (table[["shift_dy", "shift_dx"]].abs() <= 1).all().all()
    assert (table["distance_to_own_source"] < table["distance_to_nearest_other_training_crop"]).all()
    assert table["sharpness_ratio"].between(0.5, 2.0).all()
    assert verify_export(Path(record["csv"]).parent)["rows"] == len(table)
    # the written file of an untouched edit is the file the round-trip control writes for that crop
    size = int(cfg.data.image_size)
    for row in table.itertuples():
        if row.pool_index % 3 != 1:
            continue
        prepared = load_rows(cfg, pool.manifest[pool.manifest["file"] == row.source_file]).x
        written = np.asarray(Image.open(row.image_path))
        assert written.shape == (size, size) and written.dtype == np.uint8
        assert np.array_equal(written, to_uint8(prepared.to(torch.float16).float()[0, 0]))
    with pytest.raises(Exception):                                         # more than the pool supplies: nothing smaller is written
        export_synthetic(cfg, "prop_big", "synthetic", {3: 99}, acceptance="proposal")


def test_a_file_written_by_the_proposal_scripts_is_the_file_the_round_trip_control_writes(fixture_data, run, tmp_path):
    """Tuning, panel and review files follow the pool's path: 16-bit floats, then 8-bit grey levels."""
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location("pc_edits", Path(__file__).resolve().parents[1] / "scripts" / "proposal" / "pc_edits.py")
    E = importlib.util.module_from_spec(spec)
    sys.modules["pc_edits"] = E
    spec.loader.exec_module(E)
    pool = make_pool(run)
    real = pool.manifest[(pool.manifest["split"] == "train") & pool.manifest["kl_v00"].isin([3, 4])]
    per_grade = {g: int((real["kl_v00"] == g).sum()) for g in (3, 4)}
    record = export_synthetic(run, "rt", "roundtrip", per_grade)
    control = pd.read_csv(Path(record["csv"])).drop_duplicates("source_file").head(6)
    different_from_float32 = 0
    for row in control.itertuples():
        prepared = load_rows(run, pool.manifest[pool.manifest["file"] == row.source_file]).x      # what an editor is fed
        paths, hashes = E.write_images(tmp_path / "w", [Path(row.source_file).stem], prepared)     # an unchanged "edit"
        assert Path(paths[0]).read_bytes() == Path(row.image_path).read_bytes() and hashes[0] == row.file_sha256
        different_from_float32 += int((to_uint8(prepared) != to_uint8(E.as_stored(prepared))).sum())
    # the step matters: rounding the 32-bit values directly gives other grey levels for some pixels
    ramp = torch.linspace(-1, 1, 128 * 128).reshape(1, 1, 128, 128)
    assert int((to_uint8(ramp) != to_uint8(E.as_stored(ramp))).sum()) > 0
    assert torch.equal(E.as_stored(E.as_stored(ramp)), E.as_stored(ramp))                           # idempotent


def test_the_measurements_of_the_proposal_scripts_agree_with_the_pool_checks(fixture_data, run, monkeypatch):
    import sys

    E = sys.modules.get("pc_edits")
    if E is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location("pc_edits", Path(__file__).resolve().parents[1] / "scripts" / "proposal" / "pc_edits.py")
        E = importlib.util.module_from_spec(spec)
        sys.modules["pc_edits"] = E
        spec.loader.exec_module(E)
    from hoagen.data import load_split
    from hoagen.evaluate import _small

    pool = make_pool(run)
    cfg = with_switch(fixture_data, run)
    fixed_proxy(monkeypatch, pool)
    check_synthetic(cfg, torch.device("cpu"))
    checks = pd.read_csv(pool.paths.synthetic / "checks.csv")
    train = load_split(cfg, pool.manifest, "train")
    position = {name: i for i, name in enumerate(train.rows["file"])}
    own = np.asarray([position[f] for f in pool.meta["source_file"]])
    stored = torch.from_numpy(np.load(pool.paths.synthetic / "images.npy").astype(np.float32))
    mine = E.measure(cfg, train.x[own], stored, _small(train.x).flatten(1), own_train_index=own)
    assert list(mine["identical_outside_region"]) == list(checks["identical_outside_region"])
    assert list(mine["shift_dy"]) == list(checks["shift_dy"]) and list(mine["shift_dx"]) == list(checks["shift_dx"])
    assert np.allclose(mine["sharpness_ratio"], checks["sharpness_ratio"], atol=1e-5)
    assert np.allclose(mine["dist_own_source"], checks["distance_to_own_source"], atol=1e-5)
    assert np.allclose(mine["dist_nearest_train"], checks["distance_to_nearest_other_training_crop"], atol=1e-5)
    assert list(~mine["nearer_to_another_train_crop"]) == list(checks["check_nearer_to_own_source"])


def test_a_feathered_mask_edge_may_change_and_only_pixels_where_the_mask_is_zero_must_not(fixture_data, run, monkeypatch):
    """Regression of 2026-12-03: the edit mask is a ramp at its edge. An edit made as the sampler makes it (mask times
    the new content plus one minus mask times the source) changes pixels whose mask value lies between 0 and 0.5. The
    first version of the identity predicate demanded equality there and refused every edit."""
    import sys

    E = sys.modules.get("pc_edits")
    if E is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location("pc_edits", Path(__file__).resolve().parents[1] / "scripts" / "proposal" / "pc_edits.py")
        E = importlib.util.module_from_spec(spec)
        sys.modules["pc_edits"] = E
        spec.loader.exec_module(E)
    from hoagen.data import band_mask, load_split
    from hoagen.evaluate import _small

    pool = make_pool(run)
    cfg = with_switch(fixture_data, run)
    assert float(cfg.edit.band_feather) > 0                               # the fixture configuration has the ramp
    profile = band_mask(int(cfg.data.image_size), cfg.edit)[0, 0, :, 0]
    assert ((profile > 0) & (profile < 0.5)).any()                        # there are feather rows at this size

    def blended(x):                                                       # exactly the composition of the sampler's last step
        region = editable_region(cfg, "band_foreground", x)
        x[:] = region * (x + 0.3).clamp(-1, 1) + (1 - region) * x

    def blended_plus_one_pixel_outside(x):
        blended(x)
        region = editable_region(cfg, "band_foreground", x)[0, 0]
        ys, xs = np.nonzero((region == 0).numpy())
        x[0, 0, ys[0], xs[0]] = (x[0, 0, ys[0], xs[0]] + 0.2).clamp(-1, 1)

    rewrite(pool, 0, blended)
    rewrite(pool, 3, blended_plus_one_pixel_outside)
    fixed_proxy(monkeypatch, pool)
    check_synthetic(cfg, torch.device("cpu"))
    checks = pd.read_csv(pool.paths.synthetic / "checks.csv").set_index("index")
    assert checks.loc[0, "check_identical_outside_region"] and checks.loc[0, "changed_pixels_where_mask_is_0"] == 0
    assert not checks.loc[3, "check_identical_outside_region"] and checks.loc[3, "changed_pixels_where_mask_is_0"] == 1
    # the feather really changed in edit 0: under the first version of the predicate it would have been refused
    stored = torch.from_numpy(np.load(pool.paths.synthetic / "images.npy").astype(np.float32))
    source = pool.sources.x[0:1]
    region = editable_region(cfg, "band_foreground", source)
    feather = (region > 0) & (region < 0.5)
    differs = torch.from_numpy(to_uint8(stored[0:1])) != torch.from_numpy(to_uint8(source.to(torch.float16).float()))
    assert int((differs & feather).sum()) > 0 and int((differs & (region <= 0)).sum()) == 0
    # the proposal script measures the same thing
    train = load_split(cfg, pool.manifest, "train")
    position = {name: i for i, name in enumerate(train.rows["file"])}
    own = np.asarray([position[f] for f in pool.meta["source_file"]])
    mine = E.measure(cfg, train.x[own], stored, _small(train.x).flatten(1), own_train_index=own)
    assert bool(mine.loc[0, "identical_outside_region"]) and int(mine.loc[0, "changed_pixels_in_the_feather"]) > 0
    assert not bool(mine.loc[3, "identical_outside_region"]) and int(mine.loc[3, "changed_pixels_where_mask_is_0"]) == 1
    assert list(mine["identical_outside_region"]) == list(checks.sort_index()["identical_outside_region"])


def test_the_remeasurement_recomputes_one_column_from_saved_files_and_leaves_the_originals_alone(fixture_data, run, tmp_path):
    """Amendment A4: a finished tuning set gets its identity column again, from its saved PNG files."""
    import hashlib
    import json
    import sys

    E = sys.modules.get("pc_edits")
    if E is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location("pc_edits", Path(__file__).resolve().parents[1] / "scripts" / "proposal" / "pc_edits.py")
        E = importlib.util.module_from_spec(spec)
        sys.modules["pc_edits"] = E
        spec.loader.exec_module(E)
    from hoagen.layout import RunPaths
    from test_export import SMOKE_CONFIG

    digest = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    paths = RunPaths(run)
    manifest, _ = paths.load_manifest_and_digest()
    val0 = manifest[(manifest["split"] == "val") & (manifest["kl_v00"] == 0) & manifest["usable"]].sort_values("file").head(3)
    assert len(val0) == 3
    sources = load_rows(run, val0.reset_index(drop=True)).x
    region = editable_region(run, "band_foreground", sources)
    edits = (region * (sources + 0.3).clamp(-1, 1) + (1 - region) * sources).clone()       # what the sampler composes
    ys, xs = np.nonzero((region[2, 0] == 0).numpy())
    edits[2, 0, ys[0], xs[0]] = (edits[2, 0, ys[0], xs[0]] + 0.25).clamp(-1, 1)               # one pixel where the mask is 0
    tune = tmp_path / "tune"
    stems = [Path(f).stem for f in val0["file"]]
    E.write_images(tune / "sources", stems, sources)
    image_paths, hashes = E.write_images(tune / "edits" / "s030", [f"{s}_to3_s030" for s in stems], E.as_stored(edits))
    items = pd.DataFrame({"item_id": [f"{s}_to3_s030" for s in stems], "source_file": list(val0["file"]), "target_grade": 3,
                          "strength": 0.30, "identical_outside_region": [False, False, False],        # the first, wrong values
                          "image_path": image_paths, "file_sha256": hashes})
    items.to_csv(tune / "items.csv", index=False, lineterminator="\n")
    judged = items.assign(judge_grade=[3, 2, 3], assessor_grade=3)
    judged.to_csv(tune / "judged.csv", index=False, lineterminator="\n")
    paths.diffusion.mkdir(parents=True, exist_ok=True)
    (paths.diffusion / "checkpoint.pt").write_bytes(b"stands in for a generator checkpoint; nothing is loaded from it")
    (tune / "record.json").write_text(json.dumps({"items_csv_sha256": digest(tune / "items.csv"),
                                                  "generator": {"checkpoint_sha256": digest(paths.diffusion / "checkpoint.pt"),
                                                                "run_dir": str(paths.root)}}))
    before = {n: digest(tune / n) for n in ("items.csv", "judged.csv")}
    args = ["remeasure", "--config", SMOKE_CONFIG, "--set", f"run_dir={run.run_dir}", "--set", f"data.sheet={fixture_data['sheet']}",
            "--set", f"data.image_dir={fixture_data['image_dir']}", "--set", "data.joints=[dip2, dip3, dip4, dip5]",
            "--set", "data.intensity=none", "--set", "edit.mask=band_foreground", "--tune", str(tune)]
    assert E.main(args) == 0
    assert {n: digest(tune / n) for n in before} == before                                   # the originals were only read
    out = pd.read_csv(tune / "judged.remeasured.csv")
    assert list(out["identical_outside_region_initial"]) == [False, False, False]
    assert list(out["identical_outside_region"]) == [True, True, False] and list(out["changed_pixels_where_mask_is_0"]) == [0, 0, 1]
    assert (out["changed_pixels_in_the_feather"] > 0).all() and list(out["judge_grade"]) == [3, 2, 3]   # the judgement is untouched
    record = json.loads((tune / "remeasure.json").read_text())
    assert record["saved_source_files_equal_to_the_preparation"] == 3 and record["original_tables_only_read_sha256"] == before
    assert record["by_strength"][0]["identical_where_the_mask_is_0"] == 2 and record["by_strength"][0]["identical_by_the_first_version_of_the_predicate"] == 0
    assert not list(tune.glob("*.writing"))
    with pytest.raises(FileExistsError):
        E.main(args)
    # a changed edit file is refused
    (tune / "remeasure.json").rename(tune / "remeasure.first.json")
    for name in ("items.remeasured.csv", "judged.remeasured.csv"):
        (tune / name).rename(tune / f"{name}.first")
    original = Path(image_paths[0]).read_bytes()
    Path(image_paths[0]).write_bytes(b"not the file")
    with pytest.raises(SystemExit, match="not the file the tuning list recorded"):
        E.main(args)
    Path(image_paths[0]).write_bytes(original)
    # a saved source file that is not the preparation stops everything BEFORE any output: no table, no record
    victim = tune / "sources" / f"{stems[1]}.png"
    from PIL import Image as PILImage
    pixels = np.asarray(PILImage.open(victim)).copy()
    pixels[0, 0] = (int(pixels[0, 0]) + 7) % 256
    PILImage.fromarray(pixels).save(victim)
    with pytest.raises(SystemExit, match="saved source files differ"):
        E.main(args)
    assert not (tune / "remeasure.json").exists() and not (tune / "items.remeasured.csv").exists()
    assert not (tune / "judged.remeasured.csv").exists() and not list(tune.glob("*.writing"))
    assert {n: digest(tune / n) for n in before} == before
