"""Checks on a generated set, its export for a classifier outside the pipeline, and the gates of the matched evaluation.

NO TEST IN THIS FILE FITS A MODEL. The "edits" are made by hand (a source crop with something painted into its
joint band), the proxy classifier's answers are replaced by fixed ones, and the denoiser used for the mask test
has untrained weights. The commands of the matched-evaluation runner that need the teammate's code and a GPU
(`train`, the scoring part of `test`) are not run here; their gates and the fit-free commands are.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from conftest import REPO, SMOKE_CONFIG
from hoagen import export as export_module
from hoagen.cli import SUPPLY_EXIT_CODE, main
from hoagen.config import load_config
from hoagen.data import band_mask, load_rows, select_rows, to_uint8
from hoagen.diffusion import Schedule
from hoagen.export import (CHECKS, CSV_COLUMNS, SupplyError, check_synthetic, control_draws, editable_region,
                           export_synthetic, parse_per_grade, sharpness_ratio, verify_export)
from hoagen.generate import Editor, default_settings, foreground_floor
from hoagen.layout import RunPaths
from hoagen.metrics import classification_metrics
from hoagen.models import Classifier, build_denoiser
from hoagen.provenance import LeakageError, stamp
from hoagen.split_import import import_split
from hoagen.utils import write_json
from test_split_import import DIP, external_table, write_csv

RAW = ["data.intensity=none", "edit.mask=band_foreground"]


def sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def config_for(fixture_data, run_dir, *overrides):
    return load_config(SMOKE_CONFIG, [f"run_dir={run_dir}", f"data.sheet={fixture_data['sheet']}",
                                      f"data.image_dir={fixture_data['image_dir']}", f"data.joints=[{', '.join(DIP)}]",
                                      *RAW, *overrides])


def make_pool(cfg, per_grade: int = 6) -> SimpleNamespace:
    """A synthetic set written by hand: train sources of KL 0 / KL 1, requested as KL 3 and KL 4.

    For each requested grade the "edits" are, in pool order: a bright patch painted inside the editable region
    (index 0, 3, ...), the untouched source (1, 4, ...), and heavy noise in the editable region (2, 5, ...).
    """
    paths = RunPaths(cfg)
    manifest, digest = paths.load_manifest_and_digest()
    train = select_rows(cfg, manifest, "train")
    sources = train[train["kl_v00"].astype(int).isin([0, 1])].sort_values("file").reset_index(drop=True)
    loaded = load_rows(cfg, sources.iloc[: 2 * per_grade].reset_index(drop=True))
    rng = np.random.default_rng(0)
    images, rows = [], []
    for k in range(2 * per_grade):
        target = 3 if k < per_grade else 4
        x = loaded.x[k: k + 1].clone()
        region = editable_region(cfg, "band_foreground", x)[0, 0] >= 0.5
        kind = k % 3
        if kind == 0:
            x[0, 0][region] = (x[0, 0][region] + 0.06).clamp(-1, 1)        # a mild change, far from any other crop
        elif kind == 2:
            noise = torch.from_numpy(rng.normal(0, 0.6, x[0, 0].shape).astype(np.float32))
            x[0, 0][region] = (x[0, 0][region] + noise[region]).clamp(-1, 1)
        images.append(x)
        rows.append({"source_file": loaded.rows["file"][k], "source_pid": int(loaded.rows["pid"][k]),
                     "source_split": "train", "source_grade": int(loaded.rows["kl_v00"][k]), "target_grade": target,
                     "seed": 1000 + k, "index": k})
    paths.synthetic.mkdir(parents=True)
    np.save(paths.synthetic / "images.npy", torch.cat(images).numpy().astype(np.float16))
    pd.DataFrame(rows).to_csv(paths.synthetic / "metadata.csv", index=False, lineterminator="\n")
    settings = dict(default_settings(cfg), strength=0.45, guidance=3.0)
    write_json(paths.synthetic / "summary.json", {"generator": "diffusion", "settings": settings, "count": len(rows),
                                                  "settings_source": "written by a test", **stamp(cfg, digest)})
    # The proxy classifier: untrained weights, written by hand with the stamp of this manifest. Nothing is fitted.
    width = int(cfg.classifier.width)
    paths.classifier.mkdir(parents=True)
    torch.save({"state": Classifier(width).state_dict(), "width": width, "step": 1, **stamp(cfg, digest)},
               paths.classifier / "best.pt")
    write_json(paths.classifier / "summary.json", {"val": {"macro_f1": 0.5, "recall_per_grade": [0.9, 0.3, 0.6, 0.2, 0.4]},
                                                   "manifest_sha256": digest})
    return SimpleNamespace(paths=paths, manifest=manifest, digest=digest, sources=loaded, per_grade=per_grade,
                           images=torch.cat(images), meta=pd.DataFrame(rows))


def fixed_proxy(monkeypatch, pool, agrees_for=lambda k: True) -> None:
    """Replace the proxy classifier's output: unedited crops get their real grade; edit k gets its requested grade if ``agrees_for(k)``."""
    real = {tuple(np.round(pool.sources.x[k, 0].numpy().ravel()[:64], 4)): int(pool.sources.y[k]) for k in range(len(pool.meta))}

    def logits(model, x, device, batch_size=256):
        out = torch.full((x.shape[0], 5), -5.0)
        stored = np.load(pool.paths.synthetic / "images.npy").astype(np.float32)
        for i in range(x.shape[0]):
            crop = x[i, 0].numpy()
            match = [k for k in range(len(stored)) if np.array_equal(stored[k, 0], crop.astype(np.float16).astype(np.float32))]
            key = tuple(np.round(crop.ravel()[:64], 4))
            if x.shape[0] == len(stored) and match and i in match:      # the pool itself, in pool order
                grade = int(pool.meta["target_grade"][i]) if agrees_for(i) else int(pool.meta["source_grade"][i])
            else:
                grade = real.get(key, 0)
            out[i, grade] = 5.0
        return out

    monkeypatch.setattr(export_module, "predict_logits", logits)


@pytest.fixture()
def run(fixture_data, tmp_path):
    """A run directory with an imported split of the fixture, on the raw intensity scale."""
    cfg = config_for(fixture_data, tmp_path / "run")
    import_split(cfg, write_csv(external_table(fixture_data), tmp_path / "external.csv"))
    return cfg


# --------------------------------------------------------------------------- the checks


def test_five_checks_decide_acceptance_and_only_two_of_them_use_the_proxy(run, monkeypatch):
    pool = make_pool(run)
    fixed_proxy(monkeypatch, pool, agrees_for=lambda k: k != 3)          # the proxy disagrees with one good edit
    summary = check_synthetic(run, torch.device("cpu"))
    checks = pd.read_csv(pool.paths.synthetic / "checks.csv")
    kind = checks["index"] % 3
    # Untouched sources: nothing changed but the 16-bit storage of the pool, so the sharpness ratio is 1.
    assert np.allclose(checks.loc[kind == 1, "sharpness_ratio"], 1.0, atol=1e-3)
    assert (checks.loc[kind == 1, "inside_band_change"] < 1e-3).all()
    # Heavy noise in the band: outside the sharpness range, whatever a classifier says.
    assert (checks.loc[kind == 2, "sharpness_ratio"] > 2.0).all() and not checks.loc[kind == 2, "check_sharpness_in_range"].any()
    assert checks.loc[kind == 2, "check_proxy_agrees"].all()             # the proxy was told to agree: it does not decide alone
    assert not checks.loc[kind == 2, "accepted"].any()
    # A painted patch keeps the sharpness of its region; it is accepted where the proxy agrees.
    good = checks[kind == 0]
    assert good["check_sharpness_in_range"].all() and good["check_outside_band_kept"].all()
    assert good["check_nearer_to_own_source"].all() and good["check_source_not_already_target"].all()
    assert list(good["accepted"]) == [k != 3 for k in good["index"]]
    assert (checks["accepted"] == checks[CHECKS].all(axis=1)).all()
    assert summary["accepted"] == int(checks["accepted"].sum()) == 3
    assert summary["by_requested_grade"]["3"]["candidates"] == summary["by_requested_grade"]["4"]["candidates"] == 6
    assert summary["thresholds"] == {"min_outside_band_ssim": 0.8, "sharpness_ratio": [0.5, 2.0]}
    assert "not a reader" in summary["proxy_classifier"]["what"] and "proximity check" in summary["note"]
    assert summary["manifest_sha256"] == pool.digest


def test_checks_are_refused_after_the_pool_changed_and_for_a_source_outside_train(run, monkeypatch, tmp_path):
    pool = make_pool(run)
    fixed_proxy(monkeypatch, pool)
    check_synthetic(run, torch.device("cpu"))
    # The pool is replaced after the checks: an export may not rest on checks of other crops.
    stored = np.load(pool.paths.synthetic / "images.npy")
    stored[0] += 0.01
    np.save(pool.paths.synthetic / "images.npy", stored)
    with pytest.raises(ValueError, match="changed after the checks were written"):
        export_synthetic(run, "x", "synthetic", {3: 1, 4: 1})
    assert not (pool.paths.root / "export").exists()                      # a refused export leaves nothing behind
    # A set that names a validation crop as a source is not checked and not exported.
    meta = pd.read_csv(pool.paths.synthetic / "metadata.csv")
    meta.loc[0, "source_file"] = pool.manifest.loc[pool.manifest["split"] == "val", "file"].iloc[0]
    meta.to_csv(pool.paths.synthetic / "metadata.csv", index=False, lineterminator="\n")
    with pytest.raises(LeakageError):
        check_synthetic(run, torch.device("cpu"))


# --------------------------------------------------------------------------- the export


def test_synthetic_export_writes_raw_grey_levels_and_the_three_columns_a_loader_reads(run, monkeypatch):
    pool = make_pool(run)
    fixed_proxy(monkeypatch, pool)
    check_synthetic(run, torch.device("cpu"))
    record = export_synthetic(run, "syn", "synthetic", {3: 2, 4: 2})
    folder = pool.paths.root / "export" / "syn"
    table = pd.read_csv(folder / "synthetic_manifest.csv")
    assert list(table.columns[:3]) == ["image_path", "target_kl", "source_split"] and list(table.columns[:13]) == CSV_COLUMNS
    assert not {"op_score", "jsn_score", "er_score"} & set(table.columns)       # no auxiliary score is made up
    assert (table["source_split"] == "train").all() and (table["kind"] == "synthetic").all()
    assert table["target_kl"].value_counts().to_dict() == {3: 2, 4: 2}
    assert list(table["pool_index"]) == [0, 3, 6, 9]                             # the first accepted edits, in pool order
    train_participants = set(pool.manifest.loc[pool.manifest["split"] == "train", "pid"])
    assert set(table["source_patient_id"]) <= train_participants
    size = int(run.data.image_size)
    for row in table.itertuples():
        with Image.open(row.image_path) as image:
            assert image.mode == "L" and image.size == (size, size)
            pixels = np.asarray(image)
        assert np.array_equal(pixels, to_uint8(pool.images[row.pool_index, 0].to(torch.float16).float()))
        assert sha(row.image_path) == row.file_sha256
        assert hashlib.sha256(pixels.tobytes()).hexdigest() == row.pixel_sha256
        source = pool.manifest.set_index("file").loc[row.source_file]
        assert row.source_file_sha256 == source["file_sha256"] and row.source_patient_id == source["pid"]
        assert row.source_kl == int(source["kl_v00"]) and row.target_kl > row.source_kl
        # The background of the source (at or below the background level) is the background of the export.
        source_pixels = to_uint8(pool.sources.x[row.pool_index, 0])
        background = (pool.sources.x[row.pool_index, 0] <= foreground_floor(run)).numpy()
        assert background.any() and np.array_equal(pixels[background], source_pixels[background])
        assert (pixels[background] <= int(run.data.background_max)).all()
    assert record["rows_per_grade"] == {"3": 2, "4": 2} and record["csv_sha256"] == sha(folder / "synthetic_manifest.csv")
    assert record["manifest_sha256"] == pool.digest and "none" in record["auxiliary_scores"]
    assert record["pool"]["accepted"] == 4 and record["selection"].startswith("the first n accepted")
    assert verify_export(folder)["rows"] == 4
    assert record["acceptance"] == "all" and record["screened_by_the_proxy_classifier"] is True
    # The fallback of the plan: edits that passed the three checks without a classifier, whatever the proxy said.
    # The untouched sources (1, 4, ...) pass those three, so they are taken too, and the record says what this set is.
    unscreened = export_synthetic(run, "syn_nc", "synthetic", {3: 3, 4: 3}, acceptance="classifier_free")
    nc = pd.read_csv(pool.paths.root / "export" / "syn_nc" / "synthetic_manifest.csv")
    assert list(nc["pool_index"]) == [0, 1, 3, 6, 7, 9] and (nc["source_split"] == "train").all()
    assert unscreened["screened_by_the_proxy_classifier"] is False and unscreened["note"].startswith("EDITS NOT SCREENED")
    assert unscreened["checks_required"] == ["check_outside_band_kept", "check_nearer_to_own_source", "check_sharpness_in_range"]
    assert unscreened["rows_the_proxy_agrees_with"] == 6                 # counted for the record; it decided nothing
    with pytest.raises(ValueError, match="only a synthetic export"):
        export_synthetic(run, "rt_nc", "roundtrip", {3: 2}, acceptance="classifier_free")
    # Exports are written once; asking for more accepted edits than exist is refused and writes nothing.
    with pytest.raises(FileExistsError):
        export_synthetic(run, "syn", "synthetic", {3: 1, 4: 1})
    with pytest.raises(SupplyError, match="2 accepted edits were requested as grade 4"):
        export_synthetic(run, "too_many", "synthetic", {3: 2, 4: 3})
    assert not (pool.paths.root / "export" / "too_many").exists()


def test_an_unedited_crop_and_the_roundtrip_control_are_written_as_the_same_pixels(run, monkeypatch):
    pool = make_pool(run)
    # Tell the proxy that the untouched sources (index 1, 4, 7, 10) show the requested grade, so that they are
    # "accepted" and exported. No check may then distinguish them from the control of the same crop.
    fixed_proxy(monkeypatch, pool)
    check_synthetic(run, torch.device("cpu"))
    checks = pd.read_csv(pool.paths.synthetic / "checks.csv")
    untouched = checks[checks["index"] % 3 == 1]
    assert not untouched["accepted"].any()          # the proxy already sees the source grade: check 1 fails
    size = int(run.data.image_size)
    for k in untouched["index"]:
        source_file = pool.meta["source_file"][k]
        prepared = load_rows(run, pool.manifest[pool.manifest["file"] == source_file]).x
        written_as_edit = to_uint8(torch.from_numpy(np.load(pool.paths.synthetic / "images.npy")[k, 0].astype(np.float32)))
        written_as_control = to_uint8(prepared.to(torch.float16).float()[0, 0])
        assert np.array_equal(written_as_edit, written_as_control) and written_as_edit.shape == (size, size)


def test_controls_are_real_train_crops_in_the_same_numbers(run, fixture_data):
    paths = RunPaths(run)
    manifest = paths.load_manifest()
    train = select_rows(run, manifest, "train")
    real = {g: int((train["kl_v00"].astype(int) == g).sum()) for g in (3, 4)}
    per_grade = {3: 2 * real[3], 4: real[4] + 5}
    draws = control_draws(train, per_grade, 7)
    assert (draws["split"] == "train").all()
    counts3 = draws[draws["kl_v00"].astype(int) == 3]["file"].value_counts()
    counts4 = draws[draws["kl_v00"].astype(int) == 4]["file"].value_counts()
    assert set(counts3) == {2} and len(counts3) == real[3]                 # every real KL 3 crop exactly twice
    assert set(counts4) <= {1, 2} and (counts4 == 2).sum() == 5 and len(counts4) == real[4]
    assert draws.equals(control_draws(train, per_grade, 7)) and not draws.equals(control_draws(train, per_grade, 8))

    duplicate = export_synthetic(run, "dup", "duplicate", per_grade)
    roundtrip = export_synthetic(run, "rt", "roundtrip", per_grade)
    dup = pd.read_csv(paths.root / "export" / "dup" / "synthetic_manifest.csv")
    rt = pd.read_csv(paths.root / "export" / "rt" / "synthetic_manifest.csv")
    assert list(dup["source_file"]) == list(rt["source_file"]) and list(dup["target_kl"]) == list(rt["target_kl"])
    assert dup["target_kl"].value_counts().to_dict() == per_grade == rt["target_kl"].value_counts().to_dict()
    assert (dup["target_kl"] == dup["source_kl"]).all() and (rt["source_split"] == "train").all()
    by_file = manifest.set_index("file")
    # The duplicate control lists the original files; it writes no image.
    assert not (paths.root / "export" / "dup" / "images").exists() and duplicate["distinct_images"] == real[3] + real[4]
    for row in dup.drop_duplicates("source_file").itertuples():
        assert Path(row.image_path) == (Path(fixture_data["image_dir"]) / row.source_file).resolve()
        assert row.file_sha256 == by_file.loc[row.source_file, "file_sha256"] == sha(row.image_path)
    # The roundtrip control writes each crop once, at the generator's size, with no edit.
    size = int(run.data.image_size)
    assert roundtrip["distinct_images"] == real[3] + real[4] and f"{size} x {size}" in roundtrip["image_format"]
    for row in rt.drop_duplicates("source_file").head(8).itertuples():
        with Image.open(row.image_path) as image:
            pixels = np.asarray(image)
        prepared = load_rows(run, manifest[manifest["file"] == row.source_file]).x
        assert np.array_equal(pixels, to_uint8(prepared.to(torch.float16).float()[0, 0])) and pixels.shape == (size, size)
    for name in ("dup", "rt"):
        assert verify_export(paths.root / "export" / name)["rows"] == sum(per_grade.values())
    assert parse_per_grade("3=158,4=129") == {3: 158, 4: 129}
    with pytest.raises(ValueError):
        parse_per_grade("3=0")


def test_a_changed_file_or_csv_is_found_when_an_export_is_read_again(run):
    export_synthetic(run, "rt", "roundtrip", {3: 4, 4: 4})
    folder = RunPaths(run).root / "export" / "rt"
    table = pd.read_csv(folder / "synthetic_manifest.csv")
    copy = folder.parent / "rt_copy"
    shutil.copytree(folder, copy)
    with Image.open(table["image_path"][0]) as image:
        pixels = np.asarray(image).copy()
    pixels[0, 0] = 200
    Image.fromarray(pixels).save(table["image_path"][0])
    with pytest.raises(ValueError, match="not the file the export recorded"):
        verify_export(folder)
    edited = pd.read_csv(copy / "synthetic_manifest.csv")
    edited.loc[0, "target_kl"] = 0
    edited.to_csv(copy / "synthetic_manifest.csv", index=False, lineterminator="\n")
    with pytest.raises(ValueError, match="changed after the export was written"):
        verify_export(copy)


def test_export_needs_the_raw_scale_and_the_foreground_mask_needs_it_too(fixture_data, run, tmp_path, capsys):
    stretched = load_config(SMOKE_CONFIG, [f"run_dir={run.run_dir}", f"data.sheet={fixture_data['sheet']}",
                                           f"data.image_dir={fixture_data['image_dir']}", "data.joints=[dip2, dip3, dip4, dip5]"])
    with pytest.raises(ValueError, match="needs data.intensity 'none'"):
        export_synthetic(stretched, "x", "roundtrip", {3: 2})
    with pytest.raises(ValueError, match="band_foreground' needs data.intensity 'none'"):
        load_config(SMOKE_CONFIG, ["edit.mask=band_foreground"])
    # On the command line, too few accepted edits end with their own exit code; nothing else does.
    args = ["--config", SMOKE_CONFIG, "--set", f"run_dir={run.run_dir}", "--set", f"data.sheet={fixture_data['sheet']}",
            "--set", f"data.image_dir={fixture_data['image_dir']}", "--set", "data.joints=[dip2, dip3, dip4, dip5]",
            "--set", "data.intensity=none", "--set", "edit.mask=band_foreground"]
    assert main(["export-synthetic", *args, "--name", "rt_cli", "--kind", "roundtrip", "--per-grade", "3=2,4=2"]) == 0
    assert main(["verify-export", "--export", str(Path(run.run_dir) / "export" / "rt_cli")]) == 0
    capsys.readouterr()
    assert SUPPLY_EXIT_CODE == 9


# --------------------------------------------------------------------------- the mask of an edit


def test_an_edit_changes_only_foreground_pixels_inside_the_band(run):
    """The denoiser has untrained weights: this is about where an edit may write, not about what it writes."""
    manifest = RunPaths(run).load_manifest()
    rows = select_rows(run, manifest, "train").head(6)
    sources = load_rows(run, rows).x
    torch.manual_seed(0)
    model = build_denoiser(run.diffusion).eval()
    schedule = Schedule(int(run.diffusion.timesteps), str(run.diffusion.schedule))
    size = int(run.data.image_size)
    settings = dict(default_settings(run), strength=0.6, guidance=2.0, steps=4)
    editor = Editor("diffusion", model, schedule, torch.device("cpu"), settings, band_mask(size, run.edit), 4,
                    foreground_floor=foreground_floor(run))
    targets = torch.full((len(rows),), 3)
    edits = editor(sources, torch.zeros(len(rows), dtype=torch.long), targets, list(range(len(rows))))
    region = editable_region(run, "band_foreground", sources)
    untouched = region == 0
    assert torch.equal(edits[untouched], sources[untouched])            # copied back exactly, background included
    assert (edits - sources).abs()[region >= 0.5].max() > 0.05          # and something did change where it may
    background = sources <= foreground_floor(run)
    assert background.any() and torch.equal(edits[background], sources[background])
    assert (to_uint8(edits)[background.numpy()] <= int(run.data.background_max)).all()
    # The same editor with the plain band mask also rewrites the background inside the band.
    plain = Editor("diffusion", model, schedule, torch.device("cpu"), dict(settings, mask="band"), band_mask(size, run.edit), 4)
    band_edits = plain(sources, torch.zeros(len(rows), dtype=torch.long), targets, list(range(len(rows))))
    inside_background = background & (band_mask(size, run.edit) >= 0.5)
    assert not torch.equal(band_edits[inside_background], sources[inside_background])
    with pytest.raises(ValueError, match="background level"):
        Editor("diffusion", model, schedule, torch.device("cpu"), settings, band_mask(size, run.edit), 4)(
            sources, torch.zeros(len(rows), dtype=torch.long), targets, list(range(len(rows))))
    ratio = sharpness_ratio(sources, sources.clone(), region)
    assert np.allclose(ratio, 1.0)


# --------------------------------------------------------------------------- the matched-evaluation runner (fit-free parts)


@pytest.fixture(scope="module")
def runner():
    spec = importlib.util.spec_from_file_location("matched_eval", REPO / "scripts" / "vy_eval" / "matched_eval.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fake_fit(runner, run: Path, arm: str, seed: int, val_macro_f1: float, preflight=None) -> None:
    """The files a finished fit leaves, written by hand (no model is fitted or loaded)."""
    folder = runner.fit_dir(run, arm, seed)
    folder.mkdir(parents=True)
    (folder / "model.pt").write_bytes(f"weights of {arm} seed {seed}".encode())
    runner.write_json(folder / "report.json", {
        "arm": arm, "seed": seed, "fingerprint": f"fp-{arm}-{seed}", "model_sha256": sha(folder / "model.pt"),
        "recipe_sha256": "recipe", "added_crops": {"export": None if arm == "real_os" else arm, "added_rows": 0},
        "best_epoch": 9, "epochs_run": 30, "preflight_epoch_limit": preflight,
        "val_metrics_of_the_saved_weights": {"macro_f1": val_macro_f1}})
    (folder / "DONE").write_text("done\n")


def arguments(**values):
    return SimpleNamespace(**values)


def test_dose_choice_and_freeze_follow_the_plan_and_close_before_the_test(runner, tmp_path):
    run = tmp_path / "run"
    for seed, (low, high) in zip((42, 43, 44), ((0.50, 0.52), (0.51, 0.50), (0.49, 0.53))):
        fake_fit(runner, run, "real_os", seed, 0.48)
        fake_fit(runner, run, "syn_d1", seed, low)
        fake_fit(runner, run, "syn_d3", seed, high)
    choice = runner.command_choose_dose(arguments(run=str(run), arms=["syn_d1", "syn_d3"], seeds=["42", "43", "44"]))
    assert choice["chosen_arm"] == "syn_d3" and choice["candidates"]["syn_d1"]["mean"] == pytest.approx(0.5)
    assert "validation rows only" in choice["data_used"]
    # A tie takes the smaller dose (the first one listed).
    tie = tmp_path / "tie"
    for seed in (42, 43, 44):
        fake_fit(runner, tie, "syn_d1", seed, 0.5)
        fake_fit(runner, tie, "syn_d3", seed, 0.5)
    assert runner.command_choose_dose(arguments(run=str(tie), arms=["syn_d1", "syn_d3"], seeds=["42", "43", "44"]))["chosen_arm"] == "syn_d1"

    plan = tmp_path / "plan.md"
    plan.write_text("the plan\n")
    freeze_args = arguments(run=str(run), arms=["real_os", "syn_d3"], seeds=["42", "43", "44"], primary="syn_d3:real_os",
                            comparisons=["syn_d3:real_os"], plan=str(plan))
    freeze = runner.command_freeze(freeze_args)
    assert sorted(freeze["fits"]) == [f"{a}/seed{s}" for a in ("real_os", "syn_d3") for s in (42, 43, 44)]
    assert freeze["fits"]["syn_d3/seed42"]["model_sha256"] == sha(runner.fit_dir(run, "syn_d3", 42) / "model.pt")
    assert freeze["dose_choice"]["chosen_arm"] == "syn_d3" and freeze["plan_sha256"] == sha(plan)
    assert freeze["test_rows_expected"] == 1897 and freeze["comparisons"] == [["syn_d3", "real_os"]]
    with pytest.raises(FileExistsError, match="written once"):
        runner.command_freeze(freeze_args)

    # A shortened preflight fit, an unfinished fit and a checkpoint changed after its fit can never be frozen.
    other = tmp_path / "other"
    fake_fit(runner, other, "real_os", 42, 0.4, preflight=1)
    with pytest.raises(RuntimeError, match="preflight"):
        runner.command_freeze(arguments(run=str(other), arms=["real_os"], seeds=["42"], primary="a:b", comparisons=["a:b"], plan=None))
    with pytest.raises(FileNotFoundError, match="not finished"):
        runner.command_freeze(arguments(run=str(other), arms=["syn_d1"], seeds=["42"], primary="a:b", comparisons=["a:b"], plan=None))
    changed = tmp_path / "changed"
    fake_fit(runner, changed, "real_os", 42, 0.4)
    (runner.fit_dir(changed, "real_os", 42) / "model.pt").write_bytes(b"other weights")
    with pytest.raises(RuntimeError, match="changed after its fit"):
        runner.command_freeze(arguments(run=str(changed), arms=["real_os"], seeds=["42"], primary="a:b", comparisons=["a:b"], plan=None))


def test_the_test_command_is_gated_and_nothing_is_chosen_or_frozen_after_an_opening(runner, tmp_path):
    run = tmp_path / "run"
    for seed in (42, 43, 44):
        fake_fit(runner, run, "real_os", seed, 0.5)
    test_args = dict(run=str(run), vy_root=str(tmp_path / "vy"), vy_commit="x", recipe=str(tmp_path / "recipe.yaml"),
                     images_dir="images", sheet="sheet", resume_interrupted=False, dry_run_on_validation=False)
    with pytest.raises(runner.TestLocked, match="no freeze.json"):
        runner.command_test(arguments(unlock_test=True, **test_args))
    runner.command_freeze(arguments(run=str(run), arms=["real_os"], seeds=["42", "43", "44"], primary="a:b",
                                    comparisons=["a:b"], plan=None))
    with pytest.raises(runner.TestLocked, match="--unlock-test"):
        runner.command_test(arguments(unlock_test=False, **test_args))
    # After an opening was logged: a second run is refused, and so are a dose choice and a freeze.
    runner.write_json(run / "vy_eval" / runner.UNLOCK_LOG, [{"opened_at": "t"}])
    with pytest.raises(runner.TestLocked, match="did not finish"):
        runner.command_test(arguments(unlock_test=True, **test_args))
    with pytest.raises(runner.TestLocked):
        runner.command_choose_dose(arguments(run=str(run), arms=["real_os"], seeds=["42"]))
    (run / "vy_eval" / "freeze.json").unlink()
    with pytest.raises(runner.TestLocked):
        runner.command_freeze(arguments(run=str(run), arms=["real_os"], seeds=["42"], primary="a:b", comparisons=["a:b"], plan=None))
    runner.write_json(run / "vy_eval" / "freeze.json", {})
    runner.write_json(run / "vy_eval" / "test_done.json", {})
    with pytest.raises(runner.TestLocked, match="already scored"):
        runner.command_test(arguments(unlock_test=True, **dict(test_args, resume_interrupted=True)))


def test_summary_uses_her_macro_f1_and_resamples_participants(runner, tmp_path):
    run = tmp_path / "run"
    rng = np.random.default_rng(3)
    participants = np.repeat(np.arange(120), 4)                          # four joints per participant
    y_true = rng.choice(5, size=len(participants), p=[0.6, 0.15, 0.17, 0.04, 0.04])
    rows = pd.DataFrame({"sample_id": [f"s{i}" for i in range(len(y_true))], "patient_id": participants,
                         "joint": "DIP2", "kl_grade": y_true, "filename": "f.png"})
    accuracy = {"real_os": 0.6, "syn": 0.8}
    for arm in ("real_os", "syn"):
        for seed in (42, 43, 44):
            fake_fit(runner, run, arm, seed, 0.5)
            pred = np.where(rng.random(len(y_true)) < accuracy[arm], y_true, rng.choice(5, size=len(y_true)))
            table = rows.assign(pred=pred, **{f"p{g}": 0.2 for g in range(5)})
            folder = runner.fit_dir(run, arm, seed)
            table.to_csv(folder / "test_predictions.csv", index=False, lineterminator="\n")
            runner.write_json(folder / "test_metrics.json", {"predictions_sha256": sha(folder / "test_predictions.csv"),
                                                             "metrics": {"macro_f1": runner.macro_f1(y_true, pred)}})
    runner.command_freeze(arguments(run=str(run), arms=["real_os", "syn"], seeds=["42", "43", "44"], primary="syn:real_os",
                                    comparisons=["syn:real_os"], plan=None))
    summary = runner.command_summarize(arguments(run=str(run)))
    for arm in ("real_os", "syn"):
        for i, seed in enumerate((42, 43, 44)):
            pred = pd.read_csv(runner.fit_dir(run, arm, seed) / "test_predictions.csv")["pred"].to_numpy()
            ours = classification_metrics(y_true, pred)                 # this package's definition; all five grades occur
            assert summary["arms"][arm]["macro_f1"]["per_seed"][i] == pytest.approx(ours["macro_f1"], abs=1e-12)
            assert summary["arms"][arm]["f1_per_grade"]["KL3"]["per_seed"][i] == pytest.approx(ours["f1_per_grade"][3], abs=1e-12)
    comparison = summary["comparisons"][0]
    assert comparison["primary"] and comparison["difference_in_mean_macro_f1"] > 0.1
    low, high = comparison["ci95_participant_bootstrap"]
    assert low < comparison["difference_in_mean_macro_f1"] < high and not comparison["interval_includes_zero"]
    assert summary["test_participants"] == 120 and summary["bootstrap_resamples"] == 2000
    assert summary["table_markdown"].splitlines()[0] == "| Strategy | Macro F1 | KL1 F1 | KL3 F1 | KL4 F1 |"
    assert "no statistically clear difference" in summary["reading"]
    # Her metric counts a grade that nobody has and nobody predicts as F1 = 0 in the mean over five grades.
    assert runner.macro_f1(np.array([0, 0, 1, 1]), np.array([0, 0, 1, 0])) == pytest.approx((0.8 + 2 / 3) / 5)
    # A prediction file changed after it was written stops the summary.
    victim = runner.fit_dir(run, "syn", 42) / "test_predictions.csv"
    victim.write_text(victim.read_text().replace("s0,", "s0x,", 1))
    with pytest.raises(RuntimeError):
        runner.command_summarize(arguments(run=str(run)))


def test_the_recipe_is_the_teammates_job_flag_for_flag(runner):
    """The recipe file against the job script of her repository, when a clone of it is at hand (skipped otherwise)."""
    job = Path("/tmp/hoa-vy-split-review-20261127/jobs/eval_v5_clean_dn121_mt.qsub")
    recipe = runner.load_recipe(REPO / "configs" / "vy_eval" / "recipe_v5_dn121_mt.yaml")
    assert recipe["added_crop_flag_list"] == ["--synthetic-repeat-kl3", "1", "--synthetic-repeat-kl4", "1"]
    assert "--fast-gpu-loader" in recipe["flag_list"] and "--synthetic-manifest" not in recipe["flag_list"]
    if not job.exists():
        pytest.skip("the teammate's repository is not cloned on this machine")
    import shlex

    text = job.read_text().split("evaluation/run_downstream_eval.py", 1)[1].replace("\\\n", " ")
    hers = shlex.split(text)

    def pairs(tokens):
        out, i = {}, 0
        while i < len(tokens):
            values = []
            j = i + 1
            while j < len(tokens) and not tokens[j].startswith("--"):
                values.append(tokens[j])
                j += 1
            out[tokens[i]] = values
            i = j
        return out

    theirs, ours = pairs(hers), pairs(recipe["flag_list"])
    per_run = {"--data-config", "--config", "--output-dir", "--tag", "--seed", "--seed-tagged", "--save-checkpoint",
               "--synthetic-manifest", "--synthetic-repeat-kl3"}
    assert {k: v for k, v in theirs.items() if k not in per_run} == ours
    assert json.loads(json.dumps(ours))["--class-weights"] == ["1.0", "1.0", "1.0", "1.80", "2.10"]


# --------------------------------------------------------------------------- gates on validation edits


def test_edit_gates_keep_proximity_and_sharpness_apart_from_proxy_agreement(run):
    """The files `evaluate-edits` leaves are written by hand here (validation sources, no generator, nothing fitted)."""
    from hoagen.export import edit_gates

    paths = RunPaths(run)
    manifest, digest = paths.load_manifest_and_digest()
    val = select_rows(run, manifest, "val")
    sources = val[val["kl_v00"].astype(int).isin([0, 1])].sort_values("file").head(8).reset_index(drop=True)
    loaded = load_rows(run, sources)
    outputs = loaded.x.clone()
    for k in range(8):
        region = editable_region(run, "band_foreground", loaded.x[k: k + 1])[0, 0] >= 0.5
        outputs[k, 0][region] = (outputs[k, 0][region] + 0.06).clamp(-1, 1)        # a mild change inside the editable region
    edits = pd.DataFrame({
        "source_file": loaded.rows["file"], "source_pid": loaded.rows["pid"], "source_split": "val",
        "source_grade": loaded.rows["kl_v00"].astype(int), "target_grade": [3, 3, 3, 3, 4, 4, 4, 4], "seed": range(8),
        "repeat": 0, "proxy_predicted_grade": [3, 3, 0, 0, 4, 0, 0, 0],                 # the proxy "agrees" for 3 of 8
        "proxy_predicted_grade_of_source": loaded.rows["kl_v00"].astype(int),          # and never for an unedited source
        "distance_to_own_source": 0.02, "distance_to_nearest_training_crop": [0.2] * 7 + [0.01]})
    paths.evaluation.mkdir(parents=True)
    edits.to_csv(paths.evaluation / "edits.csv", index=False, lineterminator="\n")
    np.save(paths.evaluation / "edit_outputs.npy", outputs.numpy().astype(np.float16))
    settings = dict(default_settings(run), strength=0.45, guidance=3.0)
    write_json(paths.evaluation / "edit_metrics.json", {
        "manifest_sha256": digest, "settings": settings, "mask": "band_foreground",
        "judge": {"macro_f1": 0.5, "recall_per_grade": [0.9, 0.3, 0.6, 0.2, 0.4], "support_per_grade": [1, 1, 1, 1, 1]}})
    gates = edit_gates(run)
    assert gates["no_edit_control"]["proxy_agreement_of_the_unedited_sources"] == 0.0
    assert gates["no_edit_control"]["proxy_agreement_of_the_edits"] == pytest.approx(3 / 8)
    # One of eight edits is nearer to another training crop than to its source: over the 1% limit, whatever the proxy says.
    assert gates["gate_B_proximity"]["share_nearer_to_another_training_crop_than_to_own_source"] == pytest.approx(1 / 8)
    assert gates["gate_B_proximity"]["passed"] is False and "does not rule out" in gates["gate_B_proximity"]["what"]
    assert gates["gate_C_sharpness"]["passed"] is True and 0.5 <= gates["gate_C_sharpness"]["median_sharpness_ratio"] <= 2.0
    assert gates["passed"] is False
    assert gates["largest_change_outside_the_editable_region"] < 1e-3            # copies, up to the 16-bit storage
    assert set(gates["by_transition"]) == {f"KL{s}->KL{t}" for s, t in zip(edits["source_grade"], edits["target_grade"])}
    assert read_gates(paths)["manifest_sha256"] == digest
    # With every edit nearest to its own source the same edits pass both gates.
    edits["distance_to_nearest_training_crop"] = 0.2
    edits.to_csv(paths.evaluation / "edits.csv", index=False, lineterminator="\n")
    assert edit_gates(run)["passed"] is True
    # An evaluation that names a train crop as a source is not a validation report.
    edits.loc[0, "source_split"] = "train"
    edits.to_csv(paths.evaluation / "edits.csv", index=False, lineterminator="\n")
    with pytest.raises(LeakageError):
        edit_gates(run)


def read_gates(paths: RunPaths) -> dict:
    return json.loads((paths.evaluation / "gates.json").read_text())
