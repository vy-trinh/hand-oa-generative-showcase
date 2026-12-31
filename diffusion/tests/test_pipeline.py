"""End-to-end dry run on made-up data, and the leakage rules that span several stages.

The numbers a dry run prints are meaningless (cartoon pictures, a few hundred
optimizer steps). What is checked here is the plumbing and the safeguards.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from hoagen.bilevel import finite_difference_check
from hoagen.cli import main
from hoagen.config import load_config
from hoagen.data import TestLockedError, load_split
from hoagen.downstream import build_arm, evaluate_test, freeze_decisions, planned_comparisons
from hoagen.generate import LeakageError, load_editor, load_synthetic, plan_edits, run_plan
from hoagen.layout import RunPaths
from hoagen.rating import ITEM_COLUMNS, score_ratings
from hoagen.utils import read_json

pytestmark = pytest.mark.slow


def test_dry_run_completes_every_stage(smoke):
    result, cfg = smoke
    paths = RunPaths(cfg)
    assert result["ok"] is True
    for produced in (paths.manifest, paths.audit_json, paths.audit_md, paths.classifier / "best.pt",
                     paths.diffusion / "checkpoint.pt", paths.cvae / "checkpoint.pt", paths.tune / "screen.json",
                     paths.tune / "selected.json", paths.synthetic / "images.npy", paths.synthetic / "metadata.csv",
                     paths.downstream / "val_summary.json", paths.evaluation / "edit_metrics.json",
                     paths.rating / "rating_sheet.csv", paths.bilevel / "summary.json", paths.decisions,
                     paths.test / "test_metrics.json", paths.root / "report.json"):
        assert Path(produced).exists(), produced
    assert list(paths.evaluation.glob("grid_KL*_to_KL*.png"))
    # The second generator went through the same stages under its own variant name.
    assert (paths.root / "synthetic_cvae" / "images.npy").exists()
    assert (paths.root / "evaluation_cvae" / "edit_metrics.json").exists()
    assert result["steps"]["bilevel_check"]["passed"] is True
    assert result["steps"]["stages_not_done"] == []


def test_visit_probe_uses_no_test_participant_and_reports_by_grade_pair(smoke):
    _, cfg = smoke
    paths = RunPaths(cfg)
    probe = read_json(paths.visit_probe / "visit_probe.json")
    manifest = paths.load_manifest()
    chosen = manifest[manifest["usable"] & manifest["joint"].isin(list(cfg.data.joints)) & (manifest["split"] != "test")
                      & manifest["audit_kl_v06"].notna()]
    unchanged = chosen["kl_v00"] == chosen["audit_kl_v06"]
    assert probe["participants_used"] == "train and validation only"
    assert probe["probe_trained_on"]["unchanged_train_crops"] == int((unchanged & (chosen["split"] == "train")).sum())
    assert probe["changed_crops_scored"] == int((~unchanged).sum())
    assert set(probe["pooled"]) == {"one_grade_up", "two_or_more_grades_up", "any_change"}
    for name, pair in probe["by_grade_pair"].items():
        assert pair["changed_joints"] >= 5 and name.startswith("KL")


def test_synthetic_training_crops_come_from_train_participants_only(smoke):
    _, cfg = smoke
    paths = RunPaths(cfg)
    manifest = paths.load_manifest()
    meta = pd.read_csv(paths.synthetic / "metadata.csv")
    split_of = manifest.set_index("file")["split"]
    assert (meta["source_file"].map(split_of) == "train").all()
    held_out = set(manifest.loc[manifest["split"] != "train", "pid"])
    assert not (set(meta["source_pid"]) & held_out)
    # Explicit provenance for every crop, and only upward transitions that were asked for.
    assert {"source_file", "source_grade", "target_grade", "seed"} <= set(meta.columns)
    assert meta["seed"].is_unique
    asked = {tuple(t) for t in cfg.augment.transitions}
    assert set(zip(meta["source_grade"], meta["target_grade"])) <= asked
    assert (meta["target_grade"] > meta["source_grade"]).all()
    assert meta["target_grade"].value_counts().to_dict() == {int(k): int(v) for k, v in cfg.augment.add_per_grade.items()}
    assert (manifest.set_index("file").loc[meta["source_file"], "kl_v00"].astype(int).to_numpy() == meta["source_grade"].to_numpy()).all()


def test_a_synthetic_crop_can_be_regenerated_from_its_metadata(smoke):
    _, cfg = smoke
    paths = RunPaths(cfg)
    manifest = paths.load_manifest()
    meta = pd.read_csv(paths.synthetic / "metadata.csv")
    saved = np.load(paths.synthetic / "images.npy").astype(np.float32)
    summary = read_json(paths.synthetic / "summary.json")
    editor = load_editor(cfg, torch.device("cpu"), summary["settings"])
    _, again = run_plan(cfg, editor, manifest, meta.iloc[[0, 7, 30]])
    assert np.abs(again.numpy() - saved[[0, 7, 30]]).max() < 5e-3        # stored as 16-bit floats


def test_edits_of_held_out_crops_cannot_enter_training(smoke, tmp_path):
    _, cfg = smoke
    paths = RunPaths(cfg)
    manifest = paths.load_manifest()
    # The edits made for looking at come from validation sources and live in their own folder ...
    edits = pd.read_csv(paths.evaluation / "edits.csv")
    assert (edits["source_split"] == "val").all()
    assert not (set(edits["source_file"]) & set(pd.read_csv(paths.synthetic / "metadata.csv")["source_file"]))
    # ... and a "synthetic set" that points at a validation crop is rejected by the training loader.
    forged = tmp_path / "forged"
    shutil.copytree(paths.synthetic, forged)
    meta = pd.read_csv(forged / "metadata.csv")
    meta.loc[0, "source_file"] = manifest.loc[manifest["split"] == "val", "file"].iloc[0]
    meta.to_csv(forged / "metadata.csv", index=False)
    with pytest.raises(LeakageError):
        load_synthetic(cfg, manifest, forged)
    # A set generated under another split is rejected as well.
    stale = tmp_path / "stale"
    shutil.copytree(paths.synthetic, stale)
    (stale / "summary.json").write_text((stale / "summary.json").read_text().replace(paths.manifest_digest(), "0" * 64))
    with pytest.raises(LeakageError):
        load_synthetic(cfg, manifest, stale)
    # A plan that names a test crop cannot be executed: the pixel loader refuses test rows.
    test_rows = manifest[(manifest["split"] == "test") & manifest["usable"] & (manifest["kl_v00"] == 0)
                         & manifest["joint"].isin(list(cfg.data.joints))]
    plan = plan_edits(test_rows, [[0, 3]], {3: 2}, seed=1)
    with pytest.raises(TestLockedError):
        run_plan(cfg, load_editor(cfg, torch.device("cpu")), manifest, plan)


def test_arms_differ_only_in_their_sampling_pool(smoke):
    _, cfg = smoke
    paths = RunPaths(cfg)
    manifest = paths.load_manifest()
    train = load_split(cfg, manifest, "train")
    syn_x, syn_y, _ = load_synthetic(cfg, manifest)
    per_target = {int(k): int(v) for k, v in cfg.augment.add_per_grade.items()}
    built = {arm: build_arm(arm, train, (syn_x, syn_y), per_target, seed=0)
             for arm in ("real", "conv_aug", "oversample", "oversample_aug", "balanced", "synthetic", "synthetic_aug")}
    n = len(train)
    for arm, (x, y, _, augment, composition) in built.items():
        assert augment == arm.endswith("_aug")
        assert torch.equal(x[:n], train.x) and torch.equal(y[:n], train.y)        # real train crops, untouched
        assert composition["real_crops"] == n
    assert built["real"][0].shape[0] == n and len(built["real"][2]) == n
    # Oversampling repeats real crops; the synthetic arm adds new ones; both end with the same grade counts.
    assert built["oversample"][0].shape[0] == n and int(built["oversample"][2].max()) < n
    assert built["synthetic"][0].shape[0] == n + sum(per_target.values())
    assert built["oversample"][4]["pool_grade_counts"] == built["synthetic"][4]["pool_grade_counts"]
    assert built["synthetic"][4]["synthetic_crops"] == sum(per_target.values())
    counts = built["balanced"][4]["pool_grade_counts"]
    assert len(set(c for c in counts if c)) == 1
    summary = read_json(paths.downstream / "val_summary.json")
    budgets = {tuple(arm["steps_run"]) for arm in summary["arms"].values()}
    assert budgets == {tuple([int(cfg.classifier.steps)] * len(cfg.downstream.seeds))}   # same budget for all
    assert planned_comparisons(list(cfg.downstream.arms)) == [
        ("synthetic", "real"), ("synthetic", "oversample"), ("synthetic_aug", "conv_aug"),
        ("synthetic_aug", "oversample_aug")]


def test_the_test_split_opens_only_once_decisions_are_frozen_and_unchanged(smoke, tmp_path):
    _, cfg = smoke
    device = torch.device("cpu")
    with pytest.raises(TestLockedError):
        evaluate_test(cfg, device, unlock=False)
    # A changed setting after freezing invalidates the frozen decisions.
    changed = load_config(None, [f"run_dir={cfg.run_dir}"])                 # defaults differ from the smoke settings
    with pytest.raises(RuntimeError, match="configuration changed"):
        evaluate_test(changed, device, unlock=True)
    # Freezing again after the test split was opened is refused unless forced, and then it is recorded.
    with pytest.raises((FileExistsError, RuntimeError)):
        freeze_decisions(cfg)
    assert read_json(RunPaths(cfg).unlock_log), "every opening of the test split is logged"
    # In a run directory without decisions the test split stays shut even with the flag.
    fresh = load_config(None, [f"run_dir={tmp_path}"])
    with pytest.raises(TestLockedError, match="freeze"):
        evaluate_test(fresh, device, unlock=True)


def test_test_metrics_have_intervals_and_planned_comparisons(smoke):
    _, cfg = smoke
    result = read_json(RunPaths(cfg).test / "test_metrics.json")
    assert set(result["arms"]) == set(cfg.downstream.arms)
    for arm in result["arms"].values():
        lo, hi = arm["macro_f1"]["ci95_participant_bootstrap"]
        assert lo <= hi and len(arm["macro_f1"]["values"]) == len(cfg.downstream.seeds)
    assert [(c["treatment"], c["baseline"]) for c in result["planned_comparisons"]] == planned_comparisons(
        list(cfg.downstream.arms))
    assert sum(result["support_per_grade"]) == result["n_crops"]


def test_edit_evaluation_reports_proxy_and_preservation_separately(smoke):
    _, cfg = smoke
    metrics = read_json(RunPaths(cfg).evaluation / "edit_metrics.json")
    assert metrics["split"].startswith("validation")
    for entry in metrics["by_transition"].values():
        assert {"proxy_exact_agreement", "judge_recall_on_real_validation_crops_of_target_grade", "outside_band_ssim",
                "inside_band_change", "seed_spread_inside_band_rms",
                "outputs_closer_to_a_training_crop_than_to_own_source"} <= set(entry)
        assert entry["edits"] == entry["distinct_sources"] * int(cfg.evaluate.seeds_per_source)
    assert any("proxy" in c.lower() for c in metrics["caveats"])


def test_rating_packet_is_blinded_and_holds_no_ratings(smoke, tmp_path):
    _, cfg = smoke
    rating = RunPaths(cfg).rating
    status = read_json(rating / "STATUS.json")
    assert status["ratings_collected"] is False
    sheet = pd.read_csv(rating / "rating_sheet.csv", dtype=str)
    assert list(sheet.columns) == ITEM_COLUMNS and sheet.drop(columns="item_id").isna().all().all()
    key = pd.read_csv(rating / "key" / "key_items.csv", dtype=str)
    assert set(key["kind"]) == {"edit", "real"} and len(key) == len(sheet)
    # Nothing the reader sees says what an item is: names, page text, image format and size are uniform.
    names = sorted(p.name for p in (rating / "items").iterdir())
    assert names == [f"item_{i + 1:03d}.png" for i in range(len(key))]
    page = (rating / "index.html").read_text().lower()
    for giveaway in ("edit", "real", "kl", "grade", "synthetic", "seed"):
        assert giveaway not in page.replace("rating_sheet", "").replace("pairs_sheet", "")
    shapes = set()
    for name in names:
        with Image.open(rating / "items" / name) as image:
            shapes.add((image.size, image.mode))
            assert not image.info                                       # no text chunks or other metadata
    assert len(shapes) == 1
    assert not (rating / "items" / "key_items.csv").exists() and (rating / "key" / "README.txt").exists()
    # The scorer refuses an empty sheet: no rating, no result.
    with pytest.raises(ValueError, match="no ratings"):
        score_ratings(cfg, str(rating / "rating_sheet.csv"), str(rating / "pairs_sheet.csv"), "nobody")
    # With entries (typed in by this test, standing in for a person) it reports against the key.
    filled = sheet.copy()
    filled["perceived_kl_grade_0_to_4"] = ["3"] * len(filled)
    filled["realism_1_to_5"] = ["4"] * len(filled)
    filled["artifact_yes_no"] = ["no"] * len(filled)
    filled.to_csv(tmp_path / "filled.csv", index=False)
    scores = score_ratings(cfg, str(tmp_path / "filled.csv"), None, "unit-test")
    assert scores["edit_items"]["rated"] + scores["real_items"]["rated"] == len(filled)
    assert scores["edit_items"]["mean_realism"] == 4.0 and scores["edit_items"]["artifact_rate"] == 0.0


def test_bilevel_gradient_matches_finite_differences():
    for seed in (97, 3):
        check = finite_difference_check(seed=seed)
        assert check["passed"], check
        assert check["relative_error"] < 1e-4 and check["gradient_absent_without_synthetic_crops"]


def test_bilevel_step_reads_only_train_participants_and_keeps_the_original_checkpoint(smoke):
    _, cfg = smoke
    paths = RunPaths(cfg)
    summary = read_json(paths.bilevel / "summary.json")
    manifest = paths.load_manifest()
    chosen = manifest[manifest["usable"] & manifest["joint"].isin(list(cfg.data.joints)) & (manifest["split"] == "train")]
    assert summary["inner_train_crops"] == int((chosen["bilevel_role"] == "inner").sum())
    assert summary["outer_crops"] == int((chosen["bilevel_role"] == "outer").sum())
    assert summary["outer_steps_run"] >= 1 and all(h["gradient_norm"] > 0 for h in summary["history"])
    tuned = torch.load(paths.bilevel / "checkpoint.pt", map_location="cpu")
    original = torch.load(paths.diffusion / "checkpoint.pt", map_location="cpu")
    assert "bilevel_outer_steps" in tuned and "bilevel_outer_steps" not in original
    assert any(not torch.equal(tuned["ema"][k], original["ema"][k]) for k in original["ema"])
    # The tuned generator can be selected for editing through the configuration, as its own variant.
    variant = load_config(None, [f"run_dir={cfg.run_dir}", "augment.denoiser_checkpoint=bilevel/checkpoint.pt",
                                 "augment.variant=bilevel"])
    assert RunPaths(variant).synthetic.name == "synthetic_bilevel"


def test_configuration_rejects_typos_and_unsafe_settings(tmp_path):
    with pytest.raises(KeyError):
        load_config(None, ["difusion.steps=10"])
    with pytest.raises(ValueError):
        load_config(None, ["split.val_folds=[0]"])                      # fold 0 is already a test fold
    with pytest.raises(ValueError):
        load_config(None, ["augment.transitions=[[3,1]]"])              # not an upward transition
    with pytest.raises(ValueError):
        load_config(None, ["downstream.arms=[real,magic]"])
    assert load_config(None, ["diffusion.steps=7", "data.joints=[dip2,dip3]"]).diffusion.steps == 7


def test_command_line_runs_a_stage(fixture_data, tmp_path, capsys):
    overrides = ["--set", f"run_dir={tmp_path}", "--set", f"data.sheet={fixture_data['sheet']}",
                 "--set", f"data.image_dir={fixture_data['image_dir']}"]
    config = str(Path(__file__).resolve().parents[1] / "configs" / "smoke.yaml")
    assert main(["audit", "--config", config, *overrides]) == 0
    assert (tmp_path / "manifest.csv").exists() and (tmp_path / "config.resolved.yaml").exists()
    assert '"leakage_checks"' in capsys.readouterr().out
    assert main(["report", "--config", config, *overrides]) == 0
    report = read_json(tmp_path / "report.json")
    assert report["stages_done"] == ["audit"] and report["test_split_opened"] is False
