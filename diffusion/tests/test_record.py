"""Development cross-validation: fold pairs, participant exclusion, sampling, losses, pretrained weights, matched comparisons."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F
import yaml

from conftest import REPO, SMOKE_CONFIG
from hoagen import cv
from hoagen.config import check_denoiser_geometry, config_hash, load_config
from hoagen.data import load_rows
from hoagen.downstream import FROZEN_SECTIONS
from hoagen.layout import RunPaths
from hoagen.models import Classifier
from hoagen.provenance import LeakageError
from hoagen.resnet import (IMAGENET_MEAN, IMAGENET_STD, ImageNetClassifier, ResNet18, WeightsError,
                           load_imagenet_state)
from hoagen.train import predict_logits

TINY = ["record.steps=12", "record.eval_every=6", "record.batch_size=16", "record.warmup_steps=2",
        "record.bootstrap=40", "record.lr=1.0e-3"]


def record_cfg(cfg, *overrides):
    """The smoke configuration on the fixture with tiny cross-validation settings."""
    base = [f"run_dir={cfg.run_dir}", f"data.sheet={cfg.data.sheet}", f"data.image_dir={cfg.data.image_dir}"]
    return load_config(SMOKE_CONFIG, base + TINY + list(overrides))


def published_style_state(seed: int = 1) -> dict:
    """A state dictionary laid out like the published file: 1,000-class head, no ``num_batches_tracked`` entries."""
    torch.manual_seed(seed)
    return {k: v.clone() for k, v in ResNet18().state_dict().items() if not k.endswith("num_batches_tracked")}


def save_state(tmp_path: Path, state: dict) -> tuple[Path, str]:
    path = tmp_path / "weights.pth"
    torch.save(state, path)
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


# --------------------------------------------------------------------------- folds and participants


def test_a_test_fold_can_never_be_listed(cfg):
    with pytest.raises(ValueError, match="test fold"):
        record_cfg(cfg, "record.pairs=[[0, 3], [4, 5]]")
    with pytest.raises(ValueError, match="at most once"):
        record_cfg(cfg, "record.pairs=[[2, 3], [3, 4]]")
    changed = record_cfg(cfg)
    changed.record.pairs = [[1, 2], [3, 4]]            # altered after loading: the run-time check must still refuse
    with pytest.raises(LeakageError, match="test folds"):
        cv.check_pairs(changed)


def test_every_development_crop_is_held_out_exactly_once_and_no_test_row_is_read(cfg, audited):
    manifest, _ = audited
    c = record_cfg(cfg)
    rows = cv.development_rows(c, manifest, c.data.joints)
    assert not (rows["split"] == "test").any()
    assert set(rows["fold"]) == {2, 3, 4, 5, 6, 7, 8, 9}
    expected = manifest[manifest["usable"] & manifest["joint"].isin(c.data.joints) & (manifest["split"] != "test")]
    assert len(rows) == len(expected)
    times_scored = np.zeros(len(rows), int)
    for pair in cv.check_pairs(c):
        train, score = cv.split_for_pair(rows, pair, c.data.joints, c.data.joints)
        assert not set(train) & set(score)
        assert not set(rows.loc[train, "group_id"]) & set(rows.loc[score, "group_id"])
        assert not set(rows.loc[train, "pid"]) & set(rows.loc[score, "pid"])
        assert set(rows.loc[score, "fold"]) == set(pair)
        assert not set(rows.loc[train, "fold"]) & set(pair)
        times_scored[score] += 1
    assert (times_scored == 1).all()


def test_only_the_scored_joints_are_held_out_and_only_the_training_joints_are_trained_on(cfg, audited):
    manifest, _ = audited
    c = record_cfg(cfg)
    rows = cv.development_rows(c, manifest, ["dip2", "dip3"])
    train, score = cv.split_for_pair(rows, (2, 3), ["dip2", "dip3"], ["dip2"])
    assert set(rows.loc[score, "joint"]) == {"dip2"}
    assert set(rows.loc[train, "joint"]) == {"dip2", "dip3"}


@pytest.mark.parametrize("column", ["group_id", "pid", "pixel_sha256"])
def test_a_participant_or_an_identical_image_on_both_sides_is_refused(cfg, audited, column):
    manifest, _ = audited
    c = record_cfg(cfg)
    rows = cv.development_rows(c, manifest, c.data.joints).copy()
    held = rows.index[rows["fold"].isin([2, 3])][0]
    other = rows.index[~rows["fold"].isin([2, 3])][0]
    rows.loc[held, column] = rows.loc[other, column]
    with pytest.raises(LeakageError, match=column):
        cv.split_for_pair(rows, (2, 3), c.data.joints, c.data.joints)


def test_sampling_pool_repeats_grades_by_their_multiplier():
    labels = np.array([0, 0, 0, 3, 3, 4, 1])
    pool = cv.sampling_pool(labels, {3: 2, 4: 3})
    assert len(pool) == 7 + 2 + 2
    assert np.bincount(pool, minlength=7).tolist() == [1, 1, 1, 2, 2, 3, 1]
    assert np.array_equal(cv.sampling_pool(labels, {}), np.arange(7))
    assert np.array_equal(cv.sampling_pool(labels, {3: 1}), np.arange(7))
    with pytest.raises(ValueError):
        cv.sampling_pool(labels, {3: 0})


# --------------------------------------------------------------------------- losses


def test_class_weights_follow_inverse_square_root_frequency():
    labels = np.repeat([0, 1, 3, 4], [100, 25, 4, 1])
    weights = cv.class_weights(labels)
    assert weights[2] == 0.0                                   # a grade that never occurs gets no weight
    present = weights[[0, 1, 3, 4]]
    assert np.isclose(present.mean(), 1.0)
    assert np.allclose(present / present[0], [1.0, 2.0, 5.0, 10.0])


def test_weighted_cross_entropy_is_the_weighted_mean_of_the_per_crop_losses(cfg):
    torch.manual_seed(0)
    logits, target = torch.randn(40, 5), torch.randint(0, 5, (40,))
    c = record_cfg(cfg, "record.loss=weighted_ce")
    loss_fn, outputs, _, _, info = cv.make_loss(c.record, target.numpy(), torch.device("cpu"))
    weights = torch.tensor(info["class_weights"], dtype=torch.float32)
    per_crop = F.cross_entropy(logits, target, reduction="none")
    assert outputs == 5
    assert torch.isclose(loss_fn(logits, target), (weights[target] * per_crop).sum() / weights[target].sum(), atol=1e-6)


def test_focal_loss_values():
    torch.manual_seed(0)
    logits, target = torch.randn(30, 5), torch.randint(0, 5, (30,))
    ones = torch.ones(5)
    assert torch.isclose(cv.focal_loss(logits, target, 0.0, ones), F.cross_entropy(logits, target), atol=1e-6)
    assert cv.focal_loss(logits, target, 2.0, ones) < F.cross_entropy(logits, target)
    # One crop whose true grade gets probability 1/2: loss = alpha * (1/2)**gamma * ln 2.
    even = torch.tensor([[0.0, 0.0, -1e9, -1e9, -1e9]])
    alpha = torch.tensor([0.8, 0.8, 0.8, 1.6, 1.44])
    assert torch.isclose(cv.focal_loss(even, torch.tensor([1]), 2.94, alpha),
                         torch.tensor(0.8 * 0.5 ** 2.94 * np.log(2.0), dtype=torch.float32), atol=1e-6)


def test_corn_probabilities_and_rule():
    torch.manual_seed(0)
    logits = torch.randn(200, 4) * 3
    probabilities = cv.corn_probabilities(logits)
    assert probabilities.shape == (200, 5)
    assert (probabilities >= 0).all()
    assert torch.allclose(probabilities.sum(1), torch.ones(200), atol=1e-6)
    above = probabilities.flip(1).cumsum(1).flip(1)[:, 1:]          # P(grade > k) from the grade probabilities
    assert torch.equal(cv.corn_predict(logits), (above > 0.5).sum(1))
    assert cv.corn_predict(torch.full((1, 4), 20.0)).item() == 4
    assert cv.corn_predict(torch.full((1, 4), -20.0)).item() == 0
    assert cv.corn_predict(torch.tensor([[20.0, 20.0, -20.0, 20.0]])).item() == 2   # a later "yes" cannot undo a "no"


def test_corn_loss_trains_each_output_only_on_the_crops_that_reach_it():
    logits = torch.zeros(3, 4, requires_grad=True)
    target = torch.tensor([0, 2, 4])
    cv.corn_loss(logits, target).backward()
    gradient = logits.grad
    assert (gradient[0, 1:] == 0).all() and gradient[0, 0] != 0        # grade 0 only tells output 0 anything
    assert (gradient[1, 3] == 0) and (gradient[1, :3] != 0).all()      # grade 2 reaches outputs 0, 1 and 2
    assert (gradient[2] != 0).all()
    right = torch.tensor([[-20.0, 0.0, 0.0, 0.0], [20.0, 20.0, -20.0, 0.0], [20.0, 20.0, 20.0, 20.0]])
    assert cv.corn_loss(right, target) < 1e-6


def test_ordinal_recipe_uses_four_outputs(cfg):
    c = record_cfg(cfg, "record.loss=corn")
    _, outputs, _, _, info = cv.make_loss(c.record, np.array([0, 1, 2, 3, 4]), torch.device("cpu"))
    assert outputs == 4 and info["loss"] == "corn"
    model, _ = cv.build_model(c, outputs)
    assert model(torch.zeros(2, 1, 32, 32)).shape == (2, 4)


# --------------------------------------------------------------------------- pretrained weights


def test_resnet18_has_the_published_layout():
    state = ResNet18().state_dict()
    assert len(state) == 122
    assert len(published_style_state()) == 102                         # the published file has 102 entries
    assert state["conv1.weight"].shape == (64, 3, 7, 7)
    assert state["layer2.0.downsample.0.weight"].shape == (128, 64, 1, 1)
    assert state["layer4.1.bn2.running_var"].shape == (512,)
    assert state["fc.weight"].shape == (1000, 512)
    assert sum(p.numel() for p in ResNet18().parameters()) == 11_689_512


def test_pretrained_weights_are_loaded_and_the_head_is_new(tmp_path):
    path, sha = save_state(tmp_path, published_style_state())
    state, digest = load_imagenet_state(path, sha)
    assert digest == sha
    torch.manual_seed(7)
    model = ImageNetClassifier(5, state)
    loaded = model.backbone.state_dict()
    for key, value in state.items():
        if not key.startswith("fc."):
            assert torch.equal(loaded[key], value), key
    assert model.backbone.fc.weight.shape == (5, 512)
    torch.manual_seed(8)
    other = ImageNetClassifier(5, state)
    assert torch.equal(other.backbone.conv1.weight, model.backbone.conv1.weight)     # same pretrained body
    assert not torch.equal(other.backbone.fc.weight, model.backbone.fc.weight)       # head depends on the seed
    torch.manual_seed(7)
    scratch = ImageNetClassifier(5)
    assert not torch.equal(scratch.backbone.conv1.weight, model.backbone.conv1.weight)


def test_a_weights_file_that_is_not_the_recorded_one_is_refused(tmp_path):
    path, sha = save_state(tmp_path, published_style_state())
    with pytest.raises(WeightsError, match="SHA-256"):
        load_imagenet_state(path, "0" * 64)
    with pytest.raises(WeightsError, match="pinned"):
        load_imagenet_state(path, "")
    with pytest.raises(WeightsError, match="not found"):
        load_imagenet_state(tmp_path / "absent.pth", sha)
    incomplete = published_style_state()
    del incomplete["layer3.0.conv1.weight"]
    with pytest.raises(WeightsError, match="do not fit"):
        ImageNetClassifier(5, incomplete)


def test_input_mapping_is_the_imagenet_normalisation_without_resizing():
    model = ImageNetClassifier(5)
    mean, std = torch.tensor(IMAGENET_MEAN), torch.tensor(IMAGENET_STD)
    grey = model.prepare(torch.zeros(2, 1, 20, 24))                    # 0 in [-1, 1] is mid-grey, 0.5 in [0, 1]
    assert grey.shape == (2, 3, 20, 24)
    assert torch.allclose(grey[0, :, 0, 0], (0.5 - mean) / std, atol=1e-6)
    white = model.prepare(torch.ones(1, 1, 8, 8))
    assert torch.allclose(white[0, :, 3, 3], (1.0 - mean) / std, atol=1e-6)
    picture = torch.rand(1, 1, 16, 16) * 2 - 1
    restored = model.prepare(picture) * std.view(1, 3, 1, 1) + mean.view(1, 3, 1, 1)
    assert torch.allclose(restored, ((picture + 1) / 2).expand(-1, 3, -1, -1), atol=1e-6)    # no pixel moved
    with pytest.raises(ValueError):
        model.prepare(torch.zeros(1, 3, 8, 8))


def test_network_equals_torchvision_resnet18():
    torchvision = pytest.importorskip("torchvision")
    state = published_style_state(3)
    reference = torchvision.models.resnet18(weights=None)
    reference.load_state_dict(state, strict=True)
    ours = ResNet18()
    ours.load_state_dict(state, strict=True)
    x = torch.randn(4, 3, 180, 180)
    reference.eval(), ours.eval()
    with torch.no_grad():
        assert torch.allclose(ours(x), reference(x), atol=1e-5)
    reference.train(), ours.train()
    assert torch.allclose(ours(x), reference(x), atol=1e-5)


# --------------------------------------------------------------------------- fitting and reporting


@pytest.fixture(scope="module")
def fitted(cfg, audited, tmp_path_factory):
    """Two tiny recipes on the fixture: T on dip2+dip3 with two seeds, U on dip2 only. Plus one ResNet-18 fit."""
    device = torch.device("cpu")
    runs = {}
    for seed in (0, 1):
        runs[("T", seed)] = cv.run_recipe(record_cfg(cfg, "record.name=T", f"seed={seed}"), device)
    runs[("U", 0)] = cv.run_recipe(record_cfg(cfg, "record.name=U", "data.joints=[dip2]", "record.augment=false",
                                              "record.sample_multipliers={3: 2, 4: 3}"), device)
    path, sha = save_state(tmp_path_factory.mktemp("weights"), published_style_state())
    resnet = record_cfg(cfg, "record.name=R", "record.arch=resnet18", "record.pretrained=true",
                        f"record.weights_path={path}", f"record.weights_sha256={sha}",
                        "record.weights_source=test", "record.steps=3", "record.eval_every=3")
    runs[("R", 0)] = cv.run_recipe(resnet, device, only_pairs=["2-3"])
    return {"runs": runs, "weights_sha256": sha, "root": Path(cfg.run_dir)}


def test_each_fit_scores_its_held_out_pair_with_the_last_step_weights(cfg, audited, fitted):
    manifest, _ = audited
    c = record_cfg(cfg, "record.name=T")
    digest = RunPaths(c).manifest_digest()
    test_files = set(manifest.loc[manifest["split"] == "test", "file"])
    scored = []
    for pair in cv.check_pairs(c):
        folder = fitted["root"] / "cv" / "T" / "seed0" / f"pair_{cv.pair_name(pair)}"
        summary = cv.read_json(folder / "summary.json")
        table = pd.read_csv(folder / "predictions.csv")
        assert summary["evaluation"] == cv.DEVELOPMENT_NOTE
        assert summary["checkpoint_rule"] == cv.CHECKPOINT_RULE
        assert summary["history"][-1]["step"] == summary["steps"] == 12
        assert summary["manifest_sha256"] == digest
        assert summary["participants_on_both_sides"] == 0
        assert summary["held_out_folds"] == list(pair) and not set(summary["training_folds"]) & set(pair)
        assert set(summary["training_folds"]) == {2, 3, 4, 5, 6, 7, 8, 9} - set(pair)
        assert summary["held_out_crops"] == len(table) == sum(summary["held_out_grade_counts"])
        assert set(table["fold"]) == set(pair) and not set(table["file"]) & test_files
        assert np.allclose(table[[f"p{g}" for g in range(5)]].sum(axis=1), 1.0, atol=1e-4)
        scored += list(table["file"])
    expected = cv.development_rows(c, manifest, c.data.joints)
    assert sorted(scored) == sorted(expected["file"])                   # each development crop once, none twice

    # The stored weights are the ones that produced the stored predictions.
    folder = fitted["root"] / "cv" / "T" / "seed0" / "pair_2-3"
    saved = torch.load(folder / "final.pt", map_location="cpu")
    assert saved["step"] == 12 and saved["manifest_sha256"] == digest and saved["held_out_folds"] == [2, 3]
    model = Classifier(int(c.classifier.width))
    model.load_state_dict(saved["state"])
    table = pd.read_csv(folder / "predictions.csv")
    rows = expected[expected["file"].isin(table["file"])].set_index("file").loc[table["file"]].reset_index()
    again = predict_logits(model, load_rows(c, rows).x, torch.device("cpu")).argmax(1).numpy()
    assert np.array_equal(again, table["pred"].to_numpy())
    assert cv._sha(folder / "final.pt") == cv.read_json(folder / "summary.json")["final_weights_sha256"]


def test_sampling_multipliers_and_pretrained_weights_are_recorded(fitted):
    u = cv.read_json(fitted["root"] / "cv" / "U" / "seed0" / "pair_4-5" / "summary.json")
    counts, pool = u["train_grade_counts"], u["pool_grade_counts"]
    assert pool == [counts[0], counts[1], counts[2], 2 * counts[3], 3 * counts[4]]
    assert u["sampling_pool"] == sum(pool) and u["train_joints"] == ["dip2"]
    r = cv.read_json(fitted["root"] / "cv" / "R" / "seed0" / "pair_2-3" / "summary.json")
    assert r["model"]["weights_sha256"] == fitted["weights_sha256"]
    assert r["model"]["initialisation"].startswith("ImageNet") and r["parameters"] == 11_179_077
    assert not (fitted["root"] / "cv" / "R" / "seed0" / "pair_4-5").exists()        # only the requested pair ran


def test_report_names_its_scopes_and_compares_on_identical_images(cfg, fitted, tmp_path):
    batch = tmp_path / "batch.yaml"
    batch.write_text(yaml.safe_dump({
        "name": "unit", "runs": [{"recipe": "T", "seeds": [0, 1]}, {"recipe": "U", "seeds": [0]},
                                 {"recipe": "missing", "seeds": [0]}],
        "comparisons": [{"treatment": "T", "baseline": "U", "scope": "dip2"},
                        {"treatment": "T", "baseline": "T", "scope": "dip2+dip3"},
                        {"treatment": "T", "baseline": "missing", "scope": "dip2"}]}))
    c = record_cfg(cfg, "record.name=T")
    report = cv.report_batch(c, batch)
    assert report["evaluation"] == cv.DEVELOPMENT_NOTE and report["fits_done"] == 12
    assert [m["recipe"] for m in report["not_finished"]] == ["missing"]
    t, u = report["recipes"]["T"], report["recipes"]["U"]
    assert set(t["scopes"]) == {"dip2+dip3", "dip2"} and set(u["scopes"]) == {"dip2"}
    assert t["scopes"]["dip2"]["crops"] == u["scopes"]["dip2"]["crops"]
    assert t["scopes"]["dip2+dip3"]["crops"] > t["scopes"]["dip2"]["crops"]
    assert len(t["scopes"]["dip2"]["macro_f1"]["per_seed"]) == 2
    low, high = t["scopes"]["dip2+dip3"]["macro_f1"]["ci95_participant_bootstrap"]
    assert low <= high
    assert set(t["scopes"]["dip2"]["macro_f1_per_held_out_pair"]) == {"2-3", "4-5", "6-7", "8-9"}
    matched, same, unfinished = report["comparisons"]
    assert matched["scope"] == "dip2" and matched["crops"] == u["scopes"]["dip2"]["crops"]
    assert np.isclose(matched["difference"], t["scopes"]["dip2"]["macro_f1"]["mean"]
                      - u["scopes"]["dip2"]["macro_f1"]["mean"])
    assert same["difference"] == 0.0 and same["ci95_participant_bootstrap"] == [0.0, 0.0]   # a recipe against itself
    assert "not_computed" in unfinished
    assert (fitted["root"] / "cv_report_unit.json").exists()


def current_manifest(cfg):
    return RunPaths(record_cfg(cfg)).load_manifest_and_digest()


def test_a_comparison_on_images_one_side_did_not_score_is_refused(cfg, fitted):
    pairs = cv.check_pairs(record_cfg(cfg))
    manifest, digest = current_manifest(cfg)
    _, t = cv.summarise_recipe(fitted["root"], "T", [0], pairs, 10, manifest, digest)
    _, u = cv.summarise_recipe(fitted["root"], "U", [0], pairs, 10, manifest, digest)
    with pytest.raises(ValueError, match="same crops"):
        cv.compare(t, u, "dip2+dip3", pairs, 10)
    # Same file names but another participant behind one of them: not the same images either.
    altered = {0: u[0].copy()}
    altered[0].loc[0, "pid"] = altered[0].loc[1, "pid"] if altered[0].loc[0, "pid"] != altered[0].loc[1, "pid"] else -1
    with pytest.raises(ValueError, match="identical participants"):
        cv.compare(u, altered, "dip2", pairs, 10)


def copy_of(fitted, tmp_path, recipe: str) -> Path:
    import shutil

    copy = tmp_path / "run"
    shutil.copytree(fitted["root"] / "cv" / recipe, copy / "cv" / recipe)
    return copy


def rewrite(folder: Path, change) -> None:
    """Change predictions.csv and bring the recorded file hash up to date, as a careless re-export would."""
    table = pd.read_csv(folder / "predictions.csv")
    change(table)
    table.to_csv(folder / "predictions.csv", index=False)
    summary = cv.read_json(folder / "summary.json")
    summary["predictions_sha256"] = cv._sha(folder / "predictions.csv")
    cv.write_json(folder / "summary.json", summary)


def test_predictions_changed_after_the_fit_are_refused(cfg, fitted, tmp_path):
    copy = copy_of(fitted, tmp_path, "U")
    target = copy / "cv" / "U" / "seed0" / "pair_2-3" / "predictions.csv"
    table = pd.read_csv(target)
    table.loc[0, "pred"] = (table.loc[0, "pred"] + 1) % 5
    table.to_csv(target, index=False)
    manifest, digest = current_manifest(cfg)
    with pytest.raises(ValueError, match="changed after"):
        cv.load_predictions(copy, "U", 0, cv.check_pairs(record_cfg(cfg)), manifest, digest)


def test_fits_made_under_another_manifest_are_not_combined(cfg, fitted, tmp_path):
    copy = copy_of(fitted, tmp_path, "U")
    manifest, digest = current_manifest(cfg)
    pairs = cv.check_pairs(record_cfg(cfg))
    cv.load_predictions(copy, "U", 0, pairs, manifest, digest)                  # untouched copy is accepted
    with pytest.raises(LeakageError, match="another manifest"):
        cv.load_predictions(copy, "U", 0, pairs, manifest, "f" * 64)
    summary_path = copy / "cv" / "U" / "seed0" / "pair_6-7" / "summary.json"
    summary = cv.read_json(summary_path)
    summary["manifest_sha256"] = "0" * 64
    cv.write_json(summary_path, summary)
    with pytest.raises(LeakageError, match="another manifest"):
        cv.load_predictions(copy, "U", 0, pairs, manifest, digest)


@pytest.mark.parametrize("column", ["kl_v00", "pid", "group_id", "joint", "fold"])
def test_scored_crops_must_be_the_crops_the_manifest_describes(cfg, fitted, tmp_path, column):
    copy = copy_of(fitted, tmp_path, "U")
    manifest, digest = current_manifest(cfg)
    pairs = cv.check_pairs(record_cfg(cfg))

    def change(table):
        if column == "kl_v00":
            table.loc[0, column] = (table.loc[0, column] + 1) % 5
        elif column == "joint":
            table.loc[0, column] = "dip3"
        elif column == "fold":
            table.loc[0, column] = 5
        else:
            table.loc[0, column] = table.loc[len(table) - 1, column]
            assert table.loc[0, column] != pd.read_csv(folder / "predictions.csv").loc[0, column]

    folder = copy / "cv" / "U" / "seed0" / "pair_2-3"
    rewrite(folder, change)
    with pytest.raises(LeakageError, match=f"'{column}'"):
        cv.load_predictions(copy, "U", 0, pairs, manifest, digest)


def test_a_test_crop_among_the_scored_crops_is_refused(cfg, fitted):
    manifest, digest = current_manifest(cfg)
    pairs = cv.check_pairs(record_cfg(cfg))
    table, _ = cv.load_predictions(fitted["root"], "U", 0, pairs, manifest, digest)
    marked = manifest.copy()
    marked.loc[marked["file"] == table.loc[0, "file"], "split"] = "test"
    with pytest.raises(LeakageError, match="test crop"):
        cv.check_identity(table, marked, "U seed 0")
    with pytest.raises(LeakageError, match="not in the manifest"):
        cv.check_identity(table, manifest[manifest["file"] != table.loc[0, "file"]], "U seed 0")


def test_a_finished_fit_is_never_overwritten(cfg, fitted):
    root = fitted["root"]
    folder = root / "cv" / "T" / "seed0" / "pair_2-3"
    before = {name: (cv._sha(folder / name), (folder / name).stat().st_mtime_ns)
              for name in ("summary.json", "predictions.csv", "final.pt")}
    log = root / "cv" / f"attempts.{__import__('socket').gethostname()}.jsonl"
    lines_before = len(log.read_text().splitlines())
    assert lines_before >= 13                                           # one line per finished fit of the fixture

    again = cv.run_recipe(record_cfg(cfg, "record.name=T", "seed=0"), torch.device("cpu"))
    assert len(again["fits"]) == 4 and all("skipped" in fit for fit in again["fits"])
    changed = record_cfg(cfg, "record.name=T", "seed=0", "record.steps=13")
    with pytest.raises(FileExistsError, match="never overwritten"):
        cv.run_recipe(changed, torch.device("cpu"))
    with pytest.raises(FileExistsError, match="never overwritten"):
        cv.run_recipe(record_cfg(cfg, "record.name=T", "seed=0", "data.joints=[dip2]"), torch.device("cpu"))
    after = {name: (cv._sha(folder / name), (folder / name).stat().st_mtime_ns) for name in before}
    assert after == before
    assert len(log.read_text().splitlines()) == lines_before            # skipped and refused runs add no attempt

    # The changed recipe is welcome under a new name, and both attempts stay on disk.
    renamed = cv.run_recipe(record_cfg(cfg, "record.name=T-13steps", "seed=0", "record.steps=13"),
                            torch.device("cpu"), only_pairs=["2-3"])
    assert "skipped" not in renamed["fits"][0] and folder.exists()
    assert (root / "cv" / "T-13steps" / "seed0" / "pair_2-3" / "summary.json").exists()
    assert len(log.read_text().splitlines()) == lines_before + 1


def test_an_unfinished_folder_is_set_aside_not_trusted(cfg, fitted):
    root = fitted["root"]
    folder = root / "cv" / "W" / "seed0" / "pair_4-5"
    folder.mkdir(parents=True)
    (folder / "predictions.csv").write_text("left over from a fit that died\n")
    done = cv.run_recipe(record_cfg(cfg, "record.name=W"), torch.device("cpu"), only_pairs=["4-5"])
    assert "skipped" not in done["fits"][0]
    assert (folder / "summary.json").exists() and len(pd.read_csv(folder / "predictions.csv")) > 1
    aside = list(folder.parent.glob("pair_4-5.unfinished_*"))
    assert len(aside) == 1 and (aside[0] / "predictions.csv").read_text().startswith("left over")


def test_fit_fingerprint_covers_what_defines_a_fit(cfg):
    base = record_cfg(cfg, "record.name=T")
    digest = "a" * 64
    reference = cv.fit_fingerprint(base, digest, 0, (2, 3))
    assert reference == cv.fit_fingerprint(record_cfg(cfg, "record.name=T", "record.bootstrap=7"), digest, 0, (2, 3))
    others = [cv.fit_fingerprint(base, digest, 1, (2, 3)), cv.fit_fingerprint(base, digest, 0, (4, 5)),
              cv.fit_fingerprint(base, "b" * 64, 0, (2, 3))]
    for override in ("record.steps=13", "record.lr=2.0e-3", "record.loss=focal", "record.augment=false",
                     "record.sample_multipliers={4: 2}", "data.joints=[dip2]", "data.image_size=64",
                     "classifier.aug_rotate_deg=3.0", "classifier.width=16", "record.name=T2"):
        others.append(cv.fit_fingerprint(record_cfg(cfg, "record.name=T", override), digest, 0, (2, 3)))
    assert reference not in others and len(set(others)) == len(others)


# --------------------------------------------------------------------------- configuration


def test_record_settings_do_not_change_the_frozen_hash_of_the_main_pipeline():
    base = load_config(str(REPO / "configs" / "dip2.yaml"))
    assert config_hash(base, FROZEN_SECTIONS) == "f81e85ca6f7f21ee"     # the hash frozen in the full run of 2026-11-23
    changed = load_config(str(REPO / "configs" / "dip2.yaml"), ["record.name=X", "record.arch=resnet18"])
    assert config_hash(changed, FROZEN_SECTIONS) == "f81e85ca6f7f21ee"


def test_native_size_loads_but_a_denoiser_at_that_size_is_refused(cfg):
    odd = record_cfg(cfg, "data.image_size=31")                         # fine for a classifier
    with pytest.raises(ValueError, match="divisible"):
        check_denoiser_geometry(odd)
    check_denoiser_geometry(record_cfg(cfg))


def test_the_pilot_recipes_are_the_reviewed_ones():
    recipes = {name: load_config(str(REPO / "configs" / "record" / f"{name}.yaml")) for name in "ABCDEF"}
    dip = ["dip2", "dip3", "dip4", "dip5"]
    a, b, c, d, e, f = (recipes[n] for n in "ABCDEF")
    assert (a.record.arch, a.data.image_size, list(a.data.joints), a.record.steps, a.record.augment, a.record.lr) == \
        ("small", 128, ["dip2"], 3000, False, 1.0e-3)
    assert (b.record.arch, b.record.pretrained, b.data.image_size, list(b.data.joints), b.record.steps,
            b.record.augment, b.record.loss) == ("resnet18", True, 180, dip, 1500, True, "ce")
    assert len(b.record.weights_sha256) == 64 and b.record.weights_sha256.startswith("f37072fd")
    assert b.record.weights_path.endswith("resnet18-f37072fd.pth")
    assert (c.record.pretrained, c.record.steps) == (False, 4500)
    assert list(d.data.joints) == ["dip2"] and e.data.image_size == 128
    assert dict(f.record.sample_multipliers) == {3: 2, 4: 3} and dict(b.record.sample_multipliers) == {}

    def differences(other):
        keys = set(b.record) | set(other.record)
        return {k for k in keys if b.record.get(k) != other.record.get(k)} | \
            {f"data.{k}" for k in b.data if b.data[k] != other.data[k]}

    assert differences(c) == {"name", "pretrained", "weights_path", "weights_sha256", "weights_source", "steps"}
    assert differences(d) == {"name", "data.joints"}
    assert differences(e) == {"name", "data.image_size"}
    assert differences(f) == {"name", "sample_multipliers"}
    for recipe in recipes.values():
        assert [list(p) for p in recipe.record.pairs] == [[2, 3], [4, 5], [6, 7], [8, 9]]
        assert list(recipe.split.test_folds) == [0, 1]
    batch = cv.load_batch(REPO / "configs" / "record" / "batch_pilot.yaml")
    assert sum(len(run["seeds"]) for run in batch["runs"]) * 4 == batch["max_fits"] == 32


# --------------------------------------------------------------------------- recipe options (off by default)


def test_resnet34_and_resnet50_have_the_published_layout():
    from hoagen.resnet import ResNet

    r34, r50 = ResNet("resnet34"), ResNet("resnet50")
    assert sum(p.numel() for p in r34.parameters()) == 21_797_672
    assert sum(p.numel() for p in r50.parameters()) == 25_557_032
    s34, s50 = r34.state_dict(), r50.state_dict()
    assert s34["layer3.5.conv2.weight"].shape == (256, 256, 3, 3) and s34["fc.weight"].shape == (1000, 512)
    assert s50["layer1.0.conv3.weight"].shape == (256, 64, 1, 1)
    assert s50["layer1.0.downsample.0.weight"].shape == (256, 64, 1, 1)
    assert s50["layer2.0.conv2.weight"].shape == (128, 128, 3, 3) and s50["layer4.2.bn3.weight"].shape == (2048,)
    assert s50["fc.weight"].shape == (1000, 2048)
    assert ImageNetClassifier(5, arch="resnet50")(torch.zeros(2, 1, 64, 64)).shape == (2, 5)
    with pytest.raises(ValueError):
        ResNet("resnet101")


@pytest.mark.parametrize("arch", ["resnet18", "resnet34", "resnet50"])
def test_every_resnet_equals_torchvision(arch):
    torchvision = pytest.importorskip("torchvision")
    from hoagen.resnet import ResNet

    torch.manual_seed(5)
    ours = ResNet(arch)
    reference = getattr(torchvision.models, arch)(weights=None)
    reference.load_state_dict(ours.state_dict(), strict=True)
    x = torch.randn(2, 3, 96, 96)
    ours.eval(), reference.eval()
    with torch.no_grad():
        assert torch.allclose(ours(x), reference(x), atol=1e-5)


def test_options_are_validated(cfg):
    with pytest.raises(ValueError, match="ema_decay"):
        record_cfg(cfg, "record.ema_decay=1.0")
    with pytest.raises(ValueError, match="record.arch"):
        record_cfg(cfg, "record.arch=resnet101")
    with pytest.raises(ValueError, match="pretrained"):
        record_cfg(cfg, "record.pretrained=true")
    defaults = record_cfg(cfg)
    assert defaults.record.ema_decay == 0.0 and defaults.record.tta_hflip is False


def held_out_crops(c, manifest, folder):
    table = pd.read_csv(folder / "predictions.csv")
    rows = cv.development_rows(c, manifest, c.data.joints)
    rows = rows[rows["file"].isin(table["file"])].set_index("file").loc[table["file"]].reset_index()
    return table, load_rows(c, rows).x


def test_weight_averaging_scores_the_average_after_the_last_step(cfg, audited, fitted):
    manifest, _ = audited
    c = record_cfg(cfg, "record.name=T-ema", "record.ema_decay=0.9")
    cv.run_recipe(c, torch.device("cpu"), only_pairs=["2-3"])
    folder = fitted["root"] / "cv" / "T-ema" / "seed0" / "pair_2-3"
    summary = cv.read_json(folder / "summary.json")
    assert summary["checkpoint_rule"] == cv.CHECKPOINT_RULE_EMA and summary["mirror_averaging"] is False
    table, x = held_out_crops(c, manifest, folder)
    model = Classifier(int(c.classifier.width))
    model.load_state_dict(torch.load(folder / "final.pt", map_location="cpu")["state"])
    assert np.array_equal(predict_logits(model, x, torch.device("cpu")).argmax(1).numpy(), table["pred"].to_numpy())
    plain = torch.load(fitted["root"] / "cv" / "T" / "seed0" / "pair_2-3" / "final.pt", map_location="cpu")["state"]
    averaged = model.state_dict()
    assert any(not torch.equal(plain[k], averaged[k]) for k in plain)      # same seed, same data: only the rule differs


def test_mirror_averaging_stores_the_mean_of_a_crop_and_its_mirror(cfg, audited, fitted):
    manifest, _ = audited
    c = record_cfg(cfg, "record.name=T-tta", "record.tta_hflip=true")
    cv.run_recipe(c, torch.device("cpu"), only_pairs=["2-3"])
    folder = fitted["root"] / "cv" / "T-tta" / "seed0" / "pair_2-3"
    summary = cv.read_json(folder / "summary.json")
    assert summary["mirror_averaging"] is True and summary["checkpoint_rule"] == cv.CHECKPOINT_RULE
    table, x = held_out_crops(c, manifest, folder)
    model = Classifier(int(c.classifier.width))
    model.load_state_dict(torch.load(folder / "final.pt", map_location="cpu")["state"])
    device = torch.device("cpu")
    expected = (F.softmax(predict_logits(model, x, device), 1) + F.softmax(predict_logits(model, x.flip(-1), device), 1)) / 2
    stored = table[[f"p{g}" for g in range(5)]].to_numpy()
    assert np.allclose(stored, expected.numpy(), atol=2e-6)
    assert np.array_equal(table["pred"].to_numpy(), expected.argmax(1).numpy())
    # Training is identical to the plain recipe with the same seed: only the scoring differs.
    plain = torch.load(fitted["root"] / "cv" / "T" / "seed0" / "pair_2-3" / "final.pt", map_location="cpu")["state"]
    assert all(torch.equal(plain[k], v) for k, v in model.state_dict().items())


def test_rescoring_stored_weights_with_mirror_averaging(cfg, audited, fitted):
    manifest, digest = current_manifest(cfg)
    c = record_cfg(cfg, "record.name=T")
    lines = fitted["root"] / "cv" / f"attempts.{__import__('socket').gethostname()}.jsonl"
    before = len(lines.read_text().splitlines())
    result = cv.rescore_with_mirror(c, torch.device("cpu"), "T")
    assert result["recipe"] == "T+mirror" and len(result["fits"]) == 4
    assert len(lines.read_text().splitlines()) == before + 4
    pairs = cv.check_pairs(c)
    plain, _ = cv.load_predictions(fitted["root"], "T", 0, pairs, manifest, digest)
    mirrored, summaries = cv.load_predictions(fitted["root"], "T+mirror", 0, pairs, manifest, digest)
    assert cv.same_identity(plain, mirrored)                                   # the same crops, scored again
    for summary in summaries:
        assert summary["mirror_averaging"] is True and summary["seconds_training"] == 0.0
        assert summary["derived_from"]["recipe"] == "T"
        reproduced, total = summary["stored_grades_reproduced"].split(" of ")
        assert reproduced == total
    # The CPU fit "T-tta" trained the same weights and averaged the mirror at scoring time: same numbers.
    columns = [f"p{g}" for g in range(5)]
    fresh = pd.read_csv(fitted["root"] / "cv" / "T-tta" / "seed0" / "pair_2-3" / "predictions.csv")
    again = pd.read_csv(fitted["root"] / "cv" / "T+mirror" / "seed0" / "pair_2-3" / "predictions.csv")
    assert list(fresh["file"]) == list(again["file"])
    assert np.allclose(fresh[columns].to_numpy(), again[columns].to_numpy(), atol=2e-6)
    assert np.array_equal(fresh["pred"].to_numpy(), again["pred"].to_numpy())
    # Rescoring twice changes nothing, and a mirror-averaged recipe is not averaged again.
    assert all("skipped" in fit for fit in cv.rescore_with_mirror(c, torch.device("cpu"), "T")["fits"])
    with pytest.raises(ValueError, match="already scored with mirror averaging"):
        cv.rescore_with_mirror(c, torch.device("cpu"), "T+mirror")
    with pytest.raises(ValueError, match="train_joints"):
        cv.rescore_with_mirror(record_cfg(cfg, "data.joints=[dip2]"), torch.device("cpu"), "T")


def test_averaged_probabilities_keep_the_recipe_decoding_rule():
    # Most probable grade 0 (or 4), but the ordinal median is 2: P(>0) = 0.60, P(>1) = 0.55, P(>2) = 0.50.
    p = np.array([[0.40, 0.05, 0.05, 0.10, 0.40], [0.9, 0.1, 0.0, 0.0, 0.0], [0.0, 0.0, 0.1, 0.2, 0.7]])
    assert cv.grades_from_probabilities(p, ordinal=False).tolist() == [0, 0, 4]
    assert cv.grades_from_probabilities(p, ordinal=True).tolist() == [2, 0, 4]
    assert cv.grades_from_probabilities(torch.tensor(p), ordinal=True).tolist() == [2, 0, 4]
    # On a single ordinal output the rule is exactly the one the fit uses.
    torch.manual_seed(0)
    logits = torch.randn(300, 4) * 2
    assert torch.equal(cv.grades_from_probabilities(cv.corn_probabilities(logits), ordinal=True), cv.corn_predict(logits))


def test_mirror_averaging_of_an_ordinal_recipe_uses_the_ordinal_median(cfg, audited, fitted):
    manifest, digest = current_manifest(cfg)
    c = record_cfg(cfg, "record.name=T-corn-tta", "record.loss=corn", "record.tta_hflip=true")
    cv.run_recipe(c, torch.device("cpu"), only_pairs=["2-3"])
    table = pd.read_csv(fitted["root"] / "cv" / "T-corn-tta" / "seed0" / "pair_2-3" / "predictions.csv")
    stored = table[[f"p{g}" for g in range(5)]].to_numpy()
    assert np.array_equal(table["pred"].to_numpy(), cv.grades_from_probabilities(stored, ordinal=True))
    # Rescoring a plain ordinal recipe gives the same decoding.
    plain = record_cfg(cfg, "record.name=T-corn", "record.loss=corn")
    cv.run_recipe(plain, torch.device("cpu"), only_pairs=["2-3"])
    with pytest.raises(FileNotFoundError):                        # the other pairs of T-corn were not fitted
        cv.rescore_with_mirror(plain, torch.device("cpu"), "T-corn")
    again = pd.read_csv(fitted["root"] / "cv" / "T-corn+mirror" / "seed0" / "pair_2-3" / "predictions.csv")
    assert np.array_equal(again["pred"].to_numpy(),
                          cv.grades_from_probabilities(again[[f"p{g}" for g in range(5)]].to_numpy(), ordinal=True))
    assert np.allclose(again[[f"p{g}" for g in range(5)]].to_numpy(), stored, atol=2e-6)   # same weights, same rule
