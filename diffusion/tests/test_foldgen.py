"""Generators per held-out fold pair, their checked edits, and the augmentation arms of the cross-validation."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from hoagen import cv, foldgen
from hoagen.provenance import IncompatibleArtifactError, LeakageError
from test_record import record_cfg

GEN = ["record.gen_name=g", "diffusion.steps=40", "diffusion.eval_every=20", "record.gen_candidates=10",
       "record.judge_recipe=J", "record.judge_seed=0", "edit.mask=band", "edit.strength=0.3",
       "record.min_outside_ssim=0.0"]
DEVICE = torch.device("cpu")


def accept_everything(directory: Path) -> None:
    """Test helper: mark every edit as accepted, as if the proxy checks had passed (and keep the file hash right)."""
    meta = pd.read_csv(directory / "metadata.csv")
    meta["accepted"] = True
    meta.to_csv(directory / "metadata.csv", index=False, lineterminator="\n")
    summary = cv.read_json(directory / "summary.json")
    summary["metadata_sha256"] = cv._sha(directory / "metadata.csv")
    cv.write_json(directory / "summary.json", summary)


@pytest.fixture(scope="module")
def generator(cfg, audited):
    """A judge recipe J on all pairs, the generator of pair 2-3, and its checked edits."""
    c = record_cfg(cfg, "record.name=J", *GEN)
    cv.run_recipe(c, DEVICE)
    pair = foldgen.named_pair(c, "2-3")
    trained = foldgen.train_fold_denoiser(c, DEVICE, pair)
    made = foldgen.make_fold_synthetic(c, DEVICE, pair)
    return {"cfg": c, "pair": pair, "trained": trained, "made": made, "root": Path(cfg.run_dir),
            "dir": foldgen.generator_dir(c, pair)}


def test_the_generator_of_a_pair_never_sees_that_pair(audited, generator):
    manifest, _ = audited
    c, pair = generator["cfg"], generator["pair"]
    rows = foldgen.outer_training_rows(c, manifest, pair)
    assert set(rows["fold"]) == {4, 5, 6, 7, 8, 9} and not (rows["split"] == "test").any()
    trained = generator["trained"]
    assert trained["held_out_folds"] == [2, 3] and trained["training_folds"] == [4, 5, 6, 7, 8, 9]
    assert trained["train_crops"] == len(rows) and trained["steps_done"] == 40
    assert "TRAINING crops" in trained["monitor_note"]
    saved = torch.load(generator["dir"] / "diffusion" / "checkpoint.pt", map_location="cpu")
    assert saved["held_out_folds"] == [2, 3] and saved["generator_name"] == "g"


def test_a_trained_generator_is_not_overwritten_and_belongs_to_its_pair(generator):
    c, pair = generator["cfg"], generator["pair"]
    digest = cv.RunPaths(c).manifest_digest()
    with pytest.raises(FileExistsError, match="never overwritten"):
        foldgen.train_fold_denoiser(c, DEVICE, pair)
    assert "nothing to do" in foldgen.train_fold_denoiser(c, DEVICE, pair, resume=True)["resume"]
    # The same checkpoint offered as the generator of another pair is refused: it trained on that pair.
    other = foldgen.named_pair(c, "4-5")
    target = foldgen.generator_dir(c, other) / "diffusion"
    shutil.copytree(generator["dir"] / "diffusion", target)
    try:
        with pytest.raises(LeakageError, match="held-out folds"):
            foldgen.load_fold_denoiser(c, DEVICE, other, digest)
        with pytest.raises(IncompatibleArtifactError, match="held_out_folds"):
            foldgen.train_fold_denoiser(record_cfg(cfg_overrides(c), "record.name=J", *GEN, "diffusion.steps=60"),
                                        DEVICE, other, resume=True)
    finally:
        shutil.rmtree(target.parent)


def cfg_overrides(c):
    """The session configuration object that record_cfg() expects (it only reads run_dir and the data paths)."""
    return c


def test_edits_come_from_outside_the_pair_and_carry_their_checks(audited, generator):
    manifest, _ = audited
    c, pair, made = generator["cfg"], generator["pair"], generator["made"]
    directory = generator["dir"] / "synthetic"
    meta = pd.read_csv(directory / "metadata.csv")
    images = np.load(directory / "images.npy")
    assert len(meta) == images.shape[0] == made["candidates"] == 20          # 10 per requested grade, grades 3 and 4
    assert set(meta["target_grade"]) == {3, 4} and set(meta["source_grade"]) <= {0, 1}
    assert not meta["source_fold"].isin([2, 3]).any()
    outside = set(foldgen.outer_training_rows(c, manifest, pair)["file"])
    assert set(meta["source_file"]) <= outside
    checks = (meta["check_judge_agrees"] & meta["check_source_not_already_target"] & meta["check_outside_band_kept"]
              & meta["check_nearer_to_own_source"])
    assert (meta["check_source_not_already_target"] == (meta["judge_grade_of_source"] != meta["target_grade"])).all()
    assert (meta["accepted"] == checks).all() and made["accepted"] == int(checks.sum())
    assert (meta["check_judge_agrees"] == (meta["judge_grade"] == meta["target_grade"])).all()
    # The band mask pins the rest to the source. On these 32-pixel crops much of "outside" lies within the
    # 7-pixel similarity window of the band edge, so the value is well below 1 but far above an unmasked edit.
    assert (meta["outside_band_ssim"] > 0.7).all()
    for grade in ("3", "4"):
        entry = made["by_requested_grade"][grade]
        assert entry["candidates"] == 10 and entry["accepted"] <= entry["judge_agrees"]
        assert sum(v["candidates"] for v in entry["by_source_grade"].values()) == 10
        assert set(entry["by_source_grade"]) <= {"0", "1"}
        assert 0 <= entry["source_already_judged_as_the_requested_grade"] <= 10
        assert sum(entry["judge_grade_counts_of_the_edits"]) == 10
    assert made["note"] == foldgen.PROXY_NOTE and made["held_out_folds"] == [2, 3]
    assert made["judge"]["held_out_folds"] == [2, 3] and made["settings"]["mask"] == "band"
    assert list(directory.glob("grid_*_source_then_edit.png"))
    with pytest.raises(FileExistsError, match="never overwritten"):
        foldgen.make_fold_synthetic(c, DEVICE, pair)


def test_the_judge_must_have_held_out_the_same_pair(generator):
    c, pair, root = generator["cfg"], generator["pair"], generator["root"]
    digest = cv.RunPaths(c).manifest_digest()
    _, info = foldgen.load_judge(c, DEVICE, pair, digest)
    assert info["held_out_folds"] == [2, 3] and info["recipe"] == "J"
    wrong = root / "cv" / "Jbad" / "seed0" / "pair_2-3"
    shutil.copytree(root / "cv" / "J" / "seed0" / "pair_4-5", wrong)          # a fit that TRAINED on folds 2 and 3
    bad = record_cfg(c, "record.name=J", *[g for g in GEN if "judge_recipe" not in g], "record.judge_recipe=Jbad")
    with pytest.raises(LeakageError, match="did not hold out"):
        foldgen.load_judge(bad, DEVICE, pair, digest)
    # A judge of another crop SIZE is fine (crops are brought to its size); another intensity mapping is not.
    _, other_size = foldgen.load_judge(record_cfg(c, "record.name=J", *GEN, "data.image_size=16"), DEVICE, pair, digest)
    assert other_size["image_size"] == 32
    with pytest.raises(IncompatibleArtifactError, match="crop preparation"):
        foldgen.load_judge(record_cfg(c, "record.name=J", *GEN, "data.intensity=none"), DEVICE, pair, digest)


def test_arm_settings_are_validated(cfg):
    with pytest.raises(ValueError, match="record.dose"):
        record_cfg(cfg, "record.arm=oversample")
    with pytest.raises(ValueError, match="record.dose"):
        record_cfg(cfg, "record.dose=0.5")
    with pytest.raises(ValueError, match="gen_name"):
        record_cfg(cfg, "record.arm=synthetic", "record.dose=0.5")
    assert cv.added_per_grade(np.array([0] * 50 + [3] * 7 + [4] * 4), 0.5, [3, 4]) == {3: 4, 4: 2}
    assert cv.added_per_grade(np.array([0, 3, 4]), 0.25, [3, 4]) == {3: 0, 4: 0}


@pytest.fixture(scope="module")
def arms(generator):
    """Oversampling and synthetic arms at the same dose (0.25) on pair 2-3, after every edit was marked accepted."""
    accept_everything(generator["dir"] / "synthetic")
    c = generator["cfg"]
    out = {}
    for name, arm in (("J-os", "oversample"), ("J-syn", "synthetic")):
        cv.run_recipe(record_cfg(c, f"record.name={name}", *GEN, f"record.arm={arm}", "record.dose=0.25"),
                      DEVICE, only_pairs=["2-3"])
        out[arm] = cv.read_json(generator["root"] / "cv" / name / "seed0" / "pair_2-3" / "summary.json")
    out["real"] = cv.read_json(generator["root"] / "cv" / "J" / "seed0" / "pair_2-3" / "summary.json")
    return out


def test_matched_arms_draw_from_pools_with_identical_grade_counts(arms):
    real, over, synthetic = arms["real"], arms["oversample"], arms["synthetic"]
    counts = real["train_grade_counts"]
    added = {3: round(0.25 * counts[3]), 4: round(0.25 * counts[4])}
    assert added[3] >= 1 and added[4] >= 1
    expected = [counts[0], counts[1], counts[2], counts[3] + added[3], counts[4] + added[4]]
    assert over["pool_grade_counts"] == synthetic["pool_grade_counts"] == expected
    assert real["pool_grade_counts"] == counts and real["arm"] == {"arm": "real"}
    assert over["arm"]["added_per_grade"] == synthetic["arm"]["added_per_grade"] == {"3": added[3], "4": added[4]}
    assert synthetic["arm"]["synthetic_crops"] == added[3] + added[4]
    assert synthetic["arm"]["generator_held_out_folds"] == [2, 3]
    assert "not a verified grade" in synthetic["arm"]["label_note"]
    # Same real training crops, same scored crops, same steps in all three arms.
    for key in ("train_crops", "held_out_crops", "steps", "batch_size", "held_out_grade_counts", "training_folds"):
        assert real[key] == over[key] == synthetic[key]


def test_a_synthetic_set_is_only_accepted_for_its_own_pair_and_preparation(generator, arms):
    c, root = generator["cfg"], generator["root"]
    syn = ["record.name=J-syn2", *GEN, "record.arm=synthetic", "record.dose=0.25"]
    with pytest.raises(FileNotFoundError):                                    # pair 4-5 has no generator
        cv.run_recipe(record_cfg(c, *syn), DEVICE, only_pairs=["4-5"])
    borrowed = foldgen.generator_dir(c, foldgen.named_pair(c, "4-5"))
    shutil.copytree(generator["dir"] / "synthetic", borrowed / "synthetic")   # edits whose sources include folds 4, 5
    try:
        with pytest.raises(LeakageError, match="held-out folds"):
            cv.run_recipe(record_cfg(c, *syn), DEVICE, only_pairs=["4-5"])
    finally:
        shutil.rmtree(borrowed)
    with pytest.raises(IncompatibleArtifactError, match="crop preparation"):
        cv.run_recipe(record_cfg(c, *syn, "data.intensity=none"), DEVICE, only_pairs=["2-3"])
    with pytest.raises(ValueError, match="accepted edits"):
        cv.run_recipe(record_cfg(c, "record.name=J-syn3", *GEN, "record.arm=synthetic", "record.dose=40"),
                      DEVICE, only_pairs=["2-3"])
    assert not (root / "cv" / "J-syn2").exists() and not (root / "cv" / "J-syn3").exists()


def test_edits_of_crops_the_fit_does_not_train_on_are_refused(audited, generator, arms, tmp_path):
    manifest, _ = audited
    c, pair = generator["cfg"], generator["pair"]
    digest = cv.RunPaths(c).manifest_digest()
    training_files = set(foldgen.outer_training_rows(c, manifest, pair)["file"])
    images, meta, _ = foldgen.load_fold_synthetic(c, manifest, digest, pair, training_files)
    assert images.shape[0] == len(meta) == 20
    with pytest.raises(LeakageError, match="not a training crop"):
        foldgen.load_fold_synthetic(c, manifest, digest, pair, training_files - {meta.loc[0, "source_file"]})
    directory = generator["dir"] / "synthetic"
    backup = tmp_path / "metadata.csv"
    shutil.copy(directory / "metadata.csv", backup)
    try:
        changed = pd.read_csv(directory / "metadata.csv")
        changed.loc[0, "target_grade"] = 4 if changed.loc[0, "target_grade"] == 3 else 3
        changed.to_csv(directory / "metadata.csv", index=False, lineterminator="\n")
        with pytest.raises(ValueError, match="changed after"):
            foldgen.load_fold_synthetic(c, manifest, digest, pair, training_files)
    finally:
        shutil.copy(backup, directory / "metadata.csv")
    foldgen.load_fold_synthetic(c, manifest, digest, pair, training_files)


def test_weighted_loss_uses_the_same_class_weights_in_every_arm(generator, arms):
    c, root = generator["cfg"], generator["root"]
    weights = {}
    for name, extra in (("J-w", []), ("J-w-os", ["record.arm=oversample", "record.dose=0.25"]),
                        ("J-w-syn", ["record.arm=synthetic", "record.dose=0.25"])):
        cv.run_recipe(record_cfg(c, f"record.name={name}", *GEN, "record.loss=weighted_ce", *extra),
                      DEVICE, only_pairs=["2-3"])
        summary = cv.read_json(root / "cv" / name / "seed0" / "pair_2-3" / "summary.json")
        weights[name] = summary
    real, over, synthetic = (weights[n] for n in ("J-w", "J-w-os", "J-w-syn"))
    assert real["loss"]["class_weights"] == over["loss"]["class_weights"] == synthetic["loss"]["class_weights"]
    expected = cv.class_weights(np.repeat(np.arange(5), real["train_grade_counts"]))
    assert np.allclose(real["loss"]["class_weights"], expected)
    for summary in (real, over, synthetic):
        assert summary["loss"]["class_weight_label_counts"] == real["train_grade_counts"]   # real labels only
        assert summary["loss"]["class_weight_source"].startswith("real training labels")
    assert over["pool_grade_counts"] == synthetic["pool_grade_counts"] != real["pool_grade_counts"]


def test_an_ordinal_judge_grades_edits_with_its_ordinal_median(generator, arms):
    c, root = generator["cfg"], generator["root"]
    ordinal_judge = [g for g in GEN if "judge_recipe" not in g and "gen_name" not in g]
    cv.run_recipe(record_cfg(c, "record.name=Jc", *GEN, "record.loss=corn"), DEVICE, only_pairs=["2-3"])
    # Same trained generator under a second name, so that a second set of edits can be written.
    second = record_cfg(c, "record.name=Jc", *ordinal_judge, "record.gen_name=gc", "record.judge_recipe=Jc")
    target = foldgen.generator_dir(second, generator["pair"])
    shutil.copytree(generator["dir"] / "diffusion", target / "diffusion")
    made = foldgen.make_fold_synthetic(second, DEVICE, generator["pair"])
    assert made["judge"]["ordinal"] is True and "ordinal median" in made["judge"]["decoding"]
    meta = pd.read_csv(target / "synthetic" / "metadata.csv")
    stored = meta[[f"judge_p{g}" for g in range(5)]].to_numpy()
    assert np.allclose(stored.sum(1), 1.0, atol=1e-4)
    assert np.array_equal(meta["judge_grade"].to_numpy(), cv.grades_from_probabilities(stored, ordinal=True))
    plain = pd.read_csv(generator["dir"] / "synthetic" / "metadata.csv")
    probabilities = plain[[f"judge_p{g}" for g in range(5)]].to_numpy()
    assert np.array_equal(plain["judge_grade"].to_numpy(), probabilities.argmax(1))      # five-way judge: argmax


# --------------------------------------------------------------------------- the size bridge


def test_resize_crops_moves_no_pixel_sideways():
    x = torch.rand(3, 1, 32, 32) * 2 - 1
    assert foldgen.resize_crops(x, 32) is x                                   # same size: untouched
    up = foldgen.resize_crops(x, 48)
    assert up.shape == (3, 1, 48, 48) and up.min() >= -1 and up.max() <= 1
    flat = torch.full((1, 1, 32, 32), 0.3)
    assert torch.allclose(foldgen.resize_crops(flat, 48), torch.full((1, 1, 48, 48), 0.3), atol=1e-6)
    ramp = torch.linspace(-1, 1, 32).view(1, 1, 1, 32).expand(1, 1, 32, 32).contiguous()
    wide = foldgen.resize_crops(ramp, 48)
    assert torch.allclose(wide[0, 0, 0], wide[0, 0, 47], atol=1e-6)           # every row the same: no vertical mixing
    assert (wide[0, 0, 0, 1:] >= wide[0, 0, 0, :-1] - 1e-6).all()             # still rising from left to right
    assert torch.allclose(wide.flip(-1), -wide, atol=1e-5)                    # centred: no shift to one side
    assert torch.allclose(foldgen.resize_crops(ramp.transpose(2, 3), 48), wide.transpose(2, 3), atol=1e-6)   # same factor on both axes
    assert foldgen.resize_crops(up, 32).shape == (3, 1, 32, 32)


@pytest.fixture(scope="module")
def bridged(generator, arms):
    """The same classifier recipe at 48 px in four arms, fed by the 32 px generator of pair 2-3."""
    c = generator["cfg"]
    out = {}
    for name, extra in (("K-real", []), ("K-os", ["record.arm=oversample", "record.dose=0.25"]),
                        ("K-low", ["record.arm=oversample_lowres", "record.dose=0.25"]),
                        ("K-syn", ["record.arm=synthetic", "record.dose=0.25"])):
        cv.run_recipe(record_cfg(c, f"record.name={name}", *GEN, "data.image_size=48", *extra), DEVICE,
                      only_pairs=["2-3"])
        out[name] = cv.read_json(generator["root"] / "cv" / name / "seed0" / "pair_2-3" / "summary.json")
    return out


def test_every_arm_keeps_the_classifier_size_and_records_the_bridge(bridged):
    real, over, low, synthetic = (bridged[n] for n in ("K-real", "K-os", "K-low", "K-syn"))
    for summary in bridged.values():
        assert summary["preprocessing"]["image_size"] == 48               # the classifier is not shrunk to the generator
    assert over["pool_grade_counts"] == low["pool_grade_counts"] == synthetic["pool_grade_counts"]
    assert real["train_crops"] == over["train_crops"] == low["train_crops"] == synthetic["train_crops"]
    assert synthetic["arm"]["generated_at_image_size"] == 32 and synthetic["arm"]["trained_at_image_size"] == 48
    assert low["arm"]["loaded_at_image_size"] == 32 and low["arm"]["trained_at_image_size"] == 48
    assert synthetic["arm"]["size_bridge"] == low["arm"]["size_bridge"] == foldgen.BRIDGE
    assert low["arm"]["control_crops"] == synthetic["arm"]["synthetic_crops"]
    assert "size_bridge" not in over["arm"] and real["arm"] == {"arm": "real"}


def test_the_low_resolution_control_adds_the_same_real_crops_as_oversampling(audited, generator, arms):
    from hoagen.data import load_rows

    manifest, _ = audited
    c, pair = generator["cfg"], generator["pair"]
    digest = cv.RunPaths(c).manifest_digest()
    base = ["record.name=K-check", *GEN, "data.image_size=48", "record.dose=0.25"]
    plain, control = record_cfg(c, *base, "record.arm=oversample"), record_cfg(c, *base, "record.arm=oversample_lowres")
    data = load_rows(plain, cv.development_rows(plain, manifest, plain.data.joints))
    train_idx, _ = cv.split_for_pair(data.rows, pair, plain.data.joints, plain.data.joints)
    x, y, rows, pool = data.x[train_idx], data.y[train_idx], data.rows.iloc[train_idx], np.arange(len(train_idx))
    x_os, y_os, pool_os, _ = cv.build_arm(plain, manifest, digest, rows, x, y, pool, pair, 0)
    x_low, y_low, pool_low, info = cv.build_arm(control, manifest, digest, rows, x, y, pool, pair, 0)
    drawn = pool_os[len(pool):]
    assert x_os is x and len(drawn) == info["control_crops"] > 0
    assert len(x_low) == len(x) + len(drawn) and torch.equal(y_low[len(x):], y[torch.from_numpy(drawn)])
    assert np.array_equal(pool_low[len(pool):], len(x) + np.arange(len(drawn)))
    small = record_cfg(c, *base, "record.arm=oversample", "data.image_size=32")
    expected = foldgen.resize_crops(load_rows(small, rows.iloc[drawn].reset_index(drop=True)).x, 48)
    assert torch.allclose(x_low[len(x):], expected, atol=1e-6)               # same joints, through the generator's size
    native = x[torch.from_numpy(drawn)]
    assert not torch.allclose(x_low[len(x):], native, atol=1e-3)             # and therefore not the native crops
    a, b = x_low[len(x):].flatten(1), native.flatten(1)
    assert torch.nn.functional.cosine_similarity(a - a.mean(1, keepdim=True), b - b.mean(1, keepdim=True)).min() > 0.8


def test_edits_are_brought_to_the_size_of_the_judge(generator, arms):
    c = generator["cfg"]
    cv.run_recipe(record_cfg(c, "record.name=J48", *GEN, "data.image_size=48"), DEVICE, only_pairs=["2-3"])
    other = [g for g in GEN if "judge_recipe" not in g and "gen_name" not in g]
    second = record_cfg(c, "record.name=J", *other, "record.gen_name=g48", "record.judge_recipe=J48")
    target = foldgen.generator_dir(second, generator["pair"])
    shutil.copytree(generator["dir"] / "diffusion", target / "diffusion")
    made = foldgen.make_fold_synthetic(second, DEVICE, generator["pair"])
    assert made["judge"]["image_size"] == 48 and made["preprocessing"]["image_size"] == 32
    assert np.load(target / "synthetic" / "images.npy").shape[-1] == 32      # stored at the generator's own size
    assert made["judge"]["crops_are_brought_to_that_size_by"] == foldgen.BRIDGE


def test_one_generator_supplies_a_second_named_set_with_adjacent_transitions(audited, generator, arms):
    manifest, _ = audited
    c, pair = generator["cfg"], generator["pair"]
    near = record_cfg(c, "record.name=J", *GEN, "record.gen_set=near", "augment.transitions=[[2, 3], [3, 4]]")
    made = foldgen.make_fold_synthetic(near, DEVICE, pair)
    directory = generator["dir"] / "near"
    assert made["set_name"] == "near" and made["transitions"] == [[2, 3], [3, 4]]
    assert made["generator"]["checkpoint_sha256"] == generator["made"]["generator"]["checkpoint_sha256"]   # same generator
    meta = pd.read_csv(directory / "metadata.csv")
    assert set(zip(meta["source_grade"], meta["target_grade"])) == {(2, 3), (3, 4)}
    assert not meta["source_fold"].isin([2, 3]).any()
    assert (generator["dir"] / "synthetic" / "summary.json").exists()         # the first set is untouched
    # An arm names the set it uses; the two sets are different crops with the same added counts.
    accept_everything(directory)
    cv.run_recipe(record_cfg(c, "record.name=J-syn-near", *GEN, "record.arm=synthetic", "record.dose=0.25",
                             "record.gen_set=near"), DEVICE, only_pairs=["2-3"])
    summary = cv.read_json(generator["root"] / "cv" / "J-syn-near" / "seed0" / "pair_2-3" / "summary.json")
    assert summary["arm"]["set_name"] == "near" and summary["arm"]["transitions"] == [[2, 3], [3, 4]]
    assert summary["pool_grade_counts"] == arms["synthetic"]["pool_grade_counts"]
    assert summary["arm"]["set_images_sha256"] != arms["synthetic"]["arm"]["set_images_sha256"]
    with pytest.raises(ValueError, match="gen_set"):
        foldgen.set_dir(record_cfg(c, "record.name=J", *GEN, "record.gen_set=diffusion"), pair)


def test_generator_sampling_weights_use_training_counts_only(cfg):
    labels = np.repeat([0, 1, 2, 3, 4], [640, 130, 190, 16, 14])
    none, uniform = foldgen.generator_sampling(record_cfg(cfg), labels)
    assert none is None and uniform["sampling"] == "uniform"
    assert np.allclose(uniform["expected_grade_shares"], np.array([640, 130, 190, 16, 14]) / 990, atol=1e-5)
    weights, info = foldgen.generator_sampling(record_cfg(cfg, "record.gen_sampling=sqrt_inverse_frequency"), labels)
    assert weights.shape == (990,) and info["training_grade_counts"] == [640, 130, 190, 16, 14]
    assert torch.allclose(weights[labels == 3], torch.tensor(1 / 4.0)) and torch.allclose(weights[labels == 0], torch.tensor(1 / 640 ** 0.5))
    root = np.sqrt([640, 130, 190, 16, 14])
    assert np.allclose(info["expected_grade_shares"], root / root.sum(), atol=1e-5)      # shares follow sqrt(count)
    assert info["expected_grade_shares"][3] > 3 * 16 / 990                               # the rare grade is drawn far more often
    with pytest.raises(ValueError, match="gen_sampling"):
        record_cfg(cfg, "record.gen_sampling=balanced")


def test_a_generator_trained_with_grade_aware_sampling_records_what_it_drew(generator):
    c, pair = generator["cfg"], generator["pair"]
    aware = record_cfg(c, "record.name=J", *[g for g in GEN if "gen_name" not in g], "record.gen_name=gs",
                       "record.gen_sampling=sqrt_inverse_frequency")
    trained = foldgen.train_fold_denoiser(aware, DEVICE, pair)
    drawn = np.asarray(trained["grade_counts_drawn_this_session"], float)
    assert trained["sampling"] == "sqrt_inverse_frequency" and drawn.sum() == 40 * 32      # steps x batch size
    assert np.abs(drawn / drawn.sum() - np.asarray(trained["expected_grade_shares"])).max() < 0.06
    counts = np.asarray(trained["training_grade_counts"], float)
    # The fixture's grades are fairly even; the direction is what matters: rarer grades up, the commonest down.
    assert (drawn[3] + drawn[4]) / drawn.sum() > (counts[3] + counts[4]) / counts.sum()
    assert drawn[0] / drawn.sum() < counts[0] / counts.sum()
    plain = generator["trained"]
    assert plain["sampling"] == "uniform" and sum(plain["grade_counts_drawn_this_session"]) == 40 * 32
    saved = torch.load(foldgen.generator_dir(aware, pair) / "diffusion" / "checkpoint.pt", map_location="cpu")
    assert saved["sampling"] == "sqrt_inverse_frequency" and saved["held_out_folds"] == [2, 3]
    # A resumed training must use the same sampling.
    with pytest.raises(IncompatibleArtifactError, match="sampling"):
        foldgen.train_fold_denoiser(record_cfg(c, "record.name=J", *[g for g in GEN if "gen_name" not in g],
                                               "record.gen_name=gs", "diffusion.steps=60"), DEVICE, pair, resume=True)
