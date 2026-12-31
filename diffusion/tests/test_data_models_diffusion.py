"""Preprocessing never distorts geometry; the networks and the editor behave as documented."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from hoagen.config import load_config
from hoagen.data import (TestLockedError, band_mask, conventional_augment, load_rows, load_split, preprocess,
                         select_rows, similarity_matrices, to_uint8)
from hoagen.diffusion import EMA, Schedule, ddim_edit, denoising_loss, edit, edit_timesteps, guided_noise, noise_for_seeds
from hoagen.metrics import (classification_metrics, cluster_bootstrap, confusion_matrix, region_similarity, ssim_map)
from hoagen.models import CVAE, NULL_GRADE, Classifier, build_denoiser


@pytest.fixture(scope="module")
def tiny():
    return load_config(None, ["data.image_size=32", "diffusion.base_channels=16", "diffusion.channel_mults=[1,2]",
                              "diffusion.blocks_per_level=1", "diffusion.attention_levels=[1]",
                              "diffusion.timesteps=100"])


def _awake_denoiser(cfg, seed=0):
    """A denoiser whose zero-initialised layers have been given values, so its output depends on its input."""
    torch.manual_seed(seed)
    model = build_denoiser(cfg.diffusion)
    for parameter in model.parameters():
        if float(parameter.detach().abs().sum()) == 0.0:
            torch.nn.init.normal_(parameter, std=0.05)
    return model.eval()


# --------------------------------------------------------------------------- preprocessing


def test_preprocess_gives_a_square_image_in_range(tiny):
    pixels = (np.random.default_rng(0).random((180, 180)) * 255).astype(np.uint8)
    image, lo, hi = preprocess(pixels, tiny)
    assert image.shape == (32, 32) and image.dtype == np.float32
    assert -1.0 <= image.min() and image.max() <= 1.0 and lo < hi


def test_resizing_never_stretches_a_shape(tiny):
    """A disc on a non-square canvas must still be as wide as it is tall afterwards."""
    yy, xx = np.mgrid[0:180, 0:150]
    disc = (((xx - 75) ** 2 + (yy - 90) ** 2) <= 40 ** 2).astype(np.uint8) * 200
    cfg = load_config(None, ["data.image_size=64", "data.intensity=none"])
    image, _, _ = preprocess(disc, cfg)
    inside = image > 0.0
    width = inside.any(axis=0).sum()
    height = inside.any(axis=1).sum()
    assert abs(int(width) - int(height)) <= 1
    # 80 px of 180 (the padded side) scaled to 64 px is about 28 px.
    assert abs(int(width) - round(80 * 64 / 180)) <= 2


def test_intensity_map_is_one_straight_line_per_crop():
    cfg = load_config(None, ["data.image_size=128"])       # input is already 128 px: isolates the intensity step
    rng = np.random.default_rng(1)
    pixels = np.zeros((128, 128), np.uint8)
    pixels[14:114, 28:100] = rng.integers(60, 180, (100, 72))
    image, lo, hi = preprocess(pixels, cfg)
    assert (image[pixels == 0] == -1.0).all()                # background stays the darkest value
    middle = (pixels > lo) & (pixels < hi)
    expected = (pixels[middle].astype(np.float32) - lo) / (hi - lo) * 2 - 1
    assert np.allclose(image[middle], expected, atol=1e-5)   # linear, hence order-preserving, between lo and hi
    assert np.abs(to_uint8(image, lo, hi)[middle].astype(int) - pixels[middle].astype(int)).max() <= 1


def test_conventional_augmentation_is_rotation_uniform_scale_and_shift_only(tiny):
    generator = torch.Generator().manual_seed(0)
    matrices = similarity_matrices(64, tiny.classifier, 32, generator)
    linear = matrices[:, :, :2]
    gram = linear @ linear.transpose(1, 2)
    scale = gram[:, 0, 0]
    # A^T A proportional to the identity: no shear, and the same scale on both axes.
    assert torch.allclose(gram[:, 0, 1], torch.zeros(64), atol=1e-6)
    assert torch.allclose(gram[:, 1, 1], scale, atol=1e-6)
    assert ((scale.sqrt() > 0.9) & (scale.sqrt() < 1.1)).all()
    x = torch.rand(8, 1, 32, 32) * 2 - 1
    out = conventional_augment(x, tiny.classifier, generator)
    assert out.shape == x.shape and out.min() >= -1 and out.max() <= 1


def test_band_mask_marks_the_joint_band_only(tiny):
    mask = band_mask(32, tiny.edit)
    assert mask.shape == (1, 1, 32, 32)
    assert (mask[0, 0, 15:17] == 1).all() and (mask[0, 0, :4] == 0).all() and (mask[0, 0, -4:] == 0).all()
    assert (mask[0, 0, :, 0] == mask[0, 0, :, -1]).all()     # full width
    column = mask[0, 0, :16, 0]
    assert (column[1:] >= column[:-1]).all()                 # rises smoothly into the band


def test_test_crops_cannot_be_loaded_without_the_explicit_unlock(cfg, audited):
    manifest, _ = audited
    with pytest.raises(TestLockedError):
        load_split(cfg, manifest, "test")
    with pytest.raises(TestLockedError):
        load_rows(cfg, select_rows(cfg, manifest, "test"))
    mixed = manifest[manifest["usable"] & manifest["joint"].isin(["dip2"])].head(200)
    assert (mixed["split"] == "test").any()
    with pytest.raises(TestLockedError):
        load_rows(cfg, mixed)
    assert len(load_split(cfg, manifest, "test", unlock_test=True)) > 0


def test_unusable_crops_are_refused_and_never_selected(cfg, audited):
    manifest, _ = audited
    bad = manifest[~manifest["usable"] & (manifest["split"] == "train")]
    assert len(bad) > 0
    with pytest.raises(ValueError):
        load_rows(cfg, bad)
    for split in ("train", "val"):
        rows = select_rows(cfg, manifest, split)
        assert rows["usable"].all() and (rows["split"] == split).all()
        assert set(rows["joint"]) <= set(cfg.data.joints)


# --------------------------------------------------------------------------- networks


def test_denoiser_output_shape_and_grade_conditioning(tiny):
    model = _awake_denoiser(tiny)
    x = torch.randn(3, 1, 32, 32)
    t = torch.tensor([5, 50, 99])
    low = model(x, t, torch.tensor([0, 0, 0]))
    high = model(x, t, torch.tensor([4, 4, 4]))
    none = model(x, t, torch.full((3,), NULL_GRADE))
    assert low.shape == x.shape
    assert not torch.allclose(low, high) and not torch.allclose(low, none)
    assert not torch.allclose(model(x, torch.tensor([5, 5, 5]), torch.tensor([0, 0, 0])), low)   # time matters too


def test_classifier_and_vae_shapes():
    assert Classifier(width=8)(torch.randn(4, 1, 32, 32)).shape == (4, 5)
    assert Classifier(width=8, activation="silu")(torch.randn(2, 1, 64, 64)).shape == (2, 5)
    vae = CVAE(32, width=8, latent_dim=16)
    x = torch.rand(4, 1, 32, 32) * 2 - 1
    grades = torch.tensor([0, 1, 2, 3])
    loss, parts = vae.loss(x, grades, beta=1e-3)
    assert loss.ndim == 0 and set(parts) == {"recon", "kl"}
    edited = vae.edit(x, grades, torch.tensor([4, 4, 4, 4]))
    assert edited.shape == x.shape and edited.abs().max() <= 1


# --------------------------------------------------------------------------- diffusion and editing


def test_schedule_loses_signal_monotonically():
    for kind in ("linear", "cosine"):
        ab = Schedule(1000, kind).alpha_bar
        assert (ab[1:] < ab[:-1]).all() and 0 < ab[-1] < 0.01 and ab[0] > 0.99


def test_edit_timesteps_cover_the_noised_part_and_end_at_zero():
    assert edit_timesteps(1000, 0.0, 20) == []
    steps = edit_timesteps(1000, 0.5, 20)
    assert steps[0] == 500 and steps[-1] == 0 and len(steps) == 20 and steps == sorted(steps, reverse=True)
    assert edit_timesteps(100, 0.05, 20) == [5, 4, 3, 2, 1, 0]


def test_zero_strength_returns_the_source_unchanged(tiny):
    model, schedule = _awake_denoiser(tiny), Schedule(100)
    source = torch.rand(2, 1, 32, 32) * 2 - 1
    out = edit(model, schedule, source, torch.tensor([3, 4]), [1, 2], strength=0.0, guidance=3.0, steps=5)
    assert torch.equal(out, source)


def test_an_edit_is_fixed_by_source_target_and_seed_not_by_its_batch(tiny):
    model, schedule = _awake_denoiser(tiny), Schedule(100)
    source = torch.rand(3, 1, 32, 32) * 2 - 1
    target = torch.tensor([3, 4, 2])
    kwargs = dict(strength=0.6, guidance=2.0, steps=5)
    together = edit(model, schedule, source, target, [11, 22, 33], **kwargs)
    again = edit(model, schedule, source, target, [11, 22, 33], **kwargs)
    reordered = edit(model, schedule, source.flip(0), target.flip(0), [33, 22, 11], **kwargs).flip(0)
    alone = edit(model, schedule, source[1:2], target[1:2], [22], **kwargs)
    other_seed = edit(model, schedule, source, target, [11, 22, 34], **kwargs)
    assert torch.equal(together, again)
    # Batch order and batch size change the result only by float32 rounding (about 1e-5 was observed).
    assert torch.allclose(together, reordered, atol=1e-4)
    assert torch.allclose(together[1:2], alone, atol=1e-4)
    assert torch.allclose(together[:2], other_seed[:2], atol=1e-4)
    assert (together[2] - other_seed[2]).abs().mean() > 0.05          # a different seed is a different picture


def test_band_mask_keeps_the_outside_exactly_and_frees_the_inside(tiny):
    model, schedule = _awake_denoiser(tiny), Schedule(100)
    source = torch.rand(2, 1, 32, 32) * 2 - 1
    mask = band_mask(32, tiny.edit)
    out = edit(model, schedule, source, torch.tensor([4, 4]), [5, 6], strength=0.8, guidance=2.0, steps=6, mask=mask)
    outside = (mask == 0).expand_as(source)
    inside = (mask == 1).expand_as(source)
    assert torch.equal(out[outside], source[outside])
    assert (out[inside] - source[inside]).abs().mean() > 0.05
    free = edit(model, schedule, source, torch.tensor([4, 4]), [5, 6], strength=0.8, guidance=2.0, steps=6)
    assert (free[outside] - source[outside]).abs().mean() > 0.05      # without the mask the outside does move


def test_guidance_one_is_the_plain_conditional_prediction(tiny):
    model = _awake_denoiser(tiny)
    x, t, grade = torch.randn(2, 1, 32, 32), torch.tensor([10, 60]), torch.tensor([1, 3])
    assert torch.equal(guided_noise(model, x, t, grade, 1.0), model(x, t, grade))
    cond, uncond = model(x, t, grade), model(x, t, torch.full_like(grade, NULL_GRADE))
    assert torch.allclose(guided_noise(model, x, t, grade, 3.0), uncond + 3.0 * (cond - uncond), atol=1e-5)


def test_noise_for_seeds_is_reproducible_and_seed_specific():
    a, b = noise_for_seeds([1, 2], (1, 8, 8)), noise_for_seeds([2, 1], (1, 8, 8))
    assert torch.equal(a[0], b[1]) and torch.equal(a[1], b[0]) and not torch.equal(a[0], a[1])


def test_denoising_objective_learns_on_a_fixed_batch(tiny):
    torch.manual_seed(0)
    model, schedule = build_denoiser(tiny.diffusion), Schedule(100)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)
    x, y = torch.rand(8, 1, 32, 32) * 2 - 1, torch.arange(8) % 5
    generator = torch.Generator().manual_seed(0)
    losses = []
    for _ in range(60):
        loss = denoising_loss(model, schedule, x, y, 0.1, generator)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert np.mean(losses[-10:]) < 0.6 * np.mean(losses[:5])


def test_ddim_edit_passes_gradients_to_the_denoiser(tiny):
    model, schedule = _awake_denoiser(tiny).train(), Schedule(100)
    source = torch.rand(2, 1, 32, 32) * 2 - 1
    out = ddim_edit(model, schedule, source, torch.tensor([3, 4]), noise_for_seeds([1, 2], (1, 32, 32)),
                    strength=0.4, guidance=2.0, steps=3)
    gradients = torch.autograd.grad(out.mean(), list(model.parameters()), allow_unused=True)
    assert any(g is not None and float(g.abs().sum()) > 0 for g in gradients)


def test_ema_follows_the_model(tiny):
    model = build_denoiser(tiny.diffusion)
    ema = EMA(model, 0.9)
    before = {k: v.clone() for k, v in ema.shadow.items()}
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(1.0)
    for _ in range(200):
        ema.update(model)
    key = next(k for k, v in model.state_dict().items() if v.dtype.is_floating_point)
    assert torch.allclose(ema.shadow[key], before[key] + 1.0, atol=1e-3)


# --------------------------------------------------------------------------- metrics


def test_classification_metrics_match_a_hand_worked_example():
    y_true = np.array([0, 0, 0, 0, 1, 1, 2, 2, 3, 4])
    y_pred = np.array([0, 0, 0, 1, 1, 2, 2, 2, 4, 4])
    m = classification_metrics(y_true, y_pred)
    assert confusion_matrix(y_true, y_pred)[0].tolist() == [3, 1, 0, 0, 0]
    assert m["accuracy"] == pytest.approx(0.7)
    # recalls: 3/4, 1/2, 2/2, 0/1, 1/1
    assert m["balanced_accuracy"] == pytest.approx((0.75 + 0.5 + 1.0 + 0.0 + 1.0) / 5)
    # F1: grade0 6/7, grade1 1/2, grade2 4/5, grade3 0, grade4 2/3
    assert m["macro_f1"] == pytest.approx((6 / 7 + 0.5 + 0.8 + 0.0 + 2 / 3) / 5)
    assert m["ordinal_mae"] == pytest.approx(0.3)
    # Quadratic kappa worked out by hand: observed 3/16 per 10, chance from the margins.
    weights = (np.abs(np.arange(5)[:, None] - np.arange(5)[None, :]) / 4.0) ** 2
    observed = (weights * confusion_matrix(y_true, y_pred)).sum()
    chance = (weights * np.outer([4, 2, 2, 1, 1], [3, 2, 3, 0, 2]) / 10).sum()
    assert m["quadratic_kappa"] == pytest.approx(1 - observed / chance)
    assert classification_metrics(y_true, y_true)["quadratic_kappa"] == pytest.approx(1.0)


def test_a_grade_with_no_true_example_is_left_out_of_the_macro_averages():
    m = classification_metrics(np.array([0, 0, 1, 1]), np.array([0, 0, 1, 4]))
    assert m["support_per_grade"] == [2, 2, 0, 0, 0]
    assert m["balanced_accuracy"] == pytest.approx((1.0 + 0.5) / 2)
    assert m["recall_per_grade"][2:] == [None, None, None]


def test_region_similarity_separates_inside_from_outside(tiny):
    band = band_mask(32, tiny.edit)
    source = torch.rand(2, 1, 32, 32) * 2 - 1
    assert torch.allclose(ssim_map(source, source), torch.ones_like(source), atol=1e-5)
    changed = source.clone()
    changed[:, :, 14:18] = -changed[:, :, 14:18]                 # alter rows well inside the band only
    result = region_similarity(source, changed, band)
    assert (result["inside_change"] > 0.05).all()
    assert torch.allclose(result["outside_mae"], torch.zeros(2), atol=1e-7)
    assert (result["outside_ssim"] > 0.9).all()


def test_bootstrap_resamples_whole_participants_and_is_reproducible():
    groups = np.repeat(np.arange(10), 3)
    seen = []

    def statistic(rows):
        seen.append(rows)
        return np.array([len(rows)])

    first = cluster_bootstrap(groups, statistic, 20, seed=1)
    assert (first == 30).all()                                    # ten groups of three, drawn with replacement
    for rows in seen:
        counts = np.bincount(groups[rows], minlength=10)
        assert (counts % 3 == 0).all()                            # a participant is in or out as a whole
    assert np.array_equal(first, cluster_bootstrap(groups, lambda r: np.array([len(r)]), 20, seed=1))
