"""The plain real-only arm of the proposal (task HOA-PROPOSAL-COMPLETE-20261203). Nothing here fits a model.

The teammate's loader is not on this machine, so the tests use a small class with the statements of her
`FastPreloadedBatchLoader` that matter here: one permutation per pass, the batch augmentation with its hard-coded
flip, three channels, ImageNet constants.
"""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("matched_eval", ROOT / "scripts" / "vy_eval" / "matched_eval.py")
me = importlib.util.module_from_spec(spec)
sys.modules["matched_eval"] = me
spec.loader.exec_module(me)


class LoaderLikeHers:
    def __init__(self, n=40, size=8, batch_size=16, is_train=True):
        g = torch.Generator().manual_seed(1)
        self.unique_images = torch.randint(0, 256, (n, 1, size, size), generator=g, dtype=torch.uint8)
        self.sample_indices = torch.arange(n)
        self.labels = torch.randint(0, 5, (n,), generator=g)
        self.batch_size, self.device, self.is_train = batch_size, torch.device("cpu"), is_train
        self.max_rotate_rad, self.max_translate_x_norm, self.max_translate_y_norm = 0.17, 0.1, 0.18
        self.max_scale_jitter, self.brightness_jitter, self.contrast_jitter, self.cutout_prob = 0.09, 0.08, 0.1, 0.0
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    def _augment_batch(self, x):
        flip = torch.rand(x.size(0), 1, 1, 1) < 0.5                    # her flip has no flag
        return torch.where(flip, torch.flip(x, dims=[-1]), x)

    def __iter__(self):
        n = len(self.sample_indices)
        perm = torch.randperm(n, device=self.device) if self.is_train else None
        for start in range(0, n, self.batch_size):
            order = perm[start:start + self.batch_size] if perm is not None else slice(start, start + self.batch_size)
            x = self.unique_images[self.sample_indices[order]].float().div_(255.0)
            if self.is_train:
                x = self._augment_batch(x)
            if x.size(1) == 1:
                x = x.expand(-1, 3, -1, -1)
            yield (x - self.mean) / self.std, self.labels[order]


def test_with_the_switch_a_train_batch_is_the_plain_preparation_bit_for_bit():
    train, val = LoaderLikeHers(), LoaderLikeHers(is_train=False)
    record = me.disable_train_augmentation(train)
    check = me.plain_batch_check(torch, train, val)
    assert check["train_batches_equal_the_plain_preparation_bit_for_bit"] and check["labels_equal"]
    assert check["normalisation_constants_equal_validation"] and check["batches_compared"] == 3
    assert record["her_attributes_before"]["max_rotate_rad"] == pytest.approx(0.17)
    assert all(v == 0.0 for v in record["her_attributes_after"].values())
    assert train.max_rotate_rad == 0.0 and train.brightness_jitter == 0.0


def test_the_check_finds_a_flip_that_no_flag_switches_off():
    """Her flags set every jitter to zero and the flip stays: the comparison must fail without the switch."""
    train, val = LoaderLikeHers(), LoaderLikeHers(is_train=False)
    for name in ("max_rotate_rad", "max_translate_x_norm", "max_translate_y_norm", "max_scale_jitter",
                 "brightness_jitter", "contrast_jitter"):
        setattr(train, name, 0.0)
    assert not me.plain_batch_check(torch, train, val)["train_batches_equal_the_plain_preparation_bit_for_bit"]


def test_the_switch_is_refused_on_a_loader_that_is_not_her_train_loader():
    with pytest.raises(RuntimeError):
        me.disable_train_augmentation(LoaderLikeHers(is_train=False))
    with pytest.raises(RuntimeError):
        me.disable_train_augmentation(object())


def test_a_fit_with_the_recipes_augmentation_keeps_the_old_fingerprint_form():
    flags = ["--backbone", "densenet121", "--seed", "42", "--tag", "real_os"]
    old_form = hashlib.sha256(json.dumps({
        "flags": flags, "recipe": "r", "export_csv": None, "vy_commit": "c", "runner": "x",
        "source_manifest": me.EXPECTED_SOURCE_MANIFEST}, sort_keys=True).encode()).hexdigest()
    assert me.fit_fingerprint(flags, "r", None, "c", "x") == old_form
    assert me.fit_fingerprint(flags, "r", None, "c", "x", "recipe") == old_form
    assert me.fit_fingerprint(flags, "r", None, "c", "x", "none") != old_form


def test_the_scan_stops_on_a_perturbation_nobody_explained():
    def known(model, mixup_alpha=0.0):
        if mixup_alpha > 0.0:
            pass
        model.dropout = 1

    def unknown(model, labels):
        labels = labels * (1 - 0.1) + 0.1 / 5            # label smoothing written out
        noise = torch.randn(3)
        return labels, noise

    class Vy:
        train_classifier = staticmethod(known)

    assert me.perturbation_scan(Vy)["unexplained_lines"] == []
    Vy.train_classifier = staticmethod(unknown)
    found = me.perturbation_scan(Vy)
    # three lines name a perturbation (the smoothing, the noise, and the line that returns it); none is explained
    assert len(found["unexplained_lines"]) == 3 and all(not row["explained_by"] for row in found["lines"])


def test_the_new_arguments_default_to_the_old_behaviour(monkeypatch):
    seen = {}
    monkeypatch.setattr(me, "command_train", lambda args: seen.update(vars(args)))
    me.main(["train", "--run", "r", "--vy-root", "v", "--vy-commit", "c", "--recipe", "x", "--images-dir", "i",
             "--sheet", "s", "--arm", "real_os", "--seed", "42"])
    assert seen["train_augmentation"] == "recipe" and seen["extra_flags"] is None and seen["check_only"] is False
