"""The native-size path of the generator and within-grade transitions. Nothing here fits a model."""

import numpy as np
import pandas as pd
import pytest
import torch
from conftest import REPO

from hoagen.config import check_denoiser_geometry, config_hash, load_config
from hoagen.downstream import FROZEN_SECTIONS
from hoagen.generate import plan_edits
from hoagen.models import Denoiser


def small_denoiser() -> Denoiser:
    torch.manual_seed(0)
    model = Denoiser(base_channels=8, channel_mults=(1, 2, 4, 8), blocks_per_level=1, attention_levels=(3,))
    torch.nn.init.normal_(model.out_conv.weight, std=0.1)          # the output layer starts at zero; make it visible
    return model.eval()


def test_a_side_that_cannot_be_halved_is_padded_inside_the_denoiser_and_cut_back():
    model = small_denoiser()
    t, grade = torch.tensor([10, 500]), torch.tensor([3, 5])
    for size in (36, 45):                                           # 36 -> 40, 45 -> 48 for three halvings
        x = torch.randn(2, 1, size, size)
        with torch.no_grad():
            out = model(x, t, grade)
        assert out.shape == x.shape and torch.isfinite(out).all()


def test_sizes_that_divide_evenly_take_the_path_without_padding(monkeypatch):
    model = small_denoiser()
    x, t, grade = torch.randn(2, 1, 32, 32), torch.tensor([10, 500]), torch.tensor([0, 4])
    with torch.no_grad():
        before = model(x, t, grade)

    def refuse(*args, **kwargs):
        raise AssertionError("a size that divides evenly must not be padded")

    monkeypatch.setattr(torch.nn.functional, "pad", refuse)
    with torch.no_grad():
        after = model(x, t, grade)
    assert torch.equal(before, after)


def test_the_padded_prediction_is_the_prediction_on_the_reflected_image():
    model = small_denoiser()
    x, t, grade = torch.randn(1, 1, 36, 36), torch.tensor([200]), torch.tensor([2])
    padded = torch.nn.functional.pad(x, (2, 2, 2, 2), mode="reflect")              # 40 x 40
    with torch.no_grad():
        direct, on_padded = model(x, t, grade), model(padded, t, grade)
    assert torch.allclose(direct, on_padded[..., 2:38, 2:38], atol=1e-6)


def test_native_size_needs_the_explicit_setting_and_leaves_the_frozen_hash_alone():
    native = load_config(str(REPO / "configs" / "vy_improve_g1.yaml"))
    assert int(native.data.image_size) == 180 and bool(native.native.pad_denoiser)
    check_denoiser_geometry(native)
    with pytest.raises(ValueError, match="divisible"):
        check_denoiser_geometry(load_config(str(REPO / "configs" / "vy_improve_g1.yaml"), ["native.pad_denoiser=false"]))
    assert str(native.record.gen_sampling) == "sqrt_inverse_frequency"
    assert [float(native.edit.strength), float(native.edit.guidance)] == [0.45, 3.0]
    base = load_config(str(REPO / "configs" / "dip2.yaml"))
    assert not bool(base.native.pad_denoiser)
    assert config_hash(base, FROZEN_SECTIONS) == "f81e85ca6f7f21ee"     # the hash frozen in the full run of 2026-11-23


def test_transitions_within_a_grade_are_allowed_and_downward_ones_are_not():
    cfg = load_config(None, ["augment.transitions=[[3,3],[4,4],[2,3]]"])
    assert [list(t) for t in cfg.augment.transitions] == [[3, 3], [4, 4], [2, 3]]
    with pytest.raises(ValueError, match="upward"):
        load_config(None, ["augment.transitions=[[3,2]]"])


def test_a_within_grade_plan_takes_sources_of_that_grade_only():
    rows = pd.DataFrame({"file": [f"p{i}_dip2.png" for i in range(12)], "pid": np.arange(12), "split": "train",
                         "kl_v00": [0, 1, 2, 3, 3, 3, 4, 4, 2, 0, 1, 3]})
    plan = plan_edits(rows, [[3, 3], [4, 4]], {3: 9, 4: 5}, seed=7)
    assert (plan["source_grade"] == plan["target_grade"]).all()
    assert plan.groupby("target_grade").size().to_dict() == {3: 9, 4: 5}
    assert plan[plan["target_grade"] == 3]["source_file"].nunique() == 4      # every KL 3 crop is used
    assert plan["seed"].is_unique
