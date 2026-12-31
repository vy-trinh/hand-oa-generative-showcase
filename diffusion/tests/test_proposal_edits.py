"""Pieces of scripts/proposal/pc_edits.py that need no generator (task HOA-PROPOSAL-COMPLETE-20261203)."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("pc_edits", ROOT / "scripts" / "proposal" / "pc_edits.py")
E = importlib.util.module_from_spec(spec)
sys.modules["pc_edits"] = E
spec.loader.exec_module(E)


def rows(n_people=120):
    rng = np.random.default_rng(0)
    out = []
    for pid in range(1, n_people + 1):
        for joint in ("dip2", "dip3", "dip4", "dip5"):
            out.append({"file": f"{pid}_{joint}.png", "pid": pid, "joint": joint, "kl_v00": int(rng.integers(0, 3))})
    return pd.DataFrame(out)


def test_sources_are_kl0_one_per_participant_the_same_number_per_joint_and_fixed_by_the_seed():
    table = rows()
    chosen = E.pick_sources(table, per_joint=8, seed=20261203)
    assert len(chosen) == 32 and chosen["pid"].nunique() == 32 and (chosen["kl_v00"] == 0).all()
    assert chosen["joint"].value_counts().to_dict() == {j: 8 for j in ("dip2", "dip3", "dip4", "dip5")}
    again = E.pick_sources(table.sample(frac=1.0, random_state=5), per_joint=8, seed=20261203)
    assert list(again["file"]) == list(chosen["file"])                    # the order of the manifest does not matter
    assert list(E.pick_sources(table, per_joint=8, seed=1)["file"]) != list(chosen["file"])
    with pytest.raises(ValueError):
        E.pick_sources(table, per_joint=200, seed=1)


def test_the_noise_seed_depends_on_source_and_target_only():
    seeds = {E.edit_seed(20261203, k, t) for k in range(64) for t in (1, 2, 3, 4)}
    assert len(seeds) == 256


def test_the_alignment_shift_is_zero_for_an_unchanged_crop_and_finds_a_known_shift():
    g = torch.Generator().manual_seed(0)
    source = torch.rand(2, 1, 64, 64, generator=g) * 2 - 1
    region = torch.zeros(2, 1, 64, 64)
    region[:, :, 24:40, 10:54] = 1
    dy, dx = E.best_shift(source, source.clone(), region)
    assert dy.tolist() == [0, 0] and dx.tolist() == [0, 0]
    moved = torch.roll(source, shifts=(2, -3), dims=(2, 3))             # content moved down 2 and left 3
    dy, dx = E.best_shift(source, moved, region)
    assert dy.tolist() == [2, 2] and dx.tolist() == [-3, -3]


def frozen(**changes):
    entry = {"checkpoint_sha256": "c" * 64, "strength": 0.45, "guidance": 3.0, "steps": 40}
    return {"task": E.TASK, "manifest_sha256": "m" * 64, "frozen_at": "2026-12-04T00:00:00-0500",
            "generators": {"selected_128": entry | changes}}


def test_test_crops_are_read_only_for_the_frozen_generator_setting_and_manifest():
    ok = E.check_freeze(frozen(), "selected_128", "m" * 64, "c" * 64, 0.45, 3.0, 40)
    assert ok["freeze_key"] == "selected_128"
    for bad in (dict(freeze=frozen() | {"task": "OTHER"}), dict(freeze=frozen() | {"manifest_sha256": "x" * 64}),
                dict(key="g1_reference"), dict(checkpoint="d" * 64), dict(strength=0.6), dict(steps=10), dict(guidance=5.0)):
        with pytest.raises(SystemExit):
            E.check_freeze(bad.get("freeze", frozen()), bad.get("key", "selected_128"), "m" * 64,
                           bad.get("checkpoint", "c" * 64), bad.get("strength", 0.45), bad.get("guidance", 3.0),
                           bad.get("steps", 40))


def test_the_follow_up_table_must_come_from_this_manifest_and_from_train_participants():
    good = {"inputs": {"manifest_sha256": "m" * 64, "participants_used": "split == train of the manifest only"}}
    E.check_priors(good, "m" * 64)
    with pytest.raises(SystemExit):
        E.check_priors(good, "x" * 64)
    with pytest.raises(SystemExit):
        E.check_priors({"inputs": {"manifest_sha256": "m" * 64, "participants_used": "all"}}, "m" * 64)
