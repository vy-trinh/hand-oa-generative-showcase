"""The three 128 px generator configurations of the proposal experiments differ only in the sampling strength."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from hoagen import foldgen
from hoagen.config import load_config

ROOT = Path(__file__).resolve().parents[1]
NAMES = {"g128_a00": "uniform", "g128_a05": "sqrt_inverse_frequency", "g128_a10": "inverse_frequency"}


def test_the_three_configurations_are_the_first_run_configuration_except_for_the_sampling():
    first = yaml.safe_load((ROOT / "configs" / "vy_run.yaml").read_text())
    for name, sampling in NAMES.items():
        cfg = yaml.safe_load((ROOT / "configs" / "proposal" / f"{name}.yaml").read_text())
        assert cfg.pop("record") == {"gen_sampling": sampling}
        assert cfg.pop("run_dir").endswith(f"/proposal_completion_20261203/{name}")
        expected = dict(first)
        expected.pop("run_dir")
        assert cfg == expected and cfg["data"]["image_size"] == 128 and cfg["data"]["intensity"] == "none"
        assert str(load_config(ROOT / "configs" / "proposal" / f"{name}.yaml").record.gen_sampling) == sampling


def test_inverse_frequency_draws_every_grade_equally_often_and_the_two_older_options_are_unchanged():
    labels = np.repeat(np.arange(5), [6401, 1289, 1895, 158, 129])          # the train crops of the shared split
    base = ROOT / "configs" / "proposal"
    weights, info = foldgen.generator_sampling(load_config(base / "g128_a10.yaml"), labels)
    assert info["sampling"] == "inverse_frequency" and info["expected_grade_shares"] == [0.2] * 5
    assert np.allclose(weights.numpy()[labels == 4], 1 / 129) and np.allclose(weights.numpy()[labels == 0], 1 / 6401)
    weights, info = foldgen.generator_sampling(load_config(base / "g128_a05.yaml"), labels)
    assert info["sampling"] == "sqrt_inverse_frequency" and np.allclose(weights.numpy()[labels == 3], 1 / np.sqrt(158))
    assert 0.12 < info["expected_grade_shares"][3] + info["expected_grade_shares"][4] < 0.14
    weights, info = foldgen.generator_sampling(load_config(base / "g128_a00.yaml"), labels)
    assert weights is None and info["sampling"] == "uniform"
    assert info["expected_grade_shares"][3] + info["expected_grade_shares"][4] == pytest.approx(287 / 9872, abs=1e-4)


def test_an_unknown_sampling_name_is_refused():
    with pytest.raises(ValueError, match="gen_sampling"):
        load_config(ROOT / "configs" / "proposal" / "g128_a05.yaml", ["record.gen_sampling=balanced"])
