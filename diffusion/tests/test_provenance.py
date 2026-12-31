"""A stored artifact may only be used under the manifest (the participant split) it was made with.

The first test is the regression for a real gap found in review: resuming the
denoiser used to load a checkpoint without asking which manifest it was
trained under, and the next save then labelled it with the current manifest.
The other tests cover the same rule for every other reader and writer.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import torch

import hoagen.train as train_module
from hoagen.audit import build_manifest, write_outputs
from hoagen.bilevel import bilevel_finetune
from hoagen.cli import cmd_report
from hoagen.config import load_config
from hoagen.downstream import freeze_decisions, run_downstream
from hoagen.evaluate import evaluate_edits
from hoagen.generate import chosen_settings, generate_synthetic, load_editor, load_synthetic
from hoagen.layout import RunPaths
from hoagen.provenance import (IncompatibleArtifactError, LeakageError, differing_keys, preprocessing_of,
                               require_compatible, require_same_manifest, stamp)
from hoagen.rating import build_rating_packet
from hoagen.train import (check_resume, load_classifier, load_cvae, load_denoiser, train_diffusion,
                          train_reference_classifier)
from hoagen.tune import screen_settings, select_settings
from hoagen.utils import read_json

SMOKE_CONFIG = str(Path(__file__).resolve().parents[1] / "configs" / "smoke.yaml")
CPU = torch.device("cpu")


def _config(run_dir, sheet, image_dir, *overrides):
    """The dry-run configuration with a very short denoiser training, pointed at one run directory."""
    return load_config(SMOKE_CONFIG, [f"run_dir={run_dir}", f"data.sheet={sheet}", f"data.image_dir={image_dir}",
                                      "diffusion.steps=20", "diffusion.eval_every=10", "classifier.steps=40",
                                      "classifier.eval_every=20", *overrides])


def _audit(cfg):
    manifest, audit = build_manifest(cfg)
    write_outputs(manifest, audit, cfg.run_dir)
    return manifest


def _saved(path):
    return torch.load(path, map_location="cpu")


# --------------------------------------------------------------------------- resuming the denoiser


def test_resume_refuses_a_checkpoint_trained_under_another_split(fixture_data, tmp_path, monkeypatch):
    sheet, image_dir = fixture_data["sheet"], fixture_data["image_dir"]
    cfg = _config(tmp_path, sheet, image_dir)
    before = _audit(cfg)
    train_diffusion(cfg, CPU)                                    # 20 steps under the first split
    checkpoint, log = tmp_path / "diffusion" / "checkpoint.pt", tmp_path / "diffusion" / "log.jsonl"
    first_digest = RunPaths(cfg).manifest_digest()
    assert _saved(checkpoint)["manifest_sha256"] == first_digest
    checkpoint_bytes, log_text = checkpoint.read_bytes(), log.read_text()

    # The split is drawn again in the same run directory (another seed), which replaces the manifest.
    redrawn = _config(tmp_path, sheet, image_dir, "split.seed=7", "diffusion.steps=40")
    after = _audit(redrawn)
    assert RunPaths(redrawn).manifest_digest() != first_digest
    # What would leak: participants the checkpoint was trained on are validation or test participants now.
    trained_on = set(before.loc[before["split"] == "train", "pid"])
    held_out_now = set(after.loc[after["split"] != "train", "pid"])
    assert len(trained_on & held_out_now) > 10

    # The refusal has to come before anything of the checkpoint is put to use. To prove the order,
    # loading state into any model or optimizer, or preparing any crop, is made to fail loudly.
    def must_not_happen(*args, **kwargs):
        raise AssertionError("checkpoint state or data was loaded before the manifest check")

    with monkeypatch.context() as patched:
        patched.setattr(torch.nn.Module, "load_state_dict", must_not_happen)
        patched.setattr(torch.optim.Optimizer, "load_state_dict", must_not_happen)
        patched.setattr(train_module, "load_split", must_not_happen)
        with pytest.raises(LeakageError, match="different manifest"):
            train_diffusion(redrawn, CPU, resume=True)

    # Nothing was continued and nothing was relabelled: the files are byte for byte what they were,
    # the checkpoint still names the manifest it belongs to, and readers refuse it as well.
    assert checkpoint.read_bytes() == checkpoint_bytes and log.read_text() == log_text
    assert _saved(checkpoint)["manifest_sha256"] == first_digest
    with pytest.raises(LeakageError):
        load_denoiser(redrawn, CPU)

    # Without --resume a new training starts from scratch under the new manifest. That is allowed.
    summary = train_diffusion(redrawn, CPU)
    assert summary["steps_done"] == 40 and summary["resumed_from_step"] is None
    assert _saved(checkpoint)["manifest_sha256"] == RunPaths(redrawn).manifest_digest() == summary["manifest_sha256"]


def test_resume_continues_the_same_training_and_only_its_length_may_change(fixture_data, tmp_path):
    sheet, image_dir = fixture_data["sheet"], fixture_data["image_dir"]
    cfg = _config(tmp_path, sheet, image_dir)
    _audit(cfg)
    first = train_diffusion(cfg, CPU)
    checkpoint, log = tmp_path / "diffusion" / "checkpoint.pt", tmp_path / "diffusion" / "log.jsonl"
    start = _saved(checkpoint)
    assert first["steps_done"] == 20 and start["step"] == 20 and start["seed"] == 0
    assert start["preprocessing"] == preprocessing_of(cfg)

    # Same manifest, same settings, more steps: the training goes on where it stopped.
    longer = _config(tmp_path, sheet, image_dir, "diffusion.steps=40")
    second = train_diffusion(longer, CPU, resume=True)
    continued = _saved(checkpoint)
    assert second["steps_done"] == 40 and second["resumed_from_step"] == 20
    assert continued["step"] == 40 and continued["ema_updates"] == 40
    assert continued["manifest_sha256"] == start["manifest_sha256"]
    assert [json.loads(line)["step"] for line in log.read_text().splitlines()] == [10, 20, 30, 40]
    assert any(not torch.equal(continued["model"][k], start["model"][k]) for k in start["model"])

    # Asking for a length that is already reached changes nothing on disk.
    frozen = checkpoint.read_bytes()
    again = train_diffusion(longer, CPU, resume=True)
    assert "nothing to do" in again["resume"] and checkpoint.read_bytes() == frozen

    # Any other change is refused, and the message names what differs.
    for override, named in [("diffusion.timesteps=50", "timesteps"), ("diffusion.schedule=cosine", "schedule"),
                            ("diffusion.lr=0.01", "lr"), ("diffusion.base_channels=8", "base_channels"),
                            ("data.intensity=none", "intensity"), ("data.image_size=64", "image_size"),
                            ("data.joints=[dip2]", "joints"), ("seed=5", "seed")]:
        changed = _config(tmp_path, sheet, image_dir, "diffusion.steps=60", override)
        with pytest.raises(IncompatibleArtifactError, match=named):
            train_diffusion(changed, CPU, resume=True)
    assert checkpoint.read_bytes() == frozen
    # The settings that describe only the length and the reporting of a training are free.
    check_resume(continued, _config(tmp_path, sheet, image_dir, "diffusion.steps=999", "diffusion.eval_every=3",
                                    "diffusion.max_minutes=1"), continued["manifest_sha256"])


def test_a_manifest_replaced_during_training_is_not_stamped_on_the_checkpoint(fixture_data, tmp_path, monkeypatch):
    """The recorded manifest is the one the data was loaded from, not whatever is on disk at save time."""
    sheet, image_dir = fixture_data["sheet"], fixture_data["image_dir"]
    cfg = _config(tmp_path / "run", sheet, image_dir)
    _audit(cfg)
    loaded_digest = RunPaths(cfg).manifest_digest()
    _audit(_config(tmp_path / "other", sheet, image_dir, "split.seed=7"))
    replacement = (tmp_path / "other" / "manifest.csv").read_bytes()
    real_validation = train_module.diffusion_validation_loss

    def replace_manifest_then_validate(*args, **kwargs):
        (tmp_path / "run" / "manifest.csv").write_bytes(replacement)     # as if the audit were re-run mid-training
        return real_validation(*args, **kwargs)

    monkeypatch.setattr(train_module, "diffusion_validation_loss", replace_manifest_then_validate)
    summary = train_diffusion(cfg, CPU)
    monkeypatch.undo()
    assert RunPaths(cfg).manifest_digest() != loaded_digest              # the file on disk did change
    saved = _saved(tmp_path / "run" / "diffusion" / "checkpoint.pt")
    assert saved["manifest_sha256"] == summary["manifest_sha256"] == loaded_digest
    # So the mismatch stays visible, and both the reader and the resume path refuse the checkpoint.
    with pytest.raises(LeakageError):
        load_denoiser(cfg, CPU)
    with pytest.raises(LeakageError):
        train_diffusion(_config(tmp_path / "run", sheet, image_dir, "diffusion.steps=40"), CPU, resume=True)


# --------------------------------------------------------------------------- every other reader


def test_every_stored_artifact_records_the_manifest_it_was_made_under(smoke):
    _, cfg = smoke
    paths = RunPaths(cfg)
    digest = paths.manifest_digest()
    checkpoints = [paths.classifier / "best.pt", paths.diffusion / "checkpoint.pt", paths.cvae / "checkpoint.pt",
                   paths.bilevel / "checkpoint.pt", paths.visit_probe / "best.pt"]
    checkpoints += sorted(paths.downstream.glob("*/seed*/best.pt")) + sorted(paths.tune.glob("candidate_*/classifier/best.pt"))
    assert len(checkpoints) == 5 + len(cfg.downstream.arms) * len(cfg.downstream.seeds) + int(cfg.tune.top_k)
    for checkpoint in checkpoints:
        saved = _saved(checkpoint)
        assert saved["manifest_sha256"] == digest, checkpoint
        require_compatible(saved, cfg, digest, str(checkpoint))
    records = [paths.classifier / "summary.json", paths.diffusion / "summary.json", paths.cvae / "summary.json",
               paths.tune / "screen.json", paths.tune / "selected.json", paths.synthetic / "summary.json",
               paths.downstream / "val_summary.json", paths.evaluation / "edit_metrics.json",
               paths.rating / "STATUS.json", paths.bilevel / "summary.json", paths.visit_probe / "visit_probe.json",
               paths.test / "test_metrics.json", paths.decisions]
    records += sorted(paths.tune.glob("candidate_*/synthetic/summary.json"))
    for record in records:
        assert read_json(record)["manifest_sha256"] == digest, record
    report = read_json(paths.root / "report.json")
    assert report["made_under_another_manifest"] == [] and report["without_a_recorded_manifest"] == []


def test_artifacts_from_another_split_are_refused_by_every_reader(smoke, tmp_path):
    _, cfg = smoke
    run = tmp_path / "run"
    shutil.copytree(cfg.run_dir, run)
    base = [f"run_dir={run}", f"data.sheet={cfg.data.sheet}", f"data.image_dir={cfg.data.image_dir}"]
    same = load_config(SMOKE_CONFIG, base)
    paths = RunPaths(same)
    digest = paths.manifest_digest()
    # Under the manifest they were made with, everything loads.
    load_classifier(paths.classifier / "best.pt", CPU, same, digest)
    assert chosen_settings(same)[1] == "tune/selected.json"
    load_editor(same, CPU)
    load_synthetic(same, paths.load_manifest())

    # The split is drawn again in place. Every stored artifact now belongs to the old split.
    redrawn = load_config(SMOKE_CONFIG, base + ["split.seed=7"])
    manifest = _audit(redrawn)
    new_digest = RunPaths(redrawn).manifest_digest()
    assert new_digest != digest
    decisions_before = paths.decisions.read_bytes()

    classifiers = [paths.classifier / "best.pt"] + sorted(paths.downstream.glob("*/seed*/best.pt"))
    for checkpoint in classifiers:                               # the judge and every downstream arm
        with pytest.raises(LeakageError):
            load_classifier(checkpoint, CPU, redrawn, new_digest)
    refused = {
        "tuned settings": lambda: chosen_settings(redrawn),
        "generator": lambda: load_editor(redrawn, CPU, {"strength": 0.3, "guidance": 1.0, "steps": 2, "eta": 0.0,
                                                        "mask": "none"}),
        "vae": lambda: load_cvae(redrawn, CPU),
        "synthetic set": lambda: load_synthetic(redrawn, manifest),
        "tune screen (judge)": lambda: screen_settings(redrawn, CPU),
        "tune pick (screen)": lambda: select_settings(redrawn, CPU),
        "generate": lambda: generate_synthetic(redrawn, CPU),
        "downstream": lambda: run_downstream(redrawn, CPU),
        "edit evaluation": lambda: evaluate_edits(redrawn, CPU),
        "rating packet": lambda: build_rating_packet(redrawn, CPU),
        "bilevel": lambda: bilevel_finetune(redrawn, CPU),
        "resume": lambda: train_diffusion(redrawn, CPU, resume=True),
        "freeze": lambda: freeze_decisions(redrawn, force=True),
    }
    for name, call in refused.items():
        with pytest.raises(LeakageError):
            call()
        assert paths.decisions.read_bytes() == decisions_before, name     # in particular, nothing got frozen
    # The report names the stale outputs instead of presenting them as current.
    report = cmd_report(redrawn)
    assert {"classifier_real", "diffusion", "synthetic", "tune_selected", "downstream_validation",
            "decisions"} <= set(report["made_under_another_manifest"])

    # Retraining under the new manifest is the way forward, and it works.
    train_reference_classifier(redrawn, CPU)
    load_classifier(paths.classifier / "best.pt", CPU, redrawn, new_digest)


def test_a_checkpoint_that_does_not_say_where_it_came_from_is_refused(smoke, tmp_path):
    _, cfg = smoke
    paths = RunPaths(cfg)
    digest = paths.manifest_digest()
    saved = _saved(paths.classifier / "best.pt")
    unmarked = {k: v for k, v in saved.items() if k not in ("manifest_sha256", "preprocessing")}
    torch.save(unmarked, tmp_path / "unmarked.pt")
    with pytest.raises(LeakageError, match="does not record the manifest"):
        load_classifier(tmp_path / "unmarked.pt", CPU, cfg, digest)
    torch.save({**unmarked, "manifest_sha256": digest}, tmp_path / "half.pt")
    with pytest.raises(IncompatibleArtifactError, match="how its crops were prepared"):
        load_classifier(tmp_path / "half.pt", CPU, cfg, digest)


def test_artifacts_made_with_another_crop_preparation_are_refused(smoke):
    _, cfg = smoke
    other = load_config(SMOKE_CONFIG, [f"run_dir={cfg.run_dir}", f"data.sheet={cfg.data.sheet}",
                                       f"data.image_dir={cfg.data.image_dir}", "data.intensity=none"])
    paths = RunPaths(other)
    digest = paths.manifest_digest()                 # the manifest does not depend on the intensity setting
    with pytest.raises(IncompatibleArtifactError, match="intensity"):
        load_classifier(paths.classifier / "best.pt", CPU, other, digest)
    for call in (lambda: load_denoiser(other, CPU), lambda: load_cvae(other, CPU), lambda: chosen_settings(other),
                 lambda: load_synthetic(other, paths.load_manifest())):
        with pytest.raises(IncompatibleArtifactError, match="intensity"):
            call()


# --------------------------------------------------------------------------- the helpers themselves


def test_provenance_helpers(cfg):
    recorded = stamp(cfg, "a" * 64)
    assert recorded["manifest_sha256"] == "a" * 64 and set(recorded["preprocessing"]) == {
        "image_size", "intensity", "intensity_percentiles", "background_max"}
    require_same_manifest("a" * 64, "a" * 64, "x")
    with pytest.raises(LeakageError, match="different manifest"):
        require_same_manifest("a" * 64, "b" * 64, "x")
    for missing in (None, ""):
        with pytest.raises(LeakageError, match="does not record"):
            require_same_manifest(missing, "b" * 64, "x")
    require_compatible(recorded, cfg, "a" * 64, "x")
    # Lists and tuples are the same value; a key on one side only is a difference.
    assert differing_keys({"a": [1, 2], "b": 1}, {"a": (1, 2), "b": 1}) == []
    assert differing_keys({"a": 1}, {"a": 1, "b": 2}) == ["b"]
    assert differing_keys({"a": 1, "b": 3}, {"a": 2, "b": 3}, ["a", "b"]) == ["a"]


def test_manifest_and_its_digest_come_from_one_read(cfg, audited):
    paths = RunPaths(cfg)
    manifest, digest = paths.load_manifest_and_digest()
    assert digest == paths.manifest_digest() == read_json(paths.audit_json)["manifest_sha256"]
    assert len(manifest) == len(audited[0]) and list(manifest["file"]) == list(audited[0]["file"])
