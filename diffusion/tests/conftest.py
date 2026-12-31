"""Shared test fixtures: a made-up data set, its audit, and one full dry run of the pipeline."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from hoagen.audit import build_manifest, write_outputs
from hoagen.cli import cmd_smoke
from hoagen.config import load_config
from hoagen.fixtures import make_fixture

REPO = Path(__file__).resolve().parents[1]
SMOKE_CONFIG = str(REPO / "configs" / "smoke.yaml")

torch.set_num_threads(4)

# --------------------------------------------------------------------------- no model fitting outside a cluster job
# Rule of this project: everything that fits a model or takes a gradient runs in a scheduled cluster job, including
# the tiny models of these tests. A marker on a test is not enough to keep that rule (a test file added to a command
# by hand, with an unmarked fitting test in it, did fit toy models on a laptop on 2026-12-03). So the rule is enforced
# here, for the whole test session and before any fixture runs: unless the process is a scheduled job that says so
# (JOB_ID set by the scheduler and HOAGEN_GRADIENTS_ALLOWED=cluster-job set by the job script, the condition
# scripts/vy_bilevel/blcore.py uses), building an optimizer or asking for a gradient SKIPS the test that does it.
NO_FITTING_REASON = ("this test builds an optimizer or takes a gradient: model fitting runs in scheduled cluster jobs only "
                     "(scripts/scc/fixed/pc_tests.qsub); it is skipped on this machine")


def fitting_allowed_here() -> bool:
    import os

    return bool(os.environ.get("JOB_ID")) and os.environ.get("HOAGEN_GRADIENTS_ALLOWED") == "cluster-job"


def _skip_instead(*args, **kwargs):
    pytest.skip(NO_FITTING_REASON)


if not fitting_allowed_here():
    torch.optim.Optimizer.__init__ = _skip_instead        # every optimizer class calls this when it is built
    torch.Tensor.backward = _skip_instead
    torch.autograd.backward = _skip_instead
    torch.autograd.grad = _skip_instead


# --------------------------------------------------------------------------- the site's base folder, for tests only
# Committed configurations name the cluster's base folder as ${HOA_BASE} (docs/proposal_completion/NORMALIZATION.json).
# No test reads or writes below it; tests that load such a configuration only parse it. So the test session gives the
# variable a value that is no real folder, unless the caller set one. The test that an UNSET variable is an error
# (tests/test_proposal_normalize.py) removes it for itself.
TEST_ONLY_HOA_BASE = "/hoa-base-of-the-test-session-not-a-real-folder"


@pytest.fixture(scope="session", autouse=True)
def site_base_for_tests():
    import os

    before = os.environ.get("HOA_BASE")
    if before is None:
        os.environ["HOA_BASE"] = TEST_ONLY_HOA_BASE
    yield os.environ["HOA_BASE"]
    if before is None:
        os.environ.pop("HOA_BASE", None)


def pytest_report_header(config):
    return ("model fitting: ALLOWED (scheduled cluster job)" if fitting_allowed_here()
            else "model fitting: NOT ALLOWED on this machine; a test that builds an optimizer or takes a gradient is skipped")


@pytest.fixture(scope="session")
def fixture_data(tmp_path_factory):
    """The cartoon data set with its planted problems."""
    return make_fixture(tmp_path_factory.mktemp("fixture"))


@pytest.fixture(scope="session")
def cfg(fixture_data, tmp_path_factory):
    """The smoke configuration pointed at the fixture, with its own run directory."""
    run = tmp_path_factory.mktemp("run")
    return load_config(SMOKE_CONFIG, [f"run_dir={run}", f"data.sheet={fixture_data['sheet']}",
                                      f"data.image_dir={fixture_data['image_dir']}"])


@pytest.fixture(scope="session")
def audited(cfg):
    """Manifest and audit report of the fixture, written to the run directory."""
    manifest, audit = build_manifest(cfg)
    write_outputs(manifest, audit, cfg.run_dir)
    return manifest, audit


@pytest.fixture(scope="session")
def smoke(tmp_path_factory):
    """One end-to-end dry run (every stage, tiny budgets, CPU). Returns its result and configuration."""
    out = tmp_path_factory.mktemp("smoke")
    result = cmd_smoke(SMOKE_CONFIG, str(out), [])
    fixture_dir = out / "fixture_data"
    run_cfg = load_config(SMOKE_CONFIG, [f"run_dir={out / 'run'}", f"data.sheet={fixture_dir / 'hand.xlsx'}",
                                         f"data.image_dir={fixture_dir / 'Finger Joints'}"])
    return result, run_cfg
