"""The guard of tests/conftest.py: outside a scheduled cluster job no test can build an optimizer or take a gradient."""

import os

import pytest
import torch

from conftest import NO_FITTING_REASON, fitting_allowed_here


def test_the_condition_is_a_scheduled_job_that_says_so(monkeypatch):
    monkeypatch.delenv("JOB_ID", raising=False)
    monkeypatch.delenv("HOAGEN_GRADIENTS_ALLOWED", raising=False)
    assert not fitting_allowed_here()
    monkeypatch.setenv("HOAGEN_GRADIENTS_ALLOWED", "cluster-job")
    assert not fitting_allowed_here()                         # the variable alone is not a job
    monkeypatch.setenv("JOB_ID", "123")
    assert fitting_allowed_here()
    monkeypatch.setenv("HOAGEN_GRADIENTS_ALLOWED", "yes")
    assert not fitting_allowed_here()


def test_on_this_machine_an_optimizer_or_a_gradient_skips_the_test_that_asks_for_it():
    weight = torch.nn.Parameter(torch.zeros(3))
    if fitting_allowed_here():                                 # in a scheduled job the guard is off
        torch.optim.SGD([weight], lr=0.1)
        (weight ** 2).sum().backward()
        assert weight.grad is not None
        return
    for attempt in (lambda: torch.optim.SGD([weight], lr=0.1), lambda: torch.optim.AdamW([weight]),
                    lambda: (weight ** 2).sum().backward(), lambda: torch.autograd.grad((weight ** 2).sum(), weight)):
        with pytest.raises(pytest.skip.Exception, match="scheduled cluster jobs only"):
            attempt()
    assert weight.grad is None and "skipped on this machine" in NO_FITTING_REASON
    assert not (os.environ.get("JOB_ID") and os.environ.get("HOAGEN_GRADIENTS_ALLOWED") == "cluster-job")
