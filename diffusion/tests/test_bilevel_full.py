"""Tests of the bilevel campaign's core (scripts/vy_bilevel/blcore.py, task HOA-BILEVEL-FULL-20261128).

Two kinds of tests live here. Tests that only compare numbers of forward passes or of files run anywhere. Tests
that compute a gradient are marked ``gradients`` and are SKIPPED unless they run inside a scheduled cluster job
(``bl_tests.qsub`` sets the switch): no gradient is computed on a laptop or a login node.

The gradient tests use the production functions with small networks in 64-bit floats: a tiny denoiser, a tiny
classifier with BatchNorm and a smooth activation (so that a finite difference is exact; the production DenseNet
has ReLU and is checked separately by ``bl.py gradcheck``), 16 px crops, the same edit, resize, augmentation, loss,
AdamW step and two-stage gradient.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "vy_bilevel"))
import blcore as B  # noqa: E402

from hoagen.config import Cfg  # noqa: E402
from hoagen.data import band_mask  # noqa: E402
from hoagen.diffusion import Schedule, ddim_edit  # noqa: E402
from hoagen.models import build_denoiser  # noqa: E402

gradients = pytest.mark.skipif(not B.in_cluster_job(), reason="computes gradients: runs in scheduled cluster jobs only")
SIZE, CLS = 16, 20


class TinyNet(nn.Module):
    """A small classifier with the parts that matter for the inner step: BatchNorm, dropout, a final linear layer."""

    def __init__(self, activation=nn.SiLU, dropout: float = 0.0) -> None:
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(3, 6, 3, padding=1), nn.BatchNorm2d(6), activation(),
                                      nn.Conv2d(6, 8, 3, stride=2, padding=1), nn.BatchNorm2d(8), activation())
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(8, B.GRADES))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x).mean(dim=(2, 3)))


def tiny_denoiser(seed: int = 3):
    torch.manual_seed(seed)
    model = build_denoiser(Cfg(base_channels=8, channel_mults=[1, 2], blocks_per_level=1, attention_levels=[1], dropout=0.0)).double()
    for parameter in model.parameters():                       # layers that start at zero would ignore their input
        if float(parameter.detach().abs().sum()) == 0.0:
            nn.init.normal_(parameter, std=0.05)
    return model, Schedule(100, "linear").to(torch.device("cpu"), torch.float64)


def tiny_store(seed: int = 5, n: int = 48) -> B.Store:
    g = torch.Generator().manual_seed(seed)
    x_gen = (torch.rand(n, 1, SIZE, SIZE, generator=g, dtype=torch.float64) * 1.6 - 0.8)
    matrix = B.pillow_bicubic_matrix(SIZE, CLS)
    x_cls = B.pillow_resize((x_gen + 1.0) / 2.0, matrix)
    y = torch.arange(n) % B.GRADES
    aux = torch.rand(n, 4, generator=g, dtype=torch.float64)
    aux[:, 3] = (torch.arange(n) % 3 != 0).double()
    fold = torch.tensor([B.HOLDOUT if i % 6 == 5 else (i // 6) % B.N_FOLDS for i in range(n)])
    return B.Store(x_gen=x_gen, x_cls=x_cls, y=y, aux=aux, fold=fold)


def tiny_state(net_module: nn.Module, world: int, seed: int, lr: float = 0.05) -> B.ClassifierState:
    g = torch.Generator().manual_seed(100 + seed)
    params = {k: v.detach().clone().requires_grad_(True) for k, v in net_module.named_parameters()}
    buffers = {k: v.detach().clone() for k, v in net_module.named_buffers()}
    aux_weight = (torch.randn(3, 8, generator=g, dtype=torch.float64) * 0.3).requires_grad_(True)
    aux_bias = (torch.randn(3, generator=g, dtype=torch.float64) * 0.1).requires_grad_(True)
    names = [*params, "aux.weight", "aux.bias"]
    shapes = [*[v.shape for v in params.values()], aux_weight.shape, aux_bias.shape]
    m = {k: torch.randn(s, generator=g, dtype=torch.float64) * 1e-2 for k, s in zip(names, shapes)}
    v = {k: torch.rand(s, generator=g, dtype=torch.float64) * 1e-3 + 1e-4 for k, s in zip(names, shapes)}
    return B.ClassifierState(params=params, buffers=buffers, aux_weight=aux_weight, aux_bias=aux_bias, m=m, v=v, step=7,
                             lr=lr, world=world, seed=seed, epoch=1)


def tiny_problem(inner_steps: int = 1, activation=nn.SiLU):
    """Everything an outer update needs, small and in 64-bit floats. Returns a dict."""
    denoiser, schedule = tiny_denoiser()
    store = tiny_store()
    torch.manual_seed(11)
    module = TinyNet(activation).double()
    with torch.no_grad():                                       # BatchNorm statistics that are not the defaults
        for layer in module.modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.running_mean.uniform_(-0.2, 0.2)
                layer.running_var.uniform_(0.5, 1.5)
                layer.weight.uniform_(0.6, 1.4)
                layer.bias.uniform_(-0.2, 0.2)
    states = [tiny_state(module, world, seed=world) for world in range(B.N_FOLDS)]
    net = B.FunctionalNet(module, module.classifier[1])
    band = band_mask(SIZE, Cfg(band_center=0.5, band_half_height=0.3, band_feather=0.1)).double()
    setup = B.Setup(net=net, recipe=B.Recipe(), augment=B.Augment(), matrix=B.pillow_bicubic_matrix(SIZE, CLS), band=band,
                    floor=-0.7, strength=0.4, guidance=2.0, steps=3)
    g = torch.Generator().manual_seed(21)
    pool = torch.nonzero(store.fold != B.HOLDOUT).squeeze(1)
    source = pool[torch.randperm(len(pool), generator=g)[:8]]
    targets = torch.tensor([3, 4, 1, 2, 3, 4, 3, 4])
    noise = torch.randn(8, 1, SIZE, SIZE, generator=g, dtype=torch.float64)
    real_index, outer_index, seeds = [], [], []
    for world in range(B.N_FOLDS):
        items = B.inner_items(store, world, {3: 2, 4: 3})
        real_index.append([items[torch.randint(len(items), (6,), generator=g)] for _ in range(inner_steps)])
        outer_index.append(B.balanced_draw(B.by_grade(store, store.fold == world), 2, g))
        seeds.append([(1000 + 10 * world + j, 2000 + 10 * world + j) for j in range(inner_steps)])
    return {"denoiser": denoiser, "schedule": schedule, "store": store, "states": states, "setup": setup,
            "source": source, "targets": targets, "noise": noise, "real_index": real_index, "outer_index": outer_index,
            "seeds": seeds}


def generate(p: dict, checkpoint_steps: bool = False) -> torch.Tensor:
    return B.make_edits(p["setup"], p["denoiser"], p["schedule"], p["store"].x_gen[p["source"]], p["targets"], p["noise"],
                        checkpoint_steps=checkpoint_steps)


def builders(p: dict, generated, create_graph: bool = True) -> list:
    source_fold = p["store"].fold[p["source"]]
    return B.world_loss_functions(p["setup"], p["store"], p["states"], generated, None if generated is None else p["targets"],
                                  source_fold, p["real_index"], p["outer_index"], p["seeds"], create_graph)


def objective(p: dict) -> torch.Tensor:
    """Mean outer loss over the worlds as ONE graph (the reference the two-stage gradient is compared with)."""
    generated = generate(p)
    return torch.stack([build() for build in builders(p, generated)]).mean()


# --------------------------------------------------------------------------- forward-only tests (run anywhere)


def test_roles_are_stratified_disjoint_and_keep_the_manifest_holdout():
    rng = np.random.default_rng(0)
    rows = []
    for pid in range(1, 401):
        split = "train" if pid <= 300 else ("val" if pid <= 350 else "test")
        role = ("outer" if pid % 5 == 0 else "inner") if split == "train" else ""
        for joint in ("dip2", "dip3"):
            rows.append({"file": f"{pid}_{joint}.png", "pid": pid, "kl_v00": int(rng.choice(5, p=[0.6, 0.15, 0.19, 0.03, 0.03])),
                         "split": split, "usable": True, "bilevel_role": role})
    manifest = pd.DataFrame(rows)
    roles = B.make_roles(manifest)
    assert roles.equals(B.make_roles(manifest))                                  # the same roles every time
    audit = B.audit_roles(manifest, roles)
    assert set(roles["pid"]) == set(range(1, 301)) and audit["train_participants"] == 300
    assert set(roles.loc[roles["fold"] == B.HOLDOUT, "pid"]) == {p for p in range(1, 301) if p % 5 == 0}
    pool = roles[roles["fold"] != B.HOLDOUT]
    assert sorted(pool["fold"].unique()) == list(range(B.N_FOLDS))
    for grade, block in pool.groupby("top_grade"):                               # every stratum is spread evenly
        counts = block["fold"].value_counts()
        assert counts.max() - counts.min() <= 1, f"stratum {grade} is not dealt evenly"
    for world in audit["worlds"].values():
        assert world["inner_participants"] + world["outer_participants"] == len(pool)
    bad = manifest.copy()
    bad.loc[bad["pid"] == 1, "bilevel_role"] = ["inner", "outer"]
    with pytest.raises(ValueError):
        B.make_roles(bad)
    leaked = pd.concat([roles, pd.DataFrame([{"pid": 320, "manifest_role": "inner", "meta_role": "pool", "fold": 0,
                                               "top_grade": 0, "crops": 2}])], ignore_index=True)
    with pytest.raises(ValueError):
        B.audit_roles(manifest, leaked)


@pytest.mark.parametrize("source,target", [(180, 224), (16, 20)])
def test_resize_matrix_reproduces_pillow_bicubic(source, target):
    rng = np.random.default_rng(source)
    smooth = Image.fromarray(rng.integers(0, 256, (source // 6, source // 6), dtype=np.uint8)).resize((source, source), Image.Resampling.BILINEAR)
    images = [np.asarray(smooth), rng.integers(0, 256, (source, source), dtype=np.uint8)]
    images.append(np.where(np.arange(source)[None, :] > source // 2, 255, 0).astype(np.uint8) * np.ones((source, 1), np.uint8))
    matrix = B.pillow_bicubic_matrix(source, target)
    assert torch.allclose(matrix.sum(dim=1), torch.ones(target, dtype=torch.float64))
    # Pillow rounds after each of its two passes. The second pass spreads the first rounding (at most 0.5) with
    # weights whose absolute values sum to at most `spread`, and then rounds again (at most 0.5).
    spread = float(matrix.abs().sum(dim=1).max())
    assert 1.0 <= spread < 1.3
    for pixels in images:
        theirs = np.asarray(Image.fromarray(pixels).convert("RGB").resize((target, target), Image.Resampling.BICUBIC))[:, :, 0]
        mine = B.pillow_resize(torch.from_numpy(pixels.copy())[None, None].double() / 255.0, matrix)[0, 0].numpy() * 255.0
        difference = np.abs(mine - theirs.astype(np.float64))
        assert difference.max() <= 0.5 * spread + 0.5 + 1e-9 and difference.mean() < 0.35


def test_differentiable_edit_is_the_pipeline_edit():
    p = tiny_problem()
    sources = p["store"].x_gen[p["source"]]
    mask = B.edit_mask(p["setup"].band, sources, p["setup"].floor)
    with torch.no_grad():
        reference = ddim_edit(p["denoiser"], p["schedule"], sources, p["targets"], p["noise"], strength=0.4, guidance=2.0,
                              steps=3, mask=mask)
        plain, stepped = generate(p), generate(p, checkpoint_steps=True)
    assert torch.equal(plain, reference) and torch.equal(stepped, reference)
    assert float((plain - sources).abs()[mask.expand_as(sources) == 0].max()) < 1e-12   # outside the mask: the source
    assert float((plain - sources).abs().max()) > 1e-3                                   # inside it: an edit


def test_functional_net_reproduces_the_module_in_both_modes():
    torch.manual_seed(2)
    module = TinyNet(nn.ReLU, dropout=0.0).double()
    with torch.no_grad():
        for layer in module.modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.running_mean.uniform_(-0.3, 0.3)
                layer.running_var.uniform_(0.5, 1.5)
                layer.weight.uniform_(0.5, 1.5)
                layer.bias.uniform_(-0.3, 0.3)
    reference = copy.deepcopy(module)
    net = B.FunctionalNet(module, module.classifier[1])
    params = {k: v.detach().clone() for k, v in reference.named_parameters()}
    buffers = {k: v.detach().clone() for k, v in reference.named_buffers()}
    untouched = {k: v.clone() for k, v in buffers.items()}
    x = torch.randn(7, 3, CLS, CLS, dtype=torch.float64)
    with torch.no_grad():
        reference.eval()
        expected_eval = reference(x)
        got_eval, features, after = net(params, buffers, x, train=False)
        assert torch.allclose(got_eval, expected_eval, atol=1e-12) and after == {} and features.shape == (7, 8)
        reference.train()
        expected_train = reference(x)                              # this call also updates the module's statistics
        got_train, _, after = net(params, buffers, x, train=True)
        assert torch.allclose(got_train, expected_train, atol=1e-10)
        updated = dict(reference.named_buffers())
        assert set(after) == {k for k in updated if k.endswith(("running_mean", "running_var"))}
        for key, value in after.items():
            assert torch.allclose(value, updated[key], atol=1e-12), key
        for key, value in buffers.items():                         # the statistics that were passed in are untouched
            assert torch.equal(value, untouched[key]), key
        reference.eval()
        again, _, _ = net(params, {**buffers, **after}, x, train=False)
        assert torch.allclose(again, reference(x), atol=1e-10)     # evaluation with the statistics after the step


def test_recipe_loss_equals_a_plain_reimplementation():
    rng = np.random.default_rng(4)
    logits, features = rng.normal(size=(9, 5)), rng.normal(size=(9, 8))
    targets = np.array([0, 1, 2, 3, 4, 3, 4, 0, 2])
    aux = rng.uniform(size=(9, 4))
    aux[:, 3] = [1, 1, 0, 1, 0, 1, 1, 0, 1]
    weight, bias = rng.normal(size=(3, 8)) * 0.4, rng.normal(size=3) * 0.2
    r = B.Recipe()

    def smooth_l1(a, b):
        d = np.abs(a - b)
        return np.where(d < 1.0, 0.5 * d * d, d - 0.5)

    def bce(z, t, pos=1.0):
        return pos * t * np.log1p(np.exp(-z)) + (1 - t) * np.log1p(np.exp(z))

    shifted = logits - logits.max(1, keepdims=True)
    log_p = shifted - np.log(np.exp(shifted).sum(1, keepdims=True))
    p_t = np.exp(log_p[np.arange(9), targets])
    expected = np.mean(-(1 - p_t) ** 2.0 * log_p[np.arange(9), targets] * np.array(r.class_weights)[targets])
    expected += 0.12 * smooth_l1((np.exp(log_p) * np.arange(5)).sum(1), targets).mean()
    lse = lambda z: np.log(np.exp(z).sum(1))
    expected += 0.45 * bce(lse(logits[:, 3:]) - lse(logits[:, :3]), (targets >= 3).astype(float), 1.6).mean()
    severe = targets >= 3
    expected += 0.55 * bce(logits[severe, 4] - logits[severe, 3], (targets[severe] >= 4).astype(float), 0.85).mean()
    pred = features @ weight.T + bias
    sig = 1 / (1 + np.exp(-pred))
    per_row = smooth_l1(sig[:, 0], aux[:, 0]) + smooth_l1(sig[:, 1], aux[:, 1]) + 0.5 * bce(pred[:, 2], aux[:, 2])
    expected += 0.35 * (per_row * aux[:, 3]).sum() / aux[:, 3].sum()
    got = B.recipe_loss(torch.from_numpy(logits), torch.from_numpy(targets), torch.from_numpy(features),
                        torch.from_numpy(weight), torch.from_numpy(bias), torch.from_numpy(aux), r)
    assert abs(float(got) - float(expected)) < 1e-10
    no_scores = aux.copy()
    no_scores[:, 3] = 0.0                                          # a batch of generated crops only: no auxiliary term
    without = B.recipe_loss(torch.from_numpy(logits), torch.from_numpy(targets), torch.from_numpy(features),
                            torch.from_numpy(weight), torch.from_numpy(bias), torch.from_numpy(no_scores), r)
    assert abs(float(without) - (float(expected) - 0.35 * (per_row * aux[:, 3]).sum() / aux[:, 3].sum())) < 1e-10


def test_recipe_numbers_come_from_the_recipe_file():
    import shlex

    import yaml
    recipe_file = Path(__file__).resolve().parents[1] / "configs" / "vy_eval" / "recipe_v5_dn121_mt.yaml"
    assert B.sha256_file(recipe_file) == B.RECIPE_SHA256
    flags = shlex.split(yaml.safe_load(recipe_file.read_text())["flags"])
    assert B.recipe_from_flags(flags) == B.Recipe()                # the defaults in the code ARE the recipe's numbers
    assert B.augment_from_flags(flags) == B.Augment()
    assert abs(B.cosine_lr(B.Recipe(), 0) - 8e-5) < 1e-18 and abs(B.cosine_lr(B.Recipe(), 45) - 1e-6) < 1e-18


def test_mixes_and_inner_items():
    assert sum(B.MIXES["sev"].values()) == 287 and sum(B.MIXES["all"].values()) == 803
    per_target = {t: sum(n for (s, tt), n in B.MIXES["all"].items() if tt == t) for t in range(1, 5)}
    assert per_target == {1: 258, 2: 258, 3: 158, 4: 129}
    assert all(s <= t for s, t in B.TRANSITIONS) and len(B.TRANSITIONS) == 13
    store = tiny_store()
    for world in range(B.N_FOLDS):
        items = B.inner_items(store, world, {3: 5, 4: 9})
        assert not bool(((store.fold[items] == world) | (store.fold[items] == B.HOLDOUT)).any())
        kept = (store.fold != world) & (store.fold != B.HOLDOUT)
        for grade, multiplier in ((0, 1), (3, 5), (4, 9)):
            assert int((store.y[items] == grade).sum()) == multiplier * int((kept & (store.y == grade)).sum())


def test_gradient_code_refuses_to_run_outside_a_cluster_job(monkeypatch):
    monkeypatch.delenv("JOB_ID", raising=False)
    monkeypatch.delenv("HOAGEN_GRADIENTS_ALLOWED", raising=False)
    assert not B.in_cluster_job()
    with pytest.raises(RuntimeError):
        B.require_cluster_job("this test")


# --------------------------------------------------------------------------- gradient tests (cluster jobs only)


FD_STEPS = [1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6, 3e-7, 1e-7]


class ClampProbe:
    """Records, for one evaluation of the loss, which values every ``Tensor.clamp`` call clipped.

    The clamps (the clipped clean-image estimate of each denoising step, the clips of the resize and of the
    augmentation) are the only places where the tiny problem's loss is not smooth: it is continuous there, but its
    slope changes. Two evaluations whose clip patterns differ lie on different smooth pieces.
    """

    def __enter__(self):
        self.states, self.original = [], torch.Tensor.clamp
        probe = self

        def recording(tensor, *args, **kwargs):
            out = probe.original(tensor, *args, **kwargs)
            probe.states.append((out != tensor).flatten())
            return out

        torch.Tensor.clamp = recording
        return self

    def __exit__(self, *_):
        torch.Tensor.clamp = self.original


def clip_changes(a: list, b: list) -> int:
    """Number of values that are clipped in one evaluation and not in the other."""
    assert len(a) == len(b)
    return int(sum(int((x != y).sum()) for x, y in zip(a, b)))


def finite_difference_sweep(p: dict, parameters: list, grads: list, direction: list) -> dict:
    """Central differences of the outer loss along ``direction`` for every step of FD_STEPS, with their two error sources.

    Cancellation grows like 1/step: the two losses agree in all but their last digits, and what is left is divided
    by 2 * step. The rounding floor of the loss is MEASURED: the loss is evaluated at eight points so close to the
    start (1e-13 to 8e-13 along the direction) that its true change is far below one unit in the last place, so
    every difference seen there is rounding. The other error grows with the step: curvature, and the clamps (see
    ClampProbe). For every step the number of values whose clip state differs between the two evaluated points is
    counted; where it is not zero the two points lie on different smooth pieces of the loss.
    """
    originals = [q.detach().clone() for q in parameters]

    def loss_at(offset: float):
        with torch.no_grad():
            for q, original, d in zip(parameters, originals, direction):
                q.copy_(original + offset * d)
        with ClampProbe() as probe:
            value = objective(p).item()
        with torch.no_grad():
            for q, original in zip(parameters, originals):
                q.copy_(original)
        return value, probe.states

    analytic = sum(float((g * d).sum()) for g, d in zip(grads, direction))
    centre, centre_states = loss_at(0.0)
    floor = max(abs(loss_at(j * 1e-13)[0] - centre) for j in range(1, 9))
    floor = max(floor, abs(centre) * 2.3e-16)                        # never below one unit in the last place
    rows = []
    for step in FD_STEPS:
        (plus, plus_states), (minus, minus_states) = loss_at(step), loss_at(-step)
        numeric = (plus - minus) / (2.0 * step)
        rows.append({"step": step, "loss_plus": plus, "loss_minus": minus, "finite_difference": numeric,
                     "absolute_difference": abs(analytic - numeric),
                     "relative_difference": abs(analytic - numeric) / max(abs(analytic), abs(numeric), 1e-300),
                     "rounding_error_expected_at_this_step": floor / (2.0 * step),
                     "clip_states_that_differ_between_the_two_points": clip_changes(plus_states, minus_states)})
    return {"analytic_directional_derivative": analytic, "loss": centre, "rounding_floor_of_the_loss": floor,
            "clamp_calls_per_evaluation": len(centre_states), "values_under_a_clamp": int(sum(len(s) for s in centre_states)),
            "values_clipped_at_the_start": int(sum(int(s.sum()) for s in centre_states)), "rows": rows}


@gradients
@pytest.mark.parametrize("inner_steps", [1, 2])
def test_hypergradient_of_the_outer_loss_matches_a_finite_difference(inner_steps, tmp_path):
    """The analytic gradient of the OUTER LOSS ALONE against central differences, with a recorded step-size sweep.

    History. Job 8997759 compared at the single step 1e-6 with a tolerance of 1e-5 and failed for one direction
    (derivative 9.1e-7, difference 2.2e-11, relative 2.4e-5). Job 8997776 ran the sweep: in every direction three
    to six consecutive steps agreed within 1e-6 (down to 3e-9); below them the differences were inside the measured
    rounding error; above them they rose abruptly, which a rounding or a curvature error cannot do. The loss has
    clamps, so it is piecewise smooth, and a finite difference across a clamp boundary is a secant over two pieces.

    A finite difference is a local statement, so the criterion is about the steps where it is local:
      (a) PLATEAU (asserted): at least three CONSECUTIVE steps agree with the analytic value within a relative
          1e-6. This is ten times stricter than the single-step tolerance it replaces, and one lucky step cannot
          meet it.
      (b) SMALL STEPS (asserted): at every step from the largest plateau step downward the difference is at most
          1e-6 of the value plus 20 times the rounding error expected at that step from the measured rounding floor.
      (c) LARGE STEPS (audited, not asserted): every step above the plateau whose difference exceeds the bound of
          (b) is labelled with its cause as measured: "clip boundary" when at least one clip state differs between
          its two points, otherwise "curvature". No linearity at large steps is required.
    Every number of every sweep is written to a JSON file, whether the test passes or not.
    """
    import json
    import os

    p = tiny_problem(inner_steps)
    parameters = list(p["denoiser"].parameters())
    generated = generate(p, checkpoint_steps=True)
    grads, on_crops, values = B.hypergradient(generated, builders(p, generated), parameters)
    assert all(g is not None and bool(torch.isfinite(g).all()) for g in grads)
    norm = B.gradient_norm(grads)
    assert norm > 1e-8 and float(on_crops.abs().max()) > 0.0
    assert abs(float(np.mean(values)) - objective(p).item()) < 1e-12
    torch.manual_seed(77)
    directions = {"along_the_gradient": [g / norm for g in grads]}
    for j in range(3):                                             # three random directions of unit length
        raw = [torch.randn_like(q) for q in parameters]
        length = torch.sqrt(sum((d ** 2).sum() for d in raw))
        directions[f"random_{j + 1}"] = [d / length for d in raw]
    record = {"task": B.TASK, "inner_steps": inner_steps, "gradient_norm": norm, "weights": int(sum(q.numel() for q in parameters)),
              "steps": FD_STEPS, "criterion": test_hypergradient_of_the_outer_loss_matches_a_finite_difference.__doc__,
              "job": os.environ.get("JOB_ID"), "directions": {}}
    failures = []
    for label, direction in directions.items():
        sweep = finite_difference_sweep(p, parameters, grads, direction)
        analytic, rows = sweep["analytic_directional_derivative"], sweep["rows"]
        within = [r["relative_difference"] < 1e-6 for r in rows]
        runs = list(_runs(within))                                       # runs of consecutive steps within 1e-6, as index lists
        longest = max(runs, key=len, default=[])
        bound = [1e-6 * abs(analytic) + 20.0 * r["rounding_error_expected_at_this_step"] for r in rows]
        explained = [r["absolute_difference"] <= b for r, b in zip(rows, bound)]
        crossing = [r["clip_states_that_differ_between_the_two_points"] > 0 for r in rows]
        first = longest[0] if longest else len(rows)                     # index of the largest plateau step
        small_side = [i for i in range(first, len(rows)) if not explained[i]]
        audit = [{"step": rows[i]["step"], "relative_difference": rows[i]["relative_difference"],
                  "clip_states_that_differ": rows[i]["clip_states_that_differ_between_the_two_points"],
                  "cause": "clip boundary between the two points" if crossing[i] else "curvature (no clip state differs)"}
                 for i in range(first) if not explained[i]]
        sweep.update({"plateau_steps": [rows[i]["step"] for i in longest], "longest_run_of_steps_within_1e-6": len(longest),
                      "small_steps_explained_by_rounding": not small_side,
                      "large_steps_beyond_the_rounding_bound": audit,
                      "steps_with_a_clip_state_change": [rows[i]["step"] for i in range(len(rows)) if crossing[i]],
                      "smallest_relative_difference": min(r["relative_difference"] for r in rows)})
        record["directions"][label] = sweep
        if abs(analytic) <= 1e-10:
            failures.append(f"{label}: the directional derivative is {analytic}")
        if len(longest) < 3:
            failures.append(f"{label} (a): only {len(longest)} consecutive steps within 1e-6")
        if small_side:
            failures.append(f"{label} (b): steps {[rows[i]['step'] for i in small_side]} at or below the plateau are not explained by rounding")
    record["passed"] = not failures
    record["failures"] = failures
    folder = Path(os.environ.get("HOAGEN_TEST_ARTIFACTS") or tmp_path)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"finite_difference_sweep_K{inner_steps}.json").write_text(json.dumps(record, indent=1) + "\n")
    assert not failures, failures


def _runs(flags: list):
    """The runs of consecutive True values of ``flags``, each as the list of its positions."""
    current = []
    for position, flag in enumerate(flags):
        if flag:
            current.append(position)
        elif current:
            yield current
            current = []
    if current:
        yield current


@gradients
def test_two_stage_gradient_equals_one_backward_pass():
    p = tiny_problem(2)
    parameters = list(p["denoiser"].parameters())
    single = torch.autograd.grad(objective(p), parameters)
    generated = generate(p)
    staged, _, _ = B.hypergradient(generated, builders(p, generated), parameters)
    stepped = generate(p, checkpoint_steps=True)
    checkpointed, _, _ = B.hypergradient(stepped, builders(p, stepped), parameters)
    scale = max(float(g.abs().max()) for g in single)
    assert scale > 0.0
    for a, b, c in zip(single, staged, checkpointed):
        assert float((a - b).abs().max()) <= 1e-9 * scale and float((a - c).abs().max()) <= 1e-9 * scale


@gradients
def test_without_generated_crops_the_generator_gets_no_gradient():
    """Three independent cases. Each builds its own edits (same sources, same noise): a gradient call frees its graph."""
    p = tiny_problem()
    parameters = list(p["denoiser"].parameters())

    # 1. real crops only: the loss has no path to the generator at all
    loss = torch.stack([build() for build in builders(p, None)]).mean()
    assert all(g is None for g in torch.autograd.grad(loss, parameters, allow_unused=True))

    # 2. THE CONTROL: the generated crops are cut off from the generator before they reach the classifier
    generated = generate(p)
    cut = generated.detach()
    loss = torch.stack([build() for build in builders(p, cut)]).mean()
    assert all(g is None for g in torch.autograd.grad(loss, parameters, allow_unused=True))
    generated = generate(p)                                                    # a fresh graph for the two-stage call
    grads, on_crops, _ = B.hypergradient(generated, builders(p, generated.detach()), parameters)
    assert float(on_crops.abs().max()) == 0.0
    assert all(g is None or float(g.abs().max()) == 0.0 for g in grads)        # exactly zero, not merely small

    # 3. the same call with the path intact, on edits generated again from the same sources and noise
    generated = generate(p)
    live, on_crops, _ = B.hypergradient(generated, builders(p, generated), parameters)
    assert all(g is not None and bool(torch.isfinite(g).all()) for g in live)
    assert B.gradient_norm(live) > 1e-8 and float(on_crops.abs().max()) > 0.0


@gradients
def test_an_edit_of_an_outer_participant_does_not_enter_that_world():
    p = tiny_problem()
    generated = generate(p)
    source_fold = p["store"].fold[p["source"]]
    for world, state in enumerate(p["states"]):
        build = B.world_loss_functions(p["setup"], p["store"], [state], generated, p["targets"], source_fold,
                                       [p["real_index"][world]], [p["outer_index"][world]], [p["seeds"][world]])[0]
        (piece,) = torch.autograd.grad(build(), generated, retain_graph=True, allow_unused=True)
        touched = piece.abs().flatten(1).sum(dim=1) > 0
        assert not bool(touched[source_fold == world].any())                   # outer in this world: left out
        assert bool(touched[source_fold != world].all())                       # inner in this world: used


@gradients
def test_adamw_step_is_the_optimizers_step():
    torch.manual_seed(8)
    weight = nn.Parameter(torch.randn(5, 4, dtype=torch.float64))
    recipe = B.Recipe()
    optimizer = torch.optim.AdamW([weight], lr=3e-3, weight_decay=recipe.weight_decay)
    for _ in range(4):                                             # four real steps give a real optimiser state
        optimizer.zero_grad()
        (weight ** 3).sum().mul(0.1).add((weight * torch.randn_like(weight)).sum()).backward()
        optimizer.step()
    held = optimizer.state[weight]
    m, v, step = held["exp_avg"].clone(), held["exp_avg_sq"].clone(), int(held["step"])
    before = weight.detach().clone()
    optimizer.zero_grad()
    loss = (weight ** 2).sum() + weight[0, 0] * 3.0
    loss.backward()
    grad = weight.grad.clone()
    optimizer.step()
    new, m_new, v_new = B.adamw_step(before, grad, m, v, step + 1, 3e-3, recipe)
    assert torch.allclose(new, weight.detach(), atol=1e-14)
    assert torch.allclose(m_new, held["exp_avg"], atol=1e-15) and torch.allclose(v_new, held["exp_avg_sq"], atol=1e-15)
    zero = torch.zeros(3, dtype=torch.float64, requires_grad=True)   # a weight that never had a gradient: finite derivative
    out, _, _ = B.adamw_step(torch.ones(3, dtype=torch.float64), zero, torch.zeros(3, dtype=torch.float64),
                             torch.zeros(3, dtype=torch.float64), 1, 1e-3, recipe)
    (d,) = torch.autograd.grad(out.sum(), zero)
    assert bool(torch.isfinite(d).all())


@gradients
@pytest.mark.parametrize("inner_steps", [1, 2])
def test_lookahead_loss_equals_real_optimizer_steps_on_the_module(inner_steps):
    """The functional inner step against the real thing: torch.optim.AdamW on an ordinary module, then evaluation."""
    p = tiny_problem(inner_steps)
    setup, store, state = p["setup"], p["store"], p["states"][1]
    with torch.no_grad():
        generated = generate(p)
    usable = store.fold[p["source"]] != state.world
    batches = []
    generated_01 = B.generated_to_01(generated[usable], setup.matrix)
    for j, index in enumerate(p["real_index"][1]):
        batches.append(B.mixed_inner_batch(store.cls01(index), store.y[index], store.aux[index], generated_01,
                                           p["targets"][usable], setup.augment, p["seeds"][1][j]))
    outer_x, outer_y = B.normalise(store.cls01(p["outer_index"][1])), store.y[p["outer_index"][1]]
    functional = float(B.lookahead_loss(setup.net, state, batches, outer_x, outer_y, setup.recipe, create_graph=False))

    torch.manual_seed(11)
    module = TinyNet(nn.SiLU).double()                             # an ordinary module with ordinary BatchNorm
    module.load_state_dict({**{k: v.detach() for k, v in state.params.items()}, **state.buffers})
    aux_head = nn.Linear(8, 3).double()
    with torch.no_grad():
        aux_head.weight.copy_(state.aux_weight)
        aux_head.bias.copy_(state.aux_bias)
    captured = {}
    module.classifier[1].register_forward_pre_hook(lambda _m, inputs: captured.__setitem__("x", inputs[0]))
    tensors = [*module.parameters(), *aux_head.parameters()]
    names = [*[k for k, _ in module.named_parameters()], "aux.weight", "aux.bias"]
    optimizer = torch.optim.AdamW(tensors, lr=state.lr, weight_decay=setup.recipe.weight_decay)
    for name, tensor in zip(names, tensors):                       # hand the optimiser the state's moments and count
        optimizer.state[tensor] = {"step": torch.tensor(float(state.step)), "exp_avg": state.m[name].clone(),
                                   "exp_avg_sq": state.v[name].clone()}
    for x, y, aux in batches:
        module.train()
        optimizer.zero_grad()
        logits = module(x)
        B.recipe_loss(logits, y, captured["x"], aux_head.weight, aux_head.bias, aux, setup.recipe).backward()
        optimizer.step()
    module.eval()
    with torch.no_grad():
        real = float(B.balanced_cross_entropy(module(outer_x), outer_y))
    assert abs(functional - real) < 1e-9, (functional, real)


@gradients
def test_her_augmentation_and_preparation_are_reproduced():
    """Only where her package can be imported (the cluster job puts it on the path)."""
    loader_module = pytest.importorskip("hand_oa.evaluation.fast_gpu_loader")
    torch.manual_seed(5)
    x = torch.rand(6, 1, 32, 32)
    loader = object.__new__(loader_module.FastPreloadedBatchLoader)   # her method needs these attributes only
    a = B.Augment()
    loader.device = x.device
    loader.max_rotate_rad = float(np.deg2rad(a.rotate_deg))
    loader.max_translate_x_norm, loader.max_translate_y_norm = 2.0 * a.translate_x, 2.0 * a.translate_y
    loader.max_scale_jitter, loader.brightness_jitter, loader.contrast_jitter = a.scale_jitter, a.brightness, a.contrast
    loader.cutout_prob = 0.0
    torch.manual_seed(123)
    hers = loader._augment_batch(x.clone())
    torch.manual_seed(123)
    mine = B.augment_like_vy(x.clone(), a)
    assert torch.allclose(hers, mine, atol=1e-7)
    assert loader_module._IMAGENET_MEAN == B.IMAGENET_MEAN and loader_module._IMAGENET_STD == B.IMAGENET_STD


# --------------------------------------------------------------------------- file-only steps (run anywhere)


def _curve(run: str, rho: float, points: list) -> dict:
    """A run's curve with the fields the selection reads; ``points`` = (step, gain on H, standard error, gates pass)."""
    return {"run": run, "config": {"rho": rho, "lr": 1e-5, "inner_steps": 1, "updates": points[-1][0]},
            "checkpoints": [{"step": step, "checkpoint": f"checkpoint_{step:05d}.pt", "checkpoint_sha256": f"{run}{step}",
                             "holdout_gain_vs_g1": {"mean": gain, "standard_error": se, "ci95": [gain - 2 * se, gain + 2 * se]},
                             "holdout_gain_vs_no_edits": {"mean": gain - 0.01, "standard_error": se, "ci95": [0.0, 0.0]},
                             "outer_gain_vs_g1": {"mean": gain, "standard_error": se, "ci95": [0.0, 0.0]},
                             "gates_on_holdout_sources": {"passed": passed, "rms_difference_from_g1_edits": 0.01}}
                            for step, gain, se, passed in points]}


def test_selection_rule_gates_ties_secondary_and_extension(tmp_path):
    import json

    import bl

    def select(curves: dict) -> dict:
        root = tmp_path / str(len(list(tmp_path.iterdir())))
        for name, curve in curves.items():
            (root / "runs" / name).mkdir(parents=True)
            (root / "runs" / name / "curve.json").write_text(json.dumps(curve))
        assert bl.main(["select", "--out", str(root), "--eval", str(root)]) == 0
        return json.loads((root / "selection.json").read_text())

    # the lowest gain wins; a checkpoint that fails a gate is skipped; the secondary has the other trust radius
    chosen = select({"A": _curve("A", 0.02, [(25, -0.001, 0.001, True), (200, -0.004, 0.001, True), (400, -0.009, 0.001, False)]),
                     "C": _curve("C", 0.10, [(25, -0.003, 0.001, True), (200, -0.002, 0.001, True)])})
    assert (chosen["primary"]["run"], chosen["primary"]["step"]) == ("A", 200)
    assert (chosen["secondary"]["run"], chosen["secondary"]["step"]) == ("C", 25)
    assert chosen["primary_gain_is_negative"] and not chosen["extend_the_primary_run"]       # 200 is not A's last checkpoint
    # a tie goes to the earlier checkpoint, then to the run listed first
    tie = select({"A": _curve("A", 0.02, [(25, -0.002, 0.001, True), (200, -0.002, 0.001, True)]),
                  "B": _curve("B", 0.02, [(25, -0.002, 0.001, True)])})
    assert (tie["primary"]["run"], tie["primary"]["step"]) == ("A", 25) and tie["secondary"] is None
    # extension: the primary is the last checkpoint of its run and better than the one before by more than one standard error
    growing = select({"D": _curve("D", 0.10, [(600, -0.002, 0.001, True), (800, -0.004, 0.001, True), (1000, -0.006, 0.001, True)])})
    assert growing["primary"]["step"] == 1000 and growing["extend_the_primary_run"]
    flat = select({"D": _curve("D", 0.10, [(800, -0.0055, 0.001, True), (1000, -0.006, 0.001, True)])})
    assert flat["primary"]["step"] == 1000 and not flat["extend_the_primary_run"]
    # nothing negative: the lowest is still taken (at least one bilevel arm is finished whatever the screen shows)
    none = select({"B": _curve("B", 0.02, [(25, 0.003, 0.001, True), (200, 0.001, 0.001, True)])})
    assert none["primary"]["step"] == 200 and not none["primary_gain_is_negative"]


def test_paired_summary_and_gate_rules():
    import bl

    a, b = np.array([1.0, 2.0, 3.0, 4.0]), np.array([1.5, 2.5, 2.5, 4.5])
    summary = bl.paired_summary(a, b)
    assert abs(summary["mean"] - (-0.25)) < 1e-12 and summary["episodes"] == 4 and summary["share_of_episodes_below_zero"] == 0.75
    table = pd.DataFrame({"check_nearer_to_own_source": [True] * 99 + [False], "sharpness_ratio": [0.7] * 100,
                          "passes_all_three": [True] * 90 + [False] * 10, "inside_band_change": [0.05] * 100})
    gates = bl.gates_from_checks(table)
    assert gates["gate_B_passed"] and gates["gate_C_passed"] and gates["passed"] and abs(gates["share_passing_the_three_checks"] - 0.9) < 1e-12
    table.loc[:1, "check_nearer_to_own_source"] = False                                      # 3 of 100 nearer to another crop
    assert not bl.gates_from_checks(table)["passed"]
    table["check_nearer_to_own_source"] = True
    table["sharpness_ratio"] = 0.45
    assert not bl.gates_from_checks(table)["gate_C_passed"]
