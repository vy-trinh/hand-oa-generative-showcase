"""Classification metrics, a participant-level bootstrap, and a masked structural similarity.

Written out in NumPy/PyTorch so the definitions are visible:

* a class with no true example in the evaluated set is left out of the
  macro averages (it has no recall to average);
* intervals resample *participants*, not crops, because crops of one
  participant are not independent.
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
import torch
import torch.nn.functional as F

NUM_GRADES = 5


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = NUM_GRADES) -> np.ndarray:
    """Rows are the true grade, columns the predicted grade."""
    matrix = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(matrix, (np.asarray(y_true, int), np.asarray(y_pred, int)), 1)
    return matrix


def metrics_from_confusion(matrix: np.ndarray) -> dict:
    """All reported classification metrics from one confusion matrix."""
    matrix = matrix.astype(np.float64)
    n = matrix.sum()
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    hit = np.diag(matrix)
    present = support > 0
    recall = np.divide(hit, support, out=np.zeros_like(hit), where=support > 0)
    precision = np.divide(hit, predicted, out=np.zeros_like(hit), where=predicted > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(hit), where=denom > 0)

    k = matrix.shape[0]
    grades = np.arange(k)
    distance = np.abs(grades[:, None] - grades[None, :])
    mae = float((matrix * distance).sum() / n) if n else float("nan")
    # Quadratic weighted kappa: 1 - (weighted observed disagreement / weighted chance disagreement).
    weights = (distance / (k - 1)) ** 2
    expected = np.outer(support, predicted) / n if n else np.zeros_like(matrix)
    chance = (weights * expected).sum()
    kappa = float(1.0 - (weights * matrix).sum() / chance) if chance > 0 else float("nan")

    return {
        "n": int(n),
        "accuracy": float(hit.sum() / n) if n else float("nan"),
        "balanced_accuracy": float(recall[present].mean()) if present.any() else float("nan"),
        "macro_f1": float(f1[present].mean()) if present.any() else float("nan"),
        "ordinal_mae": mae,
        "quadratic_kappa": kappa,
        "recall_per_grade": [float(r) if s > 0 else None for r, s in zip(recall, support)],
        "precision_per_grade": [float(p) if s > 0 else None for p, s in zip(precision, predicted)],
        "f1_per_grade": [float(f) if s > 0 else None for f, s in zip(f1, support)],
        "support_per_grade": [int(s) for s in support],
        "confusion_matrix": matrix.astype(int).tolist(),
    }


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = NUM_GRADES) -> dict:
    return metrics_from_confusion(confusion_matrix(y_true, y_pred, n_classes))


def cluster_bootstrap(groups: Sequence, statistic: Callable[[np.ndarray], np.ndarray], n_boot: int,
                      seed: int) -> np.ndarray:
    """Resample whole groups (participants) with replacement.

    ``statistic`` receives the row indices of one resample and returns a vector
    of numbers. The result has one row per resample.
    """
    groups = np.asarray(groups)
    unique, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == g) for g in range(len(unique))]
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        drawn = rng.integers(0, len(unique), len(unique))
        out.append(statistic(np.concatenate([members[g] for g in drawn])))
    return np.asarray(out, dtype=np.float64)


def percentile_interval(samples: np.ndarray, level: float = 0.95) -> list[float]:
    lo, hi = np.nanpercentile(samples, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return [float(lo), float(hi)]


# --------------------------------------------------------------------------- image similarity


def _gaussian_window(size: int, sigma: float, device, dtype) -> torch.Tensor:
    coords = torch.arange(size, device=device, dtype=dtype) - (size - 1) / 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :]).view(1, 1, size, size)


def ssim_map(a: torch.Tensor, b: torch.Tensor, window: int = 7, sigma: float = 1.5) -> torch.Tensor:
    """Per-pixel structural similarity of two batches of (N, 1, H, W) images in [-1, 1]."""
    kernel = _gaussian_window(window, sigma, a.device, a.dtype)
    pad = window // 2

    def blur(v: torch.Tensor) -> torch.Tensor:
        return F.conv2d(F.pad(v, (pad, pad, pad, pad), mode="reflect"), kernel)

    mu_a, mu_b = blur(a), blur(b)
    var_a = blur(a * a) - mu_a ** 2
    var_b = blur(b * b) - mu_b ** 2
    cov = blur(a * b) - mu_a * mu_b
    c1, c2 = (0.01 * 2.0) ** 2, (0.03 * 2.0) ** 2      # data range is 2 (from -1 to 1)
    return ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2))


def alignment_shift(source: torch.Tensor, output: torch.Tensor, region: torch.Tensor,
                    max_shift: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """The integer shift (dy, dx) of each output that correlates best with its source inside the region's box.

    For each image the box around the pixels where ``region`` is at least 0.5 is cut from the source; the output
    is cut at the same box moved by every shift of up to ``max_shift`` pixels each way; the shift with the highest
    correlation coefficient is returned (ties go to the smaller shift, so an unchanged image reports (0, 0)).
    A shift of (0, 0) says that the box of the edit correlates best with the box of the source where it is. This is
    a heuristic. A change of the joint itself (a narrowed space, an osteophyte, a moved edge) can lower the
    correlation at some shifts more than at others, so a reported shift may reflect the disease change that was
    requested and not a displacement of the anatomy. It is neither a pure measure of position nor of identity.
    """
    n, _, h, w = source.shape
    dy_best, dx_best = np.zeros(n, int), np.zeros(n, int)
    for i in range(n):
        ys, xs = torch.nonzero(region[i, 0] >= 0.5, as_tuple=True)
        if ys.numel() == 0:
            continue
        y0, y1 = max(int(ys.min()), max_shift), min(int(ys.max()) + 1, h - max_shift)
        x0, x1 = max(int(xs.min()), max_shift), min(int(xs.max()) + 1, w - max_shift)
        if y1 - y0 < 4 or x1 - x0 < 4:
            continue
        a = source[i, 0, y0:y1, x0:x1].double()
        a = a - a.mean()
        best = -2.0
        for dy in range(-max_shift, max_shift + 1):
            for dx in range(-max_shift, max_shift + 1):
                b = output[i, 0, y0 + dy:y1 + dy, x0 + dx:x1 + dx].double()
                b = b - b.mean()
                denom = float(a.norm() * b.norm())
                value = float((a * b).sum()) / denom if denom > 0 else -1.0
                smaller = abs(dy) + abs(dx) < abs(dy_best[i]) + abs(dx_best[i])
                if value > best + 1e-12 or (abs(value - best) <= 1e-12 and smaller):
                    best, dy_best[i], dx_best[i] = value, dy, dx
    return dy_best, dx_best


def region_similarity(source: torch.Tensor, output: torch.Tensor, band: torch.Tensor) -> dict[str, torch.Tensor]:
    """How much an edit changed the crop outside and inside the joint band (one value per image).

    Outside the band no disease feature is requested, so similarity there is a
    fair measure of whether the joint is still the same joint. Inside the band a
    change is the *goal*, so it is reported as an amount of change, never as an error.
    """
    outside = (band < 0.5).to(source.dtype).expand_as(source)
    inside = 1.0 - outside
    similarity = ssim_map(source, output)
    difference = (source - output).abs()
    area_out = outside.sum(dim=(1, 2, 3)).clamp_min(1.0)
    area_in = inside.sum(dim=(1, 2, 3)).clamp_min(1.0)
    return {
        "outside_ssim": (similarity * outside).sum(dim=(1, 2, 3)) / area_out,
        "outside_mae": (difference * outside).sum(dim=(1, 2, 3)) / area_out,
        "inside_change": (difference * inside).sum(dim=(1, 2, 3)) / area_in,
    }
