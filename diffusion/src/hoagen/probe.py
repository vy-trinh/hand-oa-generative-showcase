"""Audit question: do the crops look like their v00 grade or like their v06 grade?

The archive has one crop per joint and no visit in the file name, while the
sheet has a grade for two visits. For most joints both grades are equal, so
they cannot tell the visits apart. For the joints whose grade *changed*, a
classifier that has only ever seen unchanged joints can be asked what it sees:

* train on joints of TRAIN participants whose grade is the same at both visits;
* for joints graded ``a`` at v00 and ``b`` at v06, place the classifier's
  expected grade between that of unchanged joints at ``a`` and at ``b``
  (unchanged joints of validation participants).

Position 0 means "looks like the v00 grade", 1 means "looks like the v06 grade".

How much this can show. A joint whose grade moved by one step is a borderline
joint almost by definition: it looks "between" the two grades at either visit,
so one-step changes land near the middle whichever visit the crop shows.
Changes of two or more grades separate the two readings better and are
reported on their own. A pair of grades is only used when the probe itself
separates them on unchanged joints by at least ``MIN_SPAN`` grades. The result
is evidence, not proof, and the test participants are never used.
"""

from __future__ import annotations

import numpy as np
import torch

from .config import Cfg
from .data import load_rows
from .layout import RunPaths
from .metrics import cluster_bootstrap, percentile_interval
from .train import fit_classifier, load_classifier, predict_logits
from .utils import write_json

MIN_SPAN = 0.5       # the probe must tell the two grades apart by this much (expected grade) to place a joint
MIN_JOINTS = 5       # fewer changed joints than this are not reported as a pair


def visit_probe(cfg: Cfg, device: torch.device) -> dict:
    paths = RunPaths(cfg)
    manifest, digest = paths.load_manifest_and_digest()
    rows = manifest[manifest["usable"] & manifest["joint"].isin(list(cfg.data.joints))
                    & manifest["audit_kl_v06"].notna() & (manifest["split"] != "test")].reset_index(drop=True)
    stable = rows["kl_v00"] == rows["audit_kl_v06"]
    train = load_rows(cfg, rows[stable & (rows["split"] == "train")])
    val = load_rows(cfg, rows[stable & (rows["split"] == "val")])
    changed_rows = rows[~stable].reset_index(drop=True)
    if len(changed_rows) == 0:
        raise ValueError("no joint with a different grade at the two visits among the train/val crops")
    changed = load_rows(cfg, changed_rows)
    fit = fit_classifier(cfg, device, train.x, train.y, torch.arange(len(train)), val, seed=int(cfg.seed),
                         augment=True, out_dir=paths.visit_probe, manifest_sha256=digest)
    model = load_classifier(paths.visit_probe / "best.pt", device, cfg, digest)
    grades = torch.arange(5, dtype=torch.float32)

    def expected(x: torch.Tensor) -> np.ndarray:
        return (predict_logits(model, x, device).softmax(1) * grades).sum(1).numpy()

    e_val, y_val = expected(val.x), val.y.numpy()
    e_changed = expected(changed.x)
    p_changed = predict_logits(model, changed.x, device).argmax(1).numpy()
    v00 = changed_rows["kl_v00"].astype(int).to_numpy()
    v06 = changed_rows["audit_kl_v06"].astype(int).to_numpy()
    groups = changed_rows["group_id"].to_numpy()
    # Expected grade of unchanged validation joints, per grade: the reference points.
    anchor = {g: float(e_val[y_val == g].mean()) for g in range(5) if (y_val == g).sum() >= 5}

    def usable_pair(a: int, b: int) -> bool:
        return a in anchor and b in anchor and abs(anchor[b] - anchor[a]) >= MIN_SPAN

    pairs = {}
    for a in range(5):
        for b in range(5):
            members = np.flatnonzero((v00 == a) & (v06 == b))
            if a == b or len(members) < MIN_JOINTS:
                continue
            entry = {"changed_joints": int(len(members)), "mean_expected_grade": float(e_changed[members].mean()),
                     "unchanged_at_v00_grade": anchor.get(a), "unchanged_at_v06_grade": anchor.get(b),
                     "prediction_equals_v00_grade": float((p_changed[members] == a).mean()),
                     "prediction_equals_v06_grade": float((p_changed[members] == b).mean())}
            entry["position_0_is_v00_1_is_v06"] = (
                float((e_changed[members].mean() - anchor[a]) / (anchor[b] - anchor[a])) if usable_pair(a, b) else None)
            pairs[f"KL{a}->KL{b}"] = entry

    def pooled(select) -> tuple[float | None, list[float] | None, int]:
        """Mean position over all changed joints of the selected pairs, with a participant bootstrap."""
        keep = np.array([usable_pair(a, b) and select(a, b) for a, b in zip(v00, v06)])
        if keep.sum() < MIN_JOINTS:
            return None, None, int(keep.sum())
        low = np.array([anchor.get(a, np.nan) for a in v00])
        high = np.array([anchor.get(b, np.nan) for b in v06])
        with np.errstate(invalid="ignore", divide="ignore"):
            position = (e_changed - low) / (high - low)

        def statistic(index: np.ndarray) -> np.ndarray:
            chosen = index[keep[index]]
            return np.asarray([position[chosen].mean() if len(chosen) else np.nan])

        boot = cluster_bootstrap(groups, statistic, 1000, seed=int(cfg.seed) + 11)
        return float(position[keep].mean()), percentile_interval(boot[:, 0]), int(keep.sum())

    summary = {}
    for name, select in (("one_grade_up", lambda a, b: b - a == 1), ("two_or_more_grades_up", lambda a, b: b - a >= 2),
                         ("any_change", lambda a, b: True)):
        value, interval, count = pooled(select)
        summary[name] = {"changed_joints": count, "mean_position_0_is_v00_1_is_v06": value,
                         "ci95_participant_bootstrap": interval}
    result = {
        "joints": list(cfg.data.joints), "participants_used": "train and validation only", "manifest_sha256": digest,
        "probe_trained_on": {"unchanged_train_crops": len(train), "unchanged_val_crops": len(val)},
        "probe_val_macro_f1": float(fit["val"]["macro_f1"]),
        "expected_grade_of_unchanged_validation_joints": anchor,
        "changed_crops_scored": int(len(v00)),
        "prediction_equals_v00_grade": float((p_changed == v00).mean()),
        "prediction_equals_v06_grade": float((p_changed == v06).mean()),
        "by_grade_pair": pairs,
        "pooled": summary,
        "min_span_to_use_a_pair": MIN_SPAN,
        "reading": "0 = the crops look like their v00 (baseline) grade, 1 = like their v06 grade. One-grade changes "
                   "are borderline joints and sit near the middle under either reading; changes of two or more "
                   "grades are the informative ones. Intervals cover the sampling of changed joints only, not "
                   "the probe's own error, and which crops exist depends on the v06 grade (see the audit).",
    }
    write_json(paths.visit_probe / "visit_probe.json", result)
    return result
