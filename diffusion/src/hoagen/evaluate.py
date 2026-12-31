"""Looking at and measuring the edits themselves (validation sources only).

There is no ground-truth "after" image for any source, so nothing here compares
an output with a true target picture. What can be measured:

* **grids** for human eyes: source, a real crop of the requested grade from
  another person (a reference for what that grade looks like, not a target for
  this joint), and the outputs;
* **proxy grade agreement**: what the frozen real-only classifier calls the
  output. Reported next to that classifier's recall on real crops of the same
  grade, because the proxy cannot be more trustworthy than the classifier;
* **preservation** outside the joint band, where no change was requested;
* **change** inside the band, reported as an amount, never as an error;
* **diversity** between seeds, and a **memorisation** check: is an output
  closer to some training crop than to its own source?
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from .config import Cfg
from .data import load_split, select_rows, to_uint8
from .generate import chosen_settings, load_editor, run_plan
from .layout import RunPaths
from .metrics import classification_metrics, region_similarity
from .train import load_classifier, predict_logits
from .tune import plan_per_transition
from .utils import write_json


def _at(positions) -> torch.Tensor:
    """Row positions (from pandas/NumPy) as an index tensor."""
    return torch.as_tensor(np.array(positions, dtype=np.int64))


def _small(x: torch.Tensor, side: int = 64) -> torch.Tensor:
    """Images averaged down to at most ``side`` pixels per side and flattened, for distance computations."""
    factor = max(1, x.shape[-1] // side)
    return F.avg_pool2d(x, factor).flatten(1)


def nearest_training_distance(queries: torch.Tensor, train: torch.Tensor, batch: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Root-mean-square pixel distance from each query to its nearest training crop, and that crop's index."""
    q, t = _small(queries), _small(train)
    best, where = [], []
    for start in range(0, q.shape[0], batch):
        d = torch.cdist(q[start:start + batch], t) / (q.shape[1] ** 0.5)
        value, index = d.min(dim=1)
        best.append(value)
        where.append(index)
    return torch.cat(best).numpy(), torch.cat(where).numpy()


def labelled_grid(path: Path, columns: list[tuple[str, torch.Tensor]], title: str, max_rows: int) -> None:
    """Save a grid with one row per source and a text header above every column."""
    rows = min(max_rows, columns[0][1].shape[0])
    size = columns[0][1].shape[-1]
    scale = max(1, 128 // size)                      # tiny images are enlarged so the labels fit
    cell = size * scale
    header = 30
    canvas = Image.new("L", (cell * len(columns), header + cell * rows), 0)
    draw = ImageDraw.Draw(canvas)
    draw.text((3, 2), title, fill=255)
    for c, (label, batch) in enumerate(columns):
        draw.text((c * cell + 3, 16), label, fill=200)
        for r in range(rows):
            tile = Image.fromarray(to_uint8(batch[r, 0]))
            if scale > 1:
                tile = tile.resize((cell, cell), Image.Resampling.NEAREST)
            canvas.paste(tile, (c * cell, header + r * cell))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def evaluate_edits(cfg: Cfg, device: torch.device) -> dict:
    """Edit validation sources with the chosen settings and write grids and metrics."""
    paths = RunPaths(cfg)
    e = cfg.evaluate
    manifest, digest = paths.load_manifest_and_digest()
    val_rows = select_rows(cfg, manifest, "val")
    train = load_split(cfg, manifest, "train")
    val = load_split(cfg, manifest, "val")
    classifier = load_classifier(paths.classifier / "best.pt", device, cfg, digest)   # refuses a judge from another split
    settings, settings_source = chosen_settings(cfg, digest)
    editor = load_editor(cfg, device, settings, digest)
    seeds_per_source = int(e.seeds_per_source)
    plan = plan_per_transition(val_rows, [list(t) for t in cfg.augment.transitions],
                               int(e.sources_per_transition), int(e.seed), seeds_per_source)
    sources, outputs = run_plan(cfg, editor, manifest, plan)

    predicted = predict_logits(classifier, outputs, device).argmax(1).numpy()
    source_predicted = predict_logits(classifier, sources, device).argmax(1).numpy()
    regions = {k: v.numpy() for k, v in region_similarity(sources, outputs, editor.band).items()}
    targets = plan["target_grade"].to_numpy()

    # --- how good is the judge itself on real validation crops?
    val_predicted = predict_logits(classifier, val.x, device).argmax(1).numpy()
    judge = classification_metrics(val.y.numpy(), val_predicted)

    # --- memorisation: distance to the nearest training crop, against the distance to the own source.
    nearest, nearest_index = nearest_training_distance(outputs, train.x)
    to_source = (_small(outputs) - _small(sources)).pow(2).mean(1).sqrt().numpy()
    real_reference, _ = nearest_training_distance(val.x, train.x)
    train_files = train.rows["file"].to_numpy()

    per_transition = {}
    for (source_grade, target_grade), block in plan.groupby(["source_grade", "target_grade"]):
        rows = block.index.to_numpy()
        # Diversity: for one source and target, how different are the outputs of different seeds inside the band?
        inside = (editor.band >= 0.5).float().expand(1, 1, *outputs.shape[-2:])
        spreads = []
        for _, same_source in block.groupby("source_file"):
            members = same_source.index.to_numpy()
            if len(members) > 1:
                stack = outputs[_at(members)]
                deviation = ((stack - stack.mean(0, keepdim=True)) ** 2 * inside).sum(dim=(1, 2, 3)) / inside.sum()
                spreads.append(float(deviation.mean().sqrt()))
        recall = judge["recall_per_grade"][int(target_grade)]
        per_transition[f"KL{int(source_grade)}->KL{int(target_grade)}"] = {
            "edits": int(len(rows)), "distinct_sources": int(block["source_file"].nunique()),
            "proxy_exact_agreement": float((predicted[rows] == targets[rows]).mean()),
            "proxy_within_one_grade": float((np.abs(predicted[rows] - targets[rows]) <= 1).mean()),
            "proxy_mean_predicted_grade_of_output": float(predicted[rows].mean()),
            "proxy_mean_predicted_grade_of_source": float(source_predicted[rows].mean()),
            "judge_recall_on_real_validation_crops_of_target_grade": recall,
            "outside_band_ssim": float(regions["outside_ssim"][rows].mean()),
            "outside_band_mae": float(regions["outside_mae"][rows].mean()),
            "inside_band_change": float(regions["inside_change"][rows].mean()),
            "seed_spread_inside_band_rms": float(np.mean(spreads)) if spreads else None,
            "median_distance_to_own_source": float(np.median(to_source[rows])),
            "median_distance_to_nearest_training_crop": float(np.median(nearest[rows])),
            "outputs_closer_to_a_training_crop_than_to_own_source": int((nearest[rows] < to_source[rows]).sum()),
        }
        # --- the grid for this transition: one row per source.
        first = block[block["repeat"] == 0].index.to_numpy()
        reference_pool = np.flatnonzero(train.y.numpy() == int(target_grade))
        rng = np.random.default_rng(int(e.seed) + int(target_grade))
        reference = train.x[_at(rng.choice(reference_pool, len(first), replace=len(reference_pool) < len(first)))] \
            if len(reference_pool) else torch.full_like(sources[_at(first)], -1.0)
        columns = [(f"source KL{int(source_grade)}", sources[_at(first)]),
                   (f"real KL{int(target_grade)} (other)", reference)]
        for repeat in range(seeds_per_source):
            members = block[block["repeat"] == repeat].index.to_numpy()
            columns.append((f"edit to KL{int(target_grade)} #{repeat + 1}", outputs[_at(members)]))
        labelled_grid(paths.evaluation / f"grid_KL{int(source_grade)}_to_KL{int(target_grade)}.png", columns,
                      f"KL{int(source_grade)}->KL{int(target_grade)} {editor.kind}, val sources. "
                      "Col 2: other person, not a target", int(e.grid_rows))

    plan.assign(proxy_predicted_grade=predicted, proxy_predicted_grade_of_source=source_predicted,
                outside_band_ssim=regions["outside_ssim"], outside_band_mae=regions["outside_mae"],
                inside_band_change=regions["inside_change"], distance_to_own_source=to_source,
                distance_to_nearest_training_crop=nearest,
                nearest_training_crop=train_files[nearest_index]).to_csv(
        paths.evaluation / "edits.csv", index=False, lineterminator="\n")
    np.save(paths.evaluation / "edit_outputs.npy", outputs.numpy().astype(np.float16))

    result = {
        "split": "validation sources (never used for training)", "generator": editor.kind,
        "settings": editor.settings, "settings_source": settings_source, "mask": editor.settings.get("mask", "none"),
        "edits": int(len(plan)), "by_transition": per_transition, "manifest_sha256": digest,
        "overall": {
            "proxy_exact_agreement": float((predicted == targets).mean()),
            "outside_band_ssim": float(regions["outside_ssim"].mean()),
            "inside_band_change": float(regions["inside_change"].mean()),
            "outputs_closer_to_a_training_crop_than_to_own_source": int((nearest < to_source).sum()),
        },
        "judge": {"what": "frozen real-only classifier, scored on real validation crops",
                  "macro_f1": judge["macro_f1"], "recall_per_grade": judge["recall_per_grade"],
                  "support_per_grade": judge["support_per_grade"]},
        "real_validation_distance_to_nearest_training_crop": {
            "median": float(np.median(real_reference)), "p01": float(np.percentile(real_reference, 1))},
        "caveats": [
            "Proxy agreement is not realism and not clinical correctness; a classifier can be satisfied by artifacts.",
            "When the mask is 'band', the area outside the band is copied from the source, so outside-band "
            "similarity is 1 by construction and carries no information.",
            "Change inside the band is the requested effect; it is reported as an amount, not as an error.",
            "No output is compared with a true later image of the same joint: none exists in this data.",
        ],
    }
    write_json(paths.evaluation / "edit_metrics.json", result)
    return result
