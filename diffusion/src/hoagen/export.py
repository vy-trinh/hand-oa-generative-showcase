"""Checks on a generated set, and its export as image files for a classifier outside this pipeline.

The downstream classifier of a teammate reads image files and a CSV
(``image_path``, ``target_kl``, ``source_split``). This module writes them from
the synthetic set that ``generate`` made, and it writes the real-crop controls
that a matched comparison needs. Three commands:

``check-synthetic``
    For every edit of the pool: five checks. Two are proxy checks (the frozen
    real-only classifier assigns the requested grade; it did not already assign
    that grade to the unedited source). Three use no classifier (the area
    outside the joint band kept its similarity; the edit is nearer to its own
    source than to any other training crop; the sharpness of the editable region
    stayed within a fixed ratio of its source). An edit is *accepted* when all
    five pass. Accepted does not mean correct: the requested grade is a
    request, the proxy classifier is not a reader, and the nearer-to-own-source
    comparison is a proximity check on whole crops, not evidence against
    memorised pathology or texture inside the band.

``export-synthetic --kind synthetic | roundtrip | duplicate``
    ``synthetic``: the first ``n`` accepted edits per requested grade, in pool
    order, as 8-bit grayscale PNG files at the generator's crop size.
    ``roundtrip``: real TRAIN crops of the same grades, in the same numbers,
    sent through the same crop preparation and written the same way, with no
    edit. It measures what the generator's lower resolution does by itself.
    ``duplicate``: the same real crops, listed by their original file. It
    measures what the extra weight on those grades does by itself.

``edit-gates``
    Numbers on the validation edits of ``evaluate-edits`` that are kept apart
    from proxy agreement: the agreement of the unedited sources (a no-edit
    control), the proximity check, and the sharpness ratio.

Rules enforced here:

* every source of an exported crop is a TRAIN crop of the current manifest
  (``generate.load_synthetic`` and ``data.load_rows`` refuse anything else);
* an export is written once and never overwritten;
* no auxiliary score (OP, JSN, ER) is written for any exported crop: none exists;
* intensity: the export is exact only for ``data.intensity: none``, where a
  stored value ``x`` in [-1, 1] is the grey level ``(x + 1) / 2 * 255``. With
  a per-crop stretch the written file would not be on the scale of the raw
  crops, so the export refuses that configuration.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from .config import Cfg
from .data import band_mask, load_rows, load_split, select_rows, to_uint8
from .evaluate import _small
from .generate import foreground_floor, load_synthetic
from .layout import RunPaths
from .metrics import NUM_GRADES, alignment_shift, region_similarity
from .provenance import LeakageError, require_compatible, require_same_manifest, stamp
from .train import load_classifier, predict_logits
from .utils import read_json, write_json

MANIFEST_NAME = "synthetic_manifest.csv"
RECORD_NAME = "export.json"
KINDS = ("synthetic", "roundtrip", "duplicate")
# The three columns the teammate's loader reads come first; the rest is for tracing.
CSV_COLUMNS = ["image_path", "target_kl", "source_split", "kind", "sample_id", "source_file", "source_patient_id",
               "source_kl", "seed", "pool_index", "file_sha256", "pixel_sha256", "source_file_sha256"]
CHECKS = ["check_proxy_agrees", "check_source_not_already_target", "check_outside_band_kept",
          "check_nearer_to_own_source", "check_sharpness_in_range"]
# The checks that use no classifier. An export can be limited to them (`--acceptance classifier_free`): the edits
# are then not screened by the proxy at all, and every record of such an export says so.
CLASSIFIER_FREE_CHECKS = CHECKS[2:]
# The acceptance of the proposal experiments (run plan of 2026-12-03, section 7): four predicates, none of them a
# classifier. The first two exist in checks.csv only when the checks ran with `export.proposal_checks: true`.
PROPOSAL_CHECKS = ["check_identical_outside_region", "check_shift_within_limit", "check_nearer_to_own_source",
                   "check_sharpness_in_range"]
ACCEPTANCE = {"all": CHECKS, "classifier_free": CLASSIFIER_FREE_CHECKS, "proposal": PROPOSAL_CHECKS}
NOTE = ("The requested grade is the label of an exported edit. It is a request, not a verified grade. Acceptance "
        "rests on a proxy classifier and three classifier-free checks; no human has rated these crops. The "
        "nearer-to-own-source comparison is a proximity check on whole crops and does not rule out memorised "
        "pathology or texture inside the band.")


NOTE_UNSCREENED = ("EDITS NOT SCREENED BY THE PROXY CLASSIFIER. The requested grade is the label of an exported edit; "
                   "nothing checked that an edit shows it. Only the three checks without a classifier were required "
                   "(area outside the band kept, nearer to its own source than to any other training crop, sharpness "
                   "ratio in range). No human has rated these crops.")


class SupplyError(RuntimeError):
    """The pool holds fewer accepted edits of a grade than an export asked for."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def editable_region(cfg: Cfg, mask: str, sources: torch.Tensor) -> torch.Tensor:
    """(N, 1, S, S): 1 where an edit made with ``mask`` may differ from its source."""
    if mask == "none":
        return torch.ones_like(sources)
    band = band_mask(int(cfg.data.image_size), cfg.edit).to(sources.dtype)
    if mask == "band":
        return band.expand_as(sources).clone()
    if mask == "band_foreground":
        return band * (sources > foreground_floor(cfg)).to(sources.dtype)
    raise ValueError(f"unknown edit mask: {mask}")


def region_sharpness(x: torch.Tensor, region: torch.Tensor) -> torch.Tensor:
    """Variance of the 4-neighbour Laplacian over the pixels where ``region`` is at least 0.5 (one value per image)."""
    kernel = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=x.dtype).view(1, 1, 3, 3)
    laplacian = F.conv2d(x, kernel, padding=1)
    weight = (region >= 0.5).to(x.dtype)
    count = weight.sum(dim=(1, 2, 3)).clamp_min(1.0)
    mean = (laplacian * weight).sum(dim=(1, 2, 3)) / count
    return ((laplacian - mean[:, None, None, None]) ** 2 * weight).sum(dim=(1, 2, 3)) / count


def sharpness_ratio(sources: torch.Tensor, outputs: torch.Tensor, region: torch.Tensor) -> np.ndarray:
    """Sharpness of each output over ``region`` divided by that of its source (1 where the region is empty or flat)."""
    before, after = region_sharpness(sources.float(), region), region_sharpness(outputs.float(), region)
    flat = before <= 1e-10
    ratio = torch.where(flat, torch.ones_like(before), after / before.clamp_min(1e-10))
    return ratio.numpy()


def distance_to_other_crops(outputs: torch.Tensor, reference: torch.Tensor, own: np.ndarray, batch: int = 256) -> np.ndarray:
    """Root-mean-square pixel distance from each output to the nearest reference crop that is not its own source."""
    pool, queries = _small(reference).flatten(1), _small(outputs).flatten(1)
    nearest = np.empty(len(queries), np.float32)
    for start in range(0, len(queries), batch):
        distances = torch.cdist(queries[start:start + batch], pool) / pool.shape[1] ** 0.5
        rows = torch.arange(distances.shape[0])
        distances[rows, torch.from_numpy(own[start:start + batch])] = float("inf")
        nearest[start:start + batch] = distances.min(dim=1).values.numpy()
    return nearest


NOTE_PROPOSAL = ("EDITS NOT SCREENED BY ANY CLASSIFIER. The requested grade is the label of an exported edit; nothing "
                 "checked that an edit shows it. Four predicates were required: the written 8-bit pixels equal those "
                 "of the source outside the editable region; the edited joint is shifted by at most the stated number "
                 "of pixels; the edit is nearer to its own source than to any other training crop; the sharpness "
                 "ratio is in range. No human has rated these crops.")


def _require_raw_scale(cfg: Cfg, what: str) -> None:
    if cfg.data.intensity != "none":
        raise ValueError(f"{what} needs data.intensity 'none'. With a per-crop intensity stretch a stored value is "
                         "not a grey level of the raw crop, and the written files would not be on the scale of the "
                         "real crops the downstream classifier reads.")


# --------------------------------------------------------------------------- checks on the pool


def check_synthetic(cfg: Cfg, device: torch.device) -> dict:
    """Run the five checks on every edit of ``<run_dir>/synthetic`` and store them next to the set."""
    paths = RunPaths(cfg)
    manifest, digest = paths.load_manifest_and_digest()
    directory = paths.synthetic
    images, labels, meta = load_synthetic(cfg, manifest, directory, digest)     # same manifest, TRAIN sources only
    made = read_json(directory / "summary.json")
    mask = str(made["settings"].get("mask", "none"))
    train = load_split(cfg, manifest, "train")
    position = {name: i for i, name in enumerate(train.rows["file"])}
    missing = sorted(set(meta["source_file"]) - set(position))
    if missing:
        raise LeakageError(f"{len(missing)} source(s) of the synthetic set are not train crops of this configuration")
    own = np.asarray([position[f] for f in meta["source_file"]])
    sources = train.x[own]
    targets = labels.numpy()

    classifier = load_classifier(paths.classifier / "best.pt", device, cfg, digest)   # refuses a proxy of another split
    proxy = F.softmax(predict_logits(classifier, images, device), dim=1)
    proxy_source = F.softmax(predict_logits(classifier, sources, device), dim=1)
    proxy_grade, proxy_grade_source = proxy.argmax(1).numpy(), proxy_source.argmax(1).numpy()

    band = band_mask(int(cfg.data.image_size), cfg.edit)
    regions = region_similarity(sources, images, band)
    region = editable_region(cfg, mask, sources)
    ratio = sharpness_ratio(sources, images, region)
    to_source = (_small(images) - _small(sources)).flatten(1).pow(2).mean(1).sqrt().numpy()
    to_other = distance_to_other_crops(images, train.x, own)
    low, high = (float(v) for v in cfg.export.sharpness_ratio)
    proposal = bool(cfg.export.proposal_checks)
    if proposal:
        # What the export writes for an edit, against what it writes for the untouched crop (the round-trip
        # control stores a prepared crop through the same 16-bit float step as the pool stores an edit).
        written_edit = torch.from_numpy(to_uint8(images))
        written_source = torch.from_numpy(to_uint8(sources.to(torch.float16).float()))
        # The mask has a feathered edge: a pixel with a mask value between 0 and 1 is blended and may change. Only
        # pixels whose mask value is exactly 0 must come back unchanged (corrected on 2026-12-03: the first version
        # demanded equality wherever the mask was below 0.5, which no edit of a feathered mask can meet).
        outside_changes = ((written_edit != written_source) & region.le(0.0)).flatten(1).sum(dim=1).numpy()
        identical = outside_changes == 0
        shift_dy, shift_dx = alignment_shift(sources, images, region)
        limit = int(cfg.export.max_shift_px)

    checks = pd.DataFrame({
        "index": meta["index"].to_numpy(), "source_file": meta["source_file"].to_numpy(),
        "source_grade": meta["source_grade"].to_numpy(), "target_grade": targets, "seed": meta["seed"].to_numpy(),
        "proxy_grade": proxy_grade, "proxy_grade_of_source": proxy_grade_source,
        "proxy_p_requested": np.round(proxy[torch.arange(len(targets)), labels].numpy().astype(np.float64), 6),
        "outside_band_ssim": regions["outside_ssim"].numpy(), "inside_band_change": regions["inside_change"].numpy(),
        "editable_pixels": region.ge(0.5).sum(dim=(1, 2, 3)).numpy(), "sharpness_ratio": ratio,
        "distance_to_own_source": to_source, "distance_to_nearest_other_training_crop": to_other,
    })
    checks["check_proxy_agrees"] = checks["proxy_grade"] == checks["target_grade"]
    checks["check_source_not_already_target"] = checks["proxy_grade_of_source"] != checks["target_grade"]
    checks["check_outside_band_kept"] = checks["outside_band_ssim"] >= float(cfg.export.min_outside_ssim)
    checks["check_nearer_to_own_source"] = checks["distance_to_own_source"] < checks["distance_to_nearest_other_training_crop"]
    checks["check_sharpness_in_range"] = (checks["sharpness_ratio"] >= low) & (checks["sharpness_ratio"] <= high)
    checks["accepted"] = checks[CHECKS].all(axis=1)
    if proposal:
        checks["identical_outside_region"], checks["shift_dy"], checks["shift_dx"] = identical, shift_dy, shift_dx
        checks["changed_pixels_where_mask_is_0"] = outside_changes
        checks["check_identical_outside_region"] = checks["identical_outside_region"].astype(bool)
        checks["check_shift_within_limit"] = (checks["shift_dy"].abs() <= limit) & (checks["shift_dx"].abs() <= limit)
        checks["accepted_by_the_proposal_predicates"] = checks[PROPOSAL_CHECKS].all(axis=1)
    checks.to_csv(directory / "checks.csv", index=False, lineterminator="\n")

    by_grade = {}
    for grade, block in checks.groupby("target_grade"):
        by_grade[str(int(grade))] = {
            "candidates": int(len(block)), "accepted": int(block["accepted"].sum()),
            **{name.replace("check_", "passed_"): int(block[name].sum()) for name in CHECKS},
            "accepted_by_source_grade": {str(int(g)): int(rows["accepted"].sum()) for g, rows in block.groupby("source_grade")},
            "proxy_grade_counts_of_the_edits": [int(c) for c in np.bincount(block["proxy_grade"], minlength=NUM_GRADES)],
            "proxy_grade_counts_of_their_sources": [int(c) for c in np.bincount(block["proxy_grade_of_source"],
                                                                                minlength=NUM_GRADES)],
            "median_sharpness_ratio": float(block["sharpness_ratio"].median()),
            "median_inside_band_change": float(block["inside_band_change"].median()),
            "distinct_sources_among_accepted": int(block.loc[block["accepted"], "source_file"].nunique())}
        if proposal:
            by_grade[str(int(grade))]["proposal_predicates"] = {
                **{name.replace("check_", "passed_"): int(block[name].sum()) for name in PROPOSAL_CHECKS},
                "accepted": int(block["accepted_by_the_proposal_predicates"].sum()),
                "shift_counts_dy_dx": {f"{int(a)},{int(b)}": int(n) for (a, b), n in
                                       block.groupby(["shift_dy", "shift_dx"]).size().items()}}
    proxy_summary = read_json(paths.classifier / "summary.json")
    summary = {
        "note": NOTE, "candidates": int(len(checks)), "accepted": int(checks["accepted"].sum()),
        "by_requested_grade": by_grade, "settings": made["settings"], "mask": mask,
        "thresholds": {"min_outside_band_ssim": float(cfg.export.min_outside_ssim), "sharpness_ratio": [low, high]}
        | ({"max_shift_px": int(cfg.export.max_shift_px), "shift_search_px": 4,
            "proposal_predicates": PROPOSAL_CHECKS} if proposal else {}),
        "proxy_classifier": {"checkpoint_sha256": _sha(paths.classifier / "best.pt"),
                             "validation_macro_f1": proxy_summary["val"]["macro_f1"],
                             "validation_recall_per_grade": proxy_summary["val"]["recall_per_grade"],
                             "what": "the real-only classifier of this run; a proxy, not a reader"},
        "images_sha256": _sha(directory / "images.npy"), "metadata_sha256": _sha(directory / "metadata.csv"),
        "checks_sha256": _sha(directory / "checks.csv"), **stamp(cfg, digest)}
    write_json(directory / "checks.json", summary)
    return summary


def load_checks(cfg: Cfg, paths: RunPaths, digest: str) -> tuple[pd.DataFrame, dict]:
    """The stored checks of the pool, refused if the pool or the checks changed after they were written."""
    directory = paths.synthetic
    summary = read_json(directory / "checks.json")
    require_compatible(summary, cfg, digest, f"the checks {directory / 'checks.json'}")
    for name, key in (("images.npy", "images_sha256"), ("metadata.csv", "metadata_sha256"), ("checks.csv", "checks_sha256")):
        if _sha(directory / name) != summary[key]:
            raise ValueError(f"{directory / name} changed after the checks were written; run check-synthetic again")
    return pd.read_csv(directory / "checks.csv"), summary


# --------------------------------------------------------------------------- export


def parse_per_grade(text: str) -> dict[int, int]:
    """``"3=158,4=129"`` -> ``{3: 158, 4: 129}``."""
    out = {}
    for item in str(text).split(","):
        grade, count = item.split("=")
        out[int(grade)] = int(count)
    if not out or any(not 0 <= g < NUM_GRADES or n <= 0 for g, n in out.items()):
        raise ValueError("--per-grade needs items like 3=158,4=129 with grades 0-4 and positive counts")
    return out


def control_draws(rows: pd.DataFrame, per_grade: dict[int, int], seed: int) -> pd.DataFrame:
    """Real train rows for a control: ``n`` per grade, every crop of the grade equally often (counts differ by at most 1).

    With ``n`` a multiple of the grade's count every real crop appears exactly
    ``n / count`` times, so the control is the same as a larger oversampling
    multiplier for that grade. A remainder is drawn without replacement by a
    seeded generator. The order is fixed: by grade, then by repeat, then by file.
    """
    rng = np.random.default_rng(int(seed))
    parts = []
    for grade in sorted(per_grade):
        of_grade = rows[rows["kl_v00"].astype(int) == grade].sort_values("file").reset_index(drop=True)
        if of_grade.empty:
            raise SupplyError(f"no real train crop has grade {grade}")
        whole, rest = divmod(int(per_grade[grade]), len(of_grade))
        picked = [of_grade.assign(repeat=r) for r in range(whole)]
        if rest:
            chosen = np.sort(rng.choice(len(of_grade), rest, replace=False))
            picked.append(of_grade.iloc[chosen].assign(repeat=whole))
        parts.append(pd.concat(picked, ignore_index=True))
    return pd.concat(parts, ignore_index=True)


def _write_png(pixels: np.ndarray, path: Path) -> tuple[str, str]:
    """Write one 8-bit grayscale image; return the SHA-256 of the file and of its pixels."""
    if pixels.dtype != np.uint8 or pixels.ndim != 2:
        raise ValueError("an exported image must be a single 8-bit channel")
    Image.fromarray(pixels).save(path, format="PNG")
    return _sha(path), hashlib.sha256(pixels.tobytes()).hexdigest()


def export_synthetic(cfg: Cfg, name: str, kind: str, per_grade: dict[int, int], acceptance: str = "all") -> dict:
    """Write ``<run_dir>/export/<name>/`` with image files (where the kind makes any) and the CSV a downstream loader reads.

    ``acceptance`` (kind ``synthetic`` only): ``"all"`` takes edits that passed all five checks;
    ``"classifier_free"`` takes edits that passed the three checks without a classifier, whatever the proxy said.
    """
    if kind not in KINDS:
        raise ValueError(f"--kind must be one of {KINDS}")
    if acceptance not in ACCEPTANCE or (acceptance != "all" and kind != "synthetic"):
        raise ValueError("--acceptance is 'all', 'classifier_free' or 'proposal', and only a synthetic export can choose")
    if not name or "/" in name:
        raise ValueError("--name must be a plain folder name")
    _require_raw_scale(cfg, "export-synthetic")
    paths = RunPaths(cfg)
    manifest, digest = paths.load_manifest_and_digest()
    out = paths.root / "export" / name
    if out.exists():
        raise FileExistsError(f"{out} exists; exports are never overwritten (use another --name)")
    images_dir = out / "images"
    size = int(cfg.data.image_size)
    by_file = manifest.set_index("file")
    records: list[dict] = []
    details: dict = {}

    if kind == "synthetic":
        checks, check_summary = load_checks(cfg, paths, digest)
        images, labels, meta = load_synthetic(cfg, manifest, paths.synthetic, digest)   # TRAIN sources only
        if list(checks["index"]) != list(meta["index"]):
            raise RuntimeError("the checks and the synthetic set list different crops")
        absent = [name for name in ACCEPTANCE[acceptance] if name not in checks.columns]
        if absent:
            raise ValueError(f"checks.csv has no column {absent}: run check-synthetic with export.proposal_checks=true")
        passed = checks[ACCEPTANCE[acceptance]].astype(bool).all(axis=1)
        if acceptance == "all" and not passed.equals(checks["accepted"].astype(bool)):
            raise RuntimeError("the stored 'accepted' column is not the conjunction of the five checks")
        chosen = []
        for grade in sorted(per_grade):
            accepted = np.flatnonzero((checks["target_grade"] == grade) & passed)
            if len(accepted) < per_grade[grade]:
                raise SupplyError(f"{len(accepted)} accepted edits were requested as grade {grade}; this export needs "
                                  f"{per_grade[grade]}. No smaller set is written.")
            chosen += list(accepted[:per_grade[grade]])
        if not by_file.loc[meta.iloc[chosen]["source_file"], "split"].eq("train").all():
            raise LeakageError("a source of an exported edit is not a train crop")
        images_dir.mkdir(parents=True)
        for i in chosen:
            row, check = meta.iloc[i], checks.iloc[i]
            source = by_file.loc[row["source_file"]]
            if source["split"] != "train":
                raise LeakageError("a source of an exported edit is not a train crop")
            stem = f"{Path(row['source_file']).stem}_to_kl{int(row['target_grade'])}_p{int(row['index']):05d}"
            file_sha, pixel_sha = _write_png(to_uint8(images[i, 0]), images_dir / f"{stem}.png")
            records.append({"image_path": str((images_dir / f"{stem}.png").resolve()), "target_kl": int(row["target_grade"]),
                            "source_split": "train", "kind": "synthetic", "sample_id": stem,
                            "source_file": row["source_file"], "source_patient_id": int(source["pid"]),
                            "source_kl": int(row["source_grade"]), "seed": int(row["seed"]), "pool_index": int(row["index"]),
                            "file_sha256": file_sha, "pixel_sha256": pixel_sha, "source_file_sha256": source["file_sha256"],
                            "proxy_grade": int(check["proxy_grade"]), "proxy_grade_of_source": int(check["proxy_grade_of_source"]),
                            "sharpness_ratio": float(check["sharpness_ratio"]),
                            "inside_band_change": float(check["inside_band_change"])}
                           | ({"identical_outside_region": bool(check["identical_outside_region"]),
                               "shift_dy": int(check["shift_dy"]), "shift_dx": int(check["shift_dx"]),
                               "distance_to_own_source": float(check["distance_to_own_source"]),
                               "distance_to_nearest_other_training_crop":
                                   float(check["distance_to_nearest_other_training_crop"])}
                              if acceptance == "proposal" else {}))
        made = read_json(paths.synthetic / "summary.json")
        generator = paths.diffusion / "checkpoint.pt"
        details = {"edit_settings": made["settings"], "settings_source": made.get("settings_source"),
                   "pool": {"candidates": check_summary["candidates"], "accepted": check_summary["accepted"],
                            "by_requested_grade": {g: {k: v[k] for k in ("candidates", "accepted")}
                                                   for g, v in check_summary["by_requested_grade"].items()},
                            "images_sha256": check_summary["images_sha256"], "checks_sha256": check_summary["checks_sha256"]},
                   "selection": "the first n accepted edits per requested grade, in pool order",
                   "acceptance": acceptance, "checks_required": ACCEPTANCE[acceptance],
                   "screened_by_the_proxy_classifier": acceptance == "all",
                   "rows_the_proxy_agrees_with": int(sum(bool(checks.iloc[i]["check_proxy_agrees"]) for i in chosen)),
                   "thresholds": check_summary["thresholds"], "proxy_classifier": check_summary["proxy_classifier"],
                   "generator_checkpoint_sha256": _sha(generator) if generator.exists() else None}
    else:
        train_rows = select_rows(cfg, manifest, "train")
        draws = control_draws(train_rows, per_grade, int(cfg.export.control_seed))
        if not (draws["split"] == "train").all():
            raise LeakageError("a control crop is not a train crop")
        unique = draws.drop_duplicates("file").reset_index(drop=True)
        written: dict[str, tuple[str, str, str]] = {}
        if kind == "roundtrip":
            loaded = load_rows(cfg, unique)                 # the crop preparation of the generator, no edit; refuses test rows
            # A synthetic set is stored as 16-bit floats. The control takes the same step, so that an unedited
            # pixel of an edit and the same pixel of this control are written as the same grey level.
            prepared = loaded.x.to(torch.float16).float()
            images_dir.mkdir(parents=True)
            for i, file in enumerate(unique["file"]):
                path = images_dir / f"{Path(file).stem}_rt{size}.png"
                written[file] = (str(path.resolve()), *_write_png(to_uint8(prepared[i, 0]), path))
        else:
            root = Path(cfg.data.image_dir)
            for file, file_sha, pixel_sha in zip(unique["file"], unique["file_sha256"], unique["pixel_sha256"]):
                if _sha(root / file) != file_sha:
                    raise ValueError(f"{root / file} is not the file the manifest describes")
                written[file] = (str((root / file).resolve()), file_sha, pixel_sha)
            out.mkdir(parents=True)
        for file, pid, grade, sha, repeat in zip(draws["file"], draws["pid"], draws["kl_v00"], draws["file_sha256"],
                                                draws["repeat"]):
            path, file_sha, pixel_sha = written[file]
            records.append({"image_path": path, "target_kl": int(grade), "source_split": "train", "kind": kind,
                            "sample_id": f"{Path(file).stem}_{kind}_{int(repeat)}", "source_file": file,
                            "source_patient_id": int(pid), "source_kl": int(grade), "seed": int(cfg.export.control_seed),
                            "pool_index": -1, "file_sha256": file_sha, "pixel_sha256": pixel_sha,
                            "source_file_sha256": sha})
        details = {"draws": "every real train crop of a grade equally often (counts differ by at most 1); a remainder "
                            "is drawn without replacement with export.control_seed",
                   "control_seed": int(cfg.export.control_seed), "distinct_real_crops": int(len(unique)),
                   "path": ("crop prepared as for the generator (one antialiased resize to the generator's size, raw "
                            "intensity), written without any edit" if kind == "roundtrip"
                            else "the original crop file, untouched")}

    table = pd.DataFrame(records)
    table = table[CSV_COLUMNS + [c for c in table.columns if c not in CSV_COLUMNS]]
    if not (table["source_split"] == "train").all() or \
            not table["source_file"].map(by_file["split"]).eq("train").all():
        raise LeakageError("an exported row does not come from a train crop")
    if any(c in table.columns for c in ("op_score", "jsn_score", "er_score")):
        raise RuntimeError("an auxiliary score column reached the export")
    table.to_csv(out / MANIFEST_NAME, index=False, lineterminator="\n")
    counts = {str(g): int((table["target_kl"] == g).sum()) for g in sorted(per_grade)}
    if counts != {str(g): int(n) for g, n in sorted(per_grade.items())}:
        raise RuntimeError(f"the export holds {counts}, {per_grade} was asked for")
    record = {
        "name": name, "kind": kind, "rows": int(len(table)), "rows_per_grade": counts,
        "distinct_images": int(table["image_path"].nunique()),
        "distinct_source_participants": int(table["source_patient_id"].nunique()),
        "csv": str((out / MANIFEST_NAME).resolve()), "csv_sha256": _sha(out / MANIFEST_NAME),
        "csv_columns_read_downstream": CSV_COLUMNS[:3],
        "images_digest": hashlib.sha256("".join(f"{a}:{b}\n" for a, b in zip(table["sample_id"], table["file_sha256"])
                                                ).encode()).hexdigest(),
        "image_format": (f"8-bit grayscale PNG, {size} x {size} pixels" if kind != "duplicate"
                         else "the original crop files (8-bit grayscale PNG, native size)"),
        "intensity": "raw grey levels: a stored value x in [-1, 1] is written as round((x + 1) / 2 * 255); no "
                     "per-crop stretch exists in this configuration, so nothing is undone and the background stays 0",
        "source_split": "train only (checked against the manifest for every row)",
        "auxiliary_scores": "none: no OP, JSN or ER value exists for an added crop, and none is written",
        "label": "target_kl is the requested grade of an edit, or the real grade of a control crop",
        "note": (NOTE if acceptance == "all" else NOTE_PROPOSAL if acceptance == "proposal" else NOTE_UNSCREENED)
        if kind == "synthetic"
        else "Real train crops; no generated content.", **details, **stamp(cfg, digest)}
    write_json(out / RECORD_NAME, record)                   # written last: its presence marks a complete export
    return record


def verify_export(directory: str | Path) -> dict:
    """Re-read an export: every listed file exists with the recorded hash, every row is a train row, counts agree.

    Needs nothing but the folder, so the job that trains on an export can run it first.
    """
    directory = Path(directory)
    record = read_json(directory / RECORD_NAME)
    if _sha(directory / MANIFEST_NAME) != record["csv_sha256"]:
        raise ValueError(f"{directory / MANIFEST_NAME} changed after the export was written")
    table = pd.read_csv(directory / MANIFEST_NAME)
    if list(table.columns[:3]) != CSV_COLUMNS[:3] or not (table["source_split"] == "train").all():
        raise LeakageError(f"{directory}: not a train-only export in the expected form")
    if any(c in table.columns for c in ("op_score", "jsn_score", "er_score")):
        raise ValueError(f"{directory}: an auxiliary score column is present")
    seen: dict[str, str] = {}
    for path, expected in zip(table["image_path"], table["file_sha256"]):
        if path not in seen:
            seen[path] = _sha(Path(path))
        if seen[path] != expected:
            raise ValueError(f"{path} is not the file the export recorded")
    counts = {str(int(g)): int(n) for g, n in table["target_kl"].value_counts().sort_index().items()}
    if counts != record["rows_per_grade"] or len(table) != record["rows"]:
        raise ValueError(f"{directory}: row counts differ from the record")
    return {"export": str(directory), "kind": record["kind"], "rows": int(len(table)), "rows_per_grade": counts,
            "files_checked": len(seen), "csv_sha256": record["csv_sha256"], "manifest_sha256": record["manifest_sha256"]}


# --------------------------------------------------------------------------- gates on the validation edits


def edit_gates(cfg: Cfg) -> dict:
    """Numbers on the validation edits of ``evaluate-edits`` that are kept apart from proxy agreement.

    Reads ``evaluation/edits.csv`` and ``evaluation/edit_outputs.npy``; the
    sources are validation crops and are loaded again from the manifest.
    """
    paths = RunPaths(cfg)
    manifest, digest = paths.load_manifest_and_digest()
    metrics = read_json(paths.evaluation / "edit_metrics.json")
    require_same_manifest(metrics.get("manifest_sha256"), digest, f"the edit evaluation {paths.evaluation}")
    edits = pd.read_csv(paths.evaluation / "edits.csv")
    outputs = torch.from_numpy(np.load(paths.evaluation / "edit_outputs.npy").astype(np.float32))
    if not (edits["source_split"] == "val").all():
        raise LeakageError("the edit evaluation holds sources that are not validation crops")
    files = sorted(edits["source_file"].unique())
    loaded = load_rows(cfg, manifest.set_index("file").loc[files].reset_index())
    where = {name: i for i, name in enumerate(files)}
    sources = loaded.x[[where[f] for f in edits["source_file"]]]
    mask = str(metrics.get("mask", "none"))
    ratio = sharpness_ratio(sources, outputs, editable_region(cfg, mask, sources))
    low, high = (float(v) for v in cfg.export.sharpness_ratio)
    targets = edits["target_grade"].to_numpy()
    closer = edits["distance_to_nearest_training_crop"].to_numpy() < edits["distance_to_own_source"].to_numpy()
    # Where the editable region is exactly 0 an edit is a copy of its source (the feathered edge of the band is a
    # blend by design and is not counted). The stored outputs are 16-bit floats, so a copy differs by rounding only.
    fixed = editable_region(cfg, mask, sources) == 0
    untouched = float((sources - outputs).abs()[fixed].max()) if mask != "none" and bool(fixed.any()) else None
    by_transition = {}
    for (source_grade, target_grade), block in edits.groupby(["source_grade", "target_grade"]):
        rows = block.index.to_numpy()
        by_transition[f"KL{int(source_grade)}->KL{int(target_grade)}"] = {
            "edits": int(len(rows)),
            "proxy_agreement_of_the_edits": float((edits["proxy_predicted_grade"].to_numpy()[rows] == targets[rows]).mean()),
            "proxy_agreement_of_the_unedited_sources": float((edits["proxy_predicted_grade_of_source"].to_numpy()[rows]
                                                              == targets[rows]).mean()),
            "median_sharpness_ratio": float(np.median(ratio[rows])),
            "share_with_sharpness_in_range": float(((ratio[rows] >= low) & (ratio[rows] <= high)).mean()),
            "share_nearer_to_another_training_crop_than_to_own_source": float(closer[rows].mean())}
    share_closer, median_ratio = float(closer.mean()), float(np.median(ratio))
    result = {
        "split": "validation sources", "settings": metrics["settings"], "mask": mask, "edits": int(len(edits)),
        "no_edit_control": {
            "what": "the proxy classifier on the unedited sources: how often it already says the requested grade",
            "proxy_agreement_of_the_unedited_sources": float((edits["proxy_predicted_grade_of_source"].to_numpy() == targets).mean()),
            "proxy_agreement_of_the_edits": float((edits["proxy_predicted_grade"].to_numpy() == targets).mean())},
        "largest_change_outside_the_editable_region": untouched,
        "gate_B_proximity": {"share_nearer_to_another_training_crop_than_to_own_source": share_closer, "limit": 0.01,
                             "passed": bool(share_closer <= 0.01),
                             "what": "a proximity check on whole crops; it does not rule out memorised pathology or "
                                     "texture inside the band"},
        "gate_C_sharpness": {"median_sharpness_ratio": median_ratio, "range": [low, high],
                             "passed": bool(low <= median_ratio <= high),
                             "share_of_edits_in_range": float(((ratio >= low) & (ratio <= high)).mean())},
        "by_transition": by_transition,
        "proxy_classifier": classification_summary(metrics),
        "note": "Proxy agreement is reported next to these numbers and decides nothing here. None of this is a "
                "clinical reading.", **stamp(cfg, digest)}
    result["passed"] = bool(result["gate_B_proximity"]["passed"] and result["gate_C_sharpness"]["passed"])
    write_json(paths.evaluation / "gates.json", result)
    return result


def classification_summary(metrics: dict) -> dict:
    """What the edit evaluation recorded about the proxy classifier itself."""
    judge = metrics.get("judge", {})
    return {k: judge.get(k) for k in ("macro_f1", "recall_per_grade", "support_per_grade")}


