"""A short, fixed search for the edit settings (noise strength and guidance scale).

The search uses validation data only and stops by construction:

1. *Screen.* Every pair in the fixed grid ``tune.strengths x tune.guidances``
   edits the same validation sources. Two things are measured: how well the
   area outside the joint band is preserved, and how often the frozen real-only
   classifier calls the result the requested grade. The second is a *proxy*
   (a classifier can be pleased by artifacts), so it only ranks settings that
   already pass the preservation floor.
2. *Downstream pick.* The best ``tune.top_k`` settings each produce a synthetic
   training set (from train sources) and one classifier is trained per setting.
   The setting with the best real-validation macro-F1 is kept.

There is no second round and the test split plays no part.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from .config import Cfg
from .data import load_split, select_rows
from .downstream import build_arm
from .generate import default_settings, generate_synthetic, load_editor, load_synthetic, plan_edits, run_plan, save_grid
from .layout import RunPaths
from .metrics import region_similarity
from .provenance import require_compatible, require_same_manifest, stamp
from .train import fit_classifier, load_classifier, predict_logits
from .utils import read_json, write_json


def plan_per_transition(rows: pd.DataFrame, transitions: list, sources_per_transition: int, seed: int,
                        seeds_per_source: int = 1) -> pd.DataFrame:
    """Up to ``sources_per_transition`` distinct sources for each transition, each edited ``seeds_per_source`` times."""
    plans = []
    for i, (source, target) in enumerate(transitions):
        available = int((rows["kl_v00"].astype(int) == int(source)).sum())
        count = min(int(sources_per_transition), available)
        if count == 0:
            continue                                   # no source of that grade in this split
        base = plan_edits(rows, [[source, target]], {int(target): count}, seed + 101 * i)
        for repeat in range(seeds_per_source):
            plans.append(base.assign(seed=base["seed"] + 7_000_003 * repeat, repeat=repeat))
    if not plans:
        raise ValueError("no validation source exists for any requested transition")
    return pd.concat(plans, ignore_index=True)


def edit_quality(sources: torch.Tensor, outputs: torch.Tensor, targets: np.ndarray, classifier, band: torch.Tensor,
                 device: torch.device) -> dict:
    """Mean proxy agreement and preservation numbers for one batch of edits."""
    predicted = predict_logits(classifier, outputs, device).argmax(1).numpy()
    regions = region_similarity(sources, outputs, band)
    return {
        "proxy_exact_agreement": float((predicted == targets).mean()),
        "proxy_within_one_grade": float((np.abs(predicted - targets) <= 1).mean()),
        "proxy_mean_predicted_grade": float(predicted.mean()),
        "outside_band_ssim": float(regions["outside_ssim"].mean()),
        "outside_band_mae": float(regions["outside_mae"].mean()),
        "inside_band_change": float(regions["inside_change"].mean()),
        "n": int(len(targets)),
    }


def screen_settings(cfg: Cfg, device: torch.device) -> dict:
    """Step 1: measure every grid setting on the same validation sources."""
    paths = RunPaths(cfg)
    manifest, digest = paths.load_manifest_and_digest()
    val_rows = select_rows(cfg, manifest, "val")
    plan = plan_per_transition(val_rows, [list(t) for t in cfg.augment.transitions],
                               int(cfg.tune.sources_per_transition), int(cfg.tune.seed))
    classifier = load_classifier(paths.classifier / "best.pt", device, cfg, digest)   # refuses a judge from another split
    targets = plan["target_grade"].to_numpy()
    grid, columns, sources = [], [], None
    editor = load_editor(cfg, device, default_settings(cfg), digest)   # one model, settings swapped per grid point
    for strength in cfg.tune.strengths:
        for guidance in cfg.tune.guidances:
            settings = dict(default_settings(cfg), strength=float(strength), guidance=float(guidance))
            editor.settings = settings
            sources, outputs = run_plan(cfg, editor, manifest, plan)
            entry = dict(edit_quality(sources, outputs, targets, classifier, editor.band, device), settings=settings)
            entry["eligible"] = bool(entry["outside_band_ssim"] >= float(cfg.tune.min_outside_ssim))
            grid.append(entry)
            columns.append(outputs)
            print(f"[tune] strength {strength} guidance {guidance}: outside SSIM {entry['outside_band_ssim']:.3f}, "
                  f"proxy agreement {entry['proxy_exact_agreement']:.3f}", flush=True)
    eligible = [g for g in grid if g["eligible"]]
    ranked = sorted(eligible, key=lambda g: (-g["proxy_exact_agreement"], -g["outside_band_ssim"]))
    candidates = ranked[: int(cfg.tune.top_k)]
    save_grid(paths.tune / "screen_grid.png", [sources] + columns, max_rows=6)
    source_predictions = predict_logits(classifier, sources, device).argmax(1).numpy()
    result = {
        "split": "validation sources only", "sources": int(plan["source_file"].nunique()), "edits_per_setting": int(len(plan)),
        "grid": grid, "candidates": candidates,
        "grid_image_columns": ["source"] + [f"strength={g['settings']['strength']} guidance={g['settings']['guidance']}" for g in grid],
        "proxy_agreement_of_unedited_sources": float((source_predictions == targets).mean()),
        "min_outside_ssim": float(cfg.tune.min_outside_ssim), "top_k": int(cfg.tune.top_k), **stamp(cfg, digest),
        "note": "Proxy agreement comes from the frozen real-only classifier. It can reward artifacts and is "
                "not evidence of realism. If no setting passed the preservation floor, `candidates` is empty.",
    }
    write_json(paths.tune / "screen.json", result)
    return result


def select_settings(cfg: Cfg, device: torch.device) -> dict:
    """Step 2: among the screened candidates, keep the one whose synthetic set helps most on real validation."""
    paths = RunPaths(cfg)
    manifest, digest = paths.load_manifest_and_digest()
    screen = read_json(paths.tune / "screen.json")
    # A screen made under another manifest ranked settings on other validation participants.
    require_compatible(screen, cfg, digest, f"the edit-setting screen {paths.tune / 'screen.json'}")
    candidates = screen["candidates"]
    if not candidates:
        # Nothing preserved the source well enough. Fall back to the gentlest setting and say so.
        gentlest = min(screen["grid"], key=lambda g: (g["settings"]["strength"], g["settings"]["guidance"]))
        result = {"settings": gentlest["settings"], "reason": "no grid setting passed the preservation floor; "
                  "the lowest-strength setting is used so the pipeline can continue", "trials": [],
                  **stamp(cfg, digest)}
        write_json(paths.tune / "selected.json", result)
        return result
    train, val = load_split(cfg, manifest, "train"), load_split(cfg, manifest, "val")
    per_target = {int(k): int(v) for k, v in cfg.augment.add_per_grade.items() if int(v) > 0}
    trials = []
    for i, candidate in enumerate(candidates):
        directory = paths.tune / f"candidate_{i}"
        generate_synthetic(cfg, device, out_dir=directory / "synthetic", settings=candidate["settings"])
        syn_x, syn_y, _ = load_synthetic(cfg, manifest, directory / "synthetic", digest)
        x, y, index, augment, _ = build_arm("synthetic", train, (syn_x, syn_y), per_target, int(cfg.seed))
        summary = fit_classifier(cfg, device, x, y, index, val, seed=int(cfg.seed), augment=augment,
                                 out_dir=directory / "classifier", manifest_sha256=digest)
        trials.append({"settings": candidate["settings"], "val_macro_f1": summary["val"]["macro_f1"],
                       "val_balanced_accuracy": summary["val"]["balanced_accuracy"],
                       "proxy_exact_agreement": candidate["proxy_exact_agreement"],
                       "outside_band_ssim": candidate["outside_band_ssim"]})
        print(f"[tune] candidate {i} {candidate['settings']}: val macro-F1 {summary['val']['macro_f1']:.4f}", flush=True)
    best = max(trials, key=lambda t: t["val_macro_f1"])
    reference_summary = read_json(paths.classifier / "summary.json")
    require_same_manifest(reference_summary.get("manifest_sha256"), digest,
                          f"the real-only reference {paths.classifier / 'summary.json'}")
    reference = reference_summary["val"]["macro_f1"]
    result = {"settings": best["settings"], "trials": trials, **stamp(cfg, digest),
              "selected_by": "best real-validation macro-F1 of one "
              "classifier per candidate (same seed and budget as the real-only reference)",
              "real_only_reference_val_macro_f1": reference,
              "best_candidate_beats_real_only_on_validation": bool(best["val_macro_f1"] > reference),
              "note": "One seed per candidate: differences of this size can be noise. The choice is fixed here "
                      "and is not revisited after the test split is opened."}
    write_json(paths.tune / "selected.json", result)
    return result
