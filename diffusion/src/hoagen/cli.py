"""Command line: ``python -m hoagen <command> --config configs/<file>.yaml [--set key=value ...]``.

The commands are the stages of the pipeline, in the order they are meant to run:

    audit -> train-classifier -> train-diffusion (-> train-cvae) -> tune-edit -> generate
          -> downstream -> evaluate-edits -> rating-template -> freeze -> evaluate-test

``smoke`` runs all of them on made-up data. ``report`` collects what exists.

``import-split`` takes the place of ``audit`` when the cohort and the train / validation / test split
were frozen outside this pipeline (see ``split_import.py``). The later stages then use that split as it is.

Separate from that chain, ``cv-run`` and ``cv-report`` compare classifier recipes by
cross-validation over pairs of development folds (see ``cv.py``). They never read the test split.
They work on the folds that ``audit`` deals and are refused in a run directory that holds an imported split.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import Cfg, load_config, save_resolved
from .layout import RunPaths
from .splits import FOLD_COMMANDS, refuse_audit, refuse_fold_command
from .utils import pick_device, read_json, write_json


# Exit code of `export-synthetic` when the pool holds too few accepted edits (and of nothing else).
SUPPLY_EXIT_CODE = 9


def _print(payload) -> None:
    print(json.dumps(payload, indent=2, default=str), flush=True)


def _brief(summary: dict, keys: list[str]) -> dict:
    return {k: summary[k] for k in keys if k in summary}


# --------------------------------------------------------------------------- stages


def cmd_audit(cfg: Cfg) -> dict:
    from .audit import build_manifest, write_outputs

    refuse_audit(cfg.run_dir)                  # before any crop is scanned
    manifest, audit = build_manifest(cfg)
    written = write_outputs(manifest, audit, cfg.run_dir)
    return {**written, "crops": len(manifest), "usable": int(manifest["usable"].sum()),
            "experiment": audit["experiment"], "leakage_checks": audit["split"]["leakage_checks"]}


def cmd_import_split(cfg: Cfg, manifest: str, source_config: str | None = None, expect_sha256: str | None = None,
                     previous_manifest: str | None = None) -> dict:
    from .split_import import import_split

    return import_split(cfg, manifest, source_config, expect_sha256, previous_manifest)


def cmd_train_classifier(cfg: Cfg) -> dict:
    from .train import train_reference_classifier

    summary = train_reference_classifier(cfg, pick_device(cfg))
    val = summary["val"]
    return {"steps_run": summary["steps_run"], "stopped_by": summary["stopped_by"], "seconds": summary["seconds"],
            "selected_step": summary["selected_step"],
            "val": _brief(val, ["macro_f1", "balanced_accuracy", "accuracy", "ordinal_mae", "quadratic_kappa",
                                "recall_per_grade", "support_per_grade", "confusion_matrix"])}


def cmd_train_diffusion(cfg: Cfg, resume: bool = False) -> dict:
    from .train import train_diffusion

    if str(cfg.record.gen_sampling) == "uniform":
        return train_diffusion(cfg, pick_device(cfg), resume=resume)
    # Grade-weighted draws (record.gen_sampling), as the fold generators use them: the weights come from the labels
    # of the TRAIN rows only, in the order train_diffusion loads them, and the choice is stored with the checkpoint.
    from .data import select_rows
    from .foldgen import generator_sampling
    from .layout import RunPaths

    manifest, _ = RunPaths(cfg).load_manifest_and_digest()
    labels = select_rows(cfg, manifest, "train")["kl_v00"].astype(int).to_numpy()
    weights, sampling = generator_sampling(cfg, labels)
    return train_diffusion(cfg, pick_device(cfg), resume=resume, sample_weights=weights, extra=sampling)


def cmd_train_cvae(cfg: Cfg) -> dict:
    from .train import train_cvae

    summary = train_cvae(cfg, pick_device(cfg))
    return _brief(summary, ["steps_done", "stopped_by", "seconds", "parameters"]) | {"last": summary["history"][-1]}


def cmd_tune_edit(cfg: Cfg, screen_only: bool = False) -> dict:
    from .tune import screen_settings, select_settings

    if cfg.augment.generator != "diffusion":
        return {"skipped": "only the diffusion editor has strength and guidance to tune"}
    device = pick_device(cfg)
    screen = screen_settings(cfg, device)
    out = {"grid_points": len(screen["grid"]), "eligible": sum(g["eligible"] for g in screen["grid"]),
           "candidates": [c["settings"] for c in screen["candidates"]]}
    if not screen_only:
        selected = select_settings(cfg, device)
        out["selected"] = selected["settings"]
        out["trials"] = selected["trials"]
    return out


def cmd_generate(cfg: Cfg) -> dict:
    from .generate import generate_synthetic

    return generate_synthetic(cfg, pick_device(cfg))


def cmd_check_synthetic(cfg: Cfg) -> dict:
    from .export import check_synthetic

    summary = check_synthetic(cfg, pick_device(cfg))
    return _brief(summary, ["candidates", "accepted", "by_requested_grade", "thresholds", "proxy_classifier", "note"])


def cmd_export_synthetic(cfg: Cfg, name: str, kind: str, per_grade: str, acceptance: str = "all") -> dict:
    from .export import export_synthetic, parse_per_grade

    record = export_synthetic(cfg, name, kind, parse_per_grade(per_grade), acceptance)
    return _brief(record, ["name", "kind", "rows", "rows_per_grade", "distinct_images", "distinct_source_participants",
                           "csv", "csv_sha256", "images_digest", "image_format", "source_split", "auxiliary_scores",
                           "acceptance", "screened_by_the_proxy_classifier"])


def cmd_edit_gates(cfg: Cfg) -> dict:
    from .export import edit_gates

    result = edit_gates(cfg)
    return _brief(result, ["settings", "edits", "no_edit_control", "gate_B_proximity", "gate_C_sharpness", "passed"])


def cmd_downstream(cfg: Cfg) -> dict:
    from .downstream import run_downstream

    summary = run_downstream(cfg, pick_device(cfg))
    return {"split": summary["split"], "seeds": summary["seeds"],
            "val_macro_f1": {arm: r["val_macro_f1"] for arm, r in summary["arms"].items()},
            "planned_comparisons": summary["planned_comparisons"]}


def cmd_evaluate_edits(cfg: Cfg) -> dict:
    from .evaluate import evaluate_edits

    result = evaluate_edits(cfg, pick_device(cfg))
    return _brief(result, ["split", "generator", "settings", "edits", "overall", "by_transition"])


def cmd_rating_template(cfg: Cfg) -> dict:
    from .rating import build_rating_packet

    return build_rating_packet(cfg, pick_device(cfg))


def cmd_bilevel_check(_: Cfg | None = None) -> dict:
    from .bilevel import finite_difference_check

    return finite_difference_check()


def cmd_bilevel(cfg: Cfg) -> dict:
    from .bilevel import bilevel_finetune

    summary = bilevel_finetune(cfg, pick_device(cfg))
    return _brief(summary, ["outer_steps_run", "stopped_by", "seconds", "seconds_per_outer_step", "caveat"]) | {
        "first": summary["history"][0], "last": summary["history"][-1]}


def cmd_visit_probe(cfg: Cfg) -> dict:
    from .probe import visit_probe

    return visit_probe(cfg, pick_device(cfg))


def cmd_freeze(cfg: Cfg, force: bool = False) -> dict:
    from .downstream import freeze_decisions

    decisions = freeze_decisions(cfg, force=force)
    return _brief(decisions, ["frozen_at", "config_hash", "manifest_sha256", "primary_metric",
                              "planned_comparisons", "refrozen_after_test_was_opened"])


def cmd_evaluate_test(cfg: Cfg, unlock: bool = False) -> dict:
    from .downstream import evaluate_test

    result = evaluate_test(cfg, pick_device(cfg), unlock=unlock)
    return {"n_crops": result["n_crops"], "support_per_grade": result["support_per_grade"],
            "macro_f1": {arm: r["macro_f1"] for arm, r in result["arms"].items()},
            "planned_comparisons": result["planned_comparisons"],
            "times_test_was_opened_in_this_run_directory": result["times_test_was_opened_in_this_run_directory"]}


def cmd_cv_run(cfg: Cfg, pairs: str | None = None) -> dict:
    from .cv import run_recipe

    return run_recipe(cfg, pick_device(cfg), [p.strip() for p in pairs.split(",")] if pairs else None)


def cmd_gen_train(cfg: Cfg, pair: str, resume: bool = False) -> dict:
    from .foldgen import named_pair, train_fold_denoiser

    summary = train_fold_denoiser(cfg, pick_device(cfg), named_pair(cfg, pair), resume=resume)
    return _brief(summary, ["steps_done", "steps_planned", "stopped_by", "seconds_this_session", "seconds_per_step",
                            "train_crops", "final_val_loss_ema", "held_out_folds", "training_folds", "monitor_note"])


def cmd_gen_edit(cfg: Cfg, pair: str) -> dict:
    from .foldgen import make_fold_synthetic, named_pair

    summary = make_fold_synthetic(cfg, pick_device(cfg), named_pair(cfg, pair))
    return _brief(summary, ["note", "held_out_folds", "settings", "candidates", "accepted", "by_requested_grade"])


def cmd_cv_rescore(cfg: Cfg, source: str) -> dict:
    from .cv import rescore_with_mirror

    return rescore_with_mirror(cfg, pick_device(cfg), source)


def cmd_cv_report(cfg: Cfg, batch: str) -> dict:
    from .cv import report_batch

    report = report_batch(cfg, batch)
    brief = {name: {scope: {"macro_f1_mean": round(v["macro_f1"]["mean"], 4),
                            "ci95": [round(c, 4) for c in v["macro_f1"]["ci95_participant_bootstrap"]],
                            "per_seed": [round(x, 4) for x in v["macro_f1"]["per_seed"]]}
                    for scope, v in r["scopes"].items()} for name, r in report["recipes"].items()}
    return {"evaluation": report["evaluation"], "batch": report["batch"], "fits_done": report["fits_done"],
            "development_macro_f1": brief,
            "comparisons": [{k: c[k] for k in ("treatment", "baseline", "scope", "difference",
                                               "ci95_participant_bootstrap", "pairs_with_positive_difference",
                                               "not_computed") if k in c} for c in report["comparisons"]],
            "not_finished": report["not_finished"]}


def cmd_cv_posthoc(cfg: Cfg, batch: str) -> dict:  # seed averaging only
    from .posthoc import posthoc_report

    report = posthoc_report(cfg, batch)
    return {"evaluation": report["evaluation"], "batch": report["batch"],
            "development_macro_f1": {name: {scope: {rule: round(v["macro_f1"], 4) for rule, v in s["rules"].items()}
                                            for scope, s in r["scopes"].items()}
                                     for name, r in report["recipes"].items()}}


def cmd_cv_carry(cfg: Cfg, batch: str) -> dict:
    """The recorded carry rule on a finished batch report, and the recipe of the next frozen candidate."""
    import hashlib

    from .carry import carry_report
    from .cv import load_batch

    source = RunPaths(cfg).root / f"cv_report_{load_batch(batch)['name']}.json"
    out = carry_report(read_json(source), Path(batch).parent)
    out["report_file"] = str(source)
    out["report_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    write_json(source.with_name(source.name.replace("cv_report_", "cv_carry_")), out)
    return out


def cmd_report(cfg: Cfg) -> dict:
    """Collect the summaries that exist into one file, and say plainly which stages have not run."""
    paths = RunPaths(cfg)
    pieces = {
        "audit": paths.audit_json, "classifier_real": paths.classifier / "summary.json",
        "diffusion": paths.diffusion / "summary.json", "cvae": paths.cvae / "summary.json",
        "tune_screen": paths.tune / "screen.json", "tune_selected": paths.tune / "selected.json",
        "synthetic": paths.synthetic / "summary.json", "downstream_validation": paths.downstream / "val_summary.json",
        "edit_evaluation": paths.evaluation / "edit_metrics.json", "rating": paths.rating / "STATUS.json",
        "bilevel": paths.bilevel / "summary.json", "visit_probe": paths.visit_probe / "visit_probe.json",
        "decisions": paths.decisions, "test": paths.test / "test_metrics.json",
    }
    if paths.split_import.exists():      # the split was imported: its record stands where the audit would
        pieces = {"split_import": paths.split_import, **{k: v for k, v in pieces.items() if k != "audit"}}
    current = paths.manifest_digest() if paths.manifest.exists() else None
    stale = [name for name, path in pieces.items()
             if path.exists() and name != "audit"
             and read_json(path).get("manifest_sha256") not in (None, current)]
    unmarked = [name for name, path in pieces.items()
                if path.exists() and name != "audit" and "manifest_sha256" not in read_json(path)]
    report = {"run_dir": str(paths.root), "variant": str(cfg.augment.variant or ""),
              "manifest_sha256": current,
              # Outputs of an earlier split are refused by the stages that would read them; they are listed here too.
              "made_under_another_manifest": stale, "without_a_recorded_manifest": unmarked,
              "stages_done": [k for k, p in pieces.items() if p.exists()],
              "stages_not_done": [k for k, p in pieces.items() if not p.exists()],
              "test_split_opened": paths.unlock_log.exists(),
              "times_test_was_opened": len(read_json(paths.unlock_log)) if paths.unlock_log.exists() else 0}
    for name, path in pieces.items():
        if not path.exists():
            continue
        data = read_json(path)
        if name == "audit":
            report[name] = {"experiment": data["experiment"], "usable_crops": data["quality"]["usable_crops"],
                            "manifest_sha256": data.get("manifest_sha256"),
                            "leakage_checks": data["split"]["leakage_checks"]}
        elif name == "split_import":
            report[name] = {k: data[k] for k in ("what", "manifest_sha256", "limits")} | {
                "source_manifest_sha256": data["source_manifest"]["sha256"],
                "source_config_sha256": data["source_config"]["sha256"] if data["source_config"] else None,
                "rows_per_split": data["cohort"]["rows_per_split"],
                "participants_per_split": data["cohort"]["participants_per_split"],
                "rows_per_split_and_grade": data["cohort"]["rows_per_split_and_grade"],
                "leakage_checks": data["checks_passed"]["leakage_checks_of_every_later_load"]}
        elif name == "classifier_real":
            report[name] = {"val": {k: data["val"][k] for k in ("macro_f1", "balanced_accuracy", "ordinal_mae",
                                                                 "quadratic_kappa", "recall_per_grade",
                                                                 "confusion_matrix")},
                            "steps_run": data["steps_run"]}
        elif name == "tune_screen":
            report[name] = {"grid_points": len(data["grid"]), "candidates": [c["settings"] for c in data["candidates"]]}
        elif name == "downstream_validation":
            report[name] = {"val_macro_f1": {arm: r["val_macro_f1"] for arm, r in data["arms"].items()},
                            "planned_comparisons": data["planned_comparisons"]}
        elif name == "edit_evaluation":
            report[name] = {k: data[k] for k in ("settings", "overall", "by_transition", "judge")}
        elif name in ("bilevel", "cvae"):
            report[name] = {k: v for k, v in data.items() if k != "history"}
        elif name == "test":
            report[name] = {"macro_f1": {arm: r["macro_f1"] for arm, r in data["arms"].items()},
                            "planned_comparisons": data["planned_comparisons"],
                            "support_per_grade": data["support_per_grade"]}
        else:
            report[name] = data
    name = f"report_{cfg.augment.variant}.json" if cfg.augment.variant else "report.json"
    write_json(paths.root / name, report)
    return {"written": str(paths.root / name), "stages_done": report["stages_done"],
            "stages_not_done": report["stages_not_done"], "test_split_opened": report["test_split_opened"],
            "made_under_another_manifest": stale, "without_a_recorded_manifest": unmarked}


def cmd_smoke(config_path: str, out_dir: str, overrides: list[str]) -> dict:
    """Make a fixture, then run every stage on it with tiny budgets. Proves the plumbing, nothing else."""
    from .fixtures import make_fixture

    out = Path(out_dir)
    fixture = make_fixture(out / "fixture_data")
    base = [f"run_dir={out / 'run'}", f"data.sheet={fixture['sheet']}", f"data.image_dir={fixture['image_dir']}"]
    cfg = load_config(config_path, base + overrides)
    save_resolved(cfg, cfg.run_dir)
    steps: dict = {"fixture": {"participants": fixture["participants"]}}
    steps["audit"] = _brief(cmd_audit(cfg), ["crops", "usable", "manifest_sha256", "leakage_checks"])
    steps["visit_probe"] = cmd_visit_probe(cfg)["pooled"]["any_change"]
    steps["train_classifier"] = cmd_train_classifier(cfg)["val"]["macro_f1"]
    steps["train_diffusion"] = _brief(cmd_train_diffusion(cfg), ["steps_done", "final_val_loss_ema"])
    steps["train_cvae"] = cmd_train_cvae(cfg)["steps_done"]
    steps["tune_edit"] = cmd_tune_edit(cfg).get("selected")
    steps["generate"] = cmd_generate(cfg)["count_by_transition"]
    steps["downstream"] = {k: v["mean"] for k, v in cmd_downstream(cfg)["val_macro_f1"].items()}
    steps["evaluate_edits"] = cmd_evaluate_edits(cfg)["overall"]
    steps["rating_template"] = _brief(cmd_rating_template(cfg), ["ratings_collected", "items", "pairs"])
    steps["bilevel_check"] = _brief(cmd_bilevel_check(), ["relative_error", "passed"])
    steps["bilevel"] = cmd_bilevel(cfg)["outer_steps_run"]
    steps["freeze"] = cmd_freeze(cfg, force=True)["config_hash"]
    # The fixture is made up, so opening its "test split" here costs nothing.
    steps["evaluate_test"] = {k: v["mean"] for k, v in cmd_evaluate_test(cfg, unlock=True)["macro_f1"].items()}
    # The alternative generator goes through the same generate/downstream/evaluate code as a second variant.
    cvae = load_config(config_path, base + overrides + ["augment.generator=cvae", "augment.variant=cvae",
                                                        "downstream.arms=[real,oversample,synthetic]"])
    steps["cvae_generate"] = cmd_generate(cvae)["count"]
    steps["cvae_downstream"] = {k: v["mean"] for k, v in cmd_downstream(cvae)["val_macro_f1"].items()}
    steps["cvae_evaluate_edits"] = cmd_evaluate_edits(cvae)["overall"]
    steps["stages_not_done"] = cmd_report(cfg)["stages_not_done"]
    result = {"ok": True, "run_dir": str(cfg.run_dir), "steps": steps,
              "note": "Made-up cartoon data and tiny budgets. These numbers are not research results."}
    write_json(out / "smoke_result.json", result)
    return result


# --------------------------------------------------------------------------- entry point


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="hoagen", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name: str, text: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=text)
        p.add_argument("--config", help="YAML file with settings that differ from the defaults")
        p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                       help="override one setting, e.g. --set diffusion.steps=2000 (repeatable)")
        return p

    add("audit", "audit the sheet and the crops; write manifest.csv, audit.json, audit.md and the split")
    p = add("import-split", "instead of audit: take a cohort and split frozen elsewhere, check it against the sheet "
                            "and the crops, and write manifest.csv without changing an assignment (no folds)")
    p.add_argument("--manifest", required=True, help="the external manifest (CSV with sample_id, patient_id, joint, "
                                                     "joint_group, hand, kl_grade, filename, split)")
    p.add_argument("--source-config", help="the configuration that file was made with; hashed and compared with it")
    p.add_argument("--expect-sha256", help="refuse any other file than the one with this SHA-256")
    p.add_argument("--previous-manifest", help="an earlier manifest.csv of this pipeline: report how many test "
                                               "participants of the imported split were train or validation there")
    add("train-classifier", "train the real-only KL classifier (validation metrics only)")
    add("train-diffusion", "train the grade-conditioned denoiser on real train crops").add_argument(
        "--resume", action="store_true", help="continue from diffusion/checkpoint.pt")
    add("train-cvae", "train the conditional VAE baseline generator")
    add("tune-edit", "fixed grid over noise strength and guidance on validation sources").add_argument(
        "--screen-only", action="store_true", help="stop after the screen, skip the downstream pick")
    add("generate", "build the synthetic training set from TRAIN participants only")
    add("check-synthetic", "five checks on every edit of the synthetic set (two by the proxy classifier, three without one)")
    p = add("export-synthetic", "write image files and a CSV (image_path, target_kl, source_split) for a classifier "
                                "outside this pipeline; TRAIN sources only")
    p.add_argument("--name", required=True, help="folder name under <run_dir>/export/")
    p.add_argument("--kind", required=True, choices=["synthetic", "roundtrip", "duplicate"],
                   help="accepted edits, or real train crops through the generator's crop preparation, or real train "
                        "crops as they are")
    p.add_argument("--per-grade", required=True, help="crops per grade, e.g. 3=158,4=129")
    p.add_argument("--acceptance", default="all", choices=["all", "classifier_free", "proposal"],
                   help="synthetic only: 'all' needs the five checks; 'classifier_free' needs the three checks without a "
                        "classifier and exports edits the proxy did not screen; 'proposal' needs the four predicates "
                        "of the proposal experiments (checks made with export.proposal_checks=true)")
    add("edit-gates", "numbers on the validation edits kept apart from proxy agreement: no-edit control, proximity, sharpness")
    p = sub.add_parser("verify-export", help="re-read an export folder: files, hashes, train-only rows (needs no configuration)")
    p.add_argument("--export", required=True, help="the folder that holds synthetic_manifest.csv and export.json")
    add("downstream", "train every augmentation arm and compare them on real validation crops")
    add("evaluate-edits", "grids and edit metrics on validation sources")
    add("rating-template", "write a blinded rating packet (no rating is performed)")
    p = add("score-ratings", "score rating sheets that a human filled in")
    p.add_argument("--items", help="filled-in rating_sheet.csv")
    p.add_argument("--pairs", help="filled-in pairs_sheet.csv")
    p.add_argument("--rater", required=True, help="name or code of the reader")
    add("bilevel-check", "finite-difference check of the optional bilevel gradient (no data needed)")
    add("bilevel", "OPTIONAL: a bounded number of bilevel updates of the trained denoiser")
    add("visit-probe", "audit: do the crops look like their v00 or their v06 grade?")
    add("freeze", "record all decisions before the test split is opened").add_argument(
        "--force", action="store_true", help="replace existing decisions (recorded in the file)")
    add("evaluate-test", "open the test split once and score the frozen classifiers").add_argument(
        "--unlock-test", action="store_true", help="required; without it the command refuses to run")
    add("report", "collect the summaries that exist into report.json")
    add("cv-run", "development only: train one recipe (record.*) on every fold pair and score the held-out pair"
        ).add_argument("--pairs", help="only these pairs, e.g. 2-3,4-5 (default: all pairs of record.pairs)")
    p = add("gen-train", "development only: train the denoiser of one held-out fold pair on the other pairs")
    p.add_argument("--pair", required=True, help="the held-out pair, e.g. 2-3")
    p.add_argument("--resume", action="store_true", help="continue from that pair's checkpoint")
    add("gen-edit", "development only: make and check the edits of one pair's generator (sources from other pairs)"
        ).add_argument("--pair", required=True, help="the held-out pair, e.g. 2-3")
    add("cv-rescore", "development only: score a recipe's stored weights again with mirror averaging (no training)"
        ).add_argument("--source", required=True, help="recipe whose fits are rescored; written as <source>+mirror")
    add("cv-report", "development only: collect the recipes of a batch file and its planned comparisons"
        ).add_argument("--batch", required=True, help="YAML file listing recipes, seeds and comparisons")
    add("cv-posthoc", "development only: seed averaging on stored out-of-fold predictions"
        ).add_argument("--batch", required=True, help="YAML file with a 'posthoc' list of recipes and seeds")
    add("cv-carry", "development only: apply the recorded carry rule to a finished batch report (no fit, no image)"
        ).add_argument("--batch", required=True, help="the batch file whose cv_report_<name>.json is read")
    p = add("make-fixtures", "write a made-up miniature data set")
    p.add_argument("--out", required=True)
    p.add_argument("--participants", type=int, default=160)
    p = add("smoke", "run the whole pipeline on made-up data with tiny budgets (CPU is enough)")
    p.add_argument("--out", required=True, help="empty folder for the fixture and the run")

    args = parser.parse_args(argv)
    if args.command == "make-fixtures":
        from .fixtures import make_fixture

        made = make_fixture(args.out, participants=args.participants)
        _print({k: made[k] for k in ("sheet", "image_dir", "participants")})
        return 0
    if args.command == "bilevel-check":
        result = cmd_bilevel_check()
        _print(result)
        return 0 if result["passed"] else 1
    if args.command == "verify-export":
        from .export import verify_export

        _print(verify_export(args.export))
        return 0
    if args.command == "smoke":
        if not args.config:
            parser.error("smoke needs --config (use configs/smoke.yaml)")
        _print(cmd_smoke(args.config, args.out, args.set))
        return 0

    cfg = load_config(args.config, args.set)
    # Refusals come first: a refused command must not leave anything in the run directory, not even its configuration.
    if args.command in FOLD_COMMANDS:
        refuse_fold_command(cfg.run_dir, args.command)
    if args.command == "audit":
        refuse_audit(cfg.run_dir)
    if args.command == "import-split":
        # import-split writes the resolved configuration itself, and only together with a new manifest.
        from .split_import import SplitImportError

        try:
            _print(cmd_import_split(cfg, args.manifest, args.source_config, args.expect_sha256, args.previous_manifest))
        except SplitImportError as error:
            print(str(error), file=sys.stderr, flush=True)
            _print({"imported": False, "problems_found": len(error.problems),
                    "problems": [{k: p[k] for k in ("check", "message", "count")} for p in error.problems],
                    "full_lists": error.problems_file})
            return 1
        return 0
    Path(cfg.run_dir).mkdir(parents=True, exist_ok=True)
    save_resolved(cfg, cfg.run_dir)
    handlers = {
        "audit": cmd_audit, "train-classifier": cmd_train_classifier,
        "train-diffusion": lambda c: cmd_train_diffusion(c, resume=args.resume), "train-cvae": cmd_train_cvae,
        "tune-edit": lambda c: cmd_tune_edit(c, screen_only=args.screen_only), "generate": cmd_generate,
        "downstream": cmd_downstream, "evaluate-edits": cmd_evaluate_edits, "rating-template": cmd_rating_template,
        "check-synthetic": cmd_check_synthetic, "edit-gates": cmd_edit_gates,
        "export-synthetic": lambda c: cmd_export_synthetic(c, args.name, args.kind, args.per_grade, args.acceptance),
        "bilevel": cmd_bilevel, "visit-probe": cmd_visit_probe,
        "freeze": lambda c: cmd_freeze(c, force=args.force),
        "evaluate-test": lambda c: cmd_evaluate_test(c, unlock=args.unlock_test), "report": cmd_report,
        "cv-run": lambda c: cmd_cv_run(c, pairs=args.pairs),
        "gen-train": lambda c: cmd_gen_train(c, pair=args.pair, resume=args.resume),
        "gen-edit": lambda c: cmd_gen_edit(c, pair=args.pair),
        "cv-rescore": lambda c: cmd_cv_rescore(c, source=args.source),
        "cv-report": lambda c: cmd_cv_report(c, batch=args.batch),
        "cv-posthoc": lambda c: cmd_cv_posthoc(c, batch=args.batch),
        "cv-carry": lambda c: cmd_cv_carry(c, batch=args.batch),
    }
    if args.command == "export-synthetic":
        from .export import SupplyError

        try:
            _print(handlers[args.command](cfg))
        except SupplyError as error:               # too few accepted edits: reported with its own exit code
            print(f"SupplyError: {error}", file=sys.stderr, flush=True)
            return SUPPLY_EXIT_CODE
        return 0
    if args.command == "score-ratings":
        from .rating import score_ratings

        _print(score_ratings(cfg, args.items, args.pairs, args.rater))
        return 0
    _print(handlers[args.command](cfg))
    return 0


if __name__ == "__main__":
    sys.exit(main())
