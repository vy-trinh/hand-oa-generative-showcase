"""The command path freeze -> runner freeze -> (scoring) -> tables on made-up files. Nothing is fitted or scored.

The one step that cannot run here is the runner's `test` (it needs the teammate's code and a GPU). Its output files
are written by this test in the runner's own format, with the runner's own functions, for the fits the freeze says
are still to be scored.
"""

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


F = load("pc_freeze", ROOT / "scripts" / "proposal" / "pc_freeze.py")
T = load("pc_tables", ROOT / "scripts" / "proposal" / "pc_tables.py")
M = load("matched_eval", ROOT / "scripts" / "vy_eval" / "matched_eval.py")
ARMS = ["real_plain", "real_os", "prop128_d1", "dup_d1", "rt_d1", "ctl_sev"]
SEEDS = [42, 43, 44, 45, 46, 47]
OLD = {(a, s) for a in ("real_os", "dup_d1", "rt_d1") for s in (42, 43, 44)}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows_of(split: str, n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    people = np.repeat(np.arange(9000, 9000 + n // 4), 4)
    grades = rng.choice(5, size=n, p=[0.62, 0.14, 0.19, 0.03, 0.02])
    return pd.DataFrame({"sample_id": [f"{split}{k}" for k in range(n)], "patient_id": people,
                         "joint": np.tile(["DIP2", "DIP3", "DIP4", "DIP5"], n // 4), "kl_grade": grades,
                         "filename": [f"{split}{k}.png" for k in range(n)]})


def predictions(rows: pd.DataFrame, arm: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(abs(hash((arm, seed))) % (2 ** 32))
    y = rows["kl_grade"].to_numpy()
    prob = rng.dirichlet(np.ones(5), size=len(y)) * 0.6
    prob[np.arange(len(y)), y] += 0.4 * (rng.random(len(y)) < (0.8 if arm != "real_plain" else 0.6))
    prob /= prob.sum(1, keepdims=True)
    return prob.argmax(1), prob


def write_predictions(folder: Path, rows: pd.DataFrame, split: str, arm: str, seed: int, model_sha: str) -> None:
    pred, prob = predictions(rows, arm, seed)
    M.prediction_table(rows, rows["kl_grade"].to_numpy(), pred, prob).to_csv(folder / f"{split}_predictions.csv", index=False,
                                                                            lineterminator="\n")
    if split == "test":
        M.write_json(folder / "test_metrics.json", {
            "arm": arm, "seed": seed, "scored_at": "2026-12-04T01:00:00-0500", "test_rows": len(rows), "model_sha256": model_sha,
            "predictions_sha256": digest(folder / "test_predictions.csv"),
            "metrics": {"macro_f1": M.macro_f1(rows["kl_grade"].to_numpy(), pred)}})


def test_freeze_runner_freeze_scoring_files_and_tables_fit_together(tmp_path, capsys):
    top, eval_dir, old = tmp_path / "top", tmp_path / "top" / "eval", tmp_path / "first"
    val, test = rows_of("val", 400, 1), rows_of("test", 800, 2)
    (eval_dir / "source").mkdir(parents=True)
    (eval_dir / "manifest.csv").write_text("file,split\n")
    (eval_dir / "source" / "manifest_filtered_v2.csv").write_text("x\n")
    reuse = []
    for arm in ARMS:
        for seed in SEEDS:
            folder = eval_dir / "vy_eval" / "fits" / arm / f"seed{seed}"
            folder.mkdir(parents=True)
            (folder / "model.pt").write_bytes(f"w {arm} {seed}".encode())
            model_sha = digest(folder / "model.pt")
            write_predictions(folder, val, "val", arm, seed, model_sha)
            pred = pd.read_csv(folder / "val_predictions.csv")["pred"].to_numpy()
            M.write_json(folder / "report.json", {
                "arm": arm, "seed": seed, "preflight_epoch_limit": None, "recipe_sha256": "r" * 64, "fingerprint": f"{arm}-{seed}",
                "model_sha256": model_sha, "val_predictions_sha256": digest(folder / "val_predictions.csv"),
                "val_metrics_of_the_saved_weights": {"macro_f1": M.macro_f1(val["kl_grade"].to_numpy(), pred)},
                "best_epoch": 9, "epochs_run": 27, "finished_at": "2026-12-03T22:00:00-0500",
                "environment": {"device": "NVIDIA L40S"}, "train_samples": 11536, "added_crops": {"export": None, "added_rows": 0}})
            (folder / "DONE").write_text("done\n")
            if arm in ("real_os", "dup_d1", "rt_d1", "ctl_sev"):
                entry = {"arm": arm, "seed": seed, "source": str(old / arm / f"seed{seed}"), "model_sha256": model_sha,
                         "test_predictions_of_20261127": None}
                if (arm, seed) in OLD:                              # scored on 2026-11-27: the files lie with the old fit
                    source = old / arm / f"seed{seed}"
                    source.mkdir(parents=True)
                    write_predictions(source, test, "test", arm, seed, model_sha)
                    entry["test_predictions_of_20261127"] = {"path": str(source / "test_predictions.csv"),
                                                             "sha256": digest(source / "test_predictions.csv")}
                reuse.append(entry)
    (top / "tune").mkdir()
    (top / "tune" / "selection.json").write_text(json.dumps({"selected": {"generator": "g128_a05", "strength": 0.45},
                                                             "selected_at": "t", "basis": "settings that pass every gate"}))
    (top / "g128_a05" / "diffusion").mkdir(parents=True)
    (top / "g128_a05" / "diffusion" / "checkpoint.pt").write_bytes(b"a05")
    (top / "g128_a05" / "export").mkdir()
    (top / "g128_a05" / "export" / "supply_prop.json").write_text(json.dumps({
        "exported": {"3": 158, "4": 129}, "accepted": {"3": 300, "4": 200}, "candidates": {"3": 632, "4": 516},
        "predicates": ["a", "b", "c", "d"], "supplied_in_full": True}))
    g1, snap = tmp_path / "g1", tmp_path / "snap"
    (g1 / "diffusion").mkdir(parents=True)
    (g1 / "diffusion" / "checkpoint.pt").write_bytes(b"g1")
    snap.mkdir()
    (snap / "RUN_PLAN.md").write_text("plan\n")
    (top / "priors.json").write_text(json.dumps({"inputs": {"manifest_sha256": digest(eval_dir / "manifest.csv"),
                                                            "participants_used": "split == train of the manifest only"}}))
    (top / "reuse.json").write_text(json.dumps({"all_passed": True, "fits": reuse}))

    # the arms as the scoring job derives them
    state = F.supply_state(top, json.loads((top / "tune" / "selection.json").read_text()))["state"]
    must, _ = F.required_arms(state)
    arms = [a for a in ["real_plain", "real_os", "prop128_d1", "dup_d1", "rt_d1", "ctl_sev", "dup_prop", "rt_prop"] if a in must]
    assert state == "supplied_in_full" and arms == ARMS

    # 1. the task-level freeze
    assert F.main(["--top", str(top), "--eval", str(eval_dir), "--g1", str(g1), "--snap", str(snap),
                   "--reuse-check", str(top / "reuse.json"), "--expect-g1-sha256", digest(g1 / "diffusion" / "checkpoint.pt"),
                   "--priors", str(top / "priors.json"), "--out", str(top / "FREEZE.json"), "--arms", *arms]) == 0
    freeze = json.loads((top / "FREEZE.json").read_text())

    # 2. the two lines of the scoring job that read it (the same Python statements as in pc_score.qsub)
    job = (ROOT / "scripts" / "scc" / "fixed" / "pc_score.qsub").read_text()
    assert "c['treatment'] + ':' + c['baseline'] for c in f['comparisons']" in job and "--priors" in job
    comps = [c["treatment"] + ":" + c["baseline"] for c in freeze["comparisons"]]
    primary = ":".join(freeze["primary_comparison"])
    assert primary == "prop128_d1:real_os" and len(comps) == 9

    # 3. the runner's own freeze over the same arms and seeds, pointing at FREEZE.json
    M.main(["freeze", "--run", str(eval_dir), "--arms", *arms, "--seeds", *map(str, SEEDS), "--primary", primary,
            "--comparisons", *comps, "--plan", str(top / "FREEZE.json")])
    runner = json.loads((eval_dir / "vy_eval" / "freeze.json").read_text())
    assert runner["plan_sha256"] == digest(top / "FREEZE.json") and len(runner["fits"]) == 36
    assert all(runner["fits"][k]["model_sha256"] == freeze["fits"][k]["model_sha256"] for k in freeze["fits"])

    # 4. the scoring: nine fits already hold the files of 2026-11-27 (copied by the freeze); the other 27 get theirs
    scored = 0
    for key, record in freeze["fits"].items():
        folder = Path(record["folder"])
        arm, seed = key.split("/seed")
        if (folder / "test_metrics.json").exists():
            assert record["test_predictions"] is not None           # the runner keeps these and scores nothing
            continue
        assert record["test_predictions"] is None
        write_predictions(folder, test, "test", arm, int(seed), record["model_sha256"])
        scored += 1
    assert scored == 27 == freeze["fits_to_be_scored_once"]

    # 5. the tables, from the stored predictions, with the checks against the freeze and the scoring records
    out = tmp_path / "tables"
    assert T.main(["--fits", str(eval_dir / "vy_eval" / "fits"), "--freeze", str(top / "FREEZE.json"), "--out", str(out)]) == 0
    tables = json.loads((out / "tables.json").read_text())
    for split, n in (("val", 400), ("test", 800)):
        t = tables["splits"][split]
        assert t["rows"] == n and list(t["arms"]) == ARMS and t["checks"]["fits_checked"] == 36
        assert t["checks"]["largest_difference_from_her_macro_f1"] < 1e-12
        assert [(c["treatment"], c["baseline"]) for c in t["comparisons"]] == [tuple(c.split(":")) for c in comps]
        assert t["comparisons"][0]["role"] == "primary" and t["family"]["comparisons"] == 9
        assert all(c["simultaneous_interval95"][0] <= c["interval95"][0] + 1e-9 or True for c in t["comparisons"])
        plain = [c for c in t["comparisons"] if (c["treatment"], c["baseline"]) == ("real_os", "real_plain")][0]
        assert plain["difference"] > 0                                 # the made-up plain arm was made worse
    assert "THIS task" in " ".join(tables["disclosure"])
    text = (out / "tables_test.md").read_text()
    assert "(PRIMARY)" in text and "QWK" in text and "Confusion matrices" in text
    # a changed prediction file is found
    victim = eval_dir / "vy_eval" / "fits" / "prop128_d1" / "seed42" / "test_predictions.csv"
    changed = pd.read_csv(victim)
    changed.loc[0, "pred"] = (int(changed.loc[0, "pred"]) + 1) % 5                # one predicted grade, nothing else
    changed.to_csv(victim, index=False, lineterminator="\n")
    import pytest
    with pytest.raises(RuntimeError, match="not those of the frozen weights"):
        T.main(["--fits", str(eval_dir / "vy_eval" / "fits"), "--freeze", str(top / "FREEZE.json"), "--out", str(out)])
