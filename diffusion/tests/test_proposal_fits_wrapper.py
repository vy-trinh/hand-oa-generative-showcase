"""The fits wrapper of the 128 px arm (scripts/scc/fixed/pc_fits.qsub): a planned outcome without an arm ends with
exit 0 and a record; a missing record is a failure; lines beyond the list are nothing to do. No fit is run here:
the job script it hands over to is replaced by a stub that prints one line."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WRAPPER = ROOT / "scripts" / "scc" / "fixed" / "pc_fits.qsub"


def world(tmp_path: Path, selected, exported=None, lines=6):
    base, snap, top = tmp_path / "base", tmp_path / "snap", tmp_path / "top"
    (base / "venv" / "bin").mkdir(parents=True)
    os.symlink(sys.executable, base / "venv" / "bin" / "python")
    (snap / "diffusion" / "scripts" / "proposal").mkdir(parents=True)
    (snap / "diffusion" / "scripts" / "scc" / "fixed").mkdir(parents=True)
    (snap / "diffusion" / "scripts" / "proposal" / "pc_freeze.py").write_text((ROOT / "scripts" / "proposal" / "pc_freeze.py").read_text())
    (snap / "diffusion" / "scripts" / "scc" / "fixed" / "im_fits.qsub").write_text('#!/bin/bash\necho "HANDED OVER lines $FROM..$TO of $ITEMS"\n')
    run = top / "eval"
    (run / "vy_eval").mkdir(parents=True)
    if selected is not ...:
        (top / "tune").mkdir()
        (top / "tune" / "selection.json").write_text(json.dumps({"selected": selected}))
    if exported:
        (top / "g128_a05" / "export").mkdir(parents=True)
        (top / "g128_a05" / "export" / "supply_prop.json").write_text(json.dumps({
            "exported": {"3": exported[0], "4": exported[1]}, "accepted": {}, "candidates": {}, "predicates": [],
            "supplied_in_full": exported == (158, 129)}))
    items = run / "vy_eval" / "items_prop.txt"
    if lines is not None:
        items.write_text("".join(f"prop128_d1 {42 + k} prop128_d1\n" for k in range(lines)))
    env = {"PATH": os.environ["PATH"], "BASE": str(base), "SNAP": str(snap), "RUN": str(run), "ITEMS": str(items), "JOB_ID": "77"}
    return top, run, env


def call(env, top=None, first=1, last=6):
    extra = {"FROM": str(first), "TO": str(last)} | ({"OUTCOME_OF": str(top)} if top else {})
    return subprocess.run(["bash", str(WRAPPER)], env=env | extra, capture_output=True, text=True)


SELECTED = {"generator": "g128_a05", "strength": 0.45}


def test_without_a_selected_setting_the_job_ends_cleanly_and_says_why(tmp_path):
    top, run, env = world(tmp_path, selected=None, lines=None)             # the tuning job of the old snapshot wrote no list
    done = call(env, top)
    assert done.returncode == 0 and "PLANNED OUTCOME no_selection" in done.stdout and "HANDED OVER" not in done.stdout
    record = json.loads((run / "vy_eval" / "no_prop_arm_fits_77.json").read_text())
    assert record["state"] == "no_selection" and record["fits_run"] == 0


def test_a_pool_without_supply_is_a_planned_outcome_too(tmp_path):
    top, run, env = world(tmp_path, selected=SELECTED, exported=(0, 31), lines=None)
    done = call(env, top)
    assert done.returncode == 0 and "PLANNED OUTCOME selected_but_not_supplied" in done.stdout


def test_a_supplied_arm_is_handed_to_the_fit_job_and_lines_beyond_the_list_are_nothing_to_do(tmp_path):
    top, run, env = world(tmp_path, selected=SELECTED, exported=(158, 129), lines=6)
    done = call(env, top)
    assert done.returncode == 0 and "HANDED OVER lines 1..6" in done.stdout and "6 fit(s) in lines 1..6 of 6" in done.stdout
    beyond = call(env, top, 7, 12)                                           # the controls of a shortfall do not exist here
    assert beyond.returncode == 0 and "hold no fit (the list has 6 lines)" in beyond.stdout and "HANDED OVER" not in beyond.stdout
    top, run, env = world(tmp_path / "short", selected=SELECTED, exported=(100, 129), lines=18)
    assert "HANDED OVER lines 7..12" in call(env, top, 7, 12).stdout and "HANDED OVER lines 13..18" in call(env, top, 13, 18).stdout


@pytest.mark.parametrize("case", ["no selection record", "selected but no supply record", "supplied but no list"])
def test_a_missing_record_is_a_failure_and_never_read_as_a_planned_outcome(tmp_path, case):
    if case == "no selection record":
        top, run, env = world(tmp_path, selected=..., lines=None)
    elif case == "selected but no supply record":
        top, run, env = world(tmp_path, selected=SELECTED, exported=None, lines=None)
    else:
        top, run, env = world(tmp_path, selected=SELECTED, exported=(158, 129), lines=None)
    done = call(env, top)
    assert done.returncode == 3 and "HANDED OVER" not in done.stdout and "PLANNED OUTCOME" not in done.stdout
    assert not list((run / "vy_eval").glob("no_prop_arm_fits_*.json"))


def test_without_an_outcome_to_read_it_is_a_plain_list_of_fits(tmp_path):
    top, run, env = world(tmp_path, selected=..., lines=3)
    assert "HANDED OVER lines 1..3" in call(env, None, 1, 3).stdout


@pytest.mark.parametrize("exported, lines", [((158, 129), 0), ((158, 129), 4), ((158, 129), 18), ((100, 129), 6), ((100, 129), 0)])
def test_an_arm_that_exists_with_an_incomplete_list_is_a_failure(tmp_path, exported, lines):
    """The pool stage writes the list last. A supply record with an empty or partial list means that the stage stopped
    on the way: nothing is fitted from it, and the job does not end as if there were nothing to do."""
    top, run, env = world(tmp_path, selected=SELECTED, exported=exported, lines=lines)
    for first, last in ((1, 6), (7, 12), (13, 18)):
        done = call(env, top, first, last)
        assert done.returncode == 3 and "the pool stage did not finish" in done.stdout
        assert "HANDED OVER" not in done.stdout and "nothing to do" not in done.stdout
    assert not list((run / "vy_eval").glob("no_prop_arm_fits_*.json"))
