"""A blinded rating packet for a human reader, and the scorer for a filled-in sheet.

This module prepares the material and the scoring. It does not rate anything:
until a person fills in the sheets, there is no expert result, and
``score_ratings`` refuses to produce numbers from an empty sheet.

Blinding: items are shuffled and numbered after shuffling, real and edited
crops go through the same preparation and are saved in the same format, and
the key that says which item is which is written to a separate folder that the
reader must not be given.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from .config import Cfg
from .data import load_split, select_rows, to_uint8
from .generate import chosen_settings, load_editor, run_plan
from .layout import RunPaths
from .tune import plan_per_transition
from .utils import write_json

ITEM_COLUMNS = ["item_id", "perceived_kl_grade_0_to_4", "realism_1_to_5", "artifact_yes_no", "comment"]
PAIR_COLUMNS = ["pair_id", "same_joint_yes_no", "more_severe_left_right_same", "comment"]

PROTOCOL = """# Blinded rating protocol

Status: **no rating has been collected.** This folder is a template.

## Who
A reader trained in hand radiographs (ideally the lab's rheumatologist). Two readers allow agreement to be reported.

## What the reader gets
`index.html`, `items/`, `pairs/`, `rating_sheet.csv`, `pairs_sheet.csv`. **Not** the `key/` folder.

## Single items (`rating_sheet.csv`)
Each item is one joint crop. Some are real, some are edited; the reader is not told which.
- `perceived_kl_grade_0_to_4`: the KL grade the reader would give.
- `realism_1_to_5`: 1 = clearly not a real radiograph, 5 = indistinguishable from a real one.
- `artifact_yes_no`: any visible artifact (ghosting, doubled edges, texture that cannot be bone).

## Pairs (`pairs_sheet.csv`)
Each pair shows two crops side by side, left/right in random order.
- `same_joint_yes_no`: are these the same joint of the same person?
- `more_severe_left_right_same`: which side shows more severe osteoarthritis.
Some pairs are a real crop and its edit; some are two different people (controls).

## Scoring
`python -m hoagen score-ratings --config <config> --items <filled rating_sheet.csv> --pairs <filled pairs_sheet.csv> --rater <name>`
joins the sheets with the key and reports, separately:
- for edits: agreement of the perceived grade with the requested grade, realism, artifact rate;
- for real crops: the same numbers (the reader's own baseline; perceived grade against the sheet's grade);
- for pairs: how often an edit is judged the same joint as its source, how often the edit is judged the more
  severe one, and the same-joint rate on the different-person controls.

## What this can and cannot show
It can show whether edits look real and read as the requested grade to a trained eye. It cannot show that an
edit is what this person's joint would look like later: the data has no follow-up image of any joint.
"""


def _save_png(path: Path, image: torch.Tensor) -> None:
    """Every item is written the same way, so file properties cannot give away what it is."""
    Image.fromarray(to_uint8(image)).save(path, format="PNG")


def build_rating_packet(cfg: Cfg, device: torch.device) -> dict:
    """Write the blinded packet: items, pairs, empty sheets, a viewer page, the protocol, and the hidden key."""
    paths = RunPaths(cfg)
    manifest, digest = paths.load_manifest_and_digest()
    val_rows = select_rows(cfg, manifest, "val")
    val = load_split(cfg, manifest, "val")
    settings, _ = chosen_settings(cfg, digest)
    editor = load_editor(cfg, device, settings, digest)
    rng = np.random.default_rng(int(cfg.evaluate.seed) + 5)
    n_items = int(cfg.evaluate.rating_items)
    transitions = [list(t) for t in cfg.augment.transitions]

    # --- edited items: spread over the requested transitions.
    per_transition = max(1, (n_items // 2) // max(1, len(transitions)))
    plan = plan_per_transition(val_rows, transitions, per_transition, int(cfg.evaluate.seed) + 900)
    sources, outputs = run_plan(cfg, editor, manifest, plan)

    # --- real items: as even over the grades as the validation split allows.
    real_index = []
    labels = val.y.numpy()
    per_grade = max(1, (n_items - len(plan)) // 5)
    for grade in range(5):
        members = np.flatnonzero(labels == grade)
        real_index += list(rng.choice(members, min(per_grade, len(members)), replace=False))
    real_index = np.asarray(real_index, dtype=int)

    records = [{"kind": "edit", "image": outputs[i], "source_file": row["source_file"],
                "source_grade": int(row["source_grade"]), "target_grade": int(row["target_grade"]),
                "seed": int(row["seed"]), "sheet_grade": ""} for i, row in plan.iterrows()]
    records += [{"kind": "real", "image": val.x[i], "source_file": val.rows["file"].iloc[i], "source_grade": "",
                 "target_grade": "", "seed": "", "sheet_grade": int(labels[i])} for i in real_index]
    order = rng.permutation(len(records))

    for folder in ("items", "pairs", "key"):
        (paths.rating / folder).mkdir(parents=True, exist_ok=True)
    key_items, html = [], ["<html><body style='background:#222;color:#ddd;font-family:sans-serif'>",
                           "<h2>Single items</h2><p>Fill in rating_sheet.csv. See PROTOCOL.md.</p>"]
    for position, record_index in enumerate(order):
        record = records[record_index]
        item_id = f"item_{position + 1:03d}"
        _save_png(paths.rating / "items" / f"{item_id}.png", record["image"][0])
        key_items.append({"item_id": item_id, **{k: v for k, v in record.items() if k != "image"}})
        html.append(f"<div style='display:inline-block;margin:6px'><img src='items/{item_id}.png' width='256'>"
                    f"<br>{item_id}</div>")

    # --- pairs: a source with its edit, and controls made of two different people with the same grade.
    key_pairs, pair_number = [], 0
    html.append("<h2>Pairs</h2><p>Fill in pairs_sheet.csv.</p>")

    def add_pair(first: torch.Tensor, second: torch.Tensor, info: dict) -> None:
        nonlocal pair_number
        pair_number += 1
        pair_id = f"pair_{pair_number:03d}"
        swap = bool(rng.integers(0, 2))
        left, right = (second, first) if swap else (first, second)
        side = left.shape[-1]
        canvas = np.zeros((side, side * 2 + 8), np.uint8)
        canvas[:, :side], canvas[:, side + 8:] = to_uint8(left[0]), to_uint8(right[0])
        Image.fromarray(canvas).save(paths.rating / "pairs" / f"{pair_id}.png", format="PNG")
        key_pairs.append({"pair_id": pair_id, "second_image_is_on": "left" if swap else "right", **info})
        html.append(f"<div style='display:inline-block;margin:6px'><img src='pairs/{pair_id}.png' width='520'>"
                    f"<br>{pair_id}</div>")

    n_pairs = min(len(plan), max(1, n_items // 4))
    pair_jobs = []
    for i in rng.choice(len(plan), n_pairs, replace=False):
        row = plan.iloc[int(i)]
        pair_jobs.append(("source_and_edit", sources[int(i)], outputs[int(i)],
                          {"kind": "source_and_edit", "first_file": row["source_file"], "second_file": "edit of first",
                           "source_grade": int(row["source_grade"]), "target_grade": int(row["target_grade"])}))
        # Control: the same source next to another person's real crop of the same grade.
        others = np.flatnonzero((labels == int(row["source_grade"])) & (val.rows["file"].to_numpy() != row["source_file"]))
        if len(others):
            other = int(rng.choice(others))
            pair_jobs.append(("two_people", sources[int(i)], val.x[other],
                              {"kind": "two_different_people", "first_file": row["source_file"],
                               "second_file": val.rows["file"].iloc[other], "source_grade": int(row["source_grade"]),
                               "target_grade": ""}))
    for job in rng.permutation(len(pair_jobs)):
        _, first, second, info = pair_jobs[int(job)]
        add_pair(first, second, info)
    html.append("</body></html>")

    pd.DataFrame({c: ([k["item_id"] for k in key_items] if c == "item_id" else "") for c in ITEM_COLUMNS}).to_csv(
        paths.rating / "rating_sheet.csv", index=False)
    pd.DataFrame({c: ([k["pair_id"] for k in key_pairs] if c == "pair_id" else "") for c in PAIR_COLUMNS}).to_csv(
        paths.rating / "pairs_sheet.csv", index=False)
    pd.DataFrame(key_items).to_csv(paths.rating / "key" / "key_items.csv", index=False)
    pd.DataFrame(key_pairs).to_csv(paths.rating / "key" / "key_pairs.csv", index=False)
    (paths.rating / "key" / "README.txt").write_text(
        "Answer key. Do not give this folder to a reader before the sheets are filled in.\n")
    (paths.rating / "index.html").write_text("\n".join(html))
    (paths.rating / "PROTOCOL.md").write_text(PROTOCOL)
    status = {"ratings_collected": False, "items": len(key_items),
              "edited_items": int(sum(k["kind"] == "edit" for k in key_items)),
              "real_items": int(sum(k["kind"] == "real" for k in key_items)), "pairs": len(key_pairs),
              "generator": editor.kind, "settings": editor.settings, "manifest_sha256": digest,
              "note": "Template only. No human or expert has rated these items."}
    write_json(paths.rating / "STATUS.json", status)
    return status


def _yes(value) -> bool | None:
    text = str(value).strip().lower()
    if text in ("yes", "y", "1", "true"):
        return True
    if text in ("no", "n", "0", "false"):
        return False
    return None


def score_ratings(cfg: Cfg, items_sheet: str | None, pairs_sheet: str | None, rater: str) -> dict:
    """Join filled-in sheets with the key. Fails loudly when nothing was filled in."""
    paths = RunPaths(cfg)
    result: dict = {"rater": rater, "source": "human rating sheets supplied by the user"}
    rated_anything = False
    if items_sheet:
        sheet = pd.read_csv(items_sheet, dtype=str).merge(
            pd.read_csv(paths.rating / "key" / "key_items.csv", dtype=str), on="item_id", how="inner")
        grade = pd.to_numeric(sheet["perceived_kl_grade_0_to_4"], errors="coerce")
        sheet = sheet[grade.notna()].assign(grade=grade[grade.notna()].astype(int))
        if len(sheet):
            rated_anything = True
            realism = pd.to_numeric(sheet["realism_1_to_5"], errors="coerce")
            artifact = sheet["artifact_yes_no"].map(_yes)
            for kind, truth_column in (("edit", "target_grade"), ("real", "sheet_grade")):
                block = sheet[sheet["kind"] == kind]
                if block.empty:
                    continue
                truth = pd.to_numeric(block[truth_column], errors="coerce")
                result[f"{kind}_items"] = {
                    "rated": int(len(block)),
                    "perceived_grade_equals_reference": float((block["grade"] == truth).mean()),
                    "perceived_grade_within_one": float(((block["grade"] - truth).abs() <= 1).mean()),
                    "mean_realism": float(realism.loc[block.index].mean()),
                    "artifact_rate": float(artifact.loc[block.index].dropna().astype(float).mean())
                    if artifact.loc[block.index].notna().any() else None,
                    "reference": "requested grade" if kind == "edit" else "baseline grade in the label sheet",
                }
    if pairs_sheet:
        sheet = pd.read_csv(pairs_sheet, dtype=str).merge(
            pd.read_csv(paths.rating / "key" / "key_pairs.csv", dtype=str), on="pair_id", how="inner")
        same = sheet["same_joint_yes_no"].map(_yes)
        sheet = sheet[same.notna()].assign(same=same[same.notna()].astype(bool))
        if len(sheet):
            rated_anything = True
            edits = sheet[sheet["kind"] == "source_and_edit"]
            controls = sheet[sheet["kind"] == "two_different_people"]
            severe = edits["more_severe_left_right_same"].astype(str).str.strip().str.lower()
            result["pairs"] = {
                "source_and_edit_rated": int(len(edits)),
                "edit_judged_same_joint_as_source": float(edits["same"].mean()) if len(edits) else None,
                "edit_judged_more_severe_than_source": float((severe == edits["second_image_is_on"]).mean()) if len(edits) else None,
                "controls_rated": int(len(controls)),
                "different_people_judged_same_joint": float(controls["same"].mean()) if len(controls) else None,
            }
    if not rated_anything:
        raise ValueError("the sheets contain no ratings; there is nothing to score")
    write_json(paths.rating / f"scores_{rater}.json", result)
    return result
