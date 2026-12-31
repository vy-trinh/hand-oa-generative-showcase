"""A made-up miniature of the real data, for dry runs and tests on a CPU.

The drawings are cartoons: two bright "bones" on a grey "finger" with a dark
gap that narrows as the grade rises. They let every stage run end to end and
let the tests plant known problems (repeated sheet rows, a shared image, blank
crops, a missing label, ...) to check that the audit finds them. Results on
these pictures say nothing about real radiographs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

JOINTS = [f"{t}{f}" for t in ("dip", "pip", "mcp") for f in (2, 3, 4, 5)]
SIZE = 180


def draw_joint(rng: np.random.Generator, grade: int, size: int = SIZE) -> np.ndarray:
    """One cartoon joint crop (uint8, background exactly 0)."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx = size / 2 + rng.uniform(-14, 14)
    cy = size / 2 + rng.uniform(-6, 6)
    half_width = rng.uniform(30, 52) * size / SIZE
    bone_half = half_width * rng.uniform(0.5, 0.7)
    gap = max(1.0, 9.0 - 2.0 * grade + rng.normal(0, 0.5)) * size / SIZE
    finger = np.abs(xx - cx) <= half_width
    image = np.where(finger, rng.uniform(50.0, 90.0), 0.0)
    # Bone ends are slightly curved; the dark band between them is the "joint space".
    curve = 5.0 * ((xx - cx) / bone_half) ** 2 * size / SIZE
    in_bone_column = np.abs(xx - cx) <= bone_half
    upper = in_bone_column & (yy <= cy - gap / 2 - curve)
    lower = in_bone_column & (yy >= cy + gap / 2 + curve * 0.3)
    image[upper | lower] = rng.uniform(125.0, 175.0)
    # Brighter bone next to the joint and small bumps at the margins for higher grades.
    near = (np.abs(yy - cy) < gap / 2 + 6 * size / SIZE) & (upper | lower)
    image[near] += 12.0 * grade
    if grade >= 2:
        radius = (2.0 + 1.5 * (grade - 1)) * size / SIZE
        for side in (-1, 1):
            for end in (-1, 1):
                bump = (xx - (cx + side * bone_half)) ** 2 + (yy - (cy + end * (gap / 2 + 3))) ** 2 <= radius ** 2
                image[bump & finger] = 185.0
    # Every picture gets its own brightness, a smooth shading gradient and grain, like different exposures.
    shading = 1.0 + rng.uniform(-0.4, 0.4) * (xx - cx) / size + rng.uniform(-0.4, 0.4) * (yy - cy) / size
    image = image * rng.uniform(0.7, 1.2) * shading + rng.normal(0, 6, image.shape) * finger
    image[~finger] = 0.0
    return np.clip(image, 0, 255).astype(np.uint8)


def make_fixture(root: str | Path, participants: int = 160, seed: int = 0) -> dict:
    """Write ``hand.xlsx`` and a folder of crops under ``root``; return paths and the planted problems."""
    if participants < 30:
        raise ValueError("the fixture needs at least 30 participants to hold its planted problems")
    root = Path(root)
    image_dir = root / "Finger Joints"
    image_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    # Made-up ids in a range that cannot be mistaken for the study's participant numbers.
    ids = [1000007 + 101 * i for i in range(participants)]
    grade_probs = [0.30, 0.20, 0.20, 0.15, 0.15]

    rows = []
    for i, pid in enumerate(ids):
        row = {"duryeaid": 10000 + i}
        baseline = {j: int(rng.choice(5, p=grade_probs)) for j in JOINTS}
        for visit in ("v00", "v06"):
            for j in JOINTS:
                grade = baseline[j] if visit == "v00" else min(4, baseline[j] + int(rng.random() < 0.15))
                row[f"{visit}{j[:-1].upper()}{j[-1]}_KL"] = float(grade)
            if visit == "v00":
                row["Hand"] = int(rng.random() < 0.1)
        row.update({"id": pid, "v00hand": row["Hand"], "v06hand": row["Hand"],
                    "v00Folder": f"0.C.2/{pid}/2005{1 + i % 9:02d}15/00{i:06d}",
                    "v06Folder": f"6.C.1/{pid}/2009{1 + i % 9:02d}20/01{i:06d}"})
        rows.append(row)
    sheet = pd.DataFrame(rows)

    planted = {
        "repeated_row_same_labels": ids[3], "repeated_row_conflicting_label": ids[5],
        "in_sheet_without_crops": ids[7], "crops_without_sheet_row": 1999001,
        "missing_label": (ids[9], "dip3"), "invalid_label_code": (ids[11], "dip4"),
        "shared_image": (ids[13], ids[14], "dip2"), "blank_crops": [(ids[15], "dip5"), (ids[16], "dip5")],
        "joint_not_in_centre": (ids[17], "pip2"), "wrong_size": (ids[19], "mcp2"),
        "labelled_joint_without_crop": (ids[21], "dip2"), "stray_files": ["notes.txt", "1000123_xyz.png"],
    }
    sheet.loc[sheet["id"] == ids[9], "v00DIP3_KL"] = np.nan
    sheet.loc[sheet["id"] == ids[11], "v00DIP4_KL"] = 9.0
    same = sheet[sheet["id"] == ids[3]].copy()
    same["v06Folder"] = same["v06Folder"] + "b"
    conflict = sheet[sheet["id"] == ids[5]].copy()
    conflict["v00DIP2_KL"] = (conflict["v00DIP2_KL"] + 1) % 5
    sheet = pd.concat([sheet, same, conflict], ignore_index=True)

    def grade_of(pid: int, joint: str) -> int:
        value = rows[ids.index(pid)][f"v00{joint[:-1].upper()}{joint[-1]}_KL"]
        return int(value)

    for pid in ids + [planted["crops_without_sheet_row"]]:
        if pid == planted["in_sheet_without_crops"]:
            continue
        for joint in JOINTS:
            if (pid, joint) == planted["labelled_joint_without_crop"]:
                continue
            grade = grade_of(pid, joint) if pid in ids else 0
            pixels = draw_joint(rng, grade)
            size = pixels.shape[0]
            if (pid, joint) in planted["blank_crops"]:
                pixels = np.zeros_like(pixels)
            elif (pid, joint) == planted["joint_not_in_centre"]:
                fragment = np.zeros_like(pixels)
                fragment[120:, 110:] = np.linspace(60, 200, size - 110)[None, :]   # a bright piece in one corner only
                pixels = fragment
            elif (pid, joint) == planted["wrong_size"]:
                pixels = pixels[:, :150]
            Image.fromarray(pixels).save(image_dir / f"{pid}_{joint}.png")
    first, second, joint = planted["shared_image"]
    (image_dir / f"{second}_{joint}.png").write_bytes((image_dir / f"{first}_{joint}.png").read_bytes())
    (image_dir / "notes.txt").write_text("not an image\n")
    Image.fromarray(draw_joint(rng, 0)).save(image_dir / "1000123_xyz.png")

    cohort = pd.DataFrame({"ID": ids + [1990000 + k for k in range(20)]})
    cohort["V00AGE"] = rng.integers(45, 80, len(cohort))
    sheet_path = root / "hand.xlsx"
    with pd.ExcelWriter(sheet_path, engine="openpyxl") as writer:
        sheet.to_excel(writer, sheet_name="hand", index=False)
        cohort.to_excel(writer, sheet_name="Demographic data for whole OAI", index=False)
    return {"sheet": str(sheet_path), "image_dir": str(image_dir), "participants": participants,
            "ids": ids, "planted": planted}
