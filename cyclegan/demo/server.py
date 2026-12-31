#!/usr/bin/env python3
"""Live GPU Web Demo Server for Hand OA Progression Synthesis.

Zero external web-framework dependencies (uses Python stdlib ThreadingHTTPServer)
so it runs cleanly inside a standard PyTorch environment on GPU nodes or locally.

Models loaded once at startup:
  1. CycleGAN KL0 -> KL3 (v5_clean, Epoch 75, native 224x224 grayscale)
  2. Diffusion g128_a05 (50,000 updates EMA denoiser, 128x128 SDEdit, KL 1-4)
  3. Exp. 5 Multi-Task DenseNet121 Ensemble (seeds 43, 44, 46; weights 3/7, 2/7, 2/7)
  4. Exp. 1 Real-Only Multi-Task DenseNet121 Baseline (7 seeds 42-48, no oversampling)
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import secrets
import socket
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for entry in (str(PROJECT_ROOT), str(PROJECT_ROOT / "src")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from cyclegan.engine.trainer import build_cyclegan_from_config
from cyclegan.scripts.filter_synthetic_kl3 import (
    compute_pair_artifact_metrics,
    evaluate_filter2_physical_only,
)
from hand_oa.data import (
    build_classifier_transform,
    build_generative_transform,
    denormalize_to_uint8,
    load_manifest_from_config,
)
from hand_oa.evaluation import build_classifier
from hand_oa.evaluation.classifier import decode_predictions_from_probs
from hand_oa.utils import load_yaml_config, merge_configs, resolve_project_path

DEFAULT_DIFFUSION_BUNDLE: Path | None = None  # Set via --diffusion-bundle or $HOA_DIFFUSION_BUNDLE
DIFFUSION_MANIFEST_SHA256 = (
    "3468a6a6ee4f5d583c29a0a30af1c9d2b6cfef0661356bfadad10e6da018a552"
)
DIFFUSION_CKPT_SHA256 = (
    "e9f7332dc92b3d27e9b717fd7752839fb7e61806f2a0f7cae30b93fdcb5c4831"
)

# Exact pure-physical Filter 2 thresholds used for synthetic candidate screening
FILTER2_THRESHOLDS = {
    "max_bg_diff": 1.50,
    "min_ssim": 0.80,
    "max_ssim": 0.955,
    "min_delta_l1": 0.035,
    "max_delta_l1": 0.195,
    "min_lap_ratio": 0.58,
    "max_lap_ratio": 2.55,
    "min_joint_focus": 0.75,
}

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB hard request cap
STATIC_DIR = Path(__file__).resolve().parent / "static"


def pil_to_data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def gray_u8_to_data_url(arr_u8: np.ndarray) -> str:
    return pil_to_data_url(Image.fromarray(arr_u8.astype(np.uint8), mode="L"))


def make_diff_heatmap_u8(src_u8: np.ndarray, gen_u8: np.ndarray, gain: float = 4.0) -> Image.Image:
    """Create an amplified Inferno |gen - src| RGB visualization."""
    diff = np.abs(gen_u8.astype(np.float32) - src_u8.astype(np.float32)) / 255.0
    norm = np.clip(diff * float(gain), 0.0, 1.0)
    rgba = matplotlib.colormaps["inferno"](norm)
    rgb_u8 = (rgba[..., :3] * 255.0).round().astype(np.uint8)
    return Image.fromarray(rgb_u8, mode="RGB")


def make_gradcam_overlay(gray_u8: np.ndarray, cam_01: np.ndarray, alpha: float = 0.45) -> tuple[Image.Image, Image.Image]:
    """Blend a [0, 1] Grad-CAM map onto a grayscale X-ray using the Turbo colormap."""
    cam_resized = np.asarray(
        Image.fromarray((np.clip(cam_01, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L").resize(
            (gray_u8.shape[1], gray_u8.shape[0]), Image.BICUBIC
        ),
        dtype=np.float32,
    ) / 255.0
    heat_rgb = (matplotlib.colormaps["turbo"](cam_resized)[..., :3] * 255.0).astype(np.float32)
    base_rgb = np.stack([gray_u8.astype(np.float32)] * 3, axis=-1)
    # Weight opacity smoothly by activation strength so dark background stays clean
    weight = alpha * np.clip((cam_resized - 0.12) / 0.88, 0.0, 1.0)[..., None]
    blended = np.clip(base_rgb * (1.0 - weight) + heat_rgb * weight, 0.0, 255.0).astype(np.uint8)
    return (
        Image.fromarray(blended, mode="RGB"),
        Image.fromarray(heat_rgb.round().astype(np.uint8), mode="RGB"),
    )


def decode_uploaded_image(data_url_or_b64: str) -> Image.Image:
    payload = data_url_or_b64.split(",", 1)[1] if "," in data_url_or_b64 else data_url_or_b64
    raw = base64.b64decode(payload)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise ValueError("Uploaded image exceeds 10 MB limit.")
    im = Image.open(io.BytesIO(raw))
    im.load()
    return im.convert("L")


def filter2_gate_details(src_u8: np.ndarray, gen_u8: np.ndarray) -> dict[str, Any]:
    """Compute exact pure-physical Filter 2 metrics and individual pass/fail gate badges."""
    m = compute_pair_artifact_metrics(src_u8, gen_u8)
    phys_ok, passed, reason = evaluate_filter2_physical_only(m, **FILTER2_THRESHOLDS)
    t = FILTER2_THRESHOLDS
    gates = [
        {
            "key": "bg_diff",
            "label": "BG Ghosting",
            "value": round(m["bg_diff"], 3),
            "rule": f"<= {t['max_bg_diff']:.2f}",
            "ok": bool(m["bg_diff"] <= t["max_bg_diff"]),
        },
        {
            "key": "struct_ssim",
            "label": "Anatomy SSIM",
            "value": round(m["struct_ssim"], 4),
            "rule": f"[{t['min_ssim']:.2f}, {t['max_ssim']:.3f}]",
            "ok": bool(t["min_ssim"] <= m["struct_ssim"] <= t["max_ssim"]),
        },
        {
            "key": "delta_l1",
            "label": "Edit Delta L1",
            "value": round(m["delta_l1"], 4),
            "rule": f"[{t['min_delta_l1']:.3f}, {t['max_delta_l1']:.3f}]",
            "ok": bool(t["min_delta_l1"] <= m["delta_l1"] <= t["max_delta_l1"]),
        },
        {
            "key": "lap_ratio",
            "label": "Texture Lap Ratio",
            "value": round(m["lap_ratio"], 3),
            "rule": f"[{t['min_lap_ratio']:.2f}, {t['max_lap_ratio']:.2f}]",
            "ok": bool(t["min_lap_ratio"] <= m["lap_ratio"] <= t["max_lap_ratio"]),
        },
        {
            "key": "joint_focus_ratio",
            "label": "Joint Focus (JFR)",
            "value": round(m["joint_focus_ratio"], 2),
            "rule": f">= {t['min_joint_focus']:.2f}",
            "ok": bool(m["joint_focus_ratio"] >= t["min_joint_focus"]),
        },
    ]
    return {
        "passed": bool(passed),
        "reason": reason,
        "metrics": {k: round(float(v), 4) for k, v in m.items()},
        "gates": gates,
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class InferenceEngine:
    """Thread-safe GPU inference engine hosting all Hand OA models in memory."""

    def __init__(
        self,
        device: torch.device,
        diffusion_bundle: Path | None,
        verify_diff_sha: bool = False,
        load_exp1: bool = True,
    ) -> None:
        self.device = device
        self.lock = threading.Lock()
        self.diffusion_bundle = diffusion_bundle
        self.status_models: dict[str, dict[str, Any]] = {}

        t0 = time.perf_counter()
        self.data_cfg = load_yaml_config(
            resolve_project_path("configs/data_filtered_v2.yaml", PROJECT_ROOT)
        )
        self.cg_cfg = load_yaml_config(
            resolve_project_path("configs/cyclegan_v5_clean.yaml", PROJECT_ROOT)
        )
        self.gen_tf = build_generative_transform(image_size=224, in_channels=1, is_train=False)
        self.cls_tf = build_classifier_transform(image_size=224, is_train=False)

        # 1. CycleGAN v5_clean Epoch 75
        self.cg_model = None
        self.cg_epoch = None
        cg_ckpt = PROJECT_ROOT / "outputs/cyclegan_v5_clean/checkpoints/best_checkpoint.pt"
        if cg_ckpt.is_file():
            infer_cfg = merge_configs(
                self.cg_cfg, {"training": {"use_amp": device.type == "cuda"}}
            )
            self.cg_model = build_cyclegan_from_config(infer_cfg, device=device)
            self.cg_epoch = int(self.cg_model.load_checkpoint(cg_ckpt, load_optimizers=False))
            self.cg_model.eval_mode()
            self.status_models["cyclegan"] = {
                "loaded": True,
                "label": f"CycleGAN Ep {self.cg_epoch} (224x224, KL 0->3)",
                "resolution": "224x224",
                "val_kid": 0.01891,
            }
        else:
            self.status_models["cyclegan"] = {"loaded": False, "error": "Checkpoint missing"}

        # 2. Diffusion g128_a05 (Lucas's frozen 50k-step EMA U-Net)
        self.diff_editor = None
        self.diff_cfg = None
        self._diff_preprocess = None
        self._diff_to_uint8 = None
        if diffusion_bundle is not None and (diffusion_bundle / "checkpoint.pt").is_file():
            try:
                os.environ["HOA_DIFFUSION_BUNDLE"] = str(diffusion_bundle)
                src_dir = str(diffusion_bundle / "src")
                if src_dir not in sys.path:
                    sys.path.insert(0, src_dir)
                from hoagen.config import load_config as hoagen_load_config
                from hoagen.data import preprocess as hoagen_preprocess
                from hoagen.data import to_uint8 as hoagen_to_uint8
                from hoagen.generate import load_editor as hoagen_load_editor

                if verify_diff_sha:
                    got = _sha256_file(diffusion_bundle / "checkpoint.pt")
                    if got != DIFFUSION_CKPT_SHA256:
                        raise ValueError(f"Diffusion checkpoint SHA mismatch: {got[:12]}")

                self.diff_cfg = hoagen_load_config(diffusion_bundle / "config.yaml")
                default_settings = {
                    "strength": 0.30,
                    "guidance": 3.0,
                    "steps": 40,
                    "eta": 0.0,
                    "mask": "band_foreground",
                }
                self.diff_editor = hoagen_load_editor(
                    self.diff_cfg,
                    device,
                    default_settings,
                    manifest_sha256=DIFFUSION_MANIFEST_SHA256,
                )
                self._diff_preprocess = hoagen_preprocess
                self._diff_to_uint8 = hoagen_to_uint8
                self.status_models["diffusion"] = {
                    "loaded": True,
                    "label": "Diffusion g128_a05 EMA (128x128, KL 1-4)",
                    "resolution": "128x128",
                    "steps_trained": 50000,
                }
            except Exception as exc:  # noqa: BLE001
                self.status_models["diffusion"] = {"loaded": False, "error": str(exc)}
        else:
            self.status_models["diffusion"] = {"loaded": False, "error": "Bundle not found"}

        # 3. Exp. 5 Multi-Task DenseNet121 Ensemble (seeds 43, 44, 46; weights 3/7, 2/7, 2/7)
        self.exp5_members: list[tuple[int, float, torch.nn.Module]] = []
        eval_dir = PROJECT_ROOT / "outputs/evaluation_model5_v5_clean"
        for seed, w in ((43, 3.0 / 7.0), (44, 2.0 / 7.0), (46, 2.0 / 7.0)):
            p = eval_dir / f"model5_v5_clean_dn121_mt_seed{seed}.pt"
            if p.is_file():
                self.exp5_members.append((seed, w, self._load_dn121(p)))
        self.status_models["exp5"] = {
            "loaded": len(self.exp5_members) == 3,
            "label": "Exp. 5 DenseNet121 MT Ensemble (s43/44/46)",
            "active_seeds": [s for s, _, _ in self.exp5_members],
            "weights": [round(w, 4) for _, w, _ in self.exp5_members],
        }

        # 4. Exp. 1 Real-Only Multi-Task DenseNet121 Baseline (7 seeds 42-48, no OS)
        self.exp1_members: list[tuple[int, torch.nn.Module]] = []
        if load_exp1:
            e1_dir = PROJECT_ROOT / "outputs/evaluation_exp1_dn121_mt_no_os"
            for seed in range(42, 49):
                p = e1_dir / f"exp1_v5_clean_dn121_mt_no_os_seed{seed}.pt"
                if p.is_file():
                    self.exp1_members.append((seed, self._load_dn121(p)))
        self.status_models["exp1"] = {
            "loaded": len(self.exp1_members) > 0,
            "label": f"Exp. 1 Real-Only MT Baseline ({len(self.exp1_members)} seeds, no OS)",
            "seeds": [s for s, _ in self.exp1_members],
        }

        # 5. Curated anonymized locked-test presets (4 per KL grade = 20 total; zero patient IDs)
        self.presets_meta: list[dict[str, Any]] = []
        self.presets_paths: dict[str, Path] = {}
        self._build_presets()

        # 6. Pre-load verified paper benchmark tables from saved JSONs
        self.benchmark = self._load_benchmark_summary()
        self.startup_seconds = round(time.perf_counter() - t0, 2)

    def _load_dn121(self, ckpt_path: Path) -> torch.nn.Module:
        net = build_classifier(backbone="densenet121", num_classes=5, pretrained=False).to(
            self.device
        )
        state = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        net.load_state_dict(state)
        net.eval()
        return net

    def _build_presets(self) -> None:
        m_path = resolve_project_path(self.data_cfg["paths"]["manifest_path"], PROJECT_ROOT)
        if not m_path.is_file():
            return
        manifest, images_dir = load_manifest_from_config(self.data_cfg, PROJECT_ROOT, overwrite=False)
        test_df = manifest[manifest["split"] == "test"].copy()
        counter = 1
        # Pick 4 clean, diverse locked-test examples per KL grade (preferring DIP2, DIP3, DIP4, DIP5)
        for grade in range(5):
            sub_g = test_df[test_df["kl_grade"] == grade]
            picked_indices: list[Any] = []
            for jname in ("DIP2", "DIP3", "DIP4", "DIP5"):
                sj = sub_g[sub_g["joint"] == jname].sort_values("sample_id")
                if len(sj) > 0:
                    # Pick an offset row (clear centering in KL0)
                    pick_pos = min(10 if grade == 0 else len(sj) // 2, len(sj) - 1)
                    picked_indices.append(sj.index[pick_pos])
            # Fill to 4 if a rare grade lacks a joint
            if len(picked_indices) < 4:
                for ix in sub_g.sort_values("sample_id").index:
                    if ix not in picked_indices:
                        picked_indices.append(ix)
                    if len(picked_indices) == 4:
                        break
            for ix in picked_indices[:4]:
                row = test_df.loc[ix]
                img_path = images_dir / str(row["filename"])
                if not img_path.is_file():
                    continue
                pid = f"test_{counter:02d}"
                thumb = Image.open(img_path).convert("L").resize((96, 96), Image.BICUBIC)
                self.presets_paths[pid] = img_path
                self.presets_meta.append(
                    {
                        "id": pid,
                        "label": f"Test #{counter:02d}",
                        "joint": str(row["joint"]),
                        "true_kl": int(row["kl_grade"]),
                        "split": "locked_test",
                        "thumb": pil_to_data_url(thumb),
                    }
                )
                counter += 1

    def _load_benchmark_summary(self) -> dict[str, Any]:
        eval_dir = PROJECT_ROOT / "outputs/evaluation_model5_v5_clean"
        e1_sum_path = PROJECT_ROOT / "outputs/evaluation_exp1_dn121_mt_no_os/summary_7seed.json"
        f2_rep_path = PROJECT_ROOT / "outputs/cyclegan_v5_clean/synthetic_kl3/filter2_report.json"

        rows = [
            {
                "id": "exp1",
                "name": "Exp. 1: Real, multi-task, no OS",
                "track": "CycleGAN Track",
                "runs": "7 seeds (42-48)",
                "macro_f1": 0.631,
                "sd": "±0.016",
                "kl0": 0.909,
                "kl1": 0.358,
                "kl2": 0.724,
                "kl3": 0.532,
                "kl4": 0.632,
            },
            {
                "id": "exp2",
                "name": "Exp. 2: Real + balancing (OS)",
                "track": "Diffusion Track",
                "runs": "6 seeds (42-47)",
                "macro_f1": 0.630,
                "sd": "",
                "kl0": 0.906,
                "kl1": 0.317,
                "kl2": 0.723,
                "kl3": 0.553,
                "kl4": 0.653,
            },
            {
                "id": "exp3",
                "name": "Exp. 3: Exp. 2 + Diffusion (128px)",
                "track": "Diffusion Track",
                "runs": "6 seeds (42-47)",
                "macro_f1": 0.616,
                "sd": "",
                "kl0": 0.906,
                "kl1": 0.325,
                "kl2": 0.730,
                "kl3": 0.519,
                "kl4": 0.600,
            },
            {
                "id": "exp4",
                "name": "Exp. 4: Exp. 2 + 200 CycleGAN KL3",
                "track": "CycleGAN Track",
                "runs": "7 seeds (42-48)",
                "macro_f1": 0.626,
                "sd": "±0.008",
                "kl0": 0.906,
                "kl1": 0.294,
                "kl2": 0.728,
                "kl3": 0.535,
                "kl4": 0.666,
            },
            {
                "id": "exp5",
                "name": "Exp. 5: Exp. 4 ensemble (3-of-7)",
                "track": "CycleGAN Track",
                "runs": "Seeds 43, 44, 46",
                "macro_f1": 0.648,
                "sd": "Best",
                "kl0": 0.906,
                "kl1": 0.276,
                "kl2": 0.740,
                "kl3": 0.613,
                "kl4": 0.702,
                "highlight": True,
            },
            {
                "id": "abl_real",
                "name": "Ablation: MT real-only (+OS)",
                "track": "Ablation",
                "runs": "1 seed (42)",
                "macro_f1": 0.606,
                "sd": "",
                "kl0": 0.904,
                "kl1": 0.315,
                "kl2": 0.723,
                "kl3": 0.421,
                "kl4": 0.667,
            },
            {
                "id": "abl_cg",
                "name": "Ablation: MT + 200 CycleGAN (+OS)",
                "track": "Ablation",
                "runs": "1 seed (42)",
                "macro_f1": 0.636,
                "sd": "",
                "kl0": 0.906,
                "kl1": 0.295,
                "kl2": 0.726,
                "kl3": 0.557,
                "kl4": 0.694,
            },
            {
                "id": "pilot",
                "name": "Earlier single-task pilot (+OS+focal)",
                "track": "Reference",
                "runs": "1 seed (42)",
                "macro_f1": 0.600,
                "sd": "",
                "kl0": 0.910,
                "kl1": 0.342,
                "kl2": 0.743,
                "kl3": 0.407,
                "kl4": 0.596,
            },
        ]

        f2_report = json.loads(f2_rep_path.read_text()) if f2_rep_path.is_file() else {}
        ens_cm = None
        ens_path = eval_dir / "model5_v5_clean_dn121_mt_7seed_ensemble_metrics.json"
        if ens_path.is_file():
            ens_cm = json.loads(ens_path.read_text())["test_metrics"]["confusion_matrix"]
        return {
            "cohort": {
                "total_images": 12877,
                "total_patients": 3502,
                "test_images": 1897,
                "test_kl3": 30,
                "test_kl4": 26,
            },
            "table_iv": rows,
            "filter2": f2_report,
            "exp5_confusion_matrix": ens_cm,
            "has_e1_json": e1_sum_path.is_file(),
        }

    def resolve_input_image(self, body: dict[str, Any]) -> tuple[Image.Image, dict[str, Any]]:
        if body.get("image_b64"):
            img = decode_uploaded_image(str(body["image_b64"]))
            return img, {"source": "upload", "label": "Uploaded X-Ray", "joint": "Custom", "true_kl": None}
        pid = str(body.get("preset_id", "test_01"))
        if pid not in self.presets_paths:
            raise ValueError(f"Unknown preset_id '{pid}'.")
        meta = next(m for m in self.presets_meta if m["id"] == pid)
        img = Image.open(self.presets_paths[pid]).convert("L")
        return img, {
            "source": "preset",
            "id": pid,
            "label": meta["label"],
            "joint": meta["joint"],
            "true_kl": meta["true_kl"],
        }

    def _grade_exp5_pil(self, pil_gray: Image.Image) -> dict[str, Any]:
        if not self.exp5_members:
            return {"available": False}
        x = self.cls_tf(pil_gray).unsqueeze(0).to(self.device)
        ens = np.zeros(5, dtype=np.float64)
        per_seed = []
        with torch.inference_mode():
            for seed, w, net in self.exp5_members:
                p = torch.softmax(net(x), dim=1)[0].cpu().numpy()
                ens += w * p
                per_seed.append(
                    {
                        "seed": seed,
                        "weight": round(w, 4),
                        "pred_kl": int(np.argmax(p)),
                        "probs": [round(float(v), 4) for v in p],
                        "p_oa": round(float(p[3] + p[4]), 4),
                    }
                )
        raw_argmax = int(np.argmax(ens))
        pred = int(
            decode_predictions_from_probs(
                torch.from_numpy(ens[None, :]), hierarchical_oa=True
            ).item()
        )
        return {
            "available": True,
            "pred_kl": pred,
            "raw_argmax": raw_argmax,
            "promoted_hierarchical": bool(pred != raw_argmax),
            "probs": [round(float(v), 4) for v in ens],
            "p_oa": round(float(ens[3] + ens[4]), 4),
            "per_seed": per_seed,
        }

    def _grade_exp1_pil(self, pil_gray: Image.Image) -> dict[str, Any]:
        if not self.exp1_members:
            return {"available": False}
        x = self.cls_tf(pil_gray).unsqueeze(0).to(self.device)
        avg = np.zeros(5, dtype=np.float64)
        votes = []
        with torch.inference_mode():
            for seed, net in self.exp1_members:
                p = torch.softmax(net(x), dim=1)[0].cpu().numpy()
                avg += p / len(self.exp1_members)
                votes.append(int(np.argmax(p)))
        pred = int(np.argmax(avg))
        return {
            "available": True,
            "n_seeds": len(self.exp1_members),
            "pred_kl": pred,
            "probs": [round(float(v), 4) for v in avg],
            "p_oa": round(float(avg[3] + avg[4]), 4),
            "seed_votes": votes,
        }

    def _compute_gradcam_exp5(self, pil_gray: Image.Image, target_cls: int) -> np.ndarray:
        """Compute weighted Grad-CAM across the 3 active Exp. 5 DenseNet121 backbones."""
        x = self.cls_tf(pil_gray).unsqueeze(0).to(self.device)
        cams = []
        weights = []
        for _, w, net in self.exp5_members:
            net.zero_grad(set_to_none=True)
            with torch.enable_grad():
                feat = net.features(x)
                feat = F.relu(feat, inplace=False)
                feat.retain_grad()
                pooled = F.adaptive_avg_pool2d(feat, (1, 1)).flatten(1)
                logits = net.classifier(pooled)
                score = logits[0, target_cls]
                score.backward()
                grads = feat.grad  # (1, C, H, W)
                alpha = grads.mean(dim=(2, 3), keepdim=True)
                cam = F.relu((alpha * feat).sum(dim=1)[0]).detach().cpu().numpy()
            if cam.max() > 1e-8:
                cam = cam / cam.max()
            cams.append(cam)
            weights.append(w)
            net.zero_grad(set_to_none=True)
        agg = sum(wi * ci for wi, ci in zip(weights, cams))
        if agg.max() > 1e-8:
            agg = agg / agg.max()
        return agg

    def run_synthesize(self, body: dict[str, Any]) -> dict[str, Any]:
        pil_in, meta = self.resolve_input_image(body)
        target_grade = max(1, min(4, int(body.get("target_grade", 3))))
        source_grade = max(0, min(4, int(body.get("source_grade", meta["true_kl"] or 0))))
        strength = max(0.05, min(0.95, float(body.get("strength", 0.30))))
        guidance = max(0.0, min(10.0, float(body.get("guidance", 3.0))))
        steps = max(5, min(100, int(body.get("steps", 40))))
        seed = int(body.get("seed", 42)) % (2**31 - 1)
        diff_gain = max(1.0, min(12.0, float(body.get("diff_gain", 4.0))))
        mask_kind = str(body.get("mask", "band_foreground"))
        if mask_kind not in ("band_foreground", "band", "none"):
            mask_kind = "band_foreground"

        in_224_pil = pil_in.resize((224, 224), Image.BICUBIC)
        in_224_u8 = np.asarray(in_224_pil, dtype=np.uint8)

        with self.lock:
            # Grade input image
            t_g0 = time.perf_counter()
            grade_in = self._grade_exp5_pil(in_224_pil)
            cls_ms = (time.perf_counter() - t_g0) * 1000.0

            # CycleGAN KL 0 -> KL 3 -> KL 0 (224x224)
            cg_res: dict[str, Any] = {"available": False}
            if self.cg_model is not None:
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                x_cg = self.gen_tf(pil_in).unsqueeze(0)
                with torch.inference_mode():
                    fake_b = self.cg_model.translate(x_cg, direction="a2b")
                    rec_a = self.cg_model.translate(fake_b, direction="b2a")
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                cg_ms = (time.perf_counter() - t0) * 1000.0

                fake_pil = denormalize_to_uint8(fake_b[0])
                rec_pil = denormalize_to_uint8(rec_a[0])
                fake_u8 = np.asarray(fake_pil, dtype=np.uint8)
                rec_u8 = np.asarray(rec_pil, dtype=np.uint8)
                cycle_l1 = float(np.abs(rec_u8.astype(np.float32) - in_224_u8.astype(np.float32)).mean() / 255.0)
                f2 = filter2_gate_details(in_224_u8, fake_u8)
                diff_hm = make_diff_heatmap_u8(in_224_u8, fake_u8, gain=diff_gain)
                grade_cg = self._grade_exp5_pil(fake_pil)

                cg_res = {
                    "available": True,
                    "epoch": self.cg_epoch,
                    "resolution": [224, 224],
                    "latency_ms": round(cg_ms, 1),
                    "image": pil_to_data_url(fake_pil),
                    "rec_image": pil_to_data_url(rec_pil),
                    "diff_heatmap": pil_to_data_url(diff_hm),
                    "cycle_l1": round(cycle_l1, 4),
                    "filter2": f2,
                    "grading": grade_cg,
                }

            # Diffusion g128_a05 KL source -> KL target (128x128 SDEdit)
            diff_res: dict[str, Any] = {"available": False}
            if self.diff_editor is not None:
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                raw_u8 = np.asarray(pil_in, dtype=np.uint8)
                pixels, lo, hi = self._diff_preprocess(raw_u8, self.diff_cfg)
                src_t = torch.from_numpy(pixels)[None, None]
                self.diff_editor.settings = {
                    "strength": strength,
                    "guidance": guidance,
                    "steps": steps,
                    "eta": 0.0,
                    "mask": mask_kind,
                }
                with torch.inference_mode():
                    out_t = self.diff_editor(
                        src_t,
                        torch.tensor([source_grade]),
                        torch.tensor([target_grade]),
                        [seed],
                    )[0, 0]
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                diff_ms = (time.perf_counter() - t0) * 1000.0

                src_128_u8 = self._diff_to_uint8(src_t[0, 0], lo, hi)
                out_128_u8 = self._diff_to_uint8(out_t, lo, hi)
                out_128_pil = Image.fromarray(out_128_u8, mode="L")
                diff_hm_128 = make_diff_heatmap_u8(src_128_u8, out_128_u8, gain=diff_gain)
                # Compute comparable physical metrics at native 128x128
                phys_128 = filter2_gate_details(src_128_u8, out_128_u8)
                grade_diff = self._grade_exp5_pil(out_128_pil)

                diff_res = {
                    "available": True,
                    "resolution": [128, 128],
                    "latency_ms": round(diff_ms, 1),
                    "source_128": gray_u8_to_data_url(src_128_u8),
                    "image": pil_to_data_url(out_128_pil),
                    "diff_heatmap": pil_to_data_url(diff_hm_128),
                    "settings": {
                        "source_grade": source_grade,
                        "target_grade": target_grade,
                        "strength": strength,
                        "guidance": guidance,
                        "steps": steps,
                        "eta": 0.0,
                        "mask": mask_kind,
                        "seed": seed,
                    },
                    "filter2": phys_128,
                    "grading": grade_diff,
                }

        return {
            "meta": meta,
            "device": str(self.device),
            "diff_gain": diff_gain,
            "input": {
                "image": gray_u8_to_data_url(in_224_u8),
                "orig_size": list(pil_in.size),
                "grading": grade_in,
                "grading_ms": round(cls_ms, 1),
            },
            "cyclegan": cg_res,
            "diffusion": diff_res,
            "provenance": {
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "note": "Research simulation only. Requested grade is a model condition, not a clinical diagnosis.",
                "cyclegan_epoch": self.cg_epoch,
                "diffusion_generator": "g128_a05_50k_ema",
                "diffusion_checkpoint_sha256": DIFFUSION_CKPT_SHA256[:16] + "...",
            },
        }

    def run_trajectory(self, body: dict[str, Any]) -> dict[str, Any]:
        """Run Diffusion simultaneously for target grades KL 1, 2, 3, and 4 in one GPU batch."""
        if self.diff_editor is None:
            raise RuntimeError("Diffusion model is not loaded.")
        pil_in, meta = self.resolve_input_image(body)
        source_grade = max(0, min(4, int(body.get("source_grade", meta["true_kl"] or 0))))
        strength = max(0.05, min(0.95, float(body.get("strength", 0.30))))
        guidance = max(0.0, min(10.0, float(body.get("guidance", 3.0))))
        steps = max(5, min(100, int(body.get("steps", 40))))
        seed = int(body.get("seed", 42)) % (2**31 - 1)
        diff_gain = max(1.0, min(12.0, float(body.get("diff_gain", 4.0))))
        mask_kind = str(body.get("mask", "band_foreground"))
        if mask_kind not in ("band_foreground", "band", "none"):
            mask_kind = "band_foreground"

        targets = [1, 2, 3, 4]
        with self.lock:
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            raw_u8 = np.asarray(pil_in, dtype=np.uint8)
            pixels, lo, hi = self._diff_preprocess(raw_u8, self.diff_cfg)
            src_single = torch.from_numpy(pixels)[None, None]
            src_batch = src_single.repeat(len(targets), 1, 1, 1)
            self.diff_editor.settings = {
                "strength": strength,
                "guidance": guidance,
                "steps": steps,
                "eta": 0.0,
                "mask": mask_kind,
            }
            with torch.inference_mode():
                out_batch = self.diff_editor(
                    src_batch,
                    torch.tensor([source_grade] * len(targets)),
                    torch.tensor(targets),
                    [seed] * len(targets),
                )
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            total_ms = (time.perf_counter() - t0) * 1000.0

            src_128_u8 = self._diff_to_uint8(src_single[0, 0], lo, hi)
            src_grade_res = self._grade_exp5_pil(Image.fromarray(src_128_u8, mode="L"))
            items = []
            for idx, tg in enumerate(targets):
                out_u8 = self._diff_to_uint8(out_batch[idx, 0], lo, hi)
                out_pil = Image.fromarray(out_u8, mode="L")
                hm = make_diff_heatmap_u8(src_128_u8, out_u8, gain=diff_gain)
                m = compute_pair_artifact_metrics(src_128_u8, out_u8)
                gr = self._grade_exp5_pil(out_pil)
                items.append(
                    {
                        "target_grade": tg,
                        "image": pil_to_data_url(out_pil),
                        "diff_heatmap": pil_to_data_url(hm),
                        "ssim": round(float(m["struct_ssim"]), 4),
                        "delta_l1": round(float(m["delta_l1"]), 4),
                        "grading": gr,
                    }
                )
        return {
            "meta": meta,
            "latency_ms": round(total_ms, 1),
            "source_128": gray_u8_to_data_url(src_128_u8),
            "source_grading": src_grade_res,
            "items": items,
        }

    def run_grade(self, body: dict[str, Any]) -> dict[str, Any]:
        """Run Exp. 5 ensemble + Exp. 1 7-seed baseline + live DenseNet121 Grad-CAM."""
        pil_in, meta = self.resolve_input_image(body)
        in_224_pil = pil_in.resize((224, 224), Image.BICUBIC)
        in_224_u8 = np.asarray(in_224_pil, dtype=np.uint8)
        cam_req = body.get("gradcam_class", "auto")

        with self.lock:
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            exp5_res = self._grade_exp5_pil(in_224_pil)
            exp1_res = self._grade_exp1_pil(in_224_pil)

            cam_cls = (
                int(exp5_res["pred_kl"])
                if cam_req == "auto" or cam_req is None
                else max(0, min(4, int(cam_req)))
            )
            cam_overlay_url = None
            cam_raw_url = None
            if self.exp5_members:
                cam_01 = self._compute_gradcam_exp5(in_224_pil, cam_cls)
                ov_pil, raw_pil = make_gradcam_overlay(in_224_u8, cam_01, alpha=0.52)
                cam_overlay_url = pil_to_data_url(ov_pil)
                cam_raw_url = pil_to_data_url(raw_pil)

            if self.device.type == "cuda":
                torch.cuda.synchronize()
            total_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "meta": meta,
            "latency_ms": round(total_ms, 1),
            "input_image": gray_u8_to_data_url(in_224_u8),
            "exp5": exp5_res,
            "exp1": exp1_res,
            "gradcam": {
                "target_class": cam_cls,
                "overlay": cam_overlay_url,
                "heatmap": cam_raw_url,
            },
        }


def make_handler(engine: InferenceEngine, auth_token: str | None):
    index_bytes = (STATIC_DIR / "index.html").read_bytes()

    class DemoHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stdout.write(f"[{time.strftime('%H:%M:%S')}] {self.address_string()} - {fmt % args}\n")
            sys.stdout.flush()

        def _send_bytes(self, data: bytes, ctype: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _send_json(self, obj: Any, status: int = 200) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self._send_bytes(raw, "application/json; charset=utf-8", status=status)

        def _check_auth(self, parsed) -> bool:
            if not auth_token:
                return True
            hdr = self.headers.get("X-Demo-Token", "")
            qs_tok = parse_qs(parsed.query).get("token", [""])[0]
            if secrets.compare_digest(hdr, auth_token) or secrets.compare_digest(qs_tok, auth_token):
                return True
            self._send_json({"error": "Unauthorized. Pass ?token=... or X-Demo-Token header."}, status=401)
            return False

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                if not self._check_auth(parsed):
                    return
                # Re-read in case edited while developing
                data = (STATIC_DIR / "index.html").read_bytes() if (STATIC_DIR / "index.html").is_file() else index_bytes
                self._send_bytes(data, "text/html; charset=utf-8")
                return
            if parsed.path == "/api/health":
                self._send_json({"ok": True, "device": str(engine.device)})
                return
            if not self._check_auth(parsed):
                return
            if parsed.path == "/api/status":
                gpu_name = (
                    torch.cuda.get_device_name(0) if engine.device.type == "cuda" else "CPU mode"
                )
                vram_total = (
                    round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1)
                    if engine.device.type == "cuda"
                    else 0.0
                )
                vram_alloc = (
                    round(torch.cuda.memory_allocated(0) / (1024**2), 1)
                    if engine.device.type == "cuda"
                    else 0.0
                )
                self._send_json(
                    {
                        "hostname": socket.gethostname(),
                        "job_id": os.environ.get("JOB_ID") or "local",
                        "python": sys.version.split()[0],
                        "torch": torch.__version__,
                        "device": str(engine.device),
                        "gpu_name": gpu_name,
                        "vram_total_gb": vram_total,
                        "vram_allocated_mb": vram_alloc,
                        "startup_seconds": engine.startup_seconds,
                        "models": engine.status_models,
                        "benchmark": engine.benchmark,
                        "filter2_thresholds": FILTER2_THRESHOLDS,
                    }
                )
                return
            if parsed.path == "/api/presets":
                self._send_json({"presets": engine.presets_meta})
                return
            self._send_json({"error": f"Not found: {parsed.path}"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if not self._check_auth(parsed):
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > MAX_UPLOAD_BYTES + 4096:
                    self._send_json({"error": "Invalid or oversized request body."}, status=400)
                    return
                raw = self.rfile.read(length)
                body = json.loads(raw.decode("utf-8"))
                if parsed.path == "/api/synthesize":
                    self._send_json(engine.run_synthesize(body))
                elif parsed.path == "/api/trajectory":
                    self._send_json(engine.run_trajectory(body))
                elif parsed.path == "/api/grade":
                    self._send_json(engine.run_grade(body))
                else:
                    self._send_json({"error": f"Unknown endpoint: {parsed.path}"}, status=404)
            except Exception as exc:  # noqa: BLE001
                self._send_json({"error": str(exc)}, status=400)

    return DemoHandler


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Hand OA Progression Synthesis Live GPU Demo Server")
    p.add_argument("--host", default="127.0.0.1", help="Bind address (use 0.0.0.0 on a remote GPU node for SSH tunnel).")
    p.add_argument("--port", type=int, default=8765, help="HTTP port (default: 8765).")
    p.add_argument(
        "--diffusion-bundle",
        type=Path,
        default=Path(os.environ["HOA_DIFFUSION_BUNDLE"]) if os.environ.get("HOA_DIFFUSION_BUNDLE") else DEFAULT_DIFFUSION_BUNDLE,
        help="Path to diffusion_128_g128_a05 checkpoint directory.",
    )
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="Execution device.")
    p.add_argument("--verify-sha", action="store_true", help="Verify Diffusion checkpoint SHA-256 at startup.")
    p.add_argument("--no-exp1", action="store_true", help="Skip loading 7-seed Exp. 1 baseline to save ~200 MB VRAM.")
    p.add_argument("--token", default=None, help="Optional access token (or pass 'auto' to generate one).")
    p.add_argument(
        "--allow-login-node",
        action="store_true",
        help="Bypass warning when running without JOB_ID (for quick laptop CPU tests only).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    host_short = socket.gethostname().split(".")[0]
    if host_short.startswith("scc") and not os.environ.get("JOB_ID") and not args.allow_login_node:
        raise RuntimeError(
            "Refusing to run GPU/model server on a cluster login node without JOB_ID. "
            "Launch inside an interactive GPU job or pass --allow-login-node for CPU testing."
        )

    token = secrets.token_urlsafe(12) if args.token == "auto" else args.token

    print("=" * 72)
    print("Hand OA Progression Synthesis Live Demo Server")
    print(f"Host: {socket.gethostname()} | JOB_ID: {os.environ.get('JOB_ID', 'none')} | Device: {device}")
    print("Loading models into memory...")
    engine = InferenceEngine(
        device=device,
        diffusion_bundle=args.diffusion_bundle,
        verify_diff_sha=args.verify_sha,
        load_exp1=not args.no_exp1,
    )
    print(f"Loaded in {engine.startup_seconds:.2f}s:")
    for k, v in engine.status_models.items():
        print(f"  - {k:10s}: loaded={v.get('loaded')} | {v.get('label') or v.get('error')}")
    if device.type == "cuda":
        print(
            f"GPU: {torch.cuda.get_device_name(0)} | "
            f"Allocated VRAM: {torch.cuda.memory_allocated(0) / (1024**2):.1f} MB"
        )
    print(f"Anonymized test presets ready: {len(engine.presets_meta)}")

    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine, token))
    fqdn = socket.getfqdn()
    url_suffix = f"/?token={token}" if token else "/"
    print("-" * 72)
    print(f"Server listening on http://{args.host}:{args.port}{url_suffix}")
    print("On your LOCAL laptop, run this SSH tunnel command:")
    print(f"  ssh -N -L {args.port}:{fqdn}:{args.port} {os.environ.get('USER', '<USER>')}@<cluster-host>")
    print(f"Then open in your browser: http://localhost:{args.port}{url_suffix}")
    print("=" * 72)
    sys.stdout.flush()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down demo server...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
