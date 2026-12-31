# Generative AI for Hand Osteoarthritis Progression Simulation (Code Showcase)

> **Public Code Showcase Notice:** This repository contains **source code, model architectures, frozen hyperparameters, unit tests, and aggregate-only evaluation metrics** from a graduate research project on generative data augmentation for radiographic hand osteoarthritis (OA). In strict compliance with clinical Data Use Agreements (DUA), **no raw or sample X-ray images, patient identifiers, participant-level manifests, trained model weights, or internal cluster scripts are included.** See [PRIVACY_AND_DATA_POLICY.md](PRIVACY_AND_DATA_POLICY.md) for full details.

## Overview

Severe hand osteoarthritis (`KL 3` and `KL 4`) represents only ~2.5% of finger-joint radiographs in typical clinical cohorts, severely limiting supervised classifier recall on rare grades. This project investigates whether **synthetic radiograph generation** (**CycleGAN** and **Conditional Diffusion**) can simulate disease progression (`KL 0 → KL 3`) and improve downstream multi-task severity grading under a strict **patient-level anti-leakage protocol**.

### Key Technical Highlights

- **Patient-Isolated Data Pipeline (`Filter 1 v2`):** Curated `12,877` clean `DIP2–DIP5` finger-joint radiographs across `3,502` unique patients, split strictly by patient (`76.5%` train / `8.5%` val / `15.0%` holdout test; `1,897` test joints from `526` patients, support `[1204, 269, 368, 30, 26]`). Runtime guards raise `ValueError` if any generator/dataset script tries to read `split="test"`.
- **Native-Resolution CycleGAN (`224 × 224`, 2× NVIDIA L40S DDP):** ResNet-9 generator with PatchGAN discriminator (`v5_clean`), early-stopped at Epoch 115 (best **Epoch 75**: `val_kid = 0.01891`, `val_fid = 154.33`, `val_cycle_ssim = 0.9430`, `val_struct_ssim = 0.9138`).
- **Pure Physical Quality Filtering (`Filter 2`, Zero AI / Oracle Feedback):** Screened `2,500` generated `KL 0 → KL 3` training candidates using five objective physical/structural checks (background drift, SSIM band, L1 delta, joint-space narrowing / sharpness proxies) → `1,090` passed → **top `200` selected** (`193` unique patients, mean `SSIM = 0.9175`, mean `JFR = 1.92 ± 0.71`).
- **Downstream Multi-Task Evaluation (`DenseNet121`):** Trained across 7 random seeds (`42–48`) with auxiliary radiographic feature supervision and validation-selected ensemble weighting — comparing CycleGAN augmentation against real-only baselines and companion Diffusion SDEdit experiments (`128 × 128`).
- **Interactive Demo Workstation (`cyclegan/demo/`):** Zero-framework Python HTTP server (`ThreadingHTTPServer`) + HTML/JS UI supporting side-by-side synthesis inspection, Grad-CAM visualization, and benchmark comparisons.
- **Automated Verification:** Unit test suites verifying patient-level split isolation, zero leakage guards, metric computation, and synthetic filtering logic.

---

## Aggregate Results Summary

All values below are **aggregate metrics** on the holdout split (`n = 1,897` joints, `526` patients). No participant-level predictions are stored in this repository.

### 1. CycleGAN Augmentation Track (`v5_clean`, Multi-Task `DenseNet121`, 7 Seeds)

| Experiment | Description | Macro-F1 | KL 0 | KL 1 | KL 2 | KL 3 | KL 4 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Exp. 1** | Real only, no oversampling (7 seeds `42–48`) | `0.631 ± 0.016` | **`0.909`** | **`0.358`** | `0.724` | `0.532 ± 0.049` | `0.632 ± 0.035` |
| **Exp. 4** | Real + OS + 200 CycleGAN KL3 (7 seeds `42–48`) | `0.626 ± 0.008` | `0.906` | `0.294` | `0.728` | `0.535 ± 0.054` | `0.666 ± 0.029` |
| **Exp. 5** | Validation-weighted ensemble (seeds `43, 44, 46`; `3/7, 2/7, 2/7`) | **`0.648`** | `0.906` | `0.276` | **`0.740`** | **`0.613`** | **`0.702`** |
| Ablation | Multi-task real-only (+OS, seed `42`) | `0.606` | `0.904` | `0.315` | `0.723` | `0.421` | `0.667` |
| Ablation | Multi-task + 200 CycleGAN (+OS, seed `42`) | `0.636` | `0.906` | `0.295` | `0.726` | `0.557` | `0.694` |

### 2. Companion Diffusion Track & Matched Controls

In the companion 6-seed comparison (`42–47`), balanced real-only training achieved **`0.6302 ± 0.0181`** macro-F1 versus **`0.6158 ± 0.0202`** with selected `128px` diffusion edits (paired 95% confidence intervals included zero). Follow-up 7-seed matched controls confirmed no statistically clear improvement from the fixed diffusion pool over balanced real-only or copy controls. Full aggregate tables are in [results/diffusion_test_table.md](results/diffusion_test_table.md) and [results/matched_controls/PUBLIC_TABLES.md](results/matched_controls/PUBLIC_TABLES.md).

> **Scientific Integrity & Limitation Note:** Because the holdout test participants were exposed during earlier exploratory iterations, these findings should be interpreted as **exploratory research benchmarks**, not independent clinical confirmation. Synthesized radiographs simulate cross-sectional severity conditions and are **not** intended for clinical diagnosis or prognosis.

---

## Repository Structure

```text
hand-oa-generative-showcase/
├── README.md                          # Project overview, highlights & aggregate results
├── PRIVACY_AND_DATA_POLICY.md         # Explicit data-handling & DUA compliance statement
├── docs/
│   ├── ARCHITECTURE.md                # End-to-end pipeline diagram & design decisions
│   └── TECHNICAL_REPORT.md            # Clean, image-free research write-up & tables
├── cyclegan/                          # Primary CycleGAN + Multi-Task DenseNet121 track
│   ├── configs/                       # Frozen YAML experiment & split configurations
│   ├── src/hand_oa/                   # Shared utilities: data loading, Filter 1, splits, metrics
│   ├── cyclegan/
│   │   ├── models/                    # ResNet-9 generator, PatchGAN discriminator
│   │   ├── engine/                    # DDP trainer & synthetic image generator
│   │   ├── scripts/                   # Split prep, training, checkpoint selection, Filter 2
│   │   └── notebooks/
│   │       └── 01_cyclegan_workflow.ipynb  # Clean code notebook (all outputs & images stripped)
│   ├── evaluation/                    # Multi-task DenseNet121 trainer, calibration, ensemble eval
│   ├── demo/                          # Zero-dependency web demo server & UI
│   └── tests/                         # Anti-leakage assertions & smoke tests
├── diffusion/                         # Companion Conditional Diffusion track
│   ├── src/hoagen/                    # Generator, localized edits, pooling & export logic
│   └── tests/                         # Unit tests (cluster-specific accounting excluded)
└── results/                           # Aggregate-only tables & CSVs (zero patient-level data)
    ├── README.md
    ├── diffusion_test_table.md
    └── matched_controls/
```

---

## Running Unit Tests (No Dataset or GPU Required)

The pipeline logic can be validated offline without access to the restricted radiograph dataset:

```bash
cd cyclegan
pip install -e ".[dev]"
pytest -q
```

*(Training and inference require authorized access to a de-identified clinical radiograph dataset organized per `cyclegan/configs/data_filtered_v2.yaml`.)*

---

## Tech Stack

`Python 3.11+` · `PyTorch (DDP)` · `TorchVision` · `DenseNet121` · `CycleGAN` · `Conditional Diffusion (SDEdit)` · `Grad-CAM` · `scikit-learn` · `NumPy / SciPy / Pandas` · `PyYAML` · `pytest` · `HPC / Multi-GPU Linux`

## License

Released under the [MIT License](LICENSE). Note that this license covers the **code and aggregate documentation only**; no restricted clinical datasets or trained model weights are distributed.
