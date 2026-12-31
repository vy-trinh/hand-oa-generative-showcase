# Technical Report: Diffusion and CycleGAN Synthesis of Severe Hand Osteoarthritis Radiographs for Imbalanced KL Grading

> **Public Showcase Edition:** This is a text- and aggregate-table-only technical summary. All clinical radiograph figures, institutional identifiers, author emails, and restricted dataset references have been omitted in accordance with [PRIVACY_AND_DATA_POLICY.md](../PRIVACY_AND_DATA_POLICY.md).

## Abstract

Severe hand osteoarthritis (`KL 3–4`) is heavily underrepresented in radiographic datasets, making automated Kellgren–Lawrence (KL) grading difficult on clinically critical grades. This study evaluates whether synthetic radiograph generation (**Conditional Diffusion SDEdit** at `128 × 128` and **CycleGAN** at `224 × 224`) improves downstream multi-task `DenseNet121` classification on `12,877` distal interphalangeal (`DIP2–DIP5`) joint radiographs from `3,502` patients under a strict patient-level split (`n = 1,897` holdout test joints, `526` patients). Automated physical quality screening replaced unavailable specialist review. While the CycleGAN ensemble (`Exp. 5`) achieved `0.648` macro-F1 (`KL3 = 0.613`, `KL4 = 0.702`), balanced real-only ensembles in a matched 7-seed follow-up reached `0.6531–0.6555` macro-F1, and diffusion augmentation showed no statistically clear gain over balanced real-only training (paired 95% difference interval `[−0.0432, 0.0070]`). Independent evaluation and qualified clinical review remain necessary.

---

## 1. Data Audit & Quality Filtering (`Filter 1`)

The de-identified baseline cohort covers `3,590` hands (`3,588` participants; mean age 61 years, mean BMI 28.5), focusing on `DIP2–DIP5` joints where severe OA is most prevalent (`5.4%` `KL 3–4` vs. `1.5%` PIP and `0.4%` MCP).

Auditing spreadsheet grades against available `180 × 180` joint crops revealed uneven missingness: **64% of `KL 3`** and **20% of `KL 2`** joints lacked image files (vs. `1–3%` for other grades).

| KL Grade | Graded | Image Available | After Filter 1 |
| --- | ---: | ---: | ---: |
| 0 | 8,575 | 8,487 | 8,313 |
| 1 | 1,821 | 1,774 | 1,714 |
| 2 | 3,165 | 2,545 (−20%) | 2,474 |
| 3 | 597 | 215 (−64%) | 207 |
| 4 | 176 | 171 | 169 |
| **Total** | **14,334** | **13,192** | **12,877** |

**Filter 1** removes dark, blank, or streaked crops without discarding legitimate severe joints (which naturally exhibit widened bone, darker exposure, or tilt): contrast-normalized Laplacian variance ≥ `95.0` on bone pixels, mean brightness ≥ `24.0`, foreground fraction ≥ `0.55`, bone area `0.16–0.96`, aspect ratio `0.25–1.35`, and tilt ≤ `45°`. It removed `315` crops (`2.4%`) while retaining `207/215` `KL 3` and `169/171` `KL 4` joints.

### Patient-Level Split (Fixed Seed `42`)

| Split | Patients | KL 0 | KL 1 | KL 2 | KL 3 | KL 4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Training (`76.5%`) | 2,678 | 6,401 | 1,289 | 1,895 | 158 | 129 |
| Validation (`8.5%`) | 298 | 708 | 156 | 211 | 19 | 14 |
| Test (`15.0%`) | 526 | 1,204 | 269 | 368 | 30 | 26 |

Patients are strictly disjoint within this split. Because `421` of `526` test participants appeared in earlier development splits, test evaluations represent **exploratory evidence** rather than independent confirmation.

---

## 2. Methodology

### 2.1 Diffusion Model (`128 × 128`, SDEdit)
- **Architecture:** Grade-conditioned U-Net (channels `32/64/128/256`, 2 residual blocks/level, GroupNorm + SiLU, single-head self-attention at `16 × 16`, 128-d KL embeddings, 15% label dropout for classifier-free guidance).
- **Training:** `1,000` forward timesteps (linear β = `0.0001` to `0.02`), MSE noise prediction, AdamW (`lr = 2e-4`, batch `32`, `50,000` optimizer updates, `61.8 min` on 1× NVIDIA L40S).
- **Editing (SDEdit):** Selected on validation data — noise strength `0.30`, guidance scale `3.0`, `40` DDIM steps (`η = 0`), joint-region mask. Screened with four automated checks (unchanged background outside edit region, joint displacement ≤ `1 px`, higher similarity to source than other train crops, acceptable sharpness ratio).

### 2.2 CycleGAN (`224 × 224`, Unpaired `KL 0 → KL 3`)
- **Architecture:** ResNet-9 generators and `70 × 70` PatchGAN discriminators trained with LSGAN + cycle-consistency (`λ_cyc = 10.0`) + identity (`λ_id = 0.5`) losses.
- **Training:** Adam (`lr = 2e-4`, global batch `16` across 2× NVIDIA L40S DDP), early-stopped at Epoch `115`; **Epoch `75`** selected by lowest validation KID (`0.0189`, `~90 min`). Generated `2,500` `KL 3` candidates from training `KL 0` joints (`~33 s`).

### 2.3 Automated Physical Screening (`Filter 2`, Zero AI Oracle)
Applied to the `2,500` CycleGAN candidates (limits tuned on training data only):
1. Background change outside joint ≤ `1.50`
2. Structural similarity (`SSIM`) in `[0.80, 0.955]` (rejects near-copies and distorted anatomy)
3. Mean edit magnitude (`ΔL1`) in `[0.035, 0.195]`
4. Texture sharpness ratio in `[0.58, 2.55]` (catches checkerboard artifacts)
5. Joint-focus ratio (`JFR`) ≥ `0.75`

**Outcome:** `1,090 / 2,500` (`43.6%`, `846` patients) passed all five checks. Rejections were primarily off-joint edits (`19.0%`), texture/checkerboard artifacts (`14.6%`), anatomy distortion or near-copies (`11.6%`), out-of-range edit size (`6.4%`), and background drift (`4.7%`). Top `200` images (max 2/patient; `193` patients; `48` DIP2, `60` DIP3, `68` DIP4, `24` DIP5) achieved mean `SSIM = 0.918 ± 0.028` and mean `JFR = 1.92 ± 0.71`.

### 2.4 Multi-Task Downstream Classifier (`DenseNet121`)
- **Joint objective:** `L_cls = L_focal + 0.12 L_ord + 0.35 L_OARSI + 0.45 L_OA + 0.55 L_3v4` (focal `γ = 2.0`, rare-grade weights `1.8` for `KL 3`, `2.1` for `KL 4`).
- **Optimization:** AdamW (`lr = 8e-5`, weight decay `0.01`, cosine schedule), stochastic depth `0.1`, EMA `0.996`, batch size `32`, max `45` epochs, patience `18`.
- **Oversampling & augmentation:** Real `KL 3` / `KL 4` repeated `5×` / `9×`; CycleGAN synthetics repeated `2×`; diffusion pool adds `158` `KL 3` + `129` `KL 4` once each (auxiliary labels masked for added rows).

---

## 3. Results

### 3.1 Synthetic Image Quality (Validation Set)

Computed on `708` unfiltered validation outputs against `19` real `KL 3` validation references (small reference count makes FID high-variance).

| Model | FID ↓ | KID ↓ | SSIM to Source ↑ |
| --- | ---: | ---: | ---: |
| Diffusion (`128 × 128`, upsampled to `224 × 224`) | **142.55** | **0.0169** | 0.869 |
| CycleGAN (`224 × 224`, round-trip `cycle-SSIM = 0.943`) | 154.33 | 0.0189 | **0.914** |

### 3.2 Original Classification Results (`1,897` Test Joints)

| Experiment | Macro-F1 | KL 0 | KL 1 | KL 2 | KL 3 | KL 4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Exp. 1: Real, multi-task, no OS (7 seeds `42–48`) | 0.631 | **0.909** | **0.358** | 0.724 | 0.532 | 0.632 |
| Exp. 2: Real + balancing (6 seeds `42–47`) | 0.630 | 0.906 | 0.317 | 0.723 | 0.553 | 0.653 |
| Exp. 3: Exp. 2 + diffusion (6 seeds `42–47`) | 0.616 | 0.906 | 0.325 | 0.730 | 0.519 | 0.600 |
| Exp. 4: Exp. 2 + CycleGAN (7 seeds `42–48`) | 0.626 | 0.906 | 0.294 | 0.728 | 0.535 | 0.666 |
| **Exp. 5: Exp. 4 ensemble** (seeds `43, 44, 46`; `3/7, 2/7, 2/7`) | **0.648** | 0.906 | 0.276 | **0.740** | **0.613** | **0.702** |
| Ablation: MT real-only (+OS, seed `42`) | 0.606 | 0.904 | 0.315 | 0.723 | 0.421 | 0.667 |
| Ablation: MT + CycleGAN (+OS, seed `42`) | 0.636 | 0.906 | 0.295 | 0.726 | 0.557 | 0.694 |

*Note:* Exp. 5 achieved `92.9%` severe-OA sensitivity and confused `5/26` `KL 4` joints as `KL 3` (vs. `15/26` in a `VGG19` reimplementation baseline, `p < 0.001` overall accuracy). Severe-grade gains traded off against `KL 1` F1 (`0.358 → 0.276`).

### 3.3 Matched Diffusion Follow-up (7 Seeds `42–48`, Macro-F1)

| Training Data | Single Mean ± SD | Equal Ensemble | Weighted Ensemble |
| --- | ---: | ---: | ---: |
| Balanced real | 0.6288 ± 0.0170 | 0.6531 | 0.6555 |
| +287 diffusion edits | 0.6136 ± 0.0194 | 0.6246 | 0.6183 |
| +287 real copies | 0.6114 ± 0.0170 | 0.6249 | 0.6436 |
| +287 copies via 128px | 0.6252 ± 0.0272 | 0.6522 | 0.6639 |

Across 9 planned participant-bootstrap contrasts (`10,000` resamples, max-T simultaneous adjustment), **none excluded zero**. The diffusion vs. balanced real-only difference was `−0.0151` (`95% CI [−0.0432, 0.0070]`) for single models, `−0.0285` (`[−0.0632, 0.0017]`) for equal ensembles, and `−0.0373` (`[−0.0915, 0.0088]`) for weighted ensembles.

---

## 4. Key Limitations & Conclusions

1. **No setup met all three prespecified success criteria simultaneously** (higher `KL 3–4` F1, preserved `KL 0–2` F1, and higher overall accuracy). Overall accuracy remained flat vs. `DenseNet121` baselines (`~79.5–80.3%`).
2. **Unresolved CycleGAN isolation:** Balanced real-only ensembles (`0.6531–0.6555` macro-F1) scored descriptively comparable to or higher than the original CycleGAN ensemble (`0.648`); matched CycleGAN ensemble controls remain future work.
3. **Small severe-grade test support & missingness:** Only `30` `KL 3` and `26` `KL 4` test joints amplify F1 variance (`±0.04–0.06` per 1–2 predictions).
4. **No longitudinal pairs or clinician review:** Synthetic images simulate cross-sectional severity rather than individual disease progression, and automated physical checks do not replace expert radiographic evaluation.
