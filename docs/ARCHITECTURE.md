# Pipeline Architecture

```mermaid
flowchart LR
    A["Restricted Clinical Dataset (Local / HPC Only)"] --> B["Filter 1 v2 (Image Quality & Deduplication)"]
    B --> C["Patient-Level Split (76.5% / 8.5% / 15.0%)"]
    C -->|"Train (KL 0 & KL 3)"| D["CycleGAN (224x224, ResNet-9 + PatchGAN, 2x L40S DDP)"]
    C -->|"Train"| E["Companion Diffusion SDEdit (128x128)"]
    D -->|"2,500 Train KL0->KL3 Candidates"| F["Filter 2 (5 Pure Physical Checks, Zero AI Oracle)"]
    F -->|"Top 200 Selected"| G["Multi-Task DenseNet121 (7 Seeds: 42-48)"]
    E -->|"Frozen 287 Edits"| G
    C -->|"Val (8.5%)"| H["Checkpoint & Ensemble Weight Selection"]
    H --> G
    C -.->|"Locked Test (15.0%, n=1,897)"| I["Aggregate-Only Evaluation"]
    G --> I
```

## Key Design Decisions

1. **Strict Patient-Level Isolation**
   - Every `DIP2–DIP5` joint belonging to a single patient is routed exclusively to `train`, `val`, or `test`.
   - Runtime guards in `UnpairedDomainDataset` and `generate_synthetic.py` raise `ValueError` if `split="test"` is ever requested during synthesis or training.

2. **Pure Physical Screening (`Filter 2`)**
   - Instead of using a downstream classifier to cherry-pick "easy" synthetic images (which risks circular evaluation / reward hacking), `Filter 2` applies five purely physical/structural thresholds (background drift, SSIM band, L1 delta, and structural sharpness/ratio checks) to rank candidates objectively.

3. **Multi-Task Downstream Evaluation**
   - Downstream `DenseNet121` classifiers are evaluated over 7 random seeds (`42–48`) with auxiliary radiographic feature supervision, calibrated checkpoints, and validation-selected ensemble weights.
   - Comparing against **both** real-only baselines and matched real-copy controls ensures rigorous, honest assessment of whether synthetic augmentation genuinely helps.

4. **Honest Reporting of Negative / Mixed Results**
   - While the validation-weighted CycleGAN ensemble (`Exp. 5`) showed strong severe-grade F1 (`KL3 = 0.613`, `KL4 = 0.702`, `macro-F1 = 0.648`), single-model CycleGAN augmentation did not uniformly improve all grades (lower `KL1 F1`), and the companion Diffusion track showed no statistically clear gain over balanced real-only training in matched 7-seed controls.
