# CycleGAN Track (`224 × 224` Hand OA Progression Synthesis)

Modular PyTorch implementation of:
- **Shared package (`src/hand_oa/`):** data loading, `Filter 1 v2` quality checks, patient-level frozen splits, and evaluation metrics.
- **CycleGAN (`cyclegan/`):** ResNet-9 generator, PatchGAN discriminator, DDP trainer, synthetic candidate generation, and pure-physical `Filter 2` screening.
- **Downstream evaluation (`evaluation/`):** Multi-Task `DenseNet121` trainer, probability calibration, hyperparameter tuning, and validation-weighted ensemble evaluation.
- **Interactive demo (`demo/`):** Zero-framework Python HTTP server + HTML/JS workstation UI.
- **Clean workflow notebook (`cyclegan/notebooks/01_cyclegan_workflow.ipynb`):** Outputs and embedded images stripped for public showcase compliance.
- **Unit tests (`tests/`):** Anti-leakage assertions and smoke tests.

## Offline Verification

```bash
pip install -e ".[dev]"
pytest -q
```

See the root [README.md](../README.md) for aggregate results and [PRIVACY_AND_DATA_POLICY.md](../PRIVACY_AND_DATA_POLICY.md) for excluded data/artifacts.
