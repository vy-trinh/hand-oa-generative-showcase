# Aggregate-Only Results

All files in this directory contain **aggregate metrics only** (summary means/SDs, summed confusion matrices, frozen validation weights, and participant-bootstrap confidence intervals). No patient IDs, raw images, or participant-level prediction files are included.

- [diffusion_test_table.md](diffusion_test_table.md) — Five-experiment Diffusion comparison (6-seed means, `n = 1,897` joints, `526` participants).
- [matched_controls/PUBLIC_TABLES.md](matched_controls/PUBLIC_TABLES.md) — 7-seed matched controls comparing balanced real-only, diffusion edits, and real-copy controls (single model, equal-weight ensemble, validation-weighted ensemble).
- `matched_controls/*.csv` — Machine-readable aggregate tables (`confusion_matrices.csv`, `differences.csv`, `ensemble_weights.csv`, `metrics_by_arm_and_view.csv`, `metrics_by_seed.csv`).
