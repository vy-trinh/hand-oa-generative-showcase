# Companion Diffusion Track (`128 × 128` SDEdit)

This folder contains the core Python source package (`src/hoagen/`) and unit tests (`tests/`) from the companion conditional diffusion pipeline developed for comparison against CycleGAN on the shared patient-level split.

Internal cluster submission scripts, raw data path configurations, run logs, and model checkpoints are intentionally excluded from this public showcase.

- **Aggregate test table (6-seed means):** [../results/diffusion_test_table.md](../results/diffusion_test_table.md)
- **7-seed matched controls (aggregate only):** [../results/matched_controls/PUBLIC_TABLES.md](../results/matched_controls/PUBLIC_TABLES.md)

## Headline Takeaway

Across both the 6-seed comparison (`0.6158 ± 0.0202` vs. `0.6302 ± 0.0181` balanced real-only) and 7-seed matched controls, paired 95% confidence intervals included zero — demonstrating rigorous experimental evaluation even when a generative method does not outperform strong real-only baselines.
