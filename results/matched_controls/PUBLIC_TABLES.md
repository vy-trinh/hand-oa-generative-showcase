# Matched controls of the diffusion augmentation: public tables (test split)

Rendered by `mc/render_tables.py` from the aggregate result files only. Every point value below was recomputed from the published confusion matrices (779 checks, tolerance 1e-09); the intervals come from results.json, because the participant bootstrap needs participant-level predictions, which are not public.

Rows 1897, participants 526, support per grade [1204, 269, 368, 30, 26].

## Macro-F1, accuracy and quadratic weighted kappa

| Arm | View | Macro-F1 | 95% interval | Accuracy | QWK |
|---|---|---|---|---|---|
| real_os | single | 0.6288 | 0.5816 to 0.6647 | 0.7951 | 0.8253 |
| real_os | equal | 0.6531 | 0.5939 to 0.7003 | 0.8013 | 0.8288 |
| real_os | weighted | 0.6555 | 0.5901 to 0.7076 | 0.8055 | 0.8366 |
| prop128_d1 | single | 0.6136 | 0.5549 to 0.6574 | 0.7964 | 0.8201 |
| prop128_d1 | equal | 0.6246 | 0.5595 to 0.6751 | 0.8013 | 0.8282 |
| prop128_d1 | weighted | 0.6183 | 0.5432 to 0.6740 | 0.8007 | 0.8285 |
| dup_d1 | single | 0.6114 | 0.5657 to 0.6472 | 0.7904 | 0.8229 |
| dup_d1 | equal | 0.6249 | 0.5688 to 0.6701 | 0.8044 | 0.8356 |
| dup_d1 | weighted | 0.6436 | 0.5858 to 0.6913 | 0.8007 | 0.8252 |
| rt_d1 | single | 0.6252 | 0.5748 to 0.6636 | 0.7953 | 0.8250 |
| rt_d1 | equal | 0.6522 | 0.5916 to 0.7025 | 0.8039 | 0.8370 |
| rt_d1 | weighted | 0.6639 | 0.6111 to 0.7082 | 0.7997 | 0.8311 |

## F1 per grade (KL 0-4)

| Arm | View | KL0 | KL1 | KL2 | KL3 | KL4 |
|---|---|---|---|---|---|---|
| real_os | single | 0.9067 | 0.3144 | 0.7219 | 0.5483 | 0.6526 |
| real_os | equal | 0.9077 | 0.3163 | 0.7317 | 0.6061 | 0.7037 |
| real_os | weighted | 0.9128 | 0.3373 | 0.7371 | 0.5846 | 0.7059 |
| prop128_d1 | single | 0.9053 | 0.3200 | 0.7289 | 0.5181 | 0.5957 |
| prop128_d1 | equal | 0.9094 | 0.3237 | 0.7310 | 0.5312 | 0.6275 |
| prop128_d1 | weighted | 0.9102 | 0.3213 | 0.7310 | 0.5455 | 0.5833 |
| dup_d1 | single | 0.9055 | 0.3291 | 0.7186 | 0.4908 | 0.6132 |
| dup_d1 | equal | 0.9132 | 0.3742 | 0.7370 | 0.5000 | 0.6000 |
| dup_d1 | weighted | 0.9094 | 0.3583 | 0.7258 | 0.5846 | 0.6400 |
| rt_d1 | single | 0.9054 | 0.3388 | 0.7296 | 0.5275 | 0.6245 |
| rt_d1 | equal | 0.9105 | 0.3500 | 0.7408 | 0.5806 | 0.6792 |
| rt_d1 | weighted | 0.9080 | 0.3589 | 0.7293 | 0.6032 | 0.7200 |

## Single models: macro-F1 per seed

| Arm | 42 | 43 | 44 | 45 | 46 | 47 | 48 | mean | SD |
|---|---|---|---|---|---|---|---|---|---|
| real_os | 0.6138 | 0.6385 | 0.6243 | 0.6476 | 0.6068 | 0.6505 | 0.6199 | 0.6288 | 0.0170 |
| prop128_d1 | 0.6165 | 0.5887 | 0.6111 | 0.6023 | 0.6311 | 0.6453 | 0.6004 | 0.6136 | 0.0194 |
| dup_d1 | 0.6006 | 0.6226 | 0.6117 | 0.6342 | 0.5846 | 0.6019 | 0.6245 | 0.6114 | 0.0170 |
| rt_d1 | 0.5865 | 0.5941 | 0.6432 | 0.6565 | 0.6342 | 0.6148 | 0.6469 | 0.6252 | 0.0272 |

## Frozen ensemble weights (validation only)

| Arm | Weighted: raw weights (seeds 42-48) | Decoder | Equal |
|---|---|---|---|
| real_os | [0, 0, 1, 0, 1, 2, 4] | argmax | 1/7 each, hierarchical |
| prop128_d1 | [2, 4, 4, 2, 3, 0, 3] | argmax | 1/7 each, hierarchical |
| dup_d1 | [0, 4, 3, 0, 0, 0, 3] | hierarchical | 1/7 each, hierarchical |
| rt_d1 | [1, 1, 0, 3, 3, 2, 0] | hierarchical | 1/7 each, hierarchical |

## The 9 planned differences (macro-F1)

Max-T critical value 2.7243; 10000 participant resamples.

| View | Difference | Value | 95% interval | Simultaneous (9) | Reading |
|---|---|---|---|---|---|
| single | prop128_d1 − real_os | -0.0151 | -0.0432 to +0.0070 | -0.0500 to +0.0197 | no statistically clear difference; harms and benefits remain compatible (the unadjusted interval includes zero) |
| single | prop128_d1 − dup_d1 | +0.0022 | -0.0261 to +0.0249 | -0.0328 to +0.0371 | no statistically clear difference; harms and benefits remain compatible (the unadjusted interval includes zero) |
| single | prop128_d1 − rt_d1 | -0.0115 | -0.0393 to +0.0082 | -0.0446 to +0.0215 | no statistically clear difference; harms and benefits remain compatible (the unadjusted interval includes zero) |
| equal | prop128_d1 − real_os | -0.0285 | -0.0632 to +0.0017 | -0.0735 to +0.0165 | no statistically clear difference; harms and benefits remain compatible (the unadjusted interval includes zero) |
| equal | prop128_d1 − dup_d1 | -0.0003 | -0.0372 to +0.0340 | -0.0489 to +0.0483 | no statistically clear difference; harms and benefits remain compatible (the unadjusted interval includes zero) |
| equal | prop128_d1 − rt_d1 | -0.0277 | -0.0641 to +0.0025 | -0.0738 to +0.0185 | no statistically clear difference; harms and benefits remain compatible (the unadjusted interval includes zero) |
| weighted | prop128_d1 − real_os | -0.0373 | -0.0915 to +0.0088 | -0.1064 to +0.0319 | no statistically clear difference; harms and benefits remain compatible (the unadjusted interval includes zero) |
| weighted | prop128_d1 − dup_d1 | -0.0253 | -0.0675 to +0.0099 | -0.0793 to +0.0286 | no statistically clear difference; harms and benefits remain compatible (the unadjusted interval includes zero) |
| weighted | prop128_d1 − rt_d1 | -0.0456 | -0.0915 to -0.0128 | -0.1008 to +0.0096 | the unadjusted interval excludes zero; the simultaneous interval over the family of 9 includes zero |

## What these numbers cover

- Seven classifier seeds were trained per arm with ONE fixed synthetic pool (the 287 frozen edits of the selected 128 px generator, or the fixed real-copy controls) and ONE patient-level split. Variability from training the generator again, from drawing another pool, from another split, from fresh data and from expert assessment is not measured.
- The test rows are historically exposed; these numbers are exploratory and cannot establish independent generalization.
- Exploratory: the test rows are historically exposed (421 of 526 test participants were train or validation participants under the 2026-11-22 split; the rows were scored on 2026-11-27 and 2026-12-03). The results cannot establish independent generalization.
- Old test prediction files of the 24 reused fits were checked for identity, hash and probability integrity before the weights were frozen; no new comparative test metric informed the design (amendment R1).
- No fresh data and no qualified human review exist; automated checks are not expert assessment.
- Intervals resample test participants. For the mean of seven single models they hold the seven training seeds fixed; ensemble intervals are conditional on the frozen validation weights. The seeds are not independent patient replications.
- Arms differ in the rows added to the same balanced real training set; this is not a generator-family comparison, and no CycleGAN arm was run (amendment S1).
