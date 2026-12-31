# Privacy & Data Compliance Policy

This repository is a **public code showcase** derived from a graduate research project on generative modeling for radiographic hand osteoarthritis.

## What Is Intentionally Excluded

To comply with clinical research **Data Use Agreements (DUAs)** and institutional privacy policies, the following artifacts are strictly excluded from this repository and its Git history:

1. **Raw & Cropped Clinical Images:** No X-ray radiographs, DICOM files, or image folders (`data/`).
2. **Embedded Sample Figures:** All Jupyter notebook outputs (`01_cyclegan_workflow.ipynb`), embedded base64 images, research papers (`.pdf`), and posters (`.pptx`) have been removed or stripped of outputs.
3. **Metadata & Participant Identifiers:** No label spreadsheets (`hand.xlsx`), participant-level CSV manifests, or per-image prediction files.
4. **Trained Model Weights:** No checkpoints (`*.pt`, `*.pth`, `*.ckpt`, `*.safetensors`) trained on restricted data.
5. **Internal Infrastructure Details:** No university HPC paths, job submission scripts (`.qsub`), cluster logs, hostnames, or internal usernames.

## What Is Included

- Modular PyTorch source code (`cyclegan/`, `diffusion/src/`), configuration templates (`cyclegan/configs/`), web demo code (`cyclegan/demo/`), and unit tests.
- **Aggregate-only** evaluation metrics, summed confusion matrices, ensemble weights, and bootstrap intervals (`results/`).

## Note on Reproduction

Authorized researchers with independent access to a properly de-identified hand radiograph dataset can configure data paths via YAML templates in `cyclegan/configs/` and run the pipeline locally or on a GPU cluster. Unit tests run offline without restricted data.
