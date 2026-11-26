# Readmission Threshold Lab

**Serban Negoita · Max Codex Kieffer**

Interactive neural-network exhibit using the UCI Diabetes 130-US Hospitals, 1999–2008 dataset.

## Open the exhibit

https://serbannegoita-design.github.io/readmission-threshold-lab/

This repository contains a flat static deployment for GitHub Pages. Enable Pages from **main / (root)**. No build or API key is required. The complete development project, including its original directory structure, training and verification scripts, methodology and data citation, is in **[readmission-threshold-lab-source.zip](readmission-threshold-lab-source.zip)**. Extract that ZIP to reproduce the complete project.

## Reproduce training

The full source ZIP includes detailed instructions. A standalone `train.py` is also provided at this repository root. Use Python 3.14 and NumPy 2.5.2:

```sh
python -m pip install -r requirements.txt
python train.py
```

It downloads the official UCI dataset if needed and writes regenerated results into `data/` and `downloads/`. The checked-in static deployment files at the repository root remain fixed until replaced with the regenerated exports. For the complete site build and verification workflow, use the source ZIP.

## Model and experiment

Eight numeric inputs; neural network with 16 and 8 hidden ReLU units and a sigmoid output. Seeded 60/20/20 split by patient, with no patient shared across splits. Preprocessing is fitted on training only; validation chooses the checkpoint and decision threshold. The slider explores fixed held-out predictions.

On 20,157 test stays, AUROC was 0.625. At the validation-selected 12% threshold, sensitivity was 43.2%, precision 16.6%, and follow-up workload 28.5%. The majority-class baseline had 89.0% accuracy but zero sensitivity. These are educational results, not evidence of clinical utility.

The separate pretrained WebLLM chatbot runs locally with WebGPU, after opt-in. The exhibit remains usable without chat. Check QA.md for completed verification and pending device-specific checks.

## Data credit

Clore, J., Cios, K., DeShazo, J., & Strack, B. (2014). *Diabetes 130-US Hospitals for Years 1999–2008*. UCI Machine Learning Repository. https://doi.org/10.24432/C5230J. CC BY 4.0. Adapted into eight-feature model predictions and evaluation exports. Source patient and encounter identifiers are omitted from public exports. The raw CSV is not included.
