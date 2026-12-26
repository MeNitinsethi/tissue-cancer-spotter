# Tissue Cancer Spotter

An original educational ML project by Nitin Sethi / Unwrapping AI: a NumPy CNN trained on real PathMNIST tissue patches to distinguish colorectal adenocarcinoma epithelium from normal colon mucosa.

> **Educational demo only — not for diagnosis.** This project uses 28x28 research patches from a single dataset, with no clinical validation or regulatory approval. Do not use it for patient care, screening, or medical decisions. No patient data is included.

## Honest result

- Training patches: 20,771
- Held-out test patches: 1,974
- Test accuracy: **91.0%**
- Test AUC: **0.975**
- Tumour sensitivity/recall: **88.2%** (146 missed)
- Normal specificity: **95.7%** (32 false alarms)

Full metrics are in `outputs/metrics_real.json`. The misses are reported deliberately: accuracy alone is not enough for a medical-ML project.

## Data

PathMNIST from MedMNIST, CC BY 4.0, via Zenodo record 5208230. The dataset is not redistributed in this repository; download it from the original source and follow its licence and attribution requirements.

## Code

- `code/train_real_cnn.py` — original NumPy CNN training/evaluation pipeline.
- `code/main.py` — zero-download synthetic pipeline proof for features, classifier, and occlusion heatmap. Its synthetic score is not medical performance.
- `code/test_main.py` — tests for the synthetic pipeline.

## Interview talking points

- Why sensitivity and false alarms matter more than headline accuracy.
- Why a single public dataset does not establish clinical generalisation.
- How label leakage, patient-level splitting, calibration, and external validation would be handled before any real-world claim.

Built by Nitin Sethi / Unwrapping AI.
