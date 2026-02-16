# Breast Cancer Detection from Histopathology Patches (IDC)

Practical ML-engineering prototype for binary classification of histopathology patches:
- `0`: IDC negative
- `1`: IDC positive

The project is designed for laptop / free-GPU settings, with reproducible pipelines, clean script-based training, evaluation, and REST inference.

## 1) Problem Statement

Given breast histopathology image patches, predict whether each patch contains invasive ductal carcinoma (IDC). This is a patch-level binary classification task intended as a production-style baseline prototype.

## 2) Dataset Description

Uses the public **Breast Cancer Histopathological Images (IDC)** dataset arranged as directories of image patches and binary labels (e.g., class folders `0` / `1` or class token in filename).

Expected raw data location:
- `data/raw`

## 3) Data Inspection Results

Run:

```bash
python3 data/inspect_dataset.py --config configs/config.yaml
```

This script reports:
- total file count and usable labeled count
- number of classes
- image resolution stats (min/max/mean width and height)
- class distribution
- plot saved to `artifacts/figures/class_distribution.png`

## 4) Preprocessing & Augmentation

### Offline preparation (`data/prepare_dataset.py`)
- image resizing to configurable size (`data.image_size`)
- optional color/stain balancing (gray-world approximation)
- normalization sanity checks with configured mean/std
- corrupted/unreadable file handling with logging
- prepared metadata saved to CSV

### Online transforms (`training/transforms.py`)
- train: random horizontal flip, small rotation, color jitter, normalize
- val/test: deterministic resize + normalize (no augmentation)

## 5) Class Imbalance Handling

Configurable in `configs/config.yaml`:
- `none`
- `weighted_loss` (BCEWithLogits `pos_weight`)
- `weighted_sampler` (PyTorch `WeightedRandomSampler`)

## 6) Models and Justification

### Model 1: Baseline CNN (`models/cnn_baseline.py`)
- compact 3-block CNN trained from scratch
- low compute cost, useful reference baseline

### Model 2: Transfer model (`training/train_transfer.py`)
- `resnet18` or `mobilenet_v2` backbone
- pretrained initialization when available
- freeze backbone initially, train classifier head
- unfreeze only last block for controlled fine-tuning

Transfer learning is chosen for stronger generalization under limited data/compute.

## 7) Training Strategy and Compute Awareness

- config-driven hyperparameters from `configs/config.yaml`
- reproducible seeds
- early stopping on validation F1
- lightweight tuning scope: LR, batch size, weight decay
- best checkpoint saving:
  - `artifacts/checkpoints/baseline_best.pt`
  - `artifacts/checkpoints/transfer_best.pt`

### Key engineering tradeoffs
- prioritize reproducibility and maintainability over heavy model complexity
- use transfer learning with controlled unfreezing for better quality under limited compute
- prefer robust patch-level workflow now, while documenting patient-level split as the stricter next step

## 8) Metrics

`evaluation/evaluate.py` computes:
- accuracy
- precision
- recall
- F1
- ROC-AUC

Metrics are saved as JSON in `artifacts/reports/`.

## 9) Results

After training/evaluation, inspect:
- `artifacts/reports/metrics_baseline.json`
- `artifacts/reports/metrics_transfer.json` (depending on config)

Use these to compare baseline vs transfer model under the same split.

Latest full pipeline run (transfer model on test set):
- accuracy: `0.8901`
- precision: `0.7026`
- recall: `0.8301`
- f1: `0.7611`
- roc_auc: `0.9422`

## 10) Error Analysis and Failure Modes

`evaluation/error_analysis.py` produces:
- confusion matrix image
- CSV with predictions and probabilities
- misclassified image path list
- false positive / false negative CSV subsets

Output locations:
- `artifacts/figures/confusion_matrix_*.png`
- `artifacts/reports/predictions_*.csv`
- `artifacts/reports/misclassified_*.csv`

## 11) Limitations (Patch-Level and Leakage Risk)

- This is **patch-level** classification, not patient-level diagnosis.
- Histopathology patch datasets can leak signal if patches from the same patient appear in both train and test splits.
- Current split script performs stratified patch-level splitting for practicality.
- If robust patient IDs are available, patient-level split is recommended and should replace patch-level splitting for stricter evaluation.
- No explicit noisy-label correction was applied because the dataset does not provide confidence metadata; label-quality auditing is a recommended next step.

## 12) Inference Usage (API + CLI Example)

### API

Run:

```bash
python3 inference/api.py --config configs/config.yaml --host 0.0.0.0 --port 8000
```

Request:

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@/path/to/patch.png"
```

Response JSON:
- `predicted_label`
- `probability`

### CLI example

```bash
python3 -c "from inference.predictor import load_model, predict; from utils.paths import load_config, resolve_path; c=load_config(); m=load_model(c['inference']['model_type'], resolve_path(c['inference']['model_path']), c['inference']['device']); print(predict(m, '/path/to/patch.png', c['inference']['device'], c['data']['image_size'], c['data']['normalize_mean'], c['data']['normalize_std'], c['inference']['threshold']))"
```

## 13) How to Run Training and Evaluation

Install dependencies:

```bash
pip install -r requirements.txt
```

Run full pipeline:

```bash
bash scripts/run_training.sh configs/config.yaml
```

Run individual stages:

```bash
python3 data/inspect_dataset.py --config configs/config.yaml
python3 data/prepare_dataset.py --config configs/config.yaml
python3 data/split_dataset.py --config configs/config.yaml
python3 training/train_baseline.py --config configs/config.yaml
python3 training/train_transfer.py --config configs/config.yaml
python3 evaluation/evaluate.py --config configs/config.yaml
python3 evaluation/error_analysis.py --config configs/config.yaml
```

Fast reproducibility path (3 commands):

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
bash scripts/run_training.sh configs/config.yaml
```

## 14) How to Scale with More Compute

- use larger pretrained backbones (e.g., EfficientNet variants)
- perform patient-level cross-validation
- add stronger color/stain normalization methods
- increase image resolution and batch size
- use mixed precision and distributed training
- add experiment tracking and model registry

## Submission Notes

- repository should exclude large/generated files (`data/raw`, `artifacts`, `venv`)
- include this README, source scripts, and `configs/config.yaml`
- optional: include Dockerized inference
