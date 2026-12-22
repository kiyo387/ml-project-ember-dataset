
# Malware Detection Baseline (EMBER)

## Prediction Task

Binary classification: predict `label` (`0` = benign, `1` = malicious) from Windows PE static features in `train_features.csv`.

## Metric

Primary metric: `roc_auc` (threshold-independent ranking score for binary classification).

## Baseline Setup

- Subset of 20,000 labeled rows (`label` in `{0, 1}`) to keep iteration fast on the 5.56 GB CSV.
- Tabular scalar/categorical PE metadata columns only (excluded raw byte histograms, nested `sections`/`imports`/`exports`, IDs, and leakage column `avclass`).

## Baseline Results

| Model              | CV Mean (ROC AUC) | CV Std |
| ------------------ | ----------------- | ------ |
| Dummy              | 0.5000            | 0.0000 |
| LogisticRegression | 0.9397            | 0.0032 |

## Data Notes

- Training set (`data/processed/train.csv`) has 16,000 rows and 35 columns, balanced across both classes (`0`: 8,000 / 50.0%, `1`: 8,000 / 50.0%).
- Only one column has missing values: `optional.dll_characteristics` is missing in 7,252 rows (45.33%); the remaining 34 columns have 0 missing values.
- Missingness in `optional.dll_characteristics` jumped from 26.43% (all-benign slice) to 45.33% (balanced slice), making a missing-indicator feature worth testing next.
