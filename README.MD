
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
| Dummy              | —                | —     |
| LogisticRegression | —                | —     |

## Data Notes

- Training set (`data/processed/train.csv`) has 16,000 rows and 35 columns, but contains only class `0` (`16,000` benign, `0` malicious; 100.0% / 0.0%) because the initial `nrows=50_000` slice only captured the start of a sorted CSV.
- Only one column has missing values: `optional.dll_characteristics` is missing in 4,229 rows (26.43%); the remaining 34 columns have 0 missing values.
- Next step: re-sample `data/processed/train.csv` and `test.csv` from both classes (`label` in `{0, 1}`) before running `baseline.py`, since `roc_auc` and `LogisticRegression` require both classes.
