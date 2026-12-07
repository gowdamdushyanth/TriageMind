# BoT-IoT Binary Attack Classification — Execution Report V2

**Status:** VERIFIED EXECUTED EXPERIMENT  
**Run ID:** `bot_iot_binary_v1_run_001`  
**Run started (UTC):** 2026-12-07T09:50:22.754733+00:00  
**Input:** existing `raw.zip`; archive was streamed directly, not extracted. `Ground Truth.zip` was not opened or joined.

## Frozen experiment

- Target: `attack` (0 Normal, 1 Attack); this is a flow attack label, not incident severity.
- Train sample: 500,000 rows (8,576 Normal + 491,424 deterministically sampled Attack).
- Predictors (12): `flgs, state, pkts, bytes, dur, spkts, dpkts, sbytes, dbytes, rate, srate, drate`. IDs, endpoints, timestamps, sequence and taxonomy labels were excluded.
- Temporal cutoffs (exclusive epoch seconds): [1528097774, 1528099882].
- Preprocessing: training-fitted OneHotEncoder (`handle_unknown='ignore'`) for `flgs`/`state`; strict float64 numeric conversion and passthrough; no scaling or imputation. Validation/test remain at their natural distributions.
- Sampling: exact configured SHA-256 bottom-k over raw UTF-8 `pkSeqID` bytes; the first-16-bit histogram only narrows the candidate set and the final selection is sorted by full digest.

## Resources and reproducibility

- Available RAM before model fitting: 6,796,230,656 bytes; frozen gate: 6,000,000,000 bytes.
- Conservative estimated requirement including a 1 GiB OS/process reserve: 3,044,981,078 bytes (2.84 GiB).
- Training-frame bytes: 131,247,254; measured preprocessed fit matrix: 120,000,000 bytes, shape [500000, 30].
- Peak process working set: 1472921600.
- Input archive SHA-256 from the independently verified full audit: `fee34627fe768c14b089b1e627007b146d35fcbdf4c351ebdd3ab022bc1a94f4`; current archive size/mtime matched the frozen record.
- Python 3.13.14; NumPy 2.5.3; pandas 3.0.6; PyArrow 25.0.1; scikit-learn 1.9.1.

## Model metrics

Each partition is evaluated once after fitting; no validation/test rows were used for fitting, sampling, tuning or threshold selection. AP is exact average precision computed from saved per-row probability memmaps.

| Split | Model | Accuracy | Macro-F1 | Balanced accuracy | Normal P/R/F1 | Attack P/R/F1 | MCC | Normal AP | Attack AP |
|---|---|---:|---:|---:|---|---|---:|---:|---:|
| validation | Random Forest | 0.999983 | 0.895057 | 0.999991 | 0.6531/1.0000/0.7901 | 1.0000/1.0000/1.0000 | 0.808115 | 0.992685 | 1.000000 |
| validation | Decision Tree | 0.994948 | 0.505016 | 0.997474 | 0.0063/1.0000/0.0126 | 1.0000/0.9949/0.9975 | 0.079308 | 0.764178 | 1.000000 |
| validation | Always Attack baseline | 0.999968 | 0.499992 | 0.500000 | 0/0/0 | 1.0000/1.0000/1.0000 | 0.000000 | — | — |
| test | Random Forest | 0.999830 | 0.696991 | 0.996663 | 0.2458/0.9935/0.3941 | 1.0000/0.9998/0.9999 | 0.494101 | 0.926543 | 1.000000 |
| test | Decision Tree | 0.994186 | 0.507851 | 0.993841 | 0.0094/0.9935/0.0186 | 1.0000/0.9942/0.9971 | 0.096336 | 0.614972 | 1.000000 |
| test | Always Attack baseline | 0.999944 | 0.499986 | 0.500000 | 0/0/0 | 1.0000/1.0000/1.0000 | 0.000000 | — | — |

## Per-class counts and confusion matrices

- Validation support: {'1': 10950775, '0': 352}; test support: {'0': 615, '1': 11079436}. These counts were checked against the frozen split audit.
- Confusion matrices use rows=true and columns=predicted, class order `[0 Normal, 1 Attack]`. See the four CSV files in the run directory.
- Full per-class metrics and exact AP are in `per_class_metrics.csv` and `metrics.json`.
- Full paired predictions and probabilities are saved in `predictions_validation.parquet` and `predictions_test.parquet`; probability memmaps are retained for reproducible AP.

## Sampling coverage

Selected Attack rows cover 25/26 UTC-hour bins represented among all Attack training rows. `training_attack_time_bin_coverage.csv` reports row counts and shares. The sampler was not changed to force time-stratification; short windows may still be underrepresented.

## Interpretation and limitations

- The primary result is binary flow attack-vs-normal classification. The extreme class imbalance makes accuracy insufficient; prioritize Normal recall, macro-F1, balanced accuracy and the confusion matrix.
- The temporal split supports a later-time holdout claim only. No verified source session/run ID exists, and the five-tuple sensitivity is not a session split.
- The uniform hash sample caps training at 500,000 rows; validation and test use every row and preserve their original distributions.
- These labels identify testbed attack flows and do not establish real-world compromise impact or four-band severity.
- No cross-dataset generalization, calibration, or statistical significance claim is made.

## Reproduction

From the project root: `\.venv\Scripts\python.exe scripts\train_bot_iot_binary_v1.py`. The script refuses an existing run directory; create a new versioned execution config/output path for a repeat.
