# UNSW-NB15 Grouped Random Forest vs Decision Tree Comparison

**Status:** VERIFIED PAIRED GROUPED COMPARISON  
**Run date (UTC):** 2026-12-07T09:06:55.052101+00:00  
**Training rows:** 175,341; **exact feature groups:** 101,040; **folds:** 5

## Result

The existing five-fold grouped Random Forest out-of-fold predictions were verified and reused. A grouped Decision Tree was newly evaluated on the exact same row-to-fold assignments. The official test CSV was not opened or used.

| Model | Pooled macro-F1 (primary) | Pooled balanced accuracy | Accuracy | Macro precision | Macro recall | Weighted-F1 |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest | 0.5980 | 0.6904 | 0.7659 | 0.5887 | 0.6904 | 0.7960 |
| Decision Tree | 0.6047 | 0.5924 | 0.8089 | 0.6222 | 0.5924 | 0.8081 |

On pooled out-of-fold predictions, **Decision Tree** has the higher macro-F1 and **Random Forest** has the higher balanced accuracy. These are distinct criteria; accuracy is not used alone to select a winner.

## Fold-wise variation

Values below are mean and sample standard deviation across the five held-out folds. The pooled OOF scores above are calculated from all 175,341 predictions together and are the primary summary.

| Model | Macro-F1 mean ± SD | Balanced accuracy mean ± SD | Accuracy mean ± SD |
|---|---:|---:|---:|
| Random Forest | 0.5988 ± 0.0098 | 0.6904 ± 0.0051 | 0.7659 ± 0.0015 |
| Decision Tree | 0.6049 ± 0.0184 | 0.5924 ± 0.0161 | 0.8089 ± 0.0033 |

| Fold | RF macro-F1 | DT macro-F1 | DT − RF | RF balanced accuracy | DT balanced accuracy | DT − RF |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.5853 | 0.5903 | +0.0050 | 0.6907 | 0.5771 | -0.1137 |
| 2 | 0.6014 | 0.6244 | +0.0230 | 0.6903 | 0.6056 | -0.0847 |
| 3 | 0.6032 | 0.5895 | -0.0137 | 0.6862 | 0.5804 | -0.1058 |
| 4 | 0.6108 | 0.6253 | +0.0145 | 0.6986 | 0.6132 | -0.0854 |
| 5 | 0.5933 | 0.5947 | +0.0013 | 0.6861 | 0.5856 | -0.1005 |

## Per-class comparison

Positive ΔF1 favors the Decision Tree; negative ΔF1 favors the Random Forest. Full precision, recall, F1, support and both confusion matrices are in the result directory.

| Class | Support | RF precision / recall / F1 | DT precision / recall / F1 | ΔF1 (DT − RF) |
|---|---:|---:|---:|---:|
| Analysis | 2000 | 0.149 / 0.339 / 0.207 | 0.287 / 0.178 / 0.220 | +0.014 |
| Backdoor | 1746 | 0.069 / 0.615 / 0.125 | 0.195 / 0.166 / 0.179 | +0.054 |
| DoS | 12264 | 0.380 / 0.378 / 0.379 | 0.370 / 0.378 / 0.374 | -0.005 |
| Exploits | 33393 | 0.878 / 0.514 / 0.649 | 0.675 / 0.759 / 0.715 | +0.066 |
| Fuzzers | 18184 | 0.626 / 0.872 / 0.729 | 0.723 / 0.660 / 0.690 | -0.039 |
| Generic | 40000 | 1.000 / 0.978 / 0.989 | 0.990 / 0.984 / 0.987 | -0.002 |
| Normal | 56000 | 0.993 / 0.825 / 0.901 | 0.912 / 0.916 / 0.914 | +0.013 |
| Reconnaissance | 10491 | 0.832 / 0.808 / 0.820 | 0.899 / 0.745 / 0.814 | -0.005 |
| Shellcode | 1133 | 0.448 / 0.891 / 0.596 | 0.591 / 0.608 / 0.599 | +0.003 |
| Worms | 130 | 0.511 / 0.685 / 0.586 | 0.580 / 0.531 / 0.554 | -0.031 |

By class F1, the Decision Tree is higher for: Analysis, Backdoor, Exploits, Normal, Shellcode.
The Random Forest is higher for: DoS, Fuzzers, Generic, Reconnaissance, Worms.
Exact F1 ties: none.

## Frozen design and verification

- Training source: `data/datasets/unsw_nb15/UNSW_NB15_training-set.csv`; SHA-256 `bec7dd5ec88dc2a0ccc7a07879d338395ed7421750f675fd0339e07dfe0648fa`.
- Target: `attack_cat`. Excluded from predictors: `id, label, attack_cat`. Exactly 42 predictors were used.
- Exact group: identical 42 predictor values. The saved RF run's row-level fold assignment was reused; fingerprint verification found 0 groups crossing folds.
- The saved RF OOF row order, labels, fingerprints, pooled metrics and all five fold metrics were checked against the training file and original result artifacts. Pooled metric differences were zero within 1e-12.
- Both models use the same training rows, held-out rows, target, feature columns, fold IDs and `build_model` preprocessing pipeline: fold-fitted OneHotEncoder (`handle_unknown='ignore'`) for `proto`, `service`, `state`, with numeric predictors passed through.
- Decision Tree hyperparameters follow the previously selected training-only baseline: Gini, best splitter, no depth cap, `min_samples_leaf=1`, and no class weighting. For this paired run, its deterministic per-fold seeds (42–46) were aligned with the saved Random Forest fold seeds; seeds were fixed before fitting and not tuned. Random Forest results use the prior fixed grouped configuration: 200 trees, `min_samples_leaf=2`, and balanced class weights. No grouped held-out fold was used to tune either model.
- The prior settings select class weighting separately for each model based on the earlier training-only development procedure. No model or parameter was selected from these five held-out results.
- Official UNSW test data were not read, trained on, tuned on, or used for model selection.

## Resource preflight

- Available physical RAM before training: 7,209,050,112 bytes (6.71 GiB).
- Available disk before outputs: 313,142,771,712 bytes.
- Training frame deep memory: 65,831,331 bytes; transformed fold-1 train/held-out matrices: 46,266,564 / 11,564,624 bytes (193 transformed columns).
- Conservative working-memory estimate including dense-matrix bounds, tree-node bound, source frame, copies, and 1 GiB OS/process reserve: 1,761,823,123 bytes (1.64 GiB). Peak process working set: unavailable (process peak-working-set query returned no value).

## Interpretation and limitations

- The primary comparison is pooled five-fold grouped macro-F1; balanced accuracy is secondary. Fold means and standard deviations describe this fixed five-fold run only.
- Five folds do not establish statistical significance. No significance test or confidence interval is claimed.
- Exact-vector grouping prevents identical 42-feature vectors crossing folds, but it does not hold out source hosts, sessions, campaigns or time periods. It is not external validation.
- This within-training-file grouped cross-validation is distinct from the official train/test results. The historical official RF macro-F1 0.4765 and DT macro-F1 0.4964 are not directly compared with these grouped OOF metrics.
- The RF configuration was previously evaluated using this dataset and its saved grouped results are verified, not newly retrained. The Decision Tree is a new paired-fold evaluation. This report compares frozen configurations; it does not claim a hyperparameter-optimized model-family contest.
- Rare classes, especially Worms and Shellcode, have small support; their fold/class metrics are noisy.

## Reproduction and artifacts

Run from the project root with: `.\.venv\Scripts\python.exe scripts\evaluate_unsw_grouped_model_comparison_v1.py --config configs\unsw_grouped_model_comparison_v1.json`.
The recorded result directory is intentionally non-overwritable. To reproduce after this run exists, copy the frozen config to a new version and change only its output/report paths, then pass that copy with `--config`. Output files include paired OOF predictions, fold metrics/comparison, per-class metrics, confusion matrices, RF verification, machine-readable metrics and the exact run configuration.
