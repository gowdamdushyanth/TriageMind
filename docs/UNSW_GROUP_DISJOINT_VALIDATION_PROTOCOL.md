# UNSW-NB15 Group-Disjoint Validation Protocol

## Purpose and status

This is a secondary evaluation of generalisation to predictor vectors absent from the model's fitting fold. It is distinct from the published official train/test split and must not replace or overwrite its results. **Executed successfully on 4 December 2026.** The run used 175,341 rows and 101,040 exact feature groups; every row received one out-of-fold prediction, and no feature group crossed a fit/held-out boundary.

## Data and grouping

- Input: `data/datasets/unsw_nb15/UNSW_NB15_training-set.csv` only. The official test CSV is not read by the experiment script.
- Target: `attack_cat` (10-category classification).
- Predictors: the 42 columns other than `id`, `label`, and `attack_cat`.
- Group key: the exact 42-value predictor tuple. A 64-bit pandas row fingerprint is used for practical grouping, with exact-tuple checks to detect fingerprint collisions.
- The provided training and test CSVs do not contain the source/session columns listed in `NUSW-NB15_features.csv` (for example, source/destination IP and ports). The `id` values overlap across files and are not a reliable cross-file session key. Therefore feature-vector grouping is the strongest grouping supported by these local model tables; it does not prevent dependence between different vectors from the same host or session.

## Split and model protocol

- Use five-fold `StratifiedGroupKFold`, shuffle enabled, random state 42. Each identical feature-vector group is assigned wholly to one fold, so it cannot occur in both a fold's fitting and held-out partitions.
- Stratification operates on row-level `attack_cat` labels while groups remain indivisible. Since a feature-vector group can carry multiple labels, exact class balance may be impossible. Report each fold's class supports and the pooled out-of-fold class distribution; do not remove or relabel conflicting rows.
- Use a fixed Random Forest configuration matching the saved multiclass baseline: 200 trees, `min_samples_leaf=2`, `class_weight="balanced"`, and fold seeds 42–46, with the same categorical one-hot/numeric passthrough preprocessing. No hyperparameter or threshold selection is performed from held-out fold results.
- Generate one out-of-fold prediction for each row in the official training file. Report pooled accuracy, macro and weighted precision/recall/F1, balanced accuracy, per-class metrics, confusion matrix, per-fold metrics, and class counts.
- Compare those results descriptively with the already saved official-test Random Forest metrics. The comparison is not paired or like-for-like: the group-disjoint experiment uses five held-out folds drawn only from the official training file, whereas the official result scores the separate supplied test file.

## Results from the completed run

Pooled out-of-fold metrics over the full official training file:

| Metric | Group-disjoint OOF result | Existing official-test RF result |
|---|---:|---:|
| Accuracy | 0.7659 | 0.6781 |
| Balanced accuracy | 0.6904 | 0.6002 |
| Macro precision | 0.5887 | 0.4922 |
| Macro recall | 0.6904 | 0.6002 |
| Macro-F1 | 0.5980 | 0.4765 |
| Weighted precision | 0.8595 | Not recorded in baseline summary |
| Weighted recall | 0.7659 | 0.6781 |
| Weighted-F1 | 0.7960 | 0.7318 |

These figures must not be interpreted as evidence that the group-disjoint protocol is easier or that the model improved: the two results use different data partitions and class distributions. In addition, the balanced Random Forest configuration was previously selected using a row-stratified validation split from this same training CSV. No group-fold result was used for that selection, but the rows are not wholly independent of prior model selection; these metrics are a controlled sensitivity evaluation, not an untouched confirmatory test. A stricter confirmatory estimate should use nested group-aware selection or a separately held-out dataset. All five folds contained all ten classes; fold sizes were 35,068 or 35,069 held-out rows. The saved Random Forest's weak categories remain visible in the per-class report: Analysis F1 0.2067 and Backdoor F1 0.1248, compared with Generic F1 0.9887. The full 10-by-10 pooled confusion matrix is `results/unsw_nb15_group_disjoint/oof_confusion_matrix.csv`.

## Interpretation and limitations

This protocol tests generalisation to unseen 42-feature vectors within the supplied training partition. It is not external validation, source-host/session generalisation, or a corrected official benchmark. The source/session identifiers are unavailable in the processed train/test tables. Mixed-label groups make exact stratification impossible and indicate that the predictor representation is not always sufficient to recover the recorded category. The saved RF configuration was chosen on a prior random row-wise validation using this same training file, so results are not completely independent of all previous selection. Rare categories may have few independent groups; in this run each fold retained all classes, but rare-class support remains small (26 held-out Worms rows per fold). Keep the original official metrics unchanged and label this experiment separately.

## Reproducibility artifacts

`scripts/evaluate_unsw_group_disjoint.py` reads `configs/unsw_nb15_group_disjoint.json` and writes only to `results/unsw_nb15_group_disjoint/`. The completed output includes the configuration and dataset hash, fold and class-support records, pooled metrics, per-class report, confusion matrix, and row-level out-of-fold predictions. The script refuses to overwrite a non-empty output directory. Recorded environment: Python 3.13.14, pandas 3.0.6, NumPy 2.5.3, scikit-learn 1.9.1. The training CSV SHA-256 is `bec7dd5ec88dc2a0ccc7a07879d338395ed7421750f675fd0339e07dfe0648fa`.


## Separate model-comparison note (2026-12-05)

`run_unsw_model_comparison.py` uses one exact-vector-grouped validation fold from official training to select class-weight mode for four model families, then evaluates once on the official test partition. This is not the same estimand as the five-fold group-disjoint out-of-fold RF evaluation documented here. The official test still includes 8,541 overlapping feature-vector rows and 4,294 conflicting labels; do not describe either result as a clean external/source-held-out test. Exact metrics and artifact hashes are in `results/unsw_model_comparison_v1/experiment_report.json` and `test_metrics.csv`.
