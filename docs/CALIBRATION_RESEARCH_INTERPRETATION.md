# Calibration Experiment: Methods and Interpretation

## Verified design

`scripts/run_unsw_calibration_abstention.py` uses the same 42 predictor columns as the UNSW multiclass model, excluding `id`, `label`, and `attack_cat`. `make_exact_groups` hashes rows and checks hash collisions against exact tuples. A seeded five-fold `StratifiedGroupKFold` assigns fold 0 to calibration, fold 1 to validation, and folds 2–4 to classifier fitting. The saved split has 105,204 fit rows, 35,068 calibration rows, and 35,069 validation rows. The split audit checks that groups do not cross partitions and that every class appears in each partition.

The Random Forest is fit on fit rows only. The `FrozenEstimator` calibrators fit using calibration features and labels only. The method is selected by the lowest multiclass Brier score on validation. The test file is scored after selection and does not choose the method or threshold. This row-level separation is implemented correctly; exact feature vectors nevertheless cross from each training partition into the official test, which compromises independence of full-test metrics.

## Metric calculations

- **Multiclass Brier score:** for each row, sum squared differences between the class probability vector and one-hot truth; then average across rows.
- **ECE:** equal-width bins over `[0, 1]`, with the final bin including 1. Top-label ECE weights each bin's confidence/accuracy gap by its row fraction. Classwise ECE repeats this one-vs-rest per class and averages the class values. The reported results use 15 bins.
- **Selective coverage:** fraction of rows whose maximum class probability is at least the selected threshold.
- **Selective risk:** `1 - accuracy` among covered rows. Validation considers unique thresholds from the 101 quantiles of validation maximum probability. It chooses the lowest-risk point meeting 80% minimum coverage; ties prefer higher coverage, then lower threshold.

The formulas are conventional for this study, but ECE depends on the binning and prevalence, and isotonic multiclass calibration can change argmax labels. The added deterministic unit tests in `tests/test_research_validation_metrics.py` check Brier, equal-width ECE, risk/coverage, threshold selection, exact groups, and rejection of a cross-partition group.

## Results and limits

Isotonic was selected on validation (Brier 0.2276); validation top-label ECE was 0.0140 versus 0.0329 uncalibrated. The validation-selected threshold was 0.5043, with 80.02% coverage and 8.13% selective risk.

An exact-vector audit found 8,541 overlapping official-test rows: 5,160 overlap fit groups, 1,632 calibration groups, and 1,749 validation groups. There are 4,294 test labels absent from the training labels for their exact feature vectors. Thus the full official-test calibration and classification metrics are descriptive official-split diagnostics, not independent unseen-vector estimates.

On the 73,791 official-test rows whose exact 42-feature vectors do not occur anywhere in training, uncalibrated vs. isotonic metrics are:

| Metric | Uncalibrated | Isotonic |
|---|---:|---:|
| Accuracy | 0.7068 | 0.7721 |
| Balanced accuracy | 0.6234 | 0.5304 |
| Macro-F1 | 0.4939 | 0.5015 |
| Brier | 0.3442 | 0.2772 |
| Top-label ECE | 0.0930 | 0.0396 |

The validation-selected threshold covers 85.45% of this subset at 14.96% selective risk. Calibration improves probability scores but lowers balanced accuracy; it is not an across-the-board classifier improvement. Isotonic calibration had only 26 Worms examples in calibration and validation, and the official test has 44. The distinct-vector subset is post-hoc, comes from the same official test file, and has repeated feature groups within test. No reliable source/session identifiers are available, so source-level leakage is not excluded.

The study concerns one newly fit UNSW attack-category model only. It does not calibrate operational severity, the saved application model, ATT&CK retrieval similarity, or Gemini mapping confidence. The app's 0.70 mapping-confidence threshold remains unvalidated. Do not deploy this calibrator based on these results.

Machine-readable outputs are in `results/unsw_nb15_calibration_abstention_v1/metrics.json` and `group_disjoint_test_subset_audit.json`; the saved official model and official baseline metrics were not overwritten.


## Calibration/abstention v2 update (2026-12-05)

A second run was written to `results/unsw_nb15_calibration_abstention_v2/`; v1 was preserved. Isotonic was selected by validation Brier. Official-test uncalibrated versus isotonic Brier was 0.37865/0.31413, top-label ECE 0.11034/0.06015, macro classwise ECE 0.03888/0.02601, accuracy 0.67778/0.74557, balanced accuracy 0.59511/0.51408, and macro-F1 0.46758/0.48338. The validation-only threshold was 0.5043158 (80.02% validation coverage, 8.13% validation risk). It accepted 69,296 and rejected 13,036 official-test rows (84.17% coverage); accepted accuracy/balanced accuracy/macro-F1 were 0.82608/0.62031/0.53081 and accepted risk 0.17392. Test overlap and conflicts remain; class-specific rare support remains a limitation. This does not validate severity or operational confidence.
