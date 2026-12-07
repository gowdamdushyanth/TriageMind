# Probability Calibration and Abstention Protocol

## Current score audit

The saved UNSW classifier is a scikit-learn Random Forest pipeline exposing `predict_proba`. The app uses the maximum returned class score as `model_score_uncalibrated`; these outputs have not been measured for calibration. `src/risk/risk_assessment.py` computes keyword-based heuristic components and fixed weighted bands, not probabilities. Gemini's report and technique-mapping confidence values are self-reported. ATT&CK retrieval scores are ranking similarities. None of those values can be called calibrated from their numeric range alone.

The current UI abstention check uses a provisional threshold of 0.70 on the highest explicit Gemini mapping confidence. No threshold-selection artifact or Gemini mapping-confidence calibration experiment was found. The separate UNSW attack-category calibration study below does not validate this UI threshold. No evidence shows it was tuned on the official test set, and its provenance and operating characteristics are undocumented; treat it as an engineering default, not a validated policy.

## Executed experiment

`configs/unsw_calibration_abstention.json` and `scripts/run_unsw_calibration_abstention.py` ran a separate attack-category probability study. It used exact 42-feature groups to divide official training rows into fit (105,204 rows), calibration (35,068), and validation (35,069) sets. A fixed balanced Random Forest was fit on the fit partition. Sigmoid, isotonic, and temperature calibrators were fit on calibration only; method selection used validation multiclass Brier score, and the abstention threshold was chosen on validation subject to an 80% minimum coverage. The saved official-test outputs are isolated in `results/unsw_nb15_calibration_abstention_v1/`. The experiment did not overwrite the saved official baseline model or metrics.

The experiment reports multiclass Brier score, top-label ECE, macro classwise one-vs-rest ECE, reliability bins/diagram, classification metrics, per-class support, confusion matrices, coverage, selective risk, and the risk-coverage curve. It records split class counts and checks that exact feature groups do not cross fit/calibration/validation. A separate read-only audit, `scripts/audit_unsw_calibration_test_overlap.py`, produced `results/unsw_nb15_calibration_abstention_v1/group_disjoint_test_subset_audit.json`; it verifies test-row alignment and calculates metrics on official-test rows with feature vectors absent from every training partition.

## Results (2026-12-05)

Isotonic calibration had the lowest validation Brier score (0.2276; sigmoid 0.2421, uncalibrated 0.2757, temperature 0.2761) and was selected before scoring test data. On the validation set, isotonic top-label ECE was 0.0140 versus 0.0329 uncalibrated. The selected confidence threshold was 0.5043; it covered 80.02% of validation rows with 8.13% selective risk.

| Evaluation rows | Method | Accuracy | Balanced accuracy | Macro-F1 | Brier | Top-label ECE |
|---|---|---:|---:|---:|---:|---:|
| Official test, all 82,332 rows | Uncalibrated | 0.6778 | 0.5951 | 0.4676 | 0.3786 | 0.1103 |
| Official test, all 82,332 rows | Isotonic | 0.7456 | 0.5141 | 0.4834 | 0.3141 | 0.0601 |
| Test rows with no exact training-vector match, 73,791 rows | Uncalibrated | 0.7068 | 0.6234 | 0.4939 | 0.3442 | 0.0930 |
| Test rows with no exact training-vector match, 73,791 rows | Isotonic | 0.7721 | 0.5304 | 0.5015 | 0.2772 | 0.0396 |

On the exact-vector-disjoint test subset, the validation-selected threshold covered 85.45% of rows with 14.96% selective risk. The calibration improves Brier score and the reported ECEs, but changes the multiclass argmax decisions: balanced accuracy fell from 0.6234 to 0.5304 on that subset. The apparent gain in accuracy is not a uniform classification improvement, and isotonic probabilities must not be treated as a safe operational default.

## Interpretation limits

- Raw `predict_proba` values remain model outputs until evaluated against independent held-out labels.
- ECE depends on bin count/strategy and class prevalence. Report the definition and bin counts; read it alongside the Brier score, reliability bins and per-class results.
- Isotonic regression can overfit with limited per-class calibration support. Compare it with sigmoid and multiclass temperature scaling using validation only.
- The training split is group-disjoint for identical 42-feature vectors, but the existing official test is known to contain repeated training vectors and conflicting labels. The final score is therefore an official-split calibration diagnostic, not a clean unseen-vector estimate.
- A post-run exact-vector audit located the official-test overlaps in all three training partitions: fit 5,160 rows (2,645 conflicting labels), calibration 1,632 (764 conflicts), and validation 1,749 (885 conflicts). Total: 8,541 repeated-vector test rows, 4,294 whose test label is absent from the training labels for that vector. Thus the full official-test result is not independent of calibration/validation groups. The 73,791-row feature-disjoint subset has no exact predictor-vector overlap with any training row, but it remains a subset of the same official file, has repeated observations within the test file, and cannot address source/session leakage.
- This experiment fit a new estimator on the fit partition and used its own group-aware calibration protocol. Its scores should not be presented as a direct improvement over the separately saved official-baseline model.
- This experiment concerns UNSW attack-category probabilities only. It does not calibrate the risk heuristic, four-band severity, ATT&CK similarity, Gemini confidence, or mapping correctness.
- Threshold selection optimizes a stated validation risk/coverage objective. A security owner must still choose acceptable operational risk and minimum coverage.

This is preliminary calibration evidence for one newly fit attack-category model, not application-level calibration validation. The saved official baseline model and official metrics remain unchanged. The app's 0.70 Gemini mapping-confidence rule remains uncalibrated and unrelated to this experiment.

For the code-level review of exact-vector group assignment, metric formulas, threshold selection, and deterministic tests, see [CALIBRATION_RESEARCH_INTERPRETATION.md](CALIBRATION_RESEARCH_INTERPRETATION.md).
