# Calibration and Abstention Audit V4

**Scope:** Saved UNSW attack-category probabilities and the application's ATT&CK mapping-confidence review screen.  
**No fitting, recalibration, test-set tuning, severity scoring, database access, or Gemini call was performed.**

## Independent recalculation

`scripts/verify_calibration_artifacts_v4.py` recomputed multiclass Brier, 15-bin equal-width top-label ECE, macro classwise one-vs-rest ECE, accuracy, balanced accuracy, macro-F1, and—where a frozen threshold exists—coverage, rejection rate, accepted-set accuracy/error from the stored probability rows. It verifies probability row sums, argmax agreement with the saved prediction, and saved threshold flags. Outputs and classwise reliability bins are in `results/calibration_abstention_v4/recalculation_v2/`.

| Saved evaluation | Method | Rows | Brier | Top-label ECE | Macro classwise ECE | Accuracy | Balanced accuracy | Macro-F1 | Coverage / accepted-set error |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| v1 official test | Uncalibrated | 82,332 | 0.378648 | 0.110343 | 0.038881 | 0.677780 | 0.595114 | 0.467581 | No threshold policy in saved uncalibrated rows |
| v1 official test | Isotonic | 82,332 | 0.314130 | 0.060148 | 0.026015 | 0.745567 | 0.514077 | 0.483383 | 84.17% / 17.39% |
| v2 official test | Uncalibrated | 82,332 | 0.378648 | 0.110343 | 0.038881 | 0.677780 | 0.595114 | 0.467581 | No threshold policy in saved uncalibrated rows |
| v2 official test | Isotonic | 82,332 | 0.314130 | 0.060148 | 0.026015 | 0.745567 | 0.514077 | 0.483383 | 84.17% / 17.39% |
| v3 exact-vector-disjoint internal group test | Isotonic | 25,048 | 0.228272 | 0.011767 | 0.003900 | 0.822141 | 0.565221 | 80.28% / 8.55% |

The recalculated v1, v2, and v3 test values match their saved summaries to numerical tolerance. The two v1/v2 CSV files have different file hashes despite matching reported metrics, so they are not described as byte-identical replications. Their metric agreement does not establish independent replication.

### v3 frozen-threshold operating point

The threshold `0.499999421949917` was selected on the v3 validation partition and stored before its internal test evaluation. The saved flags reproduce exactly under that threshold. On the 25,048-row internal group test it held 4,939 rows, covered 20,109 (80.28%), and had accepted-set accuracy 91.45%, balanced accuracy 0.67381, macro-F1 0.69662, and selective error 8.55%.

This is an internal held-out partition from the UNSW training file, grouped by exact 42-feature vector. It is not the official test benchmark and does not establish source/session independence. The validation predictions themselves were not saved, so this independent recalculation cannot reproduce validation Brier-based method selection or independently rederive the threshold from raw validation scores. The existing validation metrics, reliability bins, and frozen-threshold manifest are available for audit, but this limitation remains.

### Interpretation

Isotonic scaling substantially reduced Brier and ECE in the saved evaluations, while balanced accuracy fell. Calibration is therefore not a uniform improvement in classification decisions. In the group-disjoint v3 test, the selected model has moderate macro-F1 but low balanced accuracy; the accepted-set result is conditional on a confidence screen and still contains errors. Rare class support makes per-class estimates unstable.

Official test rows overlap feature vectors with the UNSW training source and include conflicting-label vectors. The v1/v2 scores must remain labelled official-split diagnostics with the documented overlap caveat; they are not independent unseen-vector performance. v3 controls exact-vector crossings only, not other dependence.

## Confidence quantities kept separate

- UNSW `predict_proba` values concern attack-category classification.
- ATT&CK retrieval scores are ranking similarities, not probabilities.
- Gemini ATT&CK mapping confidence is self-reported by the model and has no independent calibration evidence.
- Gemini severity/confidence, the heuristic risk score, and human-assessed severity are different constructs and cannot borrow calibration results from the UNSW classifier.

The current UI uses a provisional 0.70 cutoff on the highest model-reported mapping confidence. Below the cutoff it asks for review; meeting the cutoff does **not** clear the mandatory semantic review warning. The v2 verifier has no machine-accepted output state. The 0.70 value is still an engineering default, not a calibrated decision threshold.

## Prepared ATT&CK abstention evaluation

Created `data/grounding/attack_mapping_abstention_template_v1.csv`, `configs/attack_mapping_abstention_v1.json`, and `scripts/evaluate_attack_mapping_abstention_v1.py`. The evaluator refuses blank/partial labels, duplicate case-condition rows, family leakage, malformed model confidence, and missing independent/adjudicated rationale. It selects any threshold from development rows only under a predeclared minimum-coverage rule, then evaluates the frozen threshold once on evaluation rows. It reports confidence Brier/ECE for emitted mappings, screen coverage/error, insufficient-evidence hold rate, and unnecessary hold rate. “Accepted” in its metrics means passing the confidence screen only; it is not operational approval.

Four synthetic unit tests exercise split leakage, blank-label refusal, development-only threshold selection, and treating a mapping emitted on an insufficient-evidence case as an error. They are evaluator tests, not confidence-calibration results. No human annotation rows exist, so the evaluator has not been run on empirical mapping judgments.

## Reproduction

```powershell
.venv\Scripts\python.exe scripts\verify_calibration_artifacts_v4.py
.venv\Scripts\python.exe -m unittest tests.test_attack_mapping_abstention_v1 -v
```

The verifier refuses to overwrite `results/calibration_abstention_v4/recalculation_v2/`. The ATT&CK evaluator requires a fully reviewed/adjudicated input file and refuses to overwrite its result directory; do not run it on the blank template expecting metrics.

## Remaining limitations

- The v1/v2 official test still has the documented exact-vector overlap and label-conflict caveats.
- V3 internal test metrics are recomputed from saved probabilities, but validation Brier selection and threshold derivation cannot be independently reconstructed without raw validation predictions.
- Isotonic calibration can change argmax labels and reduced balanced accuracy in the saved tests.
- The v3 exact groups do not guarantee independent sources, sessions, or campaigns.
- The app's 0.70 mapping-confidence cutoff remains uncalibrated. No available dataset currently supplies enough independently adjudicated application mapping judgments to test it.
- None of these classification calibration experiments validate LOW/MEDIUM/HIGH/CRITICAL operational severity.
