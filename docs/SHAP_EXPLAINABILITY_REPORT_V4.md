# UNSW-NB15 Random Forest SHAP Diagnostic V4

**Status: PARTIAL — full-sample additivity gate failed. No explanation arrays, rankings, or figures were published.**

## Question investigated

The v3 run returned a multiclass TreeSHAP tensor of shape `(30, 194, 10)` but its contribution sum differed from `predict_proba` by as much as `0.0104785091`, above the predeclared `1e-5` tolerance. This report tests the same saved Random Forest and the same 30 held-out examples selected under the previous policy (three distinct exact-feature-vector groups per true class, excluding training overlaps).

## Checks and results

| Diagnostic | Result | Interpretation |
|---|---:|---|
| Saved pipeline vs. its classifier `predict_proba` | Maximum difference below `1e-12` | Preprocessing/pipeline output parity passed. |
| Three-row, 10-training-row interventional probability pilot | Maximum additivity error `7.54e-9` | Passed only on this small subset; it was not sufficient to validate all 30 cases. |
| Full 30-row path-dependent/raw TreeSHAP | Maximum error `0.0104785091` | Reproduces the v3 failure. |
| Full 30-row interventional/probability, 10-row background | Maximum error `0.0005999955` | Fails the required tolerance. |
| Full 30-row interventional/probability, 100-row background | Maximum error `0.0005999988` | Fails; increasing the background did not resolve it. Runtime was `54.94` seconds. |
| Same 100-row background with float32 rather than float64 SHAP input | Maximum error `0.0005999987` | Input dtype does not explain the residual. |
| SHAP's parsed internal model probability vs. scikit-learn | Maximum difference about `1e-15` | The parsed ensemble prediction matches; the remaining error is in contribution reconstruction for particular outputs. |

The largest remaining residuals are in **Fuzzers** and **Shellcode**, each about `0.0006`; the worst example is official test row index `252` (zero-based), whose true class is Exploits. The complete classwise and mode diagnostics are in `results/shap_v4/additivity_full_sample_diagnostic_v1.json`.

## Conclusion

The full explanation run stopped before creating explanation artifacts because its required additivity gate failed. The root cause is not conclusively identified. The current evidence rules out preprocessing-output disagreement and float32/float64 conversion as explanations. A class-specific TreeSHAP contribution-path issue is plausible, but the diagnostic does not prove whether the cause is SHAP 0.53.0, scikit-learn 1.9.1, class-weighted multiclass forest handling, or another interaction.

SHAP documentation describes `model_output="probability"` with `feature_perturbation="interventional"` as a supported probability-space explanation, and says the background runtime scales linearly; its suggested background size is roughly 100–1,000 rows ([TreeExplainer API](https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html)). Support for a setting does not override this project's empirical additivity test. The 100-row run was below one minute but failed the project's stricter `1e-5` criterion.

No tolerance was relaxed, no impurity/permutation score was relabeled as SHAP, and no SHAP claim is made from the pilot. The v3 artifacts remain preserved.

## Reproduction

```powershell
.venv\Scripts\python.exe scripts\diagnose_unsw_shap_additivity_v4.py
.venv\Scripts\python.exe scripts\diagnose_unsw_shap_fullsample_v4.py
```

The full explanation script is available at `scripts/explain_unsw_shap_v4.py`; it refuses to save arrays or plots until all 30 rows and all 10 output classes pass the configured `1e-5` additivity check.
