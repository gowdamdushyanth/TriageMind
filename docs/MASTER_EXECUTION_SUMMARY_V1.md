# TriageMind Master Execution Summary V1

As of 7 December 2026.

## Stage status

| Stage | Status | Evidence | Remaining |
|---|---|---|---|
| 1 BoT-IoT | COMPLETE_LIMITED | Frozen RF/DT binary temporal experiment and verified predictions | Class imbalance; not severity or session-disjoint evidence |
| 2 SHAP | PARTIAL | Fixed-sample additivity diagnostics | Frozen tolerance fails; no attribution results |
| 3 Adversarial | COMPLETE_LIMITED | 42/42 synthetic cases passed | No live Gemini resistance claim |
| 4 Grounding | PARTIAL | Evidence-linked v2 verifier and offline UI test | Human semantic review pending |
| 5 ATT&CK retrieval | PARTIAL | 50 scenarios; four methods; Recall@K/MRR | Provisional mappings; reviewer adjudication pending |
| 6 Gemini pilot | BLOCKED_API_APPROVAL | Synthetic pilot and approval request prepared | Zero live calls pending explicit approval |
| 7 Ablation | PARTIAL | A2 classifier; A3 provisional retrieval; A4/A5 fixtures | Paired human/live quality evidence missing |
| 8 Calibration/abstention | PARTIAL | Saved metrics recalculated; evaluator tests pass | No human mapping labels; severity not calibrated |
| 9 Cross-dataset | BLOCKED_DATA | ToN-IoT table and 42-feature compatibility matrix audited | Zero verified shared features |
| 10 Integration | COMPLETE_LIMITED | Both offline Streamlit journeys pass; 124 tests pass | Mocked generation; no semantic validation |
| 11 Performance | COMPLETE_LIMITED | 13 stages, 30 repetitions each; setup separated | One-machine synthetic workloads; no Gemini latency |
| 12 Final report | PARTIAL | V4 report, six traceable figures, inventory created | SHAP explanations and human evaluation pending |

## Key verified results

- UNSW grouped RF: Macro-F1 0.597964, balanced accuracy 0.690393. DT: 0.604666 and 0.592376. DT is higher on Macro-F1; RF on balanced accuracy. This is five-fold exact-vector-grouped CV within the training CSV, not official test or session holdout.
- BoT-IoT temporal test RF: Macro-F1 0.696991, balanced accuracy 0.996663. DT: 0.507851 and 0.993841. The test has 615 Normal and 11,079,436 Attack rows; the always-Attack baseline accuracy is 0.999944.
- ATT&CK evaluation MRR (25 cases): keyword 0.4624, semantic 0.7567, weighted hybrid 0.6640, RRF 0.7507. Expected mappings remain provisional.
- Adversarial verifier: 42 synthetic cases, 10 rejected, 32 review-required, zero machine-accepted.
- Both offline UI journeys passed; zero Gemini calls and zero production SQLite writes.
- Repository tests: 124 passed.

The approved synopsis does not define a weighted completion formula. No new percentage is asserted. Technical test success is not independent research validation.

## Immediate actions

1. Complete independent, evidence-supported severity review; adjudicate and preserve insufficient-evidence outcomes.
2. Independently adjudicate the ATT&CK retrieval cases and run the locked evaluator.
3. Obtain explicit approval before any Gemini API request and independently assess its outputs.
4. Resolve the SHAP additivity failure before publishing explanations.
5. Obtain authoritative ToN-IoT feature definitions before cross-dataset training.

Detailed results and limitations are in docs/FINAL_RESEARCH_PROGRESS_REPORT_V4.md. Stage evidence is in docs/MASTER_EXECUTION_TRACKER_V1.md.
