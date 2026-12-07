# TriageMind — Final Research Progress Report

**Project:** TriageMind: An Evidence-Grounded Hybrid Machine Learning and Retrieval-Augmented Framework for Security Alert Triage and MITRE ATT&CK Mapping  
**Report date:** 6 December 2026  
**Scope:** Tasks A–I from the current implementation instruction. The approved synopsis and Streamlit application were not modified.

## Executive summary

The existing UNSW evaluation protocol is documented, and a new source-IP-grouped five-fold ToN-IoT experiment completed with reproducible out-of-fold results. The full UNSW–ToN feature table and a frozen cross-dataset rule were created; **no cross-dataset model was fit**, because the audit found no verified shared features. BoT-IoT grouped evaluation is blocked because the project contains only the two protected ZIP archives and no extracted processed CSV.

A real UNSW test flow was traced through the actual saved classifier, flow formatter, and local ATT&CK retriever. The trace demonstrates that the application’s network-flow page stops before risk assessment, generated-response grounding, confidence abstention, and incident persistence. A separate exact-vector-disjoint internal calibration/abstention experiment completed without using the official test CSV. A nine-stage local efficiency benchmark recorded five repetitions per stage. The requested unittest suite passed all 104 tests.

SHAP was installed and imported successfully, but its explanation run stopped before data/model loading because the new script could not import the project package. The operation was not retried and permutation importance was not substituted. **Independent human severity annotation and severity validation remain pending.**

## Task status

| Task | Status | Evidence | Remaining limitation |
|---|---|---|---|
| A — Evaluation protocol | COMPLETE | `docs/EVALUATION_PROTOCOL.md` | Protocol documentation does not itself establish validity of every historical result. |
| B1 — ToN-IoT inspection | COMPLETE | Dataset schema, rows, duplicate count, source-IP groups, missingness, and label counts inspected. | Dataset provenance/hash is recorded locally; full release/package completeness was not independently established. |
| B2 — ToN-IoT grouped CV | COMPLETE — VERIFIED EXPERIMENT | Five-fold source-IP grouped CV; 211,043 out-of-fold predictions; zero source-IP crossings; artifacts under `results/ton_iot_grouped/`. | Fold performance varies considerably; 51 source-IP groups create uneven folds. |
| B3 — Cross-dataset feature table | COMPLETE | `results/cross_dataset_v2/feature_table.csv`, covering all 42 UNSW predictors. | 0 verified, 10 unverified, 32 incompatible/no defensible local counterpart. |
| C1 — BoT-IoT inspection | COMPLETE for filesystem inventory | Only `raw.zip` and `Ground Truth.zip` found; no non-ZIP files. | Archive contents were deliberately not read, extracted, or hashed. |
| C2 — BoT-IoT grouped evaluation | BLOCKED | `results/bot_iot/INSPECTION_AND_BLOCKER.md` | No processed CSV outside the protected archives, so schema, groups, labels, and fold feasibility cannot be checked. |
| D1 — Cross-dataset rule | COMPLETE | `results/cross_dataset_v2/RULE.md`, fixed before attempting the training script. | Rule has an empty eligible feature set. |
| D2 — Cross-dataset experiment | BLOCKED at eligibility gate | Training script was attempted once and its existing fail-closed guard rejected the unapproved feature map. | No new cross-dataset model or metrics; no historical outputs changed. |
| E — Pipeline trace | PARTIAL — connected components traced | One real official test row passed through preprocessing, RF prediction, flow formatting, semantic ATT&CK retrieval, and local ID verification; separate trace SQLite is intact. | Risk, generated-response grounding, abstention decision, and app incident DB are not connected to the network-flow route. No Gemini call. |
| F — Calibration and abstention | COMPLETE — VERIFIED EXPERIMENT | Seven-fold exact-feature-group partition from the official training file; validation-selected calibrator and frozen threshold; locked internal group test evaluated once. | Internal group test is not the official benchmark; rare classes and other temporal/session grouping risks remain. |
| G — Explainability | BLOCKED | SHAP 0.53.0 import succeeded; explanation script stopped with an import-path error before loading data/model. | No SHAP outputs. Error was not a SHAP compatibility/Windows issue; no fallback was allowed. |
| H — Efficiency | PARTIAL — component benchmark complete | Nine stages, five recorded repetitions each, CPU/RSS/time, hardware/software context, and separate setup timings. | Synthetic inputs for risk/validator/abstention/offline path; no Gemini latency, Streamlit rendering, concurrency, or full live-app benchmark. |
| I — Final checks | COMPLETE for requested checks | 104/104 unit tests passed; data/model checksums, group splits, outputs, databases, and core artifacts checked read-only. | No Streamlit browser smoke test or full end-to-end application test was performed. |

## A. Evaluation protocol

`docs/EVALUATION_PROTOCOL.md` sets macro-F1 as the primary classification metric and balanced accuracy as secondary, with accuracy, per-class precision/recall/F1, confusion matrices, group definitions, duplicate/conflicting-label reporting, cross-dataset rules, and reproducibility requirements.

The protocol records the seeds actually present in project scripts/configs: UNSW official model-selection seed 42; Random Forest repeats 42–46; exact-vector grouped CV seed 42 with estimator seeds 42–46; comparison seed 42; calibration seed 42; historical ToN-IoT row split seed 42 and source-group split seed 42. The new ToN-IoT grouped-CV and internal calibration runs used seed 42 as frozen in their new configs. Future seeds are not represented as historical runs.

## B. ToN-IoT grouped experiment

### Dataset inspection

- File: `data/datasets/ton_iot/train_test_network.csv`
- Rows/columns: 211,043 / 44
- Missing cells: 0
- Exact complete duplicate rows: 20,569; all were retained.
- Unique source-IP groups: 51; `src_ip` was excluded from model predictors and used only for grouping.
- Binary labels: normal 0 = 50,000; attack 1 = 161,043 (76.3% attack).
- The attack `type` categories are dataset labels, not incident severity labels.
- SHA-256: `26ddc513552de36de6428b2e578efaed2b57504c716dfba847cc0109a64e1974`.

The new fixed method was `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`, with a 200-tree balanced Random Forest and preprocessing fitted inside each training fold. All duplicate records were retained. Zero source-IP groups crossed any fit/held-out boundary.

| Fold | Held-out rows | Held-out source-IP groups | Accuracy | Balanced accuracy | Macro-F1 | Group crossings |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 68,593 | 7 | 0.9960 | 0.9889 | 0.9891 | 0 |
| 2 | 37,331 | 8 | 0.9088 | 0.7612 | 0.8148 | 0 |
| 3 | 34,214 | 8 | 0.9903 | 0.9772 | 0.9848 | 0 |
| 4 | 40,707 | 9 | 0.9059 | 0.9119 | 0.9059 | 0 |
| 5 | 30,198 | 19 | 0.9918 | 0.9904 | 0.9887 | 0 |

Pooled out-of-fold metrics: accuracy **0.9617**, balanced accuracy **0.9231**, macro precision **0.9710**, macro recall **0.9231**, macro-F1 **0.9443**, weighted-F1 **0.9607**. Confusion matrix with rows/columns `[normal, attack]`: `[[42485, 7515], [573, 160470]]`. Normal recall was 0.8497 and attack recall 0.9964.

Fold macro-F1 ranges from 0.8148 to 0.9891. This spread, together with only 51 source-IP groups and uneven held-out group counts, means the pooled metric can hide source-specific instability. This is a source-IP-grouped ToN-IoT experiment; it is not cross-dataset validation and not the official UNSW benchmark.

Artifacts: `configs/ton_iot_grouped_cv_v1.json`, `scripts/evaluate_ton_iot_grouped_cv.py`, and `results/ton_iot_grouped/` (`config_used.json`, `metrics.json`, `fold_metrics.csv`, `fold_class_and_group_counts.csv`, `per_class_metrics_by_fold.csv`, `oof_predictions.csv`, `confusion_matrix_fold_1.csv` through `confusion_matrix_fold_5.csv`, and `confusion_matrix_pooled_oof.csv`).

## C. BoT-IoT availability

The local directory `data/datasets/bot_iot/` contains only:

| File | Bytes |
|---|---:|
| `raw.zip` | 16,707,672,807 |
| `Ground Truth.zip` | 17,874,603,553 |

No processed CSV or non-ZIP file was found. Neither archive was opened, hashed, extracted, or processed. Consequently there are no verified column names, labels, duplicate counts, grouping keys, or group-disjoint metrics. No BoT-IoT training was run.

## D. UNSW–ToN-IoT feature compatibility and transfer

The new table records all 42 UNSW model predictors, local meanings where documented, units and aggregation only where evidence exists, and observed local distributions. It marks 10 possible correspondences `unverified`, 32 fields `incompatible` for a shared mapping because no defensible counterpart exists in the local processed CSV, and **zero** `verified` mappings. Similar names and numerical similarity are not treated as semantic equivalence.

The official ToN-IoT provider page states that processed-feature descriptions and counts are supplied in a `Description_stats_datasets` folder; the local ToN-IoT directory has the processed CSV but not that folder. The provider also describes the network data as Zeek/Bro-derived, while UNSW-NB15 has different flow-generation provenance. These facts support conservative mapping status. See the [official ToN-IoT provider page](https://research.unsw.edu.au/projects/toniot-datasets), the [official UNSW-NB15 page](https://research.unsw.edu.au/projects/unsw-nb15-dataset), and the original ToN-IoT network dataset paper ([Moustafa, 2021](https://doi.org/10.1016/j.scs.2021.102994)).

`results/cross_dataset_v2/RULE.md` was fixed before the experiment attempt. It specifies UNSW training → unseen ToN target, a binary `0=normal / 1=attack` label contract only, train-only imputation, the existing RF parameters, metrics, and a descriptive success criterion. Because no feature is verified, the eligible input set is empty.

The single attempt to run `scripts/train_cross_dataset_baseline.py` stopped at its existing guard with:

> Cross-dataset model training is blocked: the compatibility audit does not authorize transfer training. Candidate mappings must be verified against authoritative definitions and units first.

No rows were fitted and no result was written into the historical `results/cross_dataset/` directory. Its older low transfer scores remain diagnostics using candidate mappings, not evidence of valid cross-dataset generalization.

## E. Actual UNSW network-flow trace

`scripts/trace_unsw_test_row_pipeline.py` used the first row of the official UNSW test CSV (row index 0, source id 1). The saved RF predicted `Fuzzers`; the maximum raw score was 0.4745 and is explicitly uncalibrated. The saved preprocessing transform produced a 1-row encoded representation and the project inference helper returned the same class.

Semantic retrieval on the actual formatted flow context returned five candidates. Their IDs and canonical names existed in the local ATT&CK corpus (including T1190, T1499.001, T1568.003, T1027.016, and T1557.001). This confirms identifier existence only; it does not show these techniques occurred.

| Stage | Result | Connectivity |
|---|---|---|
| Input → saved preprocessing → classifier | Executed | Connected |
| Classifier → flow-to-text → semantic retrieval | Executed | Connected, matching the network-flow page components |
| Candidate ID/name verification | Executed against local ATT&CK corpus | Connected to retrieval |
| Risk scoring | Not run | `NOT_CONNECTED`; risk assessor expects log text and is on the separate incident workflow |
| Generated-response grounding | Not run | `NOT_CONNECTED`; no Gemini response existed |
| Abstention decision | No decision | `NOT_CONNECTED`; retrieval similarity is not explicit mapping confidence |
| Application incident persistence | Not run | `NOT_CONNECTED`; network-flow view does not save an incident |
| Experiment trace persistence | 10 stages in a separate SQLite DB | Trace-harness storage only, not application incident persistence |

Gemini/API calls: 0. The trace database passes SQLite integrity check. `results/pipeline_trace/trace.json` records the full inputs, outputs, timings, and connectivity flags; `results/pipeline_trace/pipeline_trace.sqlite` stores the stage records.

## F. Calibration and abstention on an exact-vector-disjoint internal test

`configs/unsw_calibration_abstention_v3.json` fixed a seven-fold `StratifiedGroupKFold` split over exact 42-feature vectors in the official UNSW training CSV. Four folds were used to fit, one to calibrate, one to select the calibration method/threshold, and one held-out internal group test. The official test CSV was not used. No exact-vector group crossed partitions, and all 10 classes appeared in each partition.

| Partition | Rows | Exact feature groups | Selected class support |
|---|---:|---:|---|
| Fit | 100,195 | 57,797 | Worms 74 |
| Calibration | 25,049 | 14,359 | Worms 19 |
| Validation | 25,049 | 14,444 | Worms 19 |
| Internal group test | 25,048 | 14,440 | Worms 18 |

No duplicate or conflicting-label rows were removed. Conflicting-label feature-vector groups were counted within each partition: fit 1,015 groups / 17,393 rows; calibration 248 / 4,384; validation 253 / 4,364; internal test 256 / 4,387.

Isotonic calibration had the lowest validation multiclass Brier score. The frozen validation threshold was **0.49999942**, selected to minimize accepted-set error subject to a 0.80 minimum validation coverage. The test partition was evaluated after freezing the method and threshold.

| Measure | Uncalibrated internal test | Isotonic internal test |
|---|---:|---:|
| Accuracy | 0.7629 | 0.8221 |
| Balanced accuracy | 0.6982 | 0.5652 |
| Macro-F1 | 0.6122 | 0.5832 |
| Multiclass Brier | 0.2754 | 0.2283 |
| Top-label ECE, 15 bins | 0.0387 | 0.0118 |
| Macro classwise ECE, 15 bins | 0.0239 | 0.0039 |

At the frozen threshold, 20,109 of 25,048 test rows were accepted (80.28%) and 4,939 rejected. Accepted-set accuracy was 0.9145, balanced accuracy 0.6738, macro-F1 0.6966, and selective error 0.0855. Calibration improved Brier/ECE and accuracy in this sample but reduced overall balanced accuracy and macro-F1; it is not a uniformly better classifier. Class-wise scores and confusion matrices are in `results/unsw_calibration_abstention_v3/metrics.json` and the associated CSVs. `Analysis`, `Backdoor`, and `DoS` recall/F1 are low; `Worms` support is only 18, so rare-class estimates are unstable.

The training run emitted scikit-learn warnings at high-threshold curve points where accepted rows contained only one true class. The stored coverage curve retains those points; balanced-accuracy estimates at such points are not comparable. A separate read-only audit recomputed accuracy, balanced accuracy, and macro-F1 from the saved predictions and matched the stored values exactly; it also re-created the split and confirmed zero group crossings, row/label alignment, normalized probabilities, and threshold consistency.

This evaluates attack-category probabilities, not operational severity, ATT&CK applicability, or Gemini confidence. It controls exact predictor-vector reuse but not all session, time, campaign, or source-level dependencies.

## G. Explainability attempt

The environment imports `shap==0.53.0`. No existing SHAP implementation was found. The one run of `scripts/explain_unsw_shap_v1.py` stopped before loading the dataset or model with the exact error:

> ModuleNotFoundError: No module named 'src'

The script inserted the `scripts` directory into its import path but not the project root. This is an implementation/import-path error, not a SHAP or Windows compatibility failure. Per instruction, the failed operation was not retried and no permutation-importance fallback was used. No SHAP result directory or explanation is claimed. The intended method follows the [official SHAP TreeExplainer documentation](https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html), which documents support for scikit-learn Random Forests and multi-output explanation arrays.

## H. Efficiency benchmark

`scripts/benchmark_triagemind_components_v1.py` measured nine local components, five times each after one warmup. Every raw repetition is in `results/efficiency_benchmark_v1/raw_repetitions.csv`; means, sample standard deviations, minima, and maxima are in `summary_statistics.csv`. RSS was measured with Windows PSAPI and Python allocation peaks with `tracemalloc`.

| Stage | Input classification | Mean seconds | SD | Min | Max | Mean CPU % of one core | Mean sampled RSS delta (bytes) |
|---|---|---:|---:|---:|---:|---:|---:|
| Classifier inference, one real test row | Real UNSW test row | 0.290114 | 0.024598 | 0.256643 | 0.321769 | 99.32 | 1,019,904 |
| Risk scoring | Synthetic fixture | 0.000627 | 0.000172 | 0.000508 | 0.000916 | 0.00 | 22,118 |
| Semantic ATT&CK retrieval | Real flow text, local corpus | 0.057551 | 0.015922 | 0.049361 | 0.086004 | 798.63 | 222,003 |
| ATT&CK identifier verification | Real retrieved candidates | 0.000011 | 0.000001 | 0.000010 | 0.000012 | 0.00 | 28,672 |
| Response validator | Synthetic stand-in | 0.000175 | 0.000018 | 0.000150 | 0.000200 | 1,768.53 | 22,118 |
| Abstention helper | Synthetic mapping confidence | 0.000026 | 0.000003 | 0.000024 | 0.000031 | 0.00 | 21,299 |
| SQLite save/read | Synthetic report, experiment DB | 0.010085 | 0.000290 | 0.009793 | 0.010563 | 736.94 | 21,299 |
| Combined classifier → formatter → retrieval | Real UNSW test row | 0.315568 | 0.013331 | 0.307825 | 0.339208 | 620.75 | 912,589 |
| Combined offline parse → abstention check → DB → risk | Synthetic fixture | 0.011664 | 0.001567 | 0.010802 | 0.014457 | 729.31 | 27,034 |

Hardware/software: Windows 11, AMD64 Family 25 Model 117 Stepping 2, 16 logical CPUs, 14,827,769,856 bytes RAM; Python 3.13.14, scikit-learn 1.9.1, NumPy 2.5.3, pandas 3.0.6, Sentence Transformers 6.1.0, FAISS 1.15.1, PyTorch 2.14.1. The saved RF load took 0.823 seconds and local retriever/model/index setup 23.316 seconds; both are excluded from the repeated component times and reported separately.

`STORED STAND-IN – NOT LIVE EXECUTION` is the exact label on the response-validator fixture. It is not a Gemini response. The validation timing checks response structure, retrieved-ID/name membership, and literal quote containment only; it does not establish natural-language entailment. CPU percentages for tiny calls are timer-sensitive and may exceed one core when native libraries use multiple threads. RSS sampling may miss short native-memory peaks. No Streamlit rendering, concurrent user load, Gemini latency, or full end-to-end application benchmark was run. The two combined measurements are explicitly partial local paths, not a complete application test.

## I. Tests, integrity, and preservation

Command executed from the project root:

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'; .\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Result: **Ran 104 tests in 1.569s — OK.** The suite emitted two scikit-learn warnings in selective-metric tests involving one-class subsets; all tests passed. No tests were edited. Bytecode writing was disabled for this run.

Read-only verification also confirmed:

- Current UNSW training CSV hash `bec7dd5ec88dc2a0ccc7a07879d338395ed7421750f675fd0339e07dfe0648fa` matches the pre-existing calibration record.
- Current official UNSW testing CSV hash `734fe6642edf758f7c94d7d9149426b49d202fe8e7bf0bef47392489c3c0a559` matches the pre-existing calibration record.
- Current ToN-IoT CSV hash `26ddc513552de36de6428b2e578efaed2b57504c716dfba847cc0109a64e1974` matches the grouped-run record.
- Current saved Random Forest hash `e4ad7220f970b6fbecfd0a5d41531eb458cc7865ecb8034741f32d7c299fea35` matches the pre-existing performance benchmark record.
- The trace SQLite contains 10 steps and passes `PRAGMA integrity_check`; the efficiency SQLite is separate from the application database and contains 12 synthetic benchmark rows.
- Efficiency raw repetitions contain 45 rows: nine stages × five repetitions. Every summary row reports mean, standard deviation, minimum, and maximum.
- The feature table has exactly 42 rows and only the allowed compatibility statuses; the cross-dataset rule explicitly records the zero-feature eligibility block and a pass/fail criterion.
- Both BoT-IoT ZIP sizes match the filesystem inventory at inspection. Archive contents remain uninspected.
- No Gemini or paid API calls were made; the application database was not used by the trace or efficiency experiment.

The first calibration artifact-print command stopped after a checker attempted to access a nonexistent `confusion_matrix_labels` key (`KeyError: 'confusion_matrix_labels'`). This was a read-only checker-schema error, not an experiment failure. A separate schema-correct audit then verified saved rows, labels, probabilities, threshold, exact-group crossings, and recomputed primary metrics without rerunning the model.

## New files and outputs

- `docs/EVALUATION_PROTOCOL.md`
- `configs/ton_iot_grouped_cv_v1.json`
- `scripts/evaluate_ton_iot_grouped_cv.py`
- `results/ton_iot_grouped/` — `config_used.json`, `metrics.json`, `fold_metrics.csv`, `fold_class_and_group_counts.csv`, `per_class_metrics_by_fold.csv`, `oof_predictions.csv`, `confusion_matrix_pooled_oof.csv`, and `confusion_matrix_fold_1.csv` through `confusion_matrix_fold_5.csv`.
- `results/cross_dataset_v2/feature_table.csv`
- `results/cross_dataset_v2/RULE.md`
- `results/bot_iot/INSPECTION_AND_BLOCKER.md`
- `scripts/trace_unsw_test_row_pipeline.py`
- `results/pipeline_trace/trace.json`
- `results/pipeline_trace/pipeline_trace.sqlite`
- `configs/unsw_calibration_abstention_v3.json`
- `scripts/run_unsw_calibration_abstention_v3.py`
- `results/unsw_calibration_abstention_v3/` — `config_used.json`, `frozen_threshold.json`, `split_class_counts.csv`, `coverage_accuracy_curve.csv`, `validation_reliability_bins.csv`, `internal_test_reliability_bins.csv`, `internal_group_test_predictions.csv`, `confusion_uncalibrated.csv`, `confusion_isotonic.csv`, `internal_test_reliability_diagram.png`, and `metrics.json`.
- `scripts/explain_unsw_shap_v1.py` — created, but the one execution was blocked as documented above; no SHAP output files exist.
- `scripts/benchmark_triagemind_components_v1.py`
- `results/efficiency_benchmark_v1/benchmark_report.json`
- `results/efficiency_benchmark_v1/raw_repetitions.csv`
- `results/efficiency_benchmark_v1/summary_statistics.csv`
- `results/efficiency_benchmark_v1/validator_fixture.json`
- `results/efficiency_benchmark_v1/benchmark.sqlite3`
- `docs/FINAL_RESEARCH_PROGRESS_REPORT.md` — this report.

New experiment scripts refuse existing output folders/files to protect results. Reproduction should use a new versioned output target; do not remove or overwrite these artifacts.

## Remaining work for final submission

1. Resolve authoritative ToN-IoT feature definitions/units and update the mapping in a separately versioned audit before attempting cross-dataset transfer again.
2. Obtain an already-extracted, documented, suitably small BoT-IoT processed CSV before deciding whether its group-disjoint experiment is scientifically feasible; do not process the protected archives under this task.
3. Fix the SHAP script import path in a new version and run TreeSHAP on the planned unseen-vector sample; the present SHAP attempt produced no explanations.
4. Keep the ToN-IoT fold variability and UNSW rare-class errors visible in the research interpretation; do not use accuracy alone.
5. Perform a real Streamlit smoke test and, if authorized later, validate the genuinely connected Gemini flow without exposing keys or making unapproved paid calls.
6. Resume the separate human severity research only when a suitable evidence-rich alert-level dataset and independent human reviewers are available. Two-reviewer labels, Cohen's Kappa, adjudication, and independent severity-model validation remain pending and are not covered by the ML calibration experiment here.

## Overall conclusion

The core offline components now have improved reproducibility, an actual source-grouped ToN-IoT evaluation, a separate exact-vector-disjoint calibration study, a real component trace, and repeated local efficiency measurements. The project still does not have a valid cross-dataset feature contract, a BoT-IoT grouped experiment, a completed SHAP result, a full live application integration test, or independent human severity validation. No result in this report should be read as completing the four-level severity research requirement.
