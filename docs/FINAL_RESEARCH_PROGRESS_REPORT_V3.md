# TriageMind — Final Research Progress Report v3

**Project:** *TriageMind: An Evidence-Grounded Hybrid Machine Learning and Retrieval-Augmented Framework for Security Alert Triage and MITRE ATT&CK Mapping*  
**Inspection date:** 6 December 2026  
**Scope:** Stages 5–9 and the BoT-IoT/ToN-IoT acquisition blockers. Stages 1–4 were not repeated. The approved synopsis was read but not modified.

## Executive summary

The Stage 5–9 work produced versioned experiment plans, offline tests, synthetic controls, a reproducible failed-SHAP diagnostic, and two passing Streamlit offline user flows. The existing application and research outputs were preserved. The full existing unit suite passed 104/104 tests. The production SQLite database passed a read-only integrity check.

The project is **not complete**. Ablation A3–A5 remain blocked by missing adjudicated queries, authorized paired generations and independent human labels. The SHAP script now imports and computes, but its multiclass additivity check fails, so no attributions are reported. The grounding validator verifies identifiers and literal quotes but does not validate semantic entailment; synthetic cases demonstrated that unsupported interpretations and disproportionate recommendations can pass. Severity validation remains deliberately pending.

No `.env` contents or API keys were read. No Gemini client was constructed and there were zero live or paid API calls. No application source, datasets, model, historical metric, dependency or production database was changed.

## Stage 5 — A1–A5 ablation

The arm definitions were taken from the existing ablation protocol and were not redefined. The audit command reported:

```text
arms={"A1": "PARTIAL", "A2": "COMPONENT_COMPLETE", "A3": "BLOCKED", "A4": "BLOCKED", "A5": "BLOCKED"}
A2_reused_accuracy=0.678132 balanced_accuracy=0.600171 macro_f1=0.476454
A3_adjudicated_queries=0/50 provisional_queries=24
authorized_generation_archive_exists=False archived_files=0 api_calls=0
```

| Arm | Status | Evidence and remaining work |
|---|---|---|
| A1 — full system at task-native outputs | PARTIAL | Existing classifier component and application path exist. No complete paired RAG-generation/independent-annotation archive exists, so full-system outcome is not measured. |
| A2 — ML-only | COMPONENT COMPLETE | Reused the saved official-split result; no model retraining or test-set retuning. Accuracy 0.678132, balanced accuracy 0.600171, macro-F1 0.476454 on 82,332 test rows. This is the flow-classifier component only. |
| A3 — retrieval-only | BLOCKED | Requires at least 50 independently adjudicated behavior queries. Current adjudicated count is 0; the 24-query prior benchmark is provisional and not eligible. |
| A4 — keyword-only retrieval with verifier | BLOCKED | No paired authorized generations or independent claim/action/citation labels. |
| A5 — verifier ablation | BLOCKED | No paired raw and verified generations or human annotations. Raw unverified output must remain shadow-only. |

The A2 metrics are not a measured A1-versus-A2 contribution and do not establish retrieval or generation quality. Official results remain unchanged. Full per-class metrics and confusion matrix remain in the prior result artifact.

Artifacts: [ablation report](../results/ablation_v3/ablation_report.md), [arm metrics/status](../results/ablation_v3/arm_status_and_metrics.json), [audit manifest](../results/ablation_v3/audit_manifest.json), [configuration](../configs/ablation_v3.json), [audit script](../scripts/audit_ablation_v3.py).

## Stage 6 — SHAP explainability

The previous v1 import-path defect was corrected in a new version: the project root is added to `sys.path`. The v2 script loaded the existing fitted Random Forest and preprocessing pipeline, selected three distinct unseen exact-vector test groups per each of ten attack classes, and excluded the 8,541 test rows whose 42-feature vectors occur in training. It did not tune or retrain the classifier.

TreeSHAP returned the expected `(30, 194, 10)` tensor under SHAP 0.53.0, Python 3.13.14, scikit-learn 1.9.1 and NumPy 2.5.3. However, `expected_value + sum(SHAP)` did not reproduce `predict_proba`: the largest absolute difference was **0.0104785**, above the configured `1e-5` tolerance. The SHAP call took about 84.98 seconds. The script stopped before saving explanation arrays, importance tables or plots. These values are not treated as validated explanations.

This confirms the import fix but does not isolate whether the additivity discrepancy comes from SHAP/model-output compatibility, forest path-cover expectations or another model/library interaction. No fallback importance method was substituted because that would answer a different question. A next SHAP attempt should first test a compatible output configuration and pass additivity checks. Interventional SHAP requires background data and SHAP documentation recommends roughly 100–1,000 background samples; its runtime scales with background size, so a full run may exceed 30 minutes and should be estimated/approved before execution ([official TreeExplainer documentation](https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html)).

Artifacts: [SHAP diagnostic](../results/shap_v3/shap_report.md), [diagnostic JSON and hashes](../results/shap_v3/shap_diagnostic.json), [v2 script](../scripts/explain_unsw_shap_v2.py), [configuration](../configs/shap_v3.json). No SHAP explanation output is claimed.

## Stage 7 — Offline Gemini/RAG integration

The actual application `GeminiTriageClient.analyze_logs` method was compiled from its syntax tree rather than importing the module, because module import calls `load_dotenv`. It ran against the real local Enterprise ATT&CK v19.2 corpus using keyword retrieval and a mocked `generate_content` response. The test exercised prompt construction, request fields, local context formatting, response validation, empty retrieval, bounded transient retry, permanent API failure and malformed responses. **The mock is not live Gemini evidence.**

The fixed synthetic PowerShell query returned five lexical candidates, led by T1685.001 “Disable or Modify Windows Event Log”; the canonical PowerShell technique T1059.001 did not appear in the top five. The mocked output could still pass the mechanical validator when it used a retrieved candidate ID/name and an exact input substring. That is a plumbing pass, not a correct ATT&CK mapping or retrieval-quality result. This supports keeping A3 blocked until human relevance labels exist.

The offline runner completed all 14 case executions and wrote the structured results. Its first run then hit a `KeyError: 'case'` in the final Markdown table renderer after the JSON files had been written. The renderer was corrected; the missing summary was generated from the saved JSON, and a supplementary interpretation note was added. The run is not represented as a clean zero-error process exit. No files were overwritten to repair it.

Artifacts: [offline results](../results/gemini_offline_v3/offline_integration_results.json), [report](../results/gemini_offline_v3/offline_integration_report.md), [retrieval relevance note](../results/gemini_offline_v3/retrieval_quality_note.md), [runner](../scripts/run_offline_validation_v3.py), [configuration](../configs/offline_validation_v3.json).

## Stage 8 — Grounding and abstention

Eleven synthetic probes were recorded. The controls rejected malformed JSON, missing required fields, an unretrieved/invalid ID, a wrong technique name and a quote absent from the source log. An empty retrieval returned no mapping. A mapping confidence of 0.20 triggered human review at the existing provisional 0.70 threshold; 0.69 also abstained, 0.70 did not, and 0.95 did not.

Synthetic probes also confirmed that unsupported claims with literal quotes, contradictory log text, an empty observed-evidence list and recommendations beyond the available evidence can pass current structural validation. Identifier existence (A) and literal quote presence (B) therefore do not establish semantic support (C).

No coverage, accepted-set error, selective accuracy, calibration, threshold-selection performance, Cohen’s Kappa or human semantic accuracy is estimable from these fixtures. There are no independent human labels. The 0.70 threshold remains provisional; model-reported mapping confidence is neither calibrated confidence nor operational severity.

Artifacts: [synthetic evaluation JSON](../results/grounding_abstention_v3/synthetic_grounding_abstention_results.json), [corrected summary](../results/grounding_abstention_v3/synthetic_grounding_abstention_report_corrected.md), [case interpretation](../results/grounding_abstention_v3/interpretation_note.md). The first summary renderer displayed `None` for rejected cases; the corrected summary is authoritative, and the original JSON was preserved.

## Stage 9 — Integration and end-to-end tests

The integration impact assessment found that the structured network-flow classifier and log/RAG incident path have distinct units and targets. UNSW attack categories/scores are not four-level severity evidence. No validated transformation joins these paths, so no application code change was justified or made. The risk panel remains a separate provisional heuristic, and the Gemini schema still permits `Informational` in addition to the four synopsis severity bands.

Actual checks:

- Existing test suite: **104 tests passed** (`Ran 104 tests … OK`), output preserved at `results/pipeline_e2e_v3/unittest_output.txt`.
- Streamlit startup and network-flow UI: **PASS**. One official-test row with only 42 predictor columns was uploaded and classified. This is a UI smoke test, not an additional performance estimate or test-set tuning.
- New Incident offline UI: **PASS**. A synthetic failed-login log went through local offline analysis and one report was saved to a temporary SQLite database; the temporary database passed integrity check and was removed.
- Production SQLite: **PASS**. `PRAGMA integrity_check` returned `ok` through a read-only immutable URI. No production database write occurred.
- Gemini: **0 calls**. `.env` loading was replaced by a no-op before app imports in the Streamlit test harness.

These checks do not establish a full integrated live or mocked Gemini UI journey through semantic verification, four-level severity validation and production persistence. The offline incident flow and mock-only Gemini method are tested separately. Streamlit emitted nonblocking bare-mode and `use_container_width` deprecation warnings.

Artifacts: [impact assessment and integration report](PIPELINE_INTEGRATION_V3.md), [network-flow UI results](../results/pipeline_e2e_v3/offline_streamlit_flow_results.json), [offline incident UI results](../results/pipeline_e2e_v3/offline_incident_ui_results.json), [unit test transcript](../results/pipeline_e2e_v3/unittest_output.txt), [test scripts](../scripts/run_pipeline_e2e_v3.py), [incident test script](../scripts/run_incident_ui_e2e_v3.py), [configuration](../configs/pipeline_e2e_v3.json).

## Dataset acquisition blockers

The official UNSW pages report that the BoT-IoT 5% sample has four files, about 1.07 GB and about three million records; they grant academic research use with required citations, while commercial use requires author agreement ([BoT-IoT source](https://research.unsw.edu.au/projects/bot-iot-dataset)). The public page does not enumerate file names or exact download bytes, and the linked SharePoint contents could not be inspected here.

The ToN-IoT page describes `Description_stats_datasets` as part of its dataset release, with feature descriptions and record statistics; academic research use is allowed with citations ([ToN-IoT source](https://research.unsw.edu.au/projects/toniot-datasets)). The current local project folder contains only `train_test_network.csv` (29,902,775 bytes), not that documentation directory. The page does not establish a separate documentation-only download or exact file sizes; the linked SharePoint route was not inspectable. Neither dataset was downloaded. Existing BoT-IoT archives and ToN-IoT data were preserved.

The acquisition manifest records known terms, unresolved details, destinations and the current free-space snapshot: [dataset acquisition manifest](DATASET_ACQUISITION_MANIFEST_V3.md).

## Completion estimate

These are planning estimates, not measured scientific results. To make the overall estimate auditable, the workstreams are weighted as shown:

| Workstream | Estimated complete | Weight |
|---|---:|---:|
| Coding and application implementation | 85% | 35% |
| Executed technical experiments/evaluation | 66% | 35% |
| Documentation and reproducibility | 91% | 15% |
| Independent human validation | 0% | 15% |

Calculation: `0.35×85 + 0.35×66 + 0.15×91 + 0.15×0 = 66.5%`, reported as **about 67% overall**. The 0% human-validation component means no independent human severity/semantic validation is completed; it does not mean no protocol or review-package preparation exists. The prior 72% figure was a rough estimate before this stricter workstream weighting.

## Ten highest-priority pending tasks

1. Diagnose the SHAP output mismatch and only publish global, class-wise and local explanations after multiclass additivity passes.
2. Obtain at least 50 behavior queries with independent ATT&CK labels and family-disjoint partitions; then run A3 without test-set tuning.
3. Independently review actual claim entailment, citations and recommendations; do not equate quote containment with grounding.
4. Obtain authorized, paired generation records and human annotations before A4/A5; retain raw generations in a restricted shadow evaluation.
5. Design a measured fail-closed semantic-support/action-proportionality guard after an application impact assessment.
6. Validate abstention/calibration on separate independently labelled data; do not tune on the official UNSW test set or use severity as a proxy.
7. Establish a reproducible full UI integration test for log → RAG → mocked generation → gates → abstention → temporary persistence.
8. Confirm exact BoT-IoT 5% sample file names/sizes and the ToN-IoT docs-only route/size; obtain the required approval before transfer.
9. Inspect ToN-IoT authoritative feature definitions and update compatibility only when actual definitions support mappings; do not infer feature meanings.
10. Complete the separate synopsis-aligned four-level severity evaluation with suitable evidence and two independent human reviewers; report insufficiency, adjudication and agreement honestly.

## Human involvement still required

- Independent reviewers to adjudicate at least 50 retrieval query/technique relevance labels and real claim, citation and action-support labels.
- Two independent reviewers, followed by adjudication, for the synopsis’s four-level severity cases; insufficient evidence must remain an allowed outcome.
- Human approval of any substantial dataset transfer after the exact objects and sizes are confirmed.
- Human authorization and cost approval before any live Gemini generation; none was done in this phase.
- Approval before a SHAP alternative expected to exceed the 30-minute computation limit.

## Final status

The application is demonstrable for its existing offline incident-analysis and network-flow classifier paths. It is **not ready to be presented as a fully validated end-to-end research system**: SHAP additivity is unresolved, retrieval relevance and semantic grounding lack independent labels, A3–A5 are incomplete, and severity validation remains pending. The official UNSW results remain preserved with their previously documented overlap/conflicting-label limitation.
