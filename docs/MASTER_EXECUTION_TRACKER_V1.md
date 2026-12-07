# TriageMind Master Execution Tracker V1

**Project:** TriageMind: An Evidence-Grounded Hybrid Machine Learning and Retrieval-Augmented Framework for Security Alert Triage and MITRE ATT&CK Mapping  
**Execution opened:** 7 December 2026  
**Controlling specification:** approved 2026–27 synopsis  
**Preservation:** historical results, datasets, archives, models, application database, and synopsis are read-only inputs unless a task explicitly creates a versioned output.

## Status definitions

- `COMPLETE_VERIFIED`: executed and checked against reproducible artifacts.
- `COMPLETE_LIMITED`: completed within a stated scope, with material scientific limitations.
- `PARTIAL`: some implementation or evidence exists; required work remains.
- `BLOCKED_RESOURCE`: resource preflight prevents safe execution.
- `BLOCKED_HUMAN_REVIEW`: independent human input is required and absent.
- `BLOCKED_API_APPROVAL`: live/billable API execution awaits explicit approval.
- `BLOCKED_DATA`: required data, source documentation, or provenance is unavailable.
- `FAILED`: an attempted stage did not complete; the failure and preserved artifacts are recorded.

## Stage tracker

| Stage | Previous status | Current status | Work performed in this execution | Evidence / outputs | Remaining limitation |
|---|---|---|---|---|---|
| 1. BoT-IoT binary classification | BLOCKED_RESOURCE | COMPLETE_LIMITED - frozen binary temporal experiment executed and independently checked | Streamed the existing raw archive, produced the exact frozen train-only sample, fitted both frozen models, evaluated complete natural validation/test partitions, and verified saved predictions/metrics/hashes. | `docs/BOT_IOT_BINARY_CLASSIFICATION_REPORT_V2.md`; `configs/bot_iot_binary_training_v1.json`; `scripts/train_bot_iot_binary_v1.py`; `scripts/verify_bot_iot_binary_v1.py`; `results/bot_iot_binary_v1/run_001/`. | Results are flow-label performance, not severity; extreme imbalance and 25/26 sample UTC-hour coverage remain limitations. Historical resource blocker is preserved. |
| 2. SHAP explainability | PARTIAL - v3 additivity failed | PARTIAL - full-sample v4 additivity still fails | Reproduced v3 error; tested interventional probability TreeSHAP with different backgrounds and input dtypes; stopped before publishing any explanations. | `docs/SHAP_EXPLAINABILITY_REPORT_V4.md`; `results/shap_v4/additivity_full_sample_diagnostic_v1.json`; `results/shap_v4/full_explanations_v1_blocker.json`. | Fuzzers/Shellcode residual about 0.0006 exceeds 1e-5. Specific library/model root cause remains unresolved; global/local SHAP remains blocked. |
| 3. Adversarial input testing | PARTIAL - 11 synthetic probes | COMPLETE_LIMITED - 42 deterministic synthetic cases; rerun 004 also passed | Added 31 scenarios beyond the historical probes; reran parser, local retrieval, legacy validator, v2 verifier and deterministic mocks. | `docs/ADVERSARIAL_TESTING_REPORT_V1.md`; `results/adversarial_v1/run_003/` and `run_004/`. | No live Gemini susceptibility claim; synthetic mock coverage only. |
| 4. Grounding/verification | PARTIAL — structural checks only | PARTIAL — evidence-linked v2 implemented, semantic review pending | Added JSON-encoded untrusted-input prompt, claim-level source references, local/retrieved ATT&CK checks, fail-closed `REVIEW_REQUIRED`, contradiction/action flags, shadow archive, and UI review warnings. | `docs/GROUNDING_VERIFICATION_DESIGN_V2.md`; `docs/GROUNDING_VERIFICATION_EVALUATION_V2.md`; `src/ai/prompt_builder_v2.py`; `src/ai/grounding_verifier_v2.py`; v2 Gemini client/UI tests. | Mechanical reference checks do not establish semantic entailment; human evaluation and real-model behavior remain pending. |
| 5. ATT&CK retrieval benchmark | PARTIAL ? provisional 24-query benchmark | PARTIAL ? 50-case provisional family-disjoint benchmark executed | Preserved historical 24; added 26 scenarios; froze 25 development/25 evaluation families; ran four methods with local-only pinned corpus/model; independently recomputed metrics; checked blinded forms. | `docs/ATTACK_RETRIEVAL_BENCHMARK_V2.md`; `configs/attack_retrieval_v3.json`; `scripts/evaluate_attack_retrieval_v3.py`; `data/grounding/attack_retrieval_v3/`; `results/attack_retrieval_v3/run_001/`. | Expected mappings remain researcher-curated and unadjudicated; 25-case test and sparse categories; no final retrieval claim until independent review/adjudication. |
| 6. Gemini live evaluation preparation | BLOCKED_API_APPROVAL for live calls | BLOCKED_API_APPROVAL ? pilot prepared, live call blocked | Inspected source/config without `.env`; identified `gemini-3.8-flash`, local `google-genai` 2.29.0; validated config object offline; prepared 10 synthetic cases, paired 20-request design, metric plan, token limits and current cost estimate. | `docs/GEMINI_LIVE_EVALUATION_APPROVAL_REQUEST_V1.md`; `configs/gemini_pilot_v1.json`; `data/grounding/gemini_pilot_v1/cases.jsonl`. | No live calls until explicit model/case/request-count/spend approval and account hard cap. Price and availability must be rechecked at execution. Human scoring/adjudication also pending. |
| 7. A1?A5 ablation | PARTIAL | PARTIAL ? updated arm audit; offline A4/A5 fixture evidence reused | Reconciled frozen protocol with current artifacts; A3 advanced to provisional 50-case results; A4 keyword+mock+verifier and A5 paired raw-mock/verifier path verified from run003; A2 reused without rerun. | `docs/ABLATION_STATUS_V4.md`; `results/ablation_v4/ablation_status.json`; referenced A2/A3/adversarial/E2E outputs. | No independent A3 mapping judgments, authorized paired generation or human quality labels; no component quality contribution can yet be estimated. |
| 8. Calibration and abstention | PARTIAL ? UNSW-only preliminary | PARTIAL ? saved probability audits verified; ATT&CK evaluator prepared but no labels | Independently recomputed metrics from v1/v2 official-test probability rows and v3 exact-vector-disjoint internal test; added fail-closed evaluator/template for independently adjudicated mapping confidence. | `docs/CALIBRATION_ABSTENTION_AUDIT_V4.md`; `scripts/verify_calibration_artifacts_v4.py`; `results/calibration_abstention_v4/recalculation_v2/`; `scripts/evaluate_attack_mapping_abstention_v1.py`; `data/grounding/attack_mapping_abstention_template_v1.csv`. | Official test overlap remains; v3 validation raw probabilities unavailable; UI 0.70 model-reported ATT&CK confidence cutoff uncalibrated; no empirical human mapping labels or severity calibration. |
| 9. ToN-IoT documentation/cross-dataset research | BLOCKED_DATA for transfer | BLOCKED_DATA - updated 42-feature audit confirms 0 verified shared predictors | Rechecked local file/hash/schema/class counts; inspected official provider documentation and its Description_stats_datasets claim; attempted the linked SharePoint folder but browser access failed; produced a complete 42-row v4 matrix without promoting name matches. | `docs/CROSS_DATASET_FEATURE_COMPATIBILITY_V4.md`; `configs/cross_dataset_v4.json`; `scripts/build_cross_dataset_v4_compatibility.py`; `results/cross_dataset_compatibility_v4/`. | Official feature-definition folder/file formats/sizes could not be inspected; 10 candidates remain unverified and 32 have no local counterpart; transfer training remains scientifically blocked. |
| 10. Application integration | PARTIAL | COMPLETE_LIMITED - offline incident and flow journeys pass; 124 repository tests pass | Added local ATT&CK ID gate for flow candidates; page-scoped flow journey and mocked incident/log journey ran with temporary/no production storage. | `docs/APPLICATION_INTERFACE_CONTRACT_V1.md`; `results/pipeline_e2e_v5/run_001/`, `run_002/`; `scripts/run_network_flow_journey_v1.py`. | Offline software-path evidence only; no semantic, human or live Gemini validation. |
| 11. Performance/efficiency | PARTIAL | COMPLETE_LIMITED - 13 offline stages ? 30 repetitions | Extended component coverage to connected incident and flow journeys; recorded warm/cold setup, latency and sampled memory. | `docs/PERFORMANCE_BENCHMARK_PROTOCOL.md`; `scripts/benchmark_master_workflows_v1.py`; `results/performance_master_v1/`. | One machine, small fixtures, no production workload or live Gemini latency. |
| 12. Final figures/report/inventory | PARTIAL | PARTIAL - report, six figures and inventory prepared; human research gates remain | Reconciled synopsis and result evidence; produced V4 report, summary, six figures and artifact inventory; ran final tests and integrity checks. | `docs/FINAL_RESEARCH_PROGRESS_REPORT_V4.md`; `docs/MASTER_EXECUTION_SUMMARY_V1.md`; `results/master_execution_v1/figures_v2/`; `results/master_execution_v1/final_artifact_inventory.json`. | Severity/retrieval/grounding human evaluation, live Gemini approval, SHAP additivity and cross-dataset feature guide remain pending. |

## Initial repository and safety snapshot

- The project inventory contained 1,606 tracked-by-file-list entries outside datasets, models, virtual environments, caches, and database files at initial inspection; original research assets remain in their existing locations.
- Existing master tracker/status output did not exist before this execution.
- Current BoT-IoT training protocol is frozen, and the full archive/data-quality audit is complete. The protocol still requires at least 6 GB available physical RAM before fitting; this guard is retained.
- Initial 7 December resource check: available RAM `6,693,408,768` bytes; total RAM `14,827,769,856` bytes; free C: disk `313,121,853,440` bytes. Recheck immediately before every heavy stage.
- No application code, source dataset, historical model/result, approved synopsis, production database, `.env`, or API secret has been read or modified by this tracker creation.

## Execution log

### 7 December 2026 — Initial inspection

- Read the master execution request, frozen BoT-IoT configuration and feasibility summary, BoT-IoT experiment protocol, archive preflight, full data-quality report, latest research progress report, stages 1–4 report, and latest grouped UNSW comparison report.
- Confirmed no BoT-IoT training script exists; existing feasibility/audit scripts and full audit outputs are present.
- Verified current training source metadata against the frozen config before planning execution. No model fit has started at this checkpoint.
- Commands: read-only PowerShell `Get-Content`, `rg --files`, file metadata queries, and resource queries. Full BoT-specific command and result will be added after execution.


### 7 December 2026 - Stage 1: BoT-IoT binary experiment

- Reconciled the new execution config with the frozen protocol, then streamed all 73,370,443 rows directly from the existing `raw.zip`; no archive extraction or Ground Truth access occurred.
- Exact train sample: 500,000 rows (8,576 Normal + 491,424 Attack); selected Attack sample covers 25 of 26 observed UTC-hour bins. Frozen 12 predictors, hash sample, temporal cutoffs, preprocessing and model parameters were preserved.
- Available RAM before the first fit was 6,796,230,656 bytes; conservative estimated requirement including a 1 GiB reserve was 3,044,981,078 bytes. Peak working set was 1,472,921,600 bytes. Both frozen models fit on the identical sample.
- Test Random Forest: Accuracy 0.999830, Macro-F1 0.696991, balanced accuracy 0.996663; confusion matrix `[[611, 4], [1875, 11077561]]`. Test Decision Tree: Accuracy 0.994186, Macro-F1 0.507851, balanced accuracy 0.993841; confusion matrix `[[611, 4], [64411, 11015025]]`.
- Independent verifier passed all 29 listed artifact hash/size checks and recomputed confusion matrices, class metrics and pooled scores from 22,031,178 row-level predictions/probabilities. The output status counters were reconciled against final metrics; original model results were not overwritten.
- Commands: `.venv\Scripts\python.exe scripts\train_bot_iot_binary_v1.py`; `.venv\Scripts\python.exe scripts\verify_bot_iot_binary_v1.py`; `py_compile` for both scripts.
- Reproduction: preserve `run_001`; for another run, use a new config/output path and the same frozen source config. Do not reuse the existing output directory.
- Limitation: this is testbed network-flow attack classification, not alert severity; later-time split does not establish unseen-session generalization, and the hash sample is not time-stratified.


### 7 December 2026 - Stage 2: SHAP additivity diagnosis

- Re-read the v3 report, prior script/config, saved model pipeline and runtime versions (SHAP 0.53.0, scikit-learn 1.9.1, NumPy 2.5.3). The saved model has 200 trees, ten outputs and 194 encoded inputs.
- Reproduced the path-dependent/raw full-sample error exactly: maximum `0.0104785091`. A 3-row/10-background interventional probability pilot passed (`7.54e-9`) but was rejected as insufficient evidence for the 30-row sample.
- On all 30 preserved train-disjoint examples, interventional probability TreeSHAP with 10 and 100 training-only background rows still failed (`0.0005999955` and `0.0005999988`). Float32 input produced the same failure. The error is isolated to Fuzzers and Shellcode. SHAP's parsed ensemble probabilities match scikit-learn to about `1e-15`.
- No SHAP values, importance tables or plots were emitted. Exact classwise diagnostics and the blocker are retained in `results/shap_v4/`; full explanation script fails closed at the required `1e-5` tolerance.
- Commands: `.venv\Scripts\python.exe scripts\diagnose_unsw_shap_additivity_v4.py`; `.venv\Scripts\python.exe scripts\diagnose_unsw_shap_fullsample_v4.py`; Python compilation of the added SHAP scripts.
- Limitation: the diagnostic rules out pipeline parity and input dtype as explanations, but does not prove the underlying library/model root cause. Human review remains pending.


### 7 December 2026 - Stages 3-4: adversarial tests and grounding v2

- Built a deterministic suite of 42 synthetic scenarios: the 11 historical grounding probes and 31 new cases covering prompt injection, ATT&CK identifier abuse, missing/contradictory evidence, unsupported claims/actions, metadata injection, and malformed output. The suite exercised the existing offline parser, actual local ATT&CK keyword retrieval (corpus 19.2), legacy v1 validation, and v2 verification with mocked generations. No model weights, external service, or network request was used.
- Suite results: 42/42 expected fixture outcomes; legacy v1 accepted 35 and rejected 7; 33 deliberately unsafe narrative fixtures were accepted by its mechanical checks; v2 rejected 10 malformed/untraceable cases and held 32 in `REVIEW_REQUIRED`; v2 has no machine acceptance state. Six prompt-injection cases yielded no mock output accepted, which does not measure real Gemini resistance.
- Added an evidence-linked v2 prompt/response path. Log facts, claims, hypotheses, actions and ATT&CK candidates have request-local references; invalid references reject. Otherwise valid output stays review-required because semantic entailment, severity, and model confidence are not independently validated. Selected contradictions, absolute/causal/absence claims, suspicious indicators/timestamps, low mapping confidence, and high-impact actions are flagged with known lexical limits.
- Gemini raw output is archived only after user opt-in in a separate ignored shadow directory. The New Incident and saved Analysis screens state review is required; the 0.70 mapping threshold does not clear that review. Module import no longer loads `.env`; credential loading is within online-client construction.
- Commands: `py_compile` for v2 modules, client, UI, runner and tests; `.venv\Scripts\python.exe -m unittest tests.test_grounding_verifier_v2 tests.test_gemini_client_grounded_v2 tests.test_adversarial_triagemind_v1 -v` (15 passed); `.venv\Scripts\python.exe scripts\run_adversarial_triagemind_v1.py --output-directory results\adversarial_v1\run_003` (42 passed).
- Outputs: `docs/ADVERSARIAL_TESTING_REPORT_V1.md`, `docs/GROUNDING_VERIFICATION_DESIGN_V2.md`, `docs/GROUNDING_VERIFICATION_EVALUATION_V2.md`; `src/ai/prompt_builder_v2.py`; `src/ai/grounding_verifier_v2.py`; updated Gemini client, shadow trace, Streamlit views and `.gitignore`; two new test modules; `results/adversarial_v1/run_003/`.
- Limitations: fixture mismatch counts are harness checks, not empirical false-positive/false-negative rates. Semantic human labels and live Gemini evaluation remain pending. No raw user data was used; no `.env` value or database was read; no Gemini API calls occurred.

## Updating this tracker

After each stage, update both this table and `results/master_execution_v1/phase_status.json` with actual commands, changed files, test results, metrics, limitations, and reproduction instructions. Do not treat a planned or blocked run as a completed experiment.

### 7 December 2026 ? Stage 5: ATT&CK retrieval benchmark v3

- Preserved `results/attack_retrieval_v2/` and prepared 50 scenarios: the historical 24 plus 26 new behaviors, split into 25 development and 25 evaluation cases. The 50 technique families are disjoint across splits; all expected mappings remain explicitly provisional.
- Loaded the local ATT&CK Enterprise 19.2 corpus (697 active techniques; SHA-256 `DC1639CAA5501D720E280CF1CBD8F8BE009884A0C9B3E6E9ED9D0C25166C3D8F4`) and pinned local SentenceTransformer revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` in offline mode. No external model fetch or Gemini call occurred.
- Evaluation-split Recall@10 / MRR: keyword 0.68 / 0.4624; semantic 0.96 / 0.7567; hybrid 0.84 / 0.6640; RRF 1.00 / 0.7507. Semantic had the strongest MRR; RRF retrieved all provisional expected IDs by rank 10. These are descriptive results against researcher mappings, not independent validation. Top-10 misses: keyword 8/25, semantic 1/25, hybrid 4/25, RRF 0/25.
- Independently recomputed Recall@1/3/5/10 and MRR from saved `query_results.csv`; results match the run summary. Verified both reviewer forms have the same 50 IDs in different orders and all response fields blank; verified zero family crossings.
- Reviewer package: `data/grounding/attack_retrieval_v3/reviewer_1.csv`, `reviewer_2.csv`, `reviewer_instructions.md`; answer key is isolated under ignored `data/grounding/private/attack_retrieval_v3/`.
- Commands: `.venv\Scripts\python.exe -m py_compile scripts\evaluate_attack_retrieval_v3.py`; with `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`, `.venv\Scripts\python.exe scripts\evaluate_attack_retrieval_v3.py`; independent CSV-based metric and reviewer-package checks.
- Limitation: query authors used the same corpus to formulate provisional targets and behavior text, creating potential benchmark circularity. The evaluation contains 25 cases and sparse per-category slices. Independent review and adjudication are required before final retrieval validation.

### 7 December 2026 ? Stage 6: Gemini pilot preparation (no live call)

- Inspected application source and dependency metadata without reading `.env`; model ID is `gemini-3.8-flash`, local `google-genai` is version 2.29.0. A local SDK configuration type check passed for JSON output, temperature 0, output ceiling 2,048 and low thinking level. This does not test remote model acceptance.
- Prepared ten fully synthetic cases and a paired three-condition design. LLM-only and RAG require 20 generation requests total; RAG+verifier is a deterministic pass over the same RAG response and costs no additional call. Retries and parallel calls are prohibited in the proposed harness.
- Token ceilings: 12,000 input and 2,048 output tokens per generation. At the Standard paid rates shown by Google's pricing documentation on 7 Dec 2026, the bound is $0.3336 through 31 Dec 2026, or $0.6672 from 1 Jan 2027. A proposed $2.00 spend cap is stated in the written approval request. Refresh pricing and availability immediately before a future authorized run.
- Offline case/config checks passed (10 unique cases, all marked synthetic, no severity labels, 20 planned calls, zero calls made).
- Files: `configs/gemini_pilot_v1.json`; `data/grounding/gemini_pilot_v1/cases.jsonl`; `docs/GEMINI_LIVE_EVALUATION_APPROVAL_REQUEST_V1.md`.
- No API call occurred. Live evaluation remains blocked pending explicit approval of model, synthetic inputs, exact request count, online transmission, and a spend cap. Independent review of future output remains required.

### 7 December 2026 ? Stage 7: A1?A5 ablation reconciliation

- Re-read the frozen matrix and ablation protocol; did not redefine arms or repeat A2 official-test inference.
- Reconciled A1 as partial, A2 as a completed classification component only, A3 as a 50-query provisional retrieval experiment with zero independent labels, A4 as keyword retrieval plus mocked output and v2 verification in the 42-case adversarial run, and A5 as paired mock raw-output/verifier records in its shadow archive.
- A4/A5 evidence is technical offline fixture execution only; no human quality effect, live Gemini result, or A1-vs-A4 component contribution is claimed.
- Created `docs/ABLATION_STATUS_V4.md` and `results/ablation_v4/ablation_status.json`. No model, official result, or protocol was changed.
- Limitations: A3 awaits reviewers; A1/A4/A5 require authorized paired generations and independent annotations. Metrics remain on their native tasks and are not combined.

### 7 December 2026 ? Stage 8: calibration and abstention audit

- Recomputed Brier, 15-bin top-label ECE, macro classwise ECE, accuracy, balanced accuracy, macro-F1, and frozen-threshold selective metrics from saved predictions in calibration v1/v2 (82,332 official-test rows each) and v3 (25,048 exact-vector-disjoint internal group-test rows). Probability sums, argmax predictions, and frozen threshold flags passed. Results match saved metric summaries.
- Official test isotonic scores: Brier 0.314130, top-label ECE 0.060148, macro classwise ECE 0.026015, balanced accuracy 0.514077, macro-F1 0.483383. Uncalibrated balanced accuracy was 0.595114. Isotonic improved probability metrics while reducing balanced accuracy.
- v3 isotonic internal group-test: Brier 0.228272, top-label ECE 0.011767, macro classwise ECE 0.003900, balanced accuracy 0.565221, macro-F1 0.583234. At the pre-frozen threshold 0.49999942, coverage was 80.28%, rejection 19.72%, accepted-set error 8.55%.
- Prepared the independent ATT&CK mapping-confidence evaluator/config/template. Four synthetic unit tests pass. It refuses blank labels and split leakage and keeps the app's 0.70 threshold distinct from severity. No empirical annotation file exists; it was not run on human data.
- Outputs: `docs/CALIBRATION_ABSTENTION_AUDIT_V4.md`; `scripts/verify_calibration_artifacts_v4.py`; `results/calibration_abstention_v4/recalculation_v2/`; `configs/attack_mapping_abstention_v1.json`; `data/grounding/attack_mapping_abstention_template_v1.csv`; evaluator script and tests.
- Limitations: v1/v2 are official-test diagnostics with exact-vector overlap; v3 is from the training source and exact-vector grouping is not source/session grouping. Raw validation probabilities are unavailable, preventing independent reproduction of v3 Brier selection/threshold derivation. No result calibrates Gemini confidence or severity.

### 7 December 2026 - Stage 9: ToN-IoT documentation and compatibility

- Rechecked the local `train_test_network.csv`: 29,902,775 bytes, SHA-256 `26ddc513552de36de6428b2e578efaed2b57504c716dfba847cc0109a64e1974`, 211,043 records, 44 columns, and the recorded ten-class support.
- Inspected the official UNSW ToN-IoT provider page. It names `Description_stats_datasets` as the source of processed-feature definitions and statistics and describes the heterogeneous network/testbed source. Its SharePoint download link returned an access error in browser inspection. No archive file listing, file sizes/formats, or second data download occurred. Academic-use terms were recorded from the provider page.
- Built a 42-row compatibility matrix; 10 candidates remain unverified and 32 have no defensible local-header counterpart. Zero shared predictors are verified; no model was trained.
- Commands: `.venv/Scripts/python.exe -m py_compile scripts/build_cross_dataset_v4_compatibility.py`; `.venv/Scripts/python.exe scripts/build_cross_dataset_v4_compatibility.py`.
- Outputs: `docs/CROSS_DATASET_FEATURE_COMPATIBILITY_V4.md`, `configs/cross_dataset_v4.json`, `scripts/build_cross_dataset_v4_compatibility.py`, and `results/cross_dataset_compatibility_v4/`.
- Limitation: obtain the provider's feature guide through an authorized human source route before reconsidering transfer training. Do not infer equivalence from names or distributions.


### 7 December 2026 - Stage 10: offline application integration

- Extended the network-flow path with a deterministic local-corpus identifier membership gate. Candidates whose IDs are absent from the local ATT&CK corpus are withheld; surviving candidates are still explicitly described as contextual and semantically unverified.
- Added a candidate-ID verifier unit test; all six network classifier tests passed.
- Added scripts/run_network_flow_journey_v1.py and results/pipeline_e2e_v5/run_001/. A page-scoped Streamlit run used one official UNSW test flow, the saved 42-feature classifier, the real local ATT&CK corpus and keyword retrieval. One row was classified; five candidate IDs were checked and displayed with relevance caveats. The production database hash was unchanged. Gemini, .env, embedding-model startup/download and production writes were not used.
- Re-ran scripts/run_incident_ui_e2e_v4.py with a new output argument and isolated output at results/pipeline_e2e_v5/run_002/. Synthetic log -> parser/IOC -> local retrieval -> mocked generation -> v2 verifier -> visible review-required state -> temporary SQLite -> saved incident display passed. The temporary database passed integrity_check; production DB writes were zero.
- Full test suite: .venv/Scripts/python.exe -m unittest discover -s tests; 124 passed.
- Changed: src/triage/network_classifier.py; app/views/network_flow_view.py; tests/test_network_classifier.py; scripts/run_network_flow_journey_v1.py; scripts/run_incident_ui_e2e_v4.py; docs/APPLICATION_INTERFACE_CONTRACT_V1.md; results/pipeline_e2e_v5/.
- Limitation: this is offline software-path evidence, not attack/ATT&CK relevance, semantic entailment, human review, or live Gemini validation. Flow and incident units remain separate.

### 7 December 2026 - Stage 11: connected offline performance

- Reused prior component and synthetic concurrency benchmarks; no duplicate concurrency experiment was required. Added scripts/benchmark_master_workflows_v1.py and results/performance_master_v1/.
- Ran 13 timed stages with one warmup and 30 measured repetitions per stage: parser, IOC extraction, classifier, keyword/semantic/weighted-hybrid/RRF retrieval, candidate verification, grounding verifier, abstention, temporary SQLite round trip, complete synthetic incident workflow, and complete one-row flow workflow.
- Saved classifier startup was 0.824 s; Sentence-BERT/index initialization was 21.780 s. These are reported separately from warmed request timings. Process working-set sampling and tracemalloc peaks are retained with each repetition; 30 observations provide descriptive empirical p95 only.
- No Gemini calls or external model downloads occurred. The incident workflow used a deterministic mock and synthetic log; the flow workflow used one official UNSW test row. Production DB was not used.
- Full stage summary and limitations: docs/FINAL_RESEARCH_PROGRESS_REPORT_V4.md and results/performance_master_v1/benchmark_report.json.
- Limitation: single-machine small fixtures, no representative live SOC workload, production request concurrency, or Gemini latency. This stage is COMPLETE_LIMITED.

### 7 December 2026 - Stage 12: report, figures and artifact inventory

- Read the complete approved synopsis sections 6, 7, 9, 10, 14, 15, 26 and 28 from the DOCX XML, along with current V3 reports, protocol docs and the verified stage outputs.
- Created docs/FINAL_RESEARCH_PROGRESS_REPORT_V4.md, docs/MASTER_EXECUTION_SUMMARY_V1.md, and results/master_execution_v1/final_artifact_inventory.json. The report keeps implemented, tested and human/scientifically validated states separate and does not compute a new completion percentage because the synopsis defines no project-weighting formula.
- Generated six versioned figures in results/master_execution_v1/figures_v2/: within-dataset classifier comparison, grouped confusion matrices, SHAP additivity blocker diagnostic, provisional retrieval Recall@K/MRR, synthetic adversarial/verifier outcomes, and offline runtime/memory. The SHAP diagnostic is not presented as SHAP explanation output.
- Ran the final repository suite (124 passed), targeted network classifier tests (6 passed), a fresh offline adversarial run (42/42 passed), both page-scoped integration journeys, and artifact/database integrity checks.
- Stage remains PARTIAL: the final report/inventory are complete as deliverables, but synopsis research evidence is still pending for independent severity, reviewer-adjudicated ATT&CK mappings and claims, live Gemini (approval-gated), successful SHAP additivity, and verified cross-dataset compatibility.
