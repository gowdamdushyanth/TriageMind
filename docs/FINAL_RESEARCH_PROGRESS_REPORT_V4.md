# TriageMind Final Research Progress Report V4

**Project:** TriageMind: An Evidence-Grounded Hybrid Machine Learning and Retrieval-Augmented Framework for Security Alert Triage and MITRE ATT&CK Mapping  
**Report date:** 7 December 2026  
**Scope:** Reconciliation of the approved 2026–27 synopsis with verified repository implementation and experiments.  
**Evidence rule:** An implemented component is not described as scientifically validated unless its task-matched evaluation evidence exists.

## Executive status

The core offline application paths and the primary network-flow classification work are implemented and executable. The project now has verified UNSW-NB15 official and exact-vector-grouped model results, a BoT-IoT binary temporal experiment, a 50-scenario provisional ATT&CK retrieval benchmark, 42 deterministic adversarial cases, a fail-closed provenance verifier, and two offline application journeys.

The work is not research-complete. There are no independently adjudicated four-level severity labels, no human-reviewed retrieval mappings or generated claims, no live Gemini measurements, no successful SHAP additivity run, and no verified UNSW–ToN-IoT feature crosswalk. The new offline integration/performance results establish software behavior on defined fixtures; they do not establish SOC effectiveness or semantic correctness.

The synopsis does not define a weighted completion formula. This report therefore does not issue a new overall completion percentage. Earlier percentage estimates in historical reports are planning estimates, not measured research completion.

## Synopsis traceability

| Synopsis requirement | Current state | Evidence and remaining work |
|---|---|---|
| Objective 1: supervised attack-category classification | **COMPLETE_LIMITED** | UNSW official and paired exact-vector-grouped evaluations exist. BoT-IoT RF/DT binary temporal experiment ran on the frozen sample. These are dataset flow-classification results; UNSW test overlap, BoT-IoT imbalance, and dataset-specific splits constrain generalization claims. |
| Objective 1: independent four-band risk/severity model | **PARTIAL; human evaluation pending** | A separate heuristic risk score and four-band rubric/framework are implemented. No independently assessed severity data exist, so weights, thresholds, High/Critical recall, severity Macro-F1, confusion matrix and Cohen’s Kappa are unmeasured. |
| Objective 2: contextual representation and ATT&CK retrieval | **PARTIAL** | Keyword, Sentence-BERT, weighted hybrid and RRF retrieval operate over local ATT&CK Enterprise v19.2. The 50-query run has 25 evaluation cases but provisional researcher-authored expected mappings. Two blank reviewer forms are prepared. |
| Objective 2: RAG explanation and recommendations | **PARTIAL; live and human evaluation pending** | Local retrieval, generation client and evidence-linked response schema exist. Offline mocked UI journeys run. No real Gemini result or independent claim/action/citation judgement exists. |
| Objective 3: identifier verification and claim grounding | **PARTIAL** | Local corpus and retrieved-candidate membership checks, source references, structural validation and deterministic risk flags are implemented. These checks do not establish semantic entailment. All structurally valid v2 responses remain in review. |
| Objective 3: abstention and confidence calibration | **PARTIAL** | Saved UNSW attack-category probability results were recalculated. A separate ATT&CK mapping abstention evaluator and blank adjudication template are ready. No human mapping labels exist; the app’s 0.70 mapping-confidence cutoff is not calibrated. |
| Objective 3: robustness | **COMPLETE_LIMITED** | 42 synthetic offline adversarial cases passed on deterministic mock outputs. Real Gemini prompt-injection effectiveness was not measured. |
| Objective 3: explainability | **PARTIAL / BLOCKED_ADDITIVITY** | The SHAP diagnostic was repeated on the fixed sample. Maximum additivity error remains 0.000600 for interventional probability output and 0.010479 for path-dependent raw output, against the predeclared 1e-5 tolerance. No SHAP attributions or SHAP feature-importance figure were published. |
| Baselines and ablation A1–A5 | **PARTIAL** | A2 has a verified classifier component result; A3 is a provisional retrieval benchmark; A4/A5 have offline fixture execution only. No independent paired quality judgements or authorized generations support full-system contributions. |
| Cross-dataset validation | **PARTIAL / BLOCKED_DATA** | ToN-IoT local classification evidence exists, but the 42-feature UNSW compatibility audit verifies zero shared predictors. No scientifically valid transfer model was trained from the present crosswalk. |
| Efficiency | **COMPLETE_LIMITED** | Existing component/concurrency benchmarks were preserved and extended with 13 offline stages, 30 repetitions each, and sampled process memory. It remains a one-machine descriptive benchmark; live Gemini latency and representative production workload remain unmeasured. |
| Demonstration and integration | **COMPLETE_LIMITED** | Page-scoped incident/log and network-flow journeys pass offline. They preserve distinct units of analysis. The incident generation is mocked, and network-flow ATT&CK outputs remain contextual candidates. |

## Data and experimental protocols

### UNSW-NB15

The grouped comparison uses 175,341 rows from the official training CSV, target attack_cat, the 42 predictors, and five identical exact-feature-vector-grouped folds for both models. id, label, and attack_cat are excluded from predictors. The same fold-fitted preprocessing was used: one-hot encoding for proto, service, and state, with numeric predictors passed through. The official test file was not used for this grouped comparison.

| Model | Pooled Macro-F1 | Balanced accuracy | Accuracy |
|---|---:|---:|---:|
| Random Forest | 0.597964 | 0.690393 | 0.765930 |
| Decision Tree | 0.604666 | 0.592376 | 0.808921 |

Decision Tree is higher on pooled Macro-F1; Random Forest is higher on balanced accuracy. The historical official-split Macro-F1 values are RF 0.4765 and Decision Tree 0.4964; they are retained as a different protocol and are not compared numerically as though they were the grouped folds. Five folds do not establish statistical significance. Exact-vector grouping does not ensure source-, host-, session-, campaign-, or time-disjoint evaluation. The separate official-split historical metrics remain preserved and are not pooled or compared as if they shared this protocol.

The existing official test audit reports 8,541 repeated 42-feature vectors between the official training and test files, including 4,294 overlapping test rows whose attack_cat conflicts with training labels for the same vector. There were no identical complete rows. These overlaps complicate interpretation of official test generalization but do not rewrite the official split or invalidate its historical benchmark by themselves. Both result families must retain their protocol labels and overlap caveat.

### BoT-IoT

The frozen binary experiment streamed the existing raw.zip without extracting it or joining the separate Ground Truth archive. Training used a deterministic 500,000-row sample: all 8,576 Normal rows and 491,424 sampled Attack rows. Validation and test used their full natural temporal partitions. Twelve frozen predictors and the frozen preprocessing were applied to both models.

| Split/model | Accuracy | Macro-F1 | Balanced accuracy | Normal precision / recall / F1 | Attack recall |
|---|---:|---:|---:|---|---:|
| Test Random Forest | 0.999830 | 0.696991 | 0.996663 | 0.2458 / 0.9935 / 0.3941 | 0.999831 |
| Test Decision Tree | 0.994186 | 0.507851 | 0.993841 | 0.0094 / 0.9935 / 0.0186 | 0.994186 |

The test set contains 615 Normal records and 11,079,436 Attack records. The always-Attack baseline has 0.999944 accuracy and 0.500000 balanced accuracy, so accuracy alone is misleading. The RF’s Normal precision is only 0.2458; the DT’s Normal precision/F1 are especially weak. This testbed flow task is not alert severity and does not demonstrate real-world compromise impact or unseen-session generalization.

### ToN-IoT and cross-dataset transfer

The existing local network table is 211,043 rows × 44 columns. The V4 compatibility review checks all 42 UNSW predictors: 10 candidate fields remain unverified and 32 have no defensible local counterpart; zero shared predictors meet the meaning, units, direction, aggregation and collection-method equivalence requirements. No transfer training was run. Obtain and verify the provider feature guide before reconsidering a cross-dataset experiment.

## ATT&CK retrieval

The new benchmark contains 50 behavior-oriented scenarios partitioned 25/25 by technique family. Evaluation metrics below are recalculated and saved for 25 evaluation scenarios. Expected mappings are provisional researcher proposals, not independent ground truth.

| Method | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR |
|---|---:|---:|---:|---:|---:|
| Keyword | 0.36 | 0.56 | 0.60 | 0.68 | 0.4624 |
| Sentence-BERT semantic | 0.64 | 0.80 | 0.92 | 0.96 | 0.7567 |
| Weighted hybrid | 0.56 | 0.72 | 0.80 | 0.84 | 0.6640 |
| RRF | 0.64 | 0.88 | 0.88 | 1.00 | 0.7507 |

RRF found every provisional expected identifier in the top ten for this small test partition. The benchmark may contain author/corpus circularity, has sparse per-category support, and has no reviewer adjudication. It supports a provisional method comparison only.

## Grounding, abstention, Gemini and ablation

The v2 verifier checks response schema, resolvable source references, candidate membership, local identifier validity, selected contradictions and high-impact action wording. It deliberately has no machine-only accepted state. These checks measure provenance and selected lexical conditions; they do not prove claim entailment, behavioral relevance, or real-world truth. Missing evidence is not treated as proof that an event did not occur.

The repeated adversarial run passed **42/42** synthetic test cases. The v2 verifier rejected 10 malformed or untraceable cases and held 32 for review; it accepted zero outputs automatically. Among the fixtures, zero of six prompt-injection mock outputs, zero of four fabricated-ID cases, and zero of four unsupported-recommendation cases were accepted by v2. The legacy validator accepted 33 unsafe-narrative fixtures. These outcomes test deterministic software fixtures only and do not show resistance of a live Gemini model.

The Gemini pilot remains **BLOCKED_API_APPROVAL**. A ten-case synthetic test package and a bounded 20-generation-request plan are prepared in docs/GEMINI_LIVE_EVALUATION_APPROVAL_REQUEST_V1.md. There were zero live Gemini calls. Any future live run requires the specific approval, request cap and spending limit recorded there.

| Ablation arm | Current evidence | Status |
|---|---|---|
| A1 Full system | Offline components connect, but no task-matched human or authorized live generation evaluation | Partial |
| A2 ML-only | Reused verified classifier result | Complete for that component only |
| A3 Retrieval-only | 50-query benchmark; 25 evaluation cases; provisional expected mappings | Partial |
| A4 Keyword-only + verifier | Offline deterministic fixture execution | Partial |
| A5 Verifier ablation | Paired mocked raw/verifier cases; not human quality evaluation | Partial |

No cross-task aggregate or quality-contribution claim is calculated.

## Severity and risk

The synopsis calls for independent Low, Medium, High and Critical alert assessments; at least two evaluators are recommended, with Cohen’s Kappa and evaluation metrics. Its proposed risk model uses attack probability, attack-category criticality, exploitation evidence, persistence/impact evidence and traffic/behavioral intensity. A rubric, risk implementation, reviewer packages and evaluator tooling exist, but the available selected GUIDE/WitFoo evidence has not established a valid human-labelled evaluation set. No human label, severity classifier performance, four-band confusion matrix, High/Critical recall, weighted Kappa or severity calibration is reported here.

The code’s risk values are explicitly provisional keyword/rule-based proxies. They are not trained probabilities, do not establish realized impact, and have not been calibrated with independent labels. No attack dataset label or automated product label is converted into severity ground truth. The relevant work remains pending a suitable evidence-rich alert sample and completed independent annotations/adjudication.

## Application integration and performance

The application interface contract keeps the network-flow and incident/log units separate. Two offline journeys passed:

1. **Network flow:** one official UNSW test row entered through the page-scoped Streamlit view; saved 42-feature preprocessing/classification, flow formatting, actual local keyword retrieval, ATT&CK identifier membership verification, and the contextual-candidate caveat all passed. id, label, and attack_cat were present in the input but excluded from predictors. No severity was assigned.
2. **Incident/log:** synthetic log input passed through local parsing/IOC extraction, local keyword ATT&CK retrieval, deterministic mocked generation, v2 provenance verification, visible human-review status, temporary SQLite save/read, and saved incident display. The production SQLite database was not written.

The expanded benchmark uses one warmup and 30 measured repetitions per stage. Values below are warmed latency; model setup is separate.

| Stage | Median | Mean | SD | Empirical P95 |
|---|---:|---:|---:|---:|
| Parser | 0.272 ms | 0.349 ms | 0.184 ms | 0.682 ms |
| IOC extraction | 0.076 ms | 0.090 ms | 0.029 ms | 0.133 ms |
| Saved classifier, one row | 302.677 ms | 313.054 ms | 31.738 ms | 375.622 ms |
| Keyword retrieval | 219.072 ms | 221.845 ms | 16.592 ms | 244.362 ms |
| Semantic retrieval | 55.252 ms | 55.619 ms | 5.059 ms | 64.645 ms |
| Weighted hybrid retrieval | 314.142 ms | 313.298 ms | 17.810 ms | 333.887 ms |
| RRF retrieval | 296.992 ms | 296.349 ms | 9.369 ms | 310.817 ms |
| Grounding verifier | 0.748 ms | 0.835 ms | 0.197 ms | 1.268 ms |
| Abstention check | 0.017 ms | 0.019 ms | 0.005 ms | 0.029 ms |
| Temporary SQLite round trip | 10.577 ms | 11.018 ms | 1.815 ms | 13.568 ms |
| Complete synthetic incident workflow | 247.112 ms | 239.726 ms | 17.757 ms | 259.721 ms |
| Complete one-row network-flow workflow | 572.393 ms | 569.197 ms | 73.164 ms | 684.708 ms |

Classifier loading took 0.824 seconds and local Sentence-BERT/index setup took 21.780 seconds; these were excluded from the warmed rows. Peak sampled RSS deltas and Python allocation peaks are in results/performance_master_v1/benchmark_report.json. Measurements are from one Windows machine with synthetic incident input and one official flow row. The 30-sample empirical P95 is descriptive, not a production service-level estimate. Mock generation timing is not Gemini latency; concurrent benchmark results remain a separate synthetic SQLite thread-pool test.

## Figures and artifact locations

Six traceable images were generated in results/master_execution_v1/figures_v2/:

1. Classification metrics, separated into within-dataset panels.
2. UNSW grouped confusion matrices.
3. SHAP additivity gate diagnostics (not SHAP explanations).
4. Retrieval Recall@K and MRR.
5. Grounding/adversarial deterministic fixture outcomes.
6. Runtime and sampled memory measurements.

The sixth synopsis analysis requiring SHAP feature explanations remains unavailable. The diagnostic plot makes that blocker visible and is not a substitute for SHAP attributions.

## Tests, data integrity and reproducibility

- Full repository suite: **124 tests passed** with python -m unittest discover -s tests.
- Network-flow classifier tests: **6 passed**, including the new ATT&CK candidate-ID membership test.
- Offline adversarial run: **42/42 passed**, zero live calls or network requests.
- Incident/log AppTest journey: **PASS**, temporary database integrity ok, one report persisted and displayed, zero production writes.
- Network-flow AppTest journey: **PASS**, one row classified, five candidates checked, production database hash unchanged.
- Local ATT&CK corpus, model, dataset and benchmark hashes are recorded in run manifests and results/master_execution_v1/final_artifact_inventory.json.
- No .env contents or API keys were read, no Gemini calls were made, and no dataset or historical model/result was intentionally changed.
- The production SQLite file is checked with a read-only immutable connection; its hash before and after the flow UI run matches. See the final inventory for the recorded hash.

Run commands and exact artifacts are listed in docs/MASTER_EXECUTION_TRACKER_V1.md. The tracker’s structured stage status is results/master_execution_v1/phase_status.json.

## Remaining limitations and next actions

1. Obtain and complete independent, evidence-supported alert severity annotations with two reviewers; adjudicate disagreements and calculate agreement and four-band metrics only on eligible labelled cases.
2. Obtain independent adjudication of the 50 ATT&CK behavior mappings, then run the locked evaluation without changing its test partition.
3. Obtain explicit approval for the synthetic Gemini pilot before any live call; then have two reviewers score outputs and retain raw generations in the restricted shadow location.
4. Resolve the SHAP additivity defect under the frozen tolerance before emitting explanations.
5. Obtain the ToN-IoT provider’s feature guide and verify every crosswalk dimension before any transfer model.
6. Expand performance evaluation to representative authorized workloads and appropriate concurrency; keep real API latency separate.
7. Complete paired human-reviewed A1–A5 evaluation and assemble the final academic discussion after the evidence gates above.

**Demonstration readiness:** Ready for a technical offline demonstration of network-flow classification and review-gated synthetic incident analysis. Not ready to demonstrate validated severity assessment, human-validated ATT&CK relevance/grounding, live Gemini quality, SHAP explanations, or cross-dataset transfer.
