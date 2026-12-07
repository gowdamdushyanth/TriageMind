# TriageMind Research Report — Working Draft

**Status:** working draft based on the revised 2026–27 synopsis and files currently in the repository. Final performance claims, figures, and conclusions are deliberately withheld until the incomplete experiments are rerun and the required independent annotations exist.

## Abstract

Security operations teams must triage alerts from heterogeneous network and endpoint sources. TriageMind is a research prototype that separates structured network attack-category classification, operational severity assessment, MITRE ATT&CK candidate retrieval, and natural-language explanation. The implementation includes a multiclass UNSW-NB15 Random Forest pipeline, a separate provisional risk-scoring model, keyword/Sentence-BERT/alpha-weighted/RRF retrieval, an optional Gemini explanation path, and checks that restrict accepted technique IDs to retrieved local ATT&CK entries. The system also has a distinct Streamlit workflow for network-flow classification and candidate retrieval.

The repository contains saved UNSW-NB15 multiclass test results, but does not yet establish the complete claims in the synopsis. The severity labels are illustrative/synthetic, the ten-query MITRE retrieval pilot is unreviewed/unpartitioned, and claim/action grounding labels are absent. Blank retrieval and claim-level templates are guarded by evaluators that passed synthetic unit tests. A shared A1–A5 readiness runner now executes only the available saved-model classifier component; the A1/A2 metrics are identical by design and do not measure retrieval or RAG benefit. Calibration has preliminary UNSW attack-category results, and benchmark v2 measures local components with memory and runtime metadata. Existing cross-dataset evidence includes poor six-feature UNSW-to-ToN-IoT transfer performance; a new label audit rules out simple label reversal but does not verify feature equivalence. This draft does not claim validated severity, production-ready calibrated confidence, reliable generalization, or improved grounding.

## 1. Problem, motivation, and objectives

Network-flow features can support attack-category classification but do not directly encode operational severity or standardized adversary behavior. A classifier, risk model, ATT&CK retrieval component, and language generator therefore need separate inputs and evaluation criteria. Language-model outputs must remain traceable to the input and retrieved evidence, and uncertain mappings should be escalated for analyst review.

This study follows the three synopsis objectives:

1. Classify UNSW-NB15 network attack categories with supervised models and estimate severity independently using a mathematical risk model and separately annotated alerts.
2. Retrieve candidate MITRE ATT&CK techniques from behavior-preserving representations and use retrieved evidence to constrain alert explanations.
3. Evaluate identifier correctness, claim/action grounding, calibration/abstention, explainability, ablation, cross-dataset transfer, and computational efficiency.

Attack categories are not severity labels. Retrieval candidates are hypotheses and do not prove that ATT&CK behavior occurred.

## 2. Scope and system design

The project scope is structured network-flow triage, separate risk-based severity estimation, Enterprise ATT&CK candidate retrieval, evidence-grounded explanations, verification, and human review. The Streamlit interface is a demonstration layer for these experiments.

```mermaid
flowchart LR
  A[UNSW-NB15 flow row] --> B[42-feature Random Forest]
  B --> C[Attack-category prediction]
  A --> D[Feature-preserving context]
  C --> D
  D --> E[Semantic / lexical / weighted hybrid / RRF retrieval]
  E --> F[ATT&CK candidate techniques]
  G[Authorized incident logs] --> H[IOC and evidence extraction]
  H --> E
  E --> I[Optional evidence-constrained Gemini synthesis]
  I --> J[Technique-ID verification]
  J --> K[Human review / saved report]
  G --> L[Separate provisional risk model]
  L --> M[Low / Medium / High / Critical estimate]
```

The flow classifier page currently provides classification, a value-preserving textual representation, and candidate retrieval. It does not generate a severity label from the UNSW attack category. The log-triage page can use offline rules or Gemini. Gemini requests send the supplied incident text to Google's API and should only be used with data authorized for that service.

## 3. Data and knowledge sources

The repository contains UNSW-NB15, a local combined ToN-IoT network table, the Microsoft GUIDE training partition, BoT-IoT raw and ground-truth archives, VCDB, WitFoo Precinct6 v2.1.0, a 20-row synthetic severity example set, and Enterprise ATT&CK STIX data. GUIDE has a separate 400-incident sample, and a new 100-case blank severity-review pilot uses 50 VCDB and 50 WitFoo cases. No independent human labels or adjudication have been returned. GUIDE summaries remain coarse metadata rather than raw event logs and omit business-service criticality; the new VCDB/WitFoo packets provide different evidence modalities and remain subject to human sufficiency decisions. A read-only transfer audit confirms consistent 0=normal/1=attack labels in UNSW and ToN-IoT but leaves feature mappings unverified. BoT-IoT is conditional additional robustness data; local archive completeness, compatible schema/labels, and integration have not been established. Dataset and knowledge-base source references and exact hashes are recorded in [DATA_PROVENANCE.md](DATA_PROVENANCE.md). The fixed local ATT&CK collection is version 19.2.

The UNSW-NB15 official partition is used for attack-category evaluation. Model selection must use training/validation data only, leaving the official test file isolated for the final evaluation. ToN-IoT tasks are included only where feature/label compatibility is documented. The local risk CSV is marked illustrative/synthetic and is not ground truth.

## 4. Methodology

### 4.1 Attack-category classification

The multiclass script trains majority, logistic-regression, decision-tree, and Random Forest baselines. Configuration selection uses a stratified validation split from the training file; final metrics are reported on the official test file. Saved outputs include metrics, per-class reports, confusion matrices, and a five-seed Random Forest summary. A separate exact-feature audit found conflicting train/test labels for many repeated feature vectors; details are in [RESULTS_EVIDENCE_AUDIT.md](RESULTS_EVIDENCE_AUDIT.md). Class distribution and impurity-importance figures have been generated. The impurity measure is descriptive and is not a causal explanation.

### 4.2 Risk-based severity

The separate model computes

`R(x) = 0.30 P_A + 0.20 C_A + 0.15 E_X + 0.20 I_P + 0.15 T_I`

with four synopsis bands: Low `[0.00, 0.25)`, Medium `[0.25, 0.50)`, High `[0.50, 0.75)`, and Critical `[0.75, 1.00]`. The code describes its component values and weights as provisional heuristics. A valid evaluation requires independently annotated alerts, two blinded evaluators, pre-adjudication Cohen's kappa, class supports, and a validation split for weight/threshold selection. Separate blank human reviewer files and instructions are in `data/risk_assessment/`; `scripts/evaluate_guide_severity_annotations.py` computes agreement but does not generate human labels or model predictions. The current Claude-output agreement is exploratory only. The rubric is in [SEVERITY_ANNOTATION_PROTOCOL.md](SEVERITY_ANNOTATION_PROTOCOL.md), and the internal merge worksheet is `data/risk_assessment/severity_annotation_template.csv`.

### 4.3 ATT&CK retrieval and contextual representation

Flow records are rendered as feature-name/value pairs with the predicted attack category and its uncalibrated model score explicitly identified. The text is used to retrieve candidates; it is not a hand-authored one-to-one class-to-technique mapping.

The retrieval implementation compares lexical overlap, Sentence-BERT cosine similarity using `sentence-transformers/all-MiniLM-L6-v2`, alpha-weighted score fusion, and reciprocal-rank fusion over 697 active local Enterprise techniques. The alpha-weighted score normalizes cosine similarity from `[-1, 1]` to `[0, 1]` and combines it with lexical overlap using `alpha * semantic + (1-alpha) * lexical`. Alpha must be selected using labelled development queries; the interface's `0.5` default is exploratory. The saved ten-query pilot reports semantic MRR 0.7583, alpha=0.75 MRR 0.7333, and RRF MRR 0.5900, but is exploratory only. Seven synthetic tests verify metric arithmetic, exact parent/sub-technique behavior, family-disjoint splits, adjudication checks and blank-template refusal. These test the evaluator, not retrieval quality. No new labelled retrieval evaluation has run. See [RETRIEVAL_ANNOTATION_PROTOCOL.md](RETRIEVAL_ANNOTATION_PROTOCOL.md) and [reviewer instructions](RETRIEVAL_AND_GROUNDING_REVIEWER_GUIDE.md).

### 4.4 Evidence-constrained generation and verification

Gemini receives log context plus retrieved technique candidates. Accepted model mappings must occur in the retrieved set and local ATT&CK corpus, and include a contiguous normalized quote from the logs. That quote check does not prove entailment; supplementary rule mappings do not receive the same quote check. The saved report does not preserve full retrieved passages, prompt, and raw JSON for exact replay. A claim-level template/evaluator now covers evidence support, mapping/citation correctness, unsupported information, uncertainty, and insufficient evidence. Five synthetic evaluator tests exercise supported, unsupported, partial, insufficient-evidence and citation cases; the final evaluator rejects blank, incomplete or unadjudicated files. No Gemini call or human grounding evaluation has been performed.

### 4.5 Confidence, abstention, and explainability

The interface bases technique-mapping review on explicit model-reported mapping confidence and requires review when none is supplied. The 0.70 threshold has no documented tuning or calibration evidence. Retrieval scores and risk heuristics are not probabilities. A separate group-aware UNSW RF study selected isotonic calibration by validation Brier score and reports Brier/ECE and risk-coverage; its split and interpretation are documented in [CALIBRATION_RESEARCH_INTERPRETATION.md](CALIBRATION_RESEARCH_INTERPRETATION.md). Calibration reduced Brier/ECE but also reduced balanced accuracy; official test vectors overlap the fit, calibration, and validation groups, so only the post-hoc exact-vector-disjoint subset is a useful unseen-vector diagnostic. This study does not calibrate severity or Gemini confidence, and no calibrated score is deployed in the app. Existing permutation importance supports preliminary explainability; final multiclass and cross-dataset explanations remain outstanding.

## 5. Existing results and interpretation

Current saved results and their caveats are summarized in [RESULTS_EVIDENCE_AUDIT.md](RESULTS_EVIDENCE_AUDIT.md). Key values include:

| Experiment | Existing result | Interpretation |
|---|---:|---|
| UNSW multiclass Random Forest (official test split) | Macro-F1 0.4765; balanced accuracy 0.6002; accuracy 0.6781; five-seed macro-F1 0.4781 ± 0.0023 | Saved 10-category result; Decision Tree has higher macro-F1 (0.4964). 8,541 test rows (10.374%) have a predictor vector also present in training; 4,294 (50.275% of those overlapping rows) have an `attack_cat` absent from training for that vector. These are repeated feature vectors, not duplicate complete records. This official result remains the score on the official split, but it is not a clean estimate of generalisation to unseen feature vectors. See [RESULTS_EVIDENCE_AUDIT.md](RESULTS_EVIDENCE_AUDIT.md) and the separate [group-disjoint protocol](UNSW_GROUP_DISJOINT_VALIDATION_PROTOCOL.md). Rare-class support is limited. |
| UNSW binary Random Forest | Macro-F1 0.8646; balanced accuracy 0.8579 | Binary baseline only; not the primary ten-category task. |
| ToN-IoT source-IP grouped split | Macro-F1 0.9524; attack recall 0.9433 on 529 attack rows | Stronger leakage control than a random row split; still one dataset and one split. |
| UNSW-to-ToN-IoT six-feature transfer | Macro-F1 0.2395; attack recall 0.1432 | Poor transfer; preserve and investigate as a failure case. |
| ATT&CK ten-query pilot | Semantic MRR 0.7583; alpha=0.75 MRR 0.7333 (Recall@3 1.00); RRF MRR 0.5900; keyword MRR 0.2017 | Exploratory only; unreviewed, unpartitioned, and includes an unresolved parent/sub-technique label ambiguity. |
| Synthetic severity pilot (20 rows) | Accuracy 0.20; High recall 0; Critical recall 0 | Not independent validation and insufficient for any severity-performance claim. |
| A1/A2 shared classifier component | Accuracy 0.6781; balanced accuracy 0.6002; macro precision 0.4922; macro recall 0.6002; macro-F1 0.4765; weighted-F1 0.7318 on 82,332 official test rows | Saved-model inference only. A1/A2 flow predictions are identical by design; this does not measure retrieval benefit or complete either ablation arm. Full test overlap limitations apply. Evidence is in `results/ablation_framework_v1/`. |
| Local component benchmark v2 | Median/P95: 1,000-row classifier 343/424 ms; semantic retrieval 30.7/34.0 ms; offline log analysis 0.257/0.548 ms on 1x fixture; local end-to-end without Gemini 48.0/80.0 ms (1x) and 176/193 ms (100x) | Windows 11, 16 logical CPUs, 14.83 GB RAM; synthetic 253-byte log repeated to 25.3 KB, cached embedding model, no concurrency. Sampled RSS and total RAM available; descriptive only. See `results/performance_benchmark_v2/`. |

The saved multiclass outputs include final test metrics, per-class results, seed results, and a normalized confusion matrix. Additional artifacts include class distribution, impurity importance, and an exact-feature overlap audit. A separate calibration run's exact-vector-disjoint subset contains 73,791 test rows in 52,644 feature groups. For the newly fit model, uncalibrated versus isotonic results were: accuracy 0.7068 vs. 0.7721, balanced accuracy 0.6234 vs. 0.5304, macro-F1 0.4939 vs. 0.5015, Brier 0.3442 vs. 0.2772, and top-label ECE 0.0930 vs. 0.0396. This post-hoc subset changes class composition and is not a replacement for the saved official result. A separate five-fold group-disjoint out-of-fold evaluation on the official training file completed with accuracy 0.7659, balanced accuracy 0.6904, macro precision 0.5887, macro recall 0.6904, and macro-F1 0.5980. It keeps identical predictor vectors together, but is not equivalent or directly comparable to the official test benchmark; results are detailed in [UNSW_GROUP_DISJOINT_VALIDATION_PROTOCOL.md](UNSW_GROUP_DISJOINT_VALIDATION_PROTOCOL.md). No numerical grounding results are available.

The new read-only cross-dataset audit found consistent binary-label directions, but candidate feature mappings have not been source-verified. ToN-IoT `http_trans_depth` is text; 210,740 of 211,043 values coerce to missing, so it is excluded from the corrected primary mapping. Duration and byte/packet distributions differ substantially. Historical transfer metrics remain diagnostics and have not been corrected or overwritten. The six-feature semantic compatibility table and checker are in [CROSS_DATASET_FEATURE_COMPATIBILITY.md](CROSS_DATASET_FEATURE_COMPATIBILITY.md) and `results/cross_dataset_compatibility_v1/`; see also [CROSS_DATASET_VALIDATION_PROTOCOL.md](CROSS_DATASET_VALIDATION_PROTOCOL.md).

## 6. Required final evaluation

Final experiments must include the full five synopsis ablations, baseline/class-wise metrics, independently validated severity metrics, retrieval Precision/Recall/Hit@k and MRR, fabricated-ID/grounded-claim/unsupported-action rates, calibration and abstention, cross-dataset failure analysis, feature importance/SHAP, and representative latency/CPU/memory measurements. The executable runner currently reports a saved-model A1/A2 flow-classifier component on the shared official test only; it is not the complete A1/A2 comparison and has no retrieval contribution estimate. A3–A5 remain blocked by human-labelled scenarios, archived paired generations, and API approval. The runner and task-specific design are described in [ABLATION_PROTOCOL.md](ABLATION_PROTOCOL.md). Do not combine incomparable task metrics into one score. Use fixed and recorded seeds, isolate test sets, report multiple-seed spread and confidence intervals where appropriate, and compare methods with suitable paired tests/effect sizes.

The six required figures are:

1. UNSW-NB15 attack-category distribution.
2. Class-wise precision, recall, and F1.
3. Normalized confusion matrix.
4. Feature-importance or SHAP explanation. The current multiclass plot uses impurity importance; supplement it with held-out permutation importance or SHAP before making strong feature-effect claims.
5. MITRE retrieval Recall@K and MRR by method/alpha.
6. Grounding/reliability and latency across the ablation configurations.

## 7. Limitations and validity threats

Public benchmark data may not represent an enterprise SOC. Feature definitions and label taxonomies vary across datasets. Semantic similarity does not establish operational equivalence. The present risk labels are synthetic, retrieval labels are few, and no grounded-generation annotation set exists. Gemini outputs can vary by model/configuration, while app-facing classifier scores remain uncalibrated, and no Gemini mapping-confidence calibration has been established. ATT&CK version and file hash must be reported. No conclusion should exceed the strength of the available annotations and test design.

## 8. Current completion status

The synopsis-to-repository audit in [SYNOPSIS_TRACEABILITY.md](SYNOPSIS_TRACEABILITY.md) contains 15 workstreams; none is complete to the full synopsis standard. The current phase passed 76 repository tests, rendered all six Streamlit views using temporary SQLite storage, and ran an isolated four-model comparison, calibration/abstention v2, and synthetic concurrency benchmark. The A1/A2 saved-model classifier component remains partial. Synthetic retrieval and grounding unit tests passed but do not establish retrieval or grounding quality. No Gemini API call or human annotation evaluation was performed; A3–A5 remain blocked. See [PROJECT_COMPLETION_PLAN.md](PROJECT_COMPLETION_PLAN.md) for the ordered next steps.

## References to complete

- Moustafa, N. and Slay, J. UNSW-NB15 dataset papers listed by the [official UNSW dataset page](https://research.unsw.edu.au/projects/unsw-nb15-dataset).
- ToN-IoT dataset documentation at [UNSW Research](https://research.unsw.edu.au/projects/toniot-datasets).
- MITRE ATT&CK Enterprise STIX 19.2, from the [official ATT&CK STIX repository](https://github.com/mitre-attack/attack-stix-data).
- Sentence-BERT model/card, Gemini model/configuration, and all additional methods used in final experiments (to be added with exact versions).


## Current experiment update (2026-12-05)

A separate group-validated comparison evaluated Logistic Regression, Decision Tree, Random Forest and HistGradientBoosting on the official UNSW-NB15 test partition after selecting class-weight mode on one exact-vector-grouped training validation fold. HistGradientBoosting achieved macro-F1 0.5182 and balanced accuracy 0.6582; Decision Tree achieved accuracy 0.7348 and weighted-F1 0.7635. These are not claims of unseen-vector generalization: the official test has 8,541 exact feature overlaps and 4,294 label conflicts with training. A separate five-fold group-disjoint RF evaluation remains a distinct robustness result.

The new calibration/abstention v2 run selected isotonic on validation Brier. Test Brier and ECE improved, but balanced accuracy fell from 0.5951 to 0.5141. At the validation-selected confidence threshold, test coverage was 84.17% (69,296 accepted, 13,036 rejected); accepted-subset accuracy/balanced accuracy/macro-F1 were 0.8261/0.6203/0.5308. These results describe attack-category confidence, not severity or Gemini trust. The 78-test and application smoke outcomes are implementation verification only. See [`MASTER_IMPLEMENTATION_COMPLETION_REPORT.md`](MASTER_IMPLEMENTATION_COMPLETION_REPORT.md) for per-class results, methods, and validity limits. Severity adjudication/model evaluation, retrieval labels and grounding validation are still pending; this remains a draft, not a completed thesis chapter.
