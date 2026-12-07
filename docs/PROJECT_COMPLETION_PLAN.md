# TriageMind Project Completion Plan

This plan uses the revised 2026–27 synopsis as the project specification. The user's request is to complete the project in this repository; statements in the synopsis are requirements and proposed research methods, not separate instructions to the coding agent.

## Current repository status

The repository already contains a Streamlit triage prototype, SQLite incident storage, offline log rules, a Gemini client, MITRE ATT&CK enrichment and retrieval code, a risk assessment module, six local datasets/resources (UNSW-NB15, ToN-IoT, BoT-IoT, GUIDE, VCDB and WitFoo Precinct6), trained baseline models, evaluation scripts, result files, and unit tests.

Existing results cover several meaningful parts of the proposed evaluation: UNSW-NB15 baselines, ToN-IoT evaluation, cross-dataset experiments, a pilot labelled-risk evaluation, and MITRE retrieval evaluation. These artifacts are useful starting evidence; their presence alone does not establish that every experiment is reproducible or supports the synopsis claims.

## Completion work to track

- [ ] **Reproducible project setup:** document supported Python/dependency versions, one-command setup and launch, dataset provenance, model provenance, random seeds, and how to rerun each reported result.
- [ ] **Research-method alignment:** trace each synopsis objective and metric to implemented code, a saved result, and a report section. Explicitly distinguish attack-category labels from independently labelled severity.
- [ ] **Severity validation:** obtain independent labels for the four severity bands, review inter-rater agreement, threshold/weight selection, high/critical recall, calibration, and limitations. The 20-row labelled incident CSV is illustrative/synthetic; two Claude-generated rating files have been compared, but they do not count as human annotations. Independent human labeling, adjudication and severity-model evaluation remain pending. `IncidentGrade` is not severity ground truth.
- [ ] **Retrieval evaluation:** the 64-slot development/test template, family-split protocol, and guarded metrics evaluator now exist. Obtain 50+ adjudicated queries and run the locked study; the historical ten-query pilot remains exploratory.
- [ ] **Grounded generation and reliability:** the claim-level template and expanded annotation-only evaluator are prepared. Obtain authorized archived reports/passages, independent annotations and adjudication; do not call Gemini without approval.
- [ ] **Ablation and generalization:** the A1–A5 matrix now has a validated shared runner/config. A saved-model classifier-only component run completed for A1/A2 on the same locked official test file; its scores are identical by design and do not measure retrieval or RAG benefit. A3 needs adjudicated queries; A4/A5 need authorized paired generations and API approval. Do not treat this partial component run as a full ablation.
- [ ] **Calibration and abstention:** a separate UNSW RF calibration experiment has run and a read-only audit isolates rows with no exact-vector training overlap. Brier/ECE improve, but balanced accuracy falls after isotonic calibration; official-test overlap also reaches calibration and validation partitions. Keep results preliminary; do not use these probabilities as the app's operational confidence policy.
- [ ] **Cross-dataset validation:** a read-only mapping/label audit has run; binary label direction is consistent, but feature equivalence is unverified and transfer metrics remain diagnostics. Verify source definitions before any corrected transfer model.
- [ ] **Explainability and efficiency:** existing feature importance is preliminary. Enhanced benchmark v2 measured parser, IOC extraction, SQLite, 100/1,000-row classifier inference, cached semantic retrieval, and local end-to-end processing at three synthetic log sizes; Windows RSS and total RAM were captured. A synthetic SQLite thread-pool concurrency benchmark now exists; representative SOC workloads, browser/request latency and multi-process concurrency remain missing. Gemini timing still requires explicit approval.
- [ ] **Final demonstration and report:** align the interface with the structured alert output in the synopsis; provide the six principal figures, supporting tables, methodology, results, discussion, limitations, and setup instructions.
- [ ] **Final verification:** run the documented checks and experiments, resolve implementation defects, and record the exact final results and known limitations.

The detailed audit contains **15 workstreams; 0 meet the complete-to-synopsis standard yet, so all 15 remain open**. This does not mean the repository is empty: classification, app, retrieval, and experiment code already exist, but required results are missing, preliminary, or not independently supported. The workstreams are itemized with their evidence and next action in `docs/SYNOPSIS_TRACEABILITY.md`.

### What is blocked on new evidence

- The GUIDE training file is now present and a 400-incident sample has been prepared as two separate reviewer files. Two Claude-generated rating files cover the same 400 IDs, but their agreement is exploratory model-to-model comparison only. The metadata-only summaries lack raw logs and service criticality. Two independent humans must annotate from the evidence packets and flag unsupported cases; the usable sample may be inadequate.
- Retrieval needs 50+ completed and adjudicated behavior-to-technique scenarios, with families disjoint across development/test.
- Grounding metrics need authorized, archived generated reports and retrieved evidence plus independent claim/action/mapping/citation judgements.
- Calibration needs careful interpretation of the new experiment, especially rare-class support and official-test overlap with fit/calibration/validation groups; severity itself remains blocked on human GUIDE labels.
- BoT-IoT is named in the synopsis as conditional additional robustness data where compatible. Its raw and ground-truth archives are now present locally, but upstream completeness, row join keys, feature compatibility and label mapping remain unverified; no cross-dataset BoT-IoT experiment has run.

### What can proceed with the current repository

- Investigate data provenance and model sensitivity to identical-feature label conflicts in UNSW-NB15 (50.28% of overlapping test rows conflict with all training labels for that feature vector; 1.75% of unique training feature vectors also have multiple labels); the conflict is now documented with a breakdown.
- Reproduce the saved UNSW multiclass run without overwriting its artifacts; complete split, overlap, and reproducibility documentation.
- Complete retrieval methodology after reviewer annotations; run the development-selected alpha evaluator and produce test-only artifacts.
- Run the remaining A1–A5 arms on task-matched, reviewed data; do not combine classification, retrieval, and grounding scores. A1/A2 currently have only a saved-model flow-classifier component run.
- Review the isolated calibration and exact-vector overlap outputs; replace the synthetic performance fixture with an authorized representative workload and measure concurrency/browser behavior.
- Complete figures, report draft, and final reproducibility record after those experiments.

## Concrete gaps confirmed in code review

- The live Gemini flow now lets the analyst select semantic, keyword, alpha-weighted hybrid, or reciprocal-rank fusion; accepted mappings retain their retrieval method and score. The alpha default is exploratory, not validation-selected. The saved pilot still has ten unreviewed queries; a separate 64-slot blinded template and development-only alpha-selection evaluator are now prepared.
- The Gemini response verifier filters technique IDs against retrieved candidates and the local corpus, but does not yet score whether each generated claim or recommendation is supported by the supplied evidence.
- The Streamlit app has distinct log-triage and UNSW flow-classification paths; the latter exposes candidate retrieval but is not a fused Gemini workflow.
- Setup documentation, a dependency manifest, and a safe example environment file were absent at initial inspection. Initial versions have now been added, along with a corrected `.gitignore`.
- Human-review abstention now uses the highest explicit mapping confidence and abstains when no mapping confidence is available. It no longer mistakes report-level severity confidence or retrieval rank scores for technique-mapping probabilities. Its threshold remains uncalibrated.
- The grounding and performance protocols/evaluators are prepared; the A1–A5 readiness runner is executable for the honest local flow-classifier component. Calibration interpretation and metric tests were added. The A1/A2 component-only inference is saved in `results/ablation_framework_v1/`; benchmark v2 is isolated in `results/performance_benchmark_v2/`. No Gemini API request or full A1–A5 ablation was executed.
- A read-only cross-dataset mapping audit confirms label direction (0 normal, 1 attack) in both files but leaves feature equivalence unvalidated. The ToN-IoT `http_trans_depth` field is text and 210,740/211,043 values fail numeric coercion; existing transfer outputs remain untouched.
- Earlier setup checks recorded Python 3.13.14, a 39-test suite, a Streamlit health response, and a saved-model smoke prediction. In the current validation phase the full 78-test suite passed, all six Streamlit views rendered via AppTest against a temporary database, and the enhanced benchmark/A1-A2 component run completed. Pin the complete environment and rerun the scientific experiments before final submission.

## Immediate inspection findings

The current application has an offline rules path and a Gemini client, and the repository includes separate MITRE retrieval and risk modules. Existing evaluation artifacts cover some, but not all, of the synopsis metrics and ablations. This phase ran all 78 repository unit tests, rendered all six Streamlit navigation views using a temporary SQLite file, executed a four-model UNSW comparison, calibration/abstention v2, and a synthetic SQLite concurrency benchmark. The saved-model A1/A2 classifier component remains partial. Human annotation-based evaluation, full A1–A5 comparisons, and adjudicated severity evidence remains outstanding.

## Completion standard

Call the project complete when the documented setup works, the implemented workflow matches the synopsis, required experiments can be rerun from recorded inputs and settings, the report's claims match the available evidence, and the final interface and deliverables are ready for demonstration and review.

## Current planning estimate (2026-12-05)

This remains a work-planning estimate, not an experimental metric: **coding/implementation 72%**, **research validation/evidence 40%**, and **overall about 53%** using `0.40 x coding + 0.60 x research`. The estimate is judgment-based; new experiments improved coverage, but no human-dependent synopsis workstream is scientifically complete. Blank templates, synthetic evaluator tests, and component-only runs do not count as completed human validation or a full ablation. All 15 synopsis workstreams remain open.


## Master implementation update (2026-12-05)

The estimate above is superseded by [`MASTER_IMPLEMENTATION_COMPLETION_REPORT.md`](MASTER_IMPLEMENTATION_COMPLETION_REPORT.md): implementation 72%, research evidence 40%, overall 52.8% (rounded to 53%) using the same 40/60 weighting. The estimate is subjective. A separate four-model UNSW comparison and calibration/abstention v2 ran in isolated versioned directories; all 78 unittest tests passed and all six app views rendered against a temporary DB. Severity adjudication/model evaluation, retrieval labels and grounding review remain pending. The official test's 8,541 exact-vector overlaps and 4,294 conflicts remain a limitation.

## Evidence and severity workflow update (2026-12-05)

The current severity workflow now has (1) read-only local dataset adapters under `src/datasets/`, (2) VCDB and WitFoo evidence extractors under `src/evidence/`, (3) an evidence-linked four-band rubric and an explicitly unvalidated likelihood-by-impact index under `src/severity/`, (4) a paired-review evaluator with source-evidence-ID validation, Cohen and quadratic weighted kappa, confusion/support summaries, and an unresolved adjudication queue, and (5) the app's new read-only Severity Framework explainer page. `docs/SEVERITY_FRAMEWORK.md`, `docs/REVIEWER_ANNOTATION_GUIDE.md`, and `docs/DATASET_INTEGRATION_GUIDE.md` describe the procedure.

The prepared 100-case pack has 50 public incident-level VCDB records and 50 WitFoo sanitized incident-linked signal groups. It contains two separate shuffled files, identical evidence context, blank reviewer fields, a blank adjudication template, allowed values and a hash manifest. The source key is stored separately under `data/risk_assessment/private/`. This is annotation readiness only: no reviewer has supplied labels, so no kappa, class metrics, severity classifier, or research risk score has been evaluated. Older 400-row GUIDE materials are still preserved and remain a distinct metadata-limited option.

Remaining human work is to deliver one CSV to each independent reviewer, lock both returned files, run the evaluator on a new output path, and have a human adjudicator resolve disagreements. Report the sources separately because their evidence modalities and selection rules differ. The overall research-completion estimate does not increase from blank templates or software tests alone.

## Updated post-implementation planning estimate (2026-12-05)

The earlier 72% coding / 40% research estimate is superseded by the latest implementation report: **76% coding**, **40% research evidence**, and **54% overall** (`0.40 x 76 + 0.60 x 40 = 54.4`, rounded). This remains a judgment-based planning estimate. The 100-case severity packet is still blank, and the new software has not produced human research metrics.

## Latest verification and reviewer-pack status (2026-12-05)

The latest full test suite passed **104 tests with 0 failures**. The 100-case VCDB/WitFoo pack in `data/risk_assessment/severity_review_v2/` is supplementary; its v1 predecessor remains preserved but must not be distributed because a serialized evidence cell exceeded common spreadsheet limits. V2 uses a shared read-only evidence table and passed manifest hash, cell-size, evidence-reference, paired-case, context, and blank-review-field checks. The synopsis-sized 400-alert-anchor GUIDE handoff is now in `data/risk_assessment/guide_synopsis_alert_review_v1/`; see [`SYNOPSIS_ALERT_REVIEW_GUIDE.md`](SYNOPSIS_ALERT_REVIEW_GUIDE.md). Neither pack contains human labels, so research-completion estimates do not increase. See [`IMPLEMENTATION_ROADMAP.md`](IMPLEMENTATION_ROADMAP.md) and [`TESTING_AND_VALIDATION_REPORT.md`](TESTING_AND_VALIDATION_REPORT.md).

The synopsis explicitly targets 200–500 labelled alerts. The primary handoff has since been aligned to that unit and size: `data/risk_assessment/guide_synopsis_alert_review_v1/` contains 400 selected alert anchors, one per each of 400 GUIDE incidents, with parent incident context. There are 565 alerts associated with those parent incidents, but only 400 selected anchors are review cases. The 100-case VCDB/WitFoo packet is supplementary. See `SYNOPSIS_ALERT_REVIEW_GUIDE.md` for the unit definition and evidence limitations.
