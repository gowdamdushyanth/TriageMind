# TriageMind Project Audit

**Inspection snapshot:** 2026-12-05, Asia/Kolkata.  
**Scope:** Full project tree, including hidden items, `.venv`, downloaded data, archives, outputs, and caches.  
**Mode:** Read-only inspection. The only files created for this request are the four requested audit/plan documents in `docs/`.

## Executive summary

TriageMind is a working research prototype with a Streamlit application, a rule-based log triage path, an optional Gemini report path, local MITRE ATT&CK retrieval, a SQLite incident store, a separate UNSW-NB15 flow-classification view, and research scripts/results that are not all integrated into the application.

The existing top-level layout is mostly coherent: application code, source modules, scripts, tests, configs, data, models, results, MITRE data, and documentation already have separate homes. The main organization issues are a dated full-project snapshot at the root, source snapshots mixed with active code, an old tree listing, shared-source exports at the root, one manual live-API script at the root, incomplete Git metadata, and locally stored research data not uniformly excluded by `.gitignore`.

The first recursive scan counted 130,807 files and 47,960,642,923 bytes across the project, including `.venv`, caches, and data. Those initial totals are not final because the WitFoo Precinct6 directory was actively downloading during that scan. At 16:45 IST it contained about 98,858 files and 8,243,085,365 bytes; Hugging Face `.lock` and `.incomplete` markers and a long-running Python process were observed at 16:46. After the user reported completion, a read-only refresh at 17:03 IST found 102,783 files / 8,427,973,117 bytes under its `raw/` directory, all expected key data artifacts, and no `.lock` or `.incomplete` markers. Its local README identifies the dataset release as **2.1.0**, built 2026-09-22; that does not match the user's reported 2.6.0, so the exact version/source should be resolved before research use. No organization or dataset mutation has occurred.

No Git repository metadata was found (`.git` is absent), and the Git command-line tool is unavailable in this environment. A `.gitignore` file exists, but tracked/untracked status, branches, commits, and Git history cannot be audited.

## Existing application architecture

```text
Streamlit entry point: app/app.py
  ├─ Dashboard, New Incident, Network Flow Classifier
  ├─ Incident Analysis, Incident History, Settings/Capabilities
  └─ New Incident
       ├─ src/triage/parser.py: IOC extraction and offline rule triage
       ├─ src/risk/: heuristic risk components and mapping abstention
       ├─ optional src/ai/gemini_client.py
       │    ├─ local ATT&CK enrichment/retrieval
       │    └─ optional generation trace under data/grounding/authorized_generation_runs
       └─ src/database/db_manager.py -> data/triage_mind.db

Network Flow Classifier
  ├─ src/triage/network_classifier.py
  ├─ models/unsw_nb15_multiclass/random_forest.joblib
  └─ ATT&CK candidate retrieval from mitre/enterprise-attack.json

Research scripts -> configs/ + data/ -> models/ and results/
```

ATT&CK retrieval loads `mitre/enterprise-attack.json`, encodes technique text with `sentence-transformers/all-MiniLM-L6-v2`, and builds a FAISS inner-product index in memory. No project-local persistent embedding index/vector database was found. `knowledge_base/` is empty. The sentence-transformer weights may be cached in the local Python/Hugging Face environment; they are not a tracked project corpus here.

The app uses project-root-relative paths for the database, model, and ATT&CK data. `app/app.py` also imports `styles` and `views` as top-level modules after adjusting `sys.path`; scripts/configs commonly use fixed paths under `data/`, `models/`, and `results/`. Moving active code or these resources would require import/path edits and could change launch behavior. The README's documented launch is `streamlit run app/app.py` from the project root.

## Root files and environment

- `README.md`: application overview, launch instructions, experiment commands, and limitations.
- `requirements.txt`: direct dependencies; `requirements-lock-win-py313.txt`: full Windows/Python 3.13 lock snapshot.
- `.env.example`: blank Gemini key setting; `.env`: 68-byte local secret/config file. Its contents were deliberately not read or printed.
- `.gitignore`: excludes `.env`, `.venv`, Python bytecode, the local database, GUIDE, severity private data, and authorized Gemini traces. It does not currently exclude the other large local dataset directories, models, or results. There is no Git metadata to determine whether anything was tracked.
- `test_gemini.py`: manual script that submits a sample log to `GeminiTriageClient.analyze_logs`; running it with a configured key can make an external/possibly billable API call. It was inspected but not run.
- `tree_listing.txt`: static October 2026 snapshot; it is stale and is not a live inventory.
- `__pycache__/`: generated bytecode cache.
- `.venv/`: 47,180 files, about 1.49 GB; Python 3.13.14 is present. It is local runtime state and must remain in place.

No `pyproject.toml`, `setup.py`, `tox.ini`, `.github/workflows/`, or other build/CI configuration was found. The `src/` modules use namespace-package behavior; only `src/risk/__init__.py` is present under `src/`.

## Application and Python source inventory

### `app/` (11 Python files plus bytecode caches)

- Entry/theme: `app.py`, `styles.py`, `__init__.py`.
- Views: `views/dashboard_view.py`, `views/new_incident_view.py`, `views/network_flow_view.py`, `views/analysis_view.py`, `views/history_view.py`, `views/prototypes_view.py`.
- Historical source copies: `app_backup_before_stage1.py`, `views/new_incident_view_before_gemini.py`.

### `src/` (14 Python files plus bytecode caches)

- `src/ai/`: `gemini_client.py`, `gemini_response.py`, `generation_trace.py`.
- `src/database/`: `db_manager.py`.
- `src/risk/`: `__init__.py`, `abstention.py`, `risk_assessment.py`, `risk_model.py`.
- `src/triage/`: `models.py`, `parser.py`, `mitre_enrichment.py`, `mitre_retrieval.py`, `network_classifier.py`, and historical `mitre_enrichment_before_dataset.py`.

### `scripts/` (33 Python files plus bytecode caches)

`audit_unsw_calibration_test_overlap.py`, `audit_unsw_multiclass_overlap.py`, `benchmark_concurrency.py`, `benchmark_system.py`, `check_unsw_overlap.py`, `compare_cross_dataset_features.py`, `diagnose_cross_dataset.py`, `evaluate_grounding.py`, `evaluate_guide_severity_annotations.py`, `evaluate_mitre_retrieval.py`, `evaluate_risk_model.py`, `evaluate_ton_iot_balanced_groups.py`, `evaluate_ton_iot_feature_ablation.py`, `evaluate_ton_iot_group_split.py`, `evaluate_unsw_group_disjoint.py`, `generate_permutation_importance.py`, `generate_unsw_graphs.py`, `generate_unsw_multiclass_figures.py`, `inspect_unsw_dataset.py`, `investigate_unsw_conflicts.py`, `plot_mitre_retrieval_pilot.py`, `prepare_guide_severity_annotation_v2.py`, `prepare_guide_severity_sample.py`, `run_ablation_study.py`, `run_unsw_calibration_abstention.py`, `run_unsw_model_comparison.py`, `test_mitre_retriever.py`, `train_cross_dataset_baseline.py`, `train_ton_iot_baseline.py`, `train_unsw_baselines.py`, `train_unsw_multiclass.py`, `validate_cross_dataset_feature_compatibility.py`, and `validate_cross_dataset_mapping.py`.

The scripts were inspected as code, not classified from their filenames alone. Their actual responsibilities group as follows:

- **Dataset diagnostics and compatibility:** the UNSW inspection/overlap/conflict scripts read the original train/test tables and audit feature-vector overlap; the cross-dataset comparison/diagnostic/validation scripts inspect schema, provenance, label direction, or compatibility and some write separate audit JSON. The compatibility validators explicitly do not establish semantic equivalence from numeric similarity alone.
- **Model fitting and evaluation:** `train_unsw_baselines.py`, `train_unsw_multiclass.py`, `run_unsw_model_comparison.py`, `train_ton_iot_baseline.py`, and `train_cross_dataset_baseline.py` fit separate experiment models; the ToN-IoT grouped/ablation evaluators and UNSW group-disjoint evaluator run distinct evaluation protocols. The cross-dataset transfer script itself warns that the mapping is not sufficiently verified for a scientific transfer claim.
- **Calibration, abstention, ablation, and performance:** `run_unsw_calibration_abstention.py` runs a separate calibration/selective-prediction experiment; `run_ablation_study.py` validates the configured A1–A5 matrix and executes only the available local flow-classifier subset; `benchmark_system.py` and `benchmark_concurrency.py` measure local component and SQLite concurrency behavior. Gemini execution is disabled by the benchmark configuration.
- **Retrieval, grounding, and severity research:** `evaluate_mitre_retrieval.py` evaluates reviewed ATT&CK queries and separates development selection from held-out scoring; `evaluate_grounding.py` consumes human-adjudicated grounding labels; `evaluate_guide_severity_annotations.py` evaluates returned independent reviewer forms but does not generate labels; `prepare_guide_severity_sample.py` and `prepare_guide_severity_annotation_v2.py` create de-identified/blinded review packets without assigning labels. `evaluate_risk_model.py` uses the explicitly synthetic illustrative severity labels and is diagnostic only.
- **Figures and manual helpers:** the graph/figure, permutation-importance, and retrieval-pilot scripts generate artifacts from saved inputs/models; `test_mitre_retriever.py` is a manual script under `scripts/`, not a test-suite module. The root `test_gemini.py` can make an external API call and was not run.

### `tests/` (15 Python test modules plus bytecode caches)

`test_ablation_runner.py`, `test_abstention.py`, `test_cross_dataset_guard.py`, `test_database_manager.py`, `test_gemini_response.py`, `test_grounding_eval.py`, `test_guide_annotation_evaluator.py`, `test_guide_annotation_prep.py`, `test_network_classifier.py`, `test_parser.py`, `test_research_validation_metrics.py`, `test_retrieval_evaluator.py`, `test_retrieval_fusion.py`, `test_risk_assessment.py`, and `test_risk_model.py`.

The tests were not run during this inspection. Existing documents disagree on historical suite counts: `docs/SYNOPSIS_TRACEABILITY.md` says 76 passed, while `docs/MASTER_IMPLEMENTATION_COMPLETION_REPORT.md` says 78/78. Treat those as dated reports, not a current verification result.

## Configurations, documentation, models, and results

### Configurations (9 JSON files)

`ablation_matrix.json`, `ablation_runner_v1.json`, `cross_dataset_feature_compatibility.json`, `cross_dataset_mapping_v2.json`, `performance_benchmark.json`, `performance_concurrency_v1.json`, `unsw_calibration_abstention.json`, `unsw_model_comparison_v1.json`, and `unsw_nb15_group_disjoint.json`.

Configuration status fields are not a reliable live run ledger by themselves. For example, `unsw_calibration_abstention.json` says `protocol_only_not_executed`, while both `results/unsw_nb15_calibration_abstention_v1/metrics.json` and `..._v2/metrics.json` say `executed`; the saved group-disjoint metrics say `completed`; and the ablation matrix says protocol-only while `results/ablation_framework_v1/run_manifest.json` records a `partial_flow_component_run`. Treat the per-run manifests and result artifacts as the stronger evidence for what executed, and retain these status disagreements as documentation debt rather than silently changing historical outputs.

### Documentation (21 Markdown files before adding the four requested audit files)

`48_HOUR_COMPLETION_SPRINT.md`, `ABLATION_PROTOCOL.md`, `CALIBRATION_ABSTENTION_PROTOCOL.md`, `CALIBRATION_RESEARCH_INTERPRETATION.md`, `CROSS_DATASET_FEATURE_COMPATIBILITY.md`, `CROSS_DATASET_VALIDATION_PROTOCOL.md`, `DATA_PROVENANCE.md`, `GROUNDING_ANNOTATION_PROTOCOL.md`, `MASTER_IMPLEMENTATION_COMPLETION_REPORT.md`, `PERFORMANCE_BENCHMARK_PROTOCOL.md`, `PROJECT_COMPLETION_PLAN.md`, `PUBLIC_SEVERITY_DATASET_GUIDANCE.md`, `RECENT_DATASET_COMPATIBILITY.md`, `RESEARCH_REPORT_DRAFT.md`, `RESULTS_EVIDENCE_AUDIT.md`, `RETRIEVAL_AND_GROUNDING_REVIEWER_GUIDE.md`, `RETRIEVAL_ANNOTATION_PROTOCOL.md`, `SEVERITY_ANNOTATION_PROTOCOL.md`, `SEVERITY_EVIDENCE_RECOVERY_PLAN.md`, `SYNOPSIS_TRACEABILITY.md`, and `UNSW_GROUP_DISJOINT_VALIDATION_PROTOCOL.md`.

These documents contain dataset provenance, protocol, status, completion, interpretation, and report-draft material. They are the primary project map but include dated estimates/results and the test-count discrepancy above.

### Models (13 serialized joblib files; about 1.01 GB)

- `models/ton_iot/random_forest.joblib`.
- `models/unsw_nb15/`: `decision_tree.joblib`, `logistic_regression.joblib`, `majority_classifier.joblib`, `random_forest.joblib`.
- `models/unsw_nb15_multiclass/`: same four model names.
- `models/unsw_model_comparison_v1/`: `decision_tree.joblib`, `hist_gradient_boosting.joblib`, `logistic_regression.joblib`, `random_forest.joblib`.

The application flow-classification path loads the multiclass UNSW Random Forest. Other model files are preserved research artifacts.

### Results (108 files; about 87.3 MB)

The 19 experiment groups are `ablation_framework_v1`, `cross_dataset`, `cross_dataset_compatibility_v1`, `cross_dataset_mapping_audit_v2`, `mitre_retrieval`, `mitre_retrieval_alpha_audit`, `mitre_retrieval_alpha_audit_csv`, `performance_benchmark_retrieval_v1`, `performance_benchmark_v1`, `performance_benchmark_v2`, `performance_concurrency_v1`, `risk_assessment`, `ton_iot`, `unsw_model_comparison_v1`, `unsw_nb15`, `unsw_nb15_calibration_abstention_v1`, `unsw_nb15_calibration_abstention_v2`, `unsw_nb15_group_disjoint`, and `unsw_nb15_multiclass`. They contain metrics, predictions, confusion matrices, reports, plots, manifests/config snapshots, and benchmark SQLite databases. They are historical research outputs and must remain intact.

## Data and local state

The six dataset directories actually present are UNSW-NB15, ToN-IoT, BoT-IoT, Microsoft GUIDE, VCDB, and WitFoo Precinct6. Exact paths, sizes, formats, archive contents, documentation, and completeness limits are in `docs/DATASET_INVENTORY.md`.

Other project data:

- `data/triage_mind.db`: SQLite database, 122,880 bytes, one `incidents` table with 28 rows. Schema/count were checked read-only; incident contents were not read.
- `data/grounding/`: five CSVs. `retrieval_evaluation_template.csv` has 64 unannotated rows (40 development, 24 test); `retrieval_pilot_queries.csv` has 10 rows marked `unreviewed_pilot`; the retrieval and claim-level annotation templates are blank. No authorized generation-run directory is present.
- `data/risk_assessment/`: blank 400-record GUIDE annotation forms, internal adjudication template/manifests, a private source-key/audit directory, an evidence intake template, and `labelled_incidents.csv` with 20 explicitly synthetic illustrative labels. These are distinct artifact types and should not be merged or represented as human ground truth.
- `data/benchmark/triagemind_microbenchmark_fixture.log`: one small synthetic benchmark fixture.
- `mitre/enterprise-attack.json`: 53,835,637-byte local ATT&CK STIX corpus; `docs/DATA_PROVENANCE.md` identifies it as Enterprise ATT&CK 19.2.
- `knowledge_base/` and `notebooks/` exist but are empty.

## Historical files, generated files, and exact duplicates

- `backup_2026-12-01/` contains a 96-file dated source/results/tests snapshot. All 96 files have same-path counterparts in the live tree; 74 are byte-identical and 22 differ (12 source files and 10 corresponding `.pyc` files). No backup-only paths were found. Keep the full snapshot because the changed copies preserve prior versions.
- Exact SHA-256 comparison of 334 non-dataset, non-`.venv`, non-bytecode files found three duplicate model pairs: Decision Tree, Logistic Regression, and Random Forest under both `models/unsw_model_comparison_v1/` and `models/unsw_nb15_multiclass/`. They are retained under separate experiment paths and referenced by separate configs; do not delete either copy.
- Other exact duplicate artifacts: the Random Forest confusion-matrix CSV appears under the comparison and multiclass result directories; the v1/v2 calibration reliability PNGs are identical; two private GUIDE-audit directories each contain an identical merged CSV and confusion matrix, although their agreement JSON differs. These copies may carry different run provenance and must be preserved.
- The scan also identifies zero-byte `app/__init__.py` and `src/risk/__init__.py` as byte-identical; they serve different package locations and are not redundant.
- The full 45+ GB dataset payload and `.venv` were not content-hashed for global duplicate detection. BoT-IoT raw/ground-truth archives are complementary collections, not duplicate files. No dataset file is proposed for removal.
- Generated caches include `__pycache__`/`.pyc` across source, tests, scripts, and the dated backup, plus the Hugging Face download cache inside the active WitFoo dataset path. Preserve them during this approval-gated organization.
- `_share/` contains five concatenated source-code text exports. `tree_listing.txt` is a stale inventory export. Three `*_before_*.py` files are historical source snapshots, not current imports. Their use is not evident from active source/config files; retain them as history.

## Organization and safety findings

1. Active code and research folders are mostly grouped sensibly. Moving datasets, models, results, configs, MITRE data, or `data/triage_mind.db` would require path changes; no such moves are proposed.
2. The WitFoo download appeared complete in the 17:03 IST refresh: expected `signals/`, `incident_signals/`, node/edge Parquet, metadata, and incident graph assets are present; the bundled verification report says zero violations and warnings, and no incomplete/lock markers were found. Keep the dataset in place. Recheck its status if substantial time passes before any approved organization work.
3. Raw datasets and research artifacts must be preserved. The proposed archive moves apply only to historical snapshots/exports and leave their internal structure intact; no deletion is proposed.
4. `.gitignore` is not comprehensive for the locally stored datasets, but there is no `.git` folder. Any change to ignore rules should be a separate approved Git-policy action.
5. `.env` was not opened. No secrets, dependencies, research methods, model files, results, database contents, or datasets were modified. No tests, app launch, download, Gemini request, or paid API call was made.


## Implementation refresh (2026-12-05, after the read-only audit)

The earlier inventory/plan above remains a snapshot of the repository before the approved implementation phase; its statement that no code/tests/app work had occurred is historical. Current additions are:

- `src/datasets/adapters.py`: read-only loaders for UNSW, ToN-IoT, BoT-IoT, GUIDE, VCDB, and WitFoo. The adapters retain source label meanings and do not silently join BoT raw/ground-truth files.
- `src/evidence/`: provenance-preserving evidence packet models and VCDB/WitFoo source adapters. WitFoo evidence uses an explicit field allow-list and excludes automated labels and reports; shared incident-linked signals are withheld from case review.
- `src/severity/`: four-band rubric constants, evidence-backed numeric risk-index formula, exact evidence-ID validation, paired completeness checks, Cohen and quadratic weighted kappa, source-stratified-capable confusion/support output, and an unresolved adjudication queue. The tool does not assign labels or adjudicate.
- `scripts/prepare_severity_review_pack.py` produced a distinct 100-case blank pilot: 50 VCDB and 50 WitFoo. Source hashes and eligibility counts are in its manifest; its private source key is separate. `scripts/evaluate_severity_reviews.py` only consumes two returned locked files and refuses a non-empty output directory.
- `docs/SEVERITY_FRAMEWORK.md`, `docs/REVIEWER_ANNOTATION_GUIDE.md`, and `docs/DATASET_INTEGRATION_GUIDE.md` document rubric, human workflow, dataset semantics and limits.
- The application has a read-only Severity Framework explainer view; it does not auto-score or store reviewer decisions.

No source dataset, official model/result, DB content, API key or Gemini service was used or changed for the evidence-packet preparation. The reviewer fields remain blank and no research severity result exists. The full repository tests and seven-view temporary-database AppTest have since passed; the current verification record is in `MASTER_IMPLEMENTATION_COMPLETION_REPORT.md`.

## Archive movement status (2026-12-05)

The six approved historical move groups are now at their proposed archive paths. The pre-move manifest is `docs/ARCHIVE_MOVEMENT_MANIFEST.json`; 105 files / 1,497,224 bytes passed exact post-move size and SHA-256 checks. No active source/config references to the moved individual historical source files remain. The dated source snapshot and exports are preserved byte-for-byte.
