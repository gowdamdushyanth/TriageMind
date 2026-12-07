# TriageMind

TriageMind is a research prototype for cybersecurity alert triage. It combines a Streamlit demonstration app, offline log parsing, candidate MITRE ATT&CK retrieval, an optional Gemini explanation path, and separate experimental code for network attack classification and risk assessment.

The revised project synopsis is the research specification. Dataset attack categories and operational severity are separate outputs; a retrieved ATT&CK technique is a candidate that requires analyst validation.

## Repository map

- `app/` — Streamlit demonstration interface.
- `app/views/network_flow_view.py` — separate UNSW-NB15 flow attack-category demonstration.
- `src/triage/` — IOC extraction, offline triage, ATT&CK enrichment/retrieval, and network-flow model inference.
- `src/evidence/` and `src/datasets/` — provenance-preserving human evidence packets and read-only adapters for local dataset formats.
- `src/severity/` — the evidence-first human severity rubric, evidence-reference checks, inter-rater agreement, adjudication queue, and review-only risk index.
- `src/ai/` — Gemini-assisted report generation.
- `src/risk/` — risk scoring and confidence abstention.
- `src/database/` — SQLite incident persistence.
- `scripts/` — model training, experiment/evaluation, and GUIDE annotation-sample preparation scripts.
- `scripts/evaluate_grounding.py` — grounding metrics from independently reviewed report-item annotations.
- `data/datasets/` — local UNSW-NB15, ToN-IoT, BoT-IoT, Microsoft GUIDE, VCDB, and WitFoo Precinct6 sources. Raw data remains unchanged; provenance and completeness caveats are in `docs/DATASET_INVENTORY.md`.
- `data/risk_assessment/guide_synopsis_alert_review_v1/` — primary synopsis-sized blank GUIDE review pack: 400 selected alert anchors, one per distinct incident, with parent-incident context, paired forms, evidence IDs, risk-rating fields, allowed values, and a hash manifest. Evidence is metadata-only; reviewers can mark insufficient.
- `data/risk_assessment/private/guide_synopsis_alert_review_v1/` — private case-to-source/AlertId key. Do not distribute with reviewer forms.
- `data/risk_assessment/severity_review_v2/` — separate supplementary 100-case VCDB/WitFoo incident-level pilot; it does not replace the synopsis alert sample. The retained v1 pack has oversized spreadsheet cells and must not be distributed.
- `data/risk_assessment/` also contains synthetic illustrative labels; these are not independent validation labels.
- `models/`, `results/` — saved estimators and existing experiment outputs.
- `mitre/` — local Enterprise ATT&CK STIX corpus.
- `docs/PROJECT_COMPLETION_PLAN.md` — synopsis-aligned completion checklist.
- `archive/` — preserved dated snapshot, historical source, and code-export files moved under the approved organization plan; `docs/ARCHIVE_MOVEMENT_MANIFEST.json` records every source/destination, byte count, and verified SHA-256.
- `docs/48_HOUR_COMPLETION_SPRINT.md` — deadline-driven plan, dependencies, and reporting gates.
- `docs/SYNOPSIS_TRACEABILITY.md` — requirement-to-code-to-evidence status.
- `docs/RESULTS_EVIDENCE_AUDIT.md` — interpretation and limitations of currently saved results.
- `docs/DATA_PROVENANCE.md` — fixed local dataset/ATT&CK versions, hashes, and source references.
- `docs/RESEARCH_REPORT_DRAFT.md` — synopsis-aligned report draft, with unsupported claims explicitly withheld.
- `docs/SEVERITY_ANNOTATION_PROTOCOL.md` — annotation rubric and evaluation procedure for a valid severity set.
- `docs/SEVERITY_FRAMEWORK.md` — evidence-based four-band criteria, 14 impact dimensions, uncertainty rules, and a separately defined review risk index.
- `docs/REVIEWER_ANNOTATION_GUIDE.md` — separate-file blind review handoff, completion instructions, and post-lock evaluation procedure.
- `docs/DATASET_INTEGRATION_GUIDE.md` — source-specific read-only adapter behavior and label-semantics guardrails for all six datasets.
- `data/risk_assessment/GUIDE_REVIEWER_INSTRUCTIONS.md` — separate-file, blinded reviewer handoff instructions and evidence limitations.
- `scripts/evaluate_guide_severity_annotations.py` — merge returned independent rater files and calculate pre-adjudication agreement/support; it does not invent labels or model predictions.
- `docs/PUBLIC_SEVERITY_DATASET_GUIDANCE.md` — public data recommendation and careful use of GUIDE for new severity annotations.
- `docs/GROUNDING_ANNOTATION_PROTOCOL.md` — claim/action/identifier review procedure.
- `docs/RETRIEVAL_ANNOTATION_PROTOCOL.md` — ATT&CK query-label rules, adjudication, and train/development/test separation.

## Setup

Use Python 3.11 or newer from a real Python installation, not the Microsoft Store execution-alias stub. From the repository root:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If the `py` launcher is not installed, replace the first command with `& 'C:\Path\To\Python311\python.exe' -m venv .venv` using the actual path to your installed interpreter. This workspace currently has Python 3.13.14 available in `.venv`.

The semantic ATT&CK retrieval path uses Sentence Transformers and FAISS. Its first run may download the embedding model from Hugging Face. The offline rule-based triage path does not require a Gemini API key. To enable Gemini analysis, copy `.env.example` to `.env` and set `GEMINI_API_KEY` to a key you provide. Do not commit `.env` or share its contents.

`requirements.txt` pins the direct dependencies used in the current working environment. For an exact restore of the recorded Windows/Python 3.13.14 environment, use `python -m pip install -r requirements-lock-win-py313.txt`; this snapshot is platform-specific and should be refreshed after dependency changes.

## Launch the demonstration app

```powershell
streamlit run app/app.py
```

Choose offline rules or Gemini analysis from the New Incident page. Gemini requests send incident text to Google's API; use only data you are authorized to share. Retrieval can use Sentence-BERT semantic, lexical, alpha-weighted hybrid, or reciprocal-rank fusion. The displayed alpha setting is exploratory until selected on a labelled validation set. Reports are preliminary analyst aids and recommendations are not executed automatically.

The **Network Flow Classifier** page accepts a CSV with the trained UNSW-NB15 feature schema, displays attack-category predictions separately from incident severity, and lets you inspect a feature-preserving contextual representation and retrieve candidate ATT&CK techniques. Its model and retrieval scores are uncalibrated ranking signals; do not use them as Low/Medium/High/Critical labels or proof of a technique.

## Experiments

Run scripts from the repository root so their relative data and output paths resolve. Each script's arguments, random seeds, and output files should be checked before use. Existing outputs under `results/` are historical artifacts; regenerate them before treating them as final project evidence. The synopsis-aligned experiment status and remaining work are tracked in `docs/PROJECT_COMPLETION_PLAN.md`.

The saved UNSW multiclass outputs can be audited without retraining:

```powershell
python scripts/audit_unsw_multiclass_overlap.py
python scripts/generate_unsw_multiclass_figures.py
```

The overlap audit compares the official test score with an explicitly filtered test subset and reports identical-feature label conflicts. The filtered score is diagnostic only because removing rows changes test composition. The figure generator writes class counts and impurity-based Random Forest importances; impurity importance is a model diagnostic, not a causal explanation. Both scripts preserve the saved estimators and official metrics.

ATT&CK retrieval evaluation reads reviewed labels from `data/grounding/retrieval_pilot_queries.csv` or a replacement CSV. The current rows are marked unreviewed, so they require `--allow-unreviewed` and remain exploratory:

```powershell
python scripts/evaluate_mitre_retrieval.py --allow-unreviewed --output-dir results/mitre_retrieval_alpha_audit_csv
python scripts/plot_mitre_retrieval_pilot.py
```

For a research evaluation, add adjudicated rows and validation/test split assignments using `data/grounding/retrieval_annotation_template.csv` and follow `docs/RETRIEVAL_ANNOTATION_PROTOCOL.md`. Do not pass `--allow-unreviewed` for final held-out metrics.

## Independent severity review

The application includes a **Severity Framework** explainer page; it does not assign an incident severity. The synopsis recommends 200–500 labelled alerts. For that study, use the 400 alert-anchor cases in `data/risk_assessment/guide_synopsis_alert_review_v1/` and follow `docs/SYNOPSIS_ALERT_REVIEW_GUIDE.md`. Give each reviewer only their own CSV and give both the shared read-only `evidence_items.csv`, guide, and rubric. Do not expose the private source key, manifest, JSONL, or adjudication template. The separate 100-case VCDB/WitFoo pack is supplementary, not the main synopsis sample. After both files are locked, evaluate them in a new results directory:

```powershell
python scripts/evaluate_severity_reviews.py `
  --reviewer-1 <locked-reviewer-1.csv> `
  --reviewer-2 <locked-reviewer-2.csv> `
  --evidence-items data/risk_assessment/guide_synopsis_alert_review_v1/evidence_items.csv `
  --output-dir results/guide_synopsis_alert_review_v1
```

This calculates agreement and an unvalidated impact-by-likelihood index only when complete cited inputs exist; it does not assign or adjudicate labels. No severity-model result exists until real independent human reviews are returned, adjudicated, and evaluated under a locked protocol.

## Research limitations

The prototype's rule engine and risk model are not operationally validated security controls. A small pilot annotation set cannot support broad severity claims without annotation-method and agreement evidence. Cross-dataset scores are comparable only for explicitly compatible features and labels. Retrieval similarity is not proof that a technique occurred. Preserve these limits in demonstrations and the final report.

## Research and implementation protocols

The current work plan and verification state are in `docs/IMPLEMENTATION_ROADMAP.md` and `docs/TESTING_AND_VALIDATION_REPORT.md`. Severity evidence, paired review/adjudication, dataset handling, ML experiments, RAG grounding, and ATT&CK mapping are described in `docs/SEVERITY_EVIDENCE_METHODOLOGY.md`, `docs/ADJUDICATION_PROTOCOL.md`, `docs/DATASET_INTEGRATION_GUIDE.md`, `docs/ML_EXPERIMENT_PROTOCOL.md`, `docs/RAG_GROUNDING_METHODOLOGY.md`, and `docs/ATTACK_MAPPING_METHODOLOGY.md`. `docs/DATA_PROVENANCE.md` and `docs/PROPOSED_PROJECT_STRUCTURE.txt` are the provenance and project-structure records; no duplicate documents were added for those topics.
