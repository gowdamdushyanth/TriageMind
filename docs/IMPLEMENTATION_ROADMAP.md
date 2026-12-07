# TriageMind implementation roadmap

**Status checked: 2026-12-05.** This is an implementation and research plan, not a claim that the full synopsis has been validated. Current repository facts are summarized in [`MASTER_IMPLEMENTATION_COMPLETION_REPORT.md`](MASTER_IMPLEMENTATION_COMPLETION_REPORT.md), [`PROJECT_AUDIT.md`](PROJECT_AUDIT.md), and [`SYNOPSIS_TRACEABILITY.md`](SYNOPSIS_TRACEABILITY.md).

## Current state

Implemented software includes read-only source adapters for six local datasets, provenance-carrying VCDB/WitFoo evidence packets, a four-band human severity rubric, paired review-pack preparation and validation, agreement metrics, an unresolved adjudication queue, local ATT&CK metadata exposure, and a read-only severity explainer in Streamlit. The current 100-case severity pack is blank and prepared for human review. The latest full automated suite passed 101 tests; see [`TESTING_AND_VALIDATION_REPORT.md`](TESTING_AND_VALIDATION_REPORT.md).

The implementation is a research prototype. Independent human severity labels, adjudication, model validation on those labels, ATT&CK relevance judgments, and claim-level grounding review do not exist yet. No implementation percentage should be interpreted as research completion.

## Ordered work plan

| Stage | Work | Entry condition | Completion evidence |
|---|---|---|---|
| 1. Severity review | Two independent reviewers complete their separate v2 forms using the same read-only evidence table and rubric. | Coordinator confirms reviewer independence, ethics/data handling, and forms open correctly in chosen spreadsheet software. | Locked returned files, completed-field checks, source-stratified sufficiency and agreement report. |
| 2. Adjudication | A qualified human reviews disagreements and evidence, recording a decision or unresolved status. | Reviewer files are frozen and their agreement summary is saved. | Completed adjudication records; no automatic resolution. |
| 3. Severity analysis | Report class support, insufficiency, disagreement, confidence, and evidence limitations by source. Train/evaluate a classifier only if label quantity and class support justify it. | Human annotations pass validation and the advisor approves the analysis plan. | Versioned analysis, data split manifest, metrics with uncertainty and limitations. |
| 4. ATT&CK evaluation | Create a behavior-to-technique scenario set; have independent experts adjudicate exact technique IDs and evidence support; split by technique family before tuning. | Reviewers and scenario source/licensing rules are settled. | Locked development/test sets and retrieval metrics on held-out families. |
| 5. Grounding evaluation | Run an approved, privacy-cleared generation pilot (mocked tests remain offline); independently annotate claims, citations, contradictions, and abstentions. | Authorized incident inputs and any required API approval are available. | Archived run metadata and adjudicated claim-level grounding results. |
| 6. ML/cross-source validation | Resolve dataset field semantics and label compatibility, complete group-aware/temporal or external testing where justified. | A source mapping has authoritative definitions and no target leakage. | Reproducible manifests, class-wise metrics, leakage checks, and caveats. |
| 7. Ablation and performance | Run task-matched A1–A5 arms and representative workload benchmarks without mixing task metrics. | Required labeled data and locked configurations exist. | Versioned ablation and benchmark reports. |
| 8. Thesis and release | Reconcile every claim to preserved outputs; include data provenance, limitations, setup, and reproduction details. | Advisor and institutional review of data/ethics are complete. | Final reviewed report and clean-environment reproduction record. |

## Change and experiment controls

- Raw datasets, official UNSW results, existing models, experiment outputs, and the SQLite database are preserved. New experiments must use fresh versioned output directories and record input hashes, configuration, random seed, split strategy, software versions, and output hashes.
- Keep source label meanings separate. Do not convert GUIDE IncidentGrade, VCDB codes, or automated WitFoo fields into severity targets.
- Use the original official UNSW split as a benchmark with its documented repeated-vector/conflicting-label limitation. The group-disjoint run is a separate generalization experiment, not a replacement benchmark.
- Use synthetic fixtures and mocked clients in automated tests. No live Gemini request or paid service call is part of the current validation record.
- Change existing plans only when new observed evidence justifies it; append dated status instead of silently rewriting historical results.

## Immediate next action

Hand out the **400-case synopsis-aligned GUIDE alert-anchor pack** in `data/risk_assessment/guide_synopsis_alert_review_v1/`: one reviewer CSV per person, plus the shared read-only evidence table, [`SYNOPSIS_ALERT_REVIEW_GUIDE.md`](SYNOPSIS_ALERT_REVIEW_GUIDE.md), and [`SEVERITY_FRAMEWORK.md`](SEVERITY_FRAMEWORK.md). Keep the source key, manifest, JSONL and adjudication template with the coordinator. The 100-case VCDB/WitFoo pack remains a supplementary incident-level pilot. Human review is the current critical path.
