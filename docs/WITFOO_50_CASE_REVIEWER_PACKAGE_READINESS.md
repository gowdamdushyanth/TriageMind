# WitFoo 50-Case Reviewer Package Readiness

**Audit date:** 2026-12-05  
**Package inspected:** `data/risk_assessment/witfoo_alert_severity_pilot_v1/`  
**Status meanings:** PASS = requirement is met by the package and named companion materials; FAIL = requirement is not met; NEEDS ATTENTION = partly met or constrained in a way that must be considered before use.

## Overall readiness

**NEEDS ATTENTION.** The package is structurally ready for two independent reviewers to conduct a **feasibility and evidence-sufficiency pilot**. It is **not ready to be represented as a severity-ready alert dataset or as the synopsis's final severity evaluation**. Each packet contains one sanitized event signal, not a verified SOC alert, and does not supply documented business impact, asset criticality, compromise outcome, containment, or recovery. Reviewers must be allowed to mark cases insufficient; no severity category should be forced.

### Requirement-by-requirement results

| # | Requirement | Status | Evidence and remaining issue |
|---:|---|---|---|
| 1 | Both reviewer forms contain the same 50 cases | **PASS** | Each CSV has 50 unique `case_id` values; the two ID sets match exactly. |
| 2 | Their case orders are different | **PASS** | The same IDs appear in different row orders. |
| 3 | Each case has sufficient evidence and traceable source references | **NEEDS ATTENTION** | All 50 evidence IDs resolve to one source item per case. Each item names `signals/signals.parquet`, its `artifact_id` and a record pointer; all 50 pointers resolve in the original source file. But evidence sufficiency for severity is not established: each packet has only one sanitized signal, without surrounding events or verified alert/incident outcome or impact. The structured `event_time` is not reported in all 50 selected rows; the separate dataset timestamp is an artifact/ingest time. Do not call these 50 severity-ready. |
| 4 | Four severity categories are clearly explained | **PASS** | `docs/SEVERITY_FRAMEWORK.md` defines LOW, MEDIUM, HIGH and CRITICAL with evidence criteria, examples and uncertainty guidance. It must accompany the reviewer form. |
| 5 | Reviewers can select INSUFFICIENT EVIDENCE | **PASS** | `reviewer_instructions.md` says to enter exactly `INSUFFICIENT` in `evidence_sufficiency`, explain missing facts, and leave severity and numeric fields blank. The CSV uses typed controlled values rather than a spreadsheet dropdown. |
| 6 | Reviewers can record severity reasoning | **PASS** | Forms include `rationale`, `missing_information`, `contradictory_evidence`, `reviewer_notes`, impact-dimension notes, and evidence-ID citation fields. |
| 7 | Likelihood and impact scoring instructions are understandable | **PASS** | The pilot handout says the two 0–4 ratings are separate human judgments, not probabilities or model scores; each needs evidence IDs; missing evidence must not be scored zero; and insufficient cases leave scores blank. The full scale in `docs/SEVERITY_FRAMEWORK.md` must be supplied. |
| 8 | No severity labels have been pre-filled | **PASS** | All severity, sufficiency, confidence, rationale and 0–4 response fields are blank in both 50-row reviewer forms. The coordinator adjudication rows remain `PENDING`. |
| 9 | Instructions explain independent assessment | **PASS** | The new pilot-specific `reviewer_instructions.md` says both reviewers receive the same evidence in different orders, must work independently, must not exchange decisions or view the other form, and must return only their own form. |
| 10 | Private source keys and adjudication files are separated from reviewer materials | **PASS** | `case_source_key.csv` and `adjudication_template.csv` are now in `data/risk_assessment/private/witfoo_alert_severity_pilot_v1/`, outside the reviewer package directory. The coordinator README says not to share the manifest or full JSONL packet either. |

## Evidence and unit-of-analysis limitations

The 50 cases are one source-selected live incident-lead signal each. WitFoo's dataset card does not establish that each signal is a conventional SOC alert or confirmed attack. Each case contains a single sanitized event item; no sibling signals, surrounding traffic, graph context, customer SOC alert, or independently sourced incident report is included.

The data-time check found **7 of 1,232 candidate anchors** with finite structured `event_time`; the 50 sampled anchors have **0 of 50**. All 50 have the dataset's `timestamp`, which is the Precinct artifact/ingest clock. A timestamp inside the message remains unnormalized source text. Missing structured event time and missing impact are explicitly marked as not reported; no value has been inferred.

The case-level references are reproducible: every evidence item has a source path, artifact ID, source pointer and dataset attribution. This proves provenance, not severity sufficiency. The private source-key mapping is not needed to review the supplied evidence and must not be shared.

## Corrections made during this readiness audit

- Added `reviewer_instructions.md` with the WitFoo-specific unit, blind-review workflow, exact insufficiency entry, reasoning fields, and score-entry rules. This avoids relying on the general reviewer guide, which describes an older mixed-source pack and may confuse reviewers of this WitFoo-only pilot.
- Updated the coordinator `README.md` to list the exact files to provide to each reviewer and the allowed-values reference.
- Moved the blank `adjudication_template.csv` from the package directory into the private coordinator directory beside the source key. The reviewer forms were not modified.
- Corrected all 50 evidence items and serialized packets to say the structured `event_time` is **not reported**, rather than leaving an empty timestamp that could be mistaken for an omitted packet field. Source messages were preserved unchanged.
- Corrected the manifest and the related WitFoo audit reports: a prior count treated NaN as a present event time. The verified count is 7/1,232 anchors, and 0/50 in this pilot.
- Updated `scripts/prepare_witfoo_alert_severity_pilot.py` so future fresh outputs treat NaN as missing and place the adjudication template in the private directory.

No raw WitFoo data, source labels, existing reviewer decisions, or the synopsis were changed. The source checksum still matches the package manifest. The readiness audit confirmed both forms were blank before these package corrections.

## Exact reviewer handoff

Give Reviewer 1:

- `data/risk_assessment/witfoo_alert_severity_pilot_v1/reviewer_1.csv`
- `data/risk_assessment/witfoo_alert_severity_pilot_v1/evidence_items.csv`
- `data/risk_assessment/witfoo_alert_severity_pilot_v1/reviewer_instructions.md`
- `docs/SEVERITY_FRAMEWORK.md`
- `data/risk_assessment/severity_review_v2/allowed_values.json`

Give Reviewer 2 the same shared materials, but only `reviewer_2.csv`. Do not give either reviewer the other form, private directory, coordinator README, manifest, or `evidence_packets.jsonl`. Do not send the general `docs/REVIEWER_ANNOTATION_GUIDE.md` for this pilot because its mixed-source sample description is not specific to this package.

Before describing this as synopsis-compliant alert annotation, the supervisor should confirm that a WitFoo incident-lead signal is an acceptable operationalization of “alert.” Without that confirmation, describe the work only as exploratory lead-signal feasibility review. The approved synopsis recommends 200–500 independently labelled alerts; this 50-case pilot does not meet that target.

## Verification record

- Reviewer rows: 50 + 50; identical case sets; different orders.
- Evidence rows and traceable source pointers: 50 + 50; all pointers resolve to the source Parquet records.
- Pre-filled severity labels and reviewer decisions: 0.
- Finite structured event times: 0/50 pilot cases; recorded as not reported.
- Private case keys/adjudication rows: 50 each, both outside the reviewer materials.
- Source file and preparation-script hashes: match the manifest.
- No severity annotation, adjudication, model evaluation, or training was performed.
