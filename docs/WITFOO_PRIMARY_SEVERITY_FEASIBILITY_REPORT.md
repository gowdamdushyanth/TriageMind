# WitFoo Primary Severity Feasibility under Design C

**Date:** 2026-12-05  
**Synopsis checked:** `TriageMind_Revised_Research_Project_Synopsis_2026_27.docx`, including Sections 6, 7, 9, 10, 14, 15, 26 and 28  
**Related research records checked:** `docs/SEVERITY_SYNOPSIS_TRACEABILITY.md`, `docs/FINAL_SEVERITY_RESEARCH_DESIGN.md`, `docs/SEVERITY_DATASET_SUITABILITY_AUDIT.md`, `docs/SEVERITY_REVIEW_CORRECTION_PLAN.md`, `docs/PROJECT_COMPLETION_PLAN.md`, `docs/RESULTS_EVIDENCE_AUDIT.md`  
**Source audit:** `docs/WITFOO_ALERT_CANDIDATE_ELIGIBILITY_AUDIT.md`

## Decision

Design C remains the scope-preserving design: an alert-level severity evaluation is primary; GUIDE remains a separate alert-context/evidence-sufficiency comparison; VCDB remains a separate incident-level study. WitFoo should not be described as the primary alert-level severity set yet.

The local WitFoo release can support a **50-case feasibility pilot** based on one dataset-defined live incident-lead signal per non-shared incident group. The source labels are hidden and are not severity ground truth. Its evidence is technically traceable, but the data card does not establish that a signal is a conventional alert, and the selected packets do not report business impact, asset criticality, confirmed exploitation, service disruption, data exposure, containment or recovery.

The actual independently sufficient case count is **unknown**. The structural pool of 1,232 groups exceeds 200, but it does not prove that 200–500 severity-assessable alert cases exist. The pilot sample itself has 50/50 `action=block`, no message matches a broad outcome-word scan, and no packet contains a documented operational-impact finding. Reviewers may still interpret raw messages, but must not convert `block` or missing impact into LOW.

## Synopsis traceability and implications

Section 15 of the approved synopsis calls for a separate alert set with a predefined rubric, recommends at least two evaluators, calls for Cohen's Kappa, and recommends 200–500 alerts for stronger evaluation. It permits a smaller pilot but says conclusions will be weaker. Section 14 requires weights and thresholds to be selected on validation data and independently assessed using labelled alerts; they are not ground truth by themselves. Sections 6, 7 and 26 require independent severity validation and reportable severity metrics such as Accuracy, Macro-F1, High Recall, Critical Recall, confusion matrix and Cohen's Kappa.

Therefore:

1. **The 50-case package is a pilot, not the final severity evaluation.** It does not meet the recommended sample size and must not be reported as doing so.
2. **The source unit remains unresolved.** WitFoo labels these records as incident leads/signals. Until the research supervisor accepts this as the alert-level operationalization, results must be called lead-signal feasibility results, not alert-level results.
3. **The evidence-sufficiency denominator must be reported.** Report how many cases each reviewer marks sufficient/insufficient, and the joint-sufficiency set. Severity metrics use only the prespecified eligible/jointly sufficient evaluation cases, with counts and uncertainty made explicit; do not turn insufficient cases into a class.
4. **A pilot that changes the rubric or evidence packet is development work.** If reviewers' feedback prompts changes, keep these pilot cases out of a locked final test set. If the rubric and procedure are frozen and unchanged, any future inclusion must be predeclared and separated from weight/threshold selection.
5. **The primary risk-model evaluation is still blocked.** No model output is being validated by these blank forms. Risk components, weights and thresholds must be operationalized using evidence and validation data, then compared with locked independent human references. The existing engineering score is not a reference label.

## Dataset roles under Design C

| Dataset | Unit and intended role | Use in severity research | Boundary |
|---|---|---|---|
| Microsoft GUIDE | Alert/incident alert records with source metadata | Keep as a separate evidence-sufficiency and abstention comparison. Existing selected 400 packets were reported by reviewers to lack severity-determining impact evidence. | Do not map `IncidentGrade` to LOW/MEDIUM/HIGH/CRITICAL. Do not force labels. |
| WitFoo Precinct6 v2.1.0 | Sanitized live source-event signals, incident-lead labels, graph-linked groups | Use for technical telemetry, graph/correlation experiments, and the new candidate lead-signal feasibility pilot. | Does not currently establish a separate alert object, independent severity ground truth or sufficient realized-impact evidence. Automated labels, source severity, status, scores and generated reports remain withheld. |
| VCDB | Publicly documented security incidents | Keep as a separate incident-level severity study if selected records have sufficiently detailed cited reports and the study explicitly uses an incident unit. | VCDB cases are not alerts and cannot be added to the synopsis's 200–500 alert target. VERIS fields do not become severity labels automatically. |

These sources can complement one another only when units, rubrics, denominators and conclusions remain separate. Do not pool GUIDE alerts, WitFoo lead signals and VCDB incidents into one undifferentiated alert sample.

## Pilot package and sampling

New blank pilot files are in `data/risk_assessment/witfoo_alert_severity_pilot_v1/`. The reproducer is `scripts/prepare_witfoo_alert_severity_pilot.py`; the source input path and SHA-256, candidate calculation, sampling rule, reviewer-file hashes and private-key reference are in the package manifest.

The candidate frame was built from 7,728 source-designated live lead rows and 1,584 incident IDs. After excluding groups touched by a multi-incident-linked lead, 1,232 non-shared groups remain. One anchor was selected per group; a deterministic SHA-256 rank of seed `20261205` selected 50. The anchor is the earliest finite structured `event_time`; if none is present, selection falls back to dataset `timestamp`, then `artifact_id`. Only 7 of 1,232 anchors have a finite structured `event_time`, and none of the 50 pilot anchors does. The packet now marks this field `not reported` and separately preserves the dataset's artifact/ingest timestamp. The source incident UUID is confined to a separate coordinator-only key. The two reviewer files contain the same 50 cases in different stable orders, with blank decisions and separate numeric likelihood/impact fields.

This simple hash-random pilot avoids selecting cases by WitFoo severity, status or suspicion scores. It does not guarantee severity balance or evidence sufficiency. The 50-case sample is also constrained by the source-designated malicious-lead frame, which makes it unsuitable for prevalence estimates.

### How the reviewers should use it

1. First obtain supervisor confirmation that a dataset-defined incident-lead signal is an acceptable alert-level unit for the synopsis. If not, do not present this as the synopsis's alert evaluation; retain it as exploratory technical-signal review.
2. Give Reviewer 1 `reviewer_1.csv`, `evidence_items.csv`, `reviewer_instructions.md`, the severity framework and the allowed-values reference; give Reviewer 2 the same shared materials but only `reviewer_2.csv`. The general reviewer guide describes an older mixed-source pack and may confuse this WitFoo-only pilot. Keep the other response form, the private key, manifest, evidence JSONL and adjudication template from reviewers. The source key and adjudication template are stored under `data/risk_assessment/private/witfoo_alert_severity_pilot_v1/`.
3. Each reviewer works independently, cites evidence IDs, records a written rationale, and completes the impact dimensions. They may select INSUFFICIENT and leave severity/confidence/numeric ratings blank. Absence of evidence is not zero impact; `action=block` alone is not an explicit no-impact finding.
4. Lock both returned files before comparing them. Use `scripts/evaluate_severity_reviews.py` for sufficiency agreement and severity agreement on cases meeting the evaluator's completion rules. Report raw agreement, Cohen's Kappa, quadratic weighted Kappa where applicable, category support and confusion matrix. Treat a 50-case pilot's small/jointly-sufficient denominator as a limitation; kappa may be unstable or undefined.
5. A human adjudicator resolves disagreements only after independent decisions are locked. Preserve initial reviewer decisions and adjudication separately. The evaluator does not adjudicate or generate labels.

The included 0–4 likelihood and impact ratings are human, evidence-backed annotation inputs. They are separate from the four-band label and from the application's model score. Do not expose model risk output to reviewers or compute it from missing evidence.

## Is 200–500 realistically achievable from WitFoo?

**Not established.** There are 1,232 structural groups, but only 0 confirmed severity-eligible alerts before review. The structural pool is large enough in count alone; the source does not provide the context needed to know whether at least 200–500 will satisfy the rubric. The candidate-frame label is machine-derived, and one lead signal is not confirmed to equal one alert. The 50 pilot is the fastest defensible next measurement of the insufficiency problem, not proof that the final target can be reached.

After the pilot:

- If reviewers can distinguish severity bands using traceable source facts and the supervisor accepts the unit, define and freeze a selection protocol. Screen further cases against evidence criteria without using source severity/disposition as a target. Select across groups and, if possible, organizations/time while keeping every source group and all linked records together. Avoid placing the same incident, shared signal, or organization-specific identity in both development and test partitions.
- Determine the final number from actually reviewed evidence, not the 1,232 pool size. Do not pad to 200. If fewer than 200 cases are sufficient, report the smaller study as a pilot with limited conclusions, as the synopsis permits, and document the constraint.
- If most cases are insufficient or the unit is rejected, seek authorized richer alert/SOC records or a suitable public alert dataset with source-documented outcomes and impact. Otherwise ask the supervisor to approve a written synopsis amendment before changing the severity unit to incident-level. Do not silently count VCDB incidents toward the alert target.

## Recommended next step

Have the supervisor confirm the lead-signal-versus-alert unit, then send the new 50-case pilot under the independent workflow above. Review the returned sufficiency rate before expanding. Preserve the original GUIDE forms and all existing 100-case VCDB/WitFoo forms unchanged. No human annotation, severity evaluation, or model validation has been completed by preparing this pilot.
