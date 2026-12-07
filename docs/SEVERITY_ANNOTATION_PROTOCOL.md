# Independent Severity Annotation Protocol

> **Primary synopsis-aligned handoff:** use the 400 selected GUIDE alert-anchor cases in `data/risk_assessment/guide_synopsis_alert_review_v1/` and follow [`SYNOPSIS_ALERT_REVIEW_GUIDE.md`](SYNOPSIS_ALERT_REVIEW_GUIDE.md). The synopsis recommends 200–500 labelled alerts. This package reviews 400 alert anchors, one per distinct incident; its evidence remains metadata-only, so insufficiency must be recorded rather than guessed. The separate 100-case VCDB/WitFoo pack in `data/risk_assessment/severity_review_v2/` is a supplementary incident-level pilot, not a substitute for the synopsis alert target. Older GUIDE forms remain preserved and are not the current handoff.

## Goal and label separation

The target is incident severity on four ordered levels: **LOW, MEDIUM, HIGH, CRITICAL**. GUIDE's `IncidentGrade` is a separate SOC triage outcome (`TruePositive`, `BenignPositive`, or `FalsePositive`), not severity. The GUIDE paper describes triage as determining an incident's nature and reports these triage grades; it does not define a crosswalk to this project's four severity labels ([GUIDE paper](https://arxiv.org/abs/2407.09017)). Do not convert `IncidentGrade`, category, suspicion, verdict, remediation, or model outputs into severity labels. The supplied GUIDE CSV has no `Severity` column.

`INSUFFICIENT EVIDENCE` is a reviewer decision flag, not a fifth severity class. When a reviewer selects it, leave that reviewer's severity field blank, explain why, and exclude the record from severity-model metrics while still reporting the insufficient-evidence rate and rater agreement on that decision.

## Incident-level rubric

Annotate the **incident**, using the strongest impact supported by the evidence packet. Do not score the alert category or threat name by itself. Require evidence for both the incident behavior and the relevant scope/impact before assigning HIGH or CRITICAL. The examples below are hypothetical rubric examples; they are not labels assigned to GUIDE records.

| Label | Criteria | Evidence expected | Illustrative example |
|---|---|---|---|
| **LOW** | Isolated, contained, or blocked activity; no evidence of successful unauthorized access, execution, persistence, material data exposure, or service impact. Low consequence is supported by the packet rather than inferred from silence. | A blocked/failed event or confirmed benign/contained activity, event outcome, and enough asset/context information to establish no material impact. | A single blocked sign-in attempt, with no successful session or related activity in the incident evidence. |
| **MEDIUM** | Credible suspicious activity or a limited compromise/attempt that warrants investigation, but no supported HIGH/CRITICAL impact. Scope and consequences are limited or not yet shown to be material. | Repeated or corroborated suspicious events; relevant account/device/entity; time sequence or outcome; evidence that no broader impact is established, when available. | Repeated credential attempts followed by containment, with no confirmed privileged access, persistence, data exposure, or service disruption. |
| **HIGH** | Confirmed unauthorized access, exploitation, privilege abuse, persistence, or limited lateral movement with material but contained impact; or credible sensitive-data exposure affecting a bounded scope. No evidence establishes the widespread/destructive or major critical-service impact required for CRITICAL. | Corroborating telemetry for successful access/action, affected assets/accounts, privilege or data sensitivity, scope, and containment/impact status. | Confirmed compromise of one privileged account and access to a sensitive system, contained before broader spread or major outage. |
| **CRITICAL** | Evidence supports active destructive activity, ransomware, substantial confirmed exfiltration, widespread compromise, loss of control of a major environment, or major disruption to a critical service. | Multiple corroborating events or incident findings establishing the destructive action or compromise, breadth, business/service criticality, and actual or ongoing impact. | Ransomware encryption spreading across multiple business-critical systems, or confirmed large-scale exfiltration of highly sensitive data. |

### Decision and uncertainty rules

1. Select the highest level whose criteria are supported by the packet, not the worst plausible outcome. An ATT&CK technique, `Category`, `ThreatFamily`, `IncidentGrade`, `SuspicionLevel`, or `LastVerdict` value alone is not sufficient evidence of severity.
2. Distinguish attempted from successful activity; one affected entity from broad scope; suspicious indicators from corroborated compromise; and technical activity from business impact.
3. If evidence supports a lower level but a higher-level threshold is uncertain, assign the lower supported level, mark uncertainty, and state the missing evidence. Do not upgrade based on speculation.
4. Select **INSUFFICIENT EVIDENCE** when the packet cannot establish the incident behavior, outcome, scope, asset/business criticality, data impact, or service impact needed to distinguish a defensible severity. Do not label LOW merely because no impact details were supplied.
5. GUIDE's current annotation summaries are metadata-only. Numeric alert-title codes, a category name, entity types, and counts without event details, outcome, asset criticality, or impact are normally insufficient to distinguish these severity bands. Reviewers should use the flag rather than guess.

Each non-insufficient label must have a rationale tied to specific packet facts (field/value and time or evidence item where available). Record uncertainty even when a label is assigned. Do not put personal identifiers or raw secrets in rationale text.

## Independent two-reviewer workflow

1. Freeze the 400 selected incident IDs, evidence packets, rubric version, source hash, and organization-grouped split. The split and source-key mapping remain private and are not shown to reviewers.
2. Give Reviewer 1 only `guide_severity_annotation_v2_annotator_1.csv` and Reviewer 2 only `guide_severity_annotation_v2_annotator_2.csv`. Both forms contain the same record IDs in the same order and identical context fields, but only that reviewer's response fields. Neither reviewer may see the other's file or discuss individual records before submitting a locked copy.
3. For every incident, each reviewer independently enters exactly one uppercase severity label or sets their insufficient-evidence flag to `YES` and leaves the severity blank. They provide a rationale, uncertainty notes, and an insufficient-evidence reason when applicable. Do not alter IDs, context, row order, or headers.
4. After both files are returned and frozen, check IDs/rows, missing responses, valid label values, rationales, and insufficient-evidence flags. Do not reconcile the labels before measuring agreement.
5. Calculate pre-adjudication raw agreement, a four-class confusion matrix, class support, unweighted Cohen's kappa, and **quadratic-weighted Cohen's kappa**. Report both statistics on all complete rating pairs and separately on jointly sufficient, labelled records; use the jointly sufficient subset as the primary severity-agreement estimate. Severity is ordinal, so weighted kappa is useful, but it can mask important disagreements. Also report agreement on sufficient/insufficient decisions, the count each reviewer excluded, and the count of jointly sufficient records.
6. A third reviewer or agreed domain adjudicator resolves disagreements after the agreement calculation. Preserve both original labels and rationales. Record the final adjudicated label or final insufficient-evidence decision and a separate adjudication explanation; never replace the independent labels with the adjudicated result.
7. Only after adjudication, join the private source-key and organization split. Keep organizations disjoint between train, validation, and test. Use validation data for any model/threshold choices; do not inspect test metrics during development. The current 400-record split has 252 train, 73 validation, and 75 test incidents across 133, 44, and 45 organizations respectively, with no organization crossing splits.
8. If the eligible label count or HIGH/CRITICAL support is too small, report the study as an annotation/agreement pilot and collect richer or additional authorized cases. Do not claim that 400 records alone ensure a reliable severity model evaluation.

## GUIDE suitability and current limitations

The local 2.43 GB training CSV has 9,516,837 evidence rows, 730,778 `(OrgId, IncidentId)` incidents, and 1,666,227 `(OrgId, IncidentId, AlertId)` associations. The `Id` field maps one-to-one to the organization-scoped incident key, so it repeats across evidence rows and is not a row-unique ID. Thus a CSV row is an evidence-level record; incidents aggregate multiple alerts, and alerts may be represented by multiple evidence rows. The sampled unit is an incident, not a row or an alert. GUIDE's published hierarchy likewise distinguishes evidence, alerts, and incidents.

The raw file has 45 fields, including IDs/timestamps, alert/detector/category metadata, entity/evidence roles, device/file/IP/URL/account indicators, product triage grades, verdict/suspicion values, and remediation fields. It does not contain a `Severity` column or a free-text incident narrative/business-impact label. A complete-row scan found 22,559 exact repeated rows beyond the first occurrence (12,560 repeated-row groups); this is about 0.24% of evidence rows and is distinct from the expected repeated evidence rows within incidents/alerts.

The row-level `IncidentGrade` distribution is:

| `IncidentGrade` | Rows | Share of nonblank grades |
|---|---:|---:|
| `TruePositive` | 3,322,713 | 35.10% |
| `BenignPositive` | 4,110,817 | 43.43% |
| `FalsePositive` | 2,031,967 | 21.47% |
| Blank | 51,340 | — |

These are GUIDE triage grades, not severity classes. Several contextual fields are mostly empty: `ResourceType` is blank on 9,509,762 rows (99.93%), `ThreatFamily` on 9,441,956 (99.21%), `ActionGrouped` and `ActionGranular` on 9,460,773 each (99.41%), `SuspicionLevel` on 8,072,708 (84.83%), `LastVerdict` on 7,282,572 (76.52%), and `MitreTechniques` on 5,468,386 (57.46%).

The selected 400-incident pack is a reservoir sample, not stratified on a severity target. It contains 358 incidents with one associated alert and 42 with multiple alerts; only six summaries contain a ThreatFamily. `AlertTitle` values are codes. Context summaries omit raw event/log text and business-service criticality. These limitations may make many records insufficient for severity annotation. A 400-incident sample can support a preliminary rubric/usability and inter-rater agreement pilot if enough records are assessable; it is not automatically sufficient for stable model-performance claims, especially class-specific HIGH/CRITICAL recall.

The original v2 forms were blank at preparation time. Two completed rating files were received from Downloads on 2026-12-05. The user clarified that Claude generated their ratings using two accounts, so these are not human annotations. The private source-key file maps sample IDs to source `OrgId`/`IncidentId`; never share it with reviewers. The original GUIDE CSV is unchanged.


## Evaluator readiness update (2026-12-05)

The annotation evaluator checks matching record IDs, duplicate rows, label values and the private split key; it reports raw agreement, Cohen kappa, quadratic-weighted kappa, class support, confusion matrix, and sufficient/insufficient decision agreement before adjudication. It produces no labels and trains no model. See the dated results below; adjudication and severity-model evaluation remain incomplete.

## Risk-score separation

The human annotation form captures the reference severity band, evidence rationale, uncertainty, and insufficient-evidence decision. It intentionally does not ask reviewers to calculate or view TriageMind's numeric risk score. The risk score is a system output and should be generated separately after human labels are locked, then compared with adjudicated severity. Current risk components and weights are provisional heuristics; the existing 20-case score output uses illustrative/synthetic labels. GUIDE's metadata-only packets do not contain full logs needed by the current risk evaluator, so scores must not be inferred from the summaries and reported as validated results.

## Claude-generated GUIDE rating files (exploratory only, 2026-12-05)

Both files contain the same 400 IDs and matching evidence/context fields and pass structural checks. Per the user, Claude generated both rating sets in separate accounts. Among 295 complete rating pairs, exact model-to-model agreement is 198/295 (67.12%); kappa is 0.5053 and quadratic-weighted kappa 0.7195. Insufficient flags agree on 310/400 (77.5%), kappa is 0.1419, and 90 decisions differ. These figures are exploratory Claude-output agreement only, not human reliability or severity ground truth.

Do not adjudicate the Claude ratings into ground truth. Two actual human reviewers should independently label from the evidence packets, without seeing Claude suggestions or the other human reviewer's labels. After both forms are locked, a human adjudicator can resolve disagreements. These Claude outputs contain no matching CRITICAL ratings and cannot validate a severity model.
