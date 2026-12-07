# TriageMind Severity Review Correction Plan

**Status:** Proposed only; no reviewer forms or evidence packets were regenerated.  
**Depends on:** [`SEVERITY_DATASET_SUITABILITY_AUDIT.md`](SEVERITY_DATASET_SUITABILITY_AUDIT.md).  
**Preservation rule:** Keep all existing datasets, review files, private keys, raw source records, historical results, and scripts intact. Any approved replacement must be a new versioned output with its own manifest and provenance.

## 1. Recommendation

Use **VCDB only** as the primary human severity evidence set, at incident granularity, after source verification. Target a synopsis-scale set of 300–500 **source-verified incidents only if that many pass the predefined evidence and deduplication checks**. The local strict candidate filter identifies 548 records in 534 victim/source groups, including 528 groups beyond the existing VCDB 50; these figures show that a 300-case curation target is plausible, not guaranteed. If fewer than 300 survive source checking, report the exact feasible count and obtain supervisor approval before changing the study's promised sample size.

The distinction between alerts and incidents must be resolved before the new set is called synopsis-compliant. VCDB records are public incidents, not alert records. If the synopsis requires 300–500 labelled **alerts**, the proposed VCDB incident study is a method/unit amendment. Do not relabel incidents as alerts or claim equivalence. The 400-case GUIDE alert-anchor pack remains appropriate only for a separate alert-triage/abstention question where insufficiency is an outcome of interest.

Do not combine VCDB and WitFoo in the primary reviewer denominator. Combining public incident reports with machine-correlated sanitized telemetry would mix evidence provenance and record units; it would make agreement and sufficiency hard to interpret. Retain the 50/50 VCDB/WitFoo pack as a historical, blank pilot. If a future multi-source study is approved, analyze each source separately and report source-stratified agreement/results.

## 2. Existing file disposition

| Existing files | Proposed handling |
|---|---|
| `data/risk_assessment/guide_synopsis_alert_review_v1/` | Preserve as the original 400-case GUIDE pack. Do not overwrite or delete. Mark as superseded for primary severity evidence only in future documentation, after approval. |
| `data/risk_assessment/guide_synopsis_alert_review_v2/` | Preserve the enriched evidence table, coverage report, manifest, blank forms, and packet. Do not overwrite. It is useful evidence of GUIDE's missing-context limitation. |
| `data/risk_assessment/severity_review_v1/` and `severity_review_v2/` | Preserve the 100-case mixed pack and its evidence/results exactly. The current v2 reviewer forms are blank; do not treat the randomly selected 50 VCDB cases as automatically source-verified for a new study. |
| `data/risk_assessment/private/` | Preserve all keys and private Claude audit artifacts with their existing access restrictions. Claude-generated results are not human annotations and must not enter the new reference set. |
| Raw GUIDE, VCDB, WitFoo and network datasets | Read-only inputs. No extraction in place, edits, re-labeling, or replacement. |

Any future package should use a new name such as `data/risk_assessment/severity_review_v3_vcdb/` and a separate coordinator-only key. It must never write into v1 or v2 paths. The manifest should record input hashes, archive member paths, script/config hashes, exact filters, rejected cases/reasons, source-verification date, and counts at every stage.

## 3. Proposed evidence-first selection and extraction pipeline

### Stage A — Freeze and inventory

1. Read the VCDB archive directly and calculate its SHA-256 before processing; record it in a new run manifest.
2. Preserve the archive and all original JSON. Record archive-member path, source `incident_id`, victim/source identifiers, summary/reference presence, and parse status.
3. Report parse failures and skip only malformed records in the generated candidate table, with their archive paths and reasons. Never edit or “repair” the raw JSON.
4. Keep current VCDB candidate-filter counts as reproducibility checks: 11,776 parsed records, 5,600 current-rule candidates, 5,087 victim/source groups, and the strict field-rich pool of 548 records/534 groups. If a rerun disagrees, stop and reconcile before sampling.

### Stage B — Resolve identity and deduplicate incidents

1. Assign a new deterministic internal case key from the unique archive-member path, not `incident_id` alone. Store the original `incident_id` and all victim/source identifiers in a private key.
2. Detect duplicate archive records and repeat reports of the same event. Compare source URL, victim, event date, summary, and source identifiers. Keep a provenance link to every source record that contributes evidence.
3. Make one reviewer case per distinct incident. If two archive records describe the same event, combine only their source references as separate evidence items after coordinator review; do not silently drop either source record. If identity is uncertain, exclude from the primary sample or mark for manual resolution before release.
4. Do not use model features, source class labels, ATT&CK category, number of alerts, number of entities, or predicted severity for case selection.

### Stage C — Verify external source evidence

For each candidate, a coordinator must inspect the cited source page or an authorized primary source and verify that it supports the local summary. Capture only concise, rights-respecting excerpts or factual paraphrases needed for review. Every evidence item should include:

- new `case_id` and unique `evidence_id`;
- exact archive member, JSON pointer, and source `incident_id` in the private key;
- source publisher/title, full URL, publication date when available, and retrieval date;
- an exact short quotation or clearly marked source-reported paraphrase;
- the directly supported fact (e.g., source reports unauthorized account access, or reports possible disclosure of a stated number of records);
- whether the source is primary, secondary, vendor, regulator, or organization statement;
- stated uncertainty, contradiction, attribution, and missing context;
- explicit separation of source report claims from VERIS/automated metadata.

Do not turn “may have exposed,” a coded `Exfiltrate` value, a suspected actor, an automated disposition, or a reported number into confirmed compromise or impact without the source actually supporting it. Do not include automated severity, detector category, threat family, ATT&CK label, or model score in the reviewer packet. Preserve an evidence pointer for every material rationale. Prefer official organizational/regulatory notices and primary reporting; retain secondary reporting with that source limitation visible.

### Stage D — Predefine inclusion and insufficiency

Use evidence availability, not anticipated severity, to include cases. At minimum, a case should have a source that can be inspected and a report with concrete incident facts beyond a bare category/code. Build a pre-review evidence checklist covering:

- event result/access status;
- affected entity or data/service scope;
- confidentiality, integrity, or availability consequence;
- operational disruption/recovery where reported;
- asset/service criticality if the source establishes it;
- source uncertainty and corroboration.

Do **not** require every fact to be present: that would select only spectacular disclosures and bias the study. Do require enough facts to let an annotator distinguish evidence from unknowns. Keep `INSUFFICIENT EVIDENCE` as a valid reviewer response. A source-report case that still lacks scope, outcome, or contextual consequence must remain insufficient, not be guessed into LOW. No candidate count is a severity label.

The 548 strict candidates should first go through source verification and identity checks. Report accepted, rejected, duplicate-linked, and insufficient-after-source-review counts and reasons. Only then draw the final sample. If the 300–500 target cannot be supported without weak cases, use the defensible smaller sample and report the deviation; do not pad to meet a number.

### Stage E — Select and package the sample

1. Select the final sample deterministically from source-verified candidates and record the seed and ordered case IDs in the private manifest.
2. If case diversity is needed, stratify on **evidence dimensions** (for example, confirmed account access, reported data exposure, disruption documented, conflicting/uncertain reporting), never on severity labels or dataset detector categories. Keep selection strata separate from later label distribution.
3. Retain all four severity options and `INSUFFICIENT EVIDENCE`; include rationale, confidence and numeric likelihood/impact only if the approved protocol requires them and the reviewer has evidence citations. Unknown is not zero.
4. Produce one shared immutable evidence table, two copies with the same records/context and independent randomized row orders, and a separate coordinator-only adjudication file. Do not include previous reviewer judgments, Claude outputs, or source labels.
5. Validate only structure, traceability, blinding, and provenance before handoff. This validation does not validate severity correctness.

## 4. Independent human review and evaluation

1. Two human reviewers independently receive the same selected source-backed evidence and the approved rubric. They do not see each other's forms, prior judgments, model outputs, or adjudication file.
2. Each reviewer records severity only when evidence is sufficient, cites evidence IDs for each material claim, writes a rationale, and marks missing/contradictory facts. Otherwise they select `INSUFFICIENT EVIDENCE` and leave severity/risk ratings blank.
3. Each reviewer returns and locks their own file before any comparison. Preserve the originals as immutable received artifacts and checksum them.
4. First report evidence-sufficiency agreement over all cases, including raw agreement and Cohen's kappa. Then report severity agreement only for cases both reviewers rated sufficient and completed. Report raw agreement, confusion matrix, class support, Cohen's kappa, and quadratic weighted Cohen's kappa. Calculate and report denominators; label a statistic `NA` if undefined or unsupported. Agreement is reliability, not truth.
5. An independent human adjudicator reviews disagreements after both forms are locked, cites the evidence, records a reason, and may leave a case unresolved/insufficient. Do not overwrite the independent ratings with adjudication.
6. Report results separately by source (for a VCDB-only primary set this is still useful by source type/quality), evidence sufficiency, and severity class. If HIGH or CRITICAL has little/no support, report that limitation; do not invent or reweight labels to create balance.
7. Train/evaluate any later severity model only after a locked, adjudicated reference exists. Keep duplicate incident/source families in one split, reserve a blind test set, and do not use the test partition for sampling rules or tuning.

## 5. Realistic sample-size statement

The local evidence supports a **candidate** pool of 534 unique victim/source groups under the stricter structural screen; 528 are not in the current VCDB 50. External-source verification, duplicate-event resolution, source accessibility, contradictory reports, and reviewer sufficiency will reduce that number. A 300-case source-verified incident sample is a reasonable planning target, with expansion up to 500 only if cases remain adequately evidenced. The audit cannot promise that 300 or 500 will survive source verification, and it cannot promise representation in all four severity bands.

For a full two-reviewer study, the human workload is two complete independent reviews per included case plus adjudication of disagreements. The 100 mixed v2 packet should not be counted as completed annotation; both local reviewer forms are blank.

## 6. Human decisions required before implementation

The next implementation should wait until the project owner/supervisor resolves these protocol decisions:

1. Does the approved synopsis require 300–500 **alerts**, or may it be amended to 300–500 **incidents** for severity annotation? VCDB supports incident-level evidence, not alert-level reproduction.
2. Is VCDB's secondary-public-report evidence acceptable for the research question, with source claims clearly labeled and independently checked?
3. Who will verify the public sources and who will serve as the adjudicator? Are the two reviewers available to label the same final cases independently?
4. Can the sample target be reduced if fewer than 300 candidates pass source verification and the evidence-sufficiency screen?
5. Does the institution/supervisor require an ethics, privacy, or licensing review for use and distribution of the public-report excerpts and VCDB's CC BY-SA 4.0 material?

No source, case, severity, or reviewer decision needs to be fabricated to proceed. These are study-design approvals, not reasons to modify existing results.

## 7. Explicitly out of scope for this correction

- Converting GUIDE `IncidentGrade`, VCDB VERIS fields, WitFoo labels/disposition, network attack labels, ATT&CK technique, or model output into TriageMind severity.
- Editing the original 400 GUIDE forms, the 100 mixed forms, previous annotations, or any historical evaluation.
- Changing original datasets, removing records, relabeling or merging raw records, training a new classifier, or claiming the human evaluation has run.
- Automatically assigning LOW, MEDIUM, HIGH, CRITICAL, likelihood, impact, or risk scores.

