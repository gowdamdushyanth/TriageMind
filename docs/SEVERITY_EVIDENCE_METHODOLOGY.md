# Severity evidence methodology

**Status checked: 2026-12-05.** This protocol specifies how the prepared evidence packet supports human assessment. It does not claim that any severity label has been collected or validated.

## Unit and provenance

The current pilot combines two distinct units: VCDB public incident records and WitFoo incident-linked signal groups. Each packet retains a pseudonymous case ID, original source-record reference, source version, source location/reference, record granularity, and item-level evidence IDs. The coordinator-only source key is separate from reviewer materials. Report source-specific results; the two sources are not interchangeable or a probability sample.

## Evidence classes

Reviewers distinguish:

1. **Directly observed in the supplied record** — a field or event explicitly present in the packet. For source reports, the reviewer's observation is that the report states it, not that the reported event was independently observed by TriageMind.
2. **Source-reported or source-coded** — claims or coding supplied by the original report or dataset. Preserve attribution and do not treat as independently verified fact.
3. **Analyst interpretation** — reviewer inference grounded in cited evidence IDs. Record rationale and uncertainty.
4. **Model-generated** — excluded from the current human evidence packets as a basis for ground truth. Any future model output must remain clearly identified and separately evaluated.
5. **Unknown, not observed, not applicable, or insufficient** — distinct states. Absence of a field is not evidence of no impact.

Every material dimension rating, likelihood rating, impact rating, and severity rationale should cite the evidence IDs that support it. Record evidence time when the source provides one; do not infer a time from file order. Capture contradictory facts and missing information explicitly.

## Source-specific extraction

- **VCDB:** retains source incident identifiers/references, narrative/source report text and selected coded fields with attribution. It is incident-level, and its coded categories are not four-band severity labels. Candidate filtering uses source completeness, not presumed severity.
- **WitFoo Precinct6:** packets use an allow-list of sanitized incident-linked signal fields. Automated labels, suspicion scores, ATT&CK tags, dispositions, generated reports, and machine-produced severity claims are withheld. Rows linked to multiple incidents are excluded; any incident with a shared linked row is excluded from the review pool. It is an automated telemetry/correlation source, not independent human severity ground truth.
- **GUIDE:** existing files describe alert/incident-triage records and IncidentGrade TP/BP/FP outcomes. Those outcomes do not establish impact severity. The current richer pilot is separate from the older 400-record GUIDE forms.
- **UNSW-NB15, ToN-IoT, BoT-IoT:** network-flow or telemetry tasks; they support traffic labels/features, not incident impact severity without separately collected evidence.

Detailed fields and exclusions are implemented in `src/evidence/` and described in [`SEVERITY_FRAMEWORK.md`](SEVERITY_FRAMEWORK.md), [`DATASET_INTEGRATION_GUIDE.md`](DATASET_INTEGRATION_GUIDE.md), and [`DATA_PROVENANCE.md`](DATA_PROVENANCE.md).

## Sufficiency and severity

The reviewer first records evidence sufficiency. If evidence is insufficient, severity and numeric risk ratings stay blank; list the missing evidence. When sufficient, record all 14 impact dimensions using the rubric states, select one of LOW/MEDIUM/HIGH/CRITICAL, assign confidence, and explain the cited facts and reasoning. Do not infer low severity from missing evidence and do not translate a source label into severity.

The optional research risk index is `100 × (likelihood / 4) × (impact / 4)`. Both ordinal ratings must be evidence-backed, have evidence-ID citations, and be entered only for a sufficient-evidence case. It is not a probability, calibrated score, validated severity threshold, or replacement for the separate existing operational heuristic.

## Sampling and limits

The 100-case pack contains 50 purposively selected VCDB cases and 50 WitFoo groups with 2–20 non-overlapping linked signals. Sampling rules and source hashes are recorded in the pack manifest. These filters improve reviewability but induce selection bias; the set does not estimate population severity distribution and is not representative of all incidents, SOC alerts, or either dataset. Reviewers may mark any case insufficient. A small pilot may produce too few jointly sufficient labels or too little class support for classifier training.

No human assessment, severity agreement, risk-index analysis, or severity-model metric exists until both independent forms have been completed, validated, and (where needed) adjudicated.
