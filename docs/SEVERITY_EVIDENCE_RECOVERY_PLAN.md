# Severity Evidence Recovery Plan

**Prepared:** 2026-12-05  
**Purpose:** Establish whether the current GUIDE records can support the project's four-band severity annotation and define what evidence is needed next.

## Audit conclusion

The current 400-record GUIDE packet cannot be made into strong severity evidence by adding the remaining CSV columns. The source contains evidence-level rows and incident metadata, but not readable event narratives or confirmed business impact. The GUIDE paper says sensitive values are pseudonymized and then replaced with random IDs, and timestamps are perturbed. The local source also has no four-band `Severity` column. Its `IncidentGrade` is a triage label and must not be converted into severity.

The review packet already includes the interpretable fields most useful for initial context: alert and evidence counts, alert-time window, category, entity/evidence roles, operating-system metadata, and any available threat-family codes. Other potentially tempting fields do not repair the evidence gap:

- Device, account, file, URL, IP, and application values are anonymized codes, not readable event content.
- Alert-title and detector values are codes; a code or category does not establish what happened or its impact.
- `MitreTechniques` may indicate a mapped behavior but does not by itself prove success, scope, or impact.
- `IncidentGrade`, `SuspicionLevel`, `LastVerdict`, and response/remediation fields are separate product judgements or actions, not the project's severity ground truth.
- Alert volume and a `Machine` entity do not establish compromise, business criticality, or consequence.

Therefore, the six severity ratings described in the latest Reviewer 2 summary are not confirmed by stronger evidence merely because those records have more rows or a Machine entity. The new Reviewer 2 CSV itself was not present in the project or attached with that summary, so its row contents have not been independently checked.

## Evidence required for a defensible label

For each case, preserve traceable source references and collect only facts supported by the source:

1. What activity was observed, with a source artifact and time or sequence.
2. Whether the activity succeeded, failed, was blocked, or remains unknown.
3. What accounts, devices, or services were affected, and the supported scope.
4. Whether privileged access, persistence, lateral movement, sensitive-data access/exfiltration, or destructive action is confirmed.
5. Any actual confidentiality, integrity, or availability impact, including outage or service disruption.
6. Asset or business-service criticality when the source establishes it.
7. Containment/recovery facts and unresolved uncertainty.

Record source facts before severity labels. Do not fill gaps with guesses, attack-category mappings, model output, or fabricated scores. Use `data/risk_assessment/severity_evidence_intake_template.csv` as a source-evidence worksheet; it contains no labels and no fabricated cases.

## Valid routes to obtain richer evidence

### Route A — authorized incident/alert records

Use a lab or organization dataset only if the data owner authorizes its use and the records include readable, deidentified event details and outcome/impact context. GUIDE's random IDs cannot be joined back to Microsoft's customer records, so extra private context cannot be attached to the existing GUIDE IDs unless the data owner supplies a legitimate mapping.

### Route B — public incident reports as a separate severity sample

The official VERIS Community Database (VCDB) provides public-disclosure incident records and source URLs. It is a plausible source for evidence-rich **incident-level** severity cases, but it is not an alert-level dataset, has no ready-made LOW/MEDIUM/HIGH/CRITICAL target, and is biased toward incidents that were publicly disclosed. Treat it as a separate supplementary study, not as a replacement for or merge with GUIDE. Human reviewers would still need to inspect the underlying cited report, apply the rubric independently, and record insufficient evidence where the report lacks impact details.

## Reviewer workflow after evidence is obtained

1. Freeze the source snapshot, selection method, case IDs, evidence packet, and rubric version.
2. Give both reviewers the same evidence but separate blank response forms; do not expose either reviewer's ratings to the other.
3. Require a source-linked rationale and uncertainty note for every severity label; allow insufficient evidence.
4. Calculate pre-adjudication agreement, then adjudicate disagreements without overwriting original ratings.
5. Only evaluate the severity/risk system on adjudicated eligible cases. Report exclusions and per-class support; do not claim validated performance if evidence or HIGH/CRITICAL support is inadequate.

## Source references

- GUIDE paper (dataset hierarchy, intended triage labels, and anonymization): https://arxiv.org/abs/2407.09017
- Official VCDB description and repository links: https://verisframework.org/vcdb
- VERIS incident summary guidance: https://verisframework.org/incident-track.html

