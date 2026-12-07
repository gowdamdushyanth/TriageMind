# TriageMind Severity Dataset Suitability Audit

**Audit date:** 2026-12-05 (Asia/Kolkata)  
**Scope:** Read-only investigation of the existing GUIDE and VCDB/WitFoo severity-review materials and the locally available source datasets. No dataset, reviewer form, model, result, script, or existing document was changed by this audit.  
**Decision:** The 400-case GUIDE packet is unsuitable as the primary four-band severity evidence set. The local VCDB archive is the strongest existing candidate for an incident-level evidence review, subject to source-by-source verification. WitFoo should remain a separate telemetry/graph experiment, and GUIDE should remain a separate alert-triage or abstention experiment.

## 1. Executive findings

1. The two 400-row review versions are both entirely Microsoft GUIDE. They are one selected alert anchor per each of 400 GUIDE incidents, not 400 independent alerts with incident narratives. Their parent incidents contain 565 associated alerts in the seed sample. The repository versions of both reviewers' CSVs are blank.
2. The user's reported 400/400 `INSUFFICIENT EVIDENCE` result is consistent with the source and packet coverage. The returned completed review files are not present in the project, so the row-level reviewer result cannot be independently reproduced from local files.
3. GUIDE does contain sparse `ActionGrouped` and `ActionGranular` values for 14 of the selected cases. In the selected cases these record response actions such as account containment, password changes, account disablement, and device isolation. They can describe a product response, but do not establish that an attack succeeded or failed, that the response succeeded, or what impact occurred. `LastVerdict`, `SuspicionLevel`, `IncidentGrade`, category, threat-family, and ATT&CK values are triage/product labels, not four-band severity evidence.
4. VCDB has source-linked public incident summaries and useful VERIS fields. The existing broad eligibility rule yields 5,600 records; a stricter field-rich candidate filter yields 548 records across 534 victim/source groups, including 528 groups not represented by the current 50-case VCDB sample. This is a candidate pool, **not** 528 confirmed human-sufficient cases.
5. WitFoo locally contains much more technical context than the 50-case review packet uses: 2,011,674 live signals, 238,511 historical incident signals, 51,371 incident graphs/reports, and a merged graph with 47,585 nodes and 1,740,438 edges. Its labels and generated reports are produced by the Precinct correlation system; they are not independent severity ground truth. The graph may enrich technical timelines, but does not supply verified business impact or asset criticality.
6. No local dataset currently has an independently human-annotated TriageMind LOW/MEDIUM/HIGH/CRITICAL reference set. The number of records genuinely sufficient for each band is therefore **not yet known**. It cannot be inferred from source labels or from the count of fields present.
7. Recommended primary path: build a new, versioned, source-verified **VCDB-only incident-level** review sample. Preserve GUIDE for a separate experiment. Do not combine VCDB and WitFoo in one primary annotation pool because their record units, evidence types, provenance, and source-label generation differ.

## 2. Review files, provenance, and status

### 2.1 Files and record origin

| Local package | Cases | Source and unit | Current status |
|---|---:|---|---|
| `data/risk_assessment/guide_synopsis_alert_review_v1/` | 400 per reviewer | Microsoft GUIDE; one selected alert anchor with parent-incident metadata per GUIDE incident | Forms in repository are blank |
| `data/risk_assessment/guide_synopsis_alert_review_v2/` | 400 per reviewer | Same 400 GUIDE cases; expanded timestamp/entity metadata in a separate evidence table | Forms in repository are blank; this package reports 0/400 new severity-determining facts |
| `data/risk_assessment/severity_review_v1/` | 100 per reviewer | 50 VCDB incident records and 50 WitFoo incident-linked signal groups | Forms in repository are blank |
| `data/risk_assessment/severity_review_v2/` | 100 per reviewer | Same 50/50 source mix, with source-linked evidence packets and manifest | Forms in repository are blank |

Read-only row checks found zero nonblank `severity` and `evidence_sufficiency` fields in all eight local reviewer CSVs. The v2 100-case manifest says `human_labels_entered: false`. Separate private uploaded-review audit artifacts exist under `data/risk_assessment/private/guide_severity_annotation_v2_audit_uploaded_20261205*`; project documentation identifies those ratings as Claude-generated from two accounts. They are not independent human annotations and must not be counted as human submissions or ground truth.

The user reports that human feedback marked all 400 GUIDE cases insufficient. That is reported external feedback, not a result independently verified against a returned CSV in this repository.

### 2.2 Why the project moved from 100 mixed cases to 400 GUIDE cases

`scripts/prepare_synopsis_guide_alert_review.py` describes its purpose as preparing a synopsis-sized GUIDE alert-review pack. It reads the previously selected 400-incident GUIDE sample, picks one primary `AlertId` per incident (the earliest timestamp, with `AlertId` as a tie-breaker), and creates 400 blinded alert anchors. It withholds the source triage labels and codes. Project documentation (`docs/DATASET_INTEGRATION_GUIDE.md`, `docs/IMPLEMENTATION_ROADMAP.md`) consequently designates the 400 GUIDE anchors as the synopsis-aligned pack and the earlier 100 VCDB/WitFoo pack as supplementary.

The transition was therefore driven by interpreting the synopsis target as a 200–500 **alert** review and making a numerically aligned GUIDE sample. It did not result from evidence-suitability testing. The unit changed from a mixed incident-level/incident-signal pilot to one alert anchor per GUIDE incident, while the GUIDE packets remained metadata-only. This met the count more closely but not the evidence needs for defensible incident-severity judgments. The earlier mixed 100-case pack remains in the repository and was not replaced.

The synopsis count and the unit of analysis must be kept explicit. A VCDB incident-level sample can support a severity study, but it is not a set of GUIDE alerts. If the synopsis strictly requires 300–500 labelled alerts, substituting public incident reports changes that unit and requires supervisor approval or an explicit protocol amendment before describing it as synopsis-compliant.

## 3. GUIDE source and extraction audit

### 3.1 Local source and schema

Local source: `data/datasets/guide/GUIDE_Train.csv` (2,425,409,087 bytes). The recorded source hash is `3d6c286e1353236b3457a011a20cb9a8cec26a589ab685dab31dad261d47b8c3`. Project provenance records 9,516,837 evidence rows and 45 columns, grouped into 730,778 organization/incident keys and 1,666,227 incident-alert associations. The local project contains the training CSV; a GUIDE test CSV was not identified in the dataset inventory.

The 45 columns are:

`Id, OrgId, IncidentId, AlertId, Timestamp, DetectorId, AlertTitle, Category, MitreTechniques, IncidentGrade, ActionGrouped, ActionGranular, EntityType, EvidenceRole, DeviceId, Sha256, IpAddress, Url, AccountSid, AccountUpn, AccountObjectId, AccountName, DeviceName, NetworkMessageId, EmailClusterId, RegistryKey, RegistryValueName, RegistryValueData, ApplicationId, ApplicationName, OAuthApplicationId, ThreatFamily, FileName, FolderPath, ResourceIdName, Roles, OSFamily, OSVersion, AntispamDirection, SuspicionLevel, LastVerdict, CountryCode, State, City`.

There is no native four-band `Severity`, confirmed `IncidentOutcome`, business-impact narrative, exfiltration amount, service-disruption duration, or asset-criticality column. Identifiers and entity fields are de-identified product evidence; their presence does not mean an entity was successfully compromised or materially affected.

### 3.2 Reproduced selected-sample calculation

The scan joined raw GUIDE rows to the exact 400 selected `(OrgId, IncidentId)` source keys in the private coordinator key. It streamed the raw CSV and counted a case as field-present if at least one matched source row had a nonempty value. Results:

| Field | Selected cases with any populated value | Interpretation |
|---|---:|---|
| `ActionGrouped` | 14/400 | Response-action metadata; see values below |
| `ActionGranular` | 14/400 | Response-action detail; see values below |
| `IncidentGrade` | 386/400 | GUIDE triage grade, not TriageMind severity |
| `LastVerdict` | 116/400 | Product verdict, not independently verified incident outcome |
| `SuspicionLevel` | 73/400 | Product suspicion metadata, not severity |
| `ThreatFamily` | 6/400 | Threat-family metadata, not impact |
| `MitreTechniques` | 136/400 | ATT&CK mapping, not observed consequence |
| `Roles` | 46/400 | Entity/alert role metadata |
| `Category`, `AlertTitle`, `DetectorId`, `EntityType`, `EvidenceRole`, `Timestamp`, `OSFamily` | 400/400 each | Alert/evidence metadata; opaque codes, entity classes, platform, or timestamps |

In the 2,922 matched source rows, the 14 action-bearing cases include `ContainAccount` (21 rows) and `IsolateDevice` (1 row) in `ActionGrouped`. The corresponding `ActionGranular` values include account password changes, refresh-token timestamp updates, account disablement, and device isolation. These are useful to preserve as **response-action metadata**, but do not prove that the underlying malicious event was blocked, that an attacker failed or succeeded, that containment was successful, or that impact was absent. The 116 cases with `LastVerdict` include the product values `Suspicious`, `NoThreatsFound`, and `Malicious`; these remain system verdicts, not severity evidence.

The separate coverage report at `data/risk_assessment/guide_synopsis_alert_review_v2/coverage_report.md` records 400/400 cases with timestamp and entity-record metadata, but 0/400 with a new severity-determining outcome or impact fact. It marks all 400 cases `not reported` for each requested dimension: event outcome; successful exploitation/access; persistence/lateral movement; confirmed affected assets; data exposure/sensitivity; disruption/duration; asset criticality; containment/recovery status; event-outcome timeline; and human-readable event description. The field-presence scan above refines that finding: sparse response actions do exist in the raw CSV, but they do not fill those missing incident-outcome and impact facts.

### 3.3 Root cause of the 400 insufficient packets

- **Source granularity:** the raw source consists of alert/evidence rows grouped under an incident, not a report of what happened to an organization.
- **Packet extraction:** v1 deliberately allowed a small set of safe metadata fields; v2 added source timestamps and counts by `EntityType`. The v2 report correctly says these counts are records by entity class, not counts of affected people/assets.
- **Missing consequence context:** no human-readable event narrative, confirmed success/failure, business criticality, data sensitivity/exposure, disruption, or verified scope is supplied.
- **Withheld fields are not the missing answer:** the excluded grades, verdicts, suspicion values, categories, threat family, ATT&CK techniques, and remediation fields are not interchangeable with severity. The sparse action fields can be represented separately if needed, but must not be promoted into impact conclusions.
- **No authorized join source:** no local SOC ticket, EDR/SIEM export, or incident-report file keyed to the selected GUIDE cases was found. Other datasets cannot be joined to GUIDE without a genuine source mapping.

Thus, a different extraction from the same selected GUIDE rows may recover a few additional response facts, but cannot turn this sample into 400 source-supported severity cases.

## 4. VCDB source and evidence audit

### 4.1 Local files and reproducible counts

Local source: `data/datasets/vcdb/raw/VCDB-master.zip`, 63,131,769 bytes. The archive was read directly; records were not extracted or changed. It contains 11,843 archive members, including 11,777 JSON members under `data/json/`. One JSON record fails parsing; 11,776 parse successfully.

Across the 11,776 parsed records, the local scan found:

| Source field / eligibility rule | Records |
|---|---:|
| Nonempty summary | 11,256 |
| HTTP(S) source reference | 11,231 |
| Repository status `Reviewed` or `Finalized` | 6,402 |
| At least one nonempty VERIS CIA attribute | 11,766 |
| `action.*.result` populated | 3,199 |
| Confidentiality `data_disclosure` populated | 11,050: `Yes` 8,577; `Potentially` 2,133; `Unknown` 251; `No` 89 |
| Confidentiality data section populated | 11,050 |
| Confidentiality `data_victim` populated | 8,498 |
| `attribute.confidentiality.data_total` populated | 5,926 |
| `attribute.confidentiality.data_volume` populated | 11 |
| Integrity attribute populated | 3,821 |
| Availability attribute populated | 3,064 |
| Availability duration value populated | 147 |
| `timeline.compromise.value` populated | 65 |
| `timeline.containment.value` populated | 327 |
| `timeline.exfiltration.value` populated | 38 |
| `victim.locations_affected` populated | 1,806 |

These are field-presence counts from curated VERIS records, not independent re-verification of the underlying reports and not counts of cases sufficient for a specific TriageMind band. `victim.revenue` is organizational context, not incident loss. The archive does not provide a general, consistently populated financial-loss field; do not report revenue or asset amount as financial harm. Coded `Yes`/`Potentially` disclosure is source data and still requires reading the incident source for the actual claim, scope, and uncertainty.

The existing `vcdb_candidate()` rule in `src/evidence/vcdb.py` requires `Reviewed`/`Finalized`, a nonempty summary, an HTTP(S) reference, at least one CIA field, and no AI/Claude/GPT marker in analyst notes. `scripts/prepare_severity_review_pack.py` samples one per victim/source group. Applying that current eligibility rule yields 5,600 records and 5,087 victim/source groups.

For a reproducible **source-rich candidate filter** (not a severity rule), the audit additionally required a summary of at least 250 characters, an `action.*.result`, `data_disclosure` of `Yes` or `Potentially`, and at least one available scope/time marker such as `data_total`, `data_volume`, asset total, affected locations, availability duration, or a compromise/containment/exfiltration time. This yields **548 records across 534 victim/source groups**. Six groups overlap the current VCDB 50, so **528 additional groups** are outside the existing VCDB sample. This is an upper-bound curation queue: every candidate still requires a source check and may be rejected or marked insufficient.

### 4.2 Existing VCDB 50-case sample and extraction limits

In the current 50 VCDB packets, all 50 have a summary, source reference, and at least one CIA attribute; 25 contain an action-result value; 22 have a data-scope/amount field; 6 have an asset-amount field; 6 have affected-location information; none have a populated availability-duration or compromise/containment/exfiltration timeline value. The preparation logic sampled from broad eligibility, rather than ranking or stratifying for evidence richness. The packet adapter preserves a source summary (up to 5,000 characters) and up to 80 flattened structured fields. Some records exceed the summary cap, so a future extraction must disclose truncation or split source-linked excerpts rather than silently discarding relevant text.

There is also an identifier risk: the adapter derives a public case ID from `incident_id`; the archive scan found repeated incident identities (36 identity values appearing across 241 records). Distinct archive members can therefore collide on the derived case ID. Any new pack must use a stable unique key incorporating the archive-member path (while preserving the source's `incident_id` separately) and must manually detect when different records actually describe the same event. Do not silently merge or discard raw records.

### 4.3 Strong local candidate examples (not severity assignments)

The examples below are present in the local VCDB archive, have source-linked summaries and structured outcome/scope fields, and are outside the current selected 50. They illustrate why VCDB is a better candidate pool, but are not approved labels. The URLs were found in the archive; this audit did not independently open the external pages. Reviewers/coordinators must verify source claims, dates, attribution, and uncertainty from the cited page before using a case.

| Local archive record | Local source facts that make it a candidate | Provenance |
|---|---|---|
| `VCDB-master/data/json/validated/0ca4114e-88ee-4e43-a011-9db5d3d553a9.json` (`incident_id` `000ab490-a4a9-11e8-b571-7db57cad93dd`) | Summary reports email-account compromise that **may have exposed** health/personal information for about 417,000 people. VERIS fields record disclosure `Yes`, 417,024 data total, patient/employee/student data-victim classes, and coded `Infiltrate`/`Exfiltrate`; the summary itself retains uncertainty (“may have exposed”). | `/summary`, `/action/social/result`, `/attribute/confidentiality/data_disclosure`, `/attribute/confidentiality/data_total`; [AJC source URL](https://www.ajc.com/news/state--regional/university-breach-risks-health-personal-information-417-000/nPuUSV8qqvQXTQjY0ML8wN/) |
| `VCDB-master/data/json/validated/88594624-62ee-495c-8203-e34b40995011.json` (`incident_id` `d19ff410-caab-11e9-be6a-93e1b0174537`) | Summary reports unauthorized access to a limited number of employee email accounts, personal/medical information and Social Security numbers, and around 326,000 people identified. VERIS records disclosure `Yes`, 326,000 data total, patient class, and coded `Infiltrate`/`Exfiltrate`. | `/summary`, `/action/social/result`, `/attribute/confidentiality/data_disclosure`, `/attribute/confidentiality/data_total`; [NBC Connecticut source URL](https://www.nbcconnecticut.com/news/local/UConn-Health-Says-Data-Breach-Could-Impact-More-Than-300000-506224881.html) |

The figures in these rows describe the local secondary record and its source claims. They do not establish critical-asset involvement, business interruption, full confirmation of exfiltration, or whether the case is LOW/MEDIUM/HIGH/CRITICAL. Reviewers must not infer those details.

## 5. WitFoo Precinct6 source and evidence audit

### 5.1 Local release and available records

Local source: `data/datasets/WitFoo_Precinct6/raw/`. Its local README describes release 2.1.0, built 2026-09-22. This is the companion small subset, not the separate 100M full-capture download. Relevant local structures include:

| Resource | Local count | What it provides / does not prove |
|---|---:|---|
| `signals/signals.parquet` | 2,011,674 rows | Live sanitized telemetry, with 7,728 live rows associated with 1,584 incidents per the data card; event context, not organizational impact ground truth |
| `signals/incident_signals.parquet` | 238,511 rows | Historical incident-linked signals; 49,797 distinct IDs in the review manifest's profile |
| `graph/incidents.jsonl` / incident graphs | 51,371 | Structured incident provenance graphs, entities, edges, leads, statuses, and correlations |
| `graph/attack_reports.jsonl` / `attack_reports.parquet` | 51,371 | Natural-language reports deterministically composed from structured metadata; not independent incident narratives |
| `graph/nodes.parquet` | 47,585 nodes | Sanitized host/credential/service/file/actor graph nodes; not automatically confirmed affected assets |
| `graph/edges-00000.parquet` | 1,740,438 edges | Relationships and event/network/user-action metadata; useful for technical reconstruction, not business criticality |

The data card states that `malicious`, `suspicious`, and `benign` labels derive from the Precinct correlation engine, and that `Disrupted` is an automated disposition. Analyst decision statuses exist but are rare and are not a four-band severity adjudication. MITRE mappings and generated attack reports are not independent verified observations. The card describes v2.1.0 and reports sanitization; the local release is still a vendor-derived dataset with sanitized identities and potentially incomplete business context.

### 5.2 Existing selection and unexploited technical context

`scripts/prepare_severity_review_pack.py` and `src/evidence/witfoo.py` use `incident_signals.parquet`, exclude rows shared between incidents, and select incidents with 2–20 single-linked signal rows. The v2 manifest records 22,249 eligible incidents and 50 selected cases (222 signal rows). The adapter includes timestamps, actions, sanitized messages, product/vendor/network fields, while withholding severity, labels, ATT&CK, suspicion, dispositions, rule matches, roles/MO, and generated reports.

The local release includes more than this packet adapter uses: the live `signals` table, `event_time`, `timestamp_source`, `origin`, additional incident graph nodes/edges, and nested incident objects. Those can support a separately scoped technical timeline/context study. A full scan found no live signal rows joined by incident ID to the current selected 50. A narrow lexical check in the 238,511 historical incident-signal messages found 70 occurrences of success/failure/denial-like tokens (8 “success”, 61 “failure”, 1 “denied”); these are keyword hits, **not confirmed event outcomes** and must not be presented as such. No independently validated per-band case count was established.

WitFoo is therefore useful for graph retrieval, event ordering, alert correlation, and evidence-engineering tests. It is not presently suitable as the primary human severity-label source unless independently documented external impact evidence is added and kept distinguishable from the engine's correlation output.

## 6. Comparison and evidence sufficiency

| Dataset / proposed unit | Usable local records | Outcome information | Affected assets / scope | Impact information | Cases sufficient by TriageMind band | Provenance, missing evidence, suitability |
|---|---|---|---|---|---|---|
| **GUIDE** / alert anchor with parent incident metadata | 400 sampled anchors; 2,922 matched source rows; raw source 9,516,837 rows | 0/400 source facts establish successful/failed/blocked incident outcome in the current v2 coverage report. Fourteen have response-action fields; these are not a verified event outcome. | 400 have entity-type/record metadata; 0/400 have confirmed affected-asset/account facts in the coverage report. | 0/400 with supported data exposure, disruption, criticality, or business-impact fact in packet. | No assessed labels exist in the local forms; sufficient-case count by any band is unknown (user reports 0/400 sufficient). | Strong dataset provenance, but randomized identifiers, sparse opaque alert metadata and no incident narrative. Not suitable as the primary severity packet. Retain for alert triage/abstention research. |
| **VCDB** / public incident | 11,776 parsed of 11,777 JSON records; 5,600 under current candidate rule; 548 field-rich records / 534 groups under strict filter; 528 candidate groups outside current VCDB 50 | 3,199 records have VERIS `action.*.result`; 11,256 have summaries. These are source-coded/report-derived; count of independently source-verified outcomes has not been established. | `victim.locations_affected` in 1,806; data-victim/scope fields in many records; those do not guarantee specific named assets or complete counts. | Data disclosure fields in 11,050 records (8,577 Yes; 2,133 Potentially; 251 Unknown; 89 No); `data_total` in 5,926; availability duration in 147. Source claims need review. | No human TriageMind labels yet; per-band sufficiency unknown. Do not map VERIS. | Best existing candidate for human severity assessment because it combines narratives, public references, data/scope and some timeline/action fields. Public-reporting bias, secondary sources, uncertainty, duplicate identities, and incomplete operational/business-criticality evidence remain. |
| **WitFoo Precinct6** / incident-linked telemetry group | 2,011,674 live signals; 238,511 historical incident signals; 51,371 graph/report incidents; 22,249 eligible non-overlap incident groups under current selection filter | Automated correlations and technical signals; 70 simple keyword occurrences in historical message text are not verified outcomes. Independent validated outcome count is not established. | 47,585 pseudonymized graph nodes; no count of human-confirmed affected assets/critical assets established. | Rich technical events/relations; no reliable human-verified business impact, data sensitivity, loss, disruption, or recovery count established. | No independent four-band labels; sufficient-case count by band unknown. | Valuable telemetry and graph context. Machine labels, generated reports, sanitized entities, and sparse business context make it unsuitable as primary severity ground truth. Keep separate. |

**Band-count rule:** “Unknown” does not mean zero possible cases. There are currently zero human-adjudicated TriageMind labels in the local files. No HIGH or CRITICAL count can be derived from attack labels, disclosure codes, detector volume, or automated severity. The number that will ultimately be sufficient for LOW, MEDIUM, HIGH, and CRITICAL must be calculated only after independent review and adjudication, with support reported for every band.

## 7. Other local resources considered

UNSW-NB15, ToN-IoT, and BoT-IoT are network/attack-classification resources. Their attack/traffic labels do not document organizational consequence, service criticality, or incident severity and must not be converted into the four-band target. `data/risk_assessment/labelled_incidents.csv` is a small synthetic set (20 rows per project documentation), not real incident evidence. No authorized source-key mapping was found that would link these resources to GUIDE cases. They do not improve the primary severity evidence set.

## 8. Conclusion

The failure is primarily a **source-and-selection mismatch**, not a missing severity-conversion rule: the 400 GUIDE cases were selected to satisfy a numerical alert-review target from a dataset that records triage telemetry rather than reported incident consequences. Further extraction can preserve sparse response-action metadata, but cannot recover missing impact facts. VCDB offers the strongest local path because its public incident records contain report summaries, references, and relevant coded scope/outcome fields. The 548-record candidate pool justifies a careful curation phase, not an automatic claim that 548 are sufficient or severity-balanced. WitFoo should be retained for a distinct technical-context study.

No correction, reviewer-file regeneration, source-data modification, or severity labeling was performed. See [`SEVERITY_REVIEW_CORRECTION_PLAN.md`](SEVERITY_REVIEW_CORRECTION_PLAN.md) for the proposed next steps, which require approval before implementation.
