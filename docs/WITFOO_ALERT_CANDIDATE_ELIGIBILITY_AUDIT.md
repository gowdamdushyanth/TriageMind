# WitFoo Alert-Candidate Eligibility and Evidence Audit

**Audit date:** 2026-12-05  
**Source reviewed:** local WitFoo Precinct6 v2.1.0 at `data/datasets/WitFoo_Precinct6/raw/`  
**Research authority:** approved `TriageMind_Revised_Research_Project_Synopsis_2026_27.docx`; Design C in `docs/FINAL_SEVERITY_RESEARCH_DESIGN.md`  
**Scope:** read-only source inspection plus creation of a separate, blank 50-case feasibility pilot. Raw data, existing reviewer files, historical results, and the synopsis were not changed.

## Executive finding

The local WitFoo release has **1,232 non-overlapping, dataset-defined live incident-lead groups** from which one source signal can be selected per group. This is a structural candidate count, not a count of confirmed alerts, severity-eligible cases, or human labels. The dataset does not provide an independent alert object for these records, and its own source label is used to identify the lead-signal frame. Therefore the lead signal's equivalence to the synopsis's alert unit must be confirmed before calling a WitFoo study the primary alert-level evaluation.

The signal rows provide useful sanitized technical event evidence and traceable identifiers. They do not, in the fields included in the pilot, establish business-service criticality, confirmed compromise, data loss, service disruption, containment, recovery, or realized business impact. Most anchors have `action=block`; this field does not prove that the incident was prevented or had no impact. A lexical scan of anchor messages matched outcome-related words in 13/1,232 records; this is not a count of verified outcomes.

Accordingly, **zero cases are confirmed eligible for four-band severity annotation before human review**. All 1,232 are conditional structural candidates pending confirmation of the unit and case-by-case evidence assessment. This does not mean 1,232 cases are insufficient; no reviewer sufficiency decisions exist for this candidate pool. The 50-case package is a feasibility pilot only. It must not be represented as satisfying the synopsis's recommended 200–500 independently labelled alerts.

## Local release inventory and provenance

| Local item | Observed content | File size / count | Research interpretation |
|---|---|---:|---|
| `raw/.gitattributes` | Repository file-handling rules | 2,842 bytes | Dataset repository metadata; not evidence records. |
| `raw/README.md` | Dataset card, schema, build and sanitization description | 26,087 bytes | Identifies v2.1.0, built 2026-09-22; documents this as the deterministic small companion subset, not the full 100M capture. |
| `raw/signals/signals.parquet` | Live sanitized source events | 2,011,674 rows × 38 columns; 117,056,748 bytes | Contains the 7,728 live incident-lead rows and surrounding/random-fill event records. |
| `raw/signals/incident_signals.parquet` | Historical incident-lead signals | 238,511 rows × 38 columns; 49,797 incident IDs; 10,518,589 bytes | Separate historical timeline; all 238,511 artifact IDs are unique and disjoint from the live signal table. Not used to form this pilot. |
| `raw/signals/metadata.json` | Signal-table metadata | 10,098 bytes | Supports the source schema and reported counts. |
| `raw/graph/nodes.parquet` / `nodes.jsonl` | Host, credential and other graph nodes | 47,585 nodes; 4,325,154 / 32,395,018 bytes | Correlation/context representation, not independent incident-impact evidence. |
| `raw/graph/edges-00000.parquet` / `edges.jsonl` | Graph relationships | 1,740,438 edges; 35,821,982 / 1,708,598,363 bytes | Includes event, flow, user-action and incident links; edge counts or graph size do not establish severity. |
| `raw/graph/incidents.jsonl` and `incidents_graphml/` | Sanitized incident graph records | 51,371 records / 51,371 GraphML files; incidents JSONL 4,490,700,959 bytes | Correlated incident structures; not a separate set of alerts or independent human outcomes. |
| `raw/graph/attack_reports.jsonl` / `.parquet` | Deterministically generated attack reports | 51,371 rows; 92,456,158 / 4,177,754 bytes | Derived from graph metadata; withheld from independent severity review. |
| `raw/reference/lead_rules_catalog.json` | Detection-rule reference catalog | 150,466 bytes; 261 rules, 158 products, 106 sets per dataset card | Describes the rule system, not independent severity ground truth. |
| `raw/build/label_stats.json` | Build label statistics | 2,738,306 bytes | Machine/source labels, not human severity. |
| `raw/build/sanitize_stats.json` | Sanitization statistics | 1,386 bytes | Records the sanitization pipeline and review samples. |
| `raw/build/subset_stats.json` | Companion-subset selection information | 72,172 bytes | Documents how the small live capture was assembled from the larger source. |
| `raw/build/verification_report.json` | Build verification report | 43,705 bytes; 2,409,716 lines scanned, 0 violations, 0 warnings | Evidence of internal build/sanitization checks only; it does not prove upstream completeness or incident truth. |

The source card says the local `signals` table is a deterministic sample of the larger live capture: all in-window lead rows, nearby context, and random fill. The live table contains 2,011,674 unique `artifact_id` values; the 238,511 historical artifact IDs are a separate, disjoint set. It is complete only as the local companion release described by its card and build metadata; it is **not** the full 100M-row release. The release is attributed to WitFoo Precinct6 v2.1.0, Apache-2.0, DOI [10.57967/hf/12080](https://doi.org/10.57967/hf/12080).

The raw folder also contains Hugging Face `.cache` transfer metadata; it is not counted as dataset content. The inventory above lists the source data, schema, build-verification and research-relevant reference files.

### Relevant `signals.parquet` fields

The table has 38 columns, including `timestamp`, `event_time`, `timestamp_source`, `origin`, `artifact_id`, `message_type`, `stream_name`, source/destination addresses and hosts, `action`, `message_sanitized`, `label_binary`, `severity`, `suspicion_score`, ATT&CK fields, disposition fields, rule matches, and `incident_ids`.

The dataset card defines live `timestamp` as the Precinct artifact-time/ingest clock, whereas `event_time` is the source product's event time when present. All 1,232 selected-frame anchors have a finite `timestamp` and `timestamp_source=artifact.timeuuid`, but only **7/1,232 have a finite structured `event_time`**; 1,225 are null/NaN. In the 50-case pilot, **0/50 have a finite structured `event_time`**. A timestamp embedded in a sanitized message remains source text and is not treated as a normalized `event_time`.

The source `severity` field is an event/vendor severity value; `label_binary`, confidence, ATT&CK mappings, matched rules, suspicion, lifecycle and disposition are source-engine or correlation outputs. These are withheld from reviewer materials. None is mapped to LOW/MEDIUM/HIGH/CRITICAL.

## Unit-of-analysis findings

| Source object | What it represents here | Can it count as a synopsis alert without further confirmation? |
|---|---|---|
| Live signal row | A sanitized security event/log record from a source product. | No. An event is not automatically an alert. |
| Dataset-defined incident-lead signal | A live row the dataset marks `malicious` and links to one or more incident IDs. The card reports 7,728 such rows. | Candidate alert anchor only. The card describes leads and security alert classification, but does not expose a separate independent SOC alert object or establish one lead row equals one alert. |
| Correlated incident group | One or more source lead rows connected by an `incident_ids` UUID. | No. This is an incident grouping unit; group size is not severity. |
| Graph node/edge | A host, credential, service or relationship in the rebuilt provenance graph. | No. These provide technical correlation context; counts/relationships do not prove impact. |
| Attack report | Generated narrative derived deterministically from graph metadata. | No. It is not an independent incident report and is withheld from reviewers. |

This pilot is therefore named a **lead-signal feasibility pilot**, not an approved alert-ground-truth dataset. Its case field says the alert equivalence is unverified. One signal is the primary record; other signals, graph context and surrounding live traffic are not provided as evidence in this pilot.

## Reproducible candidate-frame calculation

The reproducible implementation is `scripts/prepare_witfoo_alert_severity_pilot.py`. It reads only `data/datasets/WitFoo_Precinct6/raw/signals/signals.parquet` and records the input file's SHA-256 in the new pilot manifest.

Calculation:

1. Read `artifact_id`, `incident_ids`, the two time fields, timestamp source, event/message context fields, and `label_binary`.
2. For **candidate-frame construction only**, retain rows where `label_binary == "malicious"`. The dataset card defines these live rows as incident leads. This machine label is not included in reviewer data and is not treated as independent truth.
3. Parse each row's `incident_ids`. Count rows linked to more than one incident and exclude every affected incident ID from the one-per-group pool so source lead records cannot be shared between candidate cases.
4. Within each remaining incident ID, choose one anchor by earliest finite `event_time`; if none is available, use `timestamp`, then `artifact_id`.
5. For the pilot, choose 50 incident IDs by ascending SHA-256 rank of `20261205|<incident UUID>`. The UUID stays in the private source key.

| Reproduced count | Result |
|---|---:|
| Live rows in `signals.parquet` | 2,011,674 |
| Dataset-defined live lead rows (`label_binary=malicious`) | 7,728 |
| Distinct lead `artifact_id` values | 7,728; no duplicate lead artifact IDs |
| Incident IDs across those lead rows | 1,584 |
| Lead rows linked to multiple incidents | 600 |
| Incident IDs touched by multi-linked rows | 352 |
| Single-link incident groups before removing any group touched by a shared lead | 1,348 |
| Single-link groups also touched by a multi-linked lead; removed from clean frame | 116 |
| Non-shared groups remaining | **1,232** |
| Lead rows within those 1,232 groups | 6,147 |
| One unique anchor available per remaining group | **1,232** |
| Anchors with nonempty message | 1,232 / 1,232 |
| Anchors with finite dataset `timestamp` | 1,232 / 1,232; this is the artifact/ingest time |
| Anchors with finite structured `event_time` | **7 / 1,232**; 1,225 are null/NaN |
| Anchor messages matching a broad outcome-word regex | 13 / 1,232; lexical matches only, not verified outcomes |

The 352 incident IDs touched by shared rows is not the same as the number removed from the 1,348 single-link candidate groups: the overlap is 116. Some IDs touched by shared rows have no separate single-linked lead row. The script preserves these counts separately to avoid conflating them.

### Anchor field profile

Across all 1,232 deterministic anchors, source `action` is `block` on 1,216, `Logon` on 13, and absent on 3. Source event-type values are `firewall_action` 1,133, `network_flow_data` 76, `auth_failure` 13, `endpoint_protection_event` 3, plus four other type values totaling seven rows. These are source fields, not evidence that an attack succeeded, failed, or caused impact.

The pilot's 50 hash-ranked anchors contain 331 lead rows across their parent groups, but **only the one selected anchor per case is shown**. All 50 sampled anchor actions are `block`; 47 have `message_type=firewall_action` and 3 have `network_flow_data`. None of the 50 anchor messages matches the broad outcome-word regex, and 0/50 have a finite structured `event_time`. This sample profile is recorded in `data/risk_assessment/witfoo_alert_severity_pilot_v1/manifest.json` and demonstrates why the package must remain a feasibility pilot.

## Candidate eligibility rubric and findings

Eligibility means evidence supports an independent severity assessment, not simply that a row exists or contains an automated label. No severity category is assigned in this audit.

| Eligibility criterion | Finding for this release / candidate frame |
|---|---|
| Unique, traceable candidate ID | **Met structurally** for 1,232 groups: one anchor has a unique `artifact_id`; the private key maps pseudonymous case IDs to source identifiers. |
| Clear unit of analysis | **Conditional.** The unit is a source-defined lead signal, not a separately identified alert object. Advisor/supervisor confirmation is needed before it is claimed as synopsis alert-level data. |
| Accessible underlying technical evidence | **Partial.** A sanitized source message and selected structured fields are present. The original customer raw telemetry/SOC alert is not. |
| Event/signal context | **Limited.** The pilot displays one primary signal only; it omits surrounding traffic, sibling leads and graph context. |
| Reliable timestamps | **Partly met.** The artifact/ingest `timestamp` exists for every anchor. Only 7/1,232 anchors have a finite structured `event_time`, and none of the 50 pilot anchors does. Times inside event messages are unnormalized source text. |
| Evidence of attack behavior | **Candidate-specific human assessment required.** The source lead label is automated and hidden. Raw message text may contain behavior evidence but does not itself prove compromise. |
| Exploitation / persistence / lateral movement | No independent structured outcome fields in the packet. A source event may contain a technical clue; reviewers must cite it and not infer success from a detector/event type. |
| Affected assets/accounts/users | Sanitized source/destination endpoint fields may be present; these do not establish which assets were compromised or affected. |
| Confidentiality/integrity/availability impact | No direct structured finding in the selected signal packet. |
| Operational impact, asset criticality, disruption duration | Not reported in the selected signal record or packet. |
| Containment, recovery, data access/exfiltration | Not reported in the selected signal record or packet. |
| Provenance and traceability | **Met at dataset level.** Local path, `artifact_id`, artifact/ingest timestamp and dataset attribution are preserved. The structured event time is explicitly marked not reported in pilot evidence; no customer-level raw report URL is supplied. |
| Independence from automated severity conclusion | **Partly met.** Automated fields/reports are withheld, but the candidate frame itself is selected using the source's machine `label_binary`; this creates selection bias, disclosed in the manifest. |
| Independent reviewer assessment | **Prepared, not performed.** Blank paired forms and a blind workflow exist; no human decisions are present. |

### Current eligibility counts

| Outcome | Count | Meaning |
|---|---:|---|
| ELIGIBLE, confirmed before human review | **0** | No candidate has been established as an alert-level, evidence-sufficient severity case. This is not a human insufficiency decision. |
| CONDITIONALLY ELIGIBLE structural candidates | **1,232** | One anchor can be selected per non-shared source incident group, pending confirmation of alert equivalence and human evidence sufficiency. |
| INSUFFICIENT EVIDENCE, assigned by reviewers | **0** | No WitFoo reviewer decisions exist yet; do not interpret this as evidence that all cases are sufficient. |
| EXCLUDED from clean one-per-group frame due shared links | **116** | Single-link groups also touched by a lead linked to multiple incidents. There are 352 incident IDs touched by shared links overall. |

The numbers do **not** establish that 1,232 eligible severity labels can be collected. Human reviewers may find some or all of the selected cases insufficient. No case is labelled LOW merely because impact is missing or action is `block`.

## Provenance and limitations

- The public release is sanitized, but it is derived from production SOC telemetry. The dataset card documents structured and free-text sanitization and reduced detail due to sanitization.
- Source timestamps have different semantics; live `timestamp` is the Precinct artifact/ingest time, not necessarily the device event time.
- The local dataset is a deterministic companion subset. `verification_report.json` reports internal checks, not completeness against the upstream 100M capture.
- The graph and generated reports are derived/correlated outputs. A graph edge, signal count, node count, source severity field, disposition or attack report cannot be treated as independent impact evidence.
- The pilot's random hash sample is small and is not a prevalence estimate or representative class sample. It is not a severity model test set.
- The selection condition `label_binary=malicious` limits the population to source-designated lead records. This cannot establish real-world alert prevalence or generalization to all benign/suspicious/alert events.

## Audit conclusion

WitFoo v2.1.0 is a strong local source for a **technical event and graph-correlation feasibility study** and offers 1,232 structurally non-shared lead-signal candidates. It does not yet provide 1,232 verified alert cases or independent evidence of four-band severity consequences. The new pilot provides source-traceable event messages without automated severity labels. Treat its results as feasibility/annotator-sufficiency evidence, and keep WitFoo out of the synopsis's final alert-level validation claim until the unit is accepted and enough cases are independently judged sufficient.
