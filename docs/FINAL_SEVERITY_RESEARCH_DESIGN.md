# Proposed Final Severity Research Design for TriageMind

**Decision requested:** approve a scope-preserving, multi-track design before any new annotation package or experiment is built.  
**Authority:** `TriageMind_Revised_Research_Project_Synopsis_2026_27.docx`. This report interprets it; it does not amend it.  
**Status:** design only. No labels were created, no forms were regenerated, and no dataset, code, model or result was changed.

## 1. Recommendation

Adopt **Design C: separate alert-level and incident-level evaluations**, with one essential condition: the synopsis's primary severity evaluation remains alert-level. Use WitFoo Precinct6 v2.1.0 as the first **candidate** for an alert-anchor feasibility pilot, not as a source of ready-made severity labels. Keep GUIDE as a separate metadata-only sufficiency/abstention comparison. Keep VCDB as a distinct supplementary incident-level evaluation and never count its incidents toward the synopsis's 200–500 alert recommendation.

The synopsis requires an independent labelled alert set but does not prescribe GUIDE as its only source. It permits a public or authorized alert source as long as the unit is genuinely an alert and labels come from independent human evaluation. WitFoo contains incident-lead signals with event messages and graph context, making it a better local evidence candidate than the selected GUIDE records. However, the project guide/supervisor must confirm that a lead signal is an acceptable “security alert” unit. A 30–50-case feasibility pilot must then measure actual evidence sufficiency before committing to a 200–500 alert evaluation. Do not promise 200–500 usable labels based only on row counts.

If WitFoo lead records are not accepted as alerts, or the pilot shows that alert outcomes/impact cannot be assessed, obtain a genuinely authorized alert dataset with source-linked incident context. If the team instead uses VCDB for the **primary** severity validation, first amend the approved synopsis from alert severity to incident severity; do not silently call VCDB incidents alerts.

## 2. Unit of analysis and valid claims

| Unit | Local sources and actual meaning | Claims that are valid | Claims that are not valid |
|---|---|---|---|
| **Network-flow record** | UNSW-NB15 provides structured flow rows. ToN-IoT has heterogeneous telemetry with network CSV data; BoT-IoT has network/IoT traffic records. These are not security incident reports. | Predict dataset-native attack category/binary labels; analyze traffic features; run compatible, carefully mapped flow robustness tests. | Interpret `attack_cat`, `type`, or BoT labels as LOW/MEDIUM/HIGH/CRITICAL; claim a flow row proves organizational impact; treat an attack category as MITRE ground truth. |
| **Security alert / alert-like event** | GUIDE rows contain evidence/alert IDs and triage metadata; project forms anchor one `AlertId` per GUIDE incident. WitFoo has source-event signals and machine-correlated incident leads; a lead is a candidate alert anchor only after the guide accepts this operational definition. | Have independent reviewers assess severity of a defined alert using its evidence and explicitly bounded context; measure evidence sufficiency/abstention, rater agreement, and risk-model performance if model inputs are defined. | Treat opaque GUIDE codes/entity counts as impact; treat a WitFoo `malicious` label, severity, status or ATT&CK mapping as the independent answer; generalize from selected leads to all SOC alerts without qualification. |
| **Security incident** | VCDB contains incident-level public summaries, source references and VERIS fields. WitFoo also contains correlated incident graphs/reports. | Annotate incident-level severity from verified incident reports, and study incident graph structure separately. | Call an incident an alert; pool its label into alert-level metrics; treat a generated WitFoo report or vendor disposition as independent evidence. |

UNSW/ToN/BoT primarily support network-flow or telemetry classification. GUIDE is the closest existing conventional alert source but the chosen 400 packets lack incident consequence evidence. WitFoo spans event/signal and incident units and offers event messages/graph context. VCDB is strongest for public incident impact narratives. These units answer different research questions and must remain separately denominated.

## 3. Comparison of the three designs

| Criterion | Design A — GUIDE-only alert severity | Design B — VCDB-only incident severity | Design C — separate alert and incident evaluations |
|---|---|---|---|
| Synopsis compatibility | Unit matches. But 400 selected cases have 0/400 severity-determining outcome/impact facts in the packet coverage report; user reports all 400 were insufficient. | Unit does not match “labelled alerts” or the Section 15 alert set. Strong incident evidence cannot fix the unit mismatch. | Best fit if the primary target remains an alert set and WitFoo leads are approved as alert anchors; VCDB results are expressly supplementary and incident-level. |
| Evidence sufficiency | Low for current GUIDE packet. It can support a study of missing context/abstention, not useful severity-model accuracy. | Highest of the three for documented public consequences, after verifying reports. The strict filter yields 548 records/534 groups, with 528 groups outside the existing VCDB 50; all still require source checks. | Variable for the WitFoo alert pilot: event messages and graph context exist, but service criticality/business impact may be absent. GUIDE is kept as a low-evidence comparator; VCDB supplies a separate incident evidence study. |
| Research validity | Defensible only for “can reviewers assess severity from this metadata?” and abstention/sufficiency; not for four-band model validation if all are insufficient. | Defensible for public incident-level severity annotation after source verification, but cannot validate an alert-level risk model without a justified unit bridge and synopsis amendment. | Preserves the alert objective, avoids unit conflation, and exposes source-specific limitations. Alert-level severity validity remains conditional on WitFoo pilot sufficiency and a risk-input adapter. |
| Annotation workload | Up to 400 current cases × two reviews, but a near-zero sufficient rate makes severity effort unproductive. Completed reviewer copies are not locally available for audit. | 200–500 incident cases × two reviews plus source verification and deduplication. Public summaries can require substantial manual checks; sample is selection-biased toward reported incidents. | 30–50 WitFoo feasibility cases × two reviewers first; then 200–500 alert anchors only if sufficient, plus an optional distinct VCDB incident sample. GUIDE may be evaluated separately for insufficiency. Workload is highest if both full studies proceed. |
| Limitations | No raw logs, impact narrative, confirmed scope, or asset criticality in the selected packet; unsuitable as the sole severity source. | Public-reporting and sector bias; different unit; reported facts can be uncertain/contradictory; duplicate-source/incident IDs require resolution. | WitFoo's correlation-driven selection, only four organizations, sanitized identities, sampled live context, no business-impact fields, possible automated-label contamination; needs a strict blind packet and human sufficiency screen. |
| Viva/evaluation defensibility | Weak as a severity classifier study if 400/400 insufficient; strong only if honestly framed as a data-quality/abstention finding. | Defensible only if presented as a revised incident-severity scope and approved by the guide; indefensible if called alert-level. | Strongest because it preserves the synopsis's alert-level primary objective while clearly labeling GUIDE, WitFoo and VCDB roles and refusing unsupported claims. It is conditional, not yet validated. |

## 4. WitFoo Precinct6 v2.1.0: role in Design C

### 4.1 Actual local resources

The local data card at `data/datasets/WitFoo_Precinct6/raw/README.md` identifies v2.1.0, built 2026-09-22. It is the companion small subset, not the separate 100M full-capture release.

| Path | Contents observed | Defensible use |
|---|---|---|
| `signals/signals.parquet` | 2,011,674 rows × 38 columns. Includes timestamps, artifact IDs, origin, product stream, sanitized message, endpoints, action, automated labels and incident IDs. The live table contains 7,728 incident-lead rows linked to 1,584 incidents, plus 1,606,249 selected context rows and 397,697 fill rows from a 114,421,340-row source live capture. | Candidate alert anchors and surrounding event context; not a complete live capture. |
| `signals/incident_signals.parquet` | 238,511 historical incident-lead rows × 38 columns. | Historical event-level evidence; use as a separate time stratum and disclose the lack of most surrounding live context. |
| `graph/incidents.jsonl`, `graph/incidents_graphml/` | 51,371 incident records/graphs with linked nodes, edges, leads and source-system status/correlation metadata. | Graph/timeline/context experiments. Keep machine status and generated summaries out of human ground truth. |
| `graph/nodes.parquet`, `nodes.jsonl` | 47,585 nodes (36,974 HOST; 10,575 CREDENTIAL; 6 SERVICE; 29 FILE; 1 ACTOR). | Entity and relation context. Counts are not the number of affected assets and do not establish asset criticality. |
| `graph/edges-00000.parquet`, `edges.jsonl`, `graph.graphml` | 1,740,438 typed edges, including event, user-action, network-flow, DNS and incident-link relationships. | Reconstruct event/entity/incident context and graph structure; evaluate only a separately defined task. |
| `graph/attack_reports.jsonl`, `attack_reports.parquet` | 51,371 deterministic generated reports. | Exclude from independent severity evidence; they restate structured correlation metadata. |
| `reference/lead_rules_catalog.json` | 261 rules, 158 products and 106 classification sets. | Understand signal-generation rules and build rule-aware retrieval analysis; not an independent incident record. |
| `build/label_stats.json`, `sanitize_stats.json`, `subset_stats.json`, `verification_report.json` | Build, subset, label and sanitization records. The verification report records 0 violations, 0 warnings and 2,409,716 lines scanned. | Provenance and sanitization checks, not accuracy/impact validation. |

### 4.2 Linkage, outcomes and automated metadata

Signals link to incidents through their `incident_ids` list; `artifact_id` links lead artifacts to graph-edge context; incident UUIDs connect reports, nested graphs and entity memberships. The data card says shared IDs are sanitized consistently across signals and graphs, preserving topology. A local read-only scan found 7,728 live lead rows in 1,584 incident IDs. There are 600 lead rows shared across multiple incidents that touch 352 incident IDs; excluding every incident ID touched by a shared lead leaves **1,232** live incident groups for one-anchor-per-incident sampling. This supports a structural sample of 200–500 unique candidate alert anchors, not a claim that they are all assessable.

Provenance is traceable within the sanitized release: table path, `artifact_id`, incident UUID, stream/product/vendor, timestamp and graph-edge identifiers are available. The records do **not** expose an original customer SOC ticket or external source citation for every event, and the original unsanitized logs are unavailable. The public dataset DOI identifies the release but cannot independently substantiate each event fact.

Historical incident signals can be grouped reproducibly: the current adapter found 49,797 distinct historical incident IDs, 39,996 non-overlapping groups after removing every incident touched by a shared signal, and 22,249 groups with 2–20 single-linked signal rows. These counts show the graph/signal relationships are usable for forming traceable incident-linked cases. They do not establish that the resulting groups have enough impact evidence or represent independently verified severity.

The dataset does contain low-level event outcomes. A literal scan of the serialized sanitized event messages found an `outcome` string in 430,844 live signal rows (427,251 success and 3,593 failure values) and 63 historical lead rows (2 success, 61 failure). An operating-system event marked successful means that event/action succeeded; it does not by itself mean an attacker succeeded, gained persistence, accessed sensitive data, or caused service harm. Reviewers need event-specific interpretation and incident context.

The per-incident report table has 51,371 statuses: `Disrupted` 36,972, `Unprocessed` 14,269, `Open` 124, `Cold Case` 5 and `Dismissed` 1. The local README says `Disrupted` is an automated engine verdict after one analysis pass; the other common states are also automated. The single dismissed incident is not a severity label. All 2,011,674 live signal rows have automated disposition category; 238,506 of 238,511 historical lead rows are automated and the remaining five repeat that one dismissed incident. No independent `Confirmed`, `Resolved` or `Investigating` report status is present in the local 51,371-report table.

The messages and graphs preserve technical event evidence, but the data card/schema do not provide consistent financial loss, service outage duration, data sensitivity, business-service criticality or verified affected-asset scope. The six SERVICE graph nodes do not establish criticality. Neither a `Disrupted` machine status, a `malicious` label, the count of signal records, nor graph size is a substitute for documented operational impact.

WitFoo's ATT&CK tags are derived from set roles, modus operandi and product framework metadata; the data card calls them priors, not analyst-confirmed event attributions. Generated attack reports are deterministic compositions from metadata, not independent narratives. The build verification report is about sanitization and packaging, not incident truth.

### 4.3 Permitted and prohibited WitFoo experiments

**Potentially supportable with this local release:**

- A human feasibility pilot on one live lead signal per non-shared incident, retaining source messages and bounded linked graph context but hiding `label_binary`, source severity, suspicion, disposition, rules, MO, ATT&CK tags and generated reports.
- Independent alert-level evidence-sufficiency and severity annotation, if the guide accepts “incident-lead signal” as an alert anchor and reviewers can inspect enough underlying message/context evidence. `INSUFFICIENT EVIDENCE` remains an expected valid outcome.
- Graph-based contextual retrieval, event ordering, entity-relation analysis, and lead-to-signal reconstruction, with incident- and organization-grouped splits.
- ATT&CK behavioral retrieval using observed messages/relations and separately adjudicated human technique IDs. WitFoo's own mappings can be a hidden comparison/prior, never the gold label.
- A separate cross-source technical study after defining a shared task, compatible representation and independent target labels.

**Not supported by the current files alone:**

- Treating vendor severity/disposition/suspicion or generated attack reports as human severity labels.
- Claiming confirmed incident impact, business criticality, loss or outage from lead counts, node counts, `Disrupted`, or event-level success/failure tokens.
- Direct transfer validation of the 42-feature UNSW RF against heterogeneous WitFoo logs; there is no validated common feature/label contract.
- Claiming the existing Section 14 risk formula is validated on WitFoo. The current classifier probability is an UNSW flow output; no fixed adapter derives all five formula components from WitFoo signals.
- Generalizing to broad enterprise SOCs from a sanitized, four-organization, short live capture and machine-selected incident leads.

## 5. Final sample and reviewer protocol

### 5.1 Sample size

1. **Feasibility pilot:** 30–50 WitFoo alert-anchor cases, each with one lead signal as the primary alert and parent-incident evidence only where explicitly allowed. Two reviewers independently review the same cases. Use the pilot to estimate evidence sufficiency, test whether “lead signal” is understood as an alert, and locate missing context. If the rubric/packet protocol changes after the pilot, exclude these cases from confirmatory metrics.
2. **Primary alert-level evaluation:** if pilot evidence is adequate and the guide approves the unit, target **300 independently annotated alert anchors** (within the synopsis-recommended range of 200–500). Sample one anchor per distinct incident group; no incident contributes to more than one partition. Do not force the target: only cases passing predeclared source and record-integrity checks are sampled, and only jointly sufficient, complete, adjudicated cases enter severity-model metrics. Report the full reviewed denominator and all insufficiency/rejection rates.
3. **VCDB incident-level supplement:** optionally source-verify a separately selected incident sample from the 548-record/534-group candidate pool. Keep incident labels, rubric instructions, results and tables separate. Do not include these cases in the alert count or train/test set for alert-level risk claims.
4. **GUIDE comparison:** retain the 400 metadata-only alert anchors for a distinct insufficiency/abstention study if actual reviewer forms are returned and locked. Do not count insufficient cases as severity labels or train the severity model from them.

The local WitFoo frame of 1,232 non-shared live lead groups is enough in raw count for a 300-case attempt, but evidence sufficiency and four-band class support are not measured. There is no assurance that 300 will qualify. The smaller pilot is explicitly a readiness gate; it is not proof that the full set will be valid.

### 5.2 Source verification and evidence packets

For each WitFoo case preserve a private source key and immutable dataset SHA-256. The reviewer packet should provide:

- one primary alert/lead artifact ID (pseudonymous), exact source-table and row/artifact pointer, timestamp plus timestamp origin/known clock limitations;
- sanitized message text and the minimally necessary source-event fields;
- explicit incident/graph relationship pointers and bounded context events, each with its own evidence ID;
- what each source field directly states, and what it does not establish;
- source dataset version/DOI, stream/product provenance, sanitization and subset limitations;
- only independently observable evidence. Withhold automated labels, status/disposition, suspicion score, attack/MITRE tags, roles, matched rules and generated reports.

Do not turn a source-event outcome into an attack outcome without context; do not infer affected-asset count or impact from node/signal counts. An event should be marked “not reported” or insufficient when its consequence cannot be established. For VCDB, preserve archive member, JSON pointer, source URL, publication/retrieval date and concise source-verified claims; distinguish the source's uncertainty and secondary-report status.

### 5.3 Independent ratings, agreement and adjudication

- Freeze one approved alert-specific rubric and packet guide before the main sample. Both human reviewers independently assess the same records and do not see each other's decisions, product labels, prior Claude outputs, or adjudication file.
- Require a written evidence-linked rationale; record each reviewer’s insufficiency, uncertainty and contradiction decisions. Do not force a severity or numeric score.
- Lock and checksum both returned forms before comparison. Preserve original ratings unchanged.
- Report evidence-sufficiency raw agreement and Cohen's kappa on all paired records. Report severity raw agreement, confusion matrix/class support, Cohen's kappa and quadratic weighted Cohen's kappa only for complete cases both reviewers independently deem sufficient; include denominators and mark undefined statistics `NA`.
- A separate human adjudicator reviews disagreements after lock, records evidence IDs and rationale, and can leave a case unresolved/insufficient. Adjudication does not replace the two original ratings.
- Treat agreement as consistency, not correctness. Report low/absent support for HIGH/CRITICAL honestly; do not manufacture balance.

## 6. Risk-model validation and leakage controls

The Section 14 formula exists in code, but it has no alert-data input adapter. Before testing it, freeze definitions and evidence derivation for `P_A`, `C_A`, `E_X`, `I_P` and `T_I`; document how missing inputs are treated; and ensure these rules do not use the human target or hidden product labels. The default weights `(0.30, 0.20, 0.15, 0.20, 0.15)` and four score thresholds must be treated as unvalidated until weight/threshold selection is completed on training/validation labels.

Recommended separation:

1. Deduplicate/cluster records by underlying incident before sampling. Put every lead/alert and duplicated report for the same incident in one partition.
2. Keep a grouped training/development set for any feature, component, weight, threshold, embedding, prompt or abstention choice; use a separate validation subset for selecting weights/thresholds.
3. Lock an incident-group-disjoint final test partition before any tuning. Evaluate the frozen risk output once. Do not use test labels for case selection, sufficiency rule changes or threshold adjustment.
4. Use organization grouping where feasible. WitFoo has only four source organizations, so a leave-one-organization-out result will have very few folds and high variance; report it as exploratory. Incident-group separation is still mandatory, and all organization limitations must be disclosed.
5. For VCDB, cluster duplicated incident identities and repeat articles before partitioning. The current adapter's incident-ID-based case hash can collide across archive members, so any future evaluation needs unique member-derived keys and a reviewed duplicate map.
6. Do not merge ToN-IoT, BoT-IoT, WitFoo, GUIDE or VCDB labels into a shared severity target. Separate source-specific evaluations unless a preregistered, human-validated common target and compatible inputs exist.

With 200–500 total cases, four-band class support may be insufficient for stable High/Critical recall or for simultaneously large training/validation/test sets. Show support and uncertainty, use the results as preliminary if necessary, and do not claim model validation when the locked test has too few sufficient cases in a band.

## 7. Exact synopsis wording decision

### If Design C uses WitFoo lead signals as the primary alert set

No change to the alert-level objective or Section 15 target is required **if** the guide approves the lead-signal unit and the alert-specific rubric/evidence packet. Section 10 does not specify GUIDE as the mandatory source; it specifies an “Independent labelled alert set.” The supervisor should approve the source/record-unit interpretation and the source's limitations before annotation. A short additive dataset note may be proposed for Section 10, but this report does not edit the synopsis.

Possible additive Section 10 entry, subject to approval:

> **WitFoo Precinct6 v2.1.0 incident-lead signals** — Candidate alert-level evidence source for an independently human-annotated severity pilot. One event/lead is the alert anchor; linked graph context is separately identified. Automated labels, dispositions, suspicion scores, ATT&CK mappings and generated reports are excluded from reference labels. Records may be marked insufficient when impact evidence is absent.

### If VCDB replaces the alert-level primary target

That is a scope change, not a simple dataset swap. At minimum, approval should revise:

- **Section 6, Objective 1:** change “severity … using independently labelled alerts” to **“severity … using independently labelled security incidents.”**
- **Section 7, Outcome 1:** change “alert severity”/High-Critical alert recall language to explicitly state **incident severity** for this evaluation; do not imply alert-level performance.
- **Section 9:** change the “severity evaluation set” task from independently annotated alerts to independently source-verified incidents and include public-report verification/deduplication.
- **Section 10:** add VCDB as the primary incident-level evidence source and state that its VERIS fields are not four-band labels.
- **Section 14:** specify that the model input/output unit is an incident, not an alert, and redefine any alert-derived components where needed.
- **Section 15:** replace “A separate alert set” and the 200–500 **alerts** target with an approved incident-level target and incident-specific annotation procedure.
- **Sections 26, 33 and 34:** update metric/architecture/output language so incident-level scores are not represented as per-alert outputs.
- **Sections 5 and 8, and final report/contribution language:** amend the problem/scope statements that promise security-alert severity if the project no longer evaluates that claim.

Until that approval is explicit, VCDB remains supplementary and must not be used to satisfy the 200–500 alert count.

## 8. Approval gate and current state

Before implementation, the project guide/supervisor should confirm:

1. Whether WitFoo incident-lead signals can count as the synopsis's alert-level evaluation unit.
2. Whether the alert-specific pilot may use linked graph context while automated metadata remains hidden.
3. Whether the 30–50 feasibility pilot is permitted and whether pilot cases will be excluded if the rubric changes.
4. Whether the primary goal is validation of human annotation, the Section 14 numerical risk model, or both (the risk model additionally requires a frozen input adapter).
5. Whether a separate VCDB incident-level supplement is desired and how to report any approved synopsis amendment.

Current state: there is no verified human severity agreement, no adjudicated four-band reference set, and no valid severity-model performance estimate. The recommended design gives the synopsis a plausible path forward without pretending the current GUIDE forms are sufficient or that VCDB incidents are alerts. It remains a proposal until approved and executed.
