# TriageMind Severity and Risk-Index Framework

**Purpose:** provide a conservative, evidence-linked human reference rubric for the four synopsis labels. This is an annotation protocol, not a trained classifier or a claim that the rubric has already been validated.

## Unit and evidence rule

Rate one incident or incident-linked record packet at a time. A severity label describes the evidenced consequence and scope of the incident, not how alarming an alert name sounds, how many alerts appear, a dataset's attack family, a vendor disposition, or an automated score. Use the evidence-item IDs in the packet for every material reason. A source statement is traceable evidence, but it may still be unverified or incomplete; note that limitation.

Missing information is not evidence of no impact. Use `INSUFFICIENT` and leave severity blank when the packet does not let the reviewer distinguish plausible bands without guessing. `NO_IMPACT_EVIDENCED` is reserved for explicit evidence of prevention, failure, recovery, or a documented no-impact finding; mere absence of a report does not qualify.

## Four severity labels

| Label | Criteria | Evidence expected | Illustrative pattern (not a shortcut) |
|---|---|---|---|
| **LOW** | Evidence supports no material realized harm, or a narrow and contained low-consequence effect. No indication of broad compromise, sensitive-data exposure, important-service interruption, destructive action, or continuing access. | A positive basis for the low assessment: for example, the attempt was blocked/failed, or the source documents a small contained effect and its scope. Note what was examined and what remains unknown. | A blocked attempt with an explicit source finding that access failed and no affected assets or data. An alert-only packet with no outcome is not LOW; it is insufficient. |
| **MEDIUM** | Evidence supports a real but limited incident, with localized impact and bounded recovery. No evidence supports the substantial, broad, or safety-critical consequences required for HIGH/CRITICAL. | Confirmed affected asset/account or data/service, bounded scope, and evidence about outcome or recovery. State if business criticality is unknown. | A contained compromise of one non-critical endpoint, confirmed and remediated, with no supported lateral movement or material data loss. |
| **HIGH** | Evidence supports substantial harm or a serious compromise: for example, sensitive data exposure, privileged access with meaningful reach, persistence/lateral movement, significant disruption, or multiple materially affected assets. It does not meet the contextual magnitude for CRITICAL. | Specific evidence of the action and actual or strongly evidenced consequence; identify scope, data/service importance, and persistence/recovery where available. Do not infer compromise solely from an alert category. | Confirmed access to sensitive records or compromise across several business systems, with material response/recovery needs but no evidence of organization-wide or safety-critical impact. |
| **CRITICAL** | Evidence supports exceptional, widespread, or safety-critical harm: major essential-service outage, severe safety consequence, broad destructive activity, large-scale confirmed sensitive-data loss, or compromise of exceptionally critical systems with substantial realized impact. | Direct, source-linked evidence for consequence and scale, plus asset/service criticality or safety/regulatory context. High alert volume alone is not enough. | Confirmed destructive compromise causing widespread outage of an essential service, or verified large-scale exfiltration of highly sensitive data with major documented consequences. |

The examples illustrate the evidence pattern; they do not define automatic rules. Reviewers must not infer organization-wide reach, data sensitivity, asset criticality, or success from a technique name or a count of records.

## Evidence dimensions

For every dimension, select one status. When a level is applicable, select `NONE`, `LOW`, `MODERATE`, `HIGH`, or `CRITICAL` as defined in the project form's controlled values. Cite packet evidence IDs for `SUPPORTED` and `NO_IMPACT_EVIDENCED`; write a short note when the status needs explanation.

| Dimension | Review question |
|---|---|
| Technical impact | What system-level change or compromise is explicitly evidenced? |
| Confidentiality impact | Is access to or disclosure of information evidenced? What kind and scope? |
| Integrity impact | Was data, configuration, or system state changed or destroyed? |
| Availability impact | Was a service or system unavailable or degraded, and for how long/scope? |
| Business/operational impact | What operational or business consequence is documented? |
| Scope / affected assets | How many and what kinds of assets, accounts, or users are evidenced? |
| Privilege / attacker access | What access level and successful access are evidenced? |
| Exploitation status | Was the vulnerability/attack attempt successful, blocked, or unresolved? |
| Persistence / lateral movement | Is continued access or movement between assets evidenced? |
| Data exposure / exfiltration | Is access, disclosure, or transfer supported, and what data/scope? |
| Critical-asset involvement | Does the source establish asset/service criticality? |
| Service disruption | What service degradation, outage, or recovery is supported? |
| Recovery requirements | What containment, restoration, or recovery effort is documented? |
| Regulatory / safety implications | Is a regulated data, legal reporting, or physical safety consequence established? |

Status meanings:

- `SUPPORTED`: evidence supports a positive impact/state; supply a level and evidence IDs.
- `NO_IMPACT_EVIDENCED`: explicit evidence supports no impact in this dimension; use level `NONE` and cite it.
- `NOT_OBSERVED`: the packet does not report this dimension. This is not proof of absence.
- `UNKNOWN`: evidence is ambiguous, contradictory, or not interpretable.
- `NOT_APPLICABLE`: the dimension does not apply to the incident and the reason is clear.
- `INSUFFICIENT_EVIDENCE`: the packet lacks what is needed to assess this dimension.

## Uncertainty and insufficient evidence

Mark overall evidence `INSUFFICIENT` if key severity drivers are absent or contradictory and a defensible band cannot be assigned. Examples include an alert title without event details; an incident summary without confirmed outcome or scope; unknown asset criticality where the HIGH/CRITICAL distinction depends on it; a source allegation without enough details to assess consequence; or inconsistent records that cannot be reconciled. State the missing facts in `missing_information`. Leave severity and numeric ratings blank. Do not turn unknown scope, no source report, or a failed data lookup into a low score.

Use confidence `LOW`, `MODERATE`, or `HIGH` only after deciding the packet is sufficient. Confidence describes confidence in the evidence-based severity decision; it is not attack probability.

## Human numeric ratings and research risk index

The reviewer form also records two separate, evidence-backed ordinal ratings. These are research inputs, not calibrated probabilities:

| Rating | Likelihood scale (0–4) | Impact scale (0–4) |
|---:|---|---|
| 0 | Explicit evidence shows the relevant attempt did not succeed or the assessed event did not occur. Do not use 0 for missing evidence. | Explicit evidence supports no realized impact in the assessed scope. Do not use 0 for an unreported impact. |
| 1 | Weak or isolated indication; substantial uncertainty remains. | Minor, localized, readily reversible consequence. |
| 2 | Credible, corroborated suspicious activity or a bounded confirmed incident. | Moderate, limited operational/data/system consequence. |
| 3 | Strong evidence of successful compromise or likely continuing harmful activity. | Substantial consequence, sensitive data/system involvement, or material disruption. |
| 4 | Confirmed ongoing or achieved harmful activity with strong supporting evidence. | Exceptional, widespread, destructive, safety-critical, or major essential-service consequence. |

For a sufficient case with both ratings and cited packet evidence IDs, the tool calculates `100 × (likelihood / 4) × (impact / 4)`. This is an unvalidated impact-by-likelihood index on a 0–100 scale. It is not a probability, a four-band severity label, or a clinically/operationally validated risk estimate. If evidence is insufficient, a rating lacks its evidence IDs, or a review is incomplete, the tool emits no score; it must not substitute zero.

The application's existing provisional operational score is a different five-component heuristic (attack-probability proxy, consequence, exploitability, impact, threat intensity). It is currently unvalidated and must not be substituted for the human research index or shown to reviewers during independent annotation. The two outputs require separate evaluation against locked human references before any performance claim.

## Dataset label separation

Do not map UNSW-NB15 or ToN-IoT attack labels, BoT-IoT attack/category labels, GUIDE `IncidentGrade`, VCDB VERIS fields/status, or WitFoo automated severity/disposition/suspicion labels to LOW/MEDIUM/HIGH/CRITICAL. The independent reference label comes from reviewers applying this rubric to the supplied evidence. Source labels may be retained separately as source metadata when the study design requires them.

## Agreement and limits

Calculate raw agreement, Cohen's kappa, and quadratic weighted Cohen's kappa for severity only on cases both reviewers mark sufficient and fully complete. Report support per category and the confusion matrix; report insufficient-evidence agreement separately. Kappa can be undefined with zero variance or too few cases; keep it as `NA`, do not replace it with zero. Agreement measures consistency, not truth. A human adjudicator must resolve disagreements after both forms are locked; the evaluator only makes a queue and never invents a final label.
