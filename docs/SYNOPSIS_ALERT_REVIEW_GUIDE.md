# Reviewer guide: synopsis-aligned alert severity set

**Current handoff:** `data/risk_assessment/guide_synopsis_alert_review_v1/`. The synopsis recommends a target of **200–500 labelled alerts** and at least two evaluators. This pack contains **400 selected alert anchors**, one drawn from each of 400 distinct GUIDE incidents. The 400 parent incidents have 565 associated alerts in total; one anchor per incident is the review case, and other alerts are parent-incident context rather than additional independent cases. See the pack manifest for the deterministic selection details and hashes.

## What to send

- Reviewer 1: only `reviewer_1.csv`.
- Reviewer 2: only `reviewer_2.csv`.
- Give both reviewers the shared read-only `evidence_items.csv`, this guide, and [`SEVERITY_FRAMEWORK.md`](SEVERITY_FRAMEWORK.md).
- Keep `manifest.json`, `evidence_packets.jsonl`, `adjudication_template.csv`, and `data/risk_assessment/private/guide_synopsis_alert_review_v1/case_source_key.csv` with the coordinator. Do not share one reviewer's file or decisions with the other.

The two forms contain the same case IDs and evidence context but use independently shuffled row orders. Reviewers should use a spreadsheet application that preserves CSV headers and IDs, complete all 400 rows independently, and return their own saved CSV. Do not add/remove rows or change column names/case IDs. The dataset itself has been de-identified for the supplied fields; do not add personal identifiers or secrets to notes.

## Unit and evidence limits

Each row is **one selected GUIDE AlertId anchor with its parent incident context**. The selected primary alert is chosen deterministically by earliest timestamp within each incident; one alert is selected per unique incident. Some parent incidents have additional associated alerts, shown only as context. This avoids treating multiple correlated alerts from one incident as independent annotation cases. Do not describe the 400 rows as 400 raw evidence events.

GUIDE provides coarse metadata here, not raw logs or readable alert narratives. Alert title/detector values are opaque codes. Business-service criticality, confirmed exploitation outcome, and impact narratives are not supplied. The packet withholds `IncidentGrade`, category, threat-family, ATT&CK, action/remediation, suspicion/verdict and product score fields. The source labels are not four-band severity. Many cases may be insufficient; that is a valid and important study result.

## Complete every case

For every row:

1. Review its evidence items using the `case_id`; cite their exact `evidence_id` values in relevant evidence-reference fields. A citation supports only what the packet item actually says.
2. Complete all 14 severity dimensions and the additional `abnormality` factor. For each, choose a status. Use a level and evidence IDs for `SUPPORTED` or `NO_IMPACT_EVIDENCED`; `NO_IMPACT_EVIDENCED` requires explicit evidence of prevention, failure, recovery, or a documented no-impact finding. Silence or a missing field does not qualify.
3. Assess the synopsis factors explicitly: attack confidence (the evidence-backed 0–4 likelihood rating), exploitation evidence, potential impact, persistence/lateral movement, abnormality, and affected service/criticality. The form's linked dimension fields capture the evidence; explain any interpretation in notes and cite IDs.
4. Decide overall evidence sufficiency. If `INSUFFICIENT`, state what is missing, leave severity and numeric likelihood/impact ratings blank, and do not guess. If `SUFFICIENT`, enter one severity (`LOW`, `MEDIUM`, `HIGH`, or `CRITICAL`), severity-decision confidence, evidence-linked rationale, and evidence-backed 0–4 likelihood and impact ratings.
5. Record contradictions and uncertainty. `UNKNOWN`, `NOT_OBSERVED`, `NOT_APPLICABLE`, and `INSUFFICIENT_EVIDENCE` are distinct from `NO_IMPACT_EVIDENCED`.

The evaluator calculates the optional research index `100 × (likelihood / 4) × (impact / 4)` only after both reviews are returned. This is an unvalidated, non-probability index; it does not automatically set the severity label. Do not calculate or enter it yourself.

## Independent handling and return

Reviewers must not consult or discuss the other's decisions, notes, numeric ratings, or progress until both files are returned and locked. Do not use AI-generated labels or predictions as annotation advice. Each reviewer applies the same rubric independently to the supplied evidence.

After both files are locked, the coordinator records their hashes and runs:

```powershell
python scripts/evaluate_severity_reviews.py `
  --reviewer-1 <locked-reviewer-1.csv> `
  --reviewer-2 <locked-reviewer-2.csv> `
  --evidence-items data/risk_assessment/guide_synopsis_alert_review_v1/evidence_items.csv `
  --output-dir results/guide_synopsis_alert_review_v1
```

Use a new, empty output directory. The tool validates matching cases/context, evidence IDs, and required fields; computes raw agreement, Cohen's kappa and quadratic weighted kappa on complete pairs (plus source-stratified counts); calculates cited risk-index values when eligible; and prepares a queue. It does not adjudicate. A human adjudicator must preserve both original ratings and then record a supported final decision or `UNRESOLVED` with rationale. Report both reviewed-case count and jointly sufficient labelled-case count; do not imply 400 severity labels if some cases are insufficient.

## Interpretation and limits

The 400-case count meets the synopsis's recommended sample-size range for the **reviewed alert anchors**. It does not guarantee 200–500 sufficient human severity labels. The sample is nested within an existing random sample of incidents and uses one earliest-timestamp alert per incident; it is not a fresh simple random sample of all GUIDE alerts. GUIDE metadata sparsity, one-alert anchoring, and class imbalance limit generalization. Report the insufficiency rate, class support, agreement denominator, exclusions, and limitations. If too few cases are jointly sufficient, report a rubric/reliability pilot and do not train or claim a severity classifier.
