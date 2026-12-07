# Independent Reviewer Guide: Severity and Numeric Risk Ratings

> This guide is for the separate **100-case VCDB/WitFoo incident-level pilot** only. For the primary synopsis-sized GUIDE alert-anchor review, use [`SYNOPSIS_ALERT_REVIEW_GUIDE.md`](SYNOPSIS_ALERT_REVIEW_GUIDE.md) and files in `data/risk_assessment/guide_synopsis_alert_review_v1/`.

## Package and blinding

The current, spreadsheet-safe pilot is in `data/risk_assessment/severity_review_v2/`. Send Reviewer 1 only `reviewer_1.csv` and Reviewer 2 only `reviewer_2.csv`. Give both reviewers the shared, read-only `evidence_items.csv`, this guide, and `SEVERITY_FRAMEWORK.md`. The forms contain the same cases/context but have different row orders. Each reviewer must work alone and return their completed form directly to the coordinator. Do not share either response file, labels, rationales, numeric ratings, or progress between reviewers. Do not distribute `adjudication_template.csv`, `manifest.json`, the JSONL packet, or private source-key file as review forms.

The case ID is a study identifier. Filter the shared `evidence_items.csv` by that `case_id` to read one evidence item per row. Evidence IDs (for example `VCDB-…-E001`) are the citations to use in dimension, likelihood, impact, and rationale fields. Each form also lists its allowed evidence IDs. The source-dataset name is visible because evidence type affects interpretation. Do not use any source's existing label as the TriageMind severity. The pack checks that all CSV cells are at most 30,000 characters; this keeps them below common spreadsheet cell limits.

`severity_review_v1/` is retained as a preparation artifact, but **do not distribute it**: its serialized evidence cells reached 66,119 characters and may be truncated by spreadsheet software. Use only `severity_review_v2/`, which normalizes evidence to one item per row and enforces the cell-size limit during preparation.

## Complete one row at a time

1. Read the entire case packet and its limitations. Review the referenced public source when appropriate and authorized; cite exactly which supplied evidence item supports each recorded judgment. Do not add an untraceable fact from memory.
2. For each of the 14 impact dimensions, enter a controlled status. Add a level and evidence IDs for `SUPPORTED` or `NO_IMPACT_EVIDENCED`; use `NONE` only for the latter. For other statuses leave the level blank. Add short notes for ambiguity or context.
3. Decide overall `evidence_sufficiency`. If `INSUFFICIENT`, leave severity, confidence, likelihood and impact ratings/evidence IDs blank, and explain missing information. Do not guess.
4. If `SUFFICIENT`, enter one severity band, confidence, a concise rationale citing evidence IDs, and independent 0–4 likelihood and impact ratings. Each rating must cite one or more evidence IDs. The ratings describe the reviewed evidence; do not calculate or enter a risk index yourself.
5. Record contradictions, uncertainty, or packet issues in the corresponding fields. Preserve the header and case IDs and do not reorder or remove rows.
6. Save and return your own completed CSV. Do not inspect the other reviewer's form.

Use the controlled values from `allowed_values.json`. Keep numeric ratings as whole numbers `0` through `4`, without units. The score itself is generated later by the reproducible evaluator; no reviewer should calculate it while assigning severity.

## Source-specific cautions

- **VCDB:** incident-level public-source summaries and VERIS-coded fields are curated/source-reported, not raw telemetry and not independently verified by the adapter. Use the cited source evidence and distinguish source assertion from corroboration. The repository's review status is data curation status, not TriageMind severity.
- **WitFoo Precinct6:** sanitized event records are a companion subset; they may omit raw fields, asset criticality, or business impact. Automated labels, scores, ATT&CK tags, disposition and generated reports are withheld. A signal count or missing context cannot establish severity. Mark insufficient when outcome or impact cannot be determined.

The pilot has 50 cases from each source, selected by documented eligibility rules. This is an annotation-workflow pilot, not a probability sample of all incidents. Report source-stratified counts and agreement as well as pooled summaries; do not interpret a pooled statistic as source-independent performance. Do not combine this incident-level pilot with GUIDE evidence-row annotations without a predeclared, compatible study design.

## After both reviews are returned

The coordinator should preserve both original returned files, record their received hashes, and then run:

```powershell
python scripts/evaluate_severity_reviews.py `
  --reviewer-1 <locked-reviewer-1.csv> `
  --reviewer-2 <locked-reviewer-2.csv> `
  --evidence-items <severity_review_v2/evidence_items.csv> `
  --output-dir results/severity_review_v2_evaluation
```

The evaluator verifies paired case IDs and shared context, confirms the listed evidence IDs match the normalized evidence table, validates citations and controlled values, then writes agreement metrics, risk-index calculations (where eligible), and a preliminary queue. Use a fresh, empty output path. It does not edit reviewer files, adjudicate, or set final labels.

After metrics are recorded, an independent human adjudicator reviews cases requiring resolution, documents final severity or insufficient evidence plus explanation, and signs off on the resolved set. Preserve pre-adjudication reviewer values. Report raw and weighted kappa, category support, confusion matrix, missing/insufficient counts, exclusions, and adjudication rules. Never treat adjudicated labels as independent of the source reviewers when measuring inter-rater agreement; compute agreement from the two original locked ratings.

No classifier training or validation should use this pilot until the human decisions are complete, the rubric has been applied consistently, class support is adequate, group/source leakage is addressed, and train/validation/test partitions and model-selection rules are frozen. The pilot's VCDB and WitFoo modalities and purposive eligibility filters limit generalization.
