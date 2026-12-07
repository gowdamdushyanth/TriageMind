# Independent review and adjudication protocol

**Status checked: 2026-12-05.** The software prepares paired blank files and computes agreement after return. It does not annotate cases, decide a winner, or adjudicate.

## Before review

The coordinator verifies that the two reviewer files share the same 100 case IDs and evidence context, have different case order, and contain blank decision fields. Give each reviewer only their own CSV, the shared read-only `evidence_items.csv`, the severity framework, and reviewer guide. Keep the manifest, JSONL preparation packet, adjudication template, and private case-source key with the coordinator. Reviewers must not share progress, decisions, rationales, scores, or completed files.

Each reviewer independently marks evidence sufficiency before entering a severity. For an insufficient case, leave severity, likelihood, impact, and risk index blank; state missing information and explain the insufficiency. For a sufficient case, complete required dimensions, evidence citations, four-band severity, confidence, rationale, and the two 0–4 ratings with evidence citations. Preserve source attribution and identify contradictory evidence.

## Freeze and evaluate

When each reviewer is finished, save a read-only copy and record its SHA-256 before evaluation. Run the evaluator into a new, empty results directory (the tool refuses to overwrite a non-empty directory):

```powershell
python scripts/evaluate_severity_reviews.py `
  --reviewer-1 data/risk_assessment/severity_review_v2/reviewer_1.csv `
  --reviewer-2 data/risk_assessment/severity_review_v2/reviewer_2.csv `
  --evidence-items data/risk_assessment/severity_review_v2/evidence_items.csv `
  --output-dir results/severity_review_v2_evaluation
```

The evaluator pairs by case ID, checks shared evidence context and evidence IDs, validates completeness, and reports separate evidence-sufficiency agreement and severity agreement on cases both reviewers marked sufficient. It writes raw agreement, Cohen's kappa, quadratic weighted kappa for ordinal severity, a confusion matrix/support counts, a risk-index calculation when eligible, and an adjudication queue. Kappa can be undefined with degenerate marginals or no eligible pairs; report the denominator and class support. Source-stratify results because VCDB and WitFoo evidence differ.

## Human adjudication

An independent qualified adjudicator reviews the two original locked decisions, rationales, cited evidence and contradictory facts. The coordinator-only template starts at `PENDING`; this means adjudication has not yet been recorded. In a fresh adjudication copy, record the reviewer decisions, agreement, difference, evidence comparison, final decision, rationale, adjudicator ID/role, and date. Set status to `ADJUDICATED` when a supported final severity is recorded, or `UNRESOLVED` when no defensible severity can be reached. Preserve both original files. Agreement is not proof of correctness; adjudication is not an opportunity to conceal uncertainty.

Do not auto-resolve severity disagreements, average ordinal categories, or use the reviewer pair's agreement metric as an adjudication rule. Keep an unresolved status when evidence cannot support a conclusion. The current CSV adjudication template is blank and coordinator-only; it is not yet a software-enforced adjudication application.

## Reporting

Report the full sampled denominator, complete/incomplete paired reviews, sufficiency rates and agreement, jointly sufficient severity denominator, raw agreement, kappa and weighted kappa (including undefined values), four-class confusion/support, disagreements by source/dimension, confidence distributions, adjudicated/unresolved counts, and reasons for insufficient evidence. Describe the purposive sampling and do not claim representativeness or validated severity-model performance from this pilot.
