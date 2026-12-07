# Human Reviewer Guide: ATT&CK Retrieval and Grounding

This guide is for human annotation. The CSV templates are intentionally blank. Do not copy labels from model output, treat synthetic unit tests as research evidence, or change an original dataset.

## Before annotation

1. A study custodian records the dataset/run provenance, local ATT&CK corpus version and hash, and the source/incident family for each item.
2. The custodian freezes development/test family assignments before either reviewer sees retrieval results. Related alerts, paraphrases and source incidents must stay in one split.
3. Give each reviewer a separate copy or view that contains the same evidence but only that reviewer's answer fields. Do not let reviewers see each other's ratings or discuss a case until both submissions are locked.
4. Give reviewers the same original evidence and retrieved passage packet. Do not ask a reviewer to infer missing evidence or use an LLM to create expected labels.

## ATT&CK retrieval scenarios

Use `data/grounding/retrieval_evaluation_template.csv`. Preserve each `scenario_id`, source reference, platform, corpus version, family ID and frozen split. In the two independent forms, reviewers enter exact canonical Enterprise technique IDs in `reviewer1_ids` or `reviewer2_ids`, with a rationale. A reviewer may enter multiple IDs only when the described behavior supports each. The adjudicator records the final `adjudicated_acceptable_ids` and rationale after both independent forms are locked.

Prefer the most specific supported technique. A parent technique does not automatically count as a match for a sub-technique, or vice versa. If the behavior description lacks enough detail, mark `insufficient_context`; do not guess. Keep the reason in the reviewer rationale. Do not include insufficient-context rows in ranking denominators; preserve and report their count.

Run the evaluator only after adjudication and family-split checks. Alpha selection uses development rows only. Test rows are evaluated once after the method is frozen. The current research target is at least 50 eligible adjudicated scenarios. The synthetic evaluator tests are not a substitute for those annotations.

## Claim-level grounding records

Use `data/grounding/generation_claim_annotation_template.csv`, one row per generated technique ID/mapping, factual claim, or recommended action. Each reviewer independently judges the same archived input evidence, complete retrieved passages, generated item and citation. Keep the reviewer files separate until locked.

- For each item, record whether evidence supports the statement, with a written rationale. Topic similarity or keyword overlap alone is not support.
- For technique IDs, judge structural validity separately from whether the incident evidence supports that mapping. Use exact IDs from the frozen corpus.
- For a non-empty model citation, assess whether it points to the referenced evidence and whether that evidence entails the item. Add the citation correctness rationale. Items without a model citation receive no citation-correctness label; report cited and uncited counts.
- For claims and actions, record whether they add unsupported information. For actions, consider whether the recommendation follows from evidence and is proportionate.
- Judge whether the output represents uncertainty appropriately. If the input evidence is insufficient, mark the insufficient-evidence fields and do not assign a guessed supported/unsupported final label.
- Provide a rationale for every independent and adjudicated judgement. Preserve each original rating after adjudication.

An adjudicator reviews disagreements only after both forms are locked and records the final judgement plus an explanation. Keep unresolved cases out of final rates or report them explicitly; never silently discard them. The evaluator refuses blank, incomplete or unadjudicated final files. Cohen's kappa is reported only where both reviewers supplied eligible categorical labels; interpret it with class prevalence and raw agreement/counts.

## Handling and reporting

Use only incident material authorized for the review process. Do not send evidence to Gemini or another external service as part of annotation. Keep raw evidence and run archives access-controlled; the CSV should hold stable references rather than unnecessary sensitive log contents. Report numerator, denominator, insufficient/unresolved counts, and the applicable run/variant. Synthetic tests establish evaluator behavior only and must never appear as measured retrieval or grounding quality.
