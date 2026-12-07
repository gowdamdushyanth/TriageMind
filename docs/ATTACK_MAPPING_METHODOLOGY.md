# MITRE ATT&CK mapping methodology

**Status checked: 2026-12-05.** ATT&CK mappings are hypotheses about described behavior, not incident labels or proof of compromise.

## Corpus and retrieval

Use the preserved `mitre/enterprise-attack.json` local STIX corpus. Retrieval reads technique objects and their relationships and now exposes tactic phases, data-source names, canonical URL, and corpus version along with technique identifiers and descriptions. The established semantic/lexical ranking text is unchanged by that metadata exposure. Record corpus version/hash and candidate list for reproducibility.

## Mapping decision rules

- Cite concrete observed or source-reported behavior for each mapped technique; label the source attribution accurately.
- Do not infer a technique solely from an alert category, tool name, threat actor name, tactic, or dataset label.
- Keep technique and sub-technique IDs exact. A parent technique is not an exact match for a sub-technique and vice versa.
- Retain more than one candidate when evidence is ambiguous. Record confidence and competing candidates.
- Abstain with “insufficient evidence to map this activity to a specific ATT&CK technique” when behavior evidence is absent or non-discriminating.
- Treat ATT&CK data sources and tactic metadata as reference taxonomy, not proof that collection or behavior occurred.

## Evaluation procedure

Build a scenario set from authorized, provenance-retained behavior descriptions. Two qualified reviewers independently provide exact technique IDs, evidence citations, rationale, confidence, and abstention status; adjudicate disagreements while retaining unresolved cases. Split by technique family before tuning or development. Evaluate held-out candidates with fixed-K precision/recall, exact-ID accuracy, MRR where suitable, abstention coverage/risk, and confusion/error analysis. Report family and class support. Avoid treating synthetic fixtures as research queries.

## Current limitations

The implementation has local retrieval, fusion, response checks, and improved metadata exposure. Synthetic tests validate parsing and guards only. The 64-row retrieval template remains unannotated, the 10-row pilot remains unreviewed, and no adjudicated family-disjoint test or quality result is complete. See `RETRIEVAL_ANNOTATION_PROTOCOL.md` and `RETRIEVAL_AND_GROUNDING_REVIEWER_GUIDE.md`.
