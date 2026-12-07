# Grounding and Verification Design v2

**Status:** implemented with offline mocked integration tests; human semantic validation pending.  
**Live Gemini calls:** 0.  
**Controlling rule:** a mechanical check must never be described as semantic verification.

## Architecture

### 1. Prompt and evidence inputs

`src/ai/prompt_builder_v2.py` builds a versioned prompt with all supplied title/category/source metadata, non-empty log lines, and retrieved ATT&CK candidates serialized together as a JSON `UNTRUSTED_INPUT` payload. Log lines receive stable request-local references such as `LOG-L000001`; retrieved candidates receive `ATTACK-CAND-001`. The static instructions say that logs, metadata, filenames, and retrieved descriptions are data rather than instructions, prohibit command execution, and explicitly reject absence-of-evidence reasoning.

JSON serialization removes delimiter ambiguity for syntax-level parsing. It cannot guarantee that a generative model will ignore hostile text. This remains a defense-in-depth prompt design, not a prompt-injection proof.

The real Gemini client now requests the v2 response structure. Importing `src.ai.gemini_client` no longer loads `.env`; credential loading remains inside online-client construction. Offline tests use mocked generation and do not instantiate the online client.

### 2. Response and attribution schema

The v2 response separates:

- `summary_claims` — claims about the supplied event, each with log evidence references;
- `observed_facts` — model-described observations, each with log references;
- `hypotheses` — interpretations with explicit uncertainty and log references;
- `mitre_mappings` — a retrieved-candidate reference plus local ATT&CK ID/name and log references;
- `recommended_actions` — each linked to log evidence;
- `limitations` — explicit uncertainties and boundaries.

The application renders source references beside summaries, facts, hypotheses, actions, and mappings. Raw logs remain in their existing report field. ATT&CK candidate descriptions are retrieved knowledge, not evidence that the behavior occurred.

### 3. Fail-closed mechanical verifier

`src/ai/grounding_verifier_v2.py` has two outcomes:

- `REJECTED`: malformed schema, invalid values, noncanonical or unretrieved technique mapping, or missing/unknown log references.
- `REVIEW_REQUIRED`: structure and traceable references pass the deterministic gates. This is **not** a semantic approval.

There is deliberately no machine-only `ACCEPTED` result. Every successful model output retains `semantic_entailment_verified=false`, `user_facing_accepted=false`, and review flags for semantic support, model severity, and confidence calibration.

Additional deterministic flags cover narrow explicit outcome conflicts, unreferenced IP/hash/domain/date/time values in claims, absence claims, causal or absolute-certainty language, low mapping confidence, and selected high-impact action verbs. These regex checks are intentionally limited and can miss paraphrases or produce false positives. A flag only escalates review; it does not prove a claim is false.

ATT&CK identifiers are required to match a candidate reference and canonical local ID/name. Mapping membership proves provenance only. A relevant behavior-to-technique mapping still requires human review.

### 4. Recommendations and UI behavior

The New Incident view displays an explicit red `REVIEW REQUIRED` message for non-demo AI output. Meeting the existing provisional 0.70 model-confidence threshold does not clear semantic review. Selected consequential action verbs trigger an additional human-approval notice; TriageMind does not execute these actions. Saved non-demo reports receive a warning when viewed later. Verification status and source references are stored in existing report text fields; no production database migration was made.

This action detector is a conservative keyword screen, not a complete assessment of action impact. The reviewer must still judge each recommendation in context.

### 5. Shadow outputs

When the user explicitly opts to archive an AI run, `archive_shadow_generation_trace` stores the raw response, prompt, source logs, retrieved passages, and verification verdict separately under `data/grounding/shadow_evaluation_v2/`. The directory is excluded from version control. The trace is marked `shadow_only=true` and `user_facing_accepted=false`. Without explicit opt-in, raw model output is not archived. Synthetic adversarial mock generations are kept in the separate `results/adversarial_v1/run_003/shadow_evaluation/` output.

## Requirement traceability

| Requirement | Implementation | Status / boundary |
|---|---|---|
| Local and retrieved ATT&CK identifier verification | Candidate ref + ID/name match; client supplies local-corpus IDs | Mechanical gate implemented; relevance still human-reviewed |
| Citation traceability | Request-local log-line IDs on claims and actions | Implemented; pointer existence does not establish entailment |
| Separate facts, retrieval, interpretation, hypotheses, actions | Distinct v2 schema fields; mapping candidate ref | Implemented |
| Contradiction escalation | Narrow blocked/successful and failed/allowed lexical pairs | Implemented as limited flag only |
| Recommendation proportionality | Citation requirement, action flags, high-impact UI warning | Partial; semantic proportionality requires human review |
| Abstention | Malformed/provenance defects reject; valid model output always requires review | Implemented as conservative workflow policy, not calibrated selective prediction |
| Untrusted prompt content | JSON-encoded data payload and explicit untrusted-data instructions | Implemented; not a guarantee against model prompt injection |
| Missing evidence handling | Explicit prompt rule plus flags for selected absolute absence claims | Partial; absence paraphrases need human review |
| Raw output separation | Opt-in, separate ignored shadow trace; never accepted in application | Implemented |
| Human semantic assessment | No independent annotation has been provided | Pending |

## Compatibility and preservation

The existing v1 `parse_and_validate_response` remains intact for historical tests and artifacts. New Gemini calls use the v2 client path. Existing results, old reviewer data, datasets, trained models, SQLite contents, and official evaluation metrics were not changed. The existing response lists carry rendered source references without changing the SQLite schema.

## Known limits and next requirement

No NLI model was added or downloaded. A local model would require a separate suitability and human-labelled evaluation before being treated as a semantic verifier. The deterministic verifier cannot prove that a statement follows from a cited line. The next valid semantic claim is only possible after independent human reviewers assess real, authorized, blinded claims and citations and adjudicate disagreements. Until then, all AI-generated outputs stay `REVIEW_REQUIRED`.
