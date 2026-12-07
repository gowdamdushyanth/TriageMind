# Retrieval and generation grounding methodology

**Status checked: 2026-12-05.** TriageMind contains local MITRE ATT&CK retrieval and Gemini integration. The presence of code or an exact source-ID check does not establish semantic grounding quality.

## Evidence flow

1. Keep incoming incident text and derived indicators tied to their original record and timestamps.
2. Retrieve candidate ATT&CK knowledge from the local STIX corpus with the existing lexical/semantic fusion. Retain technique ID, name, description, tactic metadata, data-source metadata, canonical URL, corpus version, and retrieval scores.
3. Treat ATT&CK taxonomy as a candidate reference only. A tactic or technique name is not evidence the behavior occurred. Return multiple candidates or abstain if evidence does not distinguish a technique.
4. If Gemini is explicitly enabled, pass retrieved source references and incident evidence as separate context. Require generated claims and technique mappings to cite supplied IDs; identify facts, interpretations, and model-generated text separately.
5. Record model/deployment, prompt version, retrieval candidates/scores, source IDs, timestamp, outcome, and error/abstention metadata. Never log API secrets.

## Offline controls and evaluation

Development and automated tests use synthetic fixtures or mocked clients; no live Gemini call is required. Existing response validation checks schema, severity enum, IDs, names, literal quote-to-source matching, retries, and local output archiving. These checks cannot prove entailment, completeness, or truth.

For a research evaluation, create independent behavior scenarios, have qualified reviewers label exact technique IDs and evidence support, and split development/test by technique family before choosing retrieval settings. For generated reports, annotate atomic claims for support, contradiction, citation correctness, unsupported inference, uncertainty, and abstention. Lock adjudicated labels and evaluate on held-out cases. Report retrieval metrics (for example precision/recall at fixed K and MRR where appropriate) separately from claim-grounding metrics. Do not pool ATT&CK retrieval and severity outcomes.

## Current status and limitations

Local STIX tactic phases, data sources, URLs, and version are now exposed with candidates; tactic metadata is explicitly described to Gemini as taxonomy rather than observed behavior. Existing ranking text/scores were not changed by this metadata addition. There is no completed adjudicated query set, held-out mapping score, human claim-grounding set, or live Gemini performance result. No Gemini API request was made in the current phase. `RETRIEVAL_ANNOTATION_PROTOCOL.md` and `GROUNDING_ANNOTATION_PROTOCOL.md` define the next human work.
