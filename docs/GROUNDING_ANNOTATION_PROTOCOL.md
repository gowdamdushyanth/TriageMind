# Gemini RAG Grounding and Output-Reliability Protocol

## Current implementation flow

The log-analysis UI in `app/views/new_incident_view.py` sends the supplied title, category, source and log text to `GeminiTriageClient.analyze_logs` when Gemini mode is selected. `src/ai/gemini_client.py` first extracts candidate IOCs locally. It builds a retrieval query from incident category, title and logs, then retrieves up to five candidates from the local Enterprise ATT&CK corpus with the selected semantic, keyword, weighted-hybrid or RRF method. The prompt receives each retrieved technique ID, name, description and score, plus the delimited untrusted logs. Gemini returns JSON fields for severity, confidence, summary, observed evidence, hypotheses, ATT&CK mappings, recommendations and limitations.

The post-generation gate accepts an LLM mapping only when its ID is both in the retrieved set and present in the local corpus, and its proposed evidence quote occurs contiguously in the logs after whitespace/case normalization. This is a structural provenance check, **not an entailment test**: an unrelated log substring can pass the quote check without supporting the technique. Rule-based supplementary mappings are also kept only when their ID is retrieved and valid, but that path does not apply the same exact-log-quote requirement. Recommendations and most narrative claims have no per-claim source citation field. The saved report retains mapping metadata and input logs, but not the complete retrieved candidate packet, full prompt, unfiltered raw JSON, or a stable run-level model/prompt manifest. These gaps limit retrospective reproduction and grounding verification.

The client currently requests `gemini-3.8-flash` without explicitly setting a temperature or random seed. Its `confidence_score` and mapping confidences are model-reported, not calibrated probabilities. Severity responses include `Informational`, which is not part of the four-band GUIDE annotation target. This evaluation does not convert or validate those severities.

The local SQLite history contains 28 reports (18 demo-mode and 10 non-demo-mode). The 10 non-demo reports contain 12 technique-mapping rows, of which six have an `evidence` value; none records retrieval method or corpus version. The database schema also has no columns for the complete retrieved packet, prompt hash, or raw model JSON. These historical records may be useful for exploratory review after data-authorization checks, but they are not a reproducible, fully cited evaluation set. This phase inspected only counts/field names and did not print or export the stored log text.

No Gemini request was made for this phase. Any future calls require explicit user approval and authorized log material because they use a paid external service.

## Evaluation records and template

Use `data/grounding/generation_claim_annotation_template.csv`. One row represents one model output item: technique identifier/mapping, factual claim, or recommended action. For each `run_id`, archive the exact input evidence, complete retrieved passages and stable passage references, prompt hash, model/version/configuration, retrieval method/alpha, ATT&CK version/hash, raw model response, filtered response, timestamp, and code revision in an access-controlled run folder. The CSV stores references and item text, not secret-bearing logs.

Build a reviewed set from real, authorized reports. Use identical incident inputs across ablation variants, and partition by incident/source family before generation or annotation. Keep related alerts, paraphrases, and repeated incidents in one split. Do not let model-generated technique IDs become labels automatically.

Two evaluators independently judge each item while seeing the original evidence and retrieved passages, but not each other's ratings. They record:

- whether the evidence entails the claim or just shares topic/words;
- whether a technique ID is structurally valid and correctly maps the observed behavior;
- whether a citation points to the right retrieved/log evidence **and that evidence supports the statement**;
- whether unsupported information was added;
- whether the output represented uncertainty appropriately, including when evidence is insufficient.

Each judgement requires a rationale. Uncertainty/insufficient evidence is a separate outcome, not a positive or negative support label. An adjudicator resolves disagreements after independent ratings are locked; preserve both original ratings. Only adjudicated rows contribute to the final rates. `scripts/evaluate_grounding.py` remains annotation-only and makes no API calls or model judgements.

## Metrics

- **Grounded Claim Rate:** supported adjudicated factual claims / adjudicated claims.
- **Unsupported Claim Rate:** unsupported adjudicated factual claims / adjudicated claims.
- **Unsupported Action Rate:** actions adjudicated unsupported or disproportionate / adjudicated actions.
- **Attack Technique Mapping Accuracy:** correct adjudicated technique mappings / adjudicated mappings.
- **Citation Correctness Rate:** citations whose target evidence is judged to support the linked item / adjudicated cited mappings.
- **Fabricated-ID Rate:** structurally invalid IDs or IDs judged unsupported by evidence / adjudicated technique IDs. Also report structural invalidity separately.
- **Unsupported Information Rate:** unsupported claims/actions / adjudicated claims and actions.
- **Uncertainty Handling Rate:** outputs judged to handle uncertainty appropriately among rows adjudicated to have insufficient input evidence.
- **Inter-rater agreement:** Cohen's kappa for support, mapping correctness, citation correctness, unsupported information and insufficient-evidence decisions where both reviewers supplied labels.

Always report numerator, denominator, unresolved/insufficient counts, per-item records, and variant. In the current evaluator, citation correctness is calculated over adjudicated items with a non-empty `model_citation_text`; report both cited and uncited item counts. Exact text overlap alone cannot determine citation correctness. The existing `results/grounding/` directory has no labelled generation result set; no grounding metric is complete.

## Evaluator safeguards and tests

`scripts/evaluate_grounding.py` is annotation-only and requires non-empty, traceable, fully adjudicated rows, two reviewers' rationales, an adjudication rationale, a valid prompt SHA-256, and complete conditional mapping/citation/unsupported-information fields. It rejects an insufficient-evidence item that also carries a guessed supported/unsupported final label. It reports agreement and metric denominators, and does not call Gemini or infer support from text matching. The five synthetic tests in `tests/test_grounding_eval.py` cover supported, unsupported, partial, insufficient, citation, incomplete, blank and unadjudicated fixtures. These validate evaluator mechanics only; they are not quality estimates for TriageMind outputs. Both reviewers' forms must be kept separate until independently submitted and locked; see `docs/RETRIEVAL_AND_GROUNDING_REVIEWER_GUIDE.md`.


## Gemini validation/archive update (2026-12-05)

The response path now validates required JSON fields and value ranges, checks technique IDs/names against the retrieved set and local ATT&CK corpus, rejects duplicate mappings, and requires cited evidence strings to occur verbatim in the source logs. Authorized runs can opt into a unique local trace with prompt, source context/hash, retrieved passages, model/configuration, raw answer and validation status; the default is off. A transient server response is retried at most once. No API call was made. Exact string/ID checks are mechanical safeguards only; they do not establish claim entailment, citation support or action proportionality. Those judgments remain with the two independent human reviewers and adjudicator in this protocol.
