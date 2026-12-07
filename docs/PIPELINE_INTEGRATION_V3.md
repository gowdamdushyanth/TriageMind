# TriageMind Pipeline Integration and Offline E2E Report v3

**Scope:** Stage 9 integration impact review, offline execution and database integrity checks. The approved synopsis remains unchanged. No application source, dependency, dataset, trained model, official result or production database was modified.

## Integration impact assessment

| Component | Current input/output contract | Observed integration status | Compatibility / risk |
|---|---|---|---|
| Network-flow classifier | CSV with the fitted 42 UNSW predictors → saved preprocessing pipeline + Random Forest → attack-category prediction and uncalibrated model score | Implemented as a separate Streamlit page; exercised end-to-end for one official-test row | It predicts UNSW attack categories, not alert severity. The score must not be routed to operational risk as if it were a severity probability. |
| Flow context formatter | One structured flow row + fitted feature names + classifier output → text retaining field names and values | Existing function/page path; not passed into the incident Gemini pipeline during this UI run | No approved, evaluated transformation contract connects flow rows to incident evidence or alert-level severity. |
| MITRE ATT&CK local retrieval | Query text → keyword, semantic, weighted hybrid or RRF ranked technique candidates from local corpus | Keyword path exercised on the local Enterprise ATT&CK v19.2 corpus; semantic encoder path was not loaded or tested in this offline run | A real keyword query returned top candidates that were not clearly supported by the example PowerShell command. Relevance is unadjudicated; ranking scores are not confidence. A3 remains blocked. |
| Gemini request / RAG path | Title, category, source and logs → retrieved passages → bounded prompt → model response | Actual `GeminiTriageClient.analyze_logs` method was compiled from its AST and run with local retrieval plus mock responses | The module is deliberately not imported because it calls `load_dotenv` at import. No `.env` was loaded and no Google client/API request was made. Mock behavior does not establish live Gemini quality. |
| Identifier and literal-quote checks | JSON response + retrieved candidate map + raw logs → schema validation and mapping membership checks | Actual parser/method gates exercised with mock fixtures | Exact ID/name membership and substring presence are mechanical checks. They do not prove that the quote entails the claim or supports the severity/recommendation. Synthetic tests confirmed unsupported claims can pass. |
| Claim grounding | Natural-language claim/action + cited evidence → semantic support decision | Not implemented or independently validated | No entailment classifier or human-labeled grounding evaluation is established. A literal quote is not semantic grounding. |
| Confidence abstention | Model-reported mapping confidence + threshold 0.70 → review required / eligible | UI/unit path exists; synthetic 0.20/0.69/0.70/0.95 decisions behaved as coded | Threshold is provisional and confidence is model-reported, uncalibrated, not severity. No selective accuracy/coverage or operating threshold was evaluated on independent labels. |
| Risk/severity | Incident log text plus model severity/category/confidence → heuristic risk components/band | Existing separate UI risk panel; offline UI path ran without an exception | Keyword heuristics/weights are not an independently validated four-level risk model. The Gemini response schema allows `Informational` in addition to Low/Medium/High/Critical, so it does not itself enforce the synopsis's four-band severity target. |
| Incident persistence | `TriageReport` → SQLite `incidents` table | Existing manager persists the offline UI report into a temporary test database in the E2E check | No schema change was needed. Production database writes were zero. Production SQLite integrity check passed in immutable read-only mode. |

## Impact assessment conclusion

The flow-classifier, risk, retrieval/RAG and incident-storage paths have different inputs and target meanings. There is no verified transformation that turns an UNSW flow's attack-category prediction into evidence for incident severity. Directly joining the classifier score to a four-level severity label would change the target meaning and risk scientific leakage. For this reason **no application code was changed**. The current prototype should continue to present the flow classifier as a separate research demonstration until a defensible contract, evidence provenance and validation set exist.

No database change is required for these checks. Existing SQLite schema and incident history were preserved.

## Checks actually run

| Check | Result | Evidence |
|---|---|---|
| Existing unittest suite | PASS — 104 tests | `results/pipeline_e2e_v3/unittest_output.txt`; command: `\.venv\Scripts\python.exe -m unittest discover -s tests -v` |
| Streamlit startup | PASS | `results/pipeline_e2e_v3/offline_streamlit_flow_results.json` |
| Network-flow UI path | PASS — one 42-predictor CSV row accepted and classified | Same JSON artifact; ID and target columns excluded. This is a UI smoke case, not a model-performance evaluation. |
| New Incident offline UI flow | PASS — synthetic log submitted, local analysis completed, one report saved | `results/pipeline_e2e_v3/offline_incident_ui_results.json`; persistence used a temporary database which was integrity-checked and removed. |
| Gemini/RAG application method | PASS for offline plumbing only | `results/gemini_offline_v3/offline_integration_results.json`; local keyword retrieval, real prompt body, mock model request/response and validator exercised; live API calls: 0. |
| Semantic grounding | NOT VALIDATED | `results/grounding_abstention_v3/synthetic_grounding_abstention_results.json`; synthetic fixtures expose acceptance gaps. |
| Production SQLite integrity | PASS | `PRAGMA integrity_check` returned `ok` with `mode=ro&immutable=1`; only `incidents` table enumerated; modified: false. |
| Gemini/API calls | NONE | `.env` loading was replaced by a no-op before Streamlit app imports. No Google client was constructed. |

Streamlit emitted a harmless bare-mode script context warning and deprecation notices about `use_container_width`; both UI checks still passed. These warnings do not indicate application functionality or data-integrity failure.

## What was not demonstrated

- No complete combined UI journey from security log through live Gemini generation, semantic grounding, risk/severity validation, abstention decision and saved production incident.
- No live Gemini latency, quality or paid API behavior.
- No semantic Sentence-BERT retrieval run in this offline check; the synthetic request used local keyword retrieval.
- No independent evidence that retrieved ATT&CK candidates are relevant to a case.
- No independent human evaluation of generated claims, citations or recommendations.
- No severity validation, severity calibration, or severity-model performance result.
- No production database write, migration or schema modification.

## Controlled follow-up before any app-source modification

1. Human-adjudicate a source-family-disjoint retrieval query set and complete A3 on frozen development/test partitions.
2. Define a typed, provenance-preserving contract for log evidence, retrieved passages, claims, citations, confidence and abstention; keep network-flow classes separate from severity.
3. Determine how semantic entailment and proportionality will be validated; exact-quote checks alone are insufficient.
4. Define and validate the four-level severity output separately from the existing five-value Gemini schema and provisional heuristic risk panel.
5. Prepare paired, authorized, blinded generations and independent claim/action/citation annotations before A4/A5.
6. Only then decide whether controlled app-source or schema changes are justified; require regression tests and temporary-database integration tests before release.
