# TriageMind Application Interface Contract v1

## Purpose

The application has two distinct analysis paths. They share an analyst-facing interface but do not share the same unit of analysis, target label, or evidence semantics.

## Network-flow classification path

**Input:** one or more network-flow rows with the frozen UNSW-NB15 predictor schema.  
**Input contract:** the 42 predictor fields; identifier `id` and targets `label`/`attack_cat` are excluded from predictors.  
**Processing:** frozen preprocessing and the saved network classifier.  
**Output:** network attack-category prediction and model scores for the flow record.  
**Interpretation:** a dataset flow-classification result; not a security incident, alert, four-level severity, or verified ATT&CK mapping.

The flow page may offer ATT&CK contextual candidates, but those candidates must be labelled as contextual mappings and cannot be presented as ground truth for a flow or incident.

## Incident/log analysis path

**Input:** analyst-supplied incident title, category, log source, and raw log text.  
**Local processing:** parser and IOC extraction; local ATT&CK retrieval over the local Enterprise corpus.  
**Generation:** Gemini is an optional external service call, only after user selection and the separate API approval gate. Offline tests substitute deterministic mocks.  
**Evidence contract:** source log lines receive request-local references (`LOG-L000001` etc.); retrieved ATT&CK entries receive candidate references (`ATTACK-CAND-001` etc.). The response must cite source references; mappings must cite both a retrieved candidate and source log evidence.  
**Verification:** malformed/untraceable responses are rejected. Structurally traceable generated responses remain `REVIEW_REQUIRED`; the code does not establish semantic entailment.  
**Output:** triage report, cited model statements, ATT&CK candidate mappings, analyst actions, explicit limitations and review status.  
**Persistence:** existing SQLite `incidents` table and text/JSON fields; no schema migration is introduced by the v2 grounding change.

## Safety and separation constraints

- Flow class probabilities, retrieval rank scores, model-reported mapping confidence, generated confidence, operational risk heuristics, and human-assessed severity are separate quantities.
- No flow label is converted to operational incident severity.
- Retrieved ATT&CK content provides technique knowledge; it does not show that the behavior occurred.
- Log text and retrieved text are untrusted data; commands contained in them are never executed.
- Selected high-impact recommendation wording requires human approval; TriageMind does not perform the action.
- Model output is not auto-accepted. The display and saved-report views mark AI output for review.
- Production SQLite is excluded from automated tests; temporary databases are used.
- No live Gemini call is part of the offline journey.

## Verification evidence

The network-flow page has a prior offline Streamlit check in `results/pipeline_e2e_v3/`. The incident path is exercised with a mocked Gemini response, real local keyword retrieval, the v2 verifier, Streamlit display, and temporary SQLite in `results/pipeline_e2e_v4/`. Neither journey establishes live Gemini quality or independent human correctness.

## Master execution integration update (2026-12-07)

The network-flow page checks retrieved ATT&CK identifiers against the loaded local corpus before display and withholds invalid identifiers. A corpus-valid identifier is still labelled a contextual candidate; candidate relevance is explicitly unverified, and similarity is not proof that a technique occurred.

The page-scoped journey at results/pipeline_e2e_v5/run_001/ verified the saved 42-feature classifier, formatter, local keyword retrieval, candidate-ID membership checks, and analyst-facing caveat using one official UNSW-NB15 test flow. The identifier and target columns were present in the uploaded row and excluded from inference. This is application-path evidence, not model-quality or ATT&CK relevance validation.

## Master execution integration update (2026-12-07)

The network-flow page now checks retrieved ATT&CK identifiers against the loaded local corpus before display and withholds invalid identifiers. A corpus-valid ID remains a contextual candidate; candidate relevance is unverified and similarity is not proof that the technique occurred.

The page-scoped journey at results/pipeline_e2e_v5/run_001/ verified the saved 42-feature classifier, formatter, local keyword retrieval, candidate-ID membership checks, and analyst-facing caveat using one official UNSW-NB15 test flow. The identifier and target columns were present in the input and excluded from inference. This is application-path evidence, not model-quality or ATT&CK relevance validation.
