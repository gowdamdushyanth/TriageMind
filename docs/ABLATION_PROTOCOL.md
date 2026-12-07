# A1–A5 Ablation Protocol

The machine-readable matrix is `configs/ablation_matrix.json`. This is a preregistered configuration plan, not a completed experiment.

## Why the arms use task-specific tracks

The current application has a structured-flow path (`app/views/network_flow_view.py`) that predicts UNSW attack categories and retrieves candidate techniques from a feature-preserving text representation. Its incident-log path (`app/views/new_incident_view.py`, `src/ai/gemini_client.py`) locally extracts IOCs, retrieves ATT&CK descriptions, and optionally asks Gemini to generate a report. The two paths do not currently form one end-to-end model. Therefore A1 is reported as separate flow-classification/retrieval and log-generation results. A2 classification numbers, A3 retrieval numbers, and A4/A5 generation numbers must not be collapsed into a single score.

## Arm definitions

| Arm | Configuration | Question answered | Comparable outcomes |
|---|---|---|---|
| A1 | Full currently supported flow path and full incident-log RAG path, with development-selected retrieval alpha, local identifier/corpus check and log-quote gate | What does the full supported prototype do on each task? | Attack-category metrics; retrieval metrics; claim/action grounding metrics, reported separately |
| A2 | Same UNSW Random Forest and official flow split; no retrieval or generation | What classification performance is provided by ML alone? | Direct paired comparison with A1 flow-classification results |
| A3 | ATT&CK retrieval only, no classifier or Gemini generation, on adjudicated behavior queries | How well do retrieval methods rank reviewed techniques without an LLM? | Precision/Recall/Hit@k and MRR by method |
| A4 | Same log inputs and Gemini configuration as A1, but keyword-only retrieval; keep verifier enabled | What changes when semantic retrieval is removed? | Paired retrieval/grounding outcomes on identical incident inputs |
| A5 | Same raw RAG generations as A1, measured before the identifier/quote verifier in an offline shadow comparison | What does the post-generation verifier change? | Paired identifier/citation/claim/action outcomes before and after verification |

The A5 raw output is an evaluation artifact only. It must not be presented as accepted guidance or used to initiate an action. The user must approve any Gemini API run and provide authorized logs. Existing application reports do not preserve full raw JSON and retrieved passages; future generation runs need the controlled run archive described in `GROUNDING_ANNOTATION_PROTOCOL.md` before A4/A5 can be reproduced.

## Shared data and procedure

- **Flow classification:** keep the official UNSW-NB15 train/test split fixed and locked. Do not retune on test. The existing five-fold vector-grouped evaluation is a separate robustness analysis, not a substitute for the official benchmark.
- **Retrieval:** use the 64-slot template and require at least 50 eligible adjudicated scenarios. Assign scenario families before freezing development/test; no related family may cross the split. Choose alpha on development MRR only.
- **Generation:** use identical authorized incident inputs and frozen prompt/model/retrieval settings across variants. Split by input/source family before generation. Annotate each variant independently and adjudicate.
- **Randomness:** record seed 42 for sklearn and any deterministic sampling. Embedding model and corpus are pinned by version/hash. Gemini does not currently set a generation seed or temperature, so model/version and each run's exact configuration and timestamp must be archived.
- **No test-driven selection:** choose features, alpha, prompt, and abstention/verification thresholds using development/validation only. Evaluate the locked test configuration once.

## Executable readiness runner and current run

`scripts/run_ablation_study.py` loads `configs/ablation_runner_v1.json`, validates that the matrix defines exactly A1–A5, checks the shared UNSW task contract and identical A1/A2 classifier configuration, and refuses a non-empty output directory. It records a manifest and per-arm readiness files without aggregating metrics across tasks. The runner never calls Gemini.

The first run is isolated in `results/ablation_framework_v1/`. A saved-model inference component ran once on the locked 82,332-row official UNSW test file. Its metrics were accuracy 0.6781, balanced accuracy 0.6002, macro precision 0.4922, macro recall 0.6002, macro-F1 0.4765 and weighted-F1 0.7318. A1 and A2 flow-classifier component predictions are identical by design because the current flow retrieval path does not change the classifier output. This does not estimate retrieval contribution, and is not a full A1/A2 ablation. The official test's exact-feature overlap/label-conflict caveat remains applicable; official baseline artifacts were not replaced.

The runner marks A3 blocked because there are zero eligible adjudicated queries (50 required). A4 and A5 are blocked because paired generation archives and human annotations are absent and Gemini calls are disabled. A1's incident-log/RAG track is also not evaluated. Thus the matrix is now executable where valid, but the full A1–A5 study remains incomplete. The five arms still must be reported by native task, never with a single aggregate score.


## Master implementation status update (2026-12-05)

The fresh four-model comparison is a separate ML experiment, not a completed A1-A5 ablation. Existing A1/A2 classifier-only component outputs remain identical because both arms use the same saved classifier; retrieval and RAG effects are not estimated. A3 still needs at least 50 adjudicated family-disjoint queries. A4/A5 need authorized paired Gemini generations, archived raw/retrieved evidence, independent annotations and adjudication. See `MASTER_IMPLEMENTATION_COMPLETION_REPORT.md` for current run artifacts and status.
