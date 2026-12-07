# Testing and validation report

**Run date: 2026-12-05.** This records software checks performed during the current implementation phase. Automated test success is not scientific validation of model quality or human annotation.

## Results

| Check | Result | Scope and limits |
|---|---:|---|
| Full unit suite: `python -m unittest discover -s tests -v` | **104 passed, 0 failed** | Synthetic/unit tests cover data adapters, source-label separation, evidence filtering, severity rules and evaluator, calibration/abstention calculations, ATT&CK parsing/retrieval, Gemini response validation, the synopsis alert-anchor builder, adjudication-template workflow state, and existing app helpers. Two sklearn warnings arise from intentional edge-case test fixtures. |
| Streamlit AppTest | **7 of 7 view functions rendered without exceptions** | Used a temporary SQLite database. No real browser workflow, external service, production deployment, or user-record mutation was exercised. |
| Severity pack v2 integrity | **PASS** | 100 cases; reviewer case sets and evidence context match; row orders differ; 1,469 normalized evidence items; all referenced evidence IDs exist; reviewer decision/rating/rationale fields blank; adjudication results blank with initial status `PENDING`; all manifest sizes and SHA-256 values match. Maximum CSV cell lengths are 3,696 (reviewer/adjudication) and 3,658 (evidence table), below the enforced 30,000-character ceiling. |
| Synopsis GUIDE alert-review pack integrity | **PASS** | 400 selected alert anchors from 400 incidents; 565 parent-context alerts (42 multi-alert incidents); 1,200 evidence items; matching reviewer context and case sets, independent row order, all response fields blank, hashes and private-key manifest verified. Maximum CSV cells are 699 characters in reviewer/adjudication files and 346 in the evidence table. Running the evaluator on the blank pair accepts the forms and reports zero complete severity pairs. |
| Archive movement manifest | **PASS** | 105 files / 1,497,224 bytes verified against pre-move SHA-256 and size entries. |
| Project database | **Read-only integrity check passed** | The existing SQLite database was inspected with no user-record content printed or changed. |
| Live Gemini/API tests | **Not run** | No paid call or live generation was made. |
| Human severity/ATT&CK/grounding validation | **Not run** | Reviewer materials are blank; no human metrics or adjudicated target labels exist. |

## Interpretation

The suite establishes expected behavior for the tested code paths and synthetic edge cases. It does not validate representativeness of the selected datasets, correctness of severity decisions, performance on unseen organizations/datasets, retrieval relevance, semantic entailment, or Gemini output quality. The two sklearn warnings are from tests exercising degenerate/single-class selective metrics and did not fail the suite.

The current v2 severity pack is distributable as a spreadsheet-oriented blank review set; the retained v1 pack is not, because its longest serialized evidence cell is 66,119 characters. Pack SHA-256 values and source provenance are in `data/risk_assessment/severity_review_v2/manifest.json`.

## Reproduction

Run the test suite from the repository root:

```powershell
python -m unittest discover -s tests -v
```

The project virtual environment is available at `.venv`; if desired, use `\.venv\Scripts\python.exe` in place of `python`. For the app, use `streamlit run app/app.py` from the project root. The seven-view AppTest was a smoke check with a temporary database, not a substitute for manual browser testing.

The human-review evaluator must be run only after both independent files are returned and locked. It refuses non-empty output directories and validates evidence IDs; see `REVIEWER_ANNOTATION_GUIDE.md` and `ADJUDICATION_PROTOCOL.md`.
