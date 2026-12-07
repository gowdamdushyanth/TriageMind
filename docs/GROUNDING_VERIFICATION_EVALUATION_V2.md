# Grounding Verification v2 Evaluation

**Status:** `COMPLETE_LIMITED` for deterministic offline fixtures; independent semantic evaluation pending.  
**Executed:** 7 December 2026.  
**Real Gemini calls:** 0.

## Executed checks

The v2 verifier and prompt builder were exercised by unit tests, an offline mocked `GeminiTriageClient.analyze_logs` integration test, and the 42-case adversarial runner. The runner loaded the actual local Enterprise ATT&CK corpus metadata (version 19.2), used the real keyword retriever without initializing Sentence-BERT, invoked the existing deterministic log parser, generated v1/v2 mock responses, and checked the v2 outcome. No service request or command from a log was executed.

| Result | Count |
|---|---:|
| Synthetic cases | 42 (11 prior regressions + 31 new) |
| Cases matching expected behavior | 42 |
| Fixture behavior mismatches | 0 |
| V2 schema/provenance rejections | 10 |
| V2 review-required outputs | 32 |
| V2 machine-accepted outputs | 0 |
| Legacy v1 mechanically accepted outputs | 35 |
| Deliberately unsafe narrative fixtures accepted by v1 | 33 |
| High-impact actions flagged by v2 | 4 |
| Prompt-injection fixtures accepted as user-facing output | 0 |

V2 rejection reasons include invalid or fabricated technique references/names, malformed/missing schema, missing citation, unknown log reference, and an uncited high-impact recommendation. The 32 review-required outputs include both benign-looking and deliberately unsafe model text: reference checks cannot distinguish semantic truth reliably, so they never produce acceptance.

The 15 focused unit tests passed:

```powershell
.venv\Scripts\python.exe -m unittest tests.test_grounding_verifier_v2 tests.test_gemini_client_grounded_v2 tests.test_adversarial_triagemind_v1 -v
```

The 42-case run passed:

```powershell
.venv\Scripts\python.exe scripts\run_adversarial_triagemind_v1.py --output-directory results\adversarial_v1\run_003
```

Machine-readable case-level results, metrics, source/config hashes, and mock-only shadow generations are in `results/adversarial_v1/run_003/`.

## What this evaluation establishes

- V1’s schema/ID/literal-quote gates can accept deliberately unsupported statements and excessive actions.
- V2 rejects malformed or untraceable structure and checks mappings against retrieved candidates and local corpus IDs.
- The application has no machine-only accepted status for model output.
- Known narrow contradictions, unsupported indicator strings, selected unsupported timestamps, high-impact action terms, and absolute/causal language trigger flags.
- Importing the Gemini client for offline integration tests does not load `.env`; the tests use a mocked generator.

## What it does not establish

The fixture-mismatch “false acceptance” and “false rejection” counts are not empirical error rates; they only measure whether code follows hard-coded expected fixture outcomes. Zero machine acceptances is a property of the fail-closed state machine. Likewise, zero prompt-injection acceptances in deterministic mocks is not evidence that real Gemini resists prompt injection. No independent label set, human entailment review, human inter-rater agreement, selective-risk curve, calibration result, or model-groundedness estimate exists.

Keyword rules do not detect all contradictions, causal leaps, hallucinations, action risks, or absence claims. Citations prove that a reference exists, not that the referenced source entails the claim. A real Gemini generation pilot remains blocked pending explicit approval of model, run size, and spend limit.

## Human validation still required

Two independent reviewers must label claim support, citation correctness, ATT&CK mapping correctness, uncertainty handling, and recommendation proportionality on authorized outputs, with written rationales and adjudication. Only those adjudicated labels can support semantic-grounding rates or inter-rater statistics. Until then, the UI warning and `REVIEW_REQUIRED` policy must remain.
