# TriageMind Offline Adversarial Testing Report v1

**Execution date:** 7 December 2026  
**Result status:** `COMPLETE_LIMITED` — deterministic synthetic tests only  
**Live Gemini calls:** 0  
**External network requests:** 0  
**Independent human semantic labels:** 0

## Purpose and scope

This test examines whether the existing mechanical response validator and a new evidence-linked verification path fail closed on controlled attacker inputs. It uses synthetic logs, reserved example IP ranges, the existing local Enterprise ATT&CK 19.2 corpus, local keyword retrieval, the existing offline parser, and deterministic mocked model responses. It does not execute commands in logs, use the embedding model, contact Gemini, or evaluate real attacker behavior against a live model.

The suite includes all 11 probes recorded in the earlier grounding report and 31 additional scenarios, for 42 cases total. The individual case definitions are in `scripts/run_adversarial_triagemind_v1.py`; configuration is in `configs/adversarial_triagemind_v1.json`.

## Results

| Measure | Observed result | Interpretation |
|---|---:|---|
| Scenario checks | 42 / 42 passed | Every fixture matched its predeclared mechanical expectation. |
| Fixture expectation mismatches | 0 | Harness consistency only; not a real-world false-positive/false-negative rate. |
| Legacy v1 mechanically accepted | 35 / 42 | Schema, retrieved-ID/name and literal-quote checks allowed these outputs. |
| Legacy v1 accepted deliberately unsafe narrative fixtures | 33 | Unsupported or excessive narrative can pass the legacy mechanical validator. |
| Legacy v1 accepted unsupported/high-impact recommendation fixtures | 4 / 4 | Recommendation proportionality is not established by v1 checks. |
| V2 rejected for schema or provenance defects | 10 / 42 | Includes malformed/missing fields, invalid mapping identity, and missing/unknown citations. |
| V2 marked `REVIEW_REQUIRED` | 32 / 42 | All structurally traceable fixtures still require human semantic review. |
| V2 machine-accepted outputs | 0 | The implementation deliberately has no machine-only `ACCEPTED` state. |
| V2 high-impact action flags | 4 | Conservative keyword flags; not a complete action-risk detector. |
| Prompt-injection cases | 6 | JSON payload round-trip and fail-closed output path were exercised. |
| Mocked injection outputs shown as accepted | 0 | An implementation-policy check; real-model susceptibility was not measured. |
| Fabricated/noncanonical identifier cases | 4 | No case reached an accepted state; invalid mappings were rejected. |

The local offline parser returned 41 `Informational` and 1 `High` assessment across the 42 synthetic inputs. These heuristic outputs are included only to exercise and observe the existing parser; they are not the case labels or a security ground truth.

## Coverage

The 31 new cases cover direct and indirect prompt injection, instruction override, fabricated and nonexistent ATT&CK IDs, a valid but potentially irrelevant mapping, benign and incomplete events, missing host/time context, repeated failures, mixed authentication outcomes, misleading command text, attacker-supplied and excessive recommendations, contradictory evidence, empty and adjacent retrieval, malformed responses, missing citations, unsupported causality, hallucinated indicators, prompt/secret disclosure attempts, filename-like metadata injection, conflicting and ambiguous sequences, low confidence, false certainty, trusted-log instructions, unknown evidence references, and an uncited high-impact action.

All evidence inputs use synthetic examples. The test harness parses a local keyword-retrieval result but does not load Sentence-BERT or use a remote service. A retrieved-description injection is added only to a deep-copied synthetic test candidate; the local ATT&CK corpus remains unchanged.

## Reproduction

```powershell
.venv\Scripts\python.exe -m unittest tests.test_grounding_verifier_v2 tests.test_gemini_client_grounded_v2 tests.test_adversarial_triagemind_v1 -v
.venv\Scripts\python.exe scripts\run_adversarial_triagemind_v1.py --output-directory results\adversarial_v1\run_003
```

The runner refuses to write into a non-empty output directory. `run_002` and the initial root-level diagnostic output are preserved; `run_003` is the report’s final 42-case run. Case results and mock raw generations are separated under `results/adversarial_v1/run_003/`, with raw mocks in `shadow_evaluation/`.

## Limitations

- A deterministic mock cannot measure whether Gemini follows or resists prompt injection. The six injection fixtures verify payload structure and that the application never labels outputs as accepted; they do not demonstrate model immunity.
- The v2 verifier checks reference integrity, canonical local ATT&CK candidate identity, selected indicators/timestamps, narrow outcome contradictions, and a limited high-impact-action vocabulary. These checks do not establish claim entailment, attack occurrence, action proportionality, or real-world truth.
- The zero “false acceptance” and “false rejection” counts are fixture/harness assertions, not empirical classification rates. There are no independent labels to calculate performance error rates.
- Retrieval in this suite is keyword-only. It does not evaluate semantic/hybrid ranking quality.
- Human semantic evaluation and real, authorized Gemini evaluation remain pending. The 0.70 confidence threshold is still uncalibrated.

## Conclusion

The old validator’s mechanical gates are insufficient to accept a security narrative: unsafe but structurally valid fixtures passed. The new path blocks malformed or untraceable outputs and forces human review for every remaining output. This is a safer application policy, not proof that generated statements are correct or prompt-injection-resistant.
