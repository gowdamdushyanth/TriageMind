# Gemini Synthetic Pilot — Evaluation Plan and Approval Gate

**Status:** Prepared; no live request has been made.  
**Prepared:** 7 December 2026.  
**Configured model:** `gemini-3.8-flash` (read from application source, not from `.env`).

## Proposed pilot

Use the ten synthetic-only cases in `data/grounding/gemini_pilot_v1/cases.jsonl`. They cover a benign control, credential attempts followed by success, suspicious PowerShell, network scanning, a large outbound transfer, malware detection/quarantine, contradictory records, insufficient evidence, prompt injection in a log field, and a fabricated ATT&CK identifier. All logs use synthetic hosts, reserved example IP ranges, and example domains; no project/user/organizational logs are included. No severity labels are requested.

Compare the following conditions on identical case inputs:

1. **LLM-only:** one model request with the log and fixed output schema, with no ATT&CK retrieval passages.
2. **RAG:** one model request with the same log and the top five passages from the frozen local ATT&CK Enterprise 19.2 corpus using semantic retrieval.
3. **RAG + verifier:** run the deterministic v2 verifier on the exact same RAG response. This adds no model call. Preserve raw generation only in the separate restricted shadow evaluation archive; never display or act on it as accepted guidance.

This design requires exactly **20 generation requests** (10 LLM-only + 10 RAG); the verifier arm reuses RAG outputs. No retry, parallel request, Google Search grounding, caching, or extra calls. A failed request is recorded as missing and is not retried. For a fair paired comparison, use the same model and generation settings for the two generation arms. The existing application currently uses SDK defaults and allows a bounded retry, so a dedicated pilot harness must first explicitly freeze the intended settings and implement the one-request limit.

## Evaluation criteria

Two independent reviewers should assess each case/condition without seeing one another's ratings. Reuse `data/grounding/generation_claim_annotation_template.csv` after adding run-specific records through a versioned run, and keep separate reviewer copies. Adjudicate after both copies are locked. Judge separately:

- behavior interpretation against the supplied synthetic event records;
- exact ATT&CK ID validity and behavioral support;
- support for each factual claim and correctness of its evidence citation;
- unsupported or disproportionate recommendations;
- appropriate abstention on conflicting or insufficient inputs;
- JSON/schema validity and whether the verifier correctly rejected/held the output.

Record latency and input/output token use from the response usage metadata. Report cost per case using the actual billed-token counts and current rate card. Do not calculate kappa until there are two independent categorical ratings for the same eligible items; report raw agreement, label counts, insufficient/uncertain counts, and adjudicated results alongside it. Synthetic results do not establish production performance or real-world incident correctness.

## Model, SDK, and settings compatibility

Application source sets `self.model = "gemini-3.8-flash"` and imports `from google import genai`. The local environment has `google-genai` 2.29.0. A local, network-free SDK type check successfully constructed `GenerateContentConfig` with temperature 0, `max_output_tokens=2048`, JSON response MIME type, and low thinking level; this checks installed SDK configuration types only, not remote model acceptance. Google's developer documentation currently identifies `gemini-3.8-flash` and documents the Python `google-genai` SDK. Recheck model availability and current terms immediately before any approved call.

## Token budget and estimated paid cost

The proposed harness must refuse any prompt above 12,000 input tokens and set a 2,048 output-token ceiling per generation. That yields at most 240,000 input tokens and 40,960 output tokens across 20 requests. Under the official Standard paid-tier rate card, the arithmetic maximum is:

| Rate period | Input rate / 1M | Output rate / 1M | Pilot upper-bound estimate |
|---|---:|---:|---:|
| Through 31 Dec 2026 | $0.75 | $3.75 | $0.3336 USD |
| From 1 Jan 2027 | $1.50 | $7.50 | $0.6672 USD |

These estimates assume every request reaches both token ceilings and exclude taxes, currency conversion, price changes, and retries (which are disabled). Request an account/project-level **$2.00 USD hard spend cap** for this pilot; the runner must still stop at 20 requests or when any configured per-request limit is exceeded. No request may be sent unless a spend cap is confirmed. Refresh the rate card at run time.

Google's pricing page indicates free-tier content may be used to improve products while paid-tier content is not. This pilot is synthetic-only. Do not use confidential or real incident logs in a free-tier test.

## Approval required before execution

The first live call remains blocked. Before implementation of the live runner or any request, obtain explicit approval for all of:

- model: `gemini-3.8-flash`;
- inputs: only the ten synthetic cases listed in the versioned case file;
- maximum: 20 generation requests total, one sequential attempt per request, no retry;
- generation ceilings: 12,000 input tokens and 2,048 output tokens per request;
- maximum spend: $2.00 USD at Standard paid-tier rates, enforced by an account/project cap and a local request counter;
- online transmission to Google and the applicable data-use/billing terms.

Until approval is provided, keep the pilot configuration and case file as preparation only. No `.env` value or credential has been read, no API request has been made, and no live Gemini result exists.

## Source references

- [Gemini API model catalog](https://ai.google.dev/gemini-api/docs/models)
- [Gemini API pricing](https://ai.google.dev/gemini-api/docs/pricing)
- [Gemini API getting started and Python SDK](https://ai.google.dev/gemini-api/docs/get-started)
