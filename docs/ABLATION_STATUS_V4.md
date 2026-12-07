# TriageMind A1–A5 Ablation Status V4

**Status:** Protocol preserved; several offline component paths are exercised, but the complete research ablation is not complete.  
**Protocol source:** `docs/ABLATION_PROTOCOL.md`; definitions in `configs/ablation_matrix.json` are unchanged.

## Arm matrix

| Arm | Current status | Evidence available | What can be concluded | Remaining evidence required |
|---|---|---|---|---|
| A1 — Full supported system | PARTIAL | UNSW flow classifier and retrieval component outputs; Stage 10 offline incident UI journey | The separate flow and incident-log paths can run technically in page-scoped offline fixtures. This is not one fused model and there are no human-judged full-system incident outputs. | Authorized paired incident inputs, frozen generation runs, and independent claim/citation/action judgments; live run approval. |
| A2 — ML-only flow classification | COMPLETE_LIMITED (component only) | Reused official UNSW result in `results/ablation_framework_v1/arms/A2_flow_metrics.json`; grouped RF/DT comparison in the existing UNSW report; BoT-IoT binary flow experiment in `results/bot_iot_binary_v1/run_001/` | Classification component metrics exist. The UNSW official result is accuracy 0.678132, balanced accuracy 0.600171, macro-F1 0.476454. BoT-IoT is a separate binary flow task. | This is not an A1-vs-A2 full-system comparison. The official UNSW overlap caveat and BoT-IoT imbalance/sampling limits remain. |
| A3 — Retrieval-only | PARTIAL — provisional experiment executed | `results/attack_retrieval_v3/run_001/` (50 queries, family-disjoint 25/25, four retrieval methods) | On the provisional 25-query evaluation split, semantic MRR is 0.7567 and RRF Recall@10 is 1.00. | Two independent reviewers and adjudication of mapping targets are required; rerun the reviewed protocol without changing test based on current results. |
| A4 — Keyword-only RAG plus verifier | PARTIAL — offline fixture path exercised | `results/adversarial_v1/run_003/` runs keyword retrieval, v2 prompt/verification, and mocked generation for 42 synthetic cases. | The offline keyword→prompt→mock→verifier path executes. It establishes integration and fixture behavior only. | The frozen paired A1 semantic-RAG generation condition, authorized live outputs, and independent output labels are absent. No retrieval contribution or quality difference is established. |
| A5 — Verifier ablation | PARTIAL — paired mock mechanics exercised | `results/adversarial_v1/run_003/case_results.json` and `shadow_evaluation/raw_mock_generations.jsonl` preserve each of 42 synthetic raw mock outputs with its v2 verification status. | The same mock response is passed to the verifier, and the v2 user-facing machine-accepted flag remains false. v2 rejected 10 cases and held 32 for review. | No live paired A1 raw outputs, independent semantic labels, or human-measured verifier effect. Raw shadow outputs remain evaluation-only. |

## Interpretive limits

- A1 and A2 classifier outputs can be identical by architecture; that does not quantify a retrieval or generation contribution.
- A3's researcher-curated provisional mappings are not independent target labels. The metrics are an engineering check, not final retrieval accuracy.
- A4/A5 use deterministic synthetic fixtures. Counts of expected status matches are software checks, not empirical false-positive/false-negative rates.
- The five arms operate on different native tasks. Do not add or average classification, retrieval, and generation metrics into one score.
- No live Gemini call or human adjudication occurred in this update.

## Reproduction pointers

- A2 reuse only: `results/ablation_framework_v1/arms/A2_flow_metrics.json`; do not rerun official UNSW test inference.
- A3 provisional: set `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`, then run `scripts/evaluate_attack_retrieval_v3.py`; the script refuses to overwrite its package/run.
- A4/A5 offline fixtures: `scripts/run_adversarial_triagemind_v1.py --output-directory <new-empty-versioned-directory>`; do not use the existing `run_003` path again.
- Full A4/A5 research metrics require explicit live-call approval and independent annotations; do not substitute mocked fixture counts.
