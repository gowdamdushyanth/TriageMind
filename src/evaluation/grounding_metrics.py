"""Synopsis section 21 grounding metrics for generated outputs.

* Fabricated-ID Rate = unsupported technique IDs / generated technique IDs x 100
  (machine-checkable: an ID is unsupported if it is not in the local ATT&CK corpus
  or, when retrieval applies (RAG), was not among the retrieved candidates given to
  the generator. The LLM-only baseline gets no candidates, so only the corpus check
  applies to it).
* Grounded Claim Rate = supported claims / total claims x 100        (requires human annotation)
* Unsupported Action Rate = unsupported recommendations / total recommendations x 100 (human annotation)

``claim_rows`` turns generations into blank annotation rows; it never fills judgements.
"""

from __future__ import annotations

from typing import Iterable

CLAIM_FIELDS = ("summary_claims", "observed_facts", "hypotheses", "recommended_actions")


def _decode(text: str | None) -> dict | None:
    """Same decoder as the verifier, so fenced JSON replies are not silently dropped."""
    if not text:
        return None
    from src.ai.grounding_verifier_v2 import decode_model_response

    return decode_model_response(text)


def fabricated_id_rate(generations: Iterable[dict], corpus_ids: set[str], retrieval_applies: bool = True) -> dict:
    generated = unsupported = not_in_corpus = not_retrieved = 0
    for record in generations:
        data = _decode((record.get("generation") or {}).get("response_text"))
        retrieved = {c["technique_id"] for c in record.get("mitre_candidates", [])}
        for mapping in (data or {}).get("mitre_mappings", []) or []:
            technique = mapping.get("technique_id") if isinstance(mapping, dict) else None
            if not isinstance(technique, str):
                continue
            generated += 1
            bad_corpus = technique not in corpus_ids
            bad_retrieved = retrieval_applies and technique not in retrieved
            not_in_corpus += bad_corpus
            not_retrieved += bad_retrieved
            unsupported += bad_corpus or bad_retrieved
    return {"generated_ids": generated, "unsupported_ids": unsupported, "not_in_corpus": not_in_corpus,
            "not_in_retrieved_candidates": not_retrieved if retrieval_applies else None,
            "retrieval_check_applied": retrieval_applies,
            "fabricated_id_rate_percent": None if generated == 0 else 100.0 * unsupported / generated}


def generation_id(record: dict, condition: str) -> str:
    """Identifier of one generation: the flow's input fingerprint plus the condition (used by the claim rows,
    the private key of the blinded forms and the subsets of the grounding study)."""
    return (record.get("trace") or {}).get("input_sha256", "")[:16] + f":{condition}"


def claim_rows(generations: Iterable[dict], condition: str) -> list[dict]:
    rows = []
    for record in generations:
        data = _decode((record.get("generation") or {}).get("response_text")) or {}
        for field in CLAIM_FIELDS:
            for index, item in enumerate(data.get(field, []) or []):
                if not isinstance(item, dict):
                    continue
                rows.append({
                    "generation_id": generation_id(record, condition),
                    "case_id": record.get("flow_id", ""), "condition": condition, "claim_index": index,
                    "claim_type": "recommendation" if field == "recommended_actions" else field,
                    "claim_text": item.get("text", ""), "cited_refs": "|".join(item.get("evidence_refs", []) or []),
                    "reviewer_id": "", "supported_by_cited_evidence": "", "technique_id_valid": "",
                    "recommendation_supported": "", "comment": "",
                })
    return rows


def human_grounding_rates(annotated: list[dict]) -> dict:
    """Compute GCR and UAR from completed annotation rows (values 'yes'/'no')."""
    missing = [r for r in annotated if not r.get("reviewer_id") or
               (r["claim_type"] != "recommendation" and r.get("supported_by_cited_evidence", "").lower() not in {"yes", "no"}) or
               (r["claim_type"] == "recommendation" and r.get("recommendation_supported", "").lower() not in {"yes", "no"})]
    if missing:
        return {"status": "AWAITING_HUMAN_ANNOTATION", "incomplete_rows": len(missing), "rows": len(annotated)}
    claims = [r for r in annotated if r["claim_type"] != "recommendation"]
    actions = [r for r in annotated if r["claim_type"] == "recommendation"]
    supported = sum(r["supported_by_cited_evidence"].lower() == "yes" for r in claims)
    unsupported_actions = sum(r["recommendation_supported"].lower() == "no" for r in actions)
    return {"status": "COMPUTED", "claims": len(claims), "recommendations": len(actions),
            "grounded_claim_rate_percent": None if not claims else 100.0 * supported / len(claims),
            "unsupported_action_rate_percent": None if not actions else 100.0 * unsupported_actions / len(actions)}


# ---------------------------------------------------------------------------
# Synopsis Figure 6 conditions built from the RAG generations (no extra calls)
# ---------------------------------------------------------------------------

def passes_verifier(record: dict) -> bool:
    """The provenance verifier let the output through (REVIEW_REQUIRED is its best verdict)."""
    return (record.get("generation") or {}).get("status") == "REVIEW_REQUIRED"


def classifier_gates_passed(record: dict) -> bool:
    """True when the pipeline decision passed every gate before the mapping-confidence gate: classifier
    confidence at or above its validated threshold, a predicted attack category (not Normal) and at least
    one verified candidate. The decision then is 'Recommendation' or stopped at the mapping-confidence
    gate (the reasons written by ``FlowTriagePipeline._decide``)."""
    from src.pipeline.flow_triage import DECISION_RECOMMEND

    decision = record.get("decision") or {}
    if decision.get("outcome") == DECISION_RECOMMEND:
        return True
    reasons = [str(r) for r in decision.get("reasons") or []]
    return bool(reasons) and reasons[0].startswith("mapping confidence ") and " < threshold " in reasons[0]


def load_leave_one_out_decisions(path, rag_records: list[dict]) -> tuple[dict[str, bool], list[str]]:
    """Leave-one-out mapping-confidence decisions for the flows of a generation run.

    The flow C(x) estimator (models/flow_mapping_confidence_v1) was fitted on the 60 relevance-study
    flows, which are also the generation-study flows, so the pipeline's own mapping decision on them is
    in-sample. ``results/flow_mapping_confidence_v1/loo_predictions.csv`` holds, per flow, the decision of
    the model and threshold fitted on the other 59 flows. Returns ``(accepted_by_case, problems)``; a flow
    is left out of ``accepted_by_case`` (and listed in ``problems``) when the file has no row for it or
    describes a different top-1 technique than the run's RAG candidates.
    """
    import csv

    with open(path, newline="", encoding="utf-8") as stream:
        rows = {row["case_id"]: row for row in csv.DictReader(stream)}
    accepted, problems = {}, []
    for record in rag_records:
        case = record.get("flow_id", "")
        candidates = record.get("mitre_candidates") or []
        row = rows.get(case)
        if row is None:
            problems.append(f"{case}: no leave-one-out row")
        elif not candidates or row.get("top1") != candidates[0].get("technique_id"):
            problems.append(f"{case}: leave-one-out top-1 {row.get('top1')} differs from the run's candidate list")
        else:
            accepted[case] = str(row.get("loo_accepted", "")).strip().lower() == "true"
    return accepted, problems


def framework_generation_ids(rag_records: list[dict], loo_accepted: dict[str, bool] | None) -> dict[str, list[str] | None]:
    """Generation IDs of the RAG outputs each later condition would show to the analyst.

    rag_verifier: passed the verifier. complete_framework: also passed the classifier gates and the
    leave-one-out mapping-confidence gate (None when no leave-one-out decisions are available).
    complete_framework_as_deployed: also has the pipeline's own decision 'Recommendation' (its C(x) was
    fitted on these flows, so this count is optimistic).
    """
    from src.pipeline.flow_triage import DECISION_RECOMMEND

    verified = [r for r in rag_records if passes_verifier(r)]
    return {
        "rag_verifier": [generation_id(r, "rag") for r in verified],
        "complete_framework": None if loo_accepted is None else [
            generation_id(r, "rag") for r in verified
            if classifier_gates_passed(r) and loo_accepted.get(r.get("flow_id", "")) is True],
        "complete_framework_as_deployed": [
            generation_id(r, "rag") for r in verified if (r.get("decision") or {}).get("outcome") == DECISION_RECOMMEND],
    }


# ---------------------------------------------------------------------------
# Blinded two-reviewer grounding study (built from a live generation run)
# ---------------------------------------------------------------------------

REVIEWER_FIELDS = ("item_id", "case_id", "claim_type", "claim_text", "cited_refs", "cited_evidence_text",
                   "reviewer_id", "supported_by_cited_evidence", "recommendation_supported", "comment")
YES_NO = ("yes", "no")


def blinded_claim_forms(rows_by_condition: dict[str, list[dict]], evidence_by_case: dict[str, dict[str, str]],
                        seed: int = 20261211) -> tuple[list[dict], list[dict]]:
    """Merge claim rows from all conditions, hide the condition, shuffle.

    Returns ``(reviewer_rows, private_key_rows)``. Reviewer rows carry blank judgement
    columns; the key maps ``item_id`` back to condition/generation and stays private.
    ``evidence_by_case`` maps (case_id, condition) -> {ref: text}: the evidence that generation's
    prompt contained, so reviewers can check citations. A reference the prompt did not contain is
    shown as not in the evidence card, even if the other condition's prompt for the same flow had it
    (for example an LLM-only claim citing a candidate reference that only the RAG prompt supplied).
    A plain case_id key (one evidence map for every condition) is still accepted.
    """
    import random

    merged = []
    for condition, rows in rows_by_condition.items():
        for row in rows:
            merged.append((condition, row))
    random.Random(seed).shuffle(merged)
    reviewer_rows, key_rows = [], []
    for index, (condition, row) in enumerate(merged, start=1):
        item_id = f"G{index:05d}"
        refs = [r for r in (row.get("cited_refs") or "").split("|") if r]
        case = row.get("case_id", "")
        evidence = evidence_by_case.get((case, condition), evidence_by_case.get(case, {}))
        reviewer_rows.append({
            "item_id": item_id, "case_id": row.get("case_id", ""), "claim_type": row.get("claim_type", ""),
            "claim_text": row.get("claim_text", ""), "cited_refs": "|".join(refs),
            "cited_evidence_text": " || ".join(f"{r}: {evidence.get(r, '[not in evidence card]')}" for r in refs),
            "reviewer_id": "", "supported_by_cited_evidence": "", "recommendation_supported": "", "comment": "",
        })
        key_rows.append({"item_id": item_id, "condition": condition, "generation_id": row.get("generation_id", ""),
                         "claim_index": row.get("claim_index", "")})
    return reviewer_rows, key_rows


def _judgement(row: dict) -> str:
    column = "recommendation_supported" if row.get("claim_type") == "recommendation" else "supported_by_cited_evidence"
    return (row.get(column) or "").strip().lower()


def grounding_study(reviewer_1: list[dict], reviewer_2: list[dict], key_rows: list[dict],
                    adjudication: list[dict] | None = None, subsets: dict[str, set[str]] | None = None) -> dict:
    """Agreement and per-condition GCR/UAR. Computes nothing from incomplete forms.

    ``subsets`` maps a name to a set of generation IDs (:func:`generation_id`), for example the RAG
    outputs that passed the verifier: rates are then also computed over the items of those generations
    only. Each item is judged once; a subset only selects items, it never re-scores them.
    """
    from src.evaluation.agreement import cohen_kappa, percent_agreement

    for name, rows in (("reviewer 1", reviewer_1), ("reviewer 2", reviewer_2)):
        incomplete = [r["item_id"] for r in rows if not (r.get("reviewer_id") or "").strip() or _judgement(r) not in YES_NO]
        if incomplete:
            return {"status": "AWAITING_HUMAN_ANNOTATION", "form": name, "incomplete_rows": len(incomplete), "rows": len(rows)}
    one = {r["item_id"]: r for r in reviewer_1}
    two = {r["item_id"]: r for r in reviewer_2}
    if set(one) != set(two):
        raise ValueError("Reviewer forms do not contain the same items.")
    items = sorted(one)
    a = [_judgement(one[i]) for i in items]
    b = [_judgement(two[i]) for i in items]
    disagreements = [i for i, x, y in zip(items, a, b) if x != y]
    result = {"status": "AGREEMENT_COMPUTED", "items": len(items),
              "percent_agreement": percent_agreement(a, b), "cohen_kappa": cohen_kappa(a, b, labels=YES_NO),
              "disagreements": disagreements}
    decided = {i: x for i, x, y in zip(items, a, b) if x == y}
    if disagreements:
        adjudicated = {r["item_id"]: (r.get("final_judgement") or "").strip().lower() for r in adjudication or []}
        missing = [i for i in disagreements if adjudicated.get(i) not in YES_NO]
        if missing:
            result["rates"] = {"status": "AWAITING_ADJUDICATION", "items_needing_adjudication": len(missing)}
            return result
        decided.update({i: adjudicated[i] for i in disagreements})
    condition_of = {r["item_id"]: r["condition"] for r in key_rows}
    generation_of = {r["item_id"]: r.get("generation_id", "") for r in key_rows}
    groups = {condition: [i for i in items if condition_of[i] == condition] for condition in sorted(set(condition_of.values()))}
    for name, ids in (subsets or {}).items():
        if name in groups:
            raise ValueError(f"Subset name {name!r} is already a condition.")
        groups[name] = [i for i in items if generation_of.get(i) in ids]
    rates = {}
    for name, members in groups.items():
        claims = [i for i in members if one[i]["claim_type"] != "recommendation"]
        actions = [i for i in members if one[i]["claim_type"] == "recommendation"]
        rates[name] = {
            "claims": len(claims), "recommendations": len(actions),
            "grounded_claim_rate_percent": None if not claims else 100.0 * sum(decided[i] == "yes" for i in claims) / len(claims),
            "unsupported_action_rate_percent": None if not actions else 100.0 * sum(decided[i] == "no" for i in actions) / len(actions),
        }
    result["status"] = "COMPUTED"
    result["rates"] = rates
    return result
